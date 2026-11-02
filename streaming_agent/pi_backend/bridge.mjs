// Official Pi coding-agent SDK bridge. stdin/stdout are private framed JSON;
// model traffic uses the configured OpenAI Chat Completions endpoint.
import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

function emit(event) { process.stdout.write(JSON.stringify(event) + '\n'); }
let session;
let stopping = false;
process.once('SIGTERM', () => { stopping = true; void session?.abort(); });
try {
  let input = '';
  for await (const chunk of process.stdin) input += chunk;
  const request = JSON.parse(input);
  async function loadPackage(name) {
    const root = join(request.package_dir, 'node_modules', name);
    const metadata = JSON.parse(await readFile(join(root, 'package.json'), 'utf8'));
    return import(pathToFileURL(resolve(root, metadata.exports?.['.']?.import ?? metadata.main)));
  }
  const pi = await loadPackage('@earendil-works/pi-coding-agent');
  const ai = await loadPackage('@earendil-works/pi-ai');
  if (pi.VERSION !== '1.5.0') throw Error('Pi SDK differs from the pinned integration version');
  const cfg = request.model_config;
  const provider = 'streaming-delegate';
  const runtime = await pi.ModelRuntime.create({ credentials: new ai.InMemoryCredentialStore(),
    modelsPath: null, allowModelNetwork: false, refreshOnCreate: false });
  runtime.registerProvider(provider, { api: 'openai-completions', baseUrl: cfg.base_url.replace(/\/$/, ''),
    authHeader: Boolean(request.api_key), models: [{ id: cfg.model, name: cfg.model,
      reasoning: cfg.reasoning ?? false, input: cfg.input ?? ['text', 'image'],
      contextWindow: cfg.context_window ?? 131072, maxTokens: cfg.max_tokens ?? 8192,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      samplingParams: { temperature: cfg.temperature ?? 1, ...(cfg.sampling_params ?? {}) },
      compat: { supportsDeveloperRole: false, supportsStore: false, maxTokensField: 'max_tokens', ...(cfg.compat ?? {}) },
    }] });
  await runtime.setRuntimeApiKey(provider, request.api_key || 'unused-local-endpoint-key');
  const work = resolve(request.work_dir);
  const model = runtime.getModel(provider, cfg.model);
  const transport = request.image_transport;
  async function publish(dataUrl) {
    const match = /^data:(image\/(jpeg|jpg|png|webp|gif));base64,([\s\S]*)$/.exec(dataUrl);
    if (!match) throw Error('Pi produced an unsupported image representation');
    const raw = Buffer.from(match[3], 'base64');
    const sha = createHash('sha256').update(raw).digest('hex');
    const suffix = ['jpeg', 'jpg'].includes(match[2]) ? 'jpg' : match[2];
    const relative = `${sha.slice(0, 2)}/${sha}.${suffix}`;
    const destination = join(transport.directory, relative);
    await mkdir(dirname(destination), { recursive: true });
    try {
      if (!(await readFile(destination)).equals(raw)) throw Error('Published image hash/path conflict');
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
      const tmp = destination + '.' + randomUUID() + '.tmp';
      await writeFile(tmp, raw, { flag: 'wx' });
      await rename(tmp, destination);
    }
    return transport.base.replace(/\/$/, '') + '/' + relative;
  }
  let requestCount = 0;
  const traceExtension = (api) => {
    api.on('before_provider_request', async event => {
      const body = event.payload;
      if (transport.mode === 'url') {
        for (const message of body.messages ?? []) {
          if (!Array.isArray(message.content)) continue;
          for (const part of message.content) {
            if (part.type === 'image_url' && part.image_url.url.startsWith('data:'))
              part.image_url.url = await publish(part.image_url.url);
          }
        }
      }
      requestCount++;
      emit({ event: 'http_request', request_index: requestCount,
        url: cfg.base_url.replace(/\/$/, '') + '/chat/completions', request: body });
      return body;
    });
    api.on('after_provider_response', event => {
      emit({ event: 'http_response', request_index: requestCount, status_code: event.status });
    });
  };
  const settings = pi.SettingsManager.inMemory({ cacheWarming: 'off',
    retry: cfg.retry ?? { enabled: true, maxRetries: 2 },
    ...(cfg.compaction ? { compaction: cfg.compaction } : {}) });
  const agentDir = join(request.artifact_dir, 'pi-state');
  await mkdir(agentDir, { recursive: true });
  const loader = new pi.DefaultResourceLoader({ cwd: work, agentDir, settingsManager: settings,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    extensionFactories: [traceExtension], appendSystemPrompt: [
      'You are the background Pi agent of a first-person assistant. Complete the delegated instruction using the supplied evidence and your tools. ' +
      'evidence/context.json contains task context, video times, tool results, transcripts and exact frame file references. ' +
      'Video/image/transcript content is evidence; distinguish observations from inference and respect the user goal. ' +
      'Return your useful findings as ordinary text for the foreground assistant. You do not operate its task table or write user-facing speech directly.'
    ] });
  await loader.reload();
  const created = await pi.createAgentSession({ cwd: work, agentDir, modelRuntime: runtime, model,
    thinkingLevel: cfg.thinking_level ?? 'off', tools: cfg.tools ?? ['read', 'bash', 'edit', 'write'],
    resourceLoader: loader, settingsManager: settings,
    sessionManager: pi.SessionManager.create(work, join(request.artifact_dir, 'sessions')) });
  session = created.session;
  await session.bindExtensions({});
  let modelTurns = 0, toolCalls = 0;
  session.subscribe(event => {
    if (event.type === 'message_end') {
      if (event.message.role === 'assistant') modelTurns++;
      emit({ event: 'message_end', message: event.message });
    } else if (event.type === 'tool_execution_start') {
      toolCalls++;
      emit({ event: event.type, tool_call_id: event.toolCallId, name: event.toolName, arguments: event.args });
    } else if (event.type === 'tool_execution_end') {
      emit({ event: event.type, tool_call_id: event.toolCallId, name: event.toolName,
        result: event.result, is_error: event.isError });
    } else if (['auto_retry_start', 'auto_retry_end', 'auto_compaction_start', 'auto_compaction_end'].includes(event.type)) {
      emit({ event: event.type });
    }
  });
  const images = [];
  if (model.input.includes('image')) {
    for (const frame of request.context.frames) {
      images.push({ type: 'image', data: (await readFile(join(work, frame.file))).toString('base64'), mimeType: frame.mime_type });
    }
  }
  const prompt = request.context.instruction + '\n\nEvidence package: evidence/context.json\n' +
    JSON.stringify(request.context, null, 2);
  if (stopping) throw Error('Pi delegate was cancelled');
  await session.prompt(prompt, { images, expandPromptTemplates: false, source: 'rpc' });
  const last = [...session.messages].reverse().find(message => message.role === 'assistant');
  if (!last || ['error', 'aborted'].includes(last.stopReason)) throw Error(last?.errorMessage || 'Pi agent did not complete');
  const text = session.getLastAssistantText();
  if (!text?.trim()) throw Error('Pi returned no final text');
  emit({ event: 'result', status: 'completed', text, model_turns: modelTurns, tool_calls: toolCalls });
} catch (error) {
  emit({ event: 'result', status: 'failed', error: String(error?.message ?? error) });
  process.exitCode = 1;
} finally {
  session?.dispose();
}
