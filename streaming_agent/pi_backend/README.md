# Pi delegate

The `delegate` tool runs the official Pi coding-agent SDK in a separate Node.js
process. Pi performs its normal agent/tool loop and calls a configurable OpenAI
Chat Completions endpoint. There is no Claude Code gateway or Anthropic protocol
translation in this path.

The integration pins `@earendil-works/pi-coding-agent@1.5.0`. Node.js >=22.19 is
required. From the repository root, install the locked dependencies:

```bash
npm ci --prefix streaming_agent/pi_backend --ignore-scripts --no-audit --no-fund
```

The default SDK directory is this `pi_backend` directory. An external installation
can be selected with an absolute `background.pi_package_dir` path; install the
same checked-in package and lockfile there with `npm ci`. For a wheel installation,
locate this directory with `python -c 'from streaming_agent.pi_delegate import BRIDGE; print(BRIDGE.parent)'`
and install there, or select an external SDK directory.

Configure the harness:

```json
{
  "background": {
    "backend": "pi",
    "base_url": "http://127.0.0.1:8000/v1",
    "model": "your-background-model",
    "node_binary": "node",
    "timeout": 2400,
    "context_window": 131072,
    "max_tokens": 8192,
    "temperature": 1,
    "thinking_level": "off",
    "input": ["text", "image"],
    "image_transport": "base64",
    "tools": ["read", "bash", "edit", "write"]
  },
  "runtime": {
    "worker_timeout": 2430,
    "background_concurrency": 2
  }
}
```

`background: null` disables the tool. Changing the model only requires changing
`base_url`, `model`, credentials and the model's capabilities/limits. The endpoint
must support streamed Chat Completions and function tool calls. `input:["text"]`
disables inline images while preserving evidence files and text metadata.
`compat` forwards Pi's OpenAI compatibility options; `sampling_params` forwards
endpoint-specific request fields, such as `enable_thinking:false`. These are
host configuration, not fields the foreground model needs to generate.

For an authenticated endpoint, configure exactly one of `api_key_env`,
`api_key_file`, or `api_key`. Environment/file references are preferred. Credentials
are provided to the child on stdin, held in Pi's in-memory credential store, and
redacted from host traces and artifacts. They are never placed in command-line
arguments or the agent's evidence prompt.

Local models use `image_transport:"base64"`. For a remote endpoint using the
existing named image tunnel, configure `image_transport:"url"`,
`image_publish_dir`, and `image_url_base_file` as for the foreground. The provider
request hook publishes both initial images and tool-generated images by content
hash and sends HTTPS image URLs; it does not replace the endpoint with a proxy.

Each call receives an independent work directory under the run's evidence
directory. `work/evidence/context.json` contains the delegated instruction,
task description/options, available tool results, ASR evidence/status and frame
IDs/times/files. Frame files preserve original bytes. Pi returns final text via
the normal asynchronous tool receipt; it does not directly speak to the user or
change the foreground task table.

`events.jsonl` records actual provider requests/status, assistant messages and
tool calls/results. Native Pi session files are kept in `sessions/`. Timeout or
cancellation aborts the Pi session and reaps its process. Concurrency comes from
the harness worker pool; there is no fixed `max_subagents:1` or added turn count
limit. Retry/compaction behavior can be configured through Pi's `retry` and
`compaction` settings.

Already-running benchmarks retain their frozen source/configuration. Changing
the development config does not silently enable delegates in those runs.

References: [official SDK](https://pi.dev/docs/latest/sdk),
[model configuration](https://pi.dev/docs/latest/models-configuration).
