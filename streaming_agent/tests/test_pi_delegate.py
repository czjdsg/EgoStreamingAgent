"""Exercise the real pinned Pi SDK against a local OpenAI-compatible fixture."""
import asyncio
import base64
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web

from streaming_agent.pi_delegate import PiDelegate
from streaming_agent.agent_context import AgentConfig
from streaming_agent.runtime import Session
from streaming_agent.workers import Workers
from .fixtures_egocentric_memory import scene
from .fixtures_react import Model, frame, output

PACKAGE = Path(os.environ.get('STREAMING_PI_TEST_PACKAGE_DIR', Path(__file__).resolve().parents[1] / 'pi_backend'))
NODE = os.environ.get('STREAMING_PI_TEST_NODE', shutil.which('node') or '')
HAVE_PI = bool(NODE) and (PACKAGE/'node_modules/@earendil-works/pi-coding-agent/package.json').is_file()


@unittest.skipUnless(HAVE_PI, 'Install the pinned Pi SDK to run its integration tests')
class PiDelegateTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.calls, self.workers, self.sessions = [], [], []
        self.mode = 'text'
        self.entered = asyncio.Event()
        app = web.Application()
        app.router.add_post('/v1/chat/completions', self.handle)
        self.runner = web.AppRunner(app); await self.runner.setup()
        site = web.TCPSite(self.runner, '127.0.0.1', 0); await site.start()
        self.url = f'http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1'

    async def asyncTearDown(self):
        for session in self.sessions: await session.close()
        for worker in self.workers: await worker.close()
        await self.runner.cleanup()
        self.temp.cleanup()

    def config(self, **changes):
        return {'backend':'pi','base_url':self.url,'model':'fixture-model','pi_package_dir':str(PACKAGE),
            'node_binary':NODE,'timeout':30,'temperature':1,'thinking_level':'off','max_tokens':1024,
            'retry':{'enabled':False},**changes}

    def worker(self, **changes):
        worker=PiDelegate(self.config(**changes),self.root/('worker-'+str(len(self.workers))))
        self.workers.append(worker);return worker

    def payload(self, **changes):
        return {'session_id':'fixture','video_time':1,'frames':[],'task':None,
            'arguments':{'instruction':'Complete this test instruction using your tools when requested.'},
            'context_checkpoint':None,'results':[],'audio_evidence':[],'audio_input':{},
            'meta':{'logical_id':'job-1'},**changes}

    async def handle(self, request):
        body=await request.json()
        self.calls.append({'body':copy.deepcopy(body),'authorization':request.headers.get('Authorization')})
        self.entered.set()
        if self.mode=='error':return web.json_response({'error':{'message':'fixture endpoint failure'}},status=400)
        if self.mode=='hang':
            await asyncio.sleep(2)
            if request.transport is None or request.transport.is_closing():
                return web.Response(status=204)
        tool_results=[m for m in body['messages'] if m['role']=='tool']
        if self.mode=='long_tool' and not tool_results:
            delta={'role':'assistant','tool_calls':[{'index':0,'id':'call_sleep','type':'function',
                'function':{'name':'bash','arguments':json.dumps({'command':'echo $$ > child.pid; exec sleep 30'})}}]}
            finish='tool_calls'
        elif self.mode=='tools' and not tool_results:
            delta={'role':'assistant','tool_calls':[{'index':0,'id':'call_write','type':'function',
                'function':{'name':'write','arguments':json.dumps({'path':'witness.txt','content':'Pi produced real evidence'})}}]}
            finish='tool_calls'
        elif self.mode=='tools' and len(tool_results)==1:
            delta={'role':'assistant','tool_calls':[{'index':0,'id':'call_read','type':'function',
                'function':{'name':'read','arguments':json.dumps({'path':'witness.txt'})}}]}
            finish='tool_calls'
        else:
            delta={'role':'assistant','content':'delegate fixture completed'};finish='stop'
        response=web.StreamResponse(headers={'Content-Type':'text/event-stream'});await response.prepare(request)
        for value in [
            {'id':'fixture','object':'chat.completion.chunk','created':1,'model':body['model'],'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
            {'id':'fixture','object':'chat.completion.chunk','created':1,'model':body['model'],'choices':[{'index':0,'delta':{},'finish_reason':finish}],
                'usage':{'prompt_tokens':20,'completion_tokens':10,'total_tokens':30}},
        ]:
            await response.write(('data: '+json.dumps(value)+'\n\n').encode())
        await response.write(b'data: [DONE]\n\n');return response

    async def test_real_sdk_executes_tools_then_uses_their_results(self):
        self.mode='tools';worker=self.worker()
        result=await worker.solve(self.payload())
        folder=Path(result['backend']['artifact_dir'])
        self.assertEqual((folder/'work/witness.txt').read_text(),'Pi produced real evidence')
        self.assertEqual(result['text'],'delegate fixture completed')
        self.assertEqual(result['backend']['tool_calls'],2)
        self.assertEqual(result['backend']['model_turns'],3)
        self.assertEqual(len(self.calls),3)
        self.assertIn('Pi produced real evidence',json.dumps(self.calls[-1]['body']['messages']))
        self.assertEqual(self.calls[0]['body']['model'],'fixture-model')
        self.assertEqual(self.calls[0]['body']['temperature'],1)
        self.assertTrue((folder/'events.jsonl').is_file())
        self.assertTrue(list((folder/'sessions').glob('*.jsonl')))

    async def test_key_reaches_only_authentication_and_is_not_saved(self):
        secret='test-pi-secret-value-never-log'
        worker=self.worker(api_key_env='PI_FIXTURE_KEY')
        with patch.dict(os.environ,{'PI_FIXTURE_KEY':secret}):result=await worker.solve(self.payload())
        self.assertEqual(self.calls[0]['authorization'],'Bearer '+secret)
        for path in Path(result['backend']['artifact_dir']).rglob('*'):
            if path.is_file():self.assertNotIn(secret,path.read_text(errors='replace'))

    async def test_base64_images_and_text_context_preserve_evidence(self):
        frame={'id':'f1','video_time':1,'image':scene(1)['image']}
        worker=self.worker();result=await worker.solve(self.payload(frames=[frame]))
        content=[part for msg in self.calls[0]['body']['messages'] if isinstance(msg.get('content'),list) for part in msg['content']]
        images=[part['image_url']['url'] for part in content if part['type']=='image_url']
        self.assertEqual(images,[frame['image']])
        folder=Path(result['backend']['artifact_dir'])
        context=json.loads((folder/'work/evidence/context.json').read_text())
        path=folder/'work'/context['frames'][0]['file']
        self.assertEqual(path.read_bytes(),base64.b64decode(frame['image'].split(',')[1]))
        self.assertEqual(context['frames'][0]['video_time'],1)

    async def test_url_images_use_the_existing_named_tunnel_publish_format(self):
        base='https://image.example.test/private-capability'
        basefile=self.root/'image-base';basefile.write_text(base)
        publish=self.root/'published'
        worker=self.worker(image_transport='url',image_url_base_file=str(basefile),image_publish_dir=str(publish))
        frame={'id':'f1','video_time':1,'image':scene(1)['image']}
        result=await worker.solve(self.payload(frames=[frame]))
        content=[p for m in self.calls[0]['body']['messages'] if isinstance(m.get('content'),list) for p in m['content']]
        urls=[p['image_url']['url'] for p in content if p['type']=='image_url']
        self.assertEqual(len(urls),1);self.assertTrue(urls[0].startswith(base+'/'))
        raw=base64.b64decode(frame['image'].split(',')[1]);sha=hashlib.sha256(raw).hexdigest()
        self.assertIn(sha,urls[0]);self.assertEqual((publish/urls[0][len(base)+1:]).read_bytes(),raw)
        for path in Path(result['backend']['artifact_dir']).rglob('*'):
            if path.is_file():self.assertNotIn('/private-capability',path.read_text(errors='replace'))

    async def test_text_only_model_gets_metadata_without_inline_image_blocks(self):
        worker=self.worker(input=['text'])
        await worker.solve(self.payload(frames=[{'id':'f1','video_time':1,'image':scene(1)['image']}]))
        self.assertNotIn('image_url',json.dumps(self.calls[0]['body']))

    async def test_error_is_a_failed_delegate_not_an_empty_success(self):
        self.mode='error';worker=self.worker()
        with self.assertRaisesRegex(RuntimeError,'fixture endpoint failure'):
            await worker.solve(self.payload())
        self.assertFalse(worker.processes)

    async def test_cancellation_reaps_the_pi_process(self):
        self.mode='hang';worker=self.worker()
        task=asyncio.create_task(worker.solve(self.payload()))
        await asyncio.wait_for(self.entered.wait(),10)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertFalse(worker.processes)

    async def test_delegate_is_exposed_only_when_configured(self):
        config={'background':self.config(),'runtime':{'visual_memory_enabled':False},'embedding':None}
        workers=Workers(config,self.root/'harness')
        self.workers.append(workers)
        self.assertIn('delegate',workers.available_tools)
        result=await workers.run('delegate',self.payload())
        self.assertEqual(result['backend']['engine'],'pi')

    async def test_harness_receives_pi_result_as_an_ordinary_async_tool_observation(self):
        workers=Workers({'background':self.config(),'runtime':{'visual_memory_enabled':False}},self.root/'real-harness')
        self.workers.append(workers)
        def foreground(data,n):
            if n==1:return output(tools=[{'name':'delegate','arguments':{'instruction':'Complete this test'}}])
            jobs=[j for j in data.get('jobs',[]) if j.get('kind')=='delegate' and j.get('status')=='completed']
            return output(speech=jobs[0]['result']['text']) if jobs else output()
        model=Model(foreground)
        session=Session('real-pi',model,workers,self.root/'trace',AgentConfig(
            visual_memory_enabled=False,profile_memory_enabled=False,observation_interval=0))
        self.sessions.append(session)
        await session.submit(frame=frame(0));self.assertTrue(await session.wait_idle(20))
        self.assertEqual(session.jobs['tool_1']['status'],'completed')
        self.assertEqual(len(model.calls),1)
        self.assertNotIn('reply_1',session.jobs)
        await session.submit(frame=frame(1));self.assertTrue(await session.wait_idle(20))
        self.assertEqual(session.jobs['reply_1']['result']['text'],'delegate fixture completed')
        self.assertNotIn('backend',model.calls[-1][-1]['content'][0]['text'])
        await session.acknowledge('reply_1')
        self.assertTrue(await session.wait_idle(20))
        self.assertEqual(len(model.calls),2)

    async def test_shared_worker_isolates_sessions_with_identical_job_identity(self):
        worker=self.worker()
        a,b=await asyncio.gather(worker.solve(self.payload(session_id='session-a')),
            worker.solve(self.payload(session_id='session-b')))
        self.assertNotEqual(a['backend']['artifact_dir'],b['backend']['artifact_dir'])
        self.assertEqual(len(self.calls),2)
        self.assertFalse(worker.processes)

    async def test_cancellation_aborts_an_actual_pi_bash_tool(self):
        self.mode='long_tool';worker=self.worker()
        task=asyncio.create_task(worker.solve(self.payload()))
        try:
            marker=None
            for _ in range(200):
                marker=next(worker.directory.glob('*/work/child.pid'),None)
                if marker:break
                if task.done():await task
                await asyncio.sleep(.05)
            self.assertIsNotNone(marker,'Pi bash tool did not start')
            pid=int(marker.read_text().strip())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):await task
            for _ in range(50):
                if not Path(f'/proc/{pid}').exists():break
                await asyncio.sleep(.02)
            self.assertFalse(Path(f'/proc/{pid}').exists(),'Cancelled delegate left its bash process running')
            self.assertFalse(worker.processes)
        finally:
            if not task.done():task.cancel()
            await asyncio.gather(task,return_exceptions=True)

    def test_endpoint_and_credential_configuration_are_explicit(self):
        for extra in [{'base_url':'https://user:secret@example.test/v1'}, {'model':''},
                      {'api_key':'literal','api_key_env':'OTHER_KEY'}]:
            with self.subTest(extra=extra),self.assertRaises(ValueError):self.worker(**extra)
