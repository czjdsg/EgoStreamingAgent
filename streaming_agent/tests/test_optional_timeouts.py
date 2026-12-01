"""Offline evaluation may wait for completion without an elapsed-time deadline."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streaming_agent.agent_context import AgentConfig
from streaming_agent.clients import JSONClient
from streaming_agent.runtime import Session
from streaming_agent.settings import resolve_settings
from streaming_agent.wearable import run_case, sample_timeout
from streaming_agent.ipibench import run_item
from .fixtures_react import Model, Workers, output


class OptionalTimeoutConfigTests(unittest.TestCase):
    def test_none_is_allowed_only_for_execution_timeouts(self):
        config = AgentConfig(model_timeout=None, worker_timeout=None)
        self.assertIsNone(config.model_timeout)
        self.assertIsNone(config.worker_timeout)
        with self.assertRaises(ValueError):
            AgentConfig(context_frame_budget=None)

    def test_finite_defaults_remain_available(self):
        config = AgentConfig()
        self.assertEqual(config.model_timeout, 120)
        self.assertEqual(config.worker_timeout, 300)

    def test_cli_explicit_unlimited_and_positive_budget(self):
        self.assertIsNone(sample_timeout('none'))
        self.assertIsNone(sample_timeout('unlimited'))
        self.assertEqual(sample_timeout('300'), 300)
        for value in ('0', '-1', 'inf', 'nan'):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                sample_timeout(value)


class OptionalTimeoutRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_ipi_replay_accepts_an_unlimited_sample_budget(self):
        from PIL import Image
        async def respond(data, turn):
            await asyncio.sleep(0.02)
            return output()
        class OfflineModel(Model):
            async def close(self):
                pass
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = root / 'images'
            images.mkdir()
            for timestamp in (0, 1):
                Image.new('RGB', (16, 16), 'red').save(images / f'{timestamp}.png')
            item = {'id':'offline-ipi', 'task':'Proactive_Timing', 'group':'Proactive_Monitoring',
                'image_directory':str(images), 'annotation':{'id':1, 'video_st':0, 'video_ed':1,
                    'question':[{'t':0, 'text':'Remind me when an event occurs.'}],
                    'answer':[{'trigger_time':1}]}}
            settings = {'foreground':{'model':'fixture'}, 'runtime':{
                'input_buffer_frames':1, 'model_timeout':None, 'worker_timeout':None,
                'observation_interval':0, 'visual_memory_enabled':False,
                'profile_memory_enabled':False, 'skip_invalid_turns':False}}
            with patch('streaming_agent.ipibench.ForegroundClient', return_value=OfflineModel(respond)):
                prediction, report = await run_item(item, settings, root/'out', timeout=None)
            self.assertEqual(report['status'], 'completed', report)
            self.assertIsNone(report['sample_budget_seconds'])
            self.assertEqual(report['observations_done'], 2)
            self.assertEqual(prediction['events'], [])

    async def test_http_client_can_wait_without_a_read_deadline(self):
        client = JSONClient('http://127.0.0.1:8000/v1', timeout=None)
        try:
            self.assertIsNone(client.client.timeout.read)
            self.assertIsNone(client.client.timeout.connect)
        finally:
            await client.close()

    async def test_wait_idle_none_waits_until_pending_model_finishes(self):
        gate = asyncio.Event()
        async def respond(data, turn):
            await gate.wait()
            return output()
        with tempfile.TemporaryDirectory() as folder:
            session = Session('offline', Model(respond), Workers(), Path(folder),
                AgentConfig(model_timeout=None, worker_timeout=None, observation_interval=0,
                            visual_memory_enabled=False, profile_memory_enabled=False))
            submission = asyncio.create_task(session.submit(text='Help', video_time=0))
            try:
                await asyncio.sleep(0.01)
                self.assertFalse(await session.wait_idle(0.001))
                pending = asyncio.create_task(session.wait_idle(None))
                await asyncio.sleep(0.01)
                self.assertFalse(pending.done())
                gate.set()
                self.assertTrue(await asyncio.wait_for(pending, 2))
                await asyncio.wait_for(submission, 2)
            finally:
                gate.set()
                await session.close()
                await asyncio.gather(submission, return_exceptions=True)

    async def test_unlimited_replay_finishes_while_a_small_budget_expires(self):
        async def respond(data, turn):
            await asyncio.sleep(0.02)
            return output()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cached = root / 'inputs/egoproactive/x.mp4'
            cached.mkdir(parents=True)
            steps = []
            for index in range(2):
                raw = b'prepared JPEG fixture'
                image = cached / f'{index}.jpg'
                image.write_bytes(raw)
                steps.append({'time':float(index), 'source_time':float(index), 'source_frame_index':index,
                              'frame':str(image.relative_to(root)), 'sha256':hashlib.sha256(raw).hexdigest()})
            (cached / 'manifest.json').write_text(json.dumps(steps))
            (cached / 'video_metadata.json').write_text(json.dumps({
                'sampling_policy':'fixed_fps_continuous', 'sample_rate_hz':1.0,
                'fps':1.0, 'nframes':2, 'actual_duration':2.0}))
            config = resolve_settings({'foreground':{'model':'fixture'}, 'runtime':{
                'model_timeout':None, 'worker_timeout':None, 'observation_interval':0,
                'max_attempts':1, 'skip_invalid_turns':False}}, benchmark='egoproactive',
                visual_memory='off', input_buffer_frames=1)
            row = {'video_path':'x.mp4', 'query':'Help', 'video_intervals':[[0,1],[1,2]]}
            kwargs = {'foreground':Model(respond), 'workers':Workers()}
            prediction, report = await run_case('egoproactive', row, config,
                {'prepared_roots':[str(root)]}, root/'unlimited', timeout=None, **kwargs)
            self.assertEqual(report['status'], 'completed', report)
            self.assertIsNone(report['sample_budget_seconds'])
            self.assertEqual(prediction['answers'], ['$silent$', '$silent$'])
            _, limited = await run_case('egoproactive', row, config,
                {'prepared_roots':[str(root)]}, root/'limited', timeout=0.001,
                foreground=Model(respond), workers=Workers())
            self.assertEqual(limited['status'], 'failed')
            self.assertTrue(limited['error'].startswith('TimeoutError:'), limited)
