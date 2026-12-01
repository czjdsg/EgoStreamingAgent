"""Frame reuse must retain the identity of the video that produced its bytes."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from streaming_agent.video_sampling import prepare_video


class VideoCacheIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.originals = self.root / 'original'
        self.originals.mkdir()
        self.video = self.originals / 'clip.avi'
        self.cache = self.root / 'cache'
        self.row = {'video_path':self.video.name}
        self.sources = {'original_video_dirs':{'egoproactive':str(self.originals)}, 'prepared_roots':[]}
        self.write_video((0, 0, 255))

    def write_video(self, color):
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*'MJPG'), 2, (32, 32))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(6):
                writer.write(np.full((32, 32, 3), color, np.uint8))
        finally:
            writer.release()

    def prepare(self, destination=None, sources=None):
        return prepare_video(self.sources if sources is None else sources, 'egoproactive', self.row,
                             self.cache if destination is None else destination, 1)

    @property
    def folder(self):
        return self.cache / 'inputs/egoproactive/clip.avi'

    def cache_bytes(self):
        return {str(p.relative_to(self.cache)):p.read_bytes() for p in self.cache.rglob('*') if p.is_file()}

    def make_partial(self):
        manifest = self.folder / 'manifest.json'
        steps = json.loads(manifest.read_text())
        manifest.write_text(json.dumps(steps[:1]))

    def test_complete_cache_rejects_same_named_different_content_source(self):
        self.prepare()
        original_cache = self.cache_bytes()
        self.write_video((255, 0, 0))
        with self.assertRaisesRegex(ValueError, 'SHA256.*fresh cache'):
            self.prepare()
        self.assertEqual(self.cache_bytes(), original_cache)

    def test_sparse_cache_cannot_mix_old_and_replaced_source_frames(self):
        self.prepare()
        self.make_partial()
        original_cache = self.cache_bytes()
        self.write_video((255, 0, 0))
        destination = self.root / 'mixed'
        sources = {**self.sources, 'prepared_roots':[str(self.cache)]}
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            self.prepare(destination, sources)
        self.assertFalse(destination.exists())
        self.assertEqual(self.cache_bytes(), original_cache)

    def test_sparse_cache_still_reuses_matching_original(self):
        self.prepare()
        self.make_partial()
        destination = self.root / 'completed'
        result = self.prepare(destination, {**self.sources, 'prepared_roots':[str(self.cache)]})
        self.assertEqual((result['reused'], result['decoded']), (1, 2))
        metadata = json.loads((destination / 'inputs/egoproactive/clip.avi/video_metadata.json').read_text())
        self.assertEqual(metadata['sha256'], hashlib.sha256(self.video.read_bytes()).hexdigest())
        self.assertEqual(metadata['source_digest_verification'], 'computed from original')

    def test_complete_cached_frames_work_without_original_video(self):
        self.prepare()
        original_cache = self.cache_bytes()
        self.video.unlink()
        result = self.prepare(sources={})
        self.assertEqual(result['status'], 'verified_existing')
        destination = self.root / 'relocated'
        result = self.prepare(destination, {'prepared_roots':[str(self.cache)]})
        self.assertEqual((result['reused'], result['decoded']), (3, 0))
        self.assertEqual(self.cache_bytes(), original_cache)

    def test_identical_video_at_new_path_is_accepted(self):
        self.prepare()
        original_cache = self.cache_bytes()
        moved = self.root / 'relocated-original'
        moved.mkdir()
        shutil.copy2(self.video, moved / self.video.name)
        self.video.unlink()
        result = self.prepare(sources={'original_video_dirs':{'egoproactive':str(moved)}})
        self.assertEqual(result['status'], 'verified_existing')
        self.assertEqual(self.cache_bytes(), original_cache)

    def test_source_metadata_is_checked_against_actual_video_header(self):
        self.prepare()
        self.make_partial()
        path = self.folder / 'video_metadata.json'
        metadata = json.loads(path.read_text())
        metadata.update(fps=1, actual_duration=6)
        path.write_text(json.dumps(metadata))
        # Keep a valid sparse frame at t=0 so the video-header identity check is reached.
        with self.assertRaisesRegex(ValueError, 'disagrees with cached source metadata'):
            self.prepare(self.root / 'bad-header', {**self.sources, 'prepared_roots':[str(self.cache)]})

    def test_invalid_cached_metadata_and_frame_source_index_are_rejected(self):
        self.prepare()
        self.make_partial()
        manifest = self.folder / 'manifest.json'
        steps = json.loads(manifest.read_text())
        steps[0].update(source_frame_index=99, source_time=49.5)
        manifest.write_text(json.dumps(steps))
        with self.assertRaisesRegex(ValueError, 'Cached frame does not match'):
            self.prepare(self.root / 'bad-index', {**self.sources, 'prepared_roots':[str(self.cache)]})
        steps[0].update(source_frame_index=0, source_time=0)
        manifest.write_text(json.dumps(steps))
        metadata = self.folder / 'video_metadata.json'
        data = json.loads(metadata.read_text())
        data['sha256'] = 'unknown'
        metadata.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'source video identity'):
            self.prepare(self.root / 'bad-hash', {**self.sources, 'prepared_roots':[str(self.cache)]})

    def test_conflicting_prepared_cache_identities_are_rejected(self):
        self.prepare()
        second = self.root / 'second'
        shutil.copytree(self.cache, second)
        metadata = second / 'inputs/egoproactive/clip.avi/video_metadata.json'
        data = json.loads(metadata.read_text())
        data['sha256'] = 'f' * 64
        metadata.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'conflicts between caches'):
            self.prepare(self.root / 'conflict', {'prepared_roots':[str(self.cache), str(second)]})
