"""Causal, conservative RGB admission before any vision-model encoding.

Only the original camera frames are selected. A filtered frame is a heuristic
near-duplicate, never a claim that the scene or task state stayed unchanged.
NumPy is loaded only when enabled (available in the video/test extras).
"""
from __future__ import annotations

import base64
from collections import Counter
from dataclasses import asdict, dataclass
import io
import math
import time

from PIL import Image, ImageOps

from .types import Frame

POLICY = 'causal_rgb_local_change_v1'


@dataclass(frozen=True)
class RGBFilterConfig:
    enabled: bool = False
    max_gap_seconds: float = 2.0
    global_threshold: float = 0.025
    local_threshold: float = 0.10
    pixel_threshold: float = 0.12

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('RGB filter enabled must be boolean')
        for name in ('max_gap_seconds', 'global_threshold', 'local_threshold', 'pixel_threshold'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('RGB filter ' + name + ' must be finite and positive')
            if name != 'max_gap_seconds' and value > 1:
                raise ValueError('RGB filter normalized thresholds must be <= 1')

    @classmethod
    def from_runtime(cls, config):
        return cls(**{name:getattr(config, 'rgb_filter_' + name) for name in cls.__dataclass_fields__})


class RGBFrameFilter:
    """Compare each frame against its last retained AND immediately previous frame.

    Global RGB distance catches broad changes. Max 8x8-tile mean distance and
    a 2x2 cluster of >=2 strongly changed pixels protect small objects/text.
    No global history deduplication or future-frame ranking is performed.
    """
    def __init__(self, config=None):
        self.config = config or RGBFilterConfig()
        if self.config.enabled:
            try:
                import numpy  # noqa: F401
            except ImportError as exc:
                raise RuntimeError('RGB filtering requires NumPy; install the video extra') from exc
        self.reference = self.previous = None
        self._reference_rgb = self._previous_rgb = None
        self._reference_size = self._previous_size = None
        self.observed = self.kept = self.filtered = 0
        self.processing_seconds = 0.0
        self.reasons = Counter()
        self.last_decision = None

    @staticmethod
    def _rgb(frame):
        import numpy as np
        raw = base64.b64decode(frame.image.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.width*image.height > 1048576:
                raise OverflowError('Keep images above the 1 MP RGB analysis budget')
            rgb = ImageOps.exif_transpose(image).convert('RGB')
            original_size = rgb.size
            # Analyze the actual model input resolution. Shrinking a portrait
            # input again can erase exactly the tiny detail this guard protects.
            return np.asarray(rgb, dtype=np.uint8).copy(), original_size

    def _difference(self, current, reference):
        import numpy as np
        delta = np.max(np.abs(current.astype(np.int16)-reference.astype(np.int16)), axis=2)/255.0
        height, width = delta.shape
        padded = np.pad(delta, ((0, (-height)%8), (0, (-width)%8)), mode='edge')
        tiles = padded.reshape(padded.shape[0]//8, 8, padded.shape[1]//8, 8).mean(axis=(1, 3))
        hot = delta >= self.config.pixel_threshold
        # Four offsets prevent tiny changes straddling a 2x2-cell boundary.
        if height >= 2 and width >= 2:
            clusters = hot[:-1,:-1].astype(np.uint8)+hot[1:,:-1]+hot[:-1,1:]+hot[1:,1:]
            local_cluster = bool((clusters >= 2).any())
        else:
            local_cluster = bool(hot.any())
        return {'global':float(delta.mean()), 'local':float(tiles.max()),
                'peak':float(delta.max()), 'changed_fraction':float(hot.mean()),
                'local_cluster':local_cluster}

    def decide(self, frame, *, force_reason=None, reference_available=True):
        late = self.previous is not None and frame.video_time < self.previous.video_time
        if late:
            force_reason = 'late_frame_keep'
        started = time.perf_counter()
        result = {'policy':POLICY, 'frame_id':frame.id, 'video_time':frame.video_time,
                  'reference_id':self.reference.id if self.reference else None,
                  'reference_time':self.reference.video_time if self.reference else None,
                  'previous_id':self.previous.id if self.previous else None,
                  'scores':{}}
        reason = 'disabled'
        rgb = None
        size = None
        if self.config.enabled:
            try:
                rgb, size = self._rgb(frame)
                result['source_size'] = list(size)
                result['analysis_size'] = [rgb.shape[1], rgb.shape[0]]
                reason = force_reason or ('first_frame' if self.reference is None else None)
                if self.reference is not None:
                    if self._reference_rgb is None:
                        self._reference_rgb, self._reference_size = self._rgb(self.reference)
                    if self._previous_rgb is None:
                        self._previous_rgb, self._previous_size = self._rgb(self.previous)
                    same_size = (rgb.shape == self._reference_rgb.shape == self._previous_rgb.shape
                        and size == self._reference_size == self._previous_size)
                    if not same_size:
                        reason = reason or 'geometry_change'
                    else:
                        result['scores'] = {'reference':self._difference(rgb, self._reference_rgb),
                                            'previous':self._difference(rgb, self._previous_rgb)}
                        if not reference_available:
                            reason = reason or 'reference_not_visible'
                        if frame.video_time-self.reference.video_time >= self.config.max_gap_seconds-1e-9:
                            reason = reason or 'max_gap'
                        for baseline, score in result['scores'].items():
                            if score['global'] >= self.config.global_threshold:
                                reason = reason or baseline + '_global_change'
                            if score['local'] >= self.config.local_threshold:
                                reason = reason or baseline + '_local_change'
                            if score['local_cluster']:
                                reason = reason or baseline + '_small_detail_change'
                            if score['peak'] >= 0.5:
                                reason = reason or baseline + '_high_contrast_point'
                reason = reason or 'near_duplicate'
            except ImportError as exc:
                raise RuntimeError('RGB filtering requires NumPy; install the video extra') from exc
            except (OSError, ValueError, SyntaxError, OverflowError, Image.DecompressionBombError) as exc:
                # Unreadable/uncertain inputs must not disappear from model input.
                reason = 'analysis_limit_keep' if isinstance(exc,(OverflowError,Image.DecompressionBombError)) else 'decode_error_keep'
                result['error'] = f'{type(exc).__name__}: {exc}'
                self._reference_rgb = self._previous_rgb = None
        keep = reason != 'near_duplicate'
        result.update(keep=keep, reason=reason)
        self.observed += 1
        self.kept += int(keep)
        self.filtered += int(not keep)
        self.reasons[reason] += 1
        if keep and not late:
            self.reference, self._reference_rgb = frame, rgb
            self._reference_size = size
        if not late:
            self.previous, self._previous_rgb = frame, rgb
            self._previous_size = size
        elapsed = time.perf_counter()-started
        self.processing_seconds += elapsed
        result['processing_ms'] = elapsed*1000
        self.last_decision = result
        return result

    def promote_previous(self, reason='user_input_restore'):
        """A text-only question can request the latest raw image omitted earlier."""
        if self.previous is None or self.reference and self.reference.id == self.previous.id:
            return None
        if not self.last_decision or self.last_decision['frame_id'] != self.previous.id or self.last_decision['keep']:
            return None
        self.reference, self._reference_rgb = self.previous, self._previous_rgb
        self._reference_size = self._previous_size
        self.filtered -= 1
        self.kept += 1
        self.reasons['near_duplicate'] -= 1
        self.reasons[reason] += 1
        self.last_decision = {**self.last_decision, 'keep':True, 'reason':reason}
        return self.last_decision

    def summary(self):
        return {'policy':POLICY, 'config':asdict(self.config), 'observed':self.observed,
                'kept':self.kept, 'filtered':self.filtered,
                'filtered_fraction':self.filtered/self.observed if self.observed else 0.0,
                'processing_seconds':self.processing_seconds, 'reasons':dict(self.reasons),
                'last_decision':self.last_decision}

    def state(self):
        return {**self.summary(), 'reference':self.reference, 'previous':self.previous}

    def restore(self, state):
        if state['policy'] != POLICY or state['config'] != asdict(self.config):
            raise ValueError('RGB filter checkpoint policy/configuration differs')
        for key in ('observed', 'kept', 'filtered', 'processing_seconds', 'last_decision', 'reference', 'previous'):
            setattr(self, key, state[key])
        self.reasons = Counter(state['reasons'])
        self._reference_rgb = self._previous_rgb = None
        self._reference_size = self._previous_size = None
