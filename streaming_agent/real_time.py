"""Optional capture-time clock. Video time never inherits model-generated dates."""

from datetime import date, datetime, time as daytime, timedelta, timezone
import math
import re
import time
from zoneinfo import ZoneInfo

SIMULATED_ORIGIN = "2026-01-01T08:00:00+08:00"


def duration_seconds(value):
    """An elapsed ISO 8601 duration; calendar months/years have no fixed length."""
    match = re.fullmatch(r'P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?', value)
    if not match or not any(v is not None for v in match.groups()) or value.endswith('T'):
        raise ValueError('Use a nonnegative ISO 8601 duration, e.g. PT5M, PT1H30M, P1D or PT0S')
    result = sum(float(v or 0) * scale for v, scale in zip(match.groups(), (86400, 3600, 60, 1)))
    if not math.isfinite(result):
        raise ValueError('Relative duration must be finite')
    return result


def memory_time_window(spec, *, now_video, now_absolute=None):
    """Resolve a model's standard time query once, at the observed stream cutoff."""
    if set(spec) == {'relative'}:
        part = spec['relative']
        if set(part) != {'start_ago', 'end_ago'}:
            raise ValueError('Relative time requires start_ago and end_ago')
        start, end = duration_seconds(part['start_ago']), duration_seconds(part['end_ago'])
        if start < end:
            raise ValueError('start_ago must be at least end_ago: oldest endpoint first')
        anchor = now_absolute if now_absolute is not None else now_video
        return {'basis': 'absolute' if now_absolute is not None else 'video',
                'start': anchor - start, 'end': anchor - end, 'anchor_video_time': now_video,
                **({'anchor_capture_time': now_absolute} if now_absolute is not None else {})}
    if set(spec) == {'absolute'}:
        part = spec['absolute']
        if set(part) != {'start', 'end'}:
            raise ValueError('Absolute time requires start and end')
        if now_absolute is None:
            raise ValueError('Absolute time requires a harness capture clock (real or simulated)')
        start, end = epoch(part['start']), epoch(part['end'])
        if start > end:
            raise ValueError('Absolute time interval is reversed')
        return {'basis': 'absolute', 'start': start, 'end': end}
    raise ValueError('Time must contain exactly one of absolute or relative')


def epoch(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if value.tzinfo is None:
            raise ValueError("Capture/absolute timestamps must include a timezone")
        value = value.timestamp()
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Invalid capture timestamp")
    return float(value)


def iso(value, zone="UTC"):
    return (
        datetime.fromtimestamp(value, timezone.utc)
        .astimezone(ZoneInfo(zone))
        .isoformat()
    )


def wall_window(spec, zone):
    """Half-open calendar interval, respecting the deployment timezone and DST."""
    if "date" in spec:
        day = date.fromisoformat(spec["date"])
        start = datetime.combine(day, daytime(), ZoneInfo(zone))
        if "hour" in spec:
            start = start.replace(hour=spec["hour"])
            end = start + timedelta(hours=1)
        else:
            end = start + timedelta(days=1)
        start, end = start.timestamp(), end.timestamp()
    else:
        start, end = epoch(spec["start"]), epoch(spec["end"])
    if end <= start:
        raise ValueError(
            "Absolute time interval is empty, reversed, or a nonexistent local hour"
        )
    return start, end


class CaptureClock:
    def __init__(self, enabled=False, inject=False, zone="Asia/Shanghai", origin=None, source="real"):
        ZoneInfo(zone)
        if inject and not enabled:
            raise ValueError("Real-time injection requires real_time_enabled")
        self.enabled, self.inject, self.zone = enabled, inject, zone
        if source not in {'real', 'simulated'}:
            raise ValueError('Clock source must be real or simulated')
        self.source = source
        if source == 'simulated' and origin is None:
            origin = SIMULATED_ORIGIN
        self.origin = epoch(origin) if origin is not None else None
        self.frames = {}

    def capture(self, frame):
        if not self.enabled:
            return None
        if frame.id in self.frames:
            return self.frames[frame.id]
        supplied = getattr(frame, "captured_at", None) if self.source == 'real' else None
        if self.origin is None:
            self.origin = (
                epoch(supplied) if supplied is not None else time.time()
            ) - frame.video_time
        value = (
            epoch(supplied) if supplied is not None else self.origin + frame.video_time
        )
        self.frames[frame.id] = value
        return value
