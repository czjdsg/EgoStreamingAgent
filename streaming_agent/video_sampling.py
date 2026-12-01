"""Annotation-independent, fixed-rate frames from the whole source video.

Old interval caches can supply verified JPEG bytes at the same source index.
They cannot define the sampling grid or silently stand in for a continuous cache.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

POLICY = "fixed_fps_continuous"


def sampling_rate(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("sample_fps must be finite and positive")
    return float(value)


def frame_count(duration, sample_fps):
    sample_fps = sampling_rate(sample_fps)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration must be finite and positive")
    # t = k / rate, strictly before the end; no extra boundary image.
    return math.ceil(duration * sample_fps - 1e-9)


def validate_grid(steps, *, sample_fps, duration, source_fps=None, nframes=None):
    sample_fps = sampling_rate(sample_fps)
    if source_fps is not None and (not math.isfinite(source_fps) or source_fps < sample_fps):
        raise ValueError("Sampling rate exceeds source frame rate")
    if len(steps) != frame_count(duration, sample_fps):
        raise ValueError("Cache does not cover the complete fixed-fps grid")
    last_index = -1
    for i, step in enumerate(steps):
        time = i / sample_fps
        source_time, index = step["source_time"], step["source_frame_index"]
        if (not math.isfinite(step["time"]) or not math.isfinite(source_time)
                or abs(step["time"] - time) > 1e-6
                or not 0 <= source_time <= time + 1e-9
                or type(index) is not int or index <= last_index):
            raise ValueError("Noncausal or incomplete fixed-fps cached frame timing")
        if source_fps is not None:
            expected = math.floor(time * source_fps + 1e-9)
            if index != expected or abs(source_time - index / source_fps) > 1e-6:
                raise ValueError("Cached source index does not match the sampling grid")
        if nframes is not None and index >= nframes:
            raise ValueError("Cached source frame is beyond the video")
        last_index = index


def validate_metadata(metadata, steps, sample_fps):
    if metadata.get("sampling_policy") != POLICY:
        raise ValueError("Legacy interval cache; prepare continuous fixed-fps frames first")
    if abs(metadata["sample_rate_hz"] - sampling_rate(sample_fps)) > 1e-9:
        raise ValueError("Cache sampling rate differs from the requested rate")
    validate_grid(steps, sample_fps=sample_fps, duration=metadata["actual_duration"],
                  source_fps=metadata["fps"], nframes=metadata["nframes"])


def _dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _verified_bytes(root, step):
    path = (root / step["frame"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Cached frame escapes source root")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != step["sha256"]:
        raise ValueError(f"Cached image hash mismatch: {path}")
    return path, raw


def _source_metadata(metadata):
    """Validate source identity even for sparse/legacy image caches."""
    if not isinstance(metadata, dict):
        raise ValueError("Invalid cached source video metadata")
    fps, nframes, duration = (metadata.get(key) for key in ("fps", "nframes", "actual_duration"))
    if (isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0
            or type(nframes) is not int or nframes < 1
            or isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(duration) or duration <= 0 or abs(duration - nframes / fps) > 1e-6
            or not isinstance(metadata.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", metadata["sha256"])):
        raise ValueError("Invalid cached source video identity, duration, or frame metadata")


def _cached_steps(steps, metadata):
    if not isinstance(steps, list):
        raise ValueError("Cached frame manifest must be a list")
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Invalid cached frame manifest entry")
        index, timestamp = step.get("source_frame_index"), step.get("source_time")
        if (type(index) is not int or not 0 <= index < metadata["nframes"]
                or isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp)
                or abs(timestamp - index / metadata["fps"]) > 1e-6
                or not isinstance(step.get("frame"), str) or not step["frame"]
                or not isinstance(step.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", step["sha256"])):
            raise ValueError("Cached frame does not match its source metadata")


def _original_video(sources, task, row, metadata=None):
    original_dir = sources.get("original_video_dirs", {}).get(task)
    original = Path(original_dir) / row["video_path"] if original_dir else None
    if original is not None and original.is_file():
        return original
    recorded = metadata.get("source") if metadata else None
    candidate = Path(recorded) if isinstance(recorded, str) and recorded else None
    return candidate if candidate is not None and candidate.is_file() else None


def _signature(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _read_original(original, cv2):
    signature = _signature(original)
    capture = cv2.VideoCapture(str(original))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open original video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        nframes = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0 or nframes < 1:
        raise ValueError("Invalid source video frame rate or frame count")
    digest = hashlib.sha256()
    with original.open("rb") as handle:
        for part in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(part)
    if _signature(original) != signature:
        raise ValueError("Original video changed during source verification; retry with a stable source")
    return {"source": str(original), "sha256": digest.hexdigest(), "fps": fps,
            "nframes": nframes, "actual_duration": nframes / fps}, signature


def _same_source(cached, current):
    if cached["sha256"] != current["sha256"]:
        raise ValueError("Original video SHA256 differs from cached source; use a fresh cache directory and matching prepared_roots")
    if (cached["nframes"] != current["nframes"] or abs(cached["fps"] - current["fps"]) > 1e-6
            or abs(cached["actual_duration"] - current["actual_duration"]) > 1e-6):
        raise ValueError("Original video disagrees with cached source metadata")


def prepare_video(sources, task, row, destination, sample_fps=1.0):
    """Build a new cache, reusing exact images and decoding only missing evidence."""
    import cv2

    sample_fps = sampling_rate(sample_fps)
    if not isinstance(row.get("video_path"), str) or not row["video_path"] or Path(row["video_path"]).name != row["video_path"]:
        raise ValueError("video_path must be a basename")
    destination = Path(destination)
    folder = destination / "inputs" / task / row["video_path"]
    if (folder / "manifest.json").exists():
        metadata = json.loads((folder / "video_metadata.json").read_text())
        steps = json.loads((folder / "manifest.json").read_text())
        _source_metadata(metadata)
        _cached_steps(steps, metadata)
        validate_metadata(metadata, steps, sample_fps)
        original = _original_video(sources, task, row, metadata)
        if original is not None:
            current, signature = _read_original(original, cv2)
            _same_source(metadata, current)
        for step in steps:
            _verified_bytes(destination, step)
        if original is not None and _signature(original) != signature:
            raise ValueError("Original video changed during cache verification")
        return {"task": task, "video": row["video_path"], "status": "verified_existing",
                "frames": len(steps), "duration": metadata["actual_duration"]}

    cached, provenance, metadata = {}, [], None
    for root_string in sources.get("prepared_roots", []):
        root = Path(root_string)
        manifest = root / "inputs" / task / row["video_path"] / "manifest.json"
        meta = manifest.parent / "video_metadata.json"
        if not manifest.is_file() or not meta.is_file():
            continue
        candidate_meta = json.loads(meta.read_text())
        _source_metadata(candidate_meta)
        if metadata is None:
            metadata = candidate_meta
        elif any(candidate_meta.get(k) != metadata.get(k) for k in ("fps", "nframes", "sha256")):
            raise ValueError("Source video metadata conflicts between caches")
        candidate_steps = json.loads(manifest.read_text())
        _cached_steps(candidate_steps, candidate_meta)
        for step in candidate_steps:
            cached.setdefault(step["source_frame_index"], (root, step))
        provenance.append({"manifest": str(manifest),
                           "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()})

    original = _original_video(sources, task, row, metadata)
    current = signature = None
    if original is not None:
        current, signature = _read_original(original, cv2)
        if metadata is not None:
            _same_source(metadata, current)
        metadata = current
    cap = None
    try:
        if metadata is None:
            raise FileNotFoundError("Neither original video nor verified source metadata available")
        source_fps, nframes = metadata["fps"], metadata["nframes"]
        if not math.isfinite(source_fps) or source_fps <= 0 or nframes < 1:
            raise ValueError("Invalid source video frame rate or frame count")
        duration = nframes / source_fps
        if source_fps < sample_fps or abs(duration - metadata["actual_duration"]) > 1e-6:
            raise ValueError("Invalid source duration or unsupported sampling rate")
        count = frame_count(duration, sample_fps)
        indices = [math.floor(i / sample_fps * source_fps + 1e-9) for i in range(count)]
        missing = set(indices) - cached.keys()
        if missing:
            if original is None:
                raise FileNotFoundError(f"Original video needed for {len(missing)} uncached grid frames")
            cap = cap or cv2.VideoCapture(str(original))
            if (not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != nframes
                    or abs(cap.get(cv2.CAP_PROP_FPS) - source_fps) > 1e-6):
                raise ValueError("Original video disagrees with cached source metadata")
        folder.mkdir(parents=True, exist_ok=True)
        steps, decoded_index, reused = [], -1, 0
        for i, index in enumerate(indices):
            image = folder / f"{i:05d}.jpg"
            if index in cached:
                source_path, raw = _verified_bytes(*cached[index])
                if not image.exists():
                    try:
                        os.link(source_path, image)
                    except OSError:
                        shutil.copyfile(source_path, image)
                elif image.read_bytes() != raw:
                    raise ValueError("Partial destination contains conflicting image bytes")
                reused += 1
            else:
                while decoded_index < index:
                    if not cap.grab():
                        raise ValueError("Video ended before a required source frame")
                    decoded_index += 1
                ok, pixels = cap.retrieve()
                if not ok:
                    raise ValueError("Source frame decoding failed")
                height, width = pixels.shape[:2]
                scale = min(1.0, math.sqrt(262144 / (height * width)))
                if scale < 1:
                    pixels = cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))))
                ok, encoded = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise ValueError("JPEG encoding failed")
                raw = encoded.tobytes()
                image.write_bytes(raw)
            steps.append({"time": i / sample_fps, "source_time": index / source_fps,
                          "source_frame_index": index, "frame": str(image.relative_to(destination)),
                          "sha256": hashlib.sha256(raw).hexdigest()})
        result_metadata = {**{k: metadata[k] for k in ("source", "sha256", "fps", "nframes", "actual_duration")},
            "sampling_policy": POLICY, "sample_rate_hz": sample_fps,
            "boundary_query_frame": False, "input_frames": len(steps),
            "max_pixels": 262144, "jpeg_quality": 90,
            "reused_source_frames": reused, "newly_decoded_frames": count - reused,
            "source_manifest_provenance": provenance,
            "source_digest_verification": "computed from original" if current is not None else "inherited verified cache metadata",
            "grid": "t=k/sample_rate_hz < actual_duration; source index=floor(t*source_fps)"}
        validate_metadata(result_metadata, steps, sample_fps)
        if original is not None and _signature(original) != signature:
            raise ValueError("Original video changed during frame preparation; use a stable source and a fresh cache directory")
        _dump(folder / "video_metadata.json", result_metadata)
        _dump(folder / "manifest.json", steps)
        return {"task": task, "video": row["video_path"], "status": "prepared",
                "frames": len(steps), "duration": duration,
                "reused": reused, "decoded": count - reused}
    finally:
        if cap is not None:
            cap.release()
