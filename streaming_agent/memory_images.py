"""Deterministic evidence views. Visual embeddings receive crop pixels only."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re

from PIL import Image


def decode_image(image):
    match = re.fullmatch(
        r"data:(image/(?:jpeg|jpg|png|webp|gif));base64,(.*)", image, re.DOTALL
    )
    if not match:
        raise ValueError("Evidence image must be a supported base64 image")
    raw = base64.b64decode(match[2], validate=True)
    if not raw:
        raise ValueError("Empty evidence image")
    return raw, match[1]


def validate_box(box):
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(
            type(x) not in (int, float)
            or not math.isfinite(x)
            or x != int(x)
            or not 0 <= x <= 1000
            for x in box
        )
        or box[0] >= box[2]
        or box[1] >= box[3]
    ):
        raise ValueError(
            "bbox_1000 must be positive-area integer [x1,y1,x2,y2] in 0..1000"
        )
    return [int(x) for x in box]


def crop_frame(frame, box):
    box = validate_box(box)
    if frame.get("source_frame_id") and frame["source_frame_id"] != frame["id"]:
        raise ValueError("Crop coordinates must reference the original source_frame_id")
    raw, _ = decode_image(frame["image"])
    with Image.open(io.BytesIO(raw)) as source:
        source.load()
        width, height = source.size
        pixels = [
            math.floor(box[0] * width / 1000),
            math.floor(box[1] * height / 1000),
            math.ceil(box[2] * width / 1000),
            math.ceil(box[3] * height / 1000),
        ]
        patch = source.crop(tuple(pixels)).convert("RGB")
        output = io.BytesIO()
        patch.save(output, format="PNG", optimize=False)
    identity = json.dumps(
        [frame["id"], hashlib.sha256(raw).hexdigest(), box], separators=(",", ":")
    )
    return {
        "id": "view_" + hashlib.sha256(identity.encode()).hexdigest()[:32],
        "video_time": frame["video_time"],
        "source_frame_id": frame["id"],
        "bbox_1000": list(box),
        "bbox_pixels": pixels,
        "image": "data:image/png;base64,"
        + base64.b64encode(output.getvalue()).decode(),
    }


def visible_crop(frames, arguments, cutoff):
    """Stateless image tool; an archived ID alone cannot authorize guessed boxes."""
    frame = next((f for f in frames if f["id"] == arguments["frame_id"]), None)
    if frame is None or frame["video_time"] > cutoff:
        raise ValueError(
            "image_crop requires an original image visible in the current context; use memory_inspect first"
        )
    return crop_frame(frame, arguments["bbox_1000"])
