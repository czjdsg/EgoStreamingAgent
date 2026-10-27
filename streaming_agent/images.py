"""Publish immutable image bytes through an existing named image tunnel."""

from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit

from .trace import wire


class ImageTransport:
    def __init__(self, config):
        self.mode = config.get("image_transport", "base64")
        self.trace_replacements = {}
        if self.mode not in {"base64", "url"}:
            raise ValueError("image_transport must be base64 or url")
        if self.mode == "url":
            self.directory = Path(config["image_publish_dir"]).expanduser()
            self.base = (
                Path(config["image_url_base_file"])
                .expanduser()
                .read_text()
                .strip()
                .rstrip("/")
            )
            parsed = urlsplit(self.base)
            if (
                parsed.scheme != "https"
                or not parsed.netloc
                or parsed.query
                or parsed.fragment
                or parsed.username
                or parsed.password
            ):
                raise ValueError(
                    "Image URL base must be an HTTPS URL without credentials or query parameters"
                )
            self.trace_replacements[self.base] = f"https://{parsed.netloc}/[IMAGE_POOL]"

    def prepare(self, frame):
        data_url = frame["image"]
        if self.mode == "base64":
            return data_url
        match = re.fullmatch(
            r"data:image/(jpeg|jpg|png|webp|gif);base64,(.*)", data_url, flags=re.DOTALL
        )
        if not match:
            raise ValueError("URL image transport requires a base64 image data URL")
        raw = base64.b64decode(match[2], validate=True)
        if not raw:
            raise ValueError("Cannot publish an empty image")
        digest = hashlib.sha256(raw).hexdigest()
        suffix = "jpg" if match[1] in {"jpeg", "jpg"} else match[1]
        relative = f"{digest[:2]}/{digest}.{suffix}"
        destination = self.directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if destination.read_bytes() != raw:
                raise ValueError("Published image hash/path conflict")
        else:
            fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix=".upload-")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(raw)
                os.replace(temporary, destination)
            finally:
                Path(temporary).unlink(missing_ok=True)
        wire(
            "image_published",
            frame_id=frame["id"],
            video_time=frame["video_time"],
            image=data_url,
            sha256=digest,
            relative_path=relative,
            transport="named_tunnel_url",
        )
        return f"{self.base}/{relative}"
