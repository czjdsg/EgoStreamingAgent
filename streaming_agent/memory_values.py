"""Shared text/vector helpers for visual and profile memory."""

import math
import re


def terms(text):
    return set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower()))


def normalized(vector):
    if not vector or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in vector
    ):
        raise ValueError("Invalid embedding")
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        raise ValueError("Zero embedding")
    return [x / norm for x in vector]
