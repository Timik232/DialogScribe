"""One bounded JSON frame, then exactly the advertised WAV bytes per connection."""
from __future__ import annotations

import json
import math
import os
import socket
from pathlib import Path
from typing import BinaryIO

from .data_models import SpeakerSegment, TranscriptionSegment
from .exceptions import DiarizationError

MAX_AUDIO = 2 * 1024**3
MAX_JSON = 8 * 1024**2
MAX_TURNS = 100_000
COUNTS = ("num_speakers", "min_speakers", "max_speakers")


def frame(obj: dict) -> bytes:
    data = json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()
    if len(data) > MAX_JSON:
        raise ValueError("Oversized metadata")
    return len(data).to_bytes(4, "big") + data


def receive(reader: BinaryIO) -> dict:
    header = reader.read(4)
    length = int.from_bytes(header, "big")
    if len(header) != 4 or not 0 < length <= MAX_JSON:
        raise ValueError("Invalid frame")
    raw = reader.read(length)
    if len(raw) != length:
        raise ValueError("Short frame")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.get("version") != 1:
        raise ValueError("Invalid protocol")
    return obj


def intervals(rows: list, *, labels: bool) -> list[SpeakerSegment]:
    if not isinstance(rows, list) or len(rows) > MAX_TURNS:
        raise ValueError("Invalid intervals")
    result = []
    for row in rows:
        if not isinstance(row, list) or len(row) != (3 if labels else 2):
            raise ValueError("Invalid interval")
        start, end = row[:2]
        if not all(type(v) in (float, int) and math.isfinite(v) for v in (start, end)):
            raise ValueError("Invalid time")
        if not 0 <= start < end or (result and start < result[-1].start):
            raise ValueError("Invalid time range")
        label = row[2] if labels else None
        if label is not None and (not isinstance(label, str) or not 1 <= len(label) <= 128):
            raise ValueError("Invalid label")
        result.append(SpeakerSegment(start, end, label))
    return result


def request_turns(address: str, path: Path, mode: str,
                  base_segments: list[TranscriptionSegment] | None, options: dict) -> list[SpeakerSegment]:
    try:
        with Path(path).open("rb") as audio, socket.socket(socket.AF_UNIX) as conn:
            size = os.fstat(audio.fileno()).st_size
            if not 0 < size <= MAX_AUDIO:
                raise ValueError("Invalid audio size")
            request = {
                "version": 1, "mode": mode, "size": size,
                "options": {k: options[k] for k in COUNTS if options.get(k) is not None},
                "intervals": [[s.start, s.end] for s in base_segments or []],
            }
            conn.settimeout(10)
            conn.connect(address)
            conn.settimeout(1800)
            conn.sendall(frame(request))
            if conn.sendfile(audio, count=size) != size:
                raise ValueError("Short upload")
            with conn.makefile("rb") as reader:
                reply = receive(reader)
            if reply.get("ok") is not True:
                raise DiarizationError("Remote diarization failed")
            return intervals(reply.get("turns"), labels=True)
    except (OSError, ValueError, OverflowError, TypeError, RecursionError) as exc:
        raise DiarizationError("Remote diarization unavailable") from exc
