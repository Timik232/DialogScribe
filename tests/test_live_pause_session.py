"""Live ``pcm_stream_v2`` without a sidecar: drafts and pause commits on the regular ASR provider."""

import asyncio
import contextlib
import io
import time
import wave
from array import array
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from gigaam_transcriber import live_pause_session as module
from gigaam_transcriber.live_pause_session import (
    PauseCommitSession,
    PauseCommitSettings,
    _otsu,
)
from tests.test_live_hints_ws import expect_close, make_app
from tests.test_live_stream_ws import OPT_IN, PATH, audio, authenticate, receive_json_within, start

SAMPLE_RATE = 16000
NO_DRAFTS = {"preview_interval": 3600.0}  # tests of commits alone: never a draft


def speech(seconds: float, seed: int = 1, level: float = 0.2) -> bytes:
    """White noise at ``level`` RMS: -14 dBFS by default, indistinguishable from speech by level."""
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal(round(seconds * SAMPLE_RATE)) * level * 32767
    return samples.astype("<i2").tobytes()


def hush(seconds: float, seed: int = 2) -> bytes:
    return speech(seconds, seed=seed, level=0.0005)  # about -66 dBFS: a room, not digital silence


def silence(seconds: float) -> bytes:
    return b"\x00\x00" * round(seconds * SAMPLE_RATE)


def wav_seconds(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav)) as handle:
        return handle.getnframes() / handle.getframerate()


def decoder(log: list[float], reply=None):
    """A provider that notes the length of what it got and answers with it, in seconds."""

    async def transcribe(wav: bytes) -> str:
        seconds = wav_seconds(wav)
        log.append(seconds)
        return reply(seconds) if reply else f"{seconds:.2f}"

    return transcribe


async def wait_until(predicate, seconds: float = 2.0) -> None:
    """Let the session work until ``predicate()`` holds; fails instead of hanging."""
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "the session did not get there in time"
        await asyncio.sleep(0.005)


class Harness:
    def __init__(self, transcribe, *, tags=(1,), max_total_bytes=None, **settings) -> None:
        self.sent: list[dict] = []
        self.commits: list[tuple] = []
        self.failures: list[tuple] = []

        async def send(message: dict) -> None:
            self.sent.append(message)

        async def on_commit(tag, text, start, end, covered):
            self.commits.append((tag, text, start, end, covered))

        async def on_failure(code, message):
            self.failures.append((code, message))

        self.session = PauseCommitSession(
            list(tags),
            transcribe,
            send=send,
            on_commit=on_commit,
            on_failure=on_failure,
            max_total_bytes=max_total_bytes,
            settings=PauseCommitSettings(**settings),
        )
        self.seq = dict.fromkeys(tags, 0)

    @property
    def source(self):
        return self.session._sources[1]

    def frames(
        self, seconds: float, pcm: bytes, *, tag: int = 1, packet: float = 0.1
    ) -> list[bytes]:
        """``[u32 LE seq][PCM16]`` packets of ``packet`` seconds (the router strips the source tag)."""
        step = round(packet * SAMPLE_RATE) * 2
        data = pcm[: round(seconds * SAMPLE_RATE) * 2]
        out = []
        for offset in range(0, len(data), step):
            out.append(self.seq[tag].to_bytes(4, "little") + data[offset : offset + step])
            self.seq[tag] += 1
        return out

    async def push(self, *chunks: tuple[float, bytes]) -> None:
        """Feed ``(seconds, pcm)`` pieces as 100 ms packets and let the session catch up."""
        for seconds, pcm in chunks:
            for frame in self.frames(seconds, pcm):
                self.session.accept("mic", frame)
                await self.source.queue.join()
        await asyncio.sleep(0.02)

    async def barrier(self, kind: str) -> None:
        self.session.submit(kind)
        if self.session._latest is not None:
            await asyncio.gather(self.session._latest, return_exceptions=True)

    def of_type(self, kind: str) -> list[dict]:
        return [message for message in self.sent if message["type"] == kind]


@contextlib.asynccontextmanager
async def session_for(transcribe, **settings):
    harness = Harness(transcribe, **settings)
    await harness.session.start()
    try:
        yield harness
    finally:
        await harness.session.aclose()


def quiet_session(transcribe):
    """A session whose drafts are never due: only commits are observed."""
    return session_for(transcribe, **NO_DRAFTS)


# ── settings ──────────────────────────────────────────────────────────────────


def test_settings_from_env_defaults_clamps_and_rejects_inverted_range(monkeypatch):
    for name in (
        "LIVE_ASR_PREVIEW_INTERVAL",
        "LIVE_ASR_MIN_PAUSE_MS",
        "LIVE_ASR_MAX_SEGMENT_MS",
        "LIVE_ASR_MIN_RANGE_DB",
    ):
        monkeypatch.delenv(name, raising=False)
    assert PauseCommitSettings.from_env() == PauseCommitSettings()

    monkeypatch.setenv("LIVE_ASR_PREVIEW_INTERVAL", "abc")  # not a number: the default stays
    monkeypatch.setenv("LIVE_ASR_MIN_PAUSE_MS", "50")  # too short to be a commit point
    monkeypatch.setenv("LIVE_ASR_MAX_SEGMENT_MS", "999999")  # never hold audio that long
    assert PauseCommitSettings.from_env() == PauseCommitSettings(
        preview_interval=1.0, min_pause_ms=200, max_segment_ms=15000
    )

    with pytest.raises(ValueError, match="must exceed"):
        PauseCommitSettings(max_segment_ms=2000, min_segment_ms=2000)


def test_mode_pauses_needs_no_sidecar_and_still_honours_the_canary(monkeypatch):
    from gigaam_transcriber.live_stream_client import MODE_PAUSES, MODE_STREAM, SidecarSettings

    monkeypatch.setenv("LIVE_ASR_MODE", " Pauses ")
    monkeypatch.delenv("LIVE_ASR_CANARY_USER_ID", raising=False)
    settings = SidecarSettings.from_env()
    assert settings.mode == MODE_PAUSES and settings.eligible("anyone")

    monkeypatch.setenv("LIVE_ASR_CANARY_USER_ID", "u1")
    settings = SidecarSettings.from_env()
    assert settings.eligible("u1") and not settings.eligible("u2")

    monkeypatch.setenv("LIVE_ASR_MODE", "sideways")  # unknown: the window decoder only
    settings = SidecarSettings.from_env()
    assert settings.mode == "window" and not settings.eligible("u1")
    assert MODE_STREAM == "stream" and MODE_PAUSES == "pauses"


# ── level and threshold ───────────────────────────────────────────────────────


def test_otsu_splits_quiet_from_loud():
    split, quiet_mean, loud_mean = _otsu(np.array([-66.0] * 100 + [-14.0] * 80))
    assert quiet_mean < split <= loud_mean and loud_mean - quiet_mean > 40
    assert _otsu(np.array([], dtype=np.float32)) == (module.LEVEL_FLOOR_DB,) * 3
    assert _otsu(np.full(50, -40.0)) == (-40.0, -40.0, -40.0)  # one class, no split


@pytest.mark.asyncio
async def test_threshold_follows_the_recording_and_is_never_an_absolute_level():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        await harness.push((0.4, silence(0.4)))
        assert harness.source.threshold is None  # half a second of levels is awaited
        await harness.push((0.4, silence(0.4)))
        assert (
            harness.source.threshold == module.SILENCE_CEILING_DB
        )  # no signal: every frame is quiet
        assert harness.source.speech_frames == 0 and log == []

    async with quiet_session(decoder(log)) as harness:
        await harness.push(
            (1.0, speech(1.0, level=0.02)), (1.0, hush(1.0))
        )  # -34 dBFS against -66 dBFS
        assert -66.0 < harness.source.threshold < -34.0  # relative to this recording
        assert harness.source.speech_frames == 100  # the room is not speech
        await harness.barrier("pause")
        assert harness.commits == [(1, "1.25", 0.0, 1.25, -1)]

    async with quiet_session(decoder(log)) as harness:
        await harness.push((1.0, speech(1.0, seed=3, level=0.0005)))  # flat room noise: one class
        assert harness.source.threshold is None  # no range: no pause can be told, nothing is quiet
        assert harness.source.speech_frames == 100

    # a quiet, distant speaker (-38 dBFS against -60 dBFS of room tone): an absolute "quieter than
    # -50 dBFS is silence" rule would have called half of it silence
    async with quiet_session(decoder(log)) as harness:
        await harness.push(
            (1.0, speech(1.0, seed=4, level=0.0126)), (1.0, speech(1.0, seed=5, level=0.001))
        )
        assert -60.0 < harness.source.threshold < -38.0
        assert harness.source.speech_frames == 100


# ── commits ───────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_commits_in_the_middle_of_a_pause_once_the_piece_is_long_enough():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        await harness.push((2.5, speech(2.5)), (0.4, hush(0.4)))
        assert harness.commits == []  # 400 ms of pause: not yet
        await harness.push((0.2, hush(0.2)))
        assert harness.commits == [(1, "2.75", 0.0, 2.75, -1)]  # 2.5 s + half of the 500 ms pause
        assert log == [2.75]  # decoded exactly once, as one piece

        await harness.push((2.5, speech(2.5, seed=6)), (0.6, hush(0.6)))
        # the second half of the previous pause leads the piece, as in offline splitting
        assert harness.commits[1:] == [(1, "3.10", 2.75, 5.85, -1)]
        assert harness.sent == []  # no draft was shown, so nothing to withdraw


@pytest.mark.asyncio
async def test_long_silence_commits_a_short_utterance_instead_of_holding_it():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        await harness.push((0.5, speech(0.5)), (1.4, hush(1.4)))
        assert harness.commits == []  # short piece: 1.4 s of pause is not yet "the speaker stopped"
        await harness.push((0.2, hush(0.2)))
        assert harness.commits == [(1, "0.75", 0.0, 0.75, -1)]


@pytest.mark.asyncio
async def test_cap_cuts_in_the_middle_of_a_pause_that_runs_into_it():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        await harness.push((7.7, speech(7.7)), (0.4, hush(0.4)))
        assert harness.commits == [
            (1, "7.85", 0.0, 7.85, -1)
        ]  # the pause began at 7.7 s: half of what is there
        assert len(harness.source.frame_db) == 25  # its other half waits with what comes next

        await harness.push((2.0, speech(2.0, seed=6)), (0.6, hush(0.6)))
        assert harness.commits[1:] == [(1, "2.50", 7.85, 10.35, -1)]


@pytest.mark.asyncio
async def test_cap_cut_without_a_pause_takes_the_quietest_frame_of_the_last_five_seconds():
    async with quiet_session(decoder([])) as harness:
        session, source = harness.session, harness.source
        source.frame_db = array("f", [-20.0] * 800)
        source.quiet = bytearray(800)
        session._sync_state(source)
        assert session._cap_cut(source) == 300  # flat and loud: the start of the window

        source.frame_db[650:660] = array("f", [-30.0] * 10)  # a dip, but not flagged as quiet
        assert session._cap_cut(source) == 650

        source.frame_db = array("f", [-20.0] * 800)
        source.quiet[100:130] = b"\x01" * 30  # a pause, but not where the cap looks
        session._sync_state(source)
        assert session._cap_cut(source) == 300

        source.quiet[786:800] = b"\x01" * 14  # a pause running into the cap: its middle
        session._sync_state(source)
        assert session._cap_cut(source) == 793


@pytest.mark.asyncio
async def test_buffers_without_speech_are_dropped_at_the_cap_never_decoded():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        await harness.push(
            (8.4, silence(8.4)), (8.4, speech(8.4, level=0.0002))
        )  # zeros, then -74 dBFS
        assert log == []  # 16.8 s without a word: two cap drops, no provider call
        assert harness.commits == [] and harness.failures == []
        assert 0 < len(harness.source.frame_db) < 120  # only the tail since the last drop


@pytest.mark.asyncio
async def test_loud_noise_without_pauses_is_cut_at_its_quietest_recent_frame_and_decodes_to_nothing():
    log: list[float] = []
    loud = speech(8.4, level=0.05)  # -26 dBFS: one class, so no frame is quiet
    pcm = (
        loud[:208000] + speech(0.1, seed=9, level=0.02) + loud[211200:]
    )  # a softer 100 ms at 6.5 s
    async with quiet_session(decoder(log, reply=lambda seconds: "")) as harness:
        await harness.push((8.4, pcm))
        assert len(log) == 1 and 6.5 <= log[0] < 6.6  # level alone cannot tell it from speech
        assert harness.commits == [] and harness.sent == []


@pytest.mark.asyncio
async def test_packets_are_reassembled_across_frame_boundaries():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        frames = harness.frames(2.6, speech(2.6), packet=0.0605)  # 60.5 ms: frames straddle packets
        for frame in frames[:10]:
            harness.session.accept("mic", frame)
            await harness.source.queue.join()
        assert (len(harness.source.frame_db), len(harness.source.rest)) == (
            60,
            160,
        )  # 20 samples carried over
        for frame in frames[10:]:
            harness.session.accept("mic", frame)
            await harness.source.queue.join()
        await asyncio.sleep(0.02)
        assert log == [] and len(harness.source.frame_db) == 260  # no pause yet, nothing lost

        for frame in harness.frames(
            0.5, hush(0.5), packet=0.005
        ):  # 5 ms: a fraction of a frame each
            harness.session.accept("mic", frame)
            await harness.source.queue.join()
        await asyncio.sleep(0.02)
        assert (len(harness.source.frame_db), len(harness.source.rest)) == (
            25,
            0,
        )  # 310 frames - the 285 cut
        assert harness.commits == [(1, "2.85", 0.0, 2.85, -1)]


@pytest.mark.asyncio
async def test_failed_decode_keeps_the_audio_and_retries_after_a_cooldown(monkeypatch, caplog):
    monkeypatch.setattr(module, "RETRY_COOLDOWN_SECONDS", 0.3)
    attempts: list[float] = []
    state = {"down": True}

    async def transcribe(wav: bytes) -> str:
        attempts.append(wav_seconds(wav))
        if state["down"]:
            raise RuntimeError("provider down")
        return "привет"

    async with quiet_session(transcribe) as harness:
        with caplog.at_level("WARNING", logger=module.logger.name):
            await harness.push((2.5, speech(2.5)), (0.6, hush(0.6)))
        assert attempts == [2.75] and harness.commits == []  # nothing lost, nothing invented
        assert "audio kept" in caplog.text
        assert len(harness.source.frame_db) == 310

        state["down"] = False
        await asyncio.sleep(0.35)
        await harness.push((0.1, hush(0.1)))
        assert harness.commits == [(1, "привет", 0.0, 2.75, -1)]  # the same cut, the tail kept
        assert attempts == [2.75, 2.75] and harness.failures == []


@pytest.mark.asyncio
async def test_a_hopeless_buffer_is_bounded_after_repeated_failures(monkeypatch, caplog):
    monkeypatch.setattr(
        module, "RETRY_COOLDOWN_SECONDS", 30.0
    )  # no retry before the cap comes again
    calls = []

    async def transcribe(wav: bytes) -> str:
        calls.append(wav_seconds(wav))
        raise RuntimeError("provider down")

    async with quiet_session(transcribe) as harness:
        with caplog.at_level("ERROR", logger=module.logger.name):
            await harness.push((24.5, speech(24.5)), (0.6, hush(0.6)))
        assert calls and harness.commits == []
        assert len(harness.source.frame_db) < 200  # bounded: the oldest audio was let go
        assert "dropped" in caplog.text and harness.failures == []


@pytest.mark.asyncio
async def test_far_field_speech_below_minus_50_dbfs_is_committed_not_dropped():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        # a distant speaker: -56 dBFS against -80 dBFS of room tone
        await harness.push(
            (2.5, speech(2.5, level=0.0016)), (0.6, speech(0.6, seed=2, level=0.0001))
        )
        assert harness.commits == [(1, "2.75", 0.0, 2.75, -1)]
        assert harness.source.threshold < -56.0


@pytest.mark.asyncio
async def test_short_dips_are_not_pauses_and_clicks_are_not_speech():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        # 100 ms of room tone inside the speech at 2.5 s, then more speech, then a real pause
        await harness.push((4.1, speech(2.5) + hush(0.1) + speech(1.5, seed=6)), (0.6, hush(0.6)))
        assert harness.commits == [(1, "4.35", 0.0, 4.35, -1)]  # one piece: the dip was closed

    calls: list[float] = []
    async with quiet_session(decoder(calls)) as harness:
        await harness.push((8.4, silence(1.0) + speech(0.05, seed=7) + silence(7.35)))
        assert (
            calls == [] and harness.commits == []
        )  # 50 ms of noise at 1.0 s is an island, not a phrase


# ── drafts ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_drafts_replace_each_other_and_the_commit_says_which_they_covered():
    log: list[float] = []
    async with session_for(decoder(log), preview_interval=0.2) as harness:
        await harness.push((2.0, speech(2.0)))
        await asyncio.sleep(0.3)
        first = harness.of_type("preview")
        assert len(first) == 1 and first[0]["replace"] is True and first[0]["epoch"] == 0
        assert first[0]["source"] == 1
        assert first[0]["words"] == [{"n": 0, "text": "2.00", "start": 0.0, "end": 2.0}]

        await harness.push((0.5, speech(0.5, seed=6)))
        await asyncio.sleep(0.3)
        drafts = harness.of_type("preview")
        assert [message["words"][0]["text"] for message in drafts] == [
            "2.00",
            "2.50",
        ]  # re-read, not appended
        assert [message["words"][0]["n"] for message in drafts] == [0, 1]
        assert drafts[1]["words"][0]["start"] == 0.0 and drafts[1]["words"][0]["end"] == 2.5

        await asyncio.sleep(0.25)
        assert len(harness.of_type("preview")) == 2  # unchanged audio: no repeated draft

        await harness.push((0.6, hush(0.6)))
        assert harness.commits == [(1, "2.75", 0.0, 2.75, 1)]  # the client drops words n <= 1
        await asyncio.sleep(0.25)
        assert len(harness.of_type("preview")) == 2  # a committed buffer has no draft

        await harness.push((2.0, speech(2.0, seed=7)))
        await wait_until(lambda: len(harness.of_type("preview")) >= 3)
        third = harness.of_type("preview")[2]
        assert (
            third["words"][0]["n"] == 2 and third["words"][0]["text"] == "2.35"
        )  # numbers are never reused
        await harness.push((0.6, hush(0.6)))
        assert harness.commits[1:] == [(1, "2.60", 2.75, 5.35, 2)]
        assert (
            log[:2] == [2.0, 2.5] and log.count(2.75) == 1 and log[-1] == 2.6
        )  # one decode per piece


@pytest.mark.asyncio
async def test_a_draft_needs_speech_and_half_a_second_of_audio():
    log: list[float] = []
    async with session_for(decoder(log), preview_interval=0.2) as harness:
        await harness.push((1.0, silence(1.0)))
        await asyncio.sleep(0.3)
        assert harness.of_type("preview") == [] and log == []  # a second of audio, not a word

        await harness.push((0.3, speech(0.3, level=0.02)))
        await asyncio.sleep(0.3)
        drafts = harness.of_type("preview")
        assert [message["words"][0]["text"] for message in drafts] == [
            "1.30"
        ]  # what will be committed
        assert drafts[0]["words"][0]["start"] == 0.0 and drafts[0]["words"][0]["end"] == 1.3


# ── provider calls never block the packet loop ───────────────────────────────


@pytest.mark.asyncio
async def test_pause_during_a_commit_decode_commits_the_piece_once():
    """A barrier that arrives while the commit's decode runs waits for it instead of repeating it."""
    gate = asyncio.Event()

    async def transcribe(wav: bytes) -> str:
        await gate.wait()
        return f"{wav_seconds(wav):.2f}"

    async with quiet_session(transcribe) as harness:
        feeding = asyncio.create_task(harness.push((2.75, speech(2.0) + hush(0.75))))
        await wait_until(lambda: harness.source.inflight is not None)  # the commit is being decoded
        await feeding  # the client stops sending before it pauses; the decode is still gated
        harness.session.submit("pause")
        await asyncio.sleep(0.02)  # ... and the barrier is now waiting behind it
        gate.set()
        await asyncio.gather(harness.session._latest, return_exceptions=True)
        assert harness.commits == [(1, "2.25", 0.0, 2.25, -1)]
        assert [message["type"] for message in harness.sent] == ["paused"]
        assert harness.failures == [] and len(harness.source.frame_db) == 0


@pytest.mark.asyncio
async def test_a_draft_being_decoded_when_pause_arrives_is_not_shown():
    """No draft may reach the client once its audio was committed without any draft being shown."""
    gate = asyncio.Event()
    calls = 0

    async def transcribe(wav: bytes) -> str:
        nonlocal calls
        calls += 1
        await gate.wait()
        return f"{wav_seconds(wav):.2f}"

    async with session_for(transcribe, preview_interval=0.2) as harness:
        await harness.push((2.0, speech(2.0)))
        await wait_until(lambda: harness.source.inflight is not None)  # a draft is being decoded
        harness.session.submit("pause")
        barrier = harness.session._latest
        assert barrier is not None
        await asyncio.sleep(0.05)
        assert not barrier.done() and calls == 1, "the barrier flushed behind the draft's back"
        gate.set()
        await asyncio.gather(barrier, return_exceptions=True)
        assert harness.of_type("preview") == []
        assert harness.commits == [(1, "2.00", 0.0, 2.0, -1)]
        assert [message["type"] for message in harness.sent] == ["paused"]


@pytest.mark.asyncio
async def test_a_slow_decoder_does_not_starve_the_packet_queue():
    """Packets keep being taken while the provider thinks: no overflow, nothing lost."""

    async def transcribe(wav: bytes) -> str:
        await asyncio.sleep(0.3)  # fifteen 100 ms packets per decode; the queue holds ten
        return f"{wav_seconds(wav):.2f}"

    async with quiet_session(transcribe) as harness:
        for frame in harness.frames(6.0, speech(2.0) + hush(4.0)):
            harness.session.accept("mic", frame)
            await asyncio.sleep(0.02)  # five times real time
        await wait_until(lambda: harness.source.total_samples == 6 * SAMPLE_RATE)
        await harness.barrier("stop")
        assert harness.failures == []
        assert harness.commits == [(1, "2.25", 0.0, 2.25, -1)]
        assert harness.source.queue.qsize() == 0 and not harness.source.buf


@pytest.mark.asyncio
async def test_stop_from_paused_commits_what_a_failed_flush_kept():
    """``pause`` while the provider is down keeps the audio; ``stop`` must not lose it silently."""
    up = False

    async def transcribe(wav: bytes) -> str:
        if not up:
            raise RuntimeError("provider down")
        return f"{wav_seconds(wav):.2f}"

    async with quiet_session(transcribe) as harness:
        await harness.push((2.5, speech(2.5)))
        await harness.barrier("pause")  # no pause in the audio: only the flush could commit
        assert harness.commits == [] and harness.failures == []
        assert [message["type"] for message in harness.sent] == ["paused"]
        assert len(harness.source.frame_db) == 250
        up = True
        await harness.barrier("stop")  # without a resume in between
        assert harness.commits == [(1, "2.50", 0.0, 2.5, -1)]
        assert [message["type"] for message in harness.sent] == ["paused", "stopped"]
        assert not harness.source.frame_db


# ── barriers and protocol ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_pause_flushes_rejects_audio_until_resume_and_stop_flushes_again():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        await harness.push((2.0, speech(2.0)), (0.3, hush(0.3)))
        await harness.barrier("pause")
        assert harness.commits == [
            (1, "2.25", 0.0, 2.25, -1)
        ]  # the buffer minus half of the trailing pause
        assert harness.sent == [{"type": "paused", "epoch": 0}]
        assert not harness.session.accepting_audio

        harness.session.accept("mic", harness.seq[1].to_bytes(4, "little") + speech(0.1))
        await asyncio.sleep(0.02)
        assert [code for code, _ in harness.failures] == ["audio_gap"]  # never silently replayed

    async with quiet_session(decoder(log)) as harness:
        await harness.push((2.0, speech(2.0)))
        await harness.barrier("pause")
        assert [message["type"] for message in harness.sent] == ["paused"]
        assert harness.commits == [(1, "2.00", 0.0, 2.0, -1)]

        harness.seq[1] = 0  # a new epoch restarts every sequence
        await harness.barrier("resume")
        assert harness.sent[-1] == {"type": "resumed", "epoch": 1}
        assert harness.session.accepting_audio
        await harness.push((1.0, speech(1.0, seed=6)))
        await harness.barrier("stop")
        assert harness.sent[-1] == {"type": "stopped", "epoch": 1}
        assert harness.commits[1:] == [(1, "1.00", 2.0, 3.0, -1)]
        assert harness.session.flow == "stopped" and not harness.session.accepting_audio

        harness.session.submit("resume")  # stopped is final
        await asyncio.sleep(0.02)
        assert harness.sent[-1]["type"] == "stopped" and harness.session.flow == "stopped"


@pytest.mark.asyncio
async def test_queue_overflow_and_sequence_gaps_end_the_session():
    log: list[float] = []
    async with quiet_session(decoder(log)) as harness:
        for frame in harness.frames(2.0, speech(2.0))[: module.MAX_QUEUED_PACKETS + 2]:
            harness.session.accept("mic", frame)  # nobody drains: the queue must fill
        await asyncio.sleep(0.02)
        assert [code for code, _ in harness.failures] == ["overflow"]
        assert not harness.session.accepting_audio and log == []

    async with quiet_session(decoder(log)) as harness:
        await harness.push((0.3, speech(0.3)))
        harness.seq[1] += 7  # a packet was lost
        harness.session.accept("mic", harness.frames(0.1, speech(0.1))[0])
        await asyncio.sleep(0.02)
        assert [code for code, _ in harness.failures] == ["audio_gap"]
        assert "sequence gap" in harness.failures[0][1]


@pytest.mark.asyncio
async def test_total_audio_cap_and_malformed_frames_are_refused():
    harness = Harness(decoder([]), max_total_bytes=7000, **NO_DRAFTS)
    await harness.session.start()
    try:
        harness.session.accept("mic", b"\x00" * 3)  # shorter than a sequence number
        await asyncio.sleep(0.02)
        assert harness.failures[0][0] == "audio_gap"
    finally:
        await harness.session.aclose()

    harness = Harness(decoder([]), max_total_bytes=7000, **NO_DRAFTS)
    await harness.session.start()
    try:
        harness.session.accept("mic", (0).to_bytes(4, "little") + b"\x01\x00" * 1600)
        harness.session.accept(
            "mic", (1).to_bytes(4, "little") + b"\x01\x00" * 1600
        )  # 6408 bytes so far
        await asyncio.sleep(0.02)
        assert harness.failures == []
        harness.session.accept("mic", (2).to_bytes(4, "little") + b"\x01\x00" * 1600)  # 9612 > 7000
        await asyncio.sleep(0.02)
        assert [code for code, _ in harness.failures] == ["overflow"]
        assert "cumulative audio cap" in harness.failures[0][1]
    finally:
        await harness.session.aclose()


@pytest.mark.asyncio
async def test_aclose_cancels_everything_without_a_report():
    async with quiet_session(decoder([])) as harness:
        await harness.push((0.3, speech(0.3)))
        loop_task = harness.source.task
        pending = asyncio.CancelledError()
        assert await harness.session.aclose(pending) is pending
        assert loop_task.done() and harness.failures == []


@pytest.mark.asyncio
async def test_aclose_hands_back_a_repeated_host_cancellation_while_a_failure_report_is_pending():
    """A host cancelled again while close waits for a failure's last word gets that cancellation
    back as ``pending``: raised out of aclose(), it would skip the router's channel shutdown."""
    gate = asyncio.Event()
    seen: list[tuple] = []

    async def on_failure(code, message):
        seen.append((code, message))
        await gate.wait()  # the client is slow to take the error

    harness = Harness(decoder([]), **NO_DRAFTS)
    harness.session._on_failure = on_failure
    await harness.session.start()
    try:
        harness.session._fail("audio_gap", "probe")
        reporting = harness.session._reporting
        assert reporting is not None
        await asyncio.sleep(0.02)  # the report is blocked on the client
        closing = asyncio.create_task(harness.session.aclose())
        await asyncio.sleep(0.02)  # ... and close is waiting for it
        closing.cancel("host shutdown")
        await asyncio.sleep(0.02)
        assert not closing.cancelled(), "aclose() let the second cancellation escape"
        assert isinstance(closing.result(), asyncio.CancelledError)
        assert harness.session._reporting is None and not reporting.done()
        _, still_pending = await asyncio.wait({reporting}, timeout=0.01)
        assert reporting in still_pending  # only the gate releases it
    finally:
        gate.set()
        await harness.session.aclose()
    await asyncio.wait({reporting})  # the report the close had to leave running ends by itself
    assert seen == [("audio_gap", "probe")] and reporting.done()


@pytest.mark.asyncio
async def test_pause_with_two_sources_settles_the_commit_and_discards_the_other_draft():
    """With a commit of one source and a draft of the other in flight the barrier waits for both:
    each source is committed exactly once and the draft being decoded is never shown."""
    commit_gate, draft_gate = asyncio.Event(), asyncio.Event()
    log: list[float] = []

    async def transcribe(wav: bytes) -> str:
        seconds = wav_seconds(wav)
        log.append(seconds)
        if len(log) == 1:
            await draft_gate.wait()  # the tab's draft
        if seconds >= 2.2:
            await commit_gate.wait()  # the mic's commit
        return f"{seconds:.2f}"

    async with session_for(transcribe, tags=(1, 2)) as harness:
        second = harness.session._sources[2]
        for frame in harness.frames(1.0, speech(1.0, seed=3), tag=2):
            second.next_preview_at = 0.0  # the draft tick falls on every packet
            harness.session.accept("tab", frame)
            await second.queue.join()
        await wait_until(lambda: second.inflight is not None)  # the tab's draft is being decoded
        await harness.push((2.75, speech(2.0) + hush(0.75)))
        await wait_until(lambda: harness.source.inflight is not None)  # ... and the mic's commit
        harness.session.submit("pause")
        await asyncio.sleep(0.02)  # the barrier is now waiting behind both calls
        barrier = harness.session._latest
        assert barrier is not None
        commit_gate.set()  # the mic's commit returns while the tab's draft is still being decoded
        await asyncio.sleep(0.02)
        assert not barrier.done(), "the barrier gave up waiting for the tab's draft"
        draft_gate.set()
        await asyncio.gather(barrier, return_exceptions=True)
        assert sorted(harness.commits) == [(1, "2.25", 0.0, 2.25, -1), (2, "1.00", 0.0, 1.0, -1)]
        assert harness.of_type("preview") == [] and harness.sent[-1]["type"] == "paused"
        assert harness.failures == [] and log == [0.5, 2.25, 1.0]


@pytest.mark.asyncio
async def test_a_barrier_that_outlives_its_budget_fails_the_session_and_leaks_nothing(monkeypatch):
    """The barrier's budget bounds the client's wait: a provider call that outlives it ends the
    session with provider_error, its late result is dropped and no task is left behind."""
    monkeypatch.setattr(module, "BARRIER_TIMEOUT_SECONDS", 0.3)

    async def transcribe(wav: bytes) -> str:
        await asyncio.sleep(1.0)  # well past the barrier's budget
        return f"{wav_seconds(wav):.2f}"

    async with quiet_session(transcribe) as harness:
        await harness.push((2.75, speech(2.0) + hush(0.75)))
        assert harness.source.inflight is not None  # the commit decode the barrier will wait for
        harness.session.submit("pause")
        await wait_until(lambda: harness.failures, seconds=3.0)
        assert harness.failures == [("provider_error", "pause barrier timed out after 0.3s")]
        assert harness.session._flushing is False and not harness.session.accepting_audio
        await asyncio.sleep(1.0)  # the decode the barrier gave up on returns to a closed session
        assert harness.commits == [] and harness.source.inflight is None
        assert [
            task for task in asyncio.all_tasks() if task.get_name().startswith("lh-pause")
        ] == []


@pytest.mark.asyncio
async def test_aclose_during_a_flush_decode_cancels_the_decode_and_never_commits():
    """A disconnect while a barrier's flush is decoding returns at once: the decode (the barrier's
    own, so no call is in flight) is cancelled, nothing is committed into the closed session and
    no barrier task is left behind."""
    gate = asyncio.Event()
    calls = 0

    async def transcribe(wav: bytes) -> str:
        nonlocal calls
        calls += 1
        if calls > 1:
            await gate.wait()  # only the flush's decode waits
        return f"{wav_seconds(wav):.2f}"

    async with quiet_session(transcribe) as harness:
        await harness.push((3.5, speech(2.0) + hush(0.5) + speech(1.0, seed=3)))
        assert harness.commits == [(1, "2.25", 0.0, 2.25, -1)] and harness.source.inflight is None
        harness.session.submit("pause")
        await wait_until(lambda: harness.session._flushing and calls == 2)  # the flush is decoding
        barrier = harness.session._latest
        assert barrier is not None and harness.source.inflight is None
        pending = asyncio.CancelledError()
        assert await harness.session.aclose(pending) is pending
        await asyncio.sleep(0.05)
        assert barrier.done() and harness.session._flushing is False
        assert harness.commits == [(1, "2.25", 0.0, 2.25, -1)] and harness.failures == []
        gate.set()


# ── through the WebSocket, with no sidecar at all ─────────────────────────────


def words_by_length(wav: bytes) -> str:
    return " ".join(["слово"] * round(wav_seconds(wav)))


@pytest.fixture
def pauses_env(monkeypatch):
    monkeypatch.setenv("LIVE_ASR_MODE", "pauses")
    monkeypatch.delenv("LIVE_ASR_CANARY_USER_ID", raising=False)
    monkeypatch.setenv("LIVE_ASR_ENDPOINT", "ws://127.0.0.1:9/internal")  # nothing listens there
    monkeypatch.setenv("LIVE_ASR_PREVIEW_INTERVAL", "0.2")
    monkeypatch.setenv("LIVE_ASR_MIN_PAUSE_MS", "500")
    monkeypatch.setenv("LIVE_ASR_MIN_SEGMENT_MS", "2000")
    monkeypatch.setenv("LIVE_ASR_MAX_SEGMENT_MS", "8000")


def send_audio(ws, pcm: bytes, *, source: int = 1, seq: int = 0, pace: float = 0.012) -> int:
    """Stream ``pcm`` as 100 ms packets at roughly real time; returns the next sequence number."""
    for offset in range(0, len(pcm), 3200):
        audio(ws, source, seq, pcm[offset : offset + 3200])
        seq += 1
        time.sleep(pace)
    return seq


def unseq(message: dict) -> dict:
    """The router stamps every outgoing frame with ``seq``; compare the payload alone."""
    return {key: value for key, value in message.items() if key != "seq"}


def until_within(ws, kind: str, seconds: float = 5.0) -> list[dict]:
    events = []
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        assert remaining > 0, (
            f"no {kind} within {seconds}s (got {[event['type'] for event in events]})"
        )
        event = receive_json_within(ws, remaining)
        assert event["type"] != "error", event
        events.append(event)
        if event["type"] == kind:
            return events


def test_ws_pause_commits_on_the_regular_provider_without_a_sidecar(pauses_env, monkeypatch):
    app = make_app(monkeypatch)
    app.state.adapter.transcribe_wav = AsyncMock(side_effect=words_by_length)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False)  # negotiated although no sidecar is reachable
        seq = send_audio(ws, speech(2.5))
        time.sleep(0.25)  # the first draft is due
        seq = send_audio(ws, speech(0.5, seed=6), seq=seq)
        seq = send_audio(ws, hush(0.7), seq=seq)
        events = until_within(ws, "transcript")
        drafts = [event for event in events if event["type"] == "preview"]
        assert drafts and all(event["replace"] is True for event in drafts)
        assert drafts[-1]["source"] == 1 and drafts[-1]["words"][-1]["text"].startswith("слово")
        committed = events[-1]
        assert committed["text"] == " ".join(["слово"] * 3)  # a 3.25 s piece
        assert committed["speaker"] == "user" and committed["source"] == 1
        assert committed["start"] == pytest.approx(0.0) and committed["end"] == pytest.approx(3.25)
        assert committed["covered_word_n"] == drafts[-1]["words"][-1]["n"]

        ws.send_json({"type": "pause"})
        assert unseq(until_within(ws, "paused")[-1]) == {"type": "paused", "epoch": 0}
        ws.send_json({"type": "resume"})
        assert unseq(until_within(ws, "resumed")[-1]) == {"type": "resumed", "epoch": 1}
        send_audio(ws, speech(1.0, seed=7), seq=0)
        ws.send_json({"type": "stop"})
        stopped = until_within(ws, "stopped")
        assert [event["text"] for event in stopped if event["type"] == "transcript"] == ["слово"]
        assert unseq(stopped[-1]) == {"type": "stopped", "epoch": 1}
    app.state.adapter.process_chunk_bytes.assert_not_awaited()  # never the window decoder
    assert app.state.adapter.transcribe_wav.await_count >= 3  # at least one draft and two commits


def test_ws_pause_mode_is_not_offered_to_a_user_outside_the_canary(pauses_env, monkeypatch):
    monkeypatch.setenv("LIVE_ASR_CANARY_USER_ID", "someone-else")
    app = make_app(monkeypatch)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        ws.send_json({"type": "session_config", "template_key": "negotiation"})
        assert "audio_protocols" not in ws.receive_json()  # the window decoder stays the only path
        ws.send_json(OPT_IN)
        assert ws.receive_json()["code"] == "stream_unavailable"
        expect_close(ws, 4420)
    app.state.adapter.transcribe_wav.assert_not_called()


def test_ws_a_failed_draft_or_commit_decode_is_not_a_lost_session(pauses_env, monkeypatch):
    monkeypatch.setattr(module, "RETRY_COOLDOWN_SECONDS", 0.05)
    app = make_app(monkeypatch)
    calls = []

    async def flaky(wav: bytes) -> str:
        calls.append(wav_seconds(wav))
        if len(calls) == 1:  # the first draft finds the provider down
            raise RuntimeError("provider down")
        return words_by_length(wav)

    app.state.adapter.transcribe_wav = AsyncMock(side_effect=flaky)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False)
        seq = send_audio(ws, speech(2.5))
        time.sleep(0.3)
        seq = send_audio(ws, hush(0.7), seq=seq)
        events = until_within(ws, "transcript")
        assert events[-1]["text"] == " ".join(["слово"] * 3)
    assert (
        len(calls) >= 2 and 1.0 <= calls[0] < 2.75
    )  # the failed call was a draft, the commit came after


def test_ws_pause_mode_survives_a_provider_that_stays_down(pauses_env, monkeypatch):
    monkeypatch.setattr(module, "RETRY_COOLDOWN_SECONDS", 0.05)
    app = make_app(monkeypatch)
    app.state.adapter.transcribe_wav = AsyncMock(side_effect=RuntimeError("provider down"))
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        start(ws, hints_enabled=False)
        seq = send_audio(ws, speech(2.5))
        time.sleep(0.3)
        seq = send_audio(ws, hush(0.7), seq=seq)
        time.sleep(0.3)
        assert app.state.adapter.transcribe_wav.await_count >= 2  # drafts and the commit were tried
        ws.send_json({"type": "pause"})
        assert unseq(until_within(ws, "paused")[-1]) == {
            "type": "paused",
            "epoch": 0,
        }  # the barrier still answers
        ws.send_json({"type": "stop"})
        assert unseq(until_within(ws, "stopped")[-1]) == {"type": "stopped", "epoch": 0}


def test_ws_an_inverted_segment_range_is_stream_unavailable_not_a_crash(pauses_env, monkeypatch):
    monkeypatch.setenv("LIVE_ASR_MIN_SEGMENT_MS", "5000")
    monkeypatch.setenv("LIVE_ASR_MAX_SEGMENT_MS", "3000")
    app = make_app(monkeypatch)
    with TestClient(app) as client, client.websocket_connect(PATH) as ws:
        authenticate(ws)
        ws.send_json(OPT_IN)
        assert ws.receive_json()["code"] == "stream_unavailable"  # a setting fault, not a 1011
        expect_close(ws, 4420)
