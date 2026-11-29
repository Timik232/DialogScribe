import asyncio
import sys
from collections.abc import Callable
from contextlib import contextmanager
from itertools import cycle
from pathlib import Path
from threading import Event, get_ident
from time import monotonic, sleep
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect, WebSocketState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services/live-asr"))
try:
    from live_asr.asgi import LiveServer, StreamError, create_app
    from live_asr.core import NativeWord, Recognizer, StreamSession
finally:
    sys.path.pop(0)

URL = "/internal/v1/stream"
PCM = b"\x34\x12"


class ScriptedRecognizer:
    def __init__(self, feed=None):
        self.packets = []
        self.calls = []
        self.flushes = 0
        self.feed_script = feed

    def feed(self, pcm):
        self.calls.append(get_ident())
        self.packets.append(pcm)
        if self.feed_script:
            return self.feed_script(pcm)
        return [NativeWord("repeat", 0, 10)] if len(self.packets) == 1 else []

    def flush(self):
        self.calls.append(get_ident())
        self.flushes += 1
        return [NativeWord(" repeat", 0, 10)]

    def reset(self):
        self.calls.append(get_ident())


def wait_for(predicate):
    deadline = monotonic() + 3
    while not predicate():
        assert monotonic() < deadline, "condition did not become true"
        sleep(0.005)


@contextmanager
def serve(loader: Callable[[], Callable[[], Recognizer]], **kwargs):
    with TestClient(create_app(loader, **kwargs)) as client:
        yield client


def ready(client):
    response = client.get("/healthz")
    assert response.json() == {"ready": response.status_code == 200}
    return response.status_code == 200


def opened(ws):
    reply = ws.receive_json()
    assert reply == {"type": "ready", "stream_id": reply["stream_id"]}
    assert UUID(reply["stream_id"]).version == 4
    return reply["stream_id"]


def closes(ws, code):
    with pytest.raises(WebSocketDisconnect) as exc:
        ws.receive_json()
    assert exc.value.code == code


def error(ws, code):
    assert ws.receive_json() == {"type": "error", "code": code}
    closes(ws, 4413)


def refused(client):
    with client.websocket_connect(URL) as ws:
        assert ws.receive_json() == {"type": "refused", "reason": "capacity"}
        closes(ws, 4429)


def test_health_waits_for_warmup():
    warm = Event()

    def load():
        assert warm.wait(3)
        return ScriptedRecognizer

    with serve(load) as client:
        try:
            assert client.get("/healthz").status_code == 503
            refused(client)
        finally:
            warm.set()
        wait_for(lambda: ready(client))


def test_slow_warmup_is_not_bounded_by_the_inference_timeout():
    warm = Event()
    exit_codes = []

    def load():
        assert warm.wait(3)
        return ScriptedRecognizer

    with serve(
        load, inference_timeout=0.05, watchdog_grace=0.05, exit_process=exit_codes.append
    ) as client:
        try:
            sleep(0.4)
            assert exit_codes == []
            assert not ready(client)
        finally:
            warm.set()
        wait_for(lambda: ready(client))


def test_two_sources_interleave_on_one_thread_and_disconnect_releases_slot():
    trace = []

    def load():
        trace.append(("warm", get_ident()))

        def make():
            trace.append(("open", get_ident()))

            def feed(pcm):
                text = pcm.decode("ascii")
                trace.append((text, get_ident()))
                return [NativeWord(text, 0, 1)]

            return ScriptedRecognizer(feed)

        return make

    with serve(load) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as a:
            a_id = opened(a)
            with client.websocket_connect(URL) as b:
                assert opened(b) != a_id
                refused(client)
                for i in range(3):
                    for ws, label in [(a, "aa"), (b, "bb")]:
                        ws.send_bytes(label.encode("ascii"))
                        words = ws.receive_json()["words"]
                        assert words == [{"n": i, "text": label, "start": 0.0, "end": (i + 1) / 16000}]
            with client.websocket_connect(URL) as replacement:
                opened(replacement)
    assert len({thread for _, thread in trace}) == 1
    assert [what for what, _ in trace if what in ("aa", "bb")] == ["aa", "bb"] * 3


def test_flush_emits_tail_then_single_done_without_empty_delta():
    native = ScriptedRecognizer()
    with serve(lambda: lambda: native) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as ws:
            opened(ws)
            ws.send_bytes(PCM * 1600)
            assert ws.receive_json() == {"type": "delta", "words": [
                {"n": 0, "text": "repeat", "start": 0.0, "end": 0.1},
            ]}
            ws.send_bytes(PCM)
            ws.send_json({"type": "flush"})
            ws.send_json({"type": "flush"})
            assert ws.receive_json() == {"type": "delta", "words": [
                {"n": 1, "text": " repeat", "start": 0.0, "end": 1601 / 16000},
            ]}
            assert ws.receive_json() == {"type": "done", "samples": 1601, "words": 2}
            closes(ws, 1000)
    assert native.flushes == 1
    assert native.packets == [PCM * 1600, PCM]


def test_never_fed_flush_skips_native_flush():
    native = ScriptedRecognizer()
    with serve(lambda: lambda: native) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as ws:
            opened(ws)
            ws.send_json({"type": "flush"})
            assert ws.receive_json() == {"type": "done", "samples": 0, "words": 0}
            closes(ws, 1000)
    assert native.flushes == 0


@pytest.mark.parametrize("frame", [b"", b"x", b"x" * 3202, "garbage", "[]", '{"type":"other"}'])
def test_bad_frame_rejected_before_feed(frame):
    native = ScriptedRecognizer()
    with serve(lambda: lambda: native) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as ws:
            opened(ws)
            (ws.send_bytes if isinstance(frame, bytes) else ws.send_text)(frame)
            error(ws, "bad_frame")
    assert not native.calls


def test_ping_keeps_an_idle_reservation_alive_without_touching_the_recognizer():
    native = ScriptedRecognizer()
    with serve(lambda: lambda: native, idle_timeout=0.05) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as ws:
            opened(ws)
            for _ in range(8):
                sleep(0.02)
                ws.send_json({"type": "ping"})
            ws.send_json({"type": "flush"})
            assert ws.receive_json() == {"type": "done", "samples": 0, "words": 0}
            closes(ws, 1000)
    assert not native.calls


def test_ping_does_not_change_word_or_sample_accounting():
    native = ScriptedRecognizer(feed=lambda pcm: [NativeWord("repeat", 0, 10)])
    with serve(lambda: lambda: native) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as ws:
            opened(ws)
            ws.send_bytes(PCM)
            first = ws.receive_json()["words"]
            assert [(w["n"], w["end"]) for w in first] == [(0, 1 / 16000)]
            ws.send_json({"type": "ping"})
            ws.send_bytes(PCM)
            second = ws.receive_json()["words"]
            assert [(w["n"], w["end"]) for w in second] == [(1, 2 / 16000)]
            ws.send_json({"type": "flush"})
            tail = ws.receive_json()["words"]
            assert [(w["n"], w["end"]) for w in tail] == [(2, 2 / 16000)]
            assert ws.receive_json() == {"type": "done", "samples": 2, "words": 3}
            closes(ws, 1000)
    assert native.packets == [PCM, PCM]
    assert native.flushes == 1


def test_idle_is_terminal():
    with serve(lambda: ScriptedRecognizer, idle_timeout=0.03) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as ws:
            opened(ws)
            error(ws, "idle")


def test_provider_exception_is_terminal_private_and_releases_slot(caplog):
    def fail(_):
        raise ValueError("PRIVATE TRANSCRIPT")

    with serve(lambda: lambda: ScriptedRecognizer(fail)) as client:
        wait_for(lambda: ready(client))
        with client.websocket_connect(URL) as companion, client.websocket_connect(URL) as ws:
            opened(companion)
            opened(ws)
            ws.send_bytes(PCM)
            error(ws, "provider_error")
            with client.websocket_connect(URL) as replacement:
                opened(replacement)
    assert "PRIVATE TRANSCRIPT" not in caplog.text


@pytest.mark.parametrize("watchdog_fires", [False, True])
def test_stuck_worker_invalidates_both_sources_then_recovers_or_exits(watchdog_fires):
    entered, release, exited = Event(), Event(), Event()
    exit_codes = []
    calls = []

    def stall(pcm):
        calls.append(pcm)
        if pcm == PCM:
            entered.set()
            assert release.wait(4)
        return [NativeWord("late" if pcm == PCM else "fresh", 0, 1)]

    def exit_process(code):
        exit_codes.append(code)
        exited.set()

    with serve(lambda: lambda: ScriptedRecognizer(stall), inference_timeout=0.2,
               watchdog_grace=0.12 if watchdog_fires else 2, exit_process=exit_process) as client:
        try:
            wait_for(lambda: ready(client))
            with client.websocket_connect(URL) as a, client.websocket_connect(URL) as b:
                opened(a)
                opened(b)
                a.send_bytes(PCM)
                assert entered.wait(2)
                # A normal in-flight inference keeps the sidecar ready; it goes
                # not-ready only once the inference deadline has passed.
                wait_for(lambda: not ready(client))
                b.send_bytes(b"bb")
                error(a, "inference_timeout")
                error(b, "inference_timeout")
            refused(client)
            assert not ready(client)
            assert calls == [PCM]
            if watchdog_fires:
                assert exited.wait(2)
                assert len(exit_codes) == 1 and exit_codes[0] != 0
        finally:
            release.set()
        if not watchdog_fires:
            wait_for(lambda: ready(client))
            assert not exited.is_set()
            with client.websocket_connect(URL) as fresh:
                opened(fresh)
                fresh.send_bytes(b"cc")
                assert fresh.receive_json()["words"][0]["text"] == "fresh"


class StubSocket:
    application_state = WebSocketState.CONNECTED

    def __init__(self, frames=(), block_error=False):
        self.frames = iter(frames)
        self.block_error = block_error
        self.gate = None
        self.sent = []
        self.close_codes = []

    async def accept(self):
        pass

    async def receive(self):
        if self.gate is not None:
            await self.gate.wait()
        try:
            return next(self.frames)
        except StopIteration:
            await asyncio.Event().wait()

    async def send_json(self, message):
        self.sent.append(message)
        if self.block_error and message["type"] == "error":
            await asyncio.Event().wait()

    async def close(self, code):
        self.close_codes.append(code)


async def until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), 2)


async def start_server(**kwargs):
    server = LiveServer(
        lambda: ScriptedRecognizer,
        idle_timeout=120,
        inference_timeout=5,
        watchdog_grace=5,
        exit_process=lambda code: None,
        **kwargs,
    )
    server.start()
    await until(lambda: server.ready)
    return server


def test_shutdown_closes_an_open_stream_with_1012_within_a_second():
    async def scenario():
        server = await start_server()
        ws = StubSocket()
        handler = asyncio.create_task(server.open_stream(ws))
        await until(lambda: ws.sent)
        await server.stop()
        await asyncio.wait_for(handler, 1)
        assert ws.close_codes == [1012]

    asyncio.run(scenario())


def test_frame_landing_with_the_stall_wake_still_yields_inference_timeout():
    async def scenario():
        server = await start_server()
        ws = StubSocket([{"type": "websocket.receive", "bytes": PCM}])
        ws.gate = asyncio.Event()
        handler = asyncio.create_task(server.open_stream(ws))
        await until(lambda: ws.sent)
        stream = next(iter(server.streams.values()))
        server.stalled = object()
        stream.failed = "inference_timeout"
        ws.gate.set()
        stream.interrupt(StreamError("inference_timeout"))
        await asyncio.wait_for(handler, 1)
        assert [m["type"] for m in ws.sent] == ["ready", "error"]
        assert ws.sent[-1] == {"type": "error", "code": "inference_timeout"}
        assert ws.close_codes == [4413]

    asyncio.run(scenario())


def test_lease_is_free_while_the_error_close_handshake_is_pending():
    async def scenario():
        server = await start_server()
        ws = StubSocket([{"type": "websocket.receive", "text": "garbage"}], block_error=True)
        handler = asyncio.create_task(server.open_stream(ws))
        await until(lambda: any(m["type"] == "error" for m in ws.sent))
        assert server.streams == {}
        replacement = StubSocket()
        second = asyncio.create_task(server.open_stream(replacement))
        await until(lambda: replacement.sent)
        assert replacement.sent[0]["type"] == "ready"
        handler.cancel()
        second.cancel()
        await asyncio.gather(handler, second, return_exceptions=True)
        await server.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("kind, boundary", [("hard", 1_920_000), ("quiet", 36_800)])
def test_reset_splits_exactly_and_preserves_order_across_packetizations(kind, boundary):
    class ResetRecognizer(ScriptedRecognizer):
        def __init__(self):
            super().__init__()
            self.samples = 0
            self.reset_offsets = []

        def feed(self, pcm):
            first = not self.samples
            self.packets.append(pcm)
            self.samples += len(pcm) // 2
            if first:
                return [NativeWord("first", 0, 0)]
            return []

        def reset(self):
            self.reset_offsets.append(self.samples)

    source = PCM * (boundary + 123) if kind == "hard" else PCM * 160 + b"\0\0" * 37440
    for sizes in [(1600,), (1, 499, 1579, 11, 1600, 803, 1271, 37)]:
        native = ResetRecognizer()
        session = StreamSession(native)
        output = []
        offset = 0
        for count in cycle(sizes):
            if offset >= len(source):
                break
            output.extend(session.feed(source[offset:offset + count * 2]))
            offset += count * 2
        output.extend(session.flush())
        assert native.reset_offsets == [boundary]
        assert b"".join(native.packets) == source
        assert native.flushes == 2
        assert [word["n"] for word in output] == [0, 1, 2]
        assert [word["start"] for word in output] == [0, 0, boundary / 16000]
        assert [word["end"] for word in output] == [0, min(10, boundary / 16000), len(source) / 32000]


def test_silence_before_first_word_does_not_reset():
    native = ScriptedRecognizer(lambda _: [])
    session = StreamSession(native)
    for _ in range(30):
        assert session.feed(b"\0" * 3200) == []
    assert native.flushes == 0
