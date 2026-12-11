import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from maibot_qq_voice_call.config import AudioSection, QQVoiceCallConfig, TTSSection
from maibot_qq_voice_call.orchestrator import CallOrchestrator
from maibot_qq_voice_call.providers.tts_dashscope import (
    DashScopeRealtimeTTS,
    TTSPlaybackHandle,
    TTSPlaybackInterrupted,
)


@pytest.mark.asyncio
async def test_playback_process_uses_configured_jitter_buffer(monkeypatch) -> None:
    captured: list[str] = []
    sentinel = SimpleNamespace()

    async def fake_create_subprocess_exec(*args, **kwargs):
        captured.extend(args)
        return sentinel

    monkeypatch.setattr(
        "maibot_qq_voice_call.providers.tts_dashscope.asyncio.create_subprocess_exec",
        fake_create_subprocess_exec,
    )
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.config = TTSSection(playback_latency_ms=80)
    tts.audio = AudioSection()

    result = await tts._spawn_playback_process()

    assert result is sentinel
    assert "--latency-msec=80" in captured


@pytest.mark.asyncio
async def test_playback_process_keeps_safe_latency_floor(monkeypatch) -> None:
    captured: list[str] = []

    async def fake_create_subprocess_exec(*args, **kwargs):
        captured.extend(args)
        return SimpleNamespace()

    monkeypatch.setattr(
        "maibot_qq_voice_call.providers.tts_dashscope.asyncio.create_subprocess_exec",
        fake_create_subprocess_exec,
    )
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.config = TTSSection(playback_latency_ms=0)
    tts.audio = AudioSection()

    await tts._spawn_playback_process()

    assert "--latency-msec=20" in captured


@pytest.mark.asyncio
async def test_playback_completion_waits_for_queued_audio() -> None:
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.state_lock = asyncio.Lock()
    tts.config = TTSSection(playback_latency_ms=0)
    tts.generation = 3
    tts.playback_future = asyncio.get_running_loop().create_future()
    tts.first_audio_future = asyncio.get_running_loop().create_future()
    tts.response_started_at = 1.0
    tts.playback_until = time.monotonic() - 1.0

    await tts._complete_playback(3, tts.playback_future)

    assert tts.playback_future is None
    assert tts.first_audio_future is None
    assert tts.response_started_at == 0.0


@pytest.mark.asyncio
async def test_interrupt_marks_started_playback_incomplete() -> None:
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.state_lock = asyncio.Lock()
    tts.generation = 1
    tts.receiver_task = None
    tts.playback_process = None
    tts.websocket = None
    tts.ready_future = None
    tts.first_audio_future = asyncio.get_running_loop().create_future()
    tts.first_audio_future.set_result(0.2)
    playback_future = asyncio.get_running_loop().create_future()
    tts.playback_future = playback_future
    tts.response_active = True
    tts.response_started_at = 1.0
    tts.playback_until = time.monotonic() + 1.0
    tts.status = SimpleNamespace(tts_connected=True)

    await tts._disconnect_locked(interrupted=True)

    with pytest.raises(TTSPlaybackInterrupted):
        await playback_future


@pytest.mark.asyncio
async def test_orchestrator_does_not_commit_interrupted_tts_as_spoken() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    completion = asyncio.get_running_loop().create_future()
    completion.set_exception(TTSPlaybackInterrupted())
    orchestrator.tts = SimpleNamespace(
        start=AsyncMock(
            return_value=TTSPlaybackHandle(
                first_audio_seconds=0.25,
                completion=completion,
            )
        )
    )

    assert await orchestrator.speak("这句话只播放了一部分") is False
    assert orchestrator.status.last_tts_seconds == 0.25


@pytest.mark.asyncio
async def test_failed_old_turn_does_not_disconnect_rewarmed_connection() -> None:
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.turn_lock = asyncio.Lock()
    tts.state_lock = asyncio.Lock()
    tts.connection_lock = asyncio.Lock()
    tts.config = TTSSection(playback_latency_ms=0)
    tts.response_active = False
    tts.playback_future = None
    tts.playback_until = 0.0
    tts._ensure_connected = AsyncMock()
    tts._disconnect_locked = AsyncMock()

    replacement_first_audio = asyncio.get_running_loop().create_future()
    replacement_playback = asyncio.get_running_loop().create_future()

    async def fail_after_rewarm(_payload) -> None:
        tts.first_audio_future = replacement_first_audio
        tts.playback_future = replacement_playback
        raise RuntimeError("old connection failed")

    tts.websocket = SimpleNamespace(closed=False, send_json=fail_after_rewarm)

    with pytest.raises(RuntimeError, match="old connection failed"):
        await tts.start("测试")

    tts._disconnect_locked.assert_not_awaited()
    replacement_first_audio.cancel()
    replacement_playback.cancel()


@pytest.mark.asyncio
async def test_tts_prebuffers_initial_chunks_before_writing_to_pacat() -> None:
    import base64
    import json

    from aiohttp import WSMsgType

    class FakeStdin:
        def __init__(self) -> None:
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> None:
            self.writes.append(data)

        async def drain(self) -> None:
            return None

    class FakeWS:
        def __init__(self, payloads: list[dict[str, object]]) -> None:
            self._payloads = payloads

        def __aiter__(self):
            return self

        async def __anext__(self):
            if not self._payloads:
                raise StopAsyncIteration
            return SimpleNamespace(
                type=WSMsgType.TEXT,
                data=json.dumps(self._payloads.pop(0)),
            )

    tts = object.__new__(DashScopeRealtimeTTS)
    tts.state_lock = asyncio.Lock()
    tts.config = TTSSection(sample_rate=24000, playback_latency_ms=100, gain_db=0.0)
    tts.status = SimpleNamespace(tts_connected=True)
    tts.closed = True
    tts.keep_warm = False
    tts.generation = 1
    tts.ready_future = asyncio.get_running_loop().create_future()
    tts.ready_future.set_result(None)
    tts.first_audio_future = asyncio.get_running_loop().create_future()
    tts.playback_future = asyncio.get_running_loop().create_future()
    tts.response_active = True
    tts.response_started_at = time.perf_counter()
    tts.playback_started_at = 0.0
    tts.total_audio_seconds = 0.0
    tts.playback_until = 0.0

    # 100ms at 24kHz s16le = 4800 bytes. Send two 3000B chunks (~62.5ms each) + done.
    chunk = b"\x01\x00" * 1500
    encoded = base64.b64encode(chunk).decode("ascii")
    ws = FakeWS(
        [
            {"type": "response.audio.delta", "delta": encoded},
            {"type": "response.audio.delta", "delta": encoded},
            {"type": "response.done"},
        ]
    )
    stdin = FakeStdin()
    proc = SimpleNamespace(stdin=stdin)

    await tts._receive_events(ws, proc, 1)

    # First two chunks must be coalesced into a single 6000B burst (+ 40ms tail pad).
    assert len(stdin.writes) == 2
    assert len(stdin.writes[0]) == 6000
    assert len(stdin.writes[1]) == int(24000 * 2 * 0.04)
    assert tts.first_audio_future.done()
