import array
import asyncio
import logging
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from maibot_qq_voice_call.audio import AudioSegmenter, frame_dbfs
from maibot_qq_voice_call.chat import MaiBotPhoneChat
from maibot_qq_voice_call.config import (
    ASRSection,
    AudioSection,
    BridgeSection,
    ChatSection,
    QQVoiceCallConfig,
    TTSSection,
)
from maibot_qq_voice_call.models import CallerContext, RuntimeStatus
from maibot_qq_voice_call.orchestrator import CallOrchestrator
from maibot_qq_voice_call.providers.asr_dashscope import DashScopeRealtimeASR
from maibot_qq_voice_call.providers.tts_dashscope import (
    DashScopeRealtimeTTS,
    TTSPlaybackHandle,
    TTSPlaybackInterrupted,
)
from maibot_qq_voice_call.text import WAIT_TOKEN, estimate_spoken_prefix


def _make_tone_frame(amplitude: int, sample_count: int = 480) -> bytes:
    return array.array("h", [amplitude] * sample_count).tobytes()


@pytest.mark.asyncio
async def test_wait_for_bridge_ready_retries_until_bridge_recovers() -> None:
    config = QQVoiceCallConfig(
        bridge=BridgeSection(reconnect_initial_seconds=0.01, reconnect_max_seconds=0.02)
    )
    orchestrator = CallOrchestrator(SimpleNamespace(), config, logging.getLogger(__name__))
    health_results = iter([False, False, True])
    orchestrator.bridge = SimpleNamespace(
        health=AsyncMock(side_effect=lambda: next(health_results))
    )

    ok = await orchestrator._wait_for_bridge_ready()

    assert ok is True
    assert orchestrator.bridge.health.await_count == 3
    assert orchestrator.status.last_error == ""


@pytest.mark.asyncio
async def test_monitor_calls_degrades_and_recovers_bridge_readiness() -> None:
    config = QQVoiceCallConfig(
        bridge=BridgeSection(
            poll_interval_seconds=0.005,
            reconnect_initial_seconds=0.005,
            reconnect_max_seconds=0.01,
        )
    )
    orchestrator = CallOrchestrator(SimpleNamespace(), config, logging.getLogger(__name__))
    ready_states: list[bool] = []

    async def on_ready(state: bool) -> None:
        ready_states.append(state)

    orchestrator._ready_callback = on_ready
    orchestrator.status.ready = True

    calls = iter(
        [
            RuntimeError("down-1"),
            RuntimeError("down-2"),
            RuntimeError("down-3"),
            {"phase": "idle", "inviteAt": ""},
        ]
    )

    async def current_call():
        nxt = next(calls)
        if isinstance(nxt, Exception):
            raise nxt
        orchestrator.stop_event.set()
        return nxt

    orchestrator.bridge = SimpleNamespace(current_call=current_call)
    await orchestrator.monitor_calls()

    assert ready_states == [False, True]
    assert orchestrator.status.ready is True


@pytest.mark.asyncio
async def test_tts_retries_once_on_recoverable_session_expired_error() -> None:
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.turn_lock = asyncio.Lock()
    tts.state_lock = asyncio.Lock()
    tts.connection_lock = asyncio.Lock()
    tts.config = TTSSection(playback_latency_ms=0, retry_on_session_error=True)
    tts.logger = logging.getLogger(__name__)
    tts.closed = False
    tts.keep_warm = True
    tts.response_active = False
    tts.playback_future = None
    tts.first_audio_future = None
    tts.playback_until = 0.0
    tts.playback_started_at = 0.0
    tts.total_audio_seconds = 0.0
    tts._ensure_connected = AsyncMock()

    async def fake_disconnect(*, interrupted: bool = False) -> None:
        tts.response_active = False
        tts.playback_future = None
        tts.first_audio_future = None
        tts.playback_until = 0.0

    tts._disconnect_locked = AsyncMock(side_effect=fake_disconnect)

    attempts = 0

    async def send_json(payload) -> None:
        nonlocal attempts
        if payload["type"] == "input_text_buffer.append":
            attempts += 1
            if attempts == 1:
                raise RuntimeError(
                    "DashScope 实时 TTS 返回错误: "
                    '{"code": "invalid_request_error", "message": "session_expired"}'
                )
        elif payload["type"] == "input_text_buffer.commit":
            assert tts.first_audio_future is not None
            tts.first_audio_future.set_result(0.12)

    tts.websocket = SimpleNamespace(closed=False, send_json=send_json)

    handle = await tts.start("重连测试")

    assert attempts == 2
    assert handle.first_audio_seconds == 0.12
    tts._disconnect_locked.assert_awaited_once()
    handle.completion.cancel()


@pytest.mark.asyncio
async def test_tts_idle_release_disconnects_when_no_call_is_active() -> None:
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.connection_lock = asyncio.Lock()
    tts.state_lock = asyncio.Lock()
    tts.config = TTSSection(playback_latency_ms=0, idle_disconnect_seconds=0.02)
    tts.logger = logging.getLogger(__name__)
    tts.closed = False
    tts.keep_warm = False
    tts.response_active = False
    tts.playback_future = None
    tts.playback_until = 0.0
    tts.websocket = SimpleNamespace(closed=False)
    tts.playback_process = None
    tts.idle_task = None
    tts._disconnect_locked = AsyncMock()

    tts.set_call_active(False)
    await asyncio.sleep(0.05)

    tts._disconnect_locked.assert_awaited_once()


def test_tts_gain_lut_matches_reference_soft_limiter() -> None:
    tts = object.__new__(DashScopeRealtimeTTS)
    tts.config = TTSSection(gain_db=8.0)
    raw_samples = array.array("h", [-32768, -16000, -1000, 0, 1000, 12000, 32767])
    out = array.array("h")
    out.frombytes(tts.gain_pcm16(raw_samples.tobytes()))

    gain = 10 ** (8.0 / 20)
    knee = 10 ** (-6.0 / 20)
    ceiling = 10 ** (-1.0 / 20)
    for sample, actual in zip(raw_samples, out, strict=True):
        amplified = sample / 32768 * gain
        sign = -1 if amplified < 0 else 1
        magnitude = abs(amplified)
        if magnitude > knee:
            width = ceiling - knee
            magnitude = knee + width * math.tanh((magnitude - knee) / width)
        expected = max(-32768, min(32767, round(sign * min(magnitude, ceiling) * 32767)))
        assert actual == expected


def test_asr_dynamic_corpus_deduplicates_and_skips_placeholder() -> None:
    asr = object.__new__(DashScopeRealtimeASR)
    asr.config = ASRSection(corpus_hint="MaiBot NapCat QQ")

    asr.set_corpus_terms(("BotTest", "妈妈", "用户", "QQ", "BotTest"))

    assert asr.corpus_text == "MaiBot NapCat QQ BotTest 妈妈"


@pytest.mark.asyncio
async def test_chat_warns_on_empty_response_and_respects_greeting_max_tokens(caplog) -> None:
    class EmptyLLM:
        def __init__(self) -> None:
            self.last_request = None

        async def generate(self, **kwargs):
            self.last_request = kwargs
            return {"success": True, "response": ""}

    llm = EmptyLLM()
    chat = MaiBotPhoneChat(
        SimpleNamespace(llm=llm),
        ChatSection(max_tokens=512, greeting_max_tokens=256),
        logging.getLogger("test.chat.empty"),
    )
    chat.reset(CallerContext(uin="123456", recent_message_count=1))

    with caplog.at_level(logging.WARNING, logger="test.chat.empty"):
        reply = await chat.ask("你好")
        greeting = await chat.generate_greeting()

    assert reply == WAIT_TOKEN
    assert greeting == WAIT_TOKEN
    assert llm.last_request["max_tokens"] == 256
    assert any("返回空响应" in rec.message for rec in caplog.records)


@pytest.mark.asyncio
async def test_ringing_phase_prefetches_caller_context_and_warms_providers() -> None:
    config = QQVoiceCallConfig(bridge=BridgeSection(poll_interval_seconds=0.005))
    orchestrator = CallOrchestrator(SimpleNamespace(), config, logging.getLogger(__name__))
    orchestrator.prepare_caller_context = AsyncMock(
        side_effect=lambda invite, call: setattr(orchestrator, "context_active_invite", invite)
    )
    orchestrator.greet = AsyncMock()
    orchestrator.tts = SimpleNamespace(
        warm_for_call=Mock(),
        set_call_active=Mock(),
        stop=AsyncMock(),
    )
    orchestrator.streaming_asr = SimpleNamespace(
        set_corpus_terms=Mock(),
        warm_for_call=Mock(),
        set_call_active=Mock(),
    )

    phases = iter(
        [
            {"phase": "ringing", "inviteAt": "inv-99", "callerUin": "200000001"},
            {"phase": "connected", "inviteAt": "inv-99", "callerUin": "200000001"},
        ]
    )

    async def current_call():
        item = next(phases)
        if item["phase"] == "connected":
            orchestrator.stop_event.set()
        return item

    orchestrator.bridge = SimpleNamespace(current_call=current_call)
    await orchestrator.monitor_calls()
    await asyncio.sleep(0.01)

    orchestrator.prepare_caller_context.assert_awaited_once()
    assert orchestrator.tts.warm_for_call.call_count >= 1
    assert orchestrator.streaming_asr.warm_for_call.call_count >= 1
    orchestrator.greet.assert_awaited_once_with("inv-99")


@pytest.mark.asyncio
async def test_opt_in_filler_filter_and_incomplete_merge() -> None:
    config = QQVoiceCallConfig(
        chat=ChatSection(
            filter_filler_transcripts=True,
            merge_incomplete_seconds=0.2,
        )
    )
    orchestrator = CallOrchestrator(SimpleNamespace(), config, logging.getLogger(__name__))
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "inv-1"
    orchestrator.chat.ask = AsyncMock(return_value="明白了")
    orchestrator.speak = AsyncMock(return_value=True)

    await orchestrator._handle_transcript("嗯……")
    orchestrator.chat.ask.assert_not_awaited()
    assert orchestrator.status.ignored_utterance_count == 1

    await orchestrator._handle_transcript("因为")
    orchestrator.chat.ask.assert_not_awaited()

    await orchestrator._handle_transcript("外面下雨了")
    orchestrator.chat.ask.assert_awaited_once_with("因为 外面下雨了")


@pytest.mark.asyncio
async def test_interrupted_reply_reconciles_spoken_prefix_into_history() -> None:
    config = QQVoiceCallConfig(chat=ChatSection(reconcile_interrupted_replies=True))
    orchestrator = CallOrchestrator(SimpleNamespace(), config, logging.getLogger(__name__))
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "inv-2"
    orchestrator.chat.ask = AsyncMock(return_value="今天下午我们可以一起去喝杯咖啡顺便散步。")

    completion = asyncio.get_running_loop().create_future()
    completion.set_exception(TTSPlaybackInterrupted(played_seconds=1.2, total_seconds=2.4))
    orchestrator.tts = SimpleNamespace(
        start=AsyncMock(
            return_value=TTSPlaybackHandle(
                first_audio_seconds=0.15,
                completion=completion,
            )
        )
    )

    await orchestrator._handle_transcript("下午干嘛")

    assert len(orchestrator.call_turns) == 1
    assert "被插话打断" in orchestrator.call_turns[0].assistant_text
    assert orchestrator.chat._history[-1]["role"] == "assistant"
    assert "被插话打断" in orchestrator.chat._history[-1]["content"]


def test_estimate_spoken_prefix_boundaries() -> None:
    assert estimate_spoken_prefix("测试一下说话截断功能", 0.1, 2.0) == ""
    prefix = estimate_spoken_prefix("测试一下说话截断功能", 1.0, 2.0)
    assert prefix.startswith("测试一下说")
    assert prefix.endswith("…")
    assert estimate_spoken_prefix("完整说完", 2.0, 2.0) == "完整说完"


@pytest.mark.asyncio
async def test_audio_segmenter_boosts_barge_in_threshold_during_tts_playback(monkeypatch) -> None:
    # Quiet echo frame ~ -41 dBFS (above base -48 dBFS threshold, below -48 + 10 = -38 dBFS)
    # Loud caller frame ~ -18 dBFS (above boosted threshold)
    echo_frame = _make_tone_frame(300)
    loud_frame = _make_tone_frame(4000)
    silent_frame = _make_tone_frame(0)
    assert -44.0 < frame_dbfs(echo_frame) < -39.0
    assert frame_dbfs(loud_frame) > -20.0

    # Feed 25 echo frames while TTS is playing -> should NOT trigger barge-in
    frames = [echo_frame] * 25 + [silent_frame] * 5

    class FakeStdout:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        async def readexactly(self, n: int) -> bytes:
            if not self._chunks:
                stop_event.set()
                raise asyncio.CancelledError()
            return self._chunks.pop(0)

    barge_in_called = asyncio.Event()

    async def on_barge_in() -> None:
        barge_in_called.set()

    stop_event = asyncio.Event()
    active = asyncio.Event()
    active.set()
    queue: asyncio.Queue = asyncio.Queue(maxsize=3)
    segmenter = AudioSegmenter(
        AudioSection(
            barge_in_speech_frames=5,
            barge_in_threshold_boost_db=10.0,
            end_of_speech_frames=4,
        ),
        RuntimeStatus(),
        logging.getLogger(__name__),
        on_speech_started=on_barge_in,
        is_tts_playing=lambda: True,
    )

    fake_proc = SimpleNamespace(
        stdout=FakeStdout(frames),
        stderr=None,
        returncode=0,
        terminate=Mock(),
        kill=Mock(),
        wait=AsyncMock(),
    )
    monkeypatch.setattr(segmenter, "_start_process", AsyncMock(return_value=fake_proc))

    with pytest.raises(asyncio.CancelledError):
        await segmenter.run(active, queue, stop_event)
    assert not barge_in_called.is_set()

    # Now feed loud caller frames while TTS is playing -> MUST trigger barge-in
    stop_event.clear()
    fake_proc_loud = SimpleNamespace(
        stdout=FakeStdout([loud_frame] * 12),
        stderr=None,
        returncode=0,
        terminate=Mock(),
        kill=Mock(),
        wait=AsyncMock(),
    )
    monkeypatch.setattr(segmenter, "_start_process", AsyncMock(return_value=fake_proc_loud))
    with pytest.raises(asyncio.CancelledError):
        await segmenter.run(active, queue, stop_event)
    await asyncio.sleep(0.01)
    assert barge_in_called.is_set()
