"""Unit tests for Realtime Omni speech-to-speech engine, nickname cleaning, and group memory."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import WSMsgType

from maibot_qq_voice_call.config import (
    AudioSection,
    MemorySection,
    QQVoiceCallConfig,
    RealtimeSection,
)
from maibot_qq_voice_call.memory import CallArchive, CallMemoryWriter, CallTurn
from maibot_qq_voice_call.models import CallerContext
from maibot_qq_voice_call.orchestrator import CallOrchestrator
from maibot_qq_voice_call.providers.omni_dashscope import (
    DashScopeRealtimeOmni,
    OmniResponseHandle,
)
from maibot_qq_voice_call.text import sanitize_speaker_name


def test_sanitize_speaker_name_strips_prank_join_suffix() -> None:
    raw = "群友乙邀请“性感小魅魔”加入群聊，点击欢迎"
    assert sanitize_speaker_name(raw) == "群友乙"
    assert sanitize_speaker_name("Alice") == "Alice"
    assert sanitize_speaker_name("邀请“路人”加入群聊", fallback="群友1234") == "群友1234"
    assert len(sanitize_speaker_name("这是一个非常非常非常非常长的群昵称")) <= 12


@pytest.mark.asyncio
async def test_group_memory_write_sets_string_group_name_and_top_level_routing() -> None:
    routed: list[dict] = []

    async def fake_route_message(gateway_name, message, **kwargs):
        routed.append(message)
        return True

    ctx = SimpleNamespace(
        llm=SimpleNamespace(
            generate=AsyncMock(
                return_value={
                    "success": True,
                    "response": json.dumps(
                        {
                            "summary": "群里聊了语音插件测试和音色调整。",
                            "facts": [],
                        }
                    ),
                }
            )
        ),
        gateway=SimpleNamespace(route_message=fake_route_message),
        chat=SimpleNamespace(open_session=AsyncMock(return_value={"stream_id": "g-stream-1"})),
        maisaka=SimpleNamespace(
            context=SimpleNamespace(append=AsyncMock(return_value={"success": True}))
        ),
    )
    writer = CallMemoryWriter(ctx, MemorySection(), logging.getLogger(__name__))
    archive = CallArchive(
        invite_at="2026-12-10T11:23:18Z",
        caller=CallerContext(
            call_type="group",
            group_id="900000001",
            group_name="",
            name="QQ 群 900000001",
        ),
        turns=(
            CallTurn(
                caller_text="我们来测一下群语音记忆保存",
                assistant_text="没问题，挂断后我记下来。",
                timestamp=time.time(),
                speaker_name="Alice",
            ),
        ),
        started_at=time.time() - 30,
        ended_at=time.time(),
        account_id="1000000001",
        scope="primary",
        persist_group_memory=True,
    )

    result = await writer.write(archive)

    assert result.success is True
    assert result.persisted is True
    assert result.context_appended is True
    assert len(routed) == 1
    assert routed[0]["account_id"] == "1000000001"
    assert routed[0]["scope"] == "primary"
    assert routed[0]["message_info"]["group_info"]["group_id"] == "900000001"
    assert routed[0]["message_info"]["group_info"]["group_name"] == ""
    assert isinstance(routed[0]["message_info"]["group_info"]["group_name"], str)


@pytest.mark.asyncio
async def test_omni_receive_events_prebuffers_audio_and_returns_transcript() -> None:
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

    omni = object.__new__(DashScopeRealtimeOmni)
    omni.state_lock = asyncio.Lock()
    omni.config = RealtimeSection(
        enabled=True,
        output_sample_rate=24000,
        playback_latency_ms=100,
        gain_db=0.0,
    )
    omni.audio = AudioSection()
    omni.status = SimpleNamespace(tts_connected=True)
    omni.closed = True
    omni.keep_warm = False
    omni.generation = 1
    omni.ready_future = asyncio.get_running_loop().create_future()
    omni.ready_future.set_result(None)
    omni.first_audio_future = asyncio.get_running_loop().create_future()
    omni.playback_future = asyncio.get_running_loop().create_future()
    omni.response_active = True
    omni.response_started_at = time.perf_counter()
    omni.playback_started_at = 0.0
    omni.total_audio_seconds = 0.0
    omni.playback_until = 0.0

    chunk = b"\x02\x00" * 1500
    encoded = base64.b64encode(chunk).decode("ascii")
    ws = FakeWS(
        [
            {"type": "response.audio.delta", "delta": encoded},
            {"type": "response.audio_transcript.delta", "delta": "收到，"},
            {"type": "response.audio.delta", "delta": encoded},
            {"type": "response.audio_transcript.done", "transcript": "收到，我在听。"},
            {"type": "response.done"},
        ]
    )
    stdin = FakeStdin()
    proc = SimpleNamespace(stdin=stdin)

    await omni._receive_events(ws, proc, 1)

    assert len(stdin.writes) == 2
    assert len(stdin.writes[0]) == 6000
    assert omni.first_audio_future.done()
    transcript = await asyncio.wait_for(omni.playback_future, timeout=2.0)
    assert transcript == "收到，我在听。"


@pytest.mark.asyncio
async def test_orchestrator_omni_group_turn_records_memory_turn() -> None:
    cfg = QQVoiceCallConfig()
    cfg.realtime.enabled = True
    cfg.group_call.reply_policy = "free_chat"
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        cfg,
        logging.getLogger(__name__),
    )
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "2026-12-10T11:30:00Z"
    orchestrator.caller_context = CallerContext(
        call_type="group",
        group_id="900000001",
        group_name="测试语音群",
    )

    completion: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    completion.set_result("来啦，这回声音顺多了吧！")
    mock_omni = SimpleNamespace(
        respond_to_pcm=AsyncMock(
            return_value=OmniResponseHandle(
                first_audio_seconds=0.45,
                completion=completion,
            )
        ),
        is_playing=lambda: False,
    )
    orchestrator.omni = mock_omni  # type: ignore[assignment]

    fake_wav = b"RIFF" + b"\x00" * 40 + (b"\x01\x00" * 1600)
    await orchestrator._handle_transcript(
        "麦麦现在声音怎么样",
        speaker_name="Alice",
        wav_bytes=fake_wav,
    )

    mock_omni.respond_to_pcm.assert_awaited_once()
    assert len(orchestrator.call_turns) == 1
    assert orchestrator.call_turns[0].speaker_name == "Alice"
    assert orchestrator.call_turns[0].caller_text == "麦麦现在声音怎么样"
    assert orchestrator.call_turns[0].assistant_text == "来啦，这回声音顺多了吧！"


@pytest.mark.asyncio
async def test_orchestrator_omni_smart_group_ingests_background_without_speaking() -> None:
    cfg = QQVoiceCallConfig()
    cfg.realtime.enabled = True
    cfg.group_call.reply_policy = "smart"
    cfg.group_call.wake_words = ["BotTest", "麦麦"]
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        cfg,
        logging.getLogger(__name__),
    )
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "2026-12-10T11:30:00Z"
    orchestrator.caller_context = CallerContext(
        call_type="group",
        group_id="900000001",
        group_name="测试语音群",
    )
    mock_omni = SimpleNamespace(
        respond_to_pcm=AsyncMock(),
        ingest_background_turn=AsyncMock(),
        is_playing=lambda: False,
    )
    orchestrator.omni = mock_omni  # type: ignore[assignment]

    fake_wav = b"RIFF" + b"\x00" * 40 + (b"\x01\x00" * 1600)
    await orchestrator._handle_transcript(
        "我建错管道了建成隔热的了",
        speaker_name="群友乙",
        wav_bytes=fake_wav,
    )

    mock_omni.respond_to_pcm.assert_not_awaited()
    mock_omni.ingest_background_turn.assert_awaited_once_with(
        "群友乙",
        "我建错管道了建成隔热的了",
    )


@pytest.mark.asyncio
async def test_orchestrator_uses_reply_gate_for_group_smart_mode() -> None:
    cfg = QQVoiceCallConfig()
    cfg.realtime.enabled = True
    cfg.group_call.reply_policy = "smart"
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        cfg,
        logging.getLogger(__name__),
    )
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "2026-12-10T11:50:00Z"
    orchestrator.caller_context = CallerContext(
        call_type="group",
        group_id="900000001",
        group_name="测试语音群",
    )
    orchestrator._last_group_reply_at = time.monotonic()  # even inside cooldown!
    mock_omni = SimpleNamespace(
        respond_to_pcm=AsyncMock(),
        ingest_background_turn=AsyncMock(),
        is_playing=lambda: False,
    )
    orchestrator.omni = mock_omni  # type: ignore[assignment]
    orchestrator.reply_gate = SimpleNamespace(
        available=True,
        should_reply=AsyncMock(return_value=False),
    )  # type: ignore[assignment]

    fake_wav = b"RIFF" + b"\x00" * 40 + (b"\x01\x00" * 1600)
    await orchestrator._handle_transcript(
        "我他妈还得拿钢建这个塑料",
        speaker_name="哥们废了",
        wav_bytes=fake_wav,
    )

    orchestrator.reply_gate.should_reply.assert_awaited_once()
    mock_omni.respond_to_pcm.assert_not_awaited()
    mock_omni.ingest_background_turn.assert_awaited_once_with(
        "哥们废了",
        "我他妈还得拿钢建这个塑料",
    )


@pytest.mark.asyncio
async def test_group_context_matches_maibot_person_and_member_nicknames(tmp_path) -> None:
    from maibot_qq_voice_call.config import ChatSection
    from maibot_qq_voice_call.context import CallerContextResolver

    person_db = {
        "200000001": ("p-1", "测试昵称A"),
        "200000002": ("p-2", "Demons"),
    }

    async def fake_get_id(platform: str, uin: str):
        if uin in person_db:
            return {"person_id": person_db[uin][0]}
        return {}

    async def fake_get_value(person_id: str, field: str):
        if field == "person_name":
            for pid, pname in person_db.values():
                if pid == person_id:
                    return pname
        return None

    ctx = SimpleNamespace(
        person=SimpleNamespace(get_id=fake_get_id, get_value=fake_get_value),
        chat=SimpleNamespace(open_session=AsyncMock(return_value={"stream_id": "g-1"})),
        message=SimpleNamespace(
            get_recent=AsyncMock(return_value={"success": True, "messages": []})
        ),
    )
    resolver = CallerContextResolver(ctx, ChatSection())
    snapshot = await resolver.resolve_group(
        {
            "groupId": "900000001",
            "groupName": "测试语音群",
            "participants": [
                {"uin": "200000001", "name": "Alice"},
                {"uin": "200000002", "name": "群友乙邀请“性感小魅魔”加入群聊，点击欢迎"},
            ],
        },
        account_id="1000000001",
        scope="primary",
        member_nicknames={"200000001": "测试群友A"},
    )

    assert snapshot.participant_map["200000001"] == "测试群友A"
    assert snapshot.participant_map["200000002"] == "Demons"
    assert "测试群友A" in snapshot.prompt_context
    assert "Demons" in snapshot.prompt_context

    # Verify runtime remember_member_nickname persists to JSON
    cfg = QQVoiceCallConfig()
    cfg.group_call.member_nicknames_file = str(tmp_path / "nicks.json")
    orch = CallOrchestrator(ctx, cfg, logging.getLogger(__name__))
    res = await orch.remember_member_nickname("200000002", "小珺")
    assert res["success"] is True
    assert orch.list_member_nicknames()["200000002"] == "小珺"
    assert (tmp_path / "nicks.json").is_file()


@pytest.mark.asyncio
async def test_live_group_chat_sync_feeds_new_messages_into_omni(tmp_path) -> None:
    batches = [
        [
            {
                "message_id": "m1",
                "processed_plain_text": "开房前的旧消息",
                "message_info": {
                    "user_info": {"user_id": "200000002", "user_nickname": "Demons"}
                },
            }
        ],
        [
            {
                "message_id": "m1",
                "processed_plain_text": "开房前的旧消息",
                "message_info": {
                    "user_info": {"user_id": "200000002", "user_nickname": "Demons"}
                },
            },
            {
                "message_id": "m2",
                "processed_plain_text": "大家快看我刚发的战绩图[图片：五杀截图]",
                "message_info": {
                    "user_info": {"user_id": "200000002", "user_nickname": "Demons"}
                },
            },
        ],
    ]

    async def fake_get_recent(stream_id: str, limit: int = 8):
        return {"success": True, "messages": batches.pop(0)}

    cfg = QQVoiceCallConfig()
    cfg.realtime.enabled = True
    cfg.group_call.member_nicknames = {"200000002": "测试群友B"}
    cfg.group_call.member_nicknames_file = str(tmp_path / "nicks.json")
    ctx = SimpleNamespace(message=SimpleNamespace(get_recent=fake_get_recent))
    orch = CallOrchestrator(ctx, cfg, logging.getLogger(__name__))
    orch.active_call.set()
    orch.call_archive_invite = "2026-12-10T12:25:00Z"
    orch.caller_context = CallerContext(
        call_type="group",
        group_id="900000001",
        stream_id="g-stream-900000001",
    )
    mock_omni = SimpleNamespace(ingest_background_turn=AsyncMock())
    orch.omni = mock_omni  # type: ignore[assignment]

    # First poll seeds existing messages without duplicating
    assert await orch._poll_live_chat_once() == 0
    mock_omni.ingest_background_turn.assert_not_awaited()

    # Second poll picks up ONLY the new message m2 with canonical nickname
    assert await orch._poll_live_chat_once() == 1
    mock_omni.ingest_background_turn.assert_awaited_once_with(
        "测试群友B（群文字消息）",
        "大家快看我刚发的战绩图[图片：五杀截图]",
    )
    assert any("测试群友B" in line and "五杀截图" in line for line in orch._recent_group_lines)


@pytest.mark.asyncio
async def test_group_omni_yields_floor_when_someone_is_already_speaking() -> None:
    cfg = QQVoiceCallConfig()
    cfg.realtime.enabled = True
    cfg.group_call.reply_policy = "free_chat"
    orch = CallOrchestrator(SimpleNamespace(), cfg, logging.getLogger(__name__))
    orch.active_call.set()
    orch.call_archive_invite = "2026-12-10T12:30:00Z"
    orch.caller_context = CallerContext(
        call_type="group",
        group_id="900000001",
        group_name="测试语音群",
    )
    orch.status.recording = True  # someone in the room is talking right now!
    mock_omni = SimpleNamespace(
        respond_to_pcm=AsyncMock(),
        ingest_background_turn=AsyncMock(),
        is_playing=lambda: False,
    )
    orch.omni = mock_omni  # type: ignore[assignment]

    fake_wav = b"RIFF" + b"\x00" * 40 + (b"\x01\x00" * 1600)
    await orch._handle_transcript(
        "我问问麦麦认不认识我",
        speaker_name="群友丙",
        speaker_uin="200000006",
        wav_bytes=fake_wav,
    )

    mock_omni.respond_to_pcm.assert_not_awaited()
    mock_omni.ingest_background_turn.assert_awaited_once_with(
        "群友丙",
        "我问问麦麦认不认识我",
    )


def test_reply_gate_emotion_parser_and_local_inference() -> None:
    from maibot_qq_voice_call.providers.reply_gate import (
        infer_local_emotion,
        parse_gate_emotion_response,
    )

    assert parse_gate_emotion_response("YES happy") == (True, "happy")
    assert parse_gate_emotion_response("YES teasing") == (True, "teasing")
    assert parse_gate_emotion_response("NO") == (False, "relaxed")
    assert infer_local_emotion("我笑死了哈哈") == "happy"
    assert infer_local_emotion("我头疼好累") == "emo"
    assert infer_local_emotion("你脑袋是不是尖尖的") == "teasing"
    assert infer_local_emotion("我操太离谱了") == "excited"


@pytest.mark.asyncio
async def test_omni_switch_voice_sends_session_update_and_caches_active_voice() -> None:
    omni = DashScopeRealtimeOmni.__new__(DashScopeRealtimeOmni)
    omni.logger = logging.getLogger(__name__)
    omni.state_lock = asyncio.Lock()
    omni.voice = "voice-relaxed"
    omni.active_voice = "voice-relaxed"
    omni.voice_update_future = None
    sent: list[dict[str, object]] = []

    class FakeVoiceWS:
        async def send_json(self, payload: dict[str, object]) -> None:
            sent.append(payload)
            if omni.voice_update_future is not None and not omni.voice_update_future.done():
                omni.voice_update_future.set_result(None)

    ws = FakeVoiceWS()
    await omni._switch_voice_locked(ws, "voice-happy")
    assert len(sent) == 1
    assert sent[0]["type"] == "session.update"
    assert sent[0]["session"] == {"voice": "voice-happy"}
    assert omni.active_voice == "voice-happy"

    # Calling again with the same voice is a zero-latency no-op.
    await omni._switch_voice_locked(ws, "voice-happy")
    assert len(sent) == 1


def test_voice_brain_reply_parser() -> None:
    from maibot_qq_voice_call.providers.voice_brain import parse_brain_reply

    assert parse_brain_reply("[WAIT]") == ("", "relaxed")
    assert parse_brain_reply("happy|伟人倒不至于，顶多算开窍了。😂") == (
        "伟人倒不至于，顶多算开窍了。",
        "happy",
    )
    assert parse_brain_reply("hesitant｜这个我也不太确定哎") == (
        "这个我也不太确定哎",
        "hesitant",
    )
    assert parse_brain_reply("小爱：你关通知关我啥事。") == (
        "小爱：你关通知关我啥事。",
        "relaxed",
    )
    assert parse_brain_reply("<调侃>|那你关的是通知还是生活啊</调侃>") == (
        "那你关的是通知还是生活啊",
        "teasing",
    )
    assert parse_brain_reply("<无奈>|我这是被你们夸得膨胀了吗") == (
        "我这是被你们夸得膨胀了吗",
        "relaxed",
    )
    assert parse_brain_reply('{ "emotion": "teasing", "reply": "好好好我闭嘴" }') == (
        "好好好我闭嘴",
        "teasing",
    )


@pytest.mark.asyncio
async def test_orchestrator_voice_brain_speaks_and_vetoes_wait() -> None:
    cfg = QQVoiceCallConfig()
    cfg.realtime.enabled = True
    cfg.realtime.emotion_voices = {
        "relaxed": "voice-relax",
        "happy": "voice-happy",
    }
    cfg.group_call.reply_policy = "free_chat"
    orch = CallOrchestrator(SimpleNamespace(), cfg, logging.getLogger(__name__))
    orch.active_call.set()
    orch.call_archive_invite = "2026-12-10T21:10:00Z"
    orch.caller_context = CallerContext(
        call_type="group",
        group_id="900000001",
        group_name="测试语音群",
    )
    completion: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    completion.set_result("伟人倒不至于，顶多算开窍了。")
    mock_omni = SimpleNamespace(
        speak_text=AsyncMock(
            return_value=OmniResponseHandle(
                first_audio_seconds=0.65,
                completion=completion,
            )
        ),
        respond_to_pcm=AsyncMock(),
        is_playing=lambda: False,
    )
    orch.omni = mock_omni  # type: ignore[assignment]
    orch.voice_brain = SimpleNamespace(  # type: ignore[assignment]
        available=True,
        model="qwen3.8-max",
        generate=AsyncMock(return_value=("伟人倒不至于，顶多算开窍了。", "happy")),
    )

    fake_wav = b"RIFF" + b"\x00" * 40 + (b"\x01\x00" * 1600)
    await orch._handle_transcript(
        "麦麦这一下变成伟人了",
        speaker_name="群友丁",
        wav_bytes=fake_wav,
    )
    mock_omni.speak_text.assert_awaited_once()
    call_kwargs = mock_omni.speak_text.await_args.kwargs
    assert call_kwargs["voice_id"] == "voice-happy"
    assert orch.call_turns[-1].assistant_text == "伟人倒不至于，顶多算开窍了。"

    # Second turn: brain vetoes with [WAIT] -> omni stays silent
    orch.voice_brain.generate = AsyncMock(return_value=("", "relaxed"))
    await orch._handle_transcript(
        "他死了呀我把尸体带着",
        speaker_name="群友戊",
        wav_bytes=fake_wav,
    )
    assert mock_omni.speak_text.await_count == 1


def test_voiced_window_speaker_voting_ignores_trailing_mic_hum() -> None:
    cfg = QQVoiceCallConfig()
    orch = CallOrchestrator(SimpleNamespace(), cfg, logging.getLogger(__name__))
    orch.caller_context = CallerContext(call_type="group", group_id="900000001")
    t0 = 100.0
    # 群友丙 speaks loudly during t=100.0..101.2; 群友戊 has vol=11 mic hum during 540ms tail
    orch._speaker_samples.extend(
        [
            (t0 + 0.1, "群友丙", "200000006", "u_c", 68.0),
            (t0 + 0.4, "群友丙", "200000006", "u_c", 72.0),
            (t0 + 0.8, "群友戊", "200000004", "u_e", 12.0),
            (t0 + 1.0, "群友丙", "200000006", "u_c", 64.0),
            (t0 + 1.5, "群友戊", "200000004", "u_e", 14.0),
            (t0 + 1.7, "群友戊", "200000004", "u_e", 16.0),
        ]
    )
    name, uin, uid = orch._snapshot_current_speaker(t0, t0 + 1.2)
    assert name == "群友丙"
    assert uin == "200000006"
    assert uid == "u_c"


def test_normalize_pcm16_boosts_quiet_voice_without_clipping() -> None:
    import array

    from maibot_qq_voice_call.audio import normalize_pcm16

    quiet = array.array("h", [0, 600, -600, 300, -300]).tobytes()
    boosted_bytes = normalize_pcm16(quiet, target_peak_dbfs=-3.0, max_gain_db=24.0)
    boosted = array.array("h")
    boosted.frombytes(boosted_bytes)
    assert max(abs(s) for s in boosted) > 9000
    assert max(abs(s) for s in boosted) <= 32767

    silence = array.array("h", [0, 5, -5, 2, -2]).tobytes()
    assert normalize_pcm16(silence) == silence


def test_dashscope_http_asr_extract_transcript() -> None:
    from maibot_qq_voice_call.providers.asr_http import DashScopeHTTPASR

    payload = {
        "output": {
            "choices": [
                {
                    "message": {
                        "content": [{"text": "麦麦，我隔热管道坏了。"}],
                    }
                }
            ]
        }
    }
    assert DashScopeHTTPASR.extract_transcript(payload) == "麦麦，我隔热管道坏了。"
    asr = DashScopeHTTPASR.__new__(DashScopeHTTPASR)
    asr.context_prompt = "BotTest、麦麦、群友甲、群友庚、群友戊、群友己、缺氧"
    assert asr._is_prompt_echo("BotTest、麦麦、群友甲、群友庚、群友戊、群友己、缺氧")
    assert not asr._is_prompt_echo("麦麦，我隔热管道坏了。")


def test_orchestrator_timestamped_recent_group_lines_formatting() -> None:
    cfg = QQVoiceCallConfig()
    orch = CallOrchestrator(SimpleNamespace(), cfg, logging.getLogger(__name__))
    orch._record_group_line("[测试群友A]: 缺氧里铅适合当导线吗")
    formatted = orch._format_recent_group_lines(limit=10)
    assert len(formatted) == 1
    assert "(刚刚)" in formatted[0]
    assert "缺氧里铅适合当导线吗" in formatted[0]


def test_reflex_gate_parses_react_and_yes_with_opener() -> None:
    from maibot_qq_voice_call.providers.reply_gate import parse_gate_action_response

    assert parse_gate_action_response("REACT scream") == ("REACT", "excited", "scream")
    assert parse_gate_action_response("REACT beep") == ("REACT", "excited", "beep")
    assert parse_gate_action_response("YES teasing giggle") == ("YES", "teasing", "giggle")
    assert parse_gate_action_response("YES happy") == ("YES", "happy", "")
    assert parse_gate_action_response("NO") == ("NO", "relaxed", "")
