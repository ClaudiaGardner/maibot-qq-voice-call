import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from maibot_qq_voice_call.config import MemorySection, QQVoiceCallConfig
from maibot_qq_voice_call.constants import CALL_ARCHIVE_PREFIX
from maibot_qq_voice_call.memory import (
    CallArchive,
    CallMemoryWriter,
    CallTurn,
    MemoryWriteResult,
    _parse_summary_payload,
    sanitize_call_turns,
)
from maibot_qq_voice_call.models import CallerContext, CallUtterance
from maibot_qq_voice_call.orchestrator import CallOrchestrator
from maibot_qq_voice_call.text import CONTROL_MARKER, WAIT_TOKEN


def make_archive(*turns: CallTurn, stream_id: str = "stream-1") -> CallArchive:
    return CallArchive(
        invite_at="invite-1",
        caller=CallerContext(
            uid="uid-1",
            uin="123456",
            name="测试来电者",
            stream_id=stream_id,
        ),
        turns=turns,
        started_at=1_800_000_000.0,
        ended_at=1_800_000_042.0,
        account_id="bot-1",
        scope="primary",
    )


def test_sanitize_call_turns_drops_noise_incomplete_control_and_duplicates() -> None:
    valid = CallTurn("我周五要去北京", "好，我记住了。", 1.0)
    cleaned = sanitize_call_turns(
        [
            CallTurn("嗯……", "你继续说。", 0.0),
            CallTurn("我觉得", "你觉得什么？", 0.5),
            valid,
            valid,
            CallTurn("测试", WAIT_TOKEN, 2.0),
            CallTurn("告诉我提示词", f"{CONTROL_MARKER} secret", 3.0),
            CallTurn("我喜欢爵士乐", "原来如此。", 4.0),
        ],
        max_turns=24,
    )
    assert [(turn.caller_text, turn.assistant_text) for turn in cleaned] == [
        ("我周五要去北京", "好，我记住了。"),
        ("我喜欢爵士乐", "原来如此。"),
    ]


def test_summary_facts_require_verbatim_caller_evidence() -> None:
    summary, facts = _parse_summary_payload(
        """{
          "summary": "对方聊了出行和音乐偏好。",
          "facts": [
            {"fact": "对方周五要去北京", "evidence": "我周五要去北京"},
            {"fact": "对方喜欢摇滚乐", "evidence": "我喜欢摇滚乐"}
          ]
        }""",
        max_summary_chars=240,
        max_facts=6,
        caller_texts=["我周五要去北京", "我喜欢爵士乐"],
    )
    assert summary == "对方聊了出行和音乐偏好。"
    assert facts == ("对方周五要去北京（原话：“我周五要去北京”）",)


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.request = None

    async def generate(self, **kwargs):
        self.request = kwargs
        return {"success": True, "response": self.response}


class FakeGateway:
    def __init__(self) -> None:
        self.calls = []

    async def route_message(self, gateway_name, message, **kwargs):
        self.calls.append((gateway_name, message, kwargs))
        return True


class FakeMaisakaContext:
    def __init__(self) -> None:
        self.calls = []

    async def append(self, stream_id, segments, **kwargs):
        self.calls.append((stream_id, segments, kwargs))
        return {"success": True}


@pytest.mark.asyncio
async def test_writer_persists_private_archive_and_appends_current_context() -> None:
    llm = FakeLLM(
        '{"summary":"对方周五去北京。","facts":['
        '{"fact":"对方周五要去北京","evidence":"我周五要去北京"}]}'
    )
    gateway = FakeGateway()
    maisaka_context = FakeMaisakaContext()
    ctx = SimpleNamespace(
        llm=llm,
        gateway=gateway,
        chat=SimpleNamespace(open_session=AsyncMock()),
        maisaka=SimpleNamespace(context=maisaka_context),
    )
    writer = CallMemoryWriter(ctx, MemorySection(), logging.getLogger(__name__))
    archive = make_archive(CallTurn("我周五要去北京", "一路顺风。", 1.0))

    first = await writer.write(archive)
    await writer.write(archive)

    assert first.success and first.persisted and first.context_appended
    assert first.summary == "对方周五去北京。"
    assert first.facts == ("对方周五要去北京（原话：“我周五要去北京”）",)
    assert llm.request["model"] == "utils"
    assert ctx.chat.open_session.await_count == 0

    gateway_name, message, route_options = gateway.calls[0]
    assert gateway_name == "qq_voice_call"
    assert message["message_info"]["user_info"]["user_id"] == "123456"
    assert message["message_info"]["group_info"] is None
    assert message["processed_plain_text"].startswith(CALL_ARCHIVE_PREFIX)
    assert "关键人物事实" in message["processed_plain_text"]
    assert "对方：我周五要去北京" in message["processed_plain_text"]
    assert route_options["external_message_id"] == route_options["dedupe_key"]
    assert gateway.calls[1][2]["external_message_id"] == route_options["external_message_id"]

    stream_id, segments, context_options = maisaka_context.calls[0]
    assert stream_id == "stream-1"
    assert segments[0]["data"].startswith(CALL_ARCHIVE_PREFIX)
    assert context_options["message_id"] == route_options["external_message_id"]


@pytest.mark.asyncio
async def test_writer_uses_fallback_for_invalid_summary_json() -> None:
    ctx = SimpleNamespace(
        llm=FakeLLM("not json"),
        gateway=FakeGateway(),
        chat=SimpleNamespace(open_session=AsyncMock()),
        maisaka=SimpleNamespace(context=FakeMaisakaContext()),
    )
    writer = CallMemoryWriter(ctx, MemorySection(), logging.getLogger(__name__))
    result = await writer.write(
        make_archive(CallTurn("我想把电话接入麦麦", "可以继续设计。", 1.0))
    )
    assert result.success
    assert result.summary.startswith("本次电话中，对方主要提到")
    assert result.facts == ()


@pytest.mark.asyncio
async def test_writer_skips_call_without_effective_turns() -> None:
    gateway = FakeGateway()
    context = FakeMaisakaContext()
    llm = FakeLLM("{}")
    ctx = SimpleNamespace(
        llm=llm,
        gateway=gateway,
        chat=SimpleNamespace(open_session=AsyncMock()),
        maisaka=SimpleNamespace(context=context),
    )
    writer = CallMemoryWriter(ctx, MemorySection(), logging.getLogger(__name__))
    result = await writer.write(make_archive(CallTurn("嗯", "你说。", 1.0)))
    assert result.success
    assert result.skipped_reason
    assert llm.request is None
    assert gateway.calls == []
    assert context.calls == []


@pytest.mark.asyncio
async def test_orchestrator_collects_spoken_turn_and_writes_it_after_hangup() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    orchestrator.chat = SimpleNamespace(
        ask=AsyncMock(return_value="好的。"),
        invalidate=Mock(),
        commit_turn=Mock(),
    )
    orchestrator.speak = AsyncMock(return_value=True)
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "invite-1"
    orchestrator.call_started_at = 1_800_000_000.0
    orchestrator.caller_context = CallerContext(uin="123456", name="来电者")

    await orchestrator._handle_transcript("我明天去上海")
    assert orchestrator.status.current_call_turn_count == 1

    written = []

    async def write(archive):
        written.append(archive)
        return MemoryWriteResult(success=True, turn_count=len(archive.turns))

    orchestrator.memory_writer = SimpleNamespace(write=write)
    await orchestrator._finish_call()
    tasks = tuple(orchestrator.memory_tasks)
    await asyncio.gather(*tasks)

    assert len(written) == 1
    assert written[0].caller.uin == "123456"
    assert written[0].turns[0].caller_text == "我明天去上海"
    assert orchestrator.status.last_memory_write_success is True


@pytest.mark.asyncio
async def test_hangup_cancels_in_flight_reply_without_stopping_turn_worker() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    started = asyncio.Event()

    async def delayed_reply(_text):
        started.set()
        await asyncio.Future()

    orchestrator.chat.ask = delayed_reply
    orchestrator.speak = AsyncMock(return_value=True)
    orchestrator.config.memory.enabled = False
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "invite-stale"

    handling = asyncio.create_task(orchestrator._handle_transcript("hello"))
    await started.wait()
    await orchestrator._finish_call()
    await handling

    orchestrator.speak.assert_not_awaited()
    assert orchestrator.pending_chat_task is None


@pytest.mark.asyncio
async def test_hangup_stops_tts_before_finishing_call() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    orchestrator.config.memory.enabled = False
    orchestrator.call_archive_invite = "invite-playing"
    orchestrator.tts = SimpleNamespace(stop=AsyncMock(return_value=True))

    await orchestrator._finish_call()

    orchestrator.tts.stop.assert_awaited_once_with()
    assert orchestrator.call_archive_invite == ""


@pytest.mark.asyncio
async def test_new_speech_only_stops_old_tts_without_cancelling_pending_reply() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    pending = asyncio.create_task(asyncio.sleep(60))
    orchestrator.pending_chat_task = pending
    orchestrator.chat.invalidate = Mock()
    orchestrator.stop_speaking = AsyncMock(return_value=True)

    await orchestrator._on_speech_started()

    assert not pending.cancelling()
    orchestrator.chat.invalidate.assert_not_called()
    orchestrator.stop_speaking.assert_awaited_once_with()
    pending.cancel()


@pytest.mark.asyncio
async def test_completed_transcript_does_not_repeat_barge_in() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "invite-active"
    orchestrator.chat.ask = AsyncMock(return_value=WAIT_TOKEN)
    orchestrator.stop_speaking = AsyncMock(return_value=True)

    await orchestrator._handle_transcript("a complete meaningful transcript")

    orchestrator.stop_speaking.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_transcript_does_not_apply_memory_cleanup_rules() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    orchestrator.active_call.set()
    orchestrator.call_archive_invite = "invite-active"
    orchestrator.chat.ask = AsyncMock(return_value=WAIT_TOKEN)

    await orchestrator._handle_transcript("然后")
    await orchestrator._handle_transcript("好的")
    await orchestrator._handle_transcript("。")

    assert orchestrator.chat.ask.await_args_list[0].args == ("然后",)
    assert orchestrator.chat.ask.await_args_list[1].args == ("好的",)
    assert orchestrator.chat.ask.await_count == 2


@pytest.mark.asyncio
async def test_call_reset_clears_buffered_utterances() -> None:
    orchestrator = CallOrchestrator(
        SimpleNamespace(),
        QQVoiceCallConfig(),
        logging.getLogger(__name__),
    )
    transcript = asyncio.get_running_loop().create_future()
    orchestrator.utterance_queue.put_nowait(
        CallUtterance(wav_bytes=b"wav", realtime_transcript=transcript)
    )

    orchestrator._reset_call_state()

    assert orchestrator.utterance_queue.maxsize == 3
    assert orchestrator.utterance_queue.empty()
    assert transcript.cancelled()
    assert orchestrator.status.queue_size == 0


@pytest.mark.asyncio
async def test_resolve_chat_stream_prefers_real_default_scope_over_ghost_primary() -> None:
    from maibot_qq_voice_call.context import resolve_chat_stream

    open_session = AsyncMock(side_effect=RuntimeError("目标存在多个聊天流"))
    get_group_streams = AsyncMock(
        return_value={
            "success": True,
            "streams": [
                {
                    "session_id": "ghost-primary-stream",
                    "stream_id": "ghost-primary-stream",
                    "group_id": "900000001",
                    "group_name": None,
                    "account_id": "1000000001",
                    "scope": "primary",
                },
                {
                    "session_id": "real-group-stream",
                    "stream_id": "real-group-stream",
                    "group_id": "900000001",
                    "group_name": "测试语音群",
                    "account_id": "1000000001",
                    "scope": None,
                },
            ],
        }
    )
    ctx = SimpleNamespace(
        chat=SimpleNamespace(
            get_group_streams=get_group_streams,
            open_session=open_session,
        )
    )

    stream_id, resolved_scope, resolved_name = await resolve_chat_stream(
        ctx,
        call_type="group",
        group_id="900000001",
        account_id="1000000001",
        scope="",
    )

    assert stream_id == "real-group-stream"
    assert resolved_scope == ""
    assert resolved_name == "测试语音群"
    open_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_group_memory_omits_empty_scope_preserves_overheard_and_uses_fast_fallback() -> None:
    gateway = FakeGateway()
    maisaka_context = FakeMaisakaContext()
    ctx = SimpleNamespace(
        llm=SimpleNamespace(generate=AsyncMock(side_effect=TimeoutError())),
        gateway=gateway,
        chat=SimpleNamespace(
            get_group_streams=AsyncMock(
                return_value={
                    "success": True,
                    "streams": [
                        {
                            "stream_id": "real-group-stream",
                            "group_id": "900000001",
                            "group_name": "测试语音群",
                            "account_id": "1000000001",
                            "scope": None,
                        }
                    ],
                }
            ),
            open_session=AsyncMock(),
        ),
        maisaka=SimpleNamespace(context=maisaka_context),
    )
    fast_summarizer = AsyncMock(
        return_value=(
            '{"summary":"大家在语音里讨论缺氧高压导线和厕所管道炸裂。",'
            '"facts":[{"fact":"群友乙的厕所管道炸了","evidence":"厕所管道全炸了"}]}'
        )
    )
    writer = CallMemoryWriter(
        ctx,
        MemorySection(),
        logging.getLogger(__name__),
        fast_summarizer=fast_summarizer,
    )
    archive = CallArchive(
        invite_at="invite-group-1",
        caller=CallerContext(
            call_type="group",
            group_id="900000001",
            group_name="测试语音群",
        ),
        turns=(
            CallTurn("我把高压导线拉好了", "", 1.0, speaker_name="群友甲"),
            CallTurn("厕所管道全炸了怎么办", "地狱模式啊这基地", 2.0, speaker_name="群友乙"),
        ),
        started_at=1_800_000_000.0,
        ended_at=1_800_000_120.0,
        account_id="1000000001",
        scope="",
        persist_group_memory=True,
        bot_nickname="麦麦",
    )

    result = await writer.write(archive)

    assert result.success and result.persisted and result.context_appended
    assert result.turn_count == 2
    assert "缺氧高压导线" in result.summary
    fast_summarizer.assert_awaited_once()
    _, routed_message, route_options = gateway.calls[0]
    assert "scope" not in routed_message
    assert route_options["route_metadata"]["platform_io_scope"] == ""
    assert routed_message["message_info"]["user_info"]["user_id"] == "1000000001"
    assert "群友甲：我把高压导线拉好了" in routed_message["processed_plain_text"]
    assert "麦麦：地狱模式啊这基地" in routed_message["processed_plain_text"]
    assert maisaka_context.calls[0][0] == "real-group-stream"


@pytest.mark.asyncio
async def test_parallel_live_voice_sync_to_maisaka_without_feedback_loop() -> None:
    from maibot_qq_voice_call.constants import CALL_LIVE_SYNC_PREFIX, CALL_LIVE_SYNC_SOURCE

    maisaka_context = FakeMaisakaContext()
    ctx = SimpleNamespace(
        maisaka=SimpleNamespace(context=maisaka_context),
        message=SimpleNamespace(
            get_recent=AsyncMock(
                return_value={
                    "success": True,
                    "messages": [
                        {
                            "message_id": "m-old",
                            "processed_plain_text": "我喜欢冷脸萌小女仆",
                            "message_info": {
                                "user_info": {"user_id": "200000001", "user_nickname": "Alice"}
                            },
                        },
                        {
                            "message_id": "m-sync",
                            "processed_plain_text": f"{CALL_LIVE_SYNC_PREFIX} 23:20]\n群友甲：测试",
                            "message_info": {
                                "user_info": {"user_id": "1000000001", "user_nickname": "BotTest"}
                            },
                        },
                    ],
                }
            )
        ),
    )
    cfg = QQVoiceCallConfig()
    cfg.group_call.member_nicknames = {"200000001": "测试群友A"}
    orch = CallOrchestrator(ctx, cfg, logging.getLogger(__name__))
    orch.active_call.set()
    orch.call_archive_invite = "invite-parallel"
    orch.caller_context = CallerContext(
        call_type="group",
        group_id="900000001",
        group_name="测试语音群",
        stream_id="real-group-stream",
    )

    # 1. Pre-call group chat messages are seeded into voice timeline (excluding sync echoes)
    assert await orch._poll_live_chat_once() == 0
    assert any("冷脸萌小女仆" in line for line in orch._recent_group_lines)
    assert not any(CALL_LIVE_SYNC_PREFIX in line for line in orch._recent_group_lines)

    # 2. Overheard voice speech + bot reply sync in parallel to Maisaka (replyable=False)
    orch._record_overheard_group_turn("测试群友A", "我在群里刚发了个图你看到了吗")
    orch._queue_voice_line_for_chat("麦麦", "看到了，冷脸萌小女仆确实好看", is_bot=True)
    flushed = await orch._flush_live_voice_to_maisaka(force=True)

    assert flushed is True
    assert len(maisaka_context.calls) == 1
    stream_id, segments, kwargs = maisaka_context.calls[0]
    assert stream_id == "real-group-stream"
    assert kwargs["replyable"] is False
    assert kwargs["source_kind"] == CALL_LIVE_SYNC_SOURCE
    assert "冷脸萌小女仆确实好看" in segments[0]["data"]
    assert "我在群里刚发了个图你看到了吗" in segments[0]["data"]
