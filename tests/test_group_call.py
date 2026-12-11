"""Tests for QQ group voice call support across context, chat, memory, orchestrator, and plugin."""

from __future__ import annotations

import importlib.util
import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from maibot_qq_voice_call.chat import MaiBotPhoneChat
from maibot_qq_voice_call.config import (
    ChatSection,
    GroupCallSection,
    MemorySection,
    QQVoiceCallConfig,
)
from maibot_qq_voice_call.context import CallerContextResolver
from maibot_qq_voice_call.memory import CallArchive, CallMemoryWriter, CallTurn
from maibot_qq_voice_call.models import CallerContext
from maibot_qq_voice_call.orchestrator import CallOrchestrator
from maibot_qq_voice_call.text import WAIT_TOKEN, contains_wake_word

PLUGIN_PATH = Path(__file__).parents[1] / "plugin.py"
PLUGIN_SPEC = importlib.util.spec_from_file_location("qq_voice_call_plugin_group_test", PLUGIN_PATH)
assert PLUGIN_SPEC is not None and PLUGIN_SPEC.loader is not None
PLUGIN_MODULE = importlib.util.module_from_spec(PLUGIN_SPEC)
PLUGIN_SPEC.loader.exec_module(PLUGIN_MODULE)
create_plugin = PLUGIN_MODULE.create_plugin


def test_contains_wake_word_matches_case_and_punctuation_insensitively() -> None:
    assert contains_wake_word("BotTest，帮我看一下这个", ("BotTest", "麦麦"))
    assert contains_wake_word("诶，bottest！你在吗", ("BotTest",))
    assert contains_wake_word("麦麦过来一下", ("BotTest", "麦麦"))
    assert not contains_wake_word("大家晚上吃什么", ("BotTest", "麦麦"))
    assert not contains_wake_word("   ", ("BotTest",))


@pytest.mark.asyncio
async def test_group_context_resolver_opens_group_session_and_loads_recent_messages() -> None:
    opened_sessions: list[dict[str, Any]] = []

    async def open_session(**kwargs: Any):
        opened_sessions.append(kwargs)
        return {"success": True, "stream_id": "group-stream-123"}

    async def get_recent(stream_id: str, limit: int = 4):
        assert stream_id == "group-stream-123"
        return {
            "success": True,
            "messages": [
                {
                    "processed_plain_text": "今晚八点一起开黑吗",
                    "message_info": {
                        "user_info": {"user_cardname": "小明", "user_id": "10001"}
                    },
                }
            ],
        }

    ctx = SimpleNamespace(
        chat=SimpleNamespace(open_session=open_session),
        message=SimpleNamespace(get_recent=get_recent, build_readable=AsyncMock()),
        person=SimpleNamespace(get_id=AsyncMock(), get_value=AsyncMock()),
    )
    resolver = CallerContextResolver(ctx, ChatSection())  # type: ignore[arg-type]
    snapshot = await resolver.resolve(
        {
            "callType": "group",
            "groupId": "888888",
            "groupName": "游戏开黑群",
            "participants": [{"uid": "u1", "name": "小明"}, {"uid": "u2", "name": "小红"}],
        },
        account_id="1000000001",
        scope="primary",
    )

    assert snapshot.call_type == "group"
    assert snapshot.group_id == "888888"
    assert snapshot.group_name == "游戏开黑群"
    assert snapshot.stream_id == "group-stream-123"
    assert snapshot.participants == ("小明", "小红")
    assert snapshot.recent_message_count == 1
    assert "游戏开黑群" in snapshot.prompt_context
    assert "小明：今晚八点一起开黑吗" in snapshot.prompt_context
    assert opened_sessions[0]["chat_type"] == "group"
    assert opened_sessions[0]["group_id"] == "888888"


@pytest.mark.asyncio
async def test_group_chat_uses_group_prompt_and_tags_speaker_and_wake_word() -> None:
    captured_prompts: list[list[dict[str, str]]] = []

    async def generate(**kwargs: Any):
        captured_prompts.append(kwargs["prompt"])
        return {"success": True, "response": "在呢，怎么啦？"}

    ctx = SimpleNamespace(llm=SimpleNamespace(generate=generate))
    group_cfg = GroupCallSection(system_prompt="GROUP_SYSTEM_PROMPT")
    chat = MaiBotPhoneChat(
        ctx,  # type: ignore[arg-type]
        ChatSection(),
        logging.getLogger("test"),
        group_config=group_cfg,
    )
    chat.update_bot_config({"bot": {"nickname": "BotTest"}})
    chat.reset(
        CallerContext(
            call_type="group",
            group_id="888888",
            group_name="测试群",
            prompt_context="【群语音通话上下文】测试群",
        )
    )

    reply = await chat.ask("BotTest你在吗", speaker_name="小明", wake_matched=True)
    assert reply == "在呢，怎么啦？"
    assert "GROUP_SYSTEM_PROMPT" in captured_prompts[0][0]["content"]
    assert captured_prompts[0][-1]["content"] == "[点名/唤醒][小明] BotTest你在吗"

    await chat.ask("刚刚说啥来着", speaker_name="小红", wake_matched=False, in_followup_window=True)
    assert captured_prompts[1][-1]["content"] == "[刚对话中][小红] 刚刚说啥来着"


@pytest.mark.asyncio
async def test_group_orchestrator_turn_taking_policies_and_speaker_attribution() -> None:
    llm_calls: list[list[dict[str, str]]] = []
    spoken_lines: list[str] = []

    async def generate(**kwargs: Any):
        llm_calls.append(kwargs["prompt"])
        user_text = kwargs["prompt"][-1]["content"]
        if "[点名/唤醒]" in user_text or "[刚对话中]" in user_text:
            return {"success": True, "response": "我在听呢"}
        return {"success": True, "response": WAIT_TOKEN}

    ctx = SimpleNamespace(llm=SimpleNamespace(generate=generate))
    config = QQVoiceCallConfig(
        group_call=GroupCallSection(
            reply_policy="smart",
            wake_words=["麦麦"],
            wake_cooldown_seconds=12.0,
            allow_barge_in=False,
        )
    )
    orch = CallOrchestrator(ctx, config, logging.getLogger("test"))  # type: ignore[arg-type]
    orch.chat.update_bot_config({"bot": {"nickname": "BotTest"}})
    orch._begin_call("2026-12-10T10:00:00Z")
    orch.active_call.set()
    orch.caller_context = CallerContext(
        call_type="group",
        group_id="123456",
        group_name="测试群",
    )
    orch.chat.reset(orch.caller_context)

    async def fake_speak(text: str) -> bool:
        spoken_lines.append(text)
        return True

    stop_called = False

    async def fake_stop_speaking() -> bool:
        nonlocal stop_called
        stop_called = True
        return True

    orch.speak = fake_speak  # type: ignore[method-assign]
    orch.stop_speaking = fake_stop_speaking  # type: ignore[method-assign]

    # allow_barge_in=False suppresses TTS stop on group background speech
    await orch._on_speech_started()
    assert stop_called is False

    # Active speaker attribution from Bridge poll
    orch._record_bridge_call_metadata(
        {
            "callType": "group",
            "groupId": "123456",
            "groupName": "测试群",
            "participants": [{"uid": "u1", "name": "小明"}],
            "activeSpeakerUid": "u1",
            "activeSpeakerUin": "10001",
            "activeSpeakerName": "小明",
            "activeSpeakerVolume": 55,
            "micOpen": True,
        }
    )
    assert orch._resolve_recent_speaker() == "小明"
    assert orch.status.mic_open is True
    assert orch.status.participant_count == 1

    # 1. Filler without wake word in smart mode -> skipped locally (0 LLM calls)
    await orch._handle_transcript("嗯嗯好的", speaker_name="小明")
    assert len(llm_calls) == 0
    assert orch.status.ignored_utterance_count == 1

    # 2. Normal bystander chat without wake word -> LLM returns [WAIT]
    await orch._handle_transcript("你今天吃饭了吗", speaker_name="小明")
    assert len(llm_calls) == 1
    assert spoken_lines == []

    # 3. Wake word hit -> replies & records speaker_name in call_turns
    await orch._handle_transcript("麦麦帮我算一下", speaker_name="小明")
    assert len(llm_calls) == 2
    assert spoken_lines == ["我在听呢"]
    assert orch.call_turns[-1].speaker_name == "小明"

    # 4. Follow-up within cooldown window -> tagged [刚对话中] and replies
    await orch._handle_transcript("那明天呢", speaker_name="小明")
    assert len(llm_calls) == 3
    assert llm_calls[2][-1]["content"] == "[刚对话中][小明] 那明天呢"
    assert len(spoken_lines) == 2

    # 5. wake_word_only mode ignores non-wake turns locally without calling LLM
    orch.config.group_call.reply_policy = "wake_word_only"
    before_calls = len(llm_calls)
    await orch._handle_transcript("随便聊一句", speaker_name="小红")
    assert len(llm_calls) == before_calls


@pytest.mark.asyncio
async def test_group_memory_writer_persists_to_group_session_and_respects_toggle() -> None:
    routed: list[dict[str, Any]] = []
    appended: list[dict[str, Any]] = []
    opened: list[dict[str, Any]] = []

    async def generate(**kwargs: Any):
        return {
            "success": True,
            "response": '{"summary":"群里讨论了周末聚餐安排。","facts":[]}',
        }

    async def route_message(gateway_name: str, message: dict[str, Any], **kwargs: Any):
        routed.append({"gateway_name": gateway_name, "message": message, **kwargs})
        return True

    async def open_session(**kwargs: Any):
        opened.append(kwargs)
        return {"success": True, "stream_id": "group-stream-999"}

    async def append_context(stream_id: str, content: list[dict[str, Any]], **kwargs: Any):
        appended.append({"stream_id": stream_id, "content": content, **kwargs})
        return {"success": True}

    ctx = SimpleNamespace(
        llm=SimpleNamespace(generate=generate),
        gateway=SimpleNamespace(route_message=route_message),
        chat=SimpleNamespace(open_session=open_session),
        maisaka=SimpleNamespace(context=SimpleNamespace(append=append_context)),
    )
    writer = CallMemoryWriter(ctx, MemorySection(), logging.getLogger("test"))  # type: ignore[arg-type]
    caller = CallerContext(
        call_type="group",
        group_id="777888",
        group_name="周末聚餐群",
    )
    turns = (
        CallTurn(
            caller_text="麦麦周末去吃火锅吗",
            assistant_text="可以呀，听起来不错。",
            timestamp=time.time(),
            speaker_name="阿强",
        ),
    )

    # Disabled group memory toggle skips write cleanly
    skipped = await writer.write(
        CallArchive(
            invite_at="2026-12-10T10:00:00Z",
            caller=caller,
            turns=turns,
            started_at=time.time() - 60,
            ended_at=time.time(),
            account_id="1000000001",
            scope="primary",
            persist_group_memory=False,
        )
    )
    assert skipped.success is True
    assert skipped.skipped_reason == "群语音记忆写回已关闭"
    assert not routed and not appended

    # Enabled writes to group session with speaker labels
    result = await writer.write(
        CallArchive(
            invite_at="2026-12-10T10:00:00Z",
            caller=caller,
            turns=turns,
            started_at=time.time() - 60,
            ended_at=time.time(),
            account_id="1000000001",
            scope="primary",
            persist_group_memory=True,
        )
    )
    assert result.success is True
    assert result.persisted is True
    assert result.context_appended is True
    assert opened[0]["chat_type"] == "group"
    assert opened[0]["group_id"] == "777888"
    assert routed[0]["message"]["message_info"]["group_info"]["group_id"] == "777888"
    assert "群语音通话（周末聚餐群）" in routed[0]["message"]["processed_plain_text"]
    assert "阿强：麦麦周末去吃火锅吗" in routed[0]["message"]["processed_plain_text"]
    assert appended[0]["stream_id"] == "group-stream-999"


def test_group_whitelist_rules() -> None:
    ctx = SimpleNamespace()
    # Empty whitelist: explicit join allowed, auto-accept denied
    orch = CallOrchestrator(ctx, QQVoiceCallConfig(), logging.getLogger("test"))  # type: ignore[arg-type]
    assert orch.is_group_allowed("123456", for_auto_accept=False) is True
    assert orch.is_group_allowed("123456", for_auto_accept=True) is False

    # Populated whitelist: enforces membership for both
    orch_wl = CallOrchestrator(
        ctx,  # type: ignore[arg-type]
        QQVoiceCallConfig(group_call=GroupCallSection(allowed_groups=["123456"])),
        logging.getLogger("test"),
    )
    assert orch_wl.is_group_allowed("123456", for_auto_accept=True) is True
    assert orch_wl.is_group_allowed("999999", for_auto_accept=False) is False


@pytest.mark.asyncio
async def test_plugin_registers_and_handles_group_call_commands_and_tools() -> None:
    plugin = create_plugin()
    components = plugin.get_components()
    names_by_type = {(c["type"], c["name"]) for c in components}
    assert ("COMMAND", "qq_voice_call_group_join") in names_by_type
    assert ("COMMAND", "qq_voice_call_group_leave") in names_by_type
    assert ("COMMAND", "qq_voice_call_mic") in names_by_type
    assert ("TOOL", "join_qq_group_voice_call") in names_by_type
    assert ("TOOL", "leave_qq_voice_call") in names_by_type
    assert ("API", "join_group_call") in names_by_type
    assert ("API", "leave_call") in names_by_type

    calls: list[tuple[str, Any]] = []

    class FakeRuntime:
        status = SimpleNamespace(ready=True)

        async def join_group_call(self, group_id: str, *, group_name: str = "") -> dict[str, Any]:
            calls.append(("join", (group_id, group_name)))
            return {"success": True, "call": {"phase": "joining", "groupId": group_id}}

        async def leave_call(self) -> dict[str, Any]:
            calls.append(("leave", None))
            return {"success": True, "left": True}

        async def set_mic(self, open_mic: bool) -> dict[str, Any]:
            calls.append(("mic", open_mic))
            return {"success": True, "mic_open": open_mic}

    plugin._runtime = FakeRuntime()

    handled, reply, level = await plugin.handle_group_call_join(
        processed_plain_text="/上麦",
        message_info={"group_info": {"group_id": "123456789", "group_name": "测试群"}},
    )
    assert handled is True and level == 1 and "测试群" in reply
    assert calls[-1] == ("join", ("123456789", "测试群"))

    handled, reply, level = await plugin.handle_call_mic(processed_plain_text="/闭麦")
    assert handled is True and reply == "已闭麦。"
    assert calls[-1] == ("mic", False)

    handled, reply, level = await plugin.handle_group_call_leave(processed_plain_text="/下麦")
    assert handled is True and "已退出" in reply
    assert calls[-1] == ("leave", None)

    tool_res = await plugin.tool_join_group_voice_call(
        context={"group_id": "555666", "group_name": "语音房"}
    )
    assert tool_res["success"] is True
    assert calls[-1] == ("join", ("555666", "语音房"))
