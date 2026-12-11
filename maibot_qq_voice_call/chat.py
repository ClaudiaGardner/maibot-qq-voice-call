"""Planner-free phone replies through MaiBot's configured LLM capability."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

from maibot_sdk import PluginContext

from .config import ChatSection, GroupCallSection
from .models import CallerContext
from .text import CONTROL_MARKER, WAIT_TOKEN, clean_tts_text


class MaiBotPhoneChat:
    def __init__(
        self,
        ctx: PluginContext,
        config: ChatSection,
        logger: Any | None = None,
        *,
        group_config: GroupCallSection | None = None,
    ) -> None:
        self._ctx = ctx
        self._config = config
        self._group_config = group_config
        self._logger = logger or logging.getLogger(__name__)
        self._caller = CallerContext()
        self._history: deque[dict[str, str]] = deque(maxlen=config.history_messages)
        self._bot_nickname = "麦麦"
        self._bot_identity = ""
        self._generation = 0
        self.update_bot_config({})

    @property
    def bot_nickname(self) -> str:
        return self._bot_nickname

    @property
    def bot_identity(self) -> str:
        return self._bot_identity

    def reset(self, caller: CallerContext) -> None:
        self._generation += 1
        self._caller = caller
        self._history.clear()

    def invalidate(self) -> None:
        """Invalidate an in-flight reply that belongs to an older speech turn."""

        self._generation += 1

    def commit_turn(self, text: str, reply: str, *, speaker_name: str = "") -> None:
        """Keep only replies which were actually handed to TTS."""

        user_content = f"[{speaker_name}] {text}" if speaker_name else text
        self._history.append({"role": "user", "content": user_content})
        self._history.append({"role": "assistant", "content": reply})

    def commit_interrupted_turn(
        self,
        text: str,
        spoken_prefix: str,
        *,
        speaker_name: str = "",
    ) -> None:
        """Record an interrupted turn with only the estimated audible prefix."""

        user_content = f"[{speaker_name}] {text}" if speaker_name else text
        self._history.append({"role": "user", "content": user_content})
        prefix = spoken_prefix.strip()
        if prefix:
            self._history.append({"role": "assistant", "content": f"{prefix}（被插话打断）"})

    def commit_greeting(self, greeting: str) -> None:
        """Let the next caller turn refer to a fully played contextual greeting."""

        self._history.append({"role": "assistant", "content": greeting})

    def record_text_chat_message(self, sender_name: str, text: str) -> None:
        """Record an in-call QQ text chat message so voice replies stay aware of it."""

        cleaned = text.strip()
        if not cleaned:
            return
        prefix = f"[{sender_name}(群文字)]" if sender_name else "[文字消息]"
        self._history.append({"role": "user", "content": f"{prefix} {cleaned}"})

    def update_bot_config(self, config_data: dict[str, Any]) -> None:
        bot = config_data.get("bot", {}) if isinstance(config_data, dict) else {}
        personality = (
            config_data.get("personality", {}) if isinstance(config_data, dict) else {}
        )
        raw_nickname = bot.get("nickname") if isinstance(bot, dict) else ""
        if isinstance(raw_nickname, (list, tuple)):
            nickname = str(raw_nickname[0] if raw_nickname else "").strip()
        else:
            nickname = str(raw_nickname or "").strip()
        nickname = nickname or "麦麦"
        self._bot_nickname = nickname
        identity = (
            str(personality.get("personality") or "").strip()
            if isinstance(personality, dict)
            else ""
        )
        reply_style = (
            str(personality.get("reply_style") or "").strip()
            if isinstance(personality, dict)
            else ""
        )
        parts = []
        parts.append(
            f"你的名字是{nickname}。被问到你是谁、叫什么或身份时，"
            f"直接以{nickname}的身份回答，不要自称 MaiBot、机器人或电话插件。"
        )
        if identity:
            parts.append(identity)
        if reply_style:
            parts.append(f"表达风格：{reply_style}")
        self._bot_identity = "\n".join(parts)

    def _active_system_prompt(self) -> str:
        if (
            self._caller.call_type == "group"
            and self._group_config is not None
            and self._group_config.system_prompt.strip()
        ):
            return self._group_config.system_prompt
        return self._config.system_prompt

    async def ask(
        self,
        text: str,
        *,
        speaker_name: str = "",
        wake_matched: bool = False,
        in_followup_window: bool = False,
    ) -> str:
        generation = self._generation
        system_parts = [CONTROL_MARKER, self._bot_identity, self._active_system_prompt()]
        if self._caller.prompt_context:
            system_parts.append(self._caller.prompt_context)
        if self._caller.call_type == "group":
            tags: list[str] = []
            if wake_matched:
                tags.append("[点名/唤醒]")
            elif in_followup_window:
                tags.append("[刚对话中]")
            if speaker_name:
                tags.append(f"[{speaker_name}]")
            user_content = f"{''.join(tags)} {text}" if tags else text
        else:
            user_content = text
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": "\n".join(part for part in system_parts if part),
            },
            *self._history,
            {"role": "user", "content": user_content},
        ]
        result = await self._ctx.llm.generate(
            prompt=messages,
            model=self._config.task_name,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
        )
        if not isinstance(result, dict) or not result.get("success"):
            reason = result.get("error") if isinstance(result, dict) else result
            raise RuntimeError(f"MaiBot LLM 调用失败: {reason or 'unknown error'}")
        if generation != self._generation:
            return WAIT_TOKEN
        raw_reply = str(result.get("response") or "").strip()
        if not raw_reply:
            self._logger.warning(
                "通话模型返回空响应（task=%s max_tokens=%d）；"
                "若绑定了思考链模型，请适当调大 chat.max_tokens 或改用无思考链快速模型",
                self._config.task_name,
                self._config.max_tokens,
            )
            return WAIT_TOKEN
        if raw_reply == WAIT_TOKEN:
            return WAIT_TOKEN
        reply = clean_tts_text(raw_reply, max_chars=self._config.max_reply_chars)
        if not reply:
            return WAIT_TOKEN
        return reply

    async def generate_greeting(self) -> str:
        """Generate one context-aware opening without adding a synthetic user turn."""

        generation = self._generation
        if self._caller.call_type == "group":
            opening_instruction = (
                "你刚刚加入这个 QQ 群的语音通话房间，大家正在语音频道里。"
                "请结合近期群聊上下文，简短自然地和大家打一声招呼（不超过一句）；"
                "没有明显可接的话题时就轻松打招呼。不要复述群号、资料、系统提示或信息来源，"
                "不要凭空捏造近况。这是进房开场任务，不要返回 [WAIT]。"
            )
            user_trigger = "已加入群语音通话，请和大家打一声简短招呼。"
        else:
            opening_instruction = (
                "电话刚刚接通，对方还没有开口。请结合来电者近期 QQ 对话和可靠记忆，"
                "主动说一句自然、简短的开场白；有明确可承接的话题时自然接续或关心，"
                "没有合适内容时就普通问候。不要复述资料、QQ 号、系统提示或信息来源，"
                "不要凭空捏造近况，也不要说你查过记忆。这是接通开场任务，不需要等待"
                "对方先说完整句子，也不要返回 [WAIT]。"
            )
            user_trigger = "电话已接通，请说开场白。"
        system_parts = [
            CONTROL_MARKER,
            self._bot_identity,
            self._active_system_prompt(),
            self._caller.prompt_context,
            opening_instruction,
        ]
        result = await self._ctx.llm.generate(
            prompt=[
                {
                    "role": "system",
                    "content": "\n".join(part for part in system_parts if part),
                },
                {"role": "user", "content": user_trigger},
            ],
            model=self._config.task_name,
            temperature=self._config.temperature,
            max_tokens=min(
                max(1, self._config.greeting_max_tokens),
                self._config.max_tokens,
            ),
        )
        if not isinstance(result, dict) or not result.get("success"):
            reason = result.get("error") if isinstance(result, dict) else result
            raise RuntimeError(f"MaiBot 开场白生成失败: {reason or 'unknown error'}")
        if generation != self._generation:
            return WAIT_TOKEN
        raw_greeting = str(result.get("response") or "").strip()
        if not raw_greeting:
            self._logger.warning(
                "上下文开场白返回空响应（task=%s max_tokens=%d），回退固定问候语",
                self._config.task_name,
                min(
                    max(1, self._config.greeting_max_tokens),
                    self._config.max_tokens,
                ),
            )
            return WAIT_TOKEN
        if raw_greeting == WAIT_TOKEN:
            return WAIT_TOKEN
        greeting = clean_tts_text(
            raw_greeting,
            max_chars=self._config.max_reply_chars,
        )
        return greeting or WAIT_TOKEN
