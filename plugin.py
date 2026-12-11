"""MaiBot plugin entry point."""

from __future__ import annotations

import asyncio
import contextlib
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, ClassVar

from maibot_sdk import (
    API,
    CONFIG_RELOAD_SCOPE_SELF,
    ON_BOT_CONFIG_RELOAD,
    Command,
    MaiBotPlugin,
    MessageGateway,
    Tool,
)
from maibot_sdk.types import ToolParameterInfo, ToolParamType

# MaiBot loads plugin.py through an isolated importlib spec and does not add the
# plugin directory to sys.path. Add only this repository root so the bundled
# runtime package remains importable without requiring a separate pip install.
_PLUGIN_ROOT = str(Path(__file__).resolve().parent)
if _PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, _PLUGIN_ROOT)

from maibot_qq_voice_call.config import QQVoiceCallConfig  # noqa: E402
from maibot_qq_voice_call.constants import CALL_ARCHIVE_PREFIX, GATEWAY_NAME  # noqa: E402
from maibot_qq_voice_call.orchestrator import CallOrchestrator  # noqa: E402

_GROUP_ID_RE = re.compile(r"\b(\d{5,15})\b")


def _extract_group_context(kwargs: dict[str, Any]) -> tuple[str, str]:
    """Extract (group_id, group_name) from MaiBot Command/Tool callback kwargs."""

    def read_pair(obj: Any) -> tuple[str, str]:
        if isinstance(obj, dict):
            gid = str(obj.get("group_id") or obj.get("groupId") or "").strip()
            gname = str(obj.get("group_name") or obj.get("groupName") or "").strip()
            if gid:
                return gid, gname
            for key in ("group_info", "message_info", "chat_stream", "context", "message"):
                nested = obj.get(key)
                if nested is not None:
                    found_id, found_name = read_pair(nested)
                    if found_id:
                        return found_id, found_name or gname
        elif obj is not None:
            gid = str(getattr(obj, "group_id", "") or "").strip()
            gname = str(getattr(obj, "group_name", "") or "").strip()
            if gid:
                return gid, gname
            for attr in ("group_info", "message_info", "chat_stream", "context"):
                nested = getattr(obj, attr, None)
                if nested is not None:
                    found_id, found_name = read_pair(nested)
                    if found_id:
                        return found_id, found_name or gname
        return "", ""

    return read_pair(kwargs)


class QQVoiceCallPlugin(MaiBotPlugin):
    """Low-latency QQ calls backed by MaiBot context and model routing."""

    config_model = QQVoiceCallConfig
    config_reload_subscriptions: ClassVar[Iterable[str]] = ("bot",)

    async def on_load(self) -> None:
        self._runtime: CallOrchestrator | None = None
        self._runtime_task: asyncio.Task[None] | None = None
        await self._update_gateway_state(False)
        if self.config.plugin.enabled:
            await self._start_runtime()
        else:
            self.ctx.logger.info("QQ 语音通话插件已加载，但尚未启用")

    async def on_unload(self) -> None:
        await self._stop_runtime()
        await self._update_gateway_state(False)

    async def on_config_update(
        self,
        scope: str,
        config_data: dict[str, Any],
        version: str,
    ) -> None:
        if scope == CONFIG_RELOAD_SCOPE_SELF:
            self.ctx.logger.info("QQ 通话配置已更新，重启运行时: version=%s", version)
            await self._stop_runtime()
            if self.config.plugin.enabled:
                await self._start_runtime()
            else:
                await self._update_gateway_state(False)
        elif scope == ON_BOT_CONFIG_RELOAD and self._runtime is not None:
            self._runtime.chat.update_bot_config(config_data)

    async def _update_gateway_state(self, ready: bool) -> None:
        await self.ctx.gateway.update_state(
            gateway_name=GATEWAY_NAME,
            ready=ready,
            platform="qq",
            account_id=self.config.plugin.account_id,
            scope=self.config.plugin.scope,
            metadata={
                "protocol": "napcat-av-bridge",
                "media": "voice-call",
            },
        )

    async def _start_runtime(self) -> None:
        if self._runtime_task is not None and not self._runtime_task.done():
            return
        runtime = CallOrchestrator(self.ctx, self.config, self.ctx.logger)
        config_capability = getattr(self.ctx, "config", None)
        if config_capability is not None:
            try:
                bot_result = await config_capability.get("bot", {})
                personality_result = await config_capability.get("personality", {})

                def unwrap(result: Any, scope: str) -> dict[str, Any]:
                    if isinstance(result, dict) and "success" in result:
                        result = result.get("value", {}) if result.get("success") else {}
                    if not isinstance(result, dict):
                        return {}
                    for container in ("value", "config", "data"):
                        nested = result.get(container)
                        if isinstance(nested, dict):
                            result = nested
                    scoped = result.get(scope)
                    return scoped if isinstance(scoped, dict) else result

                runtime.chat.update_bot_config(
                    {
                        "bot": unwrap(bot_result, "bot"),
                        "personality": unwrap(personality_result, "personality"),
                    }
                )
            except Exception as exc:
                self.ctx.logger.warning("读取 MaiBot 身份配置失败: %s", exc)
        self._runtime = runtime
        task = asyncio.create_task(
            runtime.run(ready_callback=self._update_gateway_state),
            name="maibot-qq-voice-call",
        )
        task.add_done_callback(self._runtime_done)
        self._runtime_task = task

    def _runtime_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            self.ctx.logger.error(
                "QQ 语音通话运行时已退出: %s",
                exception,
                exc_info=(type(exception), exception, exception.__traceback__),
            )

    async def _stop_runtime(self) -> None:
        runtime = self._runtime
        task = self._runtime_task
        self._runtime = None
        self._runtime_task = None
        if runtime is not None:
            runtime.stop_event.set()
        if task is not None and not task.done():
            memory_timeout = (
                runtime.config.memory.write_timeout_seconds
                if runtime is not None
                else self.config.memory.write_timeout_seconds
            )
            with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(
                    asyncio.shield(task),
                    timeout=max(10.0, memory_timeout + 2.0),
                )
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    @MessageGateway(
        route_type="receive",
        name=GATEWAY_NAME,
        description="QQ voice-call state and audio gateway",
        platform="qq",
        protocol="napcat-av-bridge",
        scope="primary",
    )
    async def handle_gateway(
        self,
        message: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Receive-only gateways are never selected for MaiBot outbound messages.
        return {"success": True}

    @Command(
        "qq_voice_call_archive",
        pattern=r"^\[QQ语音通话记录\]",
        description="内部通话记忆归档入口",
    )
    async def handle_call_archive(self, **kwargs: Any) -> tuple[bool, None, int]:
        """Persist the synthetic call record without sending a text reply."""

        message_text = str(
            kwargs.get("processed_plain_text")
            or kwargs.get("message_text")
            or kwargs.get("text")
            or ""
        )
        if message_text and not message_text.startswith(CALL_ARCHIVE_PREFIX):
            return False, None, 0
        return True, None, 1

    @Command(
        "qq_voice_call_group_join",
        pattern=r"^(?:/call\s+join(?:\s+\d{5,15})?|/上麦(?:\s+\d{5,15})?)\s*$",
        description="加入当前群（或指定群号）的 QQ 群语音通话",
    )
    async def handle_group_call_join(self, **kwargs: Any) -> tuple[bool, str, int]:
        if self._runtime is None or not self._runtime.status.ready:
            return True, "QQ 语音通话运行时尚未就绪，请先检查通话桥连接。", 1
        message_text = str(
            kwargs.get("processed_plain_text")
            or kwargs.get("message_text")
            or kwargs.get("text")
            or ""
        ).strip()
        group_id, group_name = _extract_group_context(kwargs)
        match = _GROUP_ID_RE.search(message_text)
        if match:
            group_id = match.group(1)
        if not group_id:
            return True, "请在群聊中使用该指令，或附带群号（例如 /call join 123456789）。", 1
        try:
            result = await self._runtime.join_group_call(group_id, group_name=group_name)
        except Exception as exc:
            return True, f"加入群语音失败：{exc}", 1
        if not result.get("success"):
            return True, f"无法加入群语音：{result.get('error', '未知错误')}", 1
        return True, f"正在加入群 {group_name or group_id} 的语音通话啦~", 1

    @Command(
        "qq_voice_call_group_leave",
        pattern=r"^(?:/call\s+leave|/下麦)\s*$",
        description="退出当前进行的 QQ 语音通话",
    )
    async def handle_group_call_leave(self, **kwargs: Any) -> tuple[bool, str, int]:
        if self._runtime is None or not self._runtime.status.ready:
            return True, "QQ 语音通话运行时尚未就绪。", 1
        try:
            result = await self._runtime.leave_call()
        except Exception as exc:
            return True, f"退出语音通话失败：{exc}", 1
        if not result.get("success"):
            return True, f"退出失败：{result.get('error', '未知错误')}", 1
        if not result.get("left", True):
            return True, "当前没有正在进行的语音通话。", 1
        return True, "好嘞，已退出语音通话。", 1

    @Command(
        "qq_voice_call_mic",
        pattern=r"^(?:/call\s+(?:mute|unmute)|/(?:闭麦|开麦))\s*$",
        description="在 QQ 语音通话中开麦或闭麦",
    )
    async def handle_call_mic(self, **kwargs: Any) -> tuple[bool, str, int]:
        if self._runtime is None or not self._runtime.status.ready:
            return True, "QQ 语音通话运行时尚未就绪。", 1
        message_text = str(
            kwargs.get("processed_plain_text")
            or kwargs.get("message_text")
            or kwargs.get("text")
            or ""
        ).strip().lower()
        open_mic = "unmute" in message_text or "开麦" in message_text
        try:
            result = await self._runtime.set_mic(open_mic)
        except Exception as exc:
            return True, f"切换麦克风状态失败：{exc}", 1
        if not result.get("success"):
            return True, f"切换麦克风失败：{result.get('error', '未知错误')}", 1
        return True, "已开麦。" if open_mic else "已闭麦。", 1

    @Command(
        "qq_voice_call_set_nickname",
        pattern=r"^(?:/call\s+nick|/记昵称)\s+\d{5,15}\s+\S+.*$",
        description="为群语音通话记住指定 QQ 号的常用昵称/称呼",
    )
    async def handle_set_member_nickname(self, **kwargs: Any) -> tuple[bool, str, int]:
        if self._runtime is None:
            return True, "QQ 语音通话运行时尚未启动。", 1
        message_text = str(
            kwargs.get("processed_plain_text")
            or kwargs.get("message_text")
            or kwargs.get("text")
            or ""
        ).strip()
        match = re.match(r"^(?:/call\s+nick|/记昵称)\s+(\d{5,15})\s+(.+)$", message_text)
        if not match:
            return True, "用法：/记昵称 <QQ号> <常用称呼>", 1
        uin, nickname = match.group(1), match.group(2).strip()
        result = await self._runtime.remember_member_nickname(uin, nickname)
        if not result.get("success"):
            return True, f"记录昵称失败：{result.get('error', '未知错误')}", 1
        return True, f"记住啦，QQ {uin} 以后叫「{nickname}」。", 1

    @Command(
        "qq_voice_call_list_nicknames",
        pattern=r"^(?:/call\s+nicks|/昵称列表)\s*$",
        description="查看已记住的群语音 QQ 号与常用昵称对照表",
    )
    async def handle_list_member_nicknames(self, **kwargs: Any) -> tuple[bool, str, int]:
        if self._runtime is None:
            return True, "QQ 语音通话运行时尚未启动。", 1
        mapping = self._runtime.list_member_nicknames()
        if not mapping:
            return True, "还没有手动记录过群友昵称（可用 /记昵称 <QQ号> <昵称> 添加）。", 1
        lines = ["已记住的群友昵称："]
        for uin, nick in sorted(mapping.items()):
            lines.append(f"- {uin} -> {nick}")
        return True, "\n".join(lines), 1

    @Tool(
        "remember_qq_voice_nickname",
        description="当群友纠正某人的称呼或要求记住某个 QQ 号对应的真实昵称/外号时调用",
        brief_description="记住群语音成员的 QQ 号与称呼",
        parameters=[
            ToolParameterInfo(
                name="user_id",
                param_type=ToolParamType.STRING,
                description="目标群友的 QQ 号（纯数字）",
                required=True,
            ),
            ToolParameterInfo(
                name="nickname",
                param_type=ToolParamType.STRING,
                description="该群友平时应有的称呼或昵称",
                required=True,
            ),
        ],
    )
    async def tool_remember_nickname(
        self,
        user_id: str,
        nickname: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._runtime is None:
            return {"success": False, "error": "QQ 语音通话运行时尚未启动"}
        return await self._runtime.remember_member_nickname(user_id, nickname)

    @Tool(
        "join_qq_group_voice_call",
        description="当群友邀请或要求机器人加入当前 QQ 群的群语音通话/上麦聊天时调用",
        brief_description="加入 QQ 群语音通话（上麦）",
        parameters=[
            ToolParameterInfo(
                name="group_id",
                param_type=ToolParamType.STRING,
                description="要加入语音通话的 QQ 群号；留空时自动使用当前群号",
                required=False,
            ),
            ToolParameterInfo(
                name="group_name",
                param_type=ToolParamType.STRING,
                description="可选的群名称",
                required=False,
            ),
        ],
    )
    async def tool_join_group_voice_call(
        self,
        group_id: str = "",
        group_name: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._runtime is None or not self._runtime.status.ready:
            return {"success": False, "error": "QQ 通话运行时尚未就绪"}
        ctx_group_id, ctx_group_name = _extract_group_context(kwargs)
        target_group_id = str(group_id or ctx_group_id).strip()
        target_group_name = str(group_name or ctx_group_name).strip()
        if not target_group_id:
            return {"success": False, "error": "缺少群号，无法加入群语音通话"}
        return await self._runtime.join_group_call(
            target_group_id,
            group_name=target_group_name,
        )

    @Tool(
        "leave_qq_voice_call",
        description="当群友或用户要求机器人退出当前 QQ 语音通话/下麦/挂断电话时调用",
        brief_description="退出当前 QQ 语音通话（下麦）",
        parameters=[],
    )
    async def tool_leave_voice_call(self, **kwargs: Any) -> dict[str, Any]:
        if self._runtime is None or not self._runtime.status.ready:
            return {"success": False, "error": "QQ 通话运行时尚未就绪"}
        return await self._runtime.leave_call()

    @API(
        "get_call_status",
        description="获取 QQ 语音通话状态、链路耗时和最近一次记忆写回结果",
        version="1",
        public=True,
    )
    async def get_call_status(self, **kwargs: Any) -> dict[str, Any]:
        if self._runtime is None:
            return {
                "success": True,
                "enabled": self.config.plugin.enabled,
                "ready": False,
            }
        return {
            "success": True,
            "enabled": self.config.plugin.enabled,
            **self._runtime.status.to_dict(),
        }

    @API(
        "join_group_call",
        description="主动加入指定 QQ 群的语音通话",
        version="1",
        public=True,
    )
    async def join_group_call(
        self,
        group_id: str,
        group_name: str = "",
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._runtime is None or not self._runtime.status.ready:
            return {"success": False, "error": "QQ 通话运行时尚未就绪"}
        return await self._runtime.join_group_call(group_id, group_name=group_name)

    @API(
        "leave_call",
        description="退出当前 QQ 群语音通话或挂断 1v1 通话",
        version="1",
        public=True,
    )
    async def leave_call(self, **kwargs: Any) -> dict[str, Any]:
        if self._runtime is None or not self._runtime.status.ready:
            return {"success": False, "error": "QQ 通话运行时尚未就绪"}
        return await self._runtime.leave_call()

    @API(
        "set_call_mic",
        description="控制当前 QQ 语音通话的麦克风开关",
        version="1",
        public=True,
    )
    async def set_call_mic(self, open_mic: bool, **kwargs: Any) -> dict[str, Any]:
        if self._runtime is None or not self._runtime.status.ready:
            return {"success": False, "error": "QQ 通话运行时尚未就绪"}
        return await self._runtime.set_mic(open_mic)

    @API(
        "get_group_room_info",
        description="查询指定 QQ 群当前语音房间状态与成员数量",
        version="1",
        public=True,
    )
    async def get_group_room_info(self, group_id: str, **kwargs: Any) -> dict[str, Any]:
        if self._runtime is None or not self._runtime.status.ready:
            return {"success": False, "error": "QQ 通话运行时尚未就绪"}
        return await self._runtime.get_group_room_info(group_id)

    @API(
        "test_phone_reply",
        description="测试电话模式 LLM 回复；仅显式要求时才向当前电话播放",
        version="1",
        public=False,
    )
    async def test_phone_reply(
        self,
        text: str,
        speak: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._runtime is None or not self._runtime.status.ready:
            return {"success": False, "error": "QQ 通话运行时尚未就绪"}
        return await self._runtime.manual_chat(text, speak=speak)


def create_plugin() -> QQVoiceCallPlugin:
    return QQVoiceCallPlugin()
