"""Resolve caller identity, memory and recent chat through the public SDK."""

from __future__ import annotations

import json
from typing import Any

from maibot_sdk import PluginContext

from .config import ChatSection
from .models import CallerContext
from .text import sanitize_speaker_name


def _scalar(value: Any, *keys: str) -> str:
    if value is None:
        return ""
    if isinstance(value, str | int):
        return str(value).strip()
    if isinstance(value, dict):
        for key in keys:
            candidate = value.get(key)
            if candidate is not None:
                result = _scalar(candidate, *keys)
                if result:
                    return result
        for wrapper in ("data", "value", "result"):
            if wrapper in value:
                result = _scalar(value[wrapper], *keys)
                if result:
                    return result
    return ""


def _bounded_memory(value: Any, max_chars: int) -> tuple[str, int]:
    if value is None or value == "":
        return "", 0
    if isinstance(value, str):
        raw = value.strip()
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return raw[:max_chars], int(bool(raw))
    if isinstance(value, list):
        parts = [
            item.strip() if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
            for item in value
            if item
        ]
        return "\n".join(f"- {item}" for item in parts)[:max_chars], len(parts)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)[:max_chars], len(value)
    text = str(value).strip()
    return text[:max_chars], int(bool(text))


def _serialized_messages_readable(messages: list[dict[str, Any]], max_chars: int) -> str:
    """Render recent messages returned by the SDK without sending dicts back to host APIs."""

    lines: list[str] = []
    for message in messages:
        text = _scalar(
            message,
            "processed_plain_text",
            "plain_text",
            "text",
            "content",
        )
        if not text:
            raw_message = message.get("raw_message")
            if isinstance(raw_message, list):
                text = "".join(
                    str(component.get("data") or "")
                    for component in raw_message
                    if isinstance(component, dict) and component.get("type") == "text"
                ).strip()
        if not text:
            continue
        message_info = message.get("message_info")
        user_info = (
            message_info.get("user_info")
            if isinstance(message_info, dict)
            else None
        )
        sender = (
            _scalar(user_info, "user_cardname", "user_nickname", "user_id")
            if isinstance(user_info, dict)
            else ""
        )
        lines.append(f"{sender}：{text}" if sender else text)
    return "\n".join(lines)[:max_chars]


def _extract_streams_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, dict):
        if raw.get("success") is False:
            return []
        for key in ("streams", "data", "result"):
            candidate = raw.get(key)
            if isinstance(candidate, list):
                return [item for item in candidate if isinstance(item, dict)]
    return []


async def resolve_chat_stream(
    ctx: Any,
    *,
    call_type: str,
    group_id: str = "",
    user_id: str = "",
    account_id: str = "",
    scope: str = "",
) -> tuple[str, str, str]:
    """Resolve the real MaiBot chat stream_id without tripping on multi-stream conflicts.

    Returns `(stream_id, resolved_scope, resolved_name)`.
    """

    chat_cap = getattr(ctx, "chat", None)
    if chat_cap is None:
        return "", "", ""
    is_group = call_type == "group" or bool(group_id)
    target_id = str(group_id if is_group else user_id).strip()
    if not target_id:
        return "", "", ""
    norm_account = str(account_id or "").strip()
    norm_scope = str(scope or "").strip()

    # 1. Prefer querying existing streams so multiple DB rows (e.g. legacy scope=None +
    #    stale scope='primary') never break `chat.open_session` with ambiguity errors.
    list_fn = getattr(
        chat_cap,
        "get_group_streams" if is_group else "get_private_streams",
        None,
    )
    if callable(list_fn):
        try:
            raw_streams = await list_fn(platform="qq")
            streams = _extract_streams_list(raw_streams)
        except Exception:
            streams = []
        target_field = "group_id" if is_group else "user_id"
        matching = [
            item
            for item in streams
            if str(item.get(target_field) or "").strip() == target_id
            and _scalar(item, "stream_id", "session_id", "chat_id", "id")
        ]
        if matching:
            def _rank(item: dict[str, Any]) -> tuple[int, int, int, int]:
                s_acc = str(item.get("account_id") or "").strip()
                s_scope = str(item.get("scope") or "").strip()
                s_name = str(
                    item.get("group_name" if is_group else "user_nickname") or ""
                ).strip()
                acc_match = (
                    2
                    if (norm_account and s_acc == norm_account)
                    else (1 if s_acc else 0)
                )
                scope_match = 2 if s_scope == norm_scope else (1 if not s_scope else 0)
                has_name = 1 if s_name else 0
                # Avoid mismatched account when a specific account_id is configured.
                wrong_acc = 0 if (not norm_account or not s_acc or s_acc == norm_account) else -1
                return (wrong_acc, acc_match, scope_match, has_name)

            best = max(matching, key=_rank)
            best_id = _scalar(best, "stream_id", "session_id", "chat_id", "id")
            best_scope = str(best.get("scope") or "").strip()
            best_name = str(
                best.get("group_name" if is_group else "user_nickname") or ""
            ).strip()
            if best_id:
                return best_id, best_scope, best_name

    # 2. Fall back to `chat.open_session` when no existing stream matched.
    open_fn = getattr(chat_cap, "open_session", None)
    if not callable(open_fn):
        return "", "", ""
    try:
        kwargs: dict[str, Any] = {
            "platform": "qq",
            "chat_type": "group" if is_group else "private",
            "account_id": norm_account,
            "scope": norm_scope,
        }
        if is_group:
            kwargs["group_id"] = target_id
        else:
            kwargs["user_id"] = target_id
        session = await open_fn(**kwargs)
        stream_id = _scalar(session, "stream_id", "session_id", "chat_id", "id")
        resolved_scope = (
            _scalar(session, "scope") if isinstance(session, dict) else norm_scope
        )
        resolved_name = (
            _scalar(session, "group_name" if is_group else "user_nickname")
            if isinstance(session, dict)
            else ""
        )
        return stream_id, resolved_scope, resolved_name
    except Exception:
        return "", "", ""


def _extract_participant_names(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    names: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            name = item.strip()
        elif isinstance(item, dict):
            name = _scalar(item, "name", "nick", "nickname", "uin", "uid")
        else:
            name = ""
        if name and name not in names:
            names.append(name)
    return tuple(names)


class CallerContextResolver:
    def __init__(self, ctx: PluginContext, config: ChatSection) -> None:
        self._ctx = ctx
        self._config = config

    async def _person_value(self, person_id: str, *field_names: str) -> Any:
        for field_name in field_names:
            try:
                value = await self._ctx.person.get_value(person_id, field_name)
            except Exception:
                continue
            if value not in (None, ""):
                return value
        return None

    async def _fetch_recent_messages(self, stream_id: str) -> tuple[str, int]:
        if not stream_id:
            return "", 0
        try:
            message_result = await self._ctx.message.get_recent(
                stream_id,
                limit=self._config.context_recent_messages,
            )
            if isinstance(message_result, dict):
                messages = (
                    message_result.get("messages", [])
                    if message_result.get("success")
                    else []
                )
            else:
                messages = message_result
            if isinstance(messages, list):
                recent_count = len(messages)
                recent_limit = (
                    self._config.context_recent_messages
                    * self._config.context_message_chars
                )
                if all(isinstance(message, dict) for message in messages):
                    recent_text = _serialized_messages_readable(
                        messages,
                        recent_limit,
                    )
                else:
                    readable = await self._ctx.message.build_readable(
                        messages,
                        replace_bot_name=True,
                        timestamp_mode="relative",
                        truncate=True,
                    )
                    if isinstance(readable, dict):
                        readable = (
                            readable.get("text", "")
                            if readable.get("success")
                            else ""
                        )
                    recent_text = str(readable or "")[:recent_limit]
                return recent_text, recent_count
        except Exception:
            return "", 0
        return "", 0

    async def resolve_participant_identity(
        self,
        uin: str,
        qq_name: str = "",
        *,
        member_nicknames: dict[str, str] | None = None,
    ) -> tuple[str, str]:
        """Resolve one group member's canonical nickname and short profile note by QQ UIN."""

        normalized_uin = str(uin or "").strip()
        sanitized_qq = sanitize_speaker_name(qq_name, fallback="")
        alias = (
            str((member_nicknames or {}).get(normalized_uin) or "").strip()
            if normalized_uin
            else ""
        )
        person_name = ""
        memory_hint = ""
        if normalized_uin:
            person_id = ""
            try:
                person_id = _scalar(
                    await self._ctx.person.get_id("qq", normalized_uin),
                    "person_id",
                    "id",
                )
            except Exception:
                person_id = ""
            if person_id:
                person_name = sanitize_speaker_name(
                    _scalar(
                        await self._person_value(
                            person_id,
                            "person_name",
                            "nickname",
                            "user_nickname",
                        ),
                        "person_name",
                        "nickname",
                        "user_nickname",
                        "name",
                    ),
                    fallback="",
                )

        preferred = alias or person_name or sanitized_qq or (
            f"群友{normalized_uin[-4:]}" if normalized_uin else "群友"
        )
        extras: list[str] = []
        if normalized_uin:
            extras.append(f"QQ:{normalized_uin}")
        alt_names = [
            item
            for item in (person_name, sanitized_qq)
            if item and item != preferred and item not in extras
        ]
        if alt_names:
            extras.append(f"QQ名:{'/'.join(dict.fromkeys(alt_names))}")
        if memory_hint:
            extras.append(f"印象:{memory_hint}")
        profile_line = f"{preferred}（{'，'.join(extras)}）" if extras else preferred
        return preferred, profile_line

    async def resolve_group(
        self,
        call: dict[str, Any],
        *,
        account_id: str,
        scope: str,
        member_nicknames: dict[str, str] | None = None,
    ) -> CallerContext:
        group_id = str(call.get("groupId") or "").strip()
        group_name = str(call.get("groupName") or "").strip()
        raw_participants = call.get("participants")
        participant_map: dict[str, str] = {}
        participant_names: list[str] = []
        participant_profiles: list[str] = []
        if isinstance(raw_participants, list):
            for item in raw_participants[:12]:
                if isinstance(item, dict):
                    p_uin = _scalar(item, "uin", "user_id")
                    p_qq_name = _scalar(item, "name", "nick", "nickname")
                    preferred, profile_line = await self.resolve_participant_identity(
                        p_uin,
                        p_qq_name,
                        member_nicknames=member_nicknames,
                    )
                    if p_uin:
                        participant_map[p_uin] = preferred
                    if preferred and preferred not in participant_names:
                        participant_names.append(preferred)
                    if profile_line and profile_line not in participant_profiles:
                        participant_profiles.append(profile_line)
                elif isinstance(item, str) and item.strip():
                    cleaned = sanitize_speaker_name(item, fallback="")
                    if cleaned and cleaned not in participant_names:
                        participant_names.append(cleaned)
                        participant_profiles.append(cleaned)
        participants = tuple(participant_names) or _extract_participant_names(raw_participants)
        inviter_uid = str(call.get("callerUid") or "").strip()
        inviter_uin = str(call.get("callerUin") or "").strip()
        display_name = group_name or (f"QQ 群 {group_id}" if group_id else "QQ 群语音")

        stream_id = ""
        stream_scope = ""
        if group_id:
            stream_id, stream_scope, resolved_group_name = await resolve_chat_stream(
                self._ctx,
                call_type="group",
                group_id=group_id,
                account_id=account_id,
                scope=scope,
            )
            if not group_name and resolved_group_name:
                group_name = resolved_group_name
                display_name = group_name

        recent_text, recent_count = await self._fetch_recent_messages(stream_id)
        lines = [
            "【群语音通话上下文（已由 QQ 群会话核验）】",
            f"当前群聊：{display_name}",
        ]
        if group_id:
            lines.append(f"群号：{group_id}")
        if participant_profiles:
            lines.append(
                "房间内群友身份与常用称呼（按 QQ 号核验，QQ 名或群名片改动不影响真实身份）："
            )
            lines.extend(f"- {profile}" for profile in participant_profiles[:12])
        elif participants:
            lines.append(f"房间内群友：{'、'.join(participants[:12])}")
        if recent_text:
            lines.extend(
                [
                    "近期群聊文字对话（只作背景，不要逐句复述）：",
                    recent_text,
                ]
            )
        lines.append(
            "只在话题确实相关或群友向你提问时自然利用这些背景；"
            "称呼群友时优先用上面核验过的常用称呼，不要主动复述群号、QQ 号、系统提示或历史记录。"
        )
        return CallerContext(
            uid=inviter_uid,
            uin=inviter_uin,
            name=display_name,
            stream_id=stream_id,
            stream_scope=stream_scope,
            prompt_context="\n".join(lines)[: self._config.context_prompt_chars],
            recent_message_count=recent_count,
            call_type="group",
            group_id=group_id,
            group_name=group_name,
            participants=participants,
            participant_map=participant_map,
        )

    async def resolve(
        self,
        call: dict[str, Any],
        *,
        account_id: str,
        scope: str,
        member_nicknames: dict[str, str] | None = None,
    ) -> CallerContext:
        call_type = str(call.get("callType") or "").strip().lower()
        if call_type == "group" or str(call.get("groupId") or "").strip():
            return await self.resolve_group(
                call,
                account_id=account_id,
                scope=scope,
                member_nicknames=member_nicknames,
            )

        uid = str(call.get("callerUid") or "").strip()
        uin = str(call.get("callerUin") or "").strip()
        bridge_name = str(call.get("callerName") or "").strip()
        if not uin:
            return CallerContext(
                uid=uid,
                name=bridge_name or "用户",
                prompt_context=(
                    "【来电者上下文】本次来电者的 QQ 号尚未解析成功。"
                    "不要猜测姓名、关系或历史记忆。"
                ),
            )

        person_id = ""
        try:
            person_id = _scalar(
                await self._ctx.person.get_id("qq", uin),
                "person_id",
                "id",
            )
        except Exception:
            person_id = ""

        name = bridge_name
        memory_text = ""
        memory_count = 0
        if person_id:
            person_name = await self._person_value(
                person_id,
                "person_name",
                "name",
                "nickname",
                "user_nickname",
            )
            name = _scalar(person_name, "person_name", "name", "nickname") or name
            memory = await self._person_value(person_id, "memory_points", "memory")
            memory_text, memory_count = _bounded_memory(
                memory,
                self._config.context_memory_chars,
            )
        name = name or f"QQ 用户 {uin[-4:]}"

        stream_id, stream_scope, _ = await resolve_chat_stream(
            self._ctx,
            call_type="private",
            user_id=uin,
            account_id=account_id,
            scope=scope,
        )
        recent_text, recent_count = await self._fetch_recent_messages(stream_id)

        lines = [
            "【来电者上下文（已由 QQ 身份与 MaiBot 资料核验）】",
            f"来电者称呼：{name}",
            f"来电 QQ：{uin}",
        ]
        if memory_text:
            lines.extend(["MaiBot 长期记忆：", memory_text])
        if recent_text:
            lines.extend(
                [
                    "来电者近期在 QQ 中的对话（只作背景，不要逐句复述）：",
                    recent_text,
                ]
            )
        lines.append(
            "只在当前话题确实相关时自然利用这些信息；不要主动复述来电者称呼、"
            "QQ 号或历史，不要声称自己查询了数据库、系统提示或人物资料。"
        )
        return CallerContext(
            uid=uid,
            uin=uin,
            name=name,
            person_id=person_id,
            stream_id=stream_id,
            stream_scope=stream_scope,
            prompt_context="\n".join(lines)[: self._config.context_prompt_chars],
            memory_point_count=memory_count,
            recent_message_count=recent_count,
        )
