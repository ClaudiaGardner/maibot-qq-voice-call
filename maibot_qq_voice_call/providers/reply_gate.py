"""Ultra-fast lightweight LLM gate deciding whether to chime in during group voice calls."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence

from aiohttp import ClientSession, ClientTimeout

from ..config import GroupCallSection

VALID_EMOTIONS = frozenset({"relaxed", "happy", "teasing", "emo", "excited", "neutral"})
VALID_REACTIONS = frozenset({"scream", "giggle", "gasp", "sigh", "gremlin", "beep"})

EMOTION_PROSODY_HINTS: dict[str, str] = {
    "happy": "语气轻快带点笑意，自然简短。",
    "teasing": "像熟人随口接梗一样轻松回一句，别用比喻模板。",
    "emo": "放慢语速，轻声温和地回应，别开玩笑。",
    "excited": "带点惊讶起哄的活泼语气，简短自然。",
    "relaxed": "",
    "neutral": "",
}


def infer_local_emotion(text: str) -> str:
    """Zero-latency fallback emotion tagger for wake-word or 1v1 turns."""

    cleaned = text.strip()
    emo_words = ("难过", "累了", "头疼", "不舒服", "烦死", "崩溃", "郁闷", "想哭", "难受")
    if any(k in cleaned for k in emo_words):
        return "emo"
    excited_words = ("我操", "卧槽", "离谱", "真神", "太秀", "牛逼", "我去", "啥玩意", "过热")
    if any(k in cleaned for k in excited_words):
        return "excited"
    happy_words = ("笑死", "哈哈", "开心", "太好了", "五杀", "赢了", "厉害", "好看")
    if any(k in cleaned for k in happy_words):
        return "happy"
    tease_words = ("笨", "糖", "豆包", "自言自语", "尖尖", "闭麦", "踢出去", "滚", "开挂")
    if any(k in cleaned for k in tease_words):
        return "teasing"
    return "relaxed"


def parse_gate_emotion_response(raw: str) -> tuple[bool, str]:
    action, emotion, _ = parse_gate_action_response(raw)
    return action == "YES", emotion


def parse_gate_action_response(raw: str) -> tuple[str, str, str]:
    """Parse `NO`, `REACT <tag>`, or `YES <emotion> [sfx_tag]`."""

    tokens = raw.strip().replace(",", " ").replace("，", " ").replace("|", " ").split()
    if not tokens:
        return "NO", "relaxed", ""
    head = tokens[0].upper().strip(".:;!?()[]")
    if head.startswith("REACT"):
        tag = ""
        for tok in tokens[1:]:
            cand = tok.strip(".:;!?()[]<>").lower()
            if cand in VALID_REACTIONS:
                tag = cand
                break
        return ("REACT", "excited", tag) if tag else ("NO", "relaxed", "")
    if head.startswith("YES") or head == "是":
        emotion = "relaxed"
        reaction = ""
        for tok in tokens[1:]:
            cand = tok.strip(".:;!?()[]<>").lower()
            if cand in VALID_EMOTIONS and emotion == "relaxed":
                emotion = cand
            elif cand in VALID_REACTIONS and not reaction:
                reaction = cand
        return "YES", emotion, reaction
    return "NO", "relaxed", ""


class GroupReplyGate:
    """Fast 1-token YES/NO classifier modeled after MaiBot's reply planner."""

    def __init__(
        self,
        session: ClientSession,
        config: GroupCallSection,
        logger,
    ) -> None:
        self.session = session
        self.config = config
        self.logger = logger
        self.model = config.reply_gate_model.strip()
        self.url = config.reply_gate_base_url.strip()
        self.api_key = os.getenv(config.reply_gate_api_key_env, "").strip()

    @property
    def available(self) -> bool:
        return bool(
            self.config.reply_gate_enabled
            and self.model
            and self.url
            and self.api_key
        )

    async def decide_action(
        self,
        *,
        bot_nickname: str,
        speaker_name: str,
        utterance: str,
        recent_lines: Sequence[str],
        seconds_since_last_reply: float | None,
        available_reactions: Sequence[str] = (),
        allow_reaction: bool = False,
        other_member_names: Sequence[str] = (),
    ) -> tuple[str, str, str]:
        """Fast reflex classifier returning `(YES|REACT|NO, emotion, reaction_tag)`."""

        if not self.available:
            return "NO", infer_local_emotion(utterance), ""

        history_block = "\n".join(recent_lines[-8:]) if recent_lines else "（暂无先前对话）"
        speaker_label = speaker_name or "群友"
        if seconds_since_last_reply is None:
            gap_note = "你最近还没发言过。"
        else:
            gap_note = f"距离你上一次开口大约过去了 {seconds_since_last_reply:.0f} 秒。"

        reaction_list = [
            tag.strip().lower()
            for tag in available_reactions
            if tag.strip().lower() in VALID_REACTIONS
        ]
        if allow_reaction and reaction_list:
            tags_str = "/".join(reaction_list)
            react_instruction = (
                f"你还可以做 Neuro 风格的瞬时非言语声带反应，输出：REACT <动作标签>\n"
                f"可用动作标签（{tags_str}）：\n"
                "- beep（有人爆粗口/骂脏话/说超离谱暴论时，立刻来一声消音哔声"
                "——只要有明显脏话骂人优先选 beep）\n"
                "- scream（突然炸图/翻车/吓一跳/大事故时短促惊叫）\n"
                "- gremlin（极度离谱/起哄发疯/阴阳怪气时短暂怪叫）\n"
                "- giggle（群友出大乐子/笑话时偷笑坏笑）\n"
                "- gasp（震惊/突然被秒/意外反转时倒吸凉气惊呼）\n"
                "- sigh（大家又搞砸了/无语摆烂时叹气）\n"
                "当这句话不需要长篇大论、但特别适合用一声灵动的哔声/怪叫/偷笑/惊呼/叹气"
                "来捧场整活时，优先输出 REACT <动作标签>（只选真正高能好笑的瞬间）！\n"
                "如果要开口说话且适合先来一声反应，可输出 YES <情绪标签> <动作标签>。\n"
            )
            tail_rule = "严格只输出 NO、REACT <动作标签> 或 YES <情绪标签> [动作标签]。"
        else:
            react_instruction = ""
            tail_rule = "严格只输出 NO 或 YES <情绪标签>。"

        member_names = [
            name.strip()
            for name in other_member_names
            if name and name.strip() and name.strip() != bot_nickname
        ]
        member_hint = (
            f"（如{'、'.join(member_names[:10])}等）"
            if member_names
            else "（如房间内其他群友的昵称或外号）"
        )
        messages = [
            {
                "role": "system",
                "content": (
                    f"你是 QQ 群语音通话里的发言与瞬时反应控制器，机器人叫「{bot_nickname}」。\n"
                    "请判断群友最新这句话，机器人应该保持静默（NO）、"
                    "开口回复（YES），还是做瞬时声音反应（REACT）。\n"
                    "【最高优先级静默红线 — 满足任意一条，无论多久没说话都必须输出 NO】：\n"
                    f"1. 句中明确在喊别的群友昵称或找别人说话{member_hint}，且没点名机器人；\n"
                    "2. 普通的游戏内报点、操作指挥、教玩法、核对建筑/数值/装备"
                    "（如拉导线、接变压器、看过滤器、放技能、报伤害），"
                    "没有明显翻车笑点也没找机器人；\n"
                    "3. 纯附和、填充词或 1~4 字碎片（如“对呀”“吃”“四千”“哦”“行吧”“嗯”）；\n"
                    "4. 机器人刚在 12 秒内发过言，且对方不是明确追问或直接回应机器人；\n"
                    "5. 识别破碎、半句话或没头没尾的短语。\n\n"
                    "不触发红线时，按以下规则选择：\n"
                    "不回复只输出：NO\n"
                    "要回复输出：YES <情绪标签>（relaxed/happy/teasing/emo/excited/neutral）\n"
                    f"{react_instruction}"
                    "输出 YES 的情况：\n"
                    "1. 对方明确在跟机器人说话、问机器人问题、直接回应机器人刚才那句话，"
                    "或在调侃/评价机器人；\n"
                    "2. 未触发任何静默红线、距离机器人上次发言已超过 25 秒，且当前是一句完整有趣、"
                    "带有明显情绪/吐槽/整活/乐子、适合熟人顺口接梗的聊天。\n"
                    f"{tail_rule}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{gap_note}\n"
                    f"最近群语音记录：\n{history_block}\n\n"
                    f"最新发言：\n[{speaker_label}]: {utterance}\n\n"
                    "请输出指令："
                ),
            },
        ]

        started_at = time.perf_counter()
        try:
            async with self.session.post(
                self.url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "max_tokens": 10,
                    "temperature": 0.1,
                    "enable_thinking": False,
                },
                timeout=ClientTimeout(
                    total=max(0.3, float(self.config.reply_gate_timeout_seconds))
                ),
            ) as response:
                elapsed_ms = (time.perf_counter() - started_at) * 1000
                if response.status != 200:
                    body = (await response.text())[:160]
                    self.logger.warning(
                        "群语音发言门控请求失败(%d, %.0fms): %s",
                        response.status,
                        elapsed_ms,
                        body,
                    )
                    return "NO", "relaxed", ""
                data = await response.json()
        except Exception as exc:
            self.logger.warning("群语音发言门控异常，默认静默: %s", exc)
            return "NO", "relaxed", ""

        choices = data.get("choices") if isinstance(data, dict) else None
        raw = ""
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            raw = str(message.get("content") or "").strip()
        action, emotion, reaction = parse_gate_action_response(raw)
        if action == "REACT" and (not allow_reaction or reaction not in reaction_list):
            action, reaction = "NO", ""
        if action == "YES":
            if emotion == "relaxed":
                emotion = infer_local_emotion(utterance)
            if not allow_reaction or reaction not in reaction_list:
                reaction = ""
        self.logger.info(
            "群语音瞬时反射(%s, %.0fms): %s(%s%s) -> [%s] %s",
            self.model,
            (time.perf_counter() - started_at) * 1000,
            action,
            reaction if action == "REACT" else emotion,
            f"+{reaction}" if action == "YES" and reaction else "",
            speaker_label,
            utterance,
        )
        return action, emotion, reaction

    async def decide_with_emotion(
        self,
        *,
        bot_nickname: str,
        speaker_name: str,
        utterance: str,
        recent_lines: Sequence[str],
        seconds_since_last_reply: float | None,
    ) -> tuple[bool, str]:
        action, emotion, _ = await self.decide_action(
            bot_nickname=bot_nickname,
            speaker_name=speaker_name,
            utterance=utterance,
            recent_lines=recent_lines,
            seconds_since_last_reply=seconds_since_last_reply,
        )
        return action == "YES", emotion

    async def should_reply(
        self,
        *,
        bot_nickname: str,
        speaker_name: str,
        utterance: str,
        recent_lines: Sequence[str],
        seconds_since_last_reply: float | None,
    ) -> bool:
        decision, _ = await self.decide_with_emotion(
            bot_nickname=bot_nickname,
            speaker_name=speaker_name,
            utterance=utterance,
            recent_lines=recent_lines,
            seconds_since_last_reply=seconds_since_last_reply,
        )
        return decision
