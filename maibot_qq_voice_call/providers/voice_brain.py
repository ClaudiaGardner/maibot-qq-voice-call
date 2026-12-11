"""Flagship fast text brain for high-IQ, in-character voice call replies."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Sequence

from aiohttp import ClientSession, ClientTimeout

from ..config import RealtimeSection
from ..text import WAIT_TOKEN, clean_tts_text

BRAIN_VALID_EMOTIONS = frozenset(
    {
        "relaxed",
        "happy",
        "teasing",
        "emo",
        "excited",
        "hesitant",
        "neutral",
        "gremlin",
        "giggle",
        "whisper",
    }
)

EXPRESSIVE_EMOTIONS = frozenset({"gremlin", "giggle", "whisper", "excited"})

BRAIN_PROSODY_HINTS: dict[str, str] = {
    "relaxed": "用自然松弛、像熟人随口聊天的口语念出。",
    "happy": "用轻快开心、带着笑意的自然口语念出。",
    "teasing": "用轻松俏皮、带点熟人笑意和调侃感的口语念出。",
    "emo": "放慢语速，用温柔真诚、轻轻安慰的口语念出。",
    "excited": "用带着惊讶、起哄或夸张活力的口语念出，语调有明显起伏。",
    "hesitant": "用略带犹豫、嘀咕思考的口语念出。",
    "neutral": "用自然随和、清晰平稳的口语念出。",
    "gremlin": "用小恶魔发疯怪叫、戏精夸张破音的灵动语气喊出来，语调起伏大、可自然拖长音。",
    "giggle": "用憋不住坏笑、边偷笑边说话的俏皮语气念出，可自然带轻笑气声。",
    "whisper": "突然压低声音，用神秘兮兮悄悄话、气声吐槽的语气轻声说出来。",
}

_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001faff"
    "\U00002600-\U000027bf"
    "\U0000fe0f"
    "]+",
    flags=re.UNICODE,
)
_TAG_RE = re.compile(r"</?[^>\n]{1,16}>")
_ZH_EMOTION_MAP: dict[str, str] = {
    "开心": "happy",
    "笑": "happy",
    "笑死": "happy",
    "调侃": "teasing",
    "俏皮": "teasing",
    "轻松": "relaxed",
    "日常": "relaxed",
    "无奈": "relaxed",
    "安慰": "emo",
    "悲伤": "emo",
    "低落": "emo",
    "激动": "excited",
    "惊讶": "excited",
    "起哄": "excited",
    "犹豫": "hesitant",
    "彷徨": "hesitant",
    "平静": "neutral",
}


def parse_brain_reply(raw: str) -> tuple[str, str]:
    """Parse `<emotion>|<reply>` or `[WAIT]` into `(spoken_text, emotion)`."""

    text = raw.strip()
    if not text:
        return "", "relaxed"
    upper = text.upper()
    if upper == WAIT_TOKEN or upper.startswith("[WAIT]") or upper == "WAIT":
        return "", "relaxed"

    emotion = "relaxed"
    body = text
    if text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                raw_emo = str(obj.get("emotion") or "").strip().lower()
                raw_body = str(
                    obj.get("reply") or obj.get("text") or obj.get("content") or ""
                ).strip()
                if raw_emo in BRAIN_VALID_EMOTIONS:
                    emotion = raw_emo
                elif raw_emo in _ZH_EMOTION_MAP:
                    emotion = _ZH_EMOTION_MAP[raw_emo]
                if raw_body:
                    body = raw_body
        except Exception:
            pass
    sep = "|" if "|" in body else ("｜" if "｜" in body else "")
    if sep:
        head, rest = body.split(sep, 1)
        cand = head.strip().strip("[]()<>《》【】").lower()
        if cand in BRAIN_VALID_EMOTIONS:
            emotion = cand
            body = rest.strip()
        elif cand in _ZH_EMOTION_MAP:
            emotion = _ZH_EMOTION_MAP[cand]
            body = rest.strip()
        elif head.strip().startswith("<") and head.strip().endswith(">"):
            body = rest.strip()

    if body.strip().upper().startswith(WAIT_TOKEN):
        return "", emotion
    stripped = body.strip()
    if stripped.startswith("<") and stripped.endswith(">") and stripped.count("<") == 1:
        body = stripped[1:-1].strip()
    body = _TAG_RE.sub("", body)
    body = _EMOJI_RE.sub("", body)
    body = clean_tts_text(body, max_chars=80)
    if not body or body == WAIT_TOKEN:
        return "", emotion
    return body, emotion


class VoiceBrain:
    """Fast flagship text LLM that generates witty, context-aware voice replies."""

    def __init__(
        self,
        session: ClientSession,
        config: RealtimeSection,
        logger,
    ) -> None:
        self.session = session
        self.config = config
        self.logger = logger
        self.model = str(getattr(config, "brain_model", "") or "").strip()
        self.url = str(getattr(config, "brain_base_url", "") or "").strip()
        env_name = str(getattr(config, "brain_api_key_env", "") or "DASHSCOPE_API_KEY").strip()
        self.api_key = os.getenv(env_name, "").strip()

    @property
    def available(self) -> bool:
        return bool(self.model and self.url and self.api_key)

    async def summarize_scene(
        self,
        *,
        recent_lines: Sequence[str],
        previous_summary: str = "",
        model_override: str = "",
    ) -> str:
        """Maintain a 1-2 sentence rolling summary of the active game/topic/scene."""

        if not self.available or not recent_lines:
            return previous_summary
        model_name = model_override.strip() or self.model
        history_block = "\n".join(recent_lines[-20:])
        prev_block = f"此前场景摘要：{previous_summary}\n" if previous_summary else ""
        try:
            async with self.session.post(
                self.url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "你是 QQ 群语音通话的实时场景记录员。"
                                "根据最近对话，用 1~2 句简短中文（不超过 90 字）总结："
                                "1. 大家此刻正在玩什么游戏或聊什么主题"
                                "（保留具体游戏名与机制，如《缺氧》的管道/发电/液门/铅导线）；"
                                "2. 主要是哪几位群友在互动、正在发生什么梗。"
                                "只陈述事实，不加评价，不编造没说过的内容。"
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"{prev_block}最近群语音记录：\n"
                                f"{history_block}\n\n更新场景摘要："
                            ),
                        },
                    ],
                    "max_tokens": 110,
                    "temperature": 0.1,
                    "enable_thinking": False,
                },
                timeout=ClientTimeout(total=4.0),
            ) as response:
                if response.status != 200:
                    return previous_summary
                data = await response.json()
        except Exception:
            return previous_summary
        choices = data.get("choices") if isinstance(data, dict) else None
        if isinstance(choices, list) and choices:
            content = str(choices[0].get("message", {}).get("content") or "").strip()
            if content:
                return content[:160]
        return previous_summary

    async def generate(
        self,
        *,
        bot_nickname: str,
        bot_identity: str,
        prompt_context: str,
        is_group: bool,
        speaker_name: str,
        utterance: str,
        recent_lines: Sequence[str],
        wake_matched: bool,
        seconds_since_last_reply: float | None = None,
        scene_summary: str = "",
        extra_instructions: str = "",
    ) -> tuple[str, str]:
        if not self.available:
            return "", "relaxed"

        nick = bot_nickname or "Casey"
        sys_parts: list[str] = []
        if bot_identity.strip():
            # Keep core persona & relationships concise so brain latency stays low.
            sys_parts.append(bot_identity.strip()[:360])
        if is_group:
            sys_parts.append(
                f"你现在正作为「{nick}」在 QQ 群语音通话里跟几个很熟的朋友边挂机边聊天。\n"
                "【最重要：看懂当前情境 + 绝对去 AI 味】\n"
                "1. 先结合【当前房间实时情境】和带时间线的最近聊天看懂他们在玩什么、"
                "谁在跟谁说话。"
                "严禁把正在聊的游戏设定（如沙盒/联机游戏的建筑、管道、装备、技能）当成现实生活，"
                "严禁把群友的昵称或外号当成现实物品瞎扯！\n"
                "2. 真人在语音里说话都很短、很随意、不工整，常常就 4~15 个字"
                "（比如“哈哈点错啥了这是”“笑死，什么荷塘”“妈你咋还急眼了”“铅当导线挺好用的呀”）。\n"
                "3. 严禁像脱口秀评委或抖音神评一样总结点评！严禁“你这XX也太YY了”"
                "“这X得，Y都得愣一下”“合着你们…”“XX：我太难了”“给我整不会了”这种 AI 抖机灵句式！\n"
                "4. 不要书面语、不要客服腔、不要用「您」、"
                "不要每句开头都喊网名、不要输出 JSON 或 emoji。\n"
                "5. 格式严格为：<情绪>|<一句很短的大白话>（或只输出 [WAIT]）。\n"
                "情绪可选：relaxed/happy/teasing/excited/hesitant/emo/neutral，"
                "高能整活瞬间也可用 gremlin（怪叫起哄）/ giggle（憋笑）"
                "/ whisper（压低声音说悄悄话）。"
            )
        else:
            sys_parts.append(
                f"你现在正作为「{nick}」和对方进行一对一 QQ 语音通话。\n"
                "1. 像熟人打电话一样自然、简短、口语化地回复（通常 1~2 句短话，8~35 字）。\n"
                "2. 不要客服腔、不要书面语、不要用「您」、不要输出 emoji/括号动作/Markdown。\n"
                "3. 回复格式严格为：<情绪标签>|<要说的话>。\n"
                "情绪标签从 relaxed/happy/teasing/emo/excited/hesitant/neutral 选最贴切的 1 个。"
            )
        if extra_instructions.strip():
            sys_parts.append(extra_instructions.strip()[:200])
        if prompt_context.strip():
            sys_parts.append(prompt_context.strip()[:720])
        if scene_summary.strip():
            sys_parts.append(f"【当前房间实时情境】\n{scene_summary.strip()}")

        history_block = "\n".join(recent_lines[-20:]) if recent_lines else "（刚进入房间）"
        speaker_label = speaker_name or ("群友" if is_group else "对方")
        if wake_matched or not is_group:
            wake_note = (
                "（注意：对方这句明确喊了你或直接对着你说，"
                "请结合当前情境自然回应，不要输出 [WAIT]。）\n"
            )
        elif seconds_since_last_reply is not None and seconds_since_last_reply <= 12.0:
            wake_note = (
                f"（注意：你 {seconds_since_last_reply:.0f} 秒前刚说过一句话。"
                "如果对方这句明显是在接你刚才说的话、反问你或吐槽你，"
                "请直接自然回一句，不要输出 [WAIT]！"
                "只有确定对方完全在跟别人聊别的事，才输出 [WAIT]。）\n"
            )
        elif seconds_since_last_reply is None or seconds_since_last_reply >= 30.0:
            gap_text = (
                "还没开口过"
                if seconds_since_last_reply is None
                else f"已经安静听了 {seconds_since_last_reply:.0f} 秒"
            )
            wake_note = (
                f"（你{gap_text}。如果这句话有槽点、吐槽、笑点或能像熟人陪玩一样顺口接一句，"
                "就结合当前情境随口搭一句很短的大白话；"
                "只有完全插不上嘴的碎片/报点才输出 [WAIT]。）\n"
            )
        else:
            wake_note = (
                f"（你 {seconds_since_last_reply:.0f} 秒前说过话。"
                "如果是在回应你或很好接就随口搭一句，纯粹群友互聊没找你则输出 [WAIT]。）\n"
            )
        user_content = (
            f"最近通话/群文字记录（按时间顺序）：\n{history_block}\n\n"
            f"最新这句：\n[{speaker_label}]: {utterance}\n"
            f"{wake_note}"
            "请按格式输出："
        )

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
                    "messages": [
                        {"role": "system", "content": "\n\n".join(sys_parts)},
                        {"role": "user", "content": user_content},
                    ],
                    "max_tokens": 96,
                    "temperature": float(getattr(self.config, "brain_temperature", 0.7)),
                    "enable_thinking": False,
                },
                timeout=ClientTimeout(
                    total=max(1.0, float(getattr(self.config, "brain_timeout_seconds", 6.0)))
                ),
            ) as response:
                elapsed = time.perf_counter() - started_at
                if response.status != 200:
                    body = (await response.text())[:160]
                    self.logger.warning(
                        "语音大脑请求失败(%s, %d, %.2fs): %s",
                        self.model,
                        response.status,
                        elapsed,
                        body,
                    )
                    return "", "relaxed"
                data = await response.json()
        except Exception as exc:
            self.logger.warning("语音大脑调用异常(%s): %s", self.model, exc)
            return "", "relaxed"

        choices = data.get("choices") if isinstance(data, dict) else None
        raw = ""
        if isinstance(choices, list) and choices:
            message = choices[0].get("message", {})
            raw = str(message.get("content") or "").strip()
        reply_text, emotion = parse_brain_reply(raw)
        self.logger.info(
            "语音大脑(%s, %.3fs): %s",
            self.model,
            time.perf_counter() - started_at,
            f"{emotion}|{reply_text}" if reply_text else "[WAIT]",
        )
        return reply_text, emotion
