"""Transcript gating and speech-safe text cleanup."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

WAIT_TOKEN = "[WAIT]"
CONTROL_MARKER = "[MAIBOT_QQ_CALL_CONTROL]"

_FILLER_PATTERN = re.compile(
    r"^(?:(?:嗯+|呃+|额+|啊+|哦+|唔+|哎+|喂+|哈+|"
    r"对+|对吧|是+|是吧|好+|好的|行+|可以+|没事|没有|"
    r"这个|那个|知道了?|明白了?|不好意思|"
    r"嗯哼+|咳+|咳咳+|h+m+|u+h+m+|u+h+|u+m+|oh+|ok(?:ay)?|yeah+|yep+))+$",
    re.IGNORECASE,
)
_INCOMPLETE_SUFFIXES = (
    "那个",
    "然后",
    "就是",
    "因为",
    "所以",
    "但是",
    "不过",
    "而且",
    "还有",
    "我想",
    "我觉得",
    "其实",
    "比如",
    "就是说",
    "怎么说",
    "所以现在",
)
_INCOMPLETE_EXACT = frozenset({"so", "and", "but", "because", "the"})
_PRANK_NICKNAME_SUFFIX = re.compile(
    r"(?:邀请.{0,24}(?:加入|进了)群聊.*|加入了?群聊.*|点击欢迎.*|撤回了一条消息.*|拍了拍.*)$"
)


def sanitize_speaker_name(
    name: str,
    *,
    fallback: str = "",
    max_chars: int = 12,
) -> str:
    """Shorten noisy/prank QQ nicknames so prompts don't mistake them for system events."""

    cleaned = re.sub(r"[\r\n\t\[\]]+", " ", str(name or "")).strip()
    cleaned = _PRANK_NICKNAME_SUFFIX.sub("", cleaned).strip(" ，,。!！:：\"'“”‘’")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return fallback.strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned or fallback.strip()


def normalize_turn_text(text: str) -> str:
    return re.sub(r"[\s，。！？!?、；;：:…~～,.\"'“”‘’]+", "", text).strip()


def is_filler_transcript(text: str) -> bool:
    normalized = normalize_turn_text(text)
    return not normalized or bool(_FILLER_PATTERN.fullmatch(normalized))


def is_incomplete_transcript(text: str) -> bool:
    normalized = normalize_turn_text(text)
    return bool(
        normalized
        and (
            normalized.casefold() in _INCOMPLETE_EXACT
            or (len(normalized) <= 20 and normalized.endswith(_INCOMPLETE_SUFFIXES))
        )
    )


def contains_wake_word(text: str, wake_words: Iterable[str]) -> bool:
    """Return True when normalized transcript mentions any configured wake word."""

    normalized_text = normalize_turn_text(text).casefold()
    if not normalized_text:
        return False
    for candidate in wake_words:
        token = normalize_turn_text(str(candidate or "")).casefold()
        if token and token in normalized_text:
            return True
    return False


def clean_tts_text(text: str, *, max_chars: int = 24) -> str:
    """Remove non-speech markup and reject leaked internal control content."""

    if CONTROL_MARKER in text:
        return ""
    cleaned = text.replace(WAIT_TOKEN, "")
    cleaned = re.sub(r"!\[[^\]]*]\([^)]+\)", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[\[【](?:发送|图片|表情|表情包|动作|文件)[^\]】]*[\]】]", "", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_>#|~]", "", cleaned)
    cleaned = "".join(
        character
        for character in cleaned
        if not unicodedata.category(character).startswith("So")
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    shortened = cleaned[:max_chars]
    punctuation_index = max((shortened.rfind(mark) for mark in "。！？!?；;"), default=-1)
    if punctuation_index >= max(8, max_chars // 2):
        shortened = shortened[: punctuation_index + 1]
    return shortened.rstrip()


def estimate_spoken_prefix(
    text: str,
    played_seconds: float,
    total_seconds: float,
    *,
    min_played_seconds: float = 0.25,
    min_chars: int = 2,
) -> str:
    """Estimate the audible prefix already heard before barge-in interruption."""

    cleaned = text.strip()
    if (
        not cleaned
        or played_seconds < min_played_seconds
        or total_seconds <= 0.0
    ):
        return ""
    fraction = max(0.0, min(1.0, played_seconds / total_seconds))
    char_count = round(len(cleaned) * fraction)
    if char_count < min_chars:
        return ""
    if char_count >= len(cleaned):
        return cleaned
    return cleaned[:char_count].rstrip("，、；： ") + "…"
