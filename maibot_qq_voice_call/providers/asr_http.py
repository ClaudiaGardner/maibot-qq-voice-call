"""High-accuracy full-utterance DashScope HTTP ASR (qwen3-asr-flash)."""

from __future__ import annotations

import base64
import os
import time
from collections.abc import Iterable

from aiohttp import ClientSession, ClientTimeout

from ..config import ASRSection
from ..models import RuntimeStatus


class DashScopeHTTPASR:
    """Bidirectional full-utterance ASR with rich Chinese context biasing."""

    def __init__(
        self,
        session: ClientSession,
        config: ASRSection,
        status: RuntimeStatus,
        logger,
    ) -> None:
        self.session = session
        self.config = config
        self.status = status
        self.logger = logger
        self.api_key = os.getenv(config.api_key_env, "").strip()
        if not self.api_key:
            raise RuntimeError(f"HTTP ASR API Key 为空: {config.api_key_env}")
        self.model = config.model.strip() or "qwen3-asr-flash"
        self.url = str(getattr(config, "http_url", "") or "").strip() or (
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/"
            "multimodal-generation/generation"
        )
        self.context_prompt = self._build_context_prompt(())

    def _build_context_prompt(self, terms: Iterable[str]) -> str:
        seen: set[str] = set()
        items: list[str] = []
        base_hint = str(getattr(self.config, "corpus_hint", "") or "").strip()
        for raw in (*terms, base_hint):
            for part in str(raw or "").replace("，", " ").replace(",", " ").split():
                term = part.strip()
                if not term or term == "用户" or term in seen:
                    continue
                seen.add(term)
                items.append(term)
        return "、".join(items[:24])

    def set_corpus_terms(self, terms: Iterable[str]) -> None:
        self.context_prompt = self._build_context_prompt(terms)

    @staticmethod
    def extract_transcript(payload: dict) -> str:
        output = payload.get("output")
        if not isinstance(output, dict):
            return ""
        choices = output.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if isinstance(content, list):
            texts = [
                str(part.get("text") or "")
                for part in content
                if isinstance(part, dict) and part.get("text")
            ]
            return "".join(texts).strip()
        return str(content or "").strip()

    def _is_prompt_echo(self, transcript: str) -> bool:
        cleaned = transcript.strip()
        if not cleaned or not self.context_prompt:
            return False
        if cleaned == self.context_prompt or cleaned in self.context_prompt:
            return True
        if self.context_prompt in cleaned:
            return True
        if cleaned.count("、") >= 4 and len(cleaned) >= 20:
            terms = [t for t in self.context_prompt.split("、") if t]
            hits = sum(1 for t in terms if t in cleaned)
            if hits >= 4:
                return True
        return False

    async def transcribe(self, wav_bytes: bytes) -> str:
        if not wav_bytes:
            return ""
        started_at = time.perf_counter()
        encoded = base64.b64encode(wav_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "input": {
                "messages": [
                    {"role": "system", "content": [{"text": self.context_prompt}]},
                    {
                        "role": "user",
                        "content": [{"audio": f"data:audio/wav;base64,{encoded}"}],
                    },
                ]
            },
            "parameters": {
                "asr_options": {
                    "language": "zh",
                    "enable_itn": True,
                }
            },
        }
        timeout = max(2.0, float(getattr(self.config, "final_timeout_seconds", 4.0)))
        async with self.session.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=ClientTimeout(total=timeout),
        ) as response:
            if response.status != 200:
                body = (await response.text())[:160]
                raise RuntimeError(f"DashScope HTTP ASR 失败({response.status}): {body}")
            data = await response.json()
        self.status.asr_connected = True
        self.status.last_asr_seconds = round(time.perf_counter() - started_at, 3)
        transcript = self.extract_transcript(data)
        if self._is_prompt_echo(transcript):
            self.logger.debug("过滤 HTTP ASR 静音词库回声: %s", transcript[:60])
            return ""
        return transcript
