"""Stream Qwen3 cloned speech directly into the QQ microphone sink."""

from __future__ import annotations

import array
import asyncio
import base64
import contextlib
import json
import math
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

from aiohttp import ClientSession, ClientWSTimeout, WSMsgType

from ..config import AudioSection, TTSSection
from ..models import RuntimeStatus
from .asr_dashscope import _model_url


class TTSPlaybackInterrupted(Exception):
    """Raised when barge-in interrupts a TTS turn before playback completes."""

    def __init__(
        self,
        *,
        played_seconds: float = 0.0,
        total_seconds: float = 0.0,
    ) -> None:
        super().__init__("TTS playback interrupted")
        self.played_seconds = max(0.0, played_seconds)
        self.total_seconds = max(0.0, total_seconds)


_GAIN_LUT_CACHE: dict[tuple[float, float, float], array.array] = {}


def _get_gain_lut(gain_db: float, knee_dbfs: float, ceiling_dbfs: float) -> array.array:
    cache_key = (gain_db, knee_dbfs, ceiling_dbfs)
    cached = _GAIN_LUT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    gain = 10 ** (gain_db / 20)
    knee = 10 ** (knee_dbfs / 20)
    ceiling = 10 ** (ceiling_dbfs / 20)
    width = max(1e-6, ceiling - knee)
    lut = array.array("h", [0] * 65536)
    for raw in range(-32768, 32768):
        amplified = raw / 32768 * gain
        sign = -1 if amplified < 0 else 1
        magnitude = abs(amplified)
        if magnitude > knee:
            magnitude = knee + width * math.tanh((magnitude - knee) / width)
        limited = sign * min(magnitude, ceiling)
        lut[raw + 32768] = max(-32768, min(32767, round(limited * 32767)))
    if len(_GAIN_LUT_CACHE) >= 16:
        _GAIN_LUT_CACHE.clear()
    _GAIN_LUT_CACHE[cache_key] = lut
    return lut


def _is_recoverable_session_error(exc: BaseException) -> bool:
    if isinstance(exc, (TTSPlaybackInterrupted, asyncio.CancelledError)):
        return False
    message = str(exc).lower()
    markers = (
        "session_expired",
        "session expired",
        "invalid_request_error",
        "session",
        "websocket",
        "异常关闭",
        "连接已关闭",
        "尚未就绪",
        "broken pipe",
        "connection reset",
        "未返回音频",
    )
    return any(marker in message for marker in markers)


@dataclass(slots=True)
class TTSPlaybackHandle:
    """First-packet latency plus a future that resolves after audible playback."""

    first_audio_seconds: float
    completion: asyncio.Future[None]


class DashScopeRealtimeTTS:
    def __init__(
        self,
        session: ClientSession,
        config: TTSSection,
        audio: AudioSection,
        status: RuntimeStatus,
        logger,
    ) -> None:
        self.session = session
        self.config = config
        self.audio = audio
        self.status = status
        self.logger = logger
        self.api_key = os.getenv(config.api_key_env, "").strip()
        self.voice = os.getenv(config.voice_id_env, "").strip() or config.voice_id.strip()
        if not self.api_key:
            raise RuntimeError(f"实时 TTS API Key 为空: {config.api_key_env}")
        if not self.voice:
            raise RuntimeError(
                f"实时 TTS 克隆音色为空；请设置 tts.voice_id 或 {config.voice_id_env}"
            )
        self.url = _model_url(config.websocket_base_url, config.model)
        self.state_lock = asyncio.Lock()
        self.connection_lock = asyncio.Lock()
        self.turn_lock = asyncio.Lock()
        self.playback_process: asyncio.subprocess.Process | None = None
        self.websocket: Any | None = None
        self.receiver_task: asyncio.Task[None] | None = None
        self.warm_task: asyncio.Task[None] | None = None
        self.idle_task: asyncio.Task[None] | None = None
        self.ready_future: asyncio.Future[None] | None = None
        self.first_audio_future: asyncio.Future[float] | None = None
        self.playback_future: asyncio.Future[None] | None = None
        self.response_active = False
        self.response_started_at = 0.0
        self.playback_started_at = 0.0
        self.total_audio_seconds = 0.0
        self.playback_until = 0.0
        self.keep_warm = False
        self.closed = False
        self.generation = 0

    @staticmethod
    def event(event_type: str, **payload: object) -> dict[str, object]:
        return {
            "event_id": f"event_{uuid.uuid4().hex}",
            "type": event_type,
            **payload,
        }

    def gain_pcm16(
        self,
        audio: bytes,
        *,
        knee_dbfs: float = -6.0,
        ceiling_dbfs: float = -1.0,
    ) -> bytes:
        """Apply linear gain with a soft peak limiter."""

        if not audio or self.config.gain_db == 0:
            return audio
        lut = _get_gain_lut(self.config.gain_db, knee_dbfs, ceiling_dbfs)
        samples = array.array("h")
        samples.frombytes(audio)
        for index, sample in enumerate(samples):
            samples[index] = lut[sample + 32768]
        return samples.tobytes()

    def is_playing(self) -> bool:
        playback_grace = max(0.03, self.config.playback_latency_ms / 1000)
        return bool(
            self.response_active
            or self.playback_future is not None
            or time.monotonic() < self.playback_until + playback_grace
        )

    def _cancel_idle_release(self) -> None:
        idle_task = getattr(self, "idle_task", None)
        if idle_task is not None and not idle_task.done():
            idle_task.cancel()
        self.idle_task = None

    def _schedule_rewarm(self) -> None:
        if getattr(self, "closed", False) or not getattr(self, "keep_warm", True):
            return
        existing = getattr(self, "warm_task", None)
        if existing is not None and not existing.done():
            return
        warm_task = asyncio.create_task(self._warm_after_interrupt())
        warm_task.add_done_callback(self._consume_task_result)
        self.warm_task = warm_task

    def set_call_active(self, active: bool) -> None:
        self.keep_warm = active
        if active:
            self._cancel_idle_release()
            return
        idle_seconds = getattr(self.config, "idle_disconnect_seconds", 0.0)
        if idle_seconds > 0 and not getattr(self, "closed", False):
            self._cancel_idle_release()
            self.idle_task = asyncio.create_task(self._release_when_idle(idle_seconds))
            self.idle_task.add_done_callback(self._consume_task_result)

    def warm_for_call(self) -> None:
        self.set_call_active(True)
        self._schedule_rewarm()

    async def _release_when_idle(self, delay_seconds: float) -> None:
        try:
            await asyncio.sleep(delay_seconds)
        except asyncio.CancelledError:
            return
        if self.closed or self.keep_warm or self.is_playing():
            return
        async with self.connection_lock:
            if self.closed or self.keep_warm or self.is_playing():
                return
            if self.websocket is not None or self.playback_process is not None:
                self.logger.info("DashScope 实时 TTS 空闲超时，主动释放长连接避免会话过期")
                await self._disconnect_locked()

    def _consume_task_result(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            self.logger.error(
                "DashScope 实时 TTS 后台播放失败: %s",
                exception,
                exc_info=(type(exception), exception, exception.__traceback__),
            )

    @staticmethod
    def _consume_future_result(future: asyncio.Future[None]) -> None:
        if future.cancelled():
            return
        with contextlib.suppress(Exception):
            future.exception()

    async def _spawn_playback_process(self) -> asyncio.subprocess.Process:
        process_env = os.environ.copy()
        if self.audio.pulse_server:
            process_env["PULSE_SERVER"] = self.audio.pulse_server
        latency_ms = max(20, self.config.playback_latency_ms)
        process_time_ms = min(50, max(20, latency_ms // 4))
        return await asyncio.create_subprocess_exec(
            "pacat",
            "--playback",
            "--raw",
            "--format=s16le",
            f"--rate={self.config.sample_rate}",
            "--channels=1",
            f"--device={self.audio.playback_device}",
            "--client-name=maibot-qq-call-tts",
            f"--latency-msec={latency_ms}",
            f"--process-time-msec={process_time_ms}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env=process_env,
        )

    @staticmethod
    async def _terminate_process(
        process: asyncio.subprocess.Process | None,
    ) -> None:
        if process is None:
            return
        if process.stdin is not None:
            with contextlib.suppress(BrokenPipeError):
                process.stdin.close()
        if process.returncode is not None:
            return
        process.terminate()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=1)
        if process.returncode is None:
            process.kill()
            await process.wait()

    async def _disconnect_locked(self, *, interrupted: bool = False) -> None:
        async with self.state_lock:
            self.generation += 1
            task = self.receiver_task
            process = self.playback_process
            websocket = self.websocket
            ready_future = self.ready_future
            first_audio_future = self.first_audio_future
            playback_future = self.playback_future
            self.receiver_task = None
            self.playback_process = None
            self.websocket = None
            self.ready_future = None
            self.first_audio_future = None
            self.playback_future = None
            playback_started_at = getattr(self, "playback_started_at", 0.0)
            total_audio_seconds = getattr(self, "total_audio_seconds", 0.0)
            played_seconds = (
                max(0.0, time.monotonic() - playback_started_at)
                if playback_started_at > 0.0
                else 0.0
            )
            self.response_active = False
            self.response_started_at = 0.0
            self.playback_started_at = 0.0
            self.total_audio_seconds = 0.0
            self.playback_until = 0.0
            self.status.tts_connected = False
        if ready_future is not None and not ready_future.done():
            ready_future.cancel()
        if first_audio_future is not None and not first_audio_future.done():
            if interrupted:
                first_audio_future.set_exception(
                    TTSPlaybackInterrupted(
                        played_seconds=0.0,
                        total_seconds=total_audio_seconds,
                    )
                )
            else:
                first_audio_future.cancel()
        if playback_future is not None and not playback_future.done():
            if interrupted:
                playback_future.set_exception(
                    TTSPlaybackInterrupted(
                        played_seconds=played_seconds,
                        total_seconds=total_audio_seconds,
                    )
                )
            else:
                playback_future.set_exception(
                    RuntimeError("DashScope 实时 TTS 播放未完成，连接已关闭")
                )
        if websocket is not None and not websocket.closed:
            with contextlib.suppress(Exception):
                await websocket.close()
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self._terminate_process(process)

    async def _complete_playback(
        self,
        generation: int,
        playback_future: asyncio.Future[None],
    ) -> None:
        while not playback_future.done():
            async with self.state_lock:
                if (
                    generation != self.generation
                    or self.playback_future is not playback_future
                ):
                    return
                playback_grace = max(0.03, self.config.playback_latency_ms / 1000)
                remaining = self.playback_until + playback_grace - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
                continue
            async with self.state_lock:
                if (
                    generation == self.generation
                    and self.playback_future is playback_future
                ):
                    self.playback_future = None
                    self.first_audio_future = None
                    self.response_started_at = 0.0
                    self.playback_started_at = 0.0
                    self.total_audio_seconds = 0.0
                    if not playback_future.done():
                        playback_future.set_result(None)
            return

    async def _receive_events(
        self,
        websocket: Any,
        process: asyncio.subprocess.Process,
        generation: int,
    ) -> None:
        session_ready = False
        pending_prebuffer = bytearray()
        prebuffer_flushed = False
        active_turn_future: asyncio.Future[float] | None = None
        prebuffer_ms = (
            min(220, max(80, self.config.playback_latency_ms))
            if self.config.playback_latency_ms > 0
            else 0
        )
        prebuffer_bytes = int(self.config.sample_rate * 2 * prebuffer_ms / 1000)

        async def _write_pcm(
            audio: bytes,
            first_audio: asyncio.Future[float] | None,
            started_at: float,
        ) -> None:
            if process.stdin is None:
                raise RuntimeError("QQ 麦克风播放管道不可用")
            process.stdin.write(audio)
            await process.stdin.drain()
            now = time.monotonic()
            chunk_seconds = len(audio) / (self.config.sample_rate * 2)
            async with self.state_lock:
                if self.playback_started_at <= 0.0:
                    self.playback_started_at = now
                self.total_audio_seconds += chunk_seconds
                self.playback_until = (
                    max(now, self.playback_until) + chunk_seconds
                )
            if first_audio is not None and not first_audio.done():
                first_audio.set_result(time.perf_counter() - started_at)

        try:
            async for message in websocket:
                if message.type == WSMsgType.TEXT:
                    payload = json.loads(message.data)
                    event_type = str(payload.get("type") or "")
                    if event_type == "session.created":
                        await websocket.send_json(
                            self.event(
                                "session.update",
                                session={
                                    "voice": self.voice,
                                    "mode": "commit",
                                    "language_type": "Chinese",
                                    "response_format": "pcm",
                                    "sample_rate": self.config.sample_rate,
                                    "volume": 100,
                                    "speech_rate": self.config.speech_rate,
                                },
                            )
                        )
                    elif event_type == "session.updated":
                        session_ready = True
                        async with self.state_lock:
                            ready_future = self.ready_future
                            self.status.tts_connected = True
                        if ready_future is not None and not ready_future.done():
                            ready_future.set_result(None)
                    elif event_type == "response.audio.delta":
                        async with self.state_lock:
                            if generation != self.generation or not self.response_active:
                                continue
                            first_audio = self.first_audio_future
                            started_at = self.response_started_at
                        if first_audio is not active_turn_future:
                            active_turn_future = first_audio
                            pending_prebuffer.clear()
                            prebuffer_flushed = False
                        encoded_audio = str(payload.get("delta") or "")
                        audio = self.gain_pcm16(base64.b64decode(encoded_audio))
                        if not audio:
                            continue
                        if not prebuffer_flushed and prebuffer_bytes > 0:
                            pending_prebuffer.extend(audio)
                            if len(pending_prebuffer) < prebuffer_bytes:
                                continue
                            audio = bytes(pending_prebuffer)
                            pending_prebuffer.clear()
                            prebuffer_flushed = True
                        await _write_pcm(audio, first_audio, started_at)
                    elif event_type == "response.done":
                        async with self.state_lock:
                            first_audio = self.first_audio_future
                            playback_future = self.playback_future
                            started_at = self.response_started_at
                            self.response_active = False
                        if pending_prebuffer:
                            buffered = bytes(pending_prebuffer)
                            pending_prebuffer.clear()
                            prebuffer_flushed = True
                            await _write_pcm(buffered, first_audio, started_at)
                        elif prebuffer_flushed and process.stdin is not None:
                            # Tiny trailing silence pad prevents the final syllable
                            # from clipping when PulseAudio drains between turns.
                            tail_pad = bytes(int(self.config.sample_rate * 2 * 0.04))
                            process.stdin.write(tail_pad)
                            await process.stdin.drain()
                        active_turn_future = None
                        prebuffer_flushed = False
                        if first_audio is not None and not first_audio.done():
                            first_audio.set_exception(
                                RuntimeError("DashScope 实时 TTS 未返回音频")
                            )
                        elif playback_future is not None and not playback_future.done():
                            task = asyncio.create_task(
                                self._complete_playback(generation, playback_future)
                            )
                            task.add_done_callback(self._consume_task_result)
                    elif event_type == "session.finished":
                        break
                    elif event_type == "error":
                        error = payload.get("error", payload)
                        raise RuntimeError(
                            "DashScope 实时 TTS 返回错误: "
                            + json.dumps(error, ensure_ascii=False)
                        )
                elif message.type in {
                    WSMsgType.CLOSE,
                    WSMsgType.CLOSED,
                    WSMsgType.ERROR,
                }:
                    raise RuntimeError(
                        f"DashScope 实时 TTS WebSocket 异常关闭: {message.type}"
                    )
            if not self.closed and not session_ready:
                raise RuntimeError("DashScope 实时 TTS WebSocket 在就绪前关闭")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            async with self.state_lock:
                ready_future = self.ready_future
                first_audio = self.first_audio_future
                playback_future = self.playback_future
            if ready_future is not None and not ready_future.done():
                ready_future.set_exception(exc)
            if first_audio is not None and not first_audio.done():
                first_audio.set_exception(exc)
            if playback_future is not None and not playback_future.done():
                playback_future.set_exception(exc)
            raise
        finally:
            should_rewarm = False
            async with self.state_lock:
                if generation == self.generation:
                    self.websocket = None
                    self.receiver_task = None
                    self.response_active = False
                    self.status.tts_connected = False
                    should_rewarm = (
                        session_ready
                        and not self.closed
                        and getattr(self, "keep_warm", True)
                    )
            if should_rewarm:
                self._schedule_rewarm()

    async def _ensure_connected(self) -> None:
        if self.closed:
            raise RuntimeError("DashScope 实时 TTS 客户端已关闭")
        async with self.connection_lock:
            async with self.state_lock:
                ready_future = self.ready_future
                connected = bool(
                    self.websocket is not None
                    and not self.websocket.closed
                    and self.receiver_task is not None
                    and not self.receiver_task.done()
                    and self.playback_process is not None
                    and self.playback_process.returncode is None
                    and ready_future is not None
                    and ready_future.done()
                    and not ready_future.cancelled()
                    and ready_future.exception() is None
                )
            if connected:
                return
            await self._disconnect_locked()
            process = await self._spawn_playback_process()
            try:
                websocket = await self.session.ws_connect(
                    self.url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "User-Agent": "maibot-qq-voice-call/0.1",
                    },
                    timeout=ClientWSTimeout(ws_receive=None, ws_close=5),
                    heartbeat=20,
                )
            except Exception:
                await self._terminate_process(process)
                raise

            ready_future = asyncio.get_running_loop().create_future()
            async with self.state_lock:
                self.generation += 1
                generation = self.generation
                self.playback_process = process
                self.websocket = websocket
                self.ready_future = ready_future
                task = asyncio.create_task(
                    self._receive_events(websocket, process, generation)
                )
                task.add_done_callback(self._consume_task_result)
                self.receiver_task = task
            try:
                await asyncio.wait_for(asyncio.shield(ready_future), timeout=8)
            except BaseException:
                await self._disconnect_locked()
                raise

    async def _warm_after_interrupt(self) -> None:
        try:
            await self._ensure_connected()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.logger.warning("DashScope 实时 TTS 重新预热失败: %s", exc)

    async def startup(self) -> None:
        started_at = time.perf_counter()
        await self._ensure_connected()
        self.logger.info(
            "DashScope 实时 TTS 会话预热完成，耗时 %.3f 秒",
            time.perf_counter() - started_at,
        )

    async def stop(self) -> bool:
        async with self.state_lock:
            was_playing = bool(
                self.response_active
                or time.monotonic()
                < self.playback_until + max(0.03, self.config.playback_latency_ms / 1000)
            )
        if not was_playing:
            return False
        async with self.connection_lock:
            await self._disconnect_locked(interrupted=True)
        if not self.closed and getattr(self, "keep_warm", True):
            self._schedule_rewarm()
        return True

    async def start(self, text: str) -> TTSPlaybackHandle:
        async with self.turn_lock:
            max_attempts = 2 if getattr(self.config, "retry_on_session_error", True) else 1
            for attempt in range(max_attempts):
                async with self.state_lock:
                    playing = bool(
                        self.response_active
                        or self.playback_future is not None
                        or time.monotonic()
                        < self.playback_until
                        + max(0.03, self.config.playback_latency_ms / 1000)
                    )
                if playing:
                    await self.stop()
                started_at = time.perf_counter()
                await self._ensure_connected()
                first_audio = asyncio.get_running_loop().create_future()
                playback_future = asyncio.get_running_loop().create_future()
                playback_future.add_done_callback(self._consume_future_result)
                async with self.state_lock:
                    websocket = self.websocket
                    if websocket is None or websocket.closed:
                        raise RuntimeError("DashScope 实时 TTS WebSocket 尚未就绪")
                    self.first_audio_future = first_audio
                    self.playback_future = playback_future
                    self.response_active = True
                    self.response_started_at = started_at
                    self.playback_started_at = 0.0
                    self.total_audio_seconds = 0.0
                    self.playback_until = time.monotonic()
                try:
                    await websocket.send_json(
                        self.event("input_text_buffer.append", text=text)
                    )
                    await websocket.send_json(self.event("input_text_buffer.commit"))
                    first_audio_seconds = await asyncio.wait_for(
                        asyncio.shield(first_audio),
                        timeout=15,
                    )
                    return TTSPlaybackHandle(
                        first_audio_seconds=first_audio_seconds,
                        completion=playback_future,
                    )
                except BaseException as exc:
                    owns_failed_turn = False
                    async with self.connection_lock:
                        async with self.state_lock:
                            owns_failed_turn = bool(
                                self.first_audio_future is first_audio
                                or self.playback_future is playback_future
                            )
                        if owns_failed_turn:
                            await self._disconnect_locked()
                    if (
                        attempt == 0
                        and max_attempts > 1
                        and owns_failed_turn
                        and _is_recoverable_session_error(exc)
                    ):
                        logger = getattr(self, "logger", None)
                        if logger is not None:
                            logger.warning(
                                "DashScope 实时 TTS 会话异常，重建连接并重试一次: %s",
                                exc,
                            )
                        continue
                    raise
            raise RuntimeError("DashScope 实时 TTS 启动失败")

    async def close(self) -> None:
        self.closed = True
        self.keep_warm = False
        self._cancel_idle_release()
        warm_task = self.warm_task
        self.warm_task = None
        if warm_task is not None and not warm_task.done():
            warm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await warm_task
        async with self.connection_lock:
            await self._disconnect_locked()
