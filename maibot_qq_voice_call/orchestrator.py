"""Call lifecycle orchestration for the chained ASR -> LLM -> TTS path."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from typing import Any

from aiohttp import ClientSession
from maibot_sdk import PluginContext

from .audio import AudioSegmenter
from .bridge import BridgeClient
from .chat import MaiBotPhoneChat
from .config import QQVoiceCallConfig
from .context import CallerContextResolver
from .memory import CallArchive, CallMemoryWriter, CallTurn, MemoryWriteResult
from .models import CallerContext, CallUtterance, RuntimeStatus
from .providers import (
    DashScopeRealtimeASR,
    DashScopeRealtimeTTS,
    TTSPlaybackInterrupted,
)
from .text import (
    WAIT_TOKEN,
    estimate_spoken_prefix,
    is_filler_transcript,
    is_incomplete_transcript,
    normalize_turn_text,
)

ReadyCallback = Callable[[bool], Awaitable[None]]


class CallOrchestrator:
    def __init__(
        self,
        ctx: PluginContext,
        config: QQVoiceCallConfig,
        logger,
    ) -> None:
        self.ctx = ctx
        self.config = config
        self.logger = logger
        self.status = RuntimeStatus()
        self.http_session: ClientSession | None = None
        self.bridge: BridgeClient | None = None
        self.chat = MaiBotPhoneChat(ctx, config.chat, logger)
        self.context_resolver = CallerContextResolver(ctx, config.chat)
        self.memory_writer = CallMemoryWriter(ctx, config.memory, logger)
        self.tts: DashScopeRealtimeTTS | None = None
        self.streaming_asr: DashScopeRealtimeASR | None = None
        self.segmenter = AudioSegmenter(
            config.audio,
            self.status,
            logger,
            on_speech_started=self._on_speech_started,
            is_tts_playing=self._is_tts_playing,
        )
        self.active_call = asyncio.Event()
        self.stop_event = asyncio.Event()
        self.utterance_queue: asyncio.Queue[CallUtterance] = asyncio.Queue(maxsize=3)
        self.response_lock = asyncio.Lock()
        self.pending_chat_task: asyncio.Task[str] | None = None
        self.pending_greeting_task: asyncio.Task[str] | None = None
        self.pending_incomplete_text = ""
        self.pending_incomplete_invite = ""
        self.pending_incomplete_task: asyncio.Task[None] | None = None
        self._last_interrupted_playback: tuple[float, float] | None = None
        self._ready_callback: ReadyCallback | None = None
        self.close_lock = asyncio.Lock()
        self.closed = False
        self.context_active_invite = ""
        self.last_greeted_invite = ""
        self.caller_context = CallerContext()
        self.call_archive_invite = ""
        self.call_started_at = 0.0
        self.call_turns: list[CallTurn] = []
        self.memory_tasks: set[asyncio.Task[None]] = set()

    def _is_tts_playing(self) -> bool:
        if self.tts is None:
            return False
        checker = getattr(self.tts, "is_playing", None)
        return bool(checker()) if callable(checker) else False

    def _set_call_providers_active(self, active: bool) -> None:
        if self.tts is not None:
            setter = getattr(self.tts, "set_call_active", None)
            if callable(setter):
                setter(active)
        if self.streaming_asr is not None:
            setter = getattr(self.streaming_asr, "set_call_active", None)
            if callable(setter):
                setter(active)

    def _warm_call_providers(self) -> None:
        if self.streaming_asr is not None:
            set_terms = getattr(self.streaming_asr, "set_corpus_terms", None)
            if callable(set_terms):
                set_terms((self.chat.bot_nickname, self.caller_context.name))
            warmer = getattr(self.streaming_asr, "warm_for_call", None)
            if callable(warmer):
                warmer()
        if self.tts is not None:
            warmer = getattr(self.tts, "warm_for_call", None)
            if callable(warmer):
                warmer()

    async def _set_ready(self, ready: bool) -> None:
        if self.status.ready == ready:
            return
        self.status.ready = ready
        if self._ready_callback is not None:
            with contextlib.suppress(Exception):
                await self._ready_callback(ready)

    async def _wait_for_bridge_ready(self) -> bool:
        assert self.bridge is not None
        delay = max(0.2, self.config.bridge.reconnect_initial_seconds)
        max_delay = max(delay, self.config.bridge.reconnect_max_seconds)
        logged = False
        while not self.stop_event.is_set():
            if await self.bridge.health():
                if logged:
                    self.logger.info("QQ 通话桥已恢复连接")
                self.status.last_error = ""
                return True
            self.status.last_error = "无法连接 QQ 通话桥，等待自动重连"
            if not logged:
                self.logger.warning(
                    "无法连接 QQ 通话桥（%s），将后台自动重连",
                    self.config.bridge.base_url,
                )
                logged = True
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.stop_event.wait(), timeout=delay)
            delay = min(max_delay, delay * 2)
        return False

    async def startup(self, *, wait_for_bridge: bool = False) -> None:
        if self.config.asr.backend not in {"dashscope-realtime", "maibot"}:
            raise RuntimeError("asr.backend 只能是 dashscope-realtime 或 maibot")
        if self.config.tts.backend != "dashscope-realtime":
            raise RuntimeError("tts.backend 当前只支持 dashscope-realtime")

        self.http_session = ClientSession()
        self.bridge = BridgeClient(self.http_session, self.config.bridge)
        if wait_for_bridge:
            bridge_ok = await self._wait_for_bridge_ready()
            if not bridge_ok:
                return
        elif not await self.bridge.health():
            raise RuntimeError("无法连接 QQ 通话桥，请检查 bridge.base_url 与鉴权 Token")

        self.tts = DashScopeRealtimeTTS(
            self.http_session,
            self.config.tts,
            self.config.audio,
            self.status,
            self.logger,
        )
        await self.tts.startup()
        self.tts.set_call_active(False)

        if self.config.asr.backend == "dashscope-realtime":
            streaming_asr = DashScopeRealtimeASR(
                self.http_session,
                self.config.asr,
                self.config.audio,
                self.status,
                self.logger,
            )
            streaming_asr.set_corpus_terms((self.chat.bot_nickname,))
            try:
                await streaming_asr.startup()
            except Exception as exc:
                self.logger.warning(
                    "Qwen 实时 ASR 预热失败，继续使用 MaiBot ASR 兜底: %s",
                    exc,
                )
                await streaming_asr.close()
            else:
                streaming_asr.set_call_active(False)
                self.streaming_asr = streaming_asr
                self.segmenter.streaming_asr = streaming_asr
        self.status.ready = True

    async def close(self) -> None:
        async with self.close_lock:
            if self.closed:
                return
            self.closed = True
            await self._finish_call()
            self.stop_event.set()
            self.active_call.clear()
            await self.segmenter.close()
            if self.streaming_asr is not None:
                await self.streaming_asr.close()
            if self.tts is not None:
                await self.tts.close()
            if self.http_session is not None:
                await self.http_session.close()
            await self._drain_memory_tasks()
            self.status.ready = False
            self.status.active = False

    async def run(self, ready_callback: ReadyCallback | None = None) -> None:
        self._ready_callback = ready_callback
        tasks: list[asyncio.Task[None]] = []
        try:
            await self.startup(wait_for_bridge=True)
            if self.stop_event.is_set():
                return
            if ready_callback is not None:
                await ready_callback(True)
            tasks = [
                asyncio.create_task(self.monitor_calls(), name="qq-call-monitor"),
                asyncio.create_task(
                    self.segmenter.run(
                        self.active_call,
                        self.utterance_queue,
                        self.stop_event,
                    ),
                    name="qq-call-audio",
                ),
                asyncio.create_task(
                    self.process_utterances(),
                    name="qq-call-turns",
                ),
            ]
            await self.stop_event.wait()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.close()
            if ready_callback is not None:
                with contextlib.suppress(Exception):
                    await ready_callback(False)

    async def transcribe(self, wav_bytes: bytes) -> str:
        result = await self.ctx.llm.transcribe_audio(audio=wav_bytes)
        if not isinstance(result, dict) or not result.get("success"):
            error = result.get("error") if isinstance(result, dict) else result
            raise RuntimeError(f"MaiBot ASR 调用失败: {error or 'unknown error'}")
        return str(result.get("text") or result.get("content") or "").strip()

    async def prepare_caller_context(
        self,
        invite_at: str,
        call: dict[str, Any],
    ) -> None:
        try:
            snapshot = await self.context_resolver.resolve(
                call,
                account_id=self.config.plugin.account_id,
                scope=self.config.plugin.scope,
            )
        except Exception as exc:
            self.logger.warning("读取 MaiBot 来电者上下文失败，使用 QQ 身份兜底: %s", exc)
            snapshot = CallerContext(
                uid=str(call.get("callerUid") or "").strip(),
                uin=str(call.get("callerUin") or "").strip(),
                name=str(call.get("callerName") or "").strip() or "用户",
                prompt_context=(
                    "【来电者上下文】只确认了本次 QQ 来电身份，MaiBot 记忆暂时不可用。"
                    "不要猜测没有提供的经历或关系。"
                ),
            )
        if self.status.invite_at != invite_at:
            return
        self.caller_context = snapshot
        self.context_active_invite = invite_at
        self.chat.reset(snapshot)
        self.status.caller_uid = snapshot.uid
        self.status.caller_uin = snapshot.uin
        self.status.caller_name = snapshot.name
        self.status.caller_person_id = snapshot.person_id
        self.status.caller_stream_id = snapshot.stream_id
        self.status.caller_context_ready = bool(snapshot.uin)
        self.logger.info(
            "来电者上下文已准备: name=%s uin=%s person=%s recent=%d",
            snapshot.name,
            snapshot.uin or "(unknown)",
            snapshot.person_id or "(unknown)",
            snapshot.recent_message_count,
        )

    async def speak(self, text: str) -> bool:
        if self.tts is None:
            raise RuntimeError("TTS 客户端尚未初始化")
        self._last_interrupted_playback = None
        spoken_text = text.strip()
        if not spoken_text:
            return False
        try:
            playback = await self.tts.start(spoken_text)
        except TTSPlaybackInterrupted as exc:
            self._last_interrupted_playback = (exc.played_seconds, exc.total_seconds)
            self.logger.info("TTS 在首包前被来电者插话打断")
            return False
        self.status.last_tts_seconds = round(playback.first_audio_seconds, 3)
        self.logger.info("TTS 首个音频包耗时 %.3f 秒", playback.first_audio_seconds)
        try:
            await playback.completion
        except TTSPlaybackInterrupted as exc:
            self._last_interrupted_playback = (exc.played_seconds, exc.total_seconds)
            return False
        return True

    async def stop_speaking(self) -> bool:
        if self.tts is None:
            return False
        try:
            stopped = await self.tts.stop()
            if stopped:
                self.logger.info("TTS 已被来电者持续发言打断")
            return stopped
        except Exception as exc:
            self.logger.debug("停止上一段 TTS 失败: %s", exc)
            return False

    async def _on_speech_started(self) -> None:
        """Interrupt audible TTS after sustained caller speech.

        VAD does not cancel model generation. Call teardown still invalidates and
        cancels pending model work so a late reply cannot cross call boundaries.
        """

        greeting_task = self.pending_greeting_task
        if greeting_task is not None and not greeting_task.done():
            greeting_task.cancel()
            self.logger.info("来电者已开始说话，跳过上下文开场白")
        await self.stop_speaking()

    def _cancel_pending_incomplete(self) -> None:
        task = self.pending_incomplete_task
        self.pending_incomplete_task = None
        if task is not None and not task.done():
            task.cancel()
        self.pending_incomplete_text = ""
        self.pending_incomplete_invite = ""

    async def _flush_incomplete_after_delay(
        self,
        invite_at: str,
        buffered_text: str,
        delay_seconds: float,
    ) -> None:
        try:
            await asyncio.sleep(delay_seconds)
        except asyncio.CancelledError:
            return
        async with self.response_lock:
            if (
                not self.active_call.is_set()
                or self.call_archive_invite != invite_at
                or self.pending_incomplete_invite != invite_at
                or self.pending_incomplete_text != buffered_text
            ):
                return
            self.pending_incomplete_text = ""
            self.pending_incomplete_invite = ""
            self.pending_incomplete_task = None
            await self._handle_transcript(buffered_text, allow_incomplete_hold=False)

    async def _handle_transcript(
        self,
        transcript: str,
        *,
        allow_incomplete_hold: bool = True,
    ) -> None:
        self.status.last_transcript = transcript
        if self.config.plugin.log_transcripts:
            self.logger.info("用户说: %s", transcript)

        accepted = transcript.strip()
        if not normalize_turn_text(accepted):
            self.status.ignored_utterance_count += 1
            return

        had_pending_incomplete = False
        if (
            self.pending_incomplete_text
            and self.pending_incomplete_invite == self.call_archive_invite
        ):
            accepted = f"{self.pending_incomplete_text} {accepted}".strip()
            had_pending_incomplete = True
            self._cancel_pending_incomplete()
        elif (
            self.config.chat.filter_filler_transcripts
            and is_filler_transcript(accepted)
        ):
            self.status.ignored_utterance_count += 1
            self.logger.info("本地过滤填充词，跳过 LLM 调用: %s", accepted)
            return

        if (
            allow_incomplete_hold
            and not had_pending_incomplete
            and self.config.chat.merge_incomplete_seconds > 0
            and is_incomplete_transcript(accepted)
            and self.call_archive_invite
        ):
            self._cancel_pending_incomplete()
            self.pending_incomplete_text = accepted
            self.pending_incomplete_invite = self.call_archive_invite
            self.pending_incomplete_task = asyncio.create_task(
                self._flush_incomplete_after_delay(
                    self.call_archive_invite,
                    accepted,
                    self.config.chat.merge_incomplete_seconds,
                ),
                name="qq-call-incomplete-flush",
            )
            self.logger.info(
                "检测到未说完句尾，等待 %.1fs 合并下一句: %s",
                self.config.chat.merge_incomplete_seconds,
                accepted,
            )
            return

        self.status.utterance_count += 1
        self.status.last_transcript = accepted

        reply_invite = self.call_archive_invite
        started_at = time.perf_counter()
        chat_task = asyncio.create_task(
            self.chat.ask(accepted),
            name=f"qq-call-reply-{reply_invite or 'unknown'}",
        )
        self.pending_chat_task = chat_task
        parent_task = asyncio.current_task()
        try:
            reply = await chat_task
        except asyncio.CancelledError:
            if parent_task is not None and parent_task.cancelling():
                raise
            self.logger.info("取消已结束通话的模型回复")
            return
        finally:
            if self.pending_chat_task is chat_task:
                self.pending_chat_task = None
        self.status.last_chat_seconds = round(time.perf_counter() - started_at, 3)
        if (
            not reply_invite
            or not self.active_call.is_set()
            or self.call_archive_invite != reply_invite
        ):
            self.logger.info("丢弃已结束、已切换通话或属于上一轮的迟到回复")
            return
        if reply == WAIT_TOKEN:
            self.status.ignored_utterance_count += 1
            self.status.last_reply = ""
            return
        self.status.last_reply = reply
        if self.config.plugin.log_transcripts:
            self.logger.info("通话回复: %s", reply)
        if self.active_call.is_set():
            spoken = await self.speak(reply)
            if (
                spoken
                and self.active_call.is_set()
                and self.call_archive_invite
            ):
                self.chat.commit_turn(accepted, reply)
                self.call_turns.append(
                    CallTurn(
                        caller_text=accepted,
                        assistant_text=reply,
                        timestamp=time.time(),
                    )
                )
                self.status.current_call_turn_count = len(self.call_turns)
            elif (
                not spoken
                and self.config.chat.reconcile_interrupted_replies
                and self._last_interrupted_playback is not None
                and self.active_call.is_set()
                and self.call_archive_invite
            ):
                played_seconds, total_seconds = self._last_interrupted_playback
                spoken_prefix = estimate_spoken_prefix(
                    reply,
                    played_seconds,
                    total_seconds,
                )
                if spoken_prefix:
                    self.chat.commit_interrupted_turn(accepted, spoken_prefix)
                    self.call_turns.append(
                        CallTurn(
                            caller_text=accepted,
                            assistant_text=f"{spoken_prefix}（被插话打断）",
                            timestamp=time.time(),
                        )
                    )
                    self.status.current_call_turn_count = len(self.call_turns)

    async def process_utterances(self) -> None:
        while not self.stop_event.is_set():
            utterance = await self.utterance_queue.get()
            self.status.queue_size = self.utterance_queue.qsize()
            if not self.active_call.is_set():
                continue
            async with self.response_lock:
                self.status.busy = True
                try:
                    transcript = ""
                    realtime_failed = False
                    if utterance.realtime_transcript is not None:
                        try:
                            transcript, asr_seconds = await asyncio.wait_for(
                                asyncio.shield(utterance.realtime_transcript),
                                timeout=self.config.asr.final_timeout_seconds,
                            )
                            self.status.last_asr_seconds = round(asr_seconds, 3)
                        except Exception as exc:
                            realtime_failed = True
                            utterance.realtime_transcript.add_done_callback(
                                AudioSegmenter._consume_transcript
                            )
                            self.logger.warning(
                                "实时 ASR 结果不可用，回退 MaiBot ASR: %s",
                                exc,
                            )
                    if utterance.realtime_transcript is None or realtime_failed:
                        started_at = time.perf_counter()
                        transcript = await self.transcribe(utterance.wav_bytes)
                        self.status.last_asr_seconds = round(
                            time.perf_counter() - started_at,
                            3,
                        )
                    if transcript:
                        await self._handle_transcript(transcript)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.status.last_error = str(exc)
                    self.logger.exception("处理通话语音失败")
                finally:
                    self.status.busy = False

    async def greet(self, invite_at: str) -> None:
        async with self.response_lock:
            if not self.active_call.is_set() or self.status.invite_at != invite_at:
                return
            greeting = self.config.chat.greeting
            contextual = False
            started_at = time.perf_counter()
            try:
                has_prior_context = bool(
                    self.caller_context.memory_point_count
                    or self.caller_context.recent_message_count
                )
                if self.config.chat.contextual_greeting_enabled and has_prior_context:
                    greeting_task = asyncio.create_task(
                        self.chat.generate_greeting(),
                        name=f"qq-call-greeting-{invite_at}",
                    )
                    self.pending_greeting_task = greeting_task
                    parent_task = asyncio.current_task()
                    try:
                        generated = await asyncio.wait_for(
                            greeting_task,
                            timeout=max(
                                0.1,
                                self.config.chat.greeting_timeout_seconds,
                            ),
                        )
                    except TimeoutError:
                        self.logger.warning("上下文开场白生成超时，使用固定问候语")
                    except asyncio.CancelledError:
                        if parent_task is not None and parent_task.cancelling():
                            raise
                        return
                    except Exception as exc:
                        self.logger.warning("上下文开场白生成失败，使用固定问候语: %s", exc)
                    else:
                        if generated != WAIT_TOKEN:
                            greeting = generated
                            contextual = True
                    finally:
                        if self.pending_greeting_task is greeting_task:
                            self.pending_greeting_task = None

                self.status.last_greeting_seconds = round(
                    time.perf_counter() - started_at,
                    3,
                )
                self.status.last_greeting_contextual = False
                if (
                    not self.active_call.is_set()
                    or self.status.invite_at != invite_at
                    or self.status.recording
                    or not self.utterance_queue.empty()
                ):
                    self.logger.info("来电者已先说话或通话已切换，取消播放开场白")
                    return
                spoken = await self.speak(greeting)
                if (
                    spoken
                    and contextual
                    and self.active_call.is_set()
                    and self.status.invite_at == invite_at
                ):
                    self.chat.commit_greeting(greeting)
                    self.status.last_greeting_contextual = True
            except Exception as exc:
                self.status.last_error = str(exc)
                self.logger.exception("播放通话问候语失败")

    def _reset_call_state(self) -> None:
        self.active_call.clear()
        self.status.active = False
        self.status.caller_context_ready = False
        self.context_active_invite = ""
        self._clear_utterance_queue()

    def _clear_utterance_queue(self) -> None:
        while True:
            try:
                utterance = self.utterance_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if (
                utterance.realtime_transcript is not None
                and not utterance.realtime_transcript.done()
            ):
                utterance.realtime_transcript.cancel()
        self.status.queue_size = 0

    def _begin_call(self, invite_at: str) -> None:
        if self.call_archive_invite == invite_at:
            return
        self.call_archive_invite = invite_at
        self.call_started_at = time.time()
        self.call_turns = []
        self._clear_utterance_queue()
        self.caller_context = CallerContext()
        self.status.current_call_turn_count = 0
        self.status.caller_uid = ""
        self.status.caller_uin = ""
        self.status.caller_name = ""
        self.status.caller_person_id = ""
        self.status.caller_stream_id = ""
        self.status.caller_context_ready = False
        self.status.last_greeting_seconds = 0.0
        self.status.last_greeting_contextual = False

    async def _finish_call(self) -> None:
        self._cancel_pending_incomplete()
        self._set_call_providers_active(False)
        if not self.call_archive_invite:
            return
        self.chat.invalidate()
        if self.pending_chat_task is not None and not self.pending_chat_task.done():
            self.pending_chat_task.cancel()
        if (
            self.pending_greeting_task is not None
            and not self.pending_greeting_task.done()
        ):
            self.pending_greeting_task.cancel()
        if self.tts is not None and not self.closed:
            await self._stop_after_hangup()
        archive = CallArchive(
            invite_at=self.call_archive_invite,
            caller=self.caller_context,
            turns=tuple(self.call_turns),
            started_at=self.call_started_at or time.time(),
            ended_at=time.time(),
            account_id=self.config.plugin.account_id,
            scope=self.config.plugin.scope,
        )
        self.call_archive_invite = ""
        self.call_started_at = 0.0
        self.call_turns = []
        self.status.current_call_turn_count = 0
        self.context_active_invite = ""
        if not self.config.memory.enabled:
            return
        task = asyncio.create_task(
            self._write_call_memory(archive),
            name=f"qq-call-memory-{archive.invite_at}",
        )
        self.memory_tasks.add(task)
        task.add_done_callback(self.memory_tasks.discard)

    async def _stop_after_hangup(self) -> None:
        try:
            if self.tts is not None:
                await self.tts.stop()
        except Exception as exc:
            self.logger.debug("挂断后停止 TTS 失败: %s", exc)

    async def _write_call_memory(self, archive: CallArchive) -> None:
        started_at = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                self.memory_writer.write(archive),
                timeout=max(0.1, self.config.memory.write_timeout_seconds),
            )
        except TimeoutError:
            self.status.last_memory_write_success = False
            self.status.last_memory_error = "通话记忆写回超时"
            self.logger.warning("通话记忆写回超时: invite=%s", archive.invite_at)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.status.last_memory_write_success = False
            self.status.last_memory_error = str(exc)
            self.logger.exception("通话记忆写回失败: invite=%s", archive.invite_at)
        else:
            self._update_memory_status(archive, result)
        finally:
            self.status.last_memory_write_seconds = round(
                time.perf_counter() - started_at,
                3,
            )

    def _update_memory_status(
        self,
        archive: CallArchive,
        result: MemoryWriteResult,
    ) -> None:
        self.status.last_memory_write_success = result.success
        self.status.last_memory_summary = result.summary
        self.status.last_memory_fact_count = len(result.facts)
        self.status.last_memory_error = ""
        if result.skipped_reason:
            if result.success:
                self.logger.info(
                    "跳过通话记忆写回: invite=%s reason=%s",
                    archive.invite_at,
                    result.skipped_reason,
                )
            else:
                self.status.last_memory_error = result.skipped_reason
                self.logger.warning(
                    "通话记忆写回失败: invite=%s reason=%s",
                    archive.invite_at,
                    result.skipped_reason,
                )
            return
        if not result.success:
            self.status.last_memory_error = (
                "通话记录未完整写入 MaiBot 私聊历史和当前上下文"
            )
            self.logger.warning(
                "通话记忆写回不完整: invite=%s persisted=%s context=%s",
                archive.invite_at,
                result.persisted,
                result.context_appended,
            )
            return
        self.logger.info(
            "通话记忆已写回: invite=%s turns=%d facts=%d",
            archive.invite_at,
            result.turn_count,
            len(result.facts),
        )

    async def _drain_memory_tasks(self) -> None:
        tasks = tuple(self.memory_tasks)
        if not tasks:
            return
        _, pending = await asyncio.wait(
            tasks,
            timeout=max(0.1, self.config.memory.write_timeout_seconds + 0.5),
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def monitor_calls(self) -> None:
        assert self.bridge is not None
        consecutive_failures = 0
        backoff = max(0.2, self.config.bridge.reconnect_initial_seconds)
        max_backoff = max(backoff, self.config.bridge.reconnect_max_seconds)
        while not self.stop_event.is_set():
            try:
                call = await self.bridge.current_call()
                if consecutive_failures > 0:
                    self.logger.info("QQ 通话桥查询已恢复正常")
                    consecutive_failures = 0
                    backoff = max(0.2, self.config.bridge.reconnect_initial_seconds)
                    self.status.last_error = ""
                    await self._set_ready(True)
                phase = str(call.get("phase") or "unknown")
                invite_at = str(call.get("inviteAt") or "")
                self.status.call_phase = phase
                self.status.invite_at = invite_at
                if phase == "connected" and invite_at:
                    if self.call_archive_invite and self.call_archive_invite != invite_at:
                        await self._finish_call()
                    self._begin_call(invite_at)
                    if self.context_active_invite != invite_at:
                        await self.prepare_caller_context(invite_at, call)
                    self._warm_call_providers()
                    self.active_call.set()
                    self.status.active = True
                    if self.last_greeted_invite != invite_at:
                        self.last_greeted_invite = invite_at
                        self.logger.info("QQ 语音通话已进入房间")
                        asyncio.create_task(self.greet(invite_at))
                elif phase in {"ringing", "accepting", "accepted"}:
                    if self.call_archive_invite and self.call_archive_invite != invite_at:
                        await self._finish_call()
                    self.active_call.clear()
                    self.status.active = False
                    self._clear_utterance_queue()
                    if invite_at:
                        self._begin_call(invite_at)
                        if self.context_active_invite != invite_at:
                            await self.prepare_caller_context(invite_at, call)
                        self._warm_call_providers()
                else:
                    await self._finish_call()
                    self._reset_call_state()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                consecutive_failures += 1
                self.status.last_error = str(exc)
                if consecutive_failures == 1 or consecutive_failures % 10 == 0:
                    self.logger.warning(
                        "查询或处理通话状态失败（连续第 %d 次）: %s",
                        consecutive_failures,
                        exc,
                    )
                if consecutive_failures >= 3:
                    await self._set_ready(False)
                    await asyncio.sleep(backoff)
                    backoff = min(max_backoff, backoff * 2)
                    continue
            await asyncio.sleep(self.config.bridge.poll_interval_seconds)

    async def manual_chat(self, text: str, *, speak: bool = False) -> dict[str, Any]:
        text = text.strip()
        if not text:
            return {"success": False, "error": "text 不能为空"}
        async with self.response_lock:
            started_at = time.perf_counter()
            reply = await self.chat.ask(text)
            self.status.last_chat_seconds = round(time.perf_counter() - started_at, 3)
            spoken = False
            if speak and reply != WAIT_TOKEN and self.active_call.is_set():
                await self.speak(reply)
                spoken = True
            return {
                "success": True,
                "reply": reply,
                "spoken": spoken,
            }
