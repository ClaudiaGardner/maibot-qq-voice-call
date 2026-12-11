"""PulseAudio capture and lightweight adaptive voice activity detection."""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import math
import os
import time
import wave
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Protocol

from .config import AudioSection
from .models import CallUtterance, RuntimeStatus


class StreamingASR(Protocol):
    async def begin(self, frames: list[bytes]) -> bool: ...

    async def append(self, frame: bytes) -> bool: ...

    async def commit(self) -> asyncio.Future[tuple[str, float]] | None: ...

    async def abort_buffer(self) -> None: ...


def pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return output.getvalue()


def normalize_pcm16(
    pcm: bytes,
    *,
    target_peak_dbfs: float = -3.0,
    max_gain_db: float = 24.0,
    min_peak_dbfs: float = -55.0,
) -> bytes:
    """Boost quiet QQ voice captures cleanly to studio level before ASR."""

    if not pcm or len(pcm) < 2:
        return pcm
    even_len = len(pcm) - (len(pcm) % 2)
    samples = array.array("h")
    samples.frombytes(pcm[:even_len])
    peak = max((abs(s) for s in samples), default=0)
    if peak <= 0:
        return pcm
    peak_dbfs = 20.0 * math.log10(peak / 32768.0)
    if peak_dbfs < min_peak_dbfs or peak_dbfs >= target_peak_dbfs:
        return pcm
    gain_db = min(max_gain_db, target_peak_dbfs - peak_dbfs)
    if gain_db <= 0.5:
        return pcm
    gain = 10.0 ** (gain_db / 20.0)
    for idx, sample in enumerate(samples):
        scaled = round(sample * gain)
        if scaled > 32767:
            scaled = 32767
        elif scaled < -32768:
            scaled = -32768
        samples[idx] = scaled
    return samples.tobytes()


def frame_dbfs(frame: bytes) -> float:
    if not frame or len(frame) < 2:
        return -100.0
    samples = array.array("h")
    samples.frombytes(frame)
    if not samples:
        return -100.0
    square_sum = sum(sample * sample for sample in samples)
    rms = math.sqrt(square_sum / len(samples))
    if rms <= 0:
        return -100.0
    return 20.0 * math.log10(rms / 32768.0)


class AudioSegmenter:
    def __init__(
        self,
        config: AudioSection,
        status: RuntimeStatus,
        logger,
        *,
        on_speech_started: Callable[[], Awaitable[object]] | None = None,
        is_tts_playing: Callable[[], bool] | None = None,
        get_current_speaker: Callable[..., tuple[str, str, str]] | None = None,
    ) -> None:
        self.config = config
        self.status = status
        self.logger = logger
        self.process: asyncio.subprocess.Process | None = None
        self.streaming_asr: StreamingASR | None = None
        self.on_speech_started = on_speech_started
        self.is_tts_playing = is_tts_playing
        self.get_current_speaker = get_current_speaker
        self.frame_bytes = config.sample_rate * config.frame_ms // 1000 * 2

    async def close(self) -> None:
        process = self.process
        self.process = None
        if process is None or process.returncode is not None:
            return
        process.terminate()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=3)
        if process.returncode is None:
            process.kill()
            await process.wait()

    async def _start_process(self) -> asyncio.subprocess.Process:
        process_env = os.environ.copy()
        if self.config.pulse_server:
            process_env["PULSE_SERVER"] = self.config.pulse_server
        process = await asyncio.create_subprocess_exec(
            "parec",
            "--raw",
            f"--device={self.config.capture_device}",
            "--format=s16le",
            f"--rate={self.config.sample_rate}",
            "--channels=1",
            "--client-name=maibot-qq-call-vad",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=process_env,
        )
        self.process = process
        return process

    @staticmethod
    def _consume_transcript(future: asyncio.Future[tuple[str, float]]) -> None:
        if future.cancelled():
            return
        with contextlib.suppress(Exception):
            future.exception()

    async def run(
        self,
        active: asyncio.Event,
        output_queue: asyncio.Queue[CallUtterance],
        stop_event: asyncio.Event,
    ) -> None:
        pre_roll: deque[bytes] = deque(maxlen=14)
        recent_voice: deque[bool] = deque(maxlen=5)
        recording_frames: list[bytes] = []
        speech_frames = 0
        barge_in_frames = 0
        silent_frames = 0
        utterance_speech_start_at = 0.0
        utterance_last_voiced_at = 0.0
        noise_floor = -60.0
        streaming_asr_active = False
        barge_in_notified = False
        max_frames = max(1, round(15_000 / self.config.frame_ms))

        while not stop_event.is_set():
            process = await self._start_process()
            assert process.stdout is not None
            try:
                while not stop_event.is_set():
                    frame = await process.stdout.readexactly(self.frame_bytes)
                    dbfs = frame_dbfs(frame)

                    if not active.is_set():
                        if streaming_asr_active and self.streaming_asr is not None:
                            await self.streaming_asr.abort_buffer()
                        pre_roll.clear()
                        recent_voice.clear()
                        recording_frames.clear()
                        speech_frames = 0
                        barge_in_frames = 0
                        silent_frames = 0
                        streaming_asr_active = False
                        barge_in_notified = False
                        self.status.recording = False
                        continue

                    tts_playing = bool(
                        self.is_tts_playing is not None and self.is_tts_playing()
                    )
                    threshold = max(-48.0, min(-34.0, noise_floor + 10.0))
                    effective_threshold = (
                        min(-20.0, threshold + max(0.0, self.config.barge_in_threshold_boost_db))
                        if tts_playing
                        else threshold
                    )
                    voiced = dbfs >= effective_threshold
                    if not tts_playing and not voiced and dbfs < -32.0:
                        noise_floor = noise_floor * 0.98 + dbfs * 0.02

                    if not recording_frames:
                        pre_roll.append(frame)
                        recent_voice.append(voiced)
                        if len(recent_voice) == recent_voice.maxlen and sum(recent_voice) >= 3:
                            recording_frames = list(pre_roll)
                            speech_frames = sum(recent_voice)
                            barge_in_frames = speech_frames if tts_playing else 0
                            silent_frames = 0
                            now_mono = time.monotonic()
                            utterance_speech_start_at = now_mono - (
                                len(recent_voice) * self.config.frame_ms / 1000
                            )
                            utterance_last_voiced_at = now_mono
                            self.status.recording = True
                            if self.streaming_asr is not None:
                                streaming_asr_active = await self.streaming_asr.begin(
                                    recording_frames
                                )
                        continue

                    recording_frames.append(frame)
                    if streaming_asr_active and self.streaming_asr is not None:
                        streaming_asr_active = await self.streaming_asr.append(frame)
                    if voiced:
                        speech_frames += 1
                        barge_in_frames = barge_in_frames + 1 if tts_playing else speech_frames
                        silent_frames = 0
                        utterance_last_voiced_at = time.monotonic()
                    else:
                        silent_frames += 1
                        if tts_playing:
                            barge_in_frames = max(0, barge_in_frames - 1)

                    if (
                        not barge_in_notified
                        and barge_in_frames >= self.config.barge_in_speech_frames
                        and self.on_speech_started is not None
                    ):
                        barge_in_notified = True
                        asyncio.create_task(self.on_speech_started())

                    reached_silence = (
                        silent_frames >= self.config.end_of_speech_frames
                    )
                    reached_limit = len(recording_frames) >= max_frames
                    if not reached_silence and not reached_limit:
                        continue

                    utterance_seconds = (
                        len(recording_frames) * self.config.frame_ms / 1000
                    )
                    speech_seconds = speech_frames * self.config.frame_ms / 1000
                    realtime_transcript = None
                    if streaming_asr_active and self.streaming_asr is not None:
                        realtime_transcript = await self.streaming_asr.commit()
                    if (
                        utterance_seconds >= self.config.min_utterance_seconds
                        and speech_seconds >= self.config.min_speech_seconds
                    ):
                        normalized_pcm = normalize_pcm16(b"".join(recording_frames))
                        wav_bytes = pcm_to_wav(
                            normalized_pcm,
                            self.config.sample_rate,
                        )
                        if output_queue.full():
                            with contextlib.suppress(asyncio.QueueEmpty):
                                dropped = output_queue.get_nowait()
                                self.status.dropped_utterance_count += 1
                                if (
                                    dropped.realtime_transcript is not None
                                    and not dropped.realtime_transcript.done()
                                ):
                                    dropped.realtime_transcript.cancel()
                                self.logger.warning("通话语音队列已满，丢弃最早的待处理片段")
                        if self.get_current_speaker is not None:
                            try:
                                sp_name, sp_uin, sp_uid = self.get_current_speaker(
                                    utterance_speech_start_at,
                                    utterance_last_voiced_at,
                                )
                            except TypeError:
                                sp_name, sp_uin, sp_uid = self.get_current_speaker()
                        else:
                            sp_name, sp_uin, sp_uid = ("", "", "")
                        output_queue.put_nowait(
                            CallUtterance(
                                wav_bytes=wav_bytes,
                                realtime_transcript=realtime_transcript,
                                speaker_name=sp_name,
                                speaker_uin=sp_uin,
                                speaker_uid=sp_uid,
                                created_at=time.monotonic(),
                            )
                        )
                        self.status.queue_size = output_queue.qsize()
                        self.logger.info(
                            "检测到通话语音 %.2f 秒（有效语音 %.2f 秒）",
                            utterance_seconds,
                            speech_seconds,
                        )
                    elif realtime_transcript is not None:
                        realtime_transcript.add_done_callback(self._consume_transcript)

                    pre_roll.clear()
                    recent_voice.clear()
                    recording_frames.clear()
                    speech_frames = 0
                    barge_in_frames = 0
                    silent_frames = 0
                    streaming_asr_active = False
                    barge_in_notified = False
                    self.status.recording = False
            except asyncio.CancelledError:
                raise
            except asyncio.IncompleteReadError:
                stderr = b""
                if process.stderr is not None:
                    stderr = await process.stderr.read()
                self.logger.warning(
                    "parec 已退出，将重启: %s",
                    stderr.decode(errors="replace").strip(),
                )
                await asyncio.sleep(1)
            finally:
                await self.close()
