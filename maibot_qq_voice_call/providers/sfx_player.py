"""Low-latency non-verbal vocal reaction / soundboard player for QQ mic sink."""

from __future__ import annotations

import asyncio
import contextlib
import os
import random
import wave
from pathlib import Path

from ..config import AudioSection


class ReactionSFXPlayer:
    """Streams short pure-voice vocal reactions (scream/giggle/gasp/sigh/gremlin/beep)."""

    def __init__(
        self,
        sfx_dir: str,
        audio: AudioSection,
        logger,
    ) -> None:
        self.sfx_dir = Path(sfx_dir).expanduser() if sfx_dir.strip() else None
        self.audio = audio
        self.logger = logger
        self._clips: dict[str, list[Path]] = {}
        self._play_lock = asyncio.Lock()
        self._playing = False
        self.reload()

    def reload(self) -> None:
        clips: dict[str, list[Path]] = {}
        if self.sfx_dir is not None and self.sfx_dir.is_dir():
            for wav_path in sorted(self.sfx_dir.glob("*.wav")):
                stem = wav_path.stem.strip().lower()
                if not stem:
                    continue
                tag = stem.split("_", 1)[0]
                clips.setdefault(tag, []).append(wav_path)
        self._clips = clips

    @property
    def available_tags(self) -> tuple[str, ...]:
        return tuple(sorted(self._clips.keys()))

    def has_tag(self, tag: str) -> bool:
        cleaned = tag.strip().lower()
        if cleaned in self._clips:
            return True
        if self.sfx_dir is not None and self.sfx_dir.is_dir():
            self.reload()
            return cleaned in self._clips
        return False

    def is_playing(self) -> bool:
        return self._playing

    @staticmethod
    def _read_wav(path: Path) -> tuple[bytes, int, int]:
        with wave.open(str(path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            pcm = wf.readframes(wf.getnframes())
        return pcm, rate, channels

    async def play(self, tag: str) -> float:
        """Play one matching reaction WAV directly to PulseAudio mic sink."""

        cleaned = tag.strip().lower()
        candidates = self._clips.get(cleaned)
        if not candidates:
            self.reload()
            candidates = self._clips.get(cleaned)
        if not candidates:
            return 0.0
        chosen = random.choice(candidates)
        try:
            pcm, rate, channels = self._read_wav(chosen)
        except Exception as exc:
            self.logger.debug("读取反应音效失败(%s): %s", chosen, exc)
            return 0.0
        if not pcm or rate <= 0:
            return 0.0
        duration = len(pcm) / (rate * 2 * max(1, channels))
        process_env = os.environ.copy()
        if self.audio.pulse_server:
            process_env["PULSE_SERVER"] = self.audio.pulse_server

        async with self._play_lock:
            self._playing = True
            proc: asyncio.subprocess.Process | None = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    "pacat",
                    "--playback",
                    "--raw",
                    "--format=s16le",
                    f"--rate={rate}",
                    f"--channels={channels}",
                    f"--device={self.audio.playback_device}",
                    "--client-name=maibot-qq-call-sfx",
                    "--latency-msec=80",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=process_env,
                )
                assert proc.stdin is not None
                proc.stdin.write(pcm)
                # Tiny 30ms silence pad prevents tail clipping.
                proc.stdin.write(bytes(int(rate * 2 * channels * 0.03)))
                await proc.stdin.drain()
                proc.stdin.close()
                await asyncio.wait_for(proc.wait(), timeout=max(3.0, duration + 2.0))
                return duration
            except asyncio.CancelledError:
                if proc is not None and proc.returncode is None:
                    with contextlib.suppress(Exception):
                        proc.kill()
                raise
            except Exception as exc:
                self.logger.debug("播放反应音效失败(%s): %s", chosen.name, exc)
                if proc is not None and proc.returncode is None:
                    with contextlib.suppress(Exception):
                        proc.kill()
                return 0.0
            finally:
                self._playing = False
