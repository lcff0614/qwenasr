"""MLX Qwen3-ASR engine wrapper with dedicated Metal-safe worker thread & live VAD segmentation."""

from __future__ import annotations

import asyncio
import logging
import platform
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .config import DEFAULT_MODEL_ID, normalize_language
from .japanese_nlp import is_sentence_boundary, tokenize_furigana
from .schemas import SubtitleSegment

logger = logging.getLogger("kotosub.asr")

SAMPLE_RATE = 16000

# Realistic Japanese classroom demo utterances used only when demo_mode is active
# (or on non-Apple-Silicon preview environments where MLX Metal is unavailable).
DEMO_CLASSROOM_SENTENCES: list[tuple[str, str]] = [
    (
        "皆さん、おはようございます。今日の日本語の授業を始めましょう。",
        "大家好，早上好。我们开始今天的日语课吧。",
    ),
    (
        "今日は敬語の中でも、特に尊敬語と謙譲語の違いについて詳しく勉強します。",
        "今天在敬语当中，我们特别详细学习尊敬语和谦让语的区别。",
    ),
    (
        "例えば、先生が来るときは「いらっしゃる」を使いますが、自分が行くときは「参る」を使います。",
        "例如，老师来的时候使用「いらっしゃる」，而自己去的时候使用「参る」。",
    ),
    (
        "教科書の四十五ページを開いて、例文を一緒に声に出して読んでみましょう。",
        "请翻开课本第45页，我们一起出声朗读例句吧。",
    ),
    (
        "「部長はもうお帰りになりましたか」これは相手の動作を高める尊敬語ですね。",
        "「部长已经回去了吗？」这是抬高对方动作的尊敬语。",
    ),
    (
        "もし分からない単語や文法があれば、いつでも手を挙げて質問してください。",
        "如果有不懂的单词或语法，随时可以举手提问。",
    ),
    (
        "来週の月曜日までに、練習問題の宿題を提出するのを忘れないでくださいね。",
        "请不要忘记在下周一之前提交练习题作业哦。",
    ),
    (
        "それでは、ペアになって会話の練習を五分間行いましょう。",
        "那么，请两人一组进行五分钟的对话练习吧。",
    ),
]


def detect_runtime_capabilities() -> dict[str, Any]:
    """Inspect host OS, Apple Silicon Metal readiness, mlx-qwen3-asr, and ffmpeg."""
    sys_name = platform.system()
    machine = platform.machine()
    is_apple_silicon = sys_name == "Darwin" and machine in {"arm64", "aarch64"}

    mlx_available = False
    mlx_qwen3_version: Optional[str] = None
    try:
        import mlx_qwen3_asr  # type: ignore

        mlx_available = True
        mlx_qwen3_version = getattr(mlx_qwen3_asr, "__version__", "installed")
    except Exception:
        mlx_available = False

    ffmpeg_available = shutil.which("ffmpeg") is not None
    return {
        "platform": sys_name,
        "arch": machine,
        "is_apple_silicon": is_apple_silicon,
        "mlx_qwen3_asr_installed": mlx_available,
        "mlx_qwen3_asr_version": mlx_qwen3_version,
        "ffmpeg_installed": ffmpeg_available,
    }


@dataclass
class LiveEvent:
    """Output event emitted by LiveStreamProcessor for the WebSocket layer."""

    kind: str  # "partial" | "final"
    text: str = ""
    stable_text: str = ""
    unstable_text: str = ""
    language: str = "Japanese"
    start: float = 0.0
    end: float = 0.0
    rms: float = 0.0
    latency_ms: float = 0.0
    segment: Optional[SubtitleSegment] = None


class MLXASREngine:
    """Owns a single mlx_qwen3_asr.Session on one dedicated MLX thread.

    Apple's MLX framework performs best and avoids Metal command-buffer races
    when model loading and inference happen on a single worker thread.
    """

    def __init__(self, initial_model_id: str = DEFAULT_MODEL_ID) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-asr-worker")
        self._state_lock = threading.Lock()
        self._session: Any = None
        self._loaded_model_id: Optional[str] = None
        self._target_model_id: str = initial_model_id
        self._status: str = "idle"  # idle | loading | ready | error | demo
        self._error_message: str = ""
        self._load_time_sec: Optional[float] = None
        self._capabilities = detect_runtime_capabilities()
        if not self._capabilities["mlx_qwen3_asr_installed"]:
            self._status = "demo"

    @property
    def capabilities(self) -> dict[str, Any]:
        return dict(self._capabilities)

    @property
    def is_real_mlx_ready(self) -> bool:
        return bool(self._capabilities["mlx_qwen3_asr_installed"])

    def status_snapshot(self, demo_mode: bool = False) -> dict[str, Any]:
        with self._state_lock:
            effective_demo = demo_mode or not self._capabilities["mlx_qwen3_asr_installed"]
            return {
                "status": "demo" if effective_demo else self._status,
                "loaded_model_id": self._loaded_model_id,
                "target_model_id": self._target_model_id,
                "load_time_sec": self._load_time_sec,
                "error": self._error_message,
                "demo_active": effective_demo,
                "capabilities": self._capabilities,
            }

    def _ensure_session_sync(self, model_id: str) -> Any:
        """Load or switch mlx_qwen3_asr.Session synchronously on the MLX worker thread."""
        with self._state_lock:
            if self._session is not None and self._loaded_model_id == model_id:
                return self._session
            self._target_model_id = model_id
            self._status = "loading"
            self._error_message = ""

        start_t = time.perf_counter()
        try:
            from mlx_qwen3_asr import Session  # type: ignore

            logger.info("Loading MLX Qwen3-ASR model: %s ...", model_id)
            session = Session(model=model_id)
            elapsed = round(time.perf_counter() - start_t, 2)
            with self._state_lock:
                self._session = session
                self._loaded_model_id = model_id
                self._status = "ready"
                self._load_time_sec = elapsed
                self._error_message = ""
            logger.info("Loaded %s in %.2fs", model_id, elapsed)
            return session
        except Exception as exc:
            with self._state_lock:
                self._status = "error"
                self._error_message = str(exc)
            logger.exception("Failed to load model %s", model_id)
            raise

    async def load_model(self, model_id: str) -> dict[str, Any]:
        """Load (or switch to) the requested Qwen3-ASR model asynchronously."""
        if not self._capabilities["mlx_qwen3_asr_installed"]:
            with self._state_lock:
                self._target_model_id = model_id
                self._status = "demo"
            return self.status_snapshot(demo_mode=True)

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self._ensure_session_sync, model_id)
        return self.status_snapshot(demo_mode=False)

    async def run_in_worker(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run any MLX operation safely on the dedicated single worker thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: fn(*args, **kwargs))

    def _transcribe_file_sync(
        self,
        audio_path: Path,
        *,
        model_id: str,
        language: Optional[str],
        context: str,
        return_timestamps: bool,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        session = self._ensure_session_sync(model_id)
        start_t = time.perf_counter()
        result = session.transcribe(
            str(audio_path),
            language=normalize_language(language),
            context=context or "",
            return_timestamps=return_timestamps,
            return_chunks=True,
            on_progress=on_progress,
        )
        elapsed = round(time.perf_counter() - start_t, 2)
        segments = _build_file_segments(result)
        return {
            "text": result.text,
            "language": result.language or (language or "Japanese"),
            "segments": segments,
            "elapsed_sec": elapsed,
        }

    async def transcribe_file(
        self,
        audio_path: Path,
        *,
        model_id: str,
        language: Optional[str] = "Japanese",
        context: str = "",
        return_timestamps: bool = True,
        demo_mode: bool = False,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        """Transcribe an uploaded lecture recording into timestamped SubtitleSegments."""
        if demo_mode or not self._capabilities["mlx_qwen3_asr_installed"]:
            await asyncio.sleep(0.45)
            segments: list[SubtitleSegment] = []
            cursor = 0.0
            for idx, (jp, zh) in enumerate(DEMO_CLASSROOM_SENTENCES[:6], start=1):
                dur = 4.2 + (idx % 3) * 1.1
                segments.append(
                    SubtitleSegment(
                        index=idx,
                        start=round(cursor, 2),
                        end=round(cursor + dur, 2),
                        text=jp,
                        tokens=tokenize_furigana(jp),
                        translation=zh,
                        language="Japanese",
                    )
                )
                cursor += dur + 0.4
            return {
                "text": "\n".join(s.text for s in segments),
                "language": "Japanese",
                "segments": segments,
                "elapsed_sec": 0.45,
                "demo": True,
            }

        return await self.run_in_worker(
            self._transcribe_file_sync,
            audio_path,
            model_id=model_id,
            language=language,
            context=context,
            return_timestamps=return_timestamps,
            on_progress=on_progress,
        )

    def create_live_processor(
        self,
        *,
        model_id: str,
        language: Optional[str] = "Japanese",
        context: str = "",
        chunk_size_sec: float = 1.4,
        silence_commit_sec: float = 1.1,
        vad_threshold: float = 0.008,
        max_utterance_sec: float = 20.0,
        demo_mode: bool = False,
    ) -> "LiveStreamProcessor":
        use_demo = demo_mode or not self._capabilities["mlx_qwen3_asr_installed"]
        return LiveStreamProcessor(
            engine=self,
            model_id=model_id,
            language=language,
            context=context,
            chunk_size_sec=chunk_size_sec,
            silence_commit_sec=silence_commit_sec,
            vad_threshold=vad_threshold,
            max_utterance_sec=max_utterance_sec,
            demo_mode=use_demo,
        )

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)


def _build_file_segments(result: Any) -> list[SubtitleSegment]:
    """Group word-level forced-aligner timestamps or chunk outputs into clean classroom subtitle cards."""
    raw_segments = getattr(result, "segments", None)
    raw_chunks = getattr(result, "chunks", None)
    detected_lang = getattr(result, "language", None) or "Japanese"

    # Case 1: Word-level timestamps from ForcedAligner -> group into natural sentences/phrases
    if raw_segments:
        grouped: list[SubtitleSegment] = []
        buf_text: list[str] = []
        seg_start: Optional[float] = None
        seg_end: float = 0.0

        def flush_group() -> None:
            nonlocal buf_text, seg_start, seg_end
            joined = _join_japanese_words(buf_text, detected_lang).strip()
            if joined and seg_start is not None:
                grouped.append(
                    SubtitleSegment(
                        index=len(grouped) + 1,
                        start=round(seg_start, 2),
                        end=round(max(seg_end, seg_start + 0.3), 2),
                        text=joined,
                        tokens=tokenize_furigana(joined),
                        language=detected_lang,
                    )
                )
            buf_text = []
            seg_start = None

        for item in raw_segments:
            w_text = str(item.get("text", "")).strip()
            if not w_text:
                continue
            w_start = float(item.get("start", seg_end))
            w_end = float(item.get("end", w_start + 0.2))

            # Pause > 1.2s between words starts a new subtitle line
            if buf_text and (w_start - seg_end) >= 1.2:
                flush_group()

            if seg_start is None:
                seg_start = w_start
            buf_text.append(w_text)
            seg_end = max(seg_end, w_end)

            current_joined = _join_japanese_words(buf_text, detected_lang)
            elapsed_span = seg_end - seg_start
            if (
                is_sentence_boundary(w_text)
                or len(current_joined) >= 42
                or elapsed_span >= 8.0
            ):
                flush_group()

        flush_group()
        if grouped:
            return grouped

    # Case 2: Chunk-level results (no forced aligner)
    if raw_chunks:
        out: list[SubtitleSegment] = []
        for idx, chunk in enumerate(raw_chunks, start=1):
            c_text = str(chunk.get("text", "")).strip()
            if not c_text:
                continue
            c_start = float(chunk.get("start", 0.0))
            c_end = float(chunk.get("end", c_start + 5.0))
            c_lang = str(chunk.get("language") or detected_lang)
            out.append(
                SubtitleSegment(
                    index=idx,
                    start=round(c_start, 2),
                    end=round(c_end, 2),
                    text=c_text,
                    tokens=tokenize_furigana(c_text),
                    language=c_lang,
                )
            )
        if out:
            return out

    # Case 3: Single plain transcript fallback
    full_text = str(getattr(result, "text", "")).strip()
    if not full_text:
        return []
    return [
        SubtitleSegment(
            index=1,
            start=0.0,
            end=5.0,
            text=full_text,
            tokens=tokenize_furigana(full_text),
            language=detected_lang,
        )
    ]


def _join_japanese_words(parts: list[str], language: str) -> str:
    if language.lower() in {"japanese", "ja", "chinese", "zh", "cantonese"}:
        return "".join(parts)
    return " ".join(parts)


@dataclass
class LiveStreamProcessor:
    """Stateful live classroom streaming controller wrapping mlx_qwen3_asr streaming.

    Features:
    - Energy VAD gate with 0.4s pre-roll ring buffer (no clipped syllables, no silence hallucinations)
    - Uses mlx_qwen3_asr's native windowed streaming (Session.init_streaming / feed_audio / finish_streaming)
    - Automatically finalizes clean subtitle cards on natural teacher pauses (silence_commit_sec)
      or when an uninterrupted lecture utterance exceeds max_utterance_sec, keeping latency O(1)
      even over multi-hour Japanese classes.
    """

    engine: MLXASREngine
    model_id: str
    language: Optional[str] = "Japanese"
    context: str = ""
    chunk_size_sec: float = 1.4
    silence_commit_sec: float = 1.1
    vad_threshold: float = 0.008
    max_utterance_sec: float = 20.0
    demo_mode: bool = False

    # Internal streaming state
    _session: Any = field(default=None, init=False, repr=False)
    _stream_state: Any = field(default=None, init=False, repr=False)
    _total_samples: int = field(default=0, init=False)
    _speech_active: bool = field(default=False, init=False)
    _utterance_start_sec: float = field(default=0.0, init=False)
    _utterance_samples: int = field(default=0, init=False)
    _trailing_silence_sec: float = field(default=0.0, init=False)
    _preroll: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32), init=False)
    _last_committed_len: int = field(default=0, init=False)
    _last_emitted_text: str = field(default="", init=False)
    _emitted_segments: int = field(default=0, init=False)

    # Demo simulation counters
    _demo_index: int = field(default=0, init=False)
    _demo_elapsed: float = field(default=0.0, init=False)
    _demo_char_cursor: int = field(default=0, init=False)

    def _init_fresh_state_sync(self) -> None:
        if self._session is None:
            self._session = self.engine._ensure_session_sync(self.model_id)
        self._stream_state = self._session.init_streaming(
            context=self.context or "",
            language=normalize_language(self.language),
            chunk_size_sec=self.chunk_size_sec,
            max_context_sec=max(24.0, self.max_utterance_sec + 4.0),
            sample_rate=SAMPLE_RATE,
            endpointing_mode="energy",
            reuse_window_prefix=True,
            commit_at_silence=True,
        )
        self._last_committed_len = 0
        self._last_emitted_text = ""

    def update_config(
        self,
        *,
        context: Optional[str] = None,
        language: Optional[str] = None,
        vad_threshold: Optional[float] = None,
        silence_commit_sec: Optional[float] = None,
    ) -> None:
        if context is not None:
            self.context = context
            if self._stream_state is not None:
                self._stream_state.context = context
        if language is not None:
            self.language = language
        if vad_threshold is not None:
            self.vad_threshold = float(vad_threshold)
        if silence_commit_sec is not None:
            self.silence_commit_sec = float(silence_commit_sec)

    def _process_chunk_sync(self, pcm: np.ndarray) -> list[LiveEvent]:
        if pcm.size == 0:
            return []

        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        chunk_dur = float(pcm.size) / SAMPLE_RATE
        now_sec = float(self._total_samples) / SAMPLE_RATE
        self._total_samples += int(pcm.size)
        end_sec = float(self._total_samples) / SAMPLE_RATE

        rms = float(np.sqrt(np.mean(np.square(pcm)))) if pcm.size > 0 else 0.0
        is_speech = rms >= self.vad_threshold

        # Maintain 0.4s pre-roll buffer when idle so speech onset isn't clipped
        preroll_max = int(0.4 * SAMPLE_RATE)

        if not self._speech_active:
            if not is_speech:
                self._preroll = np.concatenate([self._preroll, pcm])[-preroll_max:]
                return []
            # Speech onset detected!
            self._speech_active = True
            self._utterance_start_sec = max(0.0, now_sec - (len(self._preroll) / SAMPLE_RATE))
            self._utterance_samples = 0
            self._trailing_silence_sec = 0.0
            if self._stream_state is None:
                self._init_fresh_state_sync()
            feed_pcm = np.concatenate([self._preroll, pcm]) if self._preroll.size > 0 else pcm
            self._preroll = np.array([], dtype=np.float32)
        else:
            feed_pcm = pcm
            if is_speech:
                self._trailing_silence_sec = 0.0
            else:
                self._trailing_silence_sec += chunk_dur

        self._utterance_samples += int(feed_pcm.size)
        utterance_dur = float(self._utterance_samples) / SAMPLE_RATE
        events: list[LiveEvent] = []

        t0 = time.perf_counter()
        self._stream_state = self._session.feed_audio(feed_pcm, self._stream_state)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        # If mlx_qwen3_asr internally committed a window during long uninterrupted speech,
        # emit that committed chunk cleanly so the live dock never grows unboundedly.
        committed_now = str(getattr(self._stream_state, "committed_text", "") or "")
        if len(committed_now) > self._last_committed_len:
            delta = committed_now[self._last_committed_len :].strip()
            self._last_committed_len = len(committed_now)
            if delta:
                seg = self._make_segment(
                    text=delta,
                    start=self._utterance_start_sec,
                    end=end_sec,
                    language=self._detected_lang(),
                )
                events.append(
                    LiveEvent(
                        kind="final",
                        text=delta,
                        language=seg.language,
                        start=seg.start,
                        end=seg.end,
                        rms=rms,
                        latency_ms=latency_ms,
                        segment=seg,
                    )
                )
                self._utterance_start_sec = end_sec

        # Current live window text (after any already-emitted committed prefix)
        full_text = str(getattr(self._stream_state, "text", "") or "")
        stable_full = str(getattr(self._stream_state, "stable_text", "") or "")
        live_text = full_text[self._last_committed_len :].strip()
        stable_slice = stable_full[self._last_committed_len :].strip()
        if not live_text.startswith(stable_slice):
            stable_slice = ""
        unstable_slice = live_text[len(stable_slice) :]

        # Decide whether to finalize this utterance now
        should_finalize_pause = (
            self._trailing_silence_sec >= self.silence_commit_sec and utterance_dur >= 0.6
        )
        should_finalize_max = utterance_dur >= self.max_utterance_sec and (
            not is_speech or is_sentence_boundary(live_text)
        )

        if should_finalize_pause or should_finalize_max:
            final_ev = self._finalize_current_sync(end_sec=end_sec, rms=rms)
            if final_ev is not None:
                events.append(final_ev)
            return events

        if live_text and live_text != self._last_emitted_text:
            self._last_emitted_text = live_text
            events.append(
                LiveEvent(
                    kind="partial",
                    text=live_text,
                    stable_text=stable_slice,
                    unstable_text=unstable_slice,
                    language=self._detected_lang(),
                    start=self._utterance_start_sec,
                    end=end_sec,
                    rms=rms,
                    latency_ms=latency_ms,
                )
            )

        return events

    def _finalize_current_sync(self, *, end_sec: float, rms: float = 0.0) -> Optional[LiveEvent]:
        if not self._speech_active or self._stream_state is None:
            self._speech_active = False
            self._trailing_silence_sec = 0.0
            self._utterance_samples = 0
            return None

        t0 = time.perf_counter()
        self._stream_state = self._session.finish_streaming(self._stream_state)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        full_text = str(getattr(self._stream_state, "text", "") or "")
        final_text = full_text[self._last_committed_len :].strip()
        lang = self._detected_lang()

        # Reset for next utterance (instant — no model reload)
        self._speech_active = False
        self._trailing_silence_sec = 0.0
        self._utterance_samples = 0
        self._init_fresh_state_sync()

        if not final_text:
            return None

        seg = self._make_segment(
            text=final_text,
            start=self._utterance_start_sec,
            end=end_sec,
            language=lang,
        )
        return LiveEvent(
            kind="final",
            text=final_text,
            language=seg.language,
            start=seg.start,
            end=seg.end,
            rms=rms,
            latency_ms=latency_ms,
            segment=seg,
        )

    def _detected_lang(self) -> str:
        raw = getattr(self._stream_state, "language", None)
        if raw and raw != "unknown":
            return str(raw)
        return normalize_language(self.language) or "Japanese"

    def _make_segment(self, *, text: str, start: float, end: float, language: str) -> SubtitleSegment:
        self._emitted_segments += 1
        return SubtitleSegment(
            index=self._emitted_segments,
            start=round(start, 2),
            end=round(max(end, start + 0.3), 2),
            text=text,
            tokens=tokenize_furigana(text),
            language=language,
        )

    def _process_demo_chunk(self, pcm: np.ndarray) -> list[LiveEvent]:
        """Simulate realistic progressive Japanese lecture streaming when demo_mode is active."""
        chunk_dur = max(0.15, float(pcm.size) / SAMPLE_RATE)
        rms = float(np.sqrt(np.mean(np.square(pcm)))) if pcm.size > 0 else 0.04
        if rms < 0.0005:
            rms = 0.035  # Visual activity for synthetic silence in demo mode

        start_t = self._total_samples / SAMPLE_RATE
        self._total_samples += max(int(0.25 * SAMPLE_RATE), int(pcm.size))
        end_t = self._total_samples / SAMPLE_RATE
        self._demo_elapsed += chunk_dur

        jp, zh = DEMO_CLASSROOM_SENTENCES[self._demo_index % len(DEMO_CLASSROOM_SENTENCES)]
        # Reveal roughly 10 Japanese chars/sec
        target_chars = min(len(jp), max(3, int(self._demo_elapsed * 11)))
        if target_chars < len(jp):
            partial = jp[:target_chars]
            stable_cut = max(0, len(partial) - 4)
            return [
                LiveEvent(
                    kind="partial",
                    text=partial,
                    stable_text=partial[:stable_cut],
                    unstable_text=partial[stable_cut:],
                    language="Japanese",
                    start=start_t,
                    end=end_t,
                    rms=rms,
                    latency_ms=42.0,
                )
            ]

        # Complete this demo sentence
        self._demo_index += 1
        self._demo_elapsed = 0.0
        seg = self._make_segment(
            text=jp,
            start=max(0.0, end_t - 3.6),
            end=end_t,
            language="Japanese",
        )
        seg.translation = zh
        return [
            LiveEvent(
                kind="final",
                text=jp,
                language="Japanese",
                start=seg.start,
                end=seg.end,
                rms=rms,
                latency_ms=68.0,
                segment=seg,
            )
        ]

    async def process_pcm(self, pcm: np.ndarray) -> list[LiveEvent]:
        if self.demo_mode:
            return self._process_demo_chunk(pcm)
        return await self.engine.run_in_worker(self._process_chunk_sync, pcm)

    async def flush(self) -> Optional[LiveEvent]:
        if self.demo_mode:
            return None
        end_sec = float(self._total_samples) / SAMPLE_RATE
        return await self.engine.run_in_worker(self._finalize_current_sync, end_sec=end_sec)
