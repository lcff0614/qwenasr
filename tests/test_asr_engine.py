"""Unit tests for Japanese NLP Furigana & MLX Qwen3-ASR streaming/file engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from backend.asr_engine import LiveStreamProcessor, MLXASREngine, _build_file_segments
from backend.japanese_nlp import _split_okurigana, tokenize_furigana


def test_furigana_okurigana_trimming():
    tokens = tokenize_furigana("食べる")
    assert "".join(t.surface for t in tokens) == "食べる"
    # Kanji part gets reading, trailing hiragana okurigana does not
    kanji_tokens = [t for t in tokens if t.is_kanji]
    assert len(kanji_tokens) == 1
    assert kanji_tokens[0].surface == "食"
    assert kanji_tokens[0].reading == "た"

    keigo = tokenize_furigana("お帰りになる")
    assert "".join(t.surface for t in keigo) == "お帰りになる"
    assert any(t.surface == "帰" and t.reading == "かえ" and t.is_kanji for t in keigo)
    assert any(t.surface == "お" and not t.is_kanji for t in keigo)

    direct = _split_okurigana("お金", "おかね")
    assert [(t.surface, t.reading, t.is_kanji) for t in direct] == [
        ("お", "お", False),
        ("金", "かね", True),
    ]


def test_furigana_pure_kana_no_ruby():
    tokens = tokenize_furigana("ひらがなとカタカナ")
    assert "".join(t.surface for t in tokens) == "ひらがなとカタカナ"
    assert all(not t.is_kanji for t in tokens)


@dataclass
class _FakeStreamingState:
    context: str = ""
    language: str = "Japanese"
    text: str = ""
    stable_text: str = ""
    committed_text: str = ""
    chunks_fed: int = 0


class _FakeMLXSession:
    """Mock matching exact mlx_qwen3_asr.Session streaming contract."""

    def __init__(self) -> None:
        self.init_calls: list[dict] = []
        self.feed_calls: int = 0
        self.finish_calls: int = 0

    def init_streaming(self, **kwargs):
        self.init_calls.append(kwargs)
        return _FakeStreamingState(context=kwargs.get("context", ""))

    def feed_audio(self, pcm: np.ndarray, state: _FakeStreamingState):
        self.feed_calls += 1
        state.chunks_fed += 1
        if state.chunks_fed == 1:
            state.text = "今日の授業"
            state.stable_text = "今日の"
        else:
            state.text = "今日の授業を始めます。"
            state.stable_text = "今日の授業を"
        return state

    def finish_streaming(self, state: _FakeStreamingState):
        self.finish_calls += 1
        state.text = "今日の授業を始めます。"
        state.stable_text = state.text
        return state


def test_live_stream_processor_vad_and_pause_finalization():
    engine = MLXASREngine()
    fake_session = _FakeMLXSession()
    proc = LiveStreamProcessor(
        engine=engine,
        model_id="Qwen/Qwen3-ASR-1.7B",
        language="Japanese",
        context="敬語 宿題",
        chunk_size_sec=1.0,
        silence_commit_sec=0.8,
        vad_threshold=0.01,
        demo_mode=False,
    )
    proc._session = fake_session

    # 1. Pure silence should NOT trigger ASR inference (prevents hallucinations)
    silence = np.zeros(8000, dtype=np.float32)  # 0.5s
    assert proc._process_chunk_sync(silence) == []
    assert fake_session.feed_calls == 0

    # 2. Speech onset -> triggers init_streaming + feed_audio + partial event
    speech = np.full(8000, 0.05, dtype=np.float32)  # 0.5s loud
    ev1 = proc._process_chunk_sync(speech)
    assert fake_session.feed_calls == 1
    assert len(ev1) == 1
    assert ev1[0].kind == "partial"
    assert ev1[0].text == "今日の授業"
    assert fake_session.init_calls[0]["language"] == "Japanese"
    assert fake_session.init_calls[0]["context"] == "敬語 宿題"

    # 3. More speech -> updated partial
    ev2 = proc._process_chunk_sync(speech)
    assert len(ev2) == 1
    assert ev2[0].kind == "partial"
    assert ev2[0].text == "今日の授業を始めます。"

    # 4. Pause >= silence_commit_sec (0.5s + 0.5s = 1.0s >= 0.8s) -> finalize & reset state!
    ev3 = proc._process_chunk_sync(silence)
    assert ev3 == []  # only 0.5s silence so far
    ev4 = proc._process_chunk_sync(silence)
    assert len(ev4) == 1
    assert ev4[0].kind == "final"
    assert ev4[0].segment is not None
    assert ev4[0].segment.text == "今日の授業を始めます。"
    assert len(ev4[0].segment.tokens) > 0
    assert fake_session.finish_calls == 1
    assert len(fake_session.init_calls) == 2  # fresh streaming state prepared for next utterance


def test_build_file_segments_groups_word_timestamps():
    @dataclass
    class _FakeResult:
        text: str
        language: str
        segments: Optional[list[dict]] = None
        chunks: Optional[list[dict]] = None

    res = _FakeResult(
        text="おはようございます。今日は文法を勉強します。",
        language="Japanese",
        segments=[
            {"text": "おはよう", "start": 0.0, "end": 0.6},
            {"text": "ございます。", "start": 0.6, "end": 1.4},
            {"text": "今日は", "start": 3.0, "end": 3.5},
            {"text": "文法を", "start": 3.5, "end": 4.1},
            {"text": "勉強します。", "start": 4.1, "end": 5.0},
        ],
    )
    segs = _build_file_segments(res)
    assert len(segs) == 2
    assert segs[0].text == "おはようございます。"
    assert segs[0].start == 0.0
    assert segs[0].end == 1.4
    assert segs[1].text == "今日は文法を勉強します。"
    assert segs[1].start == 3.0
    assert segs[1].end == 5.0
