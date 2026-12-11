"""Pydantic schemas for KotoSub API and WebSocket payloads."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RubyToken(BaseModel):
    """Single text run with optional Hiragana reading for HTML <ruby> rendering."""

    surface: str
    reading: str = ""
    is_kanji: bool = False


class SubtitleSegment(BaseModel):
    """A finalized subtitle line inside a lecture session."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    index: int = 0
    start: float = 0.0
    end: float = 0.0
    text: str = ""
    tokens: list[RubyToken] = Field(default_factory=list)
    translation: str = ""
    language: str = "Japanese"
    bookmarked: bool = False
    note: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class LectureSession(BaseModel):
    """Persisted class transcript session (either live classroom or recorded file)."""

    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    title: str = "日本語の授業"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    source: Literal["live", "file"] = "live"
    model_id: str = "Qwen/Qwen3-ASR-1.7B"
    language: str = "Japanese"
    context: str = ""
    duration: float = 0.0
    audio_filename: Optional[str] = None
    segments: list[SubtitleSegment] = Field(default_factory=list)


class LectureSessionSummary(BaseModel):
    """Lightweight session list item for Archive sidebar."""

    id: str
    title: str
    created_at: str
    updated_at: str
    source: Literal["live", "file"]
    model_id: str
    language: str
    duration: float
    segment_count: int
    bookmark_count: int
    preview: str = ""


class CreateSessionRequest(BaseModel):
    title: Optional[str] = None
    source: Literal["live", "file"] = "live"
    model_id: Optional[str] = None
    language: Optional[str] = None
    context: Optional[str] = None


class UpdateSessionRequest(BaseModel):
    title: Optional[str] = None
    context: Optional[str] = None


class UpdateSegmentRequest(BaseModel):
    text: Optional[str] = None
    translation: Optional[str] = None
    bookmarked: Optional[bool] = None
    note: Optional[str] = None


class ModelLoadRequest(BaseModel):
    model_id: str


class TranslateRequest(BaseModel):
    text: str
    context_lines: list[str] = Field(default_factory=list)
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    target_lang: Optional[str] = None


class FuriganaRequest(BaseModel):
    text: str
