"""Local JSON session persistence and SRT / WebVTT / Markdown / TXT exporters."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from .config import SESSIONS_DIR, UPLOADS_DIR, ensure_data_dirs
from .schemas import LectureSession, LectureSessionSummary, SubtitleSegment, utc_now_iso

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def _session_path(session_id: str) -> Path:
    if not _SAFE_ID_RE.match(session_id):
        raise ValueError(f"Invalid session_id: {session_id!r}")
    ensure_data_dirs()
    return SESSIONS_DIR / f"{session_id}.json"


def save_session(session: LectureSession) -> LectureSession:
    """Atomically persist a LectureSession to disk."""
    session.updated_at = utc_now_iso()
    if session.segments:
        session.duration = max(session.duration, max(seg.end for seg in session.segments))
    path = _session_path(session.id)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(session.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
    return session


def load_session(session_id: str) -> Optional[LectureSession]:
    """Load a LectureSession by ID, or None if missing."""
    try:
        path = _session_path(session_id)
    except ValueError:
        return None
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return LectureSession.model_validate(raw)
    except Exception:
        return None


def list_sessions(query: str = "") -> list[LectureSessionSummary]:
    """List saved lecture sessions sorted by most recently updated."""
    ensure_data_dirs()
    q = query.strip().lower()
    summaries: list[LectureSessionSummary] = []

    for path in SESSIONS_DIR.glob("*.json"):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            session = LectureSession.model_validate(raw)
        except Exception:
            continue

        if q:
            haystack = " ".join(
                [
                    session.title,
                    session.context,
                    " ".join(seg.text for seg in session.segments),
                    " ".join(seg.note for seg in session.segments if seg.note),
                ]
            ).lower()
            if q not in haystack:
                continue

        preview = ""
        if session.segments:
            preview = " ".join(seg.text for seg in session.segments[:2])[:110]

        summaries.append(
            LectureSessionSummary(
                id=session.id,
                title=session.title,
                created_at=session.created_at,
                updated_at=session.updated_at,
                source=session.source,
                model_id=session.model_id,
                language=session.language,
                duration=session.duration,
                segment_count=len(session.segments),
                bookmark_count=sum(1 for seg in session.segments if seg.bookmarked),
                preview=preview,
            )
        )

    summaries.sort(key=lambda item: item.updated_at, reverse=True)
    return summaries


def delete_session(session_id: str) -> bool:
    """Delete a lecture session and any associated uploaded audio file."""
    session = load_session(session_id)
    if session is None:
        return False
    if session.audio_filename:
        audio_path = UPLOADS_DIR / session.audio_filename
        if audio_path.exists():
            try:
                audio_path.unlink()
            except OSError:
                pass
    path = _session_path(session_id)
    if path.exists():
        path.unlink()
    return True


def append_segment(session_id: str, segment: SubtitleSegment) -> Optional[LectureSession]:
    """Append a finalized subtitle segment and persist."""
    session = load_session(session_id)
    if session is None:
        return None
    segment.index = len(session.segments) + 1
    session.segments.append(segment)
    session.duration = max(session.duration, segment.end)
    return save_session(session)


def update_segment(
    session_id: str,
    segment_id: str,
    *,
    text: Optional[str] = None,
    tokens: Optional[list] = None,
    translation: Optional[str] = None,
    bookmarked: Optional[bool] = None,
    note: Optional[str] = None,
) -> Optional[SubtitleSegment]:
    """Update a single subtitle segment inside a saved session."""
    session = load_session(session_id)
    if session is None:
        return None
    for seg in session.segments:
        if seg.id == segment_id:
            if text is not None:
                seg.text = text
            if tokens is not None:
                seg.tokens = tokens
            if translation is not None:
                seg.translation = translation
            if bookmarked is not None:
                seg.bookmarked = bookmarked
            if note is not None:
                seg.note = note
            save_session(session)
            return seg
    return None


# ---------------------------------------------------------------------------
# Export formatters
# ---------------------------------------------------------------------------

def _fmt_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    return _fmt_srt_time(seconds).replace(",", ".")


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def export_session(session: LectureSession, fmt: str) -> tuple[str, str, str]:
    """Export a session to (content, media_type, file_extension)."""
    fmt_clean = fmt.lower().strip()
    if fmt_clean == "srt":
        lines: list[str] = []
        for idx, seg in enumerate(session.segments, start=1):
            end = max(seg.end, seg.start + 0.5)
            lines.append(str(idx))
            lines.append(f"{_fmt_srt_time(seg.start)} --> {_fmt_srt_time(end)}")
            lines.append(seg.text)
            if seg.translation:
                lines.append(seg.translation)
            lines.append("")
        return "\n".join(lines), "application/x-subrip; charset=utf-8", "srt"

    if fmt_clean == "vtt":
        lines = ["WEBVTT", ""]
        for seg in session.segments:
            end = max(seg.end, seg.start + 0.5)
            lines.append(f"{_fmt_vtt_time(seg.start)} --> {_fmt_vtt_time(end)}")
            lines.append(seg.text)
            if seg.translation:
                lines.append(seg.translation)
            lines.append("")
        return "\n".join(lines), "text/vtt; charset=utf-8", "vtt"

    if fmt_clean == "md" or fmt_clean == "markdown":
        lines = [
            f"# {session.title}",
            "",
            f"- **时间**: {session.created_at[:19].replace('T', ' ')}",
            f"- **模型**: `{session.model_id}`",
            f"- **语言**: {session.language}",
            f"- **字幕条数**: {len(session.segments)}",
        ]
        if session.context:
            lines.append(f"- **课堂词表**: {session.context}")
        lines.append("")

        bookmarked = [seg for seg in session.segments if seg.bookmarked or seg.note]
        if bookmarked:
            lines.append("## 课堂重点与笔记")
            lines.append("")
            for seg in bookmarked:
                lines.append(f"- **[{_fmt_mmss(seg.start)}]** {seg.text}")
                if seg.translation:
                    lines.append(f"  - 译：{seg.translation}")
                if seg.note:
                    lines.append(f"  - 笔记：{seg.note}")
            lines.append("")

        lines.append("## 完整字幕记录")
        lines.append("")
        for seg in session.segments:
            star = " ★" if seg.bookmarked else ""
            lines.append(f"**[{_fmt_mmss(seg.start)}]**{star} {seg.text}")
            if seg.translation:
                lines.append(f"> {seg.translation}")
            if seg.note:
                lines.append(f"> 笔记：{seg.note}")
            lines.append("")
        return "\n".join(lines), "text/markdown; charset=utf-8", "md"

    # Default: plain text
    lines = []
    for seg in session.segments:
        lines.append(f"[{_fmt_mmss(seg.start)}] {seg.text}")
        if seg.translation:
            lines.append(f"        {seg.translation}")
    return "\n".join(lines) + "\n", "text/plain; charset=utf-8", "txt"
