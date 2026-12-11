"""FastAPI application for KotoSub — Qwen3-ASR MLX Japanese Class Subtitle Web App."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from .asr_engine import MLXASREngine
from .config import (
    FRONTEND_DIR,
    HOTWORD_PRESETS,
    LANGUAGE_OPTIONS,
    MODEL_PRESETS,
    UPLOADS_DIR,
    AppSettings,
    ensure_data_dirs,
    load_settings,
    save_settings,
)
from .japanese_nlp import is_furigana_available, to_plain_reading, tokenize_furigana
from .schemas import (
    CreateSessionRequest,
    FuriganaRequest,
    LectureSession,
    ModelLoadRequest,
    SubtitleSegment,
    TranslateRequest,
    UpdateSegmentRequest,
    UpdateSessionRequest,
)
from .storage import (
    append_segment,
    delete_session,
    export_session,
    list_sessions,
    load_session,
    save_session,
    update_segment,
)
from .translator import translate_subtitle

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("kotosub.api")

_settings: AppSettings = load_settings()
_engine: MLXASREngine = MLXASREngine(initial_model_id=_settings.model_id)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_data_dirs()
    logger.info(
        "KotoSub starting | model=%s | mlx_installed=%s | furigana=%s",
        _settings.model_id,
        _engine.is_real_mlx_ready,
        is_furigana_available(),
    )
    yield
    _engine.shutdown()


app = FastAPI(
    title="KotoSub · 日语课堂实时字幕",
    description="Local Japanese class subtitle studio powered by Qwen3-ASR-1.7B & mlx-qwen3-asr on Apple Silicon.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _default_class_title(prefix: str = "日语课堂") -> str:
    return f"{prefix} {datetime.now().strftime('%m-%d %H:%M')}"


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._\-\u3040-\u30ff\u4e00-\u9fff]+", "_", name).strip("_")
    return cleaned[:100] or "lecture_audio.wav"


# ---------------------------------------------------------------------------
# System, Settings & Model endpoints
# ---------------------------------------------------------------------------

@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    return {
        "engine": _engine.status_snapshot(demo_mode=_settings.demo_mode),
        "furigana_available": is_furigana_available(),
        "settings": _settings.model_dump(),
        "model_presets": MODEL_PRESETS,
        "language_options": LANGUAGE_OPTIONS,
        "hotword_presets": HOTWORD_PRESETS,
    }


@app.get("/api/settings")
async def get_settings() -> AppSettings:
    return _settings


@app.put("/api/settings")
async def put_settings(new_settings: AppSettings) -> dict[str, Any]:
    global _settings
    _settings = save_settings(new_settings)
    return {
        "settings": _settings.model_dump(),
        "engine": _engine.status_snapshot(demo_mode=_settings.demo_mode),
    }


@app.post("/api/model/load")
async def post_load_model(req: ModelLoadRequest) -> dict[str, Any]:
    global _settings
    if not req.model_id.strip():
        raise HTTPException(status_code=400, detail="model_id 不能为空")
    _settings.model_id = req.model_id.strip()
    save_settings(_settings)
    try:
        status = await _engine.load_model(_settings.model_id)
        return {"ok": True, "engine": status}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"模型加载失败: {exc}") from exc


# ---------------------------------------------------------------------------
# Japanese Furigana & Translation utilities
# ---------------------------------------------------------------------------

@app.post("/api/furigana")
async def post_furigana(req: FuriganaRequest) -> dict[str, Any]:
    tokens = tokenize_furigana(req.text)
    return {
        "text": req.text,
        "reading": to_plain_reading(req.text),
        "tokens": [t.model_dump() for t in tokens],
        "available": is_furigana_available(),
    }


@app.post("/api/translate")
async def post_translate(req: TranslateRequest) -> dict[str, Any]:
    base_url = (req.base_url or _settings.translation_base_url).strip()
    model = (req.model or _settings.translation_model).strip()
    api_key = req.api_key if req.api_key is not None else _settings.translation_api_key
    target_lang = (req.target_lang or _settings.translation_target_lang).strip()
    if not base_url or not model:
        raise HTTPException(status_code=400, detail="请先配置翻译 API 地址和模型名称")
    try:
        translated = await translate_subtitle(
            req.text,
            base_url=base_url,
            model=model,
            api_key=api_key,
            target_lang=target_lang,
            context_lines=req.context_lines,
        )
        return {"translation": translated}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Lecture Session Archive & Segment editing
# ---------------------------------------------------------------------------

@app.get("/api/sessions")
async def get_sessions(q: str = Query(default="")) -> list[dict[str, Any]]:
    return [item.model_dump() for item in list_sessions(query=q)]


@app.post("/api/sessions")
async def post_session(req: CreateSessionRequest) -> dict[str, Any]:
    session = LectureSession(
        title=(req.title or "").strip() or _default_class_title(),
        source=req.source,
        model_id=req.model_id or _settings.model_id,
        language=req.language or _settings.language,
        context=req.context if req.context is not None else _settings.hotwords,
    )
    save_session(session)
    return session.model_dump()


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> dict[str, Any]:
    session = load_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="找不到该课堂记录")
    return session.model_dump()


@app.patch("/api/sessions/{session_id}")
async def patch_session(session_id: str, req: UpdateSessionRequest) -> dict[str, Any]:
    session = load_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="找不到该课堂记录")
    if req.title is not None and req.title.strip():
        session.title = req.title.strip()
    if req.context is not None:
        session.context = req.context
    save_session(session)
    return session.model_dump()


@app.delete("/api/sessions/{session_id}")
async def remove_session(session_id: str) -> dict[str, Any]:
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="找不到该课堂记录")
    return {"ok": True}


@app.patch("/api/sessions/{session_id}/segments/{segment_id}")
async def patch_segment(
    session_id: str,
    segment_id: str,
    req: UpdateSegmentRequest,
) -> dict[str, Any]:
    tokens = tokenize_furigana(req.text) if req.text is not None else None
    updated = update_segment(
        session_id,
        segment_id,
        text=req.text,
        tokens=tokens,
        translation=req.translation,
        bookmarked=req.bookmarked,
        note=req.note,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="找不到该字幕条目")
    return updated.model_dump()


@app.get("/api/sessions/{session_id}/export")
async def get_export_session(
    session_id: str,
    fmt: str = Query(default="md", pattern="^(srt|vtt|md|markdown|txt)$"),
) -> Response:
    session = load_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="找不到该课堂记录")
    content, media_type, ext = export_session(session, fmt)
    filename = _safe_filename(session.title) + f".{ext}"
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}",
    }
    return PlainTextResponse(content=content, media_type=media_type, headers=headers)


@app.get("/api/sessions/{session_id}/audio")
async def get_session_audio(session_id: str):
    session = load_session(session_id)
    if session is None or not session.audio_filename:
        raise HTTPException(status_code=404, detail="该记录没有关联音频文件")
    audio_path = UPLOADS_DIR / session.audio_filename
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="音频文件不存在")
    return FileResponse(path=audio_path, filename=session.audio_filename)


# ---------------------------------------------------------------------------
# Recorded Lecture File Transcription
# ---------------------------------------------------------------------------

@app.post("/api/transcribe-file")
async def post_transcribe_file(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    model_id: str = Form(default=""),
    language: str = Form(default=""),
    context: str = Form(default=""),
    return_timestamps: bool = Form(default=True),
    translate: bool = Form(default=False),
) -> dict[str, Any]:
    ensure_data_dirs()
    effective_model = model_id.strip() or _settings.model_id
    effective_lang = language.strip() or _settings.language
    effective_context = context if context.strip() else _settings.hotwords

    orig_name = file.filename or "recording.wav"
    session = LectureSession(
        title=title.strip() or Path(orig_name).stem or _default_class_title("录播转写"),
        source="file",
        model_id=effective_model,
        language=effective_lang,
        context=effective_context,
    )

    saved_filename = f"{session.id}_{_safe_filename(orig_name)}"
    saved_path = UPLOADS_DIR / saved_filename
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传的音频文件为空")
    saved_path.write_bytes(data)
    session.audio_filename = saved_filename

    try:
        result = await _engine.transcribe_file(
            saved_path,
            model_id=effective_model,
            language=effective_lang,
            context=effective_context,
            return_timestamps=return_timestamps,
            demo_mode=_settings.demo_mode,
        )
    except Exception as exc:
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(status_code=500, detail=f"转写失败: {exc}") from exc

    segments: list[SubtitleSegment] = result["segments"]

    # Optional batch translation if requested & configured
    if (
        translate
        and _settings.translation_base_url
        and _settings.translation_model
        and not result.get("demo")
    ):
        prev_lines: list[str] = []
        for seg in segments:
            try:
                seg.translation = await translate_subtitle(
                    seg.text,
                    base_url=_settings.translation_base_url,
                    model=_settings.translation_model,
                    api_key=_settings.translation_api_key,
                    target_lang=_settings.translation_target_lang,
                    context_lines=prev_lines,
                )
            except Exception:
                pass
            prev_lines.append(seg.text)

    session.segments = segments
    session.language = str(result.get("language") or effective_lang)
    session.duration = max((seg.end for seg in segments), default=0.0)
    save_session(session)

    return {
        "session": session.model_dump(),
        "elapsed_sec": result.get("elapsed_sec", 0.0),
        "demo": bool(result.get("demo", False)),
    }


# ---------------------------------------------------------------------------
# Real-time Live Classroom WebSocket (/ws/live)
# ---------------------------------------------------------------------------

@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    await ws.accept()
    processor = None
    active_session: Optional[LectureSession] = None
    recent_lines: list[str] = []
    bg_tasks: set[asyncio.Task[Any]] = set()
    ws_send_lock = asyncio.Lock()

    async def safe_send(payload: dict[str, Any]) -> None:
        async with ws_send_lock:
            try:
                await ws.send_json(payload)
            except Exception:
                pass

    async def translate_and_push(session_id: str, seg: SubtitleSegment, context_snapshot: list[str]) -> None:
        if not _settings.translation_enabled or seg.translation:
            return
        if not _settings.translation_base_url or not _settings.translation_model:
            return
        try:
            translated = await translate_subtitle(
                seg.text,
                base_url=_settings.translation_base_url,
                model=_settings.translation_model,
                api_key=_settings.translation_api_key,
                target_lang=_settings.translation_target_lang,
                context_lines=context_snapshot,
            )
            if translated:
                update_segment(session_id, seg.id, translation=translated)
                await safe_send(
                    {
                        "type": "translation",
                        "segment_id": seg.id,
                        "translation": translated,
                    }
                )
        except Exception as exc:
            logger.debug("Background translation skipped: %s", exc)

    async def emit_events(events: list[Any]) -> None:
        nonlocal active_session
        for ev in events:
            if ev.kind == "partial":
                await safe_send(
                    {
                        "type": "partial",
                        "text": ev.text,
                        "stable_text": ev.stable_text,
                        "unstable_text": ev.unstable_text,
                        "tokens": [t.model_dump() for t in tokenize_furigana(ev.text)],
                        "language": ev.language,
                        "start": ev.start,
                        "end": ev.end,
                        "rms": round(ev.rms, 5),
                        "latency_ms": ev.latency_ms,
                    }
                )
            elif ev.kind == "final" and ev.segment is not None:
                seg: SubtitleSegment = ev.segment
                if active_session is not None:
                    updated = append_segment(active_session.id, seg)
                    if updated is not None:
                        active_session = updated
                await safe_send(
                    {
                        "type": "segment",
                        "segment": seg.model_dump(),
                        "rms": round(ev.rms, 5),
                        "latency_ms": ev.latency_ms,
                    }
                )
                ctx_copy = list(recent_lines[-2:])
                recent_lines.append(seg.text)
                if active_session is not None and _settings.translation_enabled and not seg.translation:
                    task = asyncio.create_task(translate_and_push(active_session.id, seg, ctx_copy))
                    bg_tasks.add(task)
                    task.add_done_callback(bg_tasks.discard)

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("bytes") is not None:
                raw_bytes = msg["bytes"]
                if processor is None or not raw_bytes:
                    continue
                # Ensure buffer is a multiple of 4 bytes (float32 PCM)
                usable = len(raw_bytes) - (len(raw_bytes) % 4)
                if usable <= 0:
                    continue
                pcm = np.frombuffer(raw_bytes[:usable], dtype="<f4").copy()
                try:
                    events = await processor.process_pcm(pcm)
                    if events:
                        await emit_events(events)
                except Exception as exc:
                    logger.exception("ASR streaming error")
                    await safe_send({"type": "error", "message": f"识别出错: {exc}"})
                continue

            text_data = msg.get("text")
            if not text_data:
                continue
            try:
                payload = json.loads(text_data)
            except json.JSONDecodeError:
                continue

            msg_type = payload.get("type")

            if msg_type == "start":
                req_model = str(payload.get("model_id") or _settings.model_id)
                req_lang = str(payload.get("language") or _settings.language)
                req_context = str(
                    payload.get("context") if payload.get("context") is not None else _settings.hotwords
                )
                req_demo = bool(payload.get("demo_mode", _settings.demo_mode))
                req_session_id = payload.get("session_id")

                if req_session_id:
                    existing = load_session(str(req_session_id))
                    active_session = existing
                else:
                    active_session = None

                if active_session is None:
                    active_session = LectureSession(
                        title=str(payload.get("title") or "").strip() or _default_class_title(),
                        source="live",
                        model_id=req_model,
                        language=req_lang,
                        context=req_context,
                    )
                    save_session(active_session)

                recent_lines = [seg.text for seg in active_session.segments[-3:]]

                # Notify client if model needs loading
                if not req_demo and _engine.is_real_mlx_ready:
                    snap = _engine.status_snapshot(demo_mode=False)
                    if snap["loaded_model_id"] != req_model:
                        await safe_send(
                            {
                                "type": "status",
                                "status": "loading",
                                "message": f"正在加载 {req_model} 到 Apple Silicon Metal GPU...",
                            }
                        )
                        try:
                            await _engine.load_model(req_model)
                        except Exception as exc:
                            await safe_send({"type": "error", "message": f"模型加载失败: {exc}"})
                            continue

                processor = _engine.create_live_processor(
                    model_id=req_model,
                    language=req_lang,
                    context=req_context,
                    chunk_size_sec=float(payload.get("chunk_size_sec") or _settings.chunk_size_sec),
                    silence_commit_sec=float(
                        payload.get("silence_commit_sec") or _settings.silence_commit_sec
                    ),
                    vad_threshold=float(payload.get("vad_threshold") or _settings.vad_threshold),
                    max_utterance_sec=float(
                        payload.get("max_utterance_sec") or _settings.max_utterance_sec
                    ),
                    demo_mode=req_demo,
                )

                await safe_send(
                    {
                        "type": "started",
                        "session": active_session.model_dump(),
                        "demo_active": processor.demo_mode,
                        "model_id": req_model,
                        "engine": _engine.status_snapshot(demo_mode=req_demo),
                    }
                )

            elif msg_type == "demo_tick":
                if processor is not None and processor.demo_mode:
                    synthetic = np.zeros(int(0.45 * 16000), dtype=np.float32)
                    events = await processor.process_pcm(synthetic)
                    if events:
                        await emit_events(events)

            elif msg_type == "update_config":
                if processor is not None:
                    processor.update_config(
                        context=payload.get("context"),
                        language=payload.get("language"),
                        vad_threshold=payload.get("vad_threshold"),
                        silence_commit_sec=payload.get("silence_commit_sec"),
                    )
                if active_session is not None and payload.get("context") is not None:
                    active_session.context = str(payload.get("context"))
                    save_session(active_session)

            elif msg_type == "flush":
                if processor is not None:
                    final_ev = await processor.flush()
                    if final_ev is not None:
                        await emit_events([final_ev])

            elif msg_type == "stop":
                if processor is not None:
                    final_ev = await processor.flush()
                    if final_ev is not None:
                        await emit_events([final_ev])
                    processor = None
                await safe_send(
                    {
                        "type": "stopped",
                        "session_id": active_session.id if active_session else None,
                    }
                )

            elif msg_type == "ping":
                await safe_send({"type": "pong"})

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("WebSocket loop terminated: %s", exc)
    finally:
        if processor is not None:
            try:
                final_ev = await processor.flush()
                if final_ev is not None and final_ev.segment is not None and active_session is not None:
                    append_segment(active_session.id, final_ev.segment)
            except Exception:
                pass
        for task in list(bg_tasks):
            task.cancel()


# ---------------------------------------------------------------------------
# Static Frontend Serving
# ---------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(path=index_file)
