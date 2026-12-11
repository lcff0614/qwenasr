"""End-to-end API, WebSocket live streaming, file upload, and export tests for KotoSub."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Isolate test data in a temporary directory before importing backend modules
_TMP_DIR = tempfile.mkdtemp(prefix="kotosub_test_")
os.environ["KOTOSUB_DATA_DIR"] = _TMP_DIR

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_index_and_status():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "KotoSub" in resp.text

    status = client.get("/api/status")
    assert status.status_code == 200
    body = status.json()
    assert body["settings"]["model_id"] == "Qwen/Qwen3-ASR-1.7B"
    assert len(body["model_presets"]) >= 4
    assert body["furigana_available"] is True


def test_furigana_endpoint():
    resp = client.post("/api/furigana", json={"text": "日本語の授業"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["reading"] == "にほんごのじゅぎょう"
    assert any(t["surface"] == "日本語" and t["is_kanji"] for t in data["tokens"])


def test_live_websocket_session_and_exports():
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json(
            {
                "type": "start",
                "title": "第3回 敬語テスト",
                "language": "Japanese",
                "context": "敬語 尊敬語 謙譲語",
                "demo_mode": True,
            }
        )
        started = ws.receive_json()
        assert started["type"] == "started"
        session_id = started["session"]["id"]

        got_partial = False
        got_segment = None
        for _ in range(15):
            ws.send_json({"type": "demo_tick"})
            ev = ws.receive_json()
            if ev["type"] == "partial":
                got_partial = True
            elif ev["type"] == "segment":
                got_segment = ev["segment"]
                break

        assert got_partial is True
        assert got_segment is not None
        assert len(got_segment["tokens"]) > 0

        ws.send_json({"type": "stop"})
        stopped = ws.receive_json()
        assert stopped["type"] == "stopped"

    # Verify session persisted & supports bookmark/note/edit
    seg_id = got_segment["id"]
    patched = client.patch(
        f"/api/sessions/{session_id}/segments/{seg_id}",
        json={"bookmarked": True, "note": "重要表現", "text": "今日は敬語を勉強します。"},
    )
    assert patched.status_code == 200
    updated_seg = patched.json()
    assert updated_seg["bookmarked"] is True
    assert updated_seg["note"] == "重要表現"
    assert any(t["surface"] == "敬語" and t["reading"] == "けいご" for t in updated_seg["tokens"])

    # Verify exports (SRT, VTT, Markdown, TXT)
    for fmt, expected_token in [
        ("srt", "-->"),
        ("vtt", "WEBVTT"),
        ("md", "## 课堂重点与笔记"),
        ("txt", "今日は敬語を勉強します。"),
    ]:
        exp = client.get(f"/api/sessions/{session_id}/export?fmt={fmt}")
        assert exp.status_code == 200
        assert expected_token in exp.text

    # Verify search in archive
    found = client.get("/api/sessions?q=敬語")
    assert found.status_code == 200
    assert any(item["id"] == session_id for item in found.json())


def test_file_upload_transcription_and_audio_stream():
    fake_wav = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
    resp = client.post(
        "/api/transcribe-file",
        files={"file": ("lesson_04.wav", fake_wav, "audio/wav")},
        data={
            "title": "第4回 録音テスト",
            "model_id": "Qwen/Qwen3-ASR-1.7B",
            "language": "Japanese",
            "return_timestamps": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    session = body["session"]
    assert session["title"] == "第4回 録音テスト"
    assert len(session["segments"]) >= 1

    # Verify saved audio stream works
    audio_resp = client.get(f"/api/sessions/{session['id']}/audio")
    assert audio_resp.status_code == 200
    assert audio_resp.content == fake_wav

    # Delete session cleans up cleanly
    del_resp = client.delete(f"/api/sessions/{session['id']}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/sessions/{session['id']}").status_code == 404
