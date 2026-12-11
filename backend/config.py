"""Configuration, M3 MacBook model presets, and persistent user settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("KOTOSUB_DATA_DIR", str(BASE_DIR / "data")))
SESSIONS_DIR = DATA_DIR / "sessions"
UPLOADS_DIR = DATA_DIR / "uploads"
SETTINGS_FILE = DATA_DIR / "settings.json"
FRONTEND_DIR = BASE_DIR / "frontend"

DEFAULT_MODEL_ID = os.environ.get("KOTOSUB_MODEL", "Qwen/Qwen3-ASR-1.7B")

MODEL_PRESETS: list[dict[str, Any]] = [
    {
        "id": "Qwen/Qwen3-ASR-1.7B",
        "name": "Qwen3-ASR-1.7B (FP16 原版)",
        "badge": "默认 · 最高精度",
        "memory": "~3.4 GB",
        "speed": "1.0x",
        "recommended_for": "16GB / 24GB M3 MacBook，日语识别精度最高（FLEURS 日语 3.6% 错误率）",
    },
    {
        "id": "moona3k/mlx-qwen3-asr-1.7b-8bit",
        "name": "Qwen3-ASR-1.7B (8-bit 量化)",
        "badge": "无损提速",
        "memory": "~2.0 GB",
        "speed": "1.3x",
        "recommended_for": "8GB / 16GB M3 MacBook 推荐，精度与 FP16 一致且更省内存",
    },
    {
        "id": "moona3k/mlx-qwen3-asr-1.7b-4bit",
        "name": "Qwen3-ASR-1.7B (4-bit 量化)",
        "badge": "超低延迟",
        "memory": "~1.2 GB",
        "speed": "1.7x",
        "recommended_for": "8-bit 编码器 + 4-bit 解码器，实时上课字幕最跟手",
    },
    {
        "id": "Qwen/Qwen3-ASR-0.6B",
        "name": "Qwen3-ASR-0.6B (FP16 轻量)",
        "badge": "极速轻量",
        "memory": "~1.2 GB",
        "speed": "1.9x",
        "recommended_for": "多任务同时开 Zoom + 笔记时的轻量备选",
    },
]

LANGUAGE_OPTIONS: list[dict[str, str]] = [
    {"id": "Japanese", "label": "日本語（锁定日语・推荐）", "short": "日本語"},
    {"id": "auto", "label": "自动检测（日中英混合课堂）", "short": "自动"},
    {"id": "Chinese", "label": "中文", "short": "中文"},
    {"id": "English", "label": "English", "short": "EN"},
]

HOTWORD_PRESETS: list[dict[str, str]] = [
    {
        "id": "classroom",
        "name": "日语课堂高频",
        "words": "先生 宿題 テスト 発音 文法 単語 教科書 復習 予習 例文 質問 答え ページ 段落 黒板",
    },
    {
        "id": "keigo",
        "name": "敬语与会话",
        "words": "敬語 尊敬語 謙譲語 丁寧語 召し上がる いらっしゃる おっしゃる いただく ございます 失礼いたします 恐れ入ります",
    },
    {
        "id": "jlpt",
        "name": "JLPT 语法术语",
        "words": "接続詞 副詞 助詞 格助詞 受身 使役 可能形 仮定形 逆接 推量 伝聞 連体形 未然形 自動詞 他動詞",
    },
    {
        "id": "lecture",
        "name": "大学讲义 / ゼミ",
        "words": "講義 レポート ゼミ 論文 参考文献 経済学 社会学 心理学 歴史 考察 結論 要約 発表 質疑応答",
    },
]


class AppSettings(BaseModel):
    """Persistent user preferences for ASR, Japanese display, and optional translation."""

    model_id: str = Field(default=DEFAULT_MODEL_ID)
    language: str = Field(default="Japanese")
    chunk_size_sec: float = Field(default=1.4, ge=0.6, le=4.0)
    silence_commit_sec: float = Field(default=1.1, ge=0.4, le=3.5)
    vad_threshold: float = Field(default=0.008, ge=0.001, le=0.08)
    max_utterance_sec: float = Field(default=20.0, ge=8.0, le=30.0)
    hotwords: str = Field(
        default="先生 宿題 文法 単語 復習 例文 質問",
        description="Space-separated domain terms passed to Qwen3-ASR context parameter.",
    )
    furigana_enabled: bool = Field(default=True)
    font_size: int = Field(default=22, ge=15, le=40)
    theme: str = Field(default="light")  # "light" | "dark"
    auto_scroll: bool = Field(default=True)

    # Optional OpenAI-compatible translation (Ollama / LM Studio / mlx-lm / DeepSeek / OpenAI)
    translation_enabled: bool = Field(default=False)
    translation_base_url: str = Field(default="http://localhost:11434/v1")
    translation_api_key: str = Field(default="")
    translation_model: str = Field(default="qwen2.5:7b")
    translation_target_lang: str = Field(default="简体中文")

    # Demo mode allows trying the UI even without Apple Silicon / downloaded weights
    demo_mode: bool = Field(default=False)


def ensure_data_dirs() -> None:
    """Create local data directories if they do not exist."""
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def load_settings() -> AppSettings:
    """Load settings from disk, falling back to defaults."""
    ensure_data_dirs()
    if not SETTINGS_FILE.exists():
        settings = AppSettings()
        save_settings(settings)
        return settings
    try:
        raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        return AppSettings.model_validate(raw)
    except Exception:
        return AppSettings()


def save_settings(settings: AppSettings) -> AppSettings:
    """Atomically write settings to disk."""
    ensure_data_dirs()
    tmp = SETTINGS_FILE.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(settings.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(SETTINGS_FILE)
    return settings


def normalize_language(lang: Optional[str]) -> Optional[str]:
    """Convert UI language selector value to mlx-qwen3-asr language argument."""
    if not lang:
        return None
    cleaned = lang.strip()
    if cleaned.lower() in {"auto", "none", ""}:
        return None
    return cleaned
