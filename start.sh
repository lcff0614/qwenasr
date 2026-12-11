#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PORT="${KOTOSUB_PORT:-8000}"
HOST="${KOTOSUB_HOST:-127.0.0.1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=================================================="
echo "  KotoSub · ことば字幕 (Qwen3-ASR-1.7B + MLX)"
echo "=================================================="

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "❌ 未找到 python3，请先安装 Python 3.10+ (推荐 brew install python@3.12)"
  exit 1
fi

if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  echo "✓ 检测到 Apple Silicon Mac (Metal GPU 可用)"
  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "⚠️ 未检测到 ffmpeg（录播 MP3/M4A/MP4 转写需要），建议运行: brew install ffmpeg"
  fi
else
  echo "ℹ️ 当前非 Apple Silicon Mac，将以演示模式启动界面。"
fi

if [[ ! -d ".venv" ]]; then
  echo "→ 正在创建虚拟环境 .venv ..."
  "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "→ 检查并安装依赖..."
pip install --upgrade pip --quiet
pip install -r requirements.txt

echo ""
echo "✓ 启动 KotoSub 本地服务: http://${HOST}:${PORT}"
echo "  首次点击「开始上课字幕」时，会自动下载并缓存 Qwen/Qwen3-ASR-1.7B 权重。"
echo "  按 Ctrl+C 停止服务。"
echo ""

# Open browser automatically on macOS after short delay
if [[ "$(uname -s)" == "Darwin" ]]; then
  (sleep 1.5 && open "http://${HOST}:${PORT}") >/dev/null 2>&1 &
fi

exec uvicorn backend.main:app --host "$HOST" --port "$PORT"
