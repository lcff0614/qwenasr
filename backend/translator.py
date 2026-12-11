"""Optional OpenAI-compatible async translator for bilingual Japanese -> Chinese subtitles."""

from __future__ import annotations

import logging
from typing import Optional

import httpx

logger = logging.getLogger("kotosub.translator")


async def translate_subtitle(
    text: str,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    target_lang: str = "简体中文",
    context_lines: Optional[list[str]] = None,
    timeout: float = 15.0,
) -> str:
    """Translate a Japanese classroom utterance using any OpenAI-compatible endpoint.

    Works with local Ollama (http://localhost:11434/v1), LM Studio (http://localhost:1234/v1),
    mlx_lm.server, DeepSeek, Qwen DashScope, or OpenAI.
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    system_prompt = (
        f"你是一位专业的日语课堂实时字幕翻译助手。请将日语课堂发言准确、自然、简洁地翻译为{target_lang}。"
        "保留专业术语或语法术语的准确性，只输出翻译结果本身，不要添加任何解释、引号或前缀。"
    )

    user_parts: list[str] = []
    if context_lines:
        recent = [line.strip() for line in context_lines[-2:] if line.strip()]
        if recent:
            user_parts.append("【前文参考（无需翻译）】\n" + "\n".join(recent))
    user_parts.append(f"【需要翻译的当前字幕】\n{cleaned}")

    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            content = choices[0].get("message", {}).get("content", "")
            return str(content).strip()
    except Exception as exc:
        logger.warning("Translation failed (%s): %s", endpoint, exc)
        raise RuntimeError(f"翻译请求失败: {exc}") from exc
