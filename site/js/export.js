/**
 * Client-side SRT / WebVTT / Markdown / TXT exporters + optional direct OpenAI-compatible translator.
 */

function fmtSrtTime(seconds) {
  const totalMs = Math.max(0, Math.round((seconds || 0) * 1000));
  const h = Math.floor(totalMs / 3_600_000);
  const m = Math.floor((totalMs % 3_600_000) / 60_000);
  const s = Math.floor((totalMs % 60_000) / 1000);
  const ms = totalMs % 1000;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")},${String(ms).padStart(3, "0")}`;
}

function fmtVttTime(seconds) {
  return fmtSrtTime(seconds).replace(",", ".");
}

function fmtMmSs(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function buildExportContent(session, fmt) {
  const segs = session.segments || [];
  const f = String(fmt || "md").toLowerCase();

  if (f === "srt") {
    const lines = [];
    segs.forEach((seg, idx) => {
      const end = Math.max(seg.end || 0, (seg.start || 0) + 0.6);
      lines.push(String(idx + 1));
      lines.push(`${fmtSrtTime(seg.start)} --> ${fmtSrtTime(end)}`);
      lines.push(seg.text || "");
      if (seg.translation) lines.push(seg.translation);
      lines.push("");
    });
    return { content: lines.join("\n"), ext: "srt", mime: "application/x-subrip;charset=utf-8" };
  }

  if (f === "vtt") {
    const lines = ["WEBVTT", ""];
    segs.forEach((seg) => {
      const end = Math.max(seg.end || 0, (seg.start || 0) + 0.6);
      lines.push(`${fmtVttTime(seg.start)} --> ${fmtVttTime(end)}`);
      lines.push(seg.text || "");
      if (seg.translation) lines.push(seg.translation);
      lines.push("");
    });
    return { content: lines.join("\n"), ext: "vtt", mime: "text/vtt;charset=utf-8" };
  }

  if (f === "md" || f === "markdown") {
    const lines = [
      `# ${session.title || "日语课堂字幕"}`,
      "",
      `- **时间**: ${(session.created_at || "").slice(0, 19).replace("T", " ")}`,
      `- **模型**: \`${session.model_id || "Qwen3-ASR-WebGPU"}\``,
      `- **语言**: ${session.language || "Japanese"}`,
      `- **字幕条数**: ${segs.length}`,
      "",
    ];

    const highlighted = segs.filter((s) => s.bookmarked || s.note);
    if (highlighted.length > 0) {
      lines.push("## 课堂重点与笔记", "");
      for (const seg of highlighted) {
        lines.push(`- **[${fmtMmSs(seg.start)}]** ${seg.text}`);
        if (seg.translation) lines.push(`  - 译：${seg.translation}`);
        if (seg.note) lines.push(`  - 笔记：${seg.note}`);
      }
      lines.push("");
    }

    lines.push("## 完整字幕记录", "");
    for (const seg of segs) {
      lines.push(`**[${fmtMmSs(seg.start)}]**${seg.bookmarked ? " ★" : ""} ${seg.text}`);
      if (seg.translation) lines.push(`> ${seg.translation}`);
      if (seg.note) lines.push(`> 笔记：${seg.note}`);
      lines.push("");
    }
    return { content: lines.join("\n"), ext: "md", mime: "text/markdown;charset=utf-8" };
  }

  const lines = [];
  for (const seg of segs) {
    lines.push(`[${fmtMmSs(seg.start)}] ${seg.text}`);
    if (seg.translation) lines.push(`        ${seg.translation}`);
  }
  return { content: lines.join("\n") + "\n", ext: "txt", mime: "text/plain;charset=utf-8" };
}

export function downloadSessionExport(session, fmt) {
  const { content, ext, mime } = buildExportContent(session, fmt);
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const safeTitle = (session.title || "kotosub").replace(/[\\/:*?"<>|]/g, "_").slice(0, 80);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeTitle}.${ext}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Direct client-side OpenAI-compatible translation call (works with CORS-enabled APIs like DeepSeek/OpenAI/Ollama).
 */
export async function translateSubtitleDirect(
  text,
  { baseUrl, apiKey = "", model, targetLang = "简体中文", contextLines = [] }
) {
  const cleaned = String(text || "").trim();
  if (!cleaned) return "";
  if (!baseUrl || !model) {
    throw new Error("请先在设置中配置翻译 API 地址和模型名称");
  }

  let endpoint = baseUrl.replace(/\/+$/, "");
  if (!endpoint.endsWith("/chat/completions")) {
    endpoint += "/chat/completions";
  }

  const headers = { "Content-Type": "application/json" };
  if (apiKey.trim()) {
    headers.Authorization = `Bearer ${apiKey.trim()}`;
  }

  const userParts = [];
  const recent = contextLines.slice(-2).filter(Boolean);
  if (recent.length > 0) {
    userParts.push("【前文参考（无需翻译）】\n" + recent.join("\n"));
  }
  userParts.push(`【需要翻译的当前字幕】\n${cleaned}`);

  const resp = await fetch(endpoint, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model,
      temperature: 0.2,
      max_tokens: 256,
      messages: [
        {
          role: "system",
          content: `你是专业的日语课堂字幕翻译助手。请将日语自然简洁地翻译为${targetLang}，只输出译文本身，不要加引号或解释。`,
        },
        { role: "user", content: userParts.join("\n\n") },
      ],
    }),
  });

  if (!resp.ok) {
    throw new Error(`翻译请求失败 (HTTP ${resp.status})`);
  }
  const data = await resp.json();
  return String(data?.choices?.[0]?.message?.content || "").trim();
}
