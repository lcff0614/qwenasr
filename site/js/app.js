/**
 * KotoSub · ことば字幕 (Pure-Static WebGPU Edition)
 * Zero-install browser-local Japanese classroom subtitles powered by Qwen3-ASR ONNX + WebGPU.
 */

import { AudioCaptureManager, decodeAudioFileTo16k, listAudioInputDevices } from "./audio.js";
import {
  deleteSessionFromDb,
  getSessionFromDb,
  listSessionsFromDb,
  loadSettings,
  MIRROR_PRESETS,
  MODEL_PRESETS,
  saveSessionToDb,
  saveSettings,
} from "./db.js";
import { downloadSessionExport, translateSubtitleDirect } from "./export.js";
import {
  tokenizeFuriganaAsync,
  tokenizeFuriganaSync,
  toPlainReadingAsync,
} from "./furigana.js";
import { SAMPLE_RATE, splitAudioAtPauses } from "./mel.js";

const DEMO_SENTENCES = [
  {
    jp: "皆さん、おはようございます。今日の日本語の授業を始めましょう。",
    zh: "大家好，早上好。我们开始今天的日语课吧。",
  },
  {
    jp: "今日は敬語の中でも、特に尊敬語と謙譲語の違いについて勉強します。",
    zh: "今天在敬语当中，我们特别学习尊敬语和谦让语的区别。",
  },
  {
    jp: "先生が来るときは「いらっしゃる」を使い、自分が行くときは「参る」を使います。",
    zh: "老师来的时候用「いらっしゃる」，自己去的时候用「参る」。",
  },
  {
    jp: "教科書の四十五ページを開いて、例文を一緒に声に出して読んでみましょう。",
    zh: "请翻开课本第45页，我们一起出声朗读例句吧。",
  },
  {
    jp: "分からない単語や文法があれば、いつでも手を挙げて質問してください。",
    zh: "如果有不懂的单词或语法，随时可以举手提问。",
  },
  {
    jp: "来週の月曜日までに、練習問題の宿題を提出するのを忘れないでください。",
    zh: "请不要忘记在下周一之前提交练习题作业。",
  },
];

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  view: "live",
  settings: loadSettings(),
  gpu: { supported: false, shaderF16: false, info: null },
  cacheStats: { totalBytes: 0, fileCount: 0 },
  modelStatus: "idle", // idle | loading | ready | error
  loadedRepoId: null,
  loadedVariant: null,

  // WebGPU Worker & sequential job queue
  worker: null,
  jobSeq: 0,
  pendingJobs: new Map(), // jobId -> { resolve, reject }
  inferenceQueue: [], // queued utterance jobs
  workerBusy: false,

  // Live classroom capture + VAD state
  isRecording: false,
  isDemoRunning: false,
  liveSession: null,
  liveSegments: [],
  liveStartTs: 0,
  timerInterval: null,
  demoInterval: null,
  demoIndex: 0,
  audioCapture: null,

  // Client-side Energy VAD with 0.4s pre-roll
  vadTotalSamples: 0,
  vadSpeechActive: false,
  vadUtteranceStartSec: 0,
  vadTrailingSilenceSec: 0,
  vadPreRoll: new Float32Array(0),
  vadChunks: [],
  vadUtteranceSamples: 0,

  // File & Archive state
  selectedFile: null,
  fileAudioUrl: null,
  fileSession: null,
  archiveList: [],
  archiveSession: null,
  selectedModelInModal: null,
  stageFontSize: 40,
};

// ============================================================================
// Helpers
// ============================================================================

function uid() {
  return (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}_${Math.random()}`)
    .replace(/-/g, "")
    .slice(0, 12);
}

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return "0 MB";
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function defaultClassTitle(prefix = "日语课堂") {
  const d = new Date();
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const mi = String(d.getMinutes()).padStart(2, "0");
  return `${prefix} ${mm}-${dd} ${hh}:${mi}`;
}

function showToast(message, isError = false) {
  const container = $("#toast-container");
  const el = document.createElement("div");
  el.className = `toast${isError ? " is-error" : ""}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 200ms ease";
    setTimeout(() => el.remove(), 220);
  }, 3200);
}

function renderJapaneseHtml(text, tokens) {
  if (!tokens || tokens.length === 0) {
    return escapeHtml(text || "");
  }
  return tokens
    .map((tok) => {
      const surf = escapeHtml(tok.surface);
      if (tok.is_kanji && tok.reading && tok.reading !== tok.surface) {
        const read = escapeHtml(tok.reading);
        return `<span class="jp-word" data-lookup="${surf}" title="点击查看「${surf}」读音与词典"><ruby>${surf}<rt>${read}</rt></ruby></span>`;
      }
      if (/[\u30a0-\u30ff]{2,}/.test(tok.surface)) {
        return `<span class="jp-word" data-lookup="${surf}" title="点击查询「${surf}」">${surf}</span>`;
      }
      return surf;
    })
    .join("");
}

function concatFloat32(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

// ============================================================================
// WebGPU Worker Lifecycle
// ============================================================================

async function detectGpuMainThread() {
  if (!navigator.gpu) {
    state.gpu = { supported: false, shaderF16: false, info: null };
    renderEnvironmentBadges();
    return state.gpu;
  }
  try {
    const req = (async () => {
      let adapter = await navigator.gpu
        .requestAdapter({ powerPreference: "high-performance" })
        .catch(() => null);
      if (!adapter) {
        adapter = await navigator.gpu.requestAdapter().catch(() => null);
      }
      return adapter;
    })();
    const timeout = new Promise((resolve) => setTimeout(() => resolve(null), 2000));
    const adapter = await Promise.race([req, timeout]);
    if (!adapter) {
      state.gpu = { supported: false, shaderF16: false, info: null };
    } else {
      const info = adapter.info || {};
      state.gpu = {
        supported: true,
        shaderF16: adapter.features.has("shader-f16"),
        info: {
          vendor: info.vendor || "",
          architecture: info.architecture || "",
          description: info.description || info.device || "WebGPU Adapter",
        },
      };
    }
  } catch {
    state.gpu = { supported: false, shaderF16: false, info: null };
  }
  renderEnvironmentBadges();
  return state.gpu;
}

function initWorker() {
  const workerUrl = new URL("./asr-worker.js", import.meta.url);
  const w = new Worker(workerUrl, { type: "module" });
  state.worker = w;

  w.onerror = (err) => {
    console.error("ASR Worker error:", err);
    state.modelStatus = "error";
    const msg = err?.message || "WebGPU Worker 初始化失败（请刷新页面或换用最新版 Chrome / Edge）";
    updateLoadProgress({
      label: "推理引擎启动失败",
      percent: 0,
      sub: msg,
      isError: true,
    });
    $("#btn-quick-load-model").disabled = false;
    $("#btn-quick-load-model").textContent = "重试加载模型";
    $("#btn-load-selected-model").disabled = false;
    $("#btn-load-selected-model").textContent = "加载所选模型";
    renderEnvironmentBadges();
    showToast(msg, true);
  };

  w.onmessageerror = (err) => {
    console.error("ASR Worker message error:", err);
  };

  w.onmessage = (event) => {
    const msg = event.data || {};

    if (msg.type === "probe_result") {
      if (msg.gpu && (msg.gpu.supported || !state.gpu.supported)) {
        state.gpu = msg.gpu;
      }
      state.cacheStats = msg.cacheStats || { totalBytes: 0, fileCount: 0 };
      renderEnvironmentBadges();
      return;
    }

    if (msg.type === "load_stage") {
      updateLoadProgress({
        label: msg.stage,
        percent: msg.percent ?? 0,
        sub: msg.sub || "正在处理…",
      });
      return;
    }

    if (msg.type === "download_progress") {
      const speedMb = msg.speedBps > 0 ? ` · ${(msg.speedBps / (1024 * 1024)).toFixed(1)} MB/s` : "";
      const eta =
        msg.speedBps > 0 && msg.total > msg.loaded
          ? ` · 剩余约 ${Math.max(1, Math.round((msg.total - msg.loaded) / msg.speedBps))}s`
          : "";
      const sizeText =
        msg.total > 0
          ? `${formatBytes(msg.loaded)} / ${formatBytes(msg.total)}`
          : msg.loaded > 0
            ? formatBytes(msg.loaded)
            : "连接中…";
      updateLoadProgress({
        label: msg.fromCache ? `从本地缓存读取：${msg.label}` : `正在下载：${msg.label}`,
        percent: msg.percent ?? 0,
        sub: msg.fromCache
          ? `${msg.fileName} (${sizeText} · 本地命中)`
          : `${msg.fileName} (${sizeText}${speedMb}${eta})`,
      });
      return;
    }

    if (msg.type === "model_ready") {
      state.modelStatus = "ready";
      state.loadedRepoId = msg.repoId;
      state.loadedVariant = msg.variant;
      if (msg.gpu) state.gpu = msg.gpu;
      if (msg.cacheStats) state.cacheStats = msg.cacheStats;

      updateLoadProgress({
        label: `WebGPU 模型已就绪 (${msg.variant})`,
        percent: 100,
        sub: "权重已缓存在浏览器本地，下次打开无需重新下载",
      });
      setTimeout(() => {
        if (state.modelStatus === "ready") {
          $("#global-load-bar").classList.add("is-hidden");
        }
      }, 3500);

      $("#btn-quick-load-model").disabled = false;
      $("#btn-quick-load-model").textContent = "已就绪 · 点击开始上课";
      $("#btn-load-selected-model").disabled = false;
      $("#btn-load-selected-model").textContent = "加载所选模型";
      $("#dock-status-text").textContent = "WebGPU 模型已就绪 · 点击左上角「开始上课字幕」";
      renderEnvironmentBadges();
      showToast(`Qwen3-ASR (${msg.variant}) 加载完成！`);
      return;
    }

    if (msg.type === "load_cancelled") {
      state.modelStatus = "idle";
      $("#global-load-bar").classList.add("is-hidden");
      $("#model-progress-wrap").classList.add("is-hidden");
      $("#btn-quick-load-model").disabled = false;
      $("#btn-quick-load-model").textContent = "加载模型到本机 GPU";
      $("#btn-load-selected-model").disabled = false;
      $("#btn-load-selected-model").textContent = "加载所选模型";
      renderEnvironmentBadges();
      showToast("已取消模型下载");
      return;
    }

    if (msg.type === "cache_cleared") {
      state.modelStatus = "idle";
      state.loadedRepoId = null;
      state.loadedVariant = null;
      state.cacheStats = msg.cacheStats || { totalBytes: 0, fileCount: 0 };
      renderEnvironmentBadges();
      showToast("已清空浏览器本地权重缓存");
      return;
    }

    if (msg.type === "transcribe_result") {
      const pending = state.pendingJobs.get(msg.jobId);
      if (pending) {
        state.pendingJobs.delete(msg.jobId);
        pending.resolve(msg);
      }
      return;
    }

    if (msg.type === "error") {
      if (msg.jobId && state.pendingJobs.has(msg.jobId)) {
        const pending = state.pendingJobs.get(msg.jobId);
        state.pendingJobs.delete(msg.jobId);
        pending.reject(new Error(msg.message));
      } else {
        state.modelStatus = "error";
        updateLoadProgress({
          label: "模型加载失败",
          percent: 0,
          sub: msg.message || "请切换下载源为 HF-Mirror 后重试",
          isError: true,
        });
        $("#btn-quick-load-model").disabled = false;
        $("#btn-quick-load-model").textContent = "重新加载模型";
        $("#btn-load-selected-model").disabled = false;
        $("#btn-load-selected-model").textContent = "加载所选模型";
        renderEnvironmentBadges();
        showToast(msg.message || "WebGPU 引擎出错", true);
      }
    }
  };

  w.postMessage({ type: "probe" });
}

function updateLoadProgress({ label, percent, sub, isError = false }) {
  const pct = Math.max(0, Math.min(100, Number(percent) || 0));

  // Always-visible global banner under topbar
  const gBar = $("#global-load-bar");
  gBar.classList.remove("is-hidden");
  gBar.classList.toggle("is-error", isError);
  $("#global-progress-label").textContent = label;
  $("#global-progress-sub").textContent = sub || "";
  $("#global-progress-pct").textContent = isError ? "失败" : `${pct}%`;
  $("#global-progress-fill").style.width = `${pct}%`;
  $("#btn-cancel-load").textContent = isError ? "关闭" : "取消";

  // Sync inline card progress bar as well
  $("#model-progress-wrap").classList.remove("is-hidden");
  $("#progress-label").textContent = label;
  $("#progress-pct").textContent = isError ? "失败" : `${pct}%`;
  $("#progress-fill").style.width = `${pct}%`;
  $("#progress-sub").textContent = sub || "";

  // Update topbar status pill with live percentage while loading
  if (state.modelStatus === "loading") {
    $("#model-status-label").textContent = `加载中 ${pct}%`;
  }
}

function startLoadingModel(repoId = state.settings.modelId) {
  if (!state.gpu.supported) {
    showToast("当前浏览器未检测到 WebGPU，请使用桌面版 Chrome 113+ 或 Edge。", true);
    return;
  }
  state.modelStatus = "loading";
  state.settings = saveSettings({ ...state.settings, modelId: repoId });
  renderEnvironmentBadges();

  $("#btn-quick-load-model").disabled = true;
  $("#btn-quick-load-model").textContent = "加载模型中…";
  $("#btn-load-selected-model").disabled = true;
  $("#btn-load-selected-model").textContent = "加载中…";

  updateLoadProgress({
    label: "正在连接下载源并准备模型文件…",
    percent: 1,
    sub: `${repoId} (${state.settings.mirrorOrigin})`,
  });

  state.worker.postMessage({
    type: "load_model",
    repoId,
    mirrorOrigin: state.settings.mirrorOrigin,
    preferredVariant: state.settings.variant || "auto",
  });
}

function transcribePcmInWorker(pcm, language) {
  return new Promise((resolve, reject) => {
    const jobId = ++state.jobSeq;
    state.pendingJobs.set(jobId, { resolve, reject });
    const copy = pcm instanceof Float32Array ? pcm.slice(0) : new Float32Array(pcm);
    state.worker.postMessage(
      {
        type: "transcribe",
        jobId,
        pcm: copy,
        language,
      },
      [copy.buffer]
    );
  });
}

// ============================================================================
// UI Status & Settings Sync
// ============================================================================

function renderEnvironmentBadges() {
  const dot = $("#model-status-dot");
  const label = $("#model-status-label");
  const gpuChip = $("#inline-gpu-info");
  const cacheChip = $("#inline-cache-info");
  const warnBanner = $("#webgpu-warn-banner");

  dot.className = "status-dot";
  const shortModel = (state.loadedRepoId || state.settings.modelId).split("/").pop();

  if (!state.gpu.supported) {
    dot.classList.add("is-error");
    label.textContent = "无 WebGPU (可演示)";
    gpuChip.className = "gpu-chip is-bad";
    gpuChip.textContent = "✗ 未检测到 WebGPU（请使用 Chrome / Edge）";
    warnBanner.classList.remove("is-hidden");
  } else {
    warnBanner.classList.add("is-hidden");
    const desc = state.gpu.info?.description || state.gpu.info?.vendor || "WebGPU GPU";
    const f16Tag = state.gpu.shaderF16 ? "shader-f16 → q4f16" : "fp32 → q4";
    gpuChip.className = "gpu-chip is-ok";
    gpuChip.textContent = `✓ WebGPU 就绪 (${desc} · ${f16Tag})`;

    if (state.modelStatus === "ready") {
      dot.classList.add("is-ready");
      label.textContent = `WebGPU 就绪 · ${shortModel}`;
    } else if (state.modelStatus === "loading") {
      dot.classList.add("is-loading");
      label.textContent = `下载/加载中 · ${shortModel}`;
    } else if (state.modelStatus === "error") {
      dot.classList.add("is-error");
      label.textContent = "模型加载失败";
    } else {
      dot.classList.add("is-demo");
      label.textContent = "点击加载 WebGPU 模型";
    }
  }

  const cacheText =
    state.cacheStats.totalBytes > 0
      ? `本地已缓存 ${formatBytes(state.cacheStats.totalBytes)} (${state.cacheStats.fileCount} 文件)`
      : "本地缓存：尚未下载权重";
  cacheChip.textContent = cacheText;
  $("#settings-cache-note").textContent = cacheText;
}

function applyVisualSettings() {
  const s = state.settings;
  document.documentElement.setAttribute("data-theme", s.theme || "light");
  document.documentElement.style.setProperty("--subtitle-size", `${s.fontSize || 22}px`);
  document.body.classList.toggle("no-furigana", !s.furiganaEnabled);

  $("#toggle-furigana").classList.toggle("is-active", Boolean(s.furiganaEnabled));
  $("#toggle-translation").classList.toggle("is-active", Boolean(s.translationEnabled));
  $("#select-live-lang").value = s.language || "Japanese";
  $("#file-language").value = s.language || "Japanese";

  $("#quick-vad-slider").value = String(s.vadThreshold);
  $("#quick-val-vad").textContent = Number(s.vadThreshold).toFixed(3);
  $("#quick-silence-slider").value = String(s.silenceCommitSec);
  $("#quick-val-silence").textContent = `${s.silenceCommitSec}s`;
}

function updateSettings(patch) {
  state.settings = saveSettings({ ...state.settings, ...patch });
  applyVisualSettings();
  renderEnvironmentBadges();
}

function populateSelects() {
  const quickModel = $("#quick-model-select");
  quickModel.innerHTML = "";
  for (const m of MODEL_PRESETS) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.shortName} · ${m.downloadSize}`;
    quickModel.appendChild(opt);
  }
  quickModel.value = state.settings.modelId;

  for (const selId of ["#quick-mirror-select", "#set-mirror-origin"]) {
    const sel = $(selId);
    sel.innerHTML = "";
    for (const mir of MIRROR_PRESETS) {
      const opt = document.createElement("option");
      opt.value = mir.id;
      opt.textContent = mir.label;
      sel.appendChild(opt);
    }
    sel.value = state.settings.mirrorOrigin;
  }
}

async function refreshAudioDevices() {
  const select = $("#select-mic-device");
  const devices = await listAudioInputDevices();
  const prev = select.value;
  select.innerHTML = `<option value="">默认麦克风</option>`;
  for (const dev of devices) {
    const opt = document.createElement("option");
    opt.value = dev.deviceId;
    opt.textContent = dev.label;
    select.appendChild(opt);
  }
  if (prev && devices.some((d) => d.deviceId === prev)) {
    select.value = prev;
  }
}

function syncSourcePickerVisibility() {
  const mode = $("#select-audio-source").value;
  $("#select-mic-device").classList.toggle("is-hidden", mode !== "mic");
}

// ============================================================================
// Segment Card Renderer
// ============================================================================

function buildSegmentCard(seg, { sessionObj, seekAudioEl = null, onMutated = null }) {
  const card = document.createElement("article");
  card.className = `segment-card${seg.bookmarked ? " is-bookmarked" : ""}`;
  card.dataset.segmentId = seg.id;
  card.dataset.start = String(seg.start ?? 0);
  card.dataset.end = String(seg.end ?? 0);

  card.innerHTML = `
    <div class="segment-meta-row">
      <div class="segment-time-group">
        <span class="segment-time${seekAudioEl ? " is-clickable" : ""}" title="${seekAudioEl ? "点击跳转到此句音频" : "出现时间"}">${formatTime(seg.start)}</span>
        <span class="segment-index">#${seg.index || ""}</span>
      </div>
      <div class="segment-actions">
        <button type="button" class="seg-btn${seg.bookmarked ? " is-starred" : ""}" data-act="bookmark" title="收藏重点">${seg.bookmarked ? "★" : "☆"}</button>
        <button type="button" class="seg-btn" data-act="note" title="添加/编辑课堂笔记">笔记</button>
        <button type="button" class="seg-btn" data-act="translate" title="翻译本句">訳</button>
        <button type="button" class="seg-btn" data-act="edit" title="修正日语原文">编辑</button>
        <button type="button" class="seg-btn" data-act="copy" title="复制日语">复制</button>
      </div>
    </div>
    <div class="segment-jp">${renderJapaneseHtml(seg.text, seg.tokens)}</div>
    <div class="segment-translation${seg.translation ? "" : " is-hidden"}">${escapeHtml(seg.translation || "")}</div>
    <div class="segment-note${seg.note ? "" : " is-hidden"}">
      <span class="segment-note-tag">笔记</span>
      <span class="segment-note-body">${escapeHtml(seg.note || "")}</span>
    </div>
    <div class="inline-editor is-hidden"></div>
  `;

  if (seekAudioEl) {
    card.querySelector(".segment-time").addEventListener("click", () => {
      seekAudioEl.currentTime = Math.max(0, seg.start || 0);
      seekAudioEl.play().catch(() => {});
    });
  }

  card.querySelector(".segment-jp").addEventListener("click", (ev) => {
    const target = ev.target.closest(".jp-word");
    if (target && target.dataset.lookup) {
      openWordLookup(target.dataset.lookup);
    }
  });

  const persistCurrent = async () => {
    if (sessionObj) {
      await saveSessionToDb(sessionObj);
    }
    if (onMutated) onMutated(seg);
  };

  card.querySelector('[data-act="bookmark"]').addEventListener("click", async () => {
    seg.bookmarked = !seg.bookmarked;
    card.classList.toggle("is-bookmarked", seg.bookmarked);
    const btn = card.querySelector('[data-act="bookmark"]');
    btn.classList.toggle("is-starred", seg.bookmarked);
    btn.textContent = seg.bookmarked ? "★" : "☆";
    await persistCurrent();
  });

  card.querySelector('[data-act="copy"]').addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(seg.text);
      showToast("已复制日语字幕");
    } catch {
      showToast("复制失败", true);
    }
  });

  card.querySelector('[data-act="translate"]').addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    btn.textContent = "…";
    try {
      const translation = await translateSubtitleDirect(seg.text, {
        baseUrl: state.settings.translationBaseUrl,
        apiKey: state.settings.translationApiKey,
        model: state.settings.translationModel,
        targetLang: state.settings.translationTargetLang,
      });
      seg.translation = translation;
      const tEl = card.querySelector(".segment-translation");
      tEl.textContent = translation;
      tEl.classList.toggle("is-hidden", !translation);
      await persistCurrent();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "訳";
    }
  });

  card.querySelector('[data-act="note"]').addEventListener("click", () => {
    openInlineEditor(card, {
      placeholder: "记录语法要点、生词解释或老师强调的内容…",
      initialValue: seg.note || "",
      saveLabel: "保存笔记",
      onSave: async (val) => {
        seg.note = val.trim();
        const noteEl = card.querySelector(".segment-note");
        noteEl.querySelector(".segment-note-body").textContent = seg.note;
        noteEl.classList.toggle("is-hidden", !seg.note);
        await persistCurrent();
      },
    });
  });

  card.querySelector('[data-act="edit"]').addEventListener("click", () => {
    openInlineEditor(card, {
      placeholder: "修改日语原文（保存后自动刷新假名标注）",
      initialValue: seg.text || "",
      saveLabel: "更新原文",
      onSave: async (val) => {
        const cleaned = val.trim();
        if (!cleaned) return;
        seg.text = cleaned;
        seg.tokens = await tokenizeFuriganaAsync(cleaned);
        card.querySelector(".segment-jp").innerHTML = renderJapaneseHtml(seg.text, seg.tokens);
        await persistCurrent();
      },
    });
  });

  return card;
}

function openInlineEditor(card, { placeholder, initialValue, saveLabel, onSave }) {
  const host = card.querySelector(".inline-editor");
  if (!host.classList.contains("is-hidden")) {
    host.classList.add("is-hidden");
    host.innerHTML = "";
    return;
  }
  host.innerHTML = `
    <textarea rows="2" placeholder="${escapeHtml(placeholder)}"></textarea>
    <div class="inline-editor-actions">
      <button type="button" class="btn-secondary btn-sm" data-cancel>取消</button>
      <button type="button" class="btn-primary btn-sm" data-save>${escapeHtml(saveLabel)}</button>
    </div>
  `;
  const ta = host.querySelector("textarea");
  ta.value = initialValue;
  host.classList.remove("is-hidden");
  ta.focus();

  host.querySelector("[data-cancel]").addEventListener("click", () => {
    host.classList.add("is-hidden");
    host.innerHTML = "";
  });
  host.querySelector("[data-save]").addEventListener("click", async () => {
    try {
      await onSave(ta.value);
      host.classList.add("is-hidden");
      host.innerHTML = "";
    } catch (err) {
      showToast(err.message, true);
    }
  });
}

// ============================================================================
// Live Classroom Capture + VAD Utterance Queue
// ============================================================================

async function ensureLiveSession() {
  if (state.liveSession) return state.liveSession;
  const titleInput = $("#live-session-title").value.trim();
  const session = {
    id: uid(),
    title:
      titleInput && titleInput !== "日语课堂实时字幕" ? titleInput : defaultClassTitle("日语课堂"),
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    source: "live",
    model_id: state.loadedRepoId || state.settings.modelId,
    language: state.settings.language,
    duration: 0,
    segments: [],
  };
  $("#live-session-title").value = session.title;
  state.liveSession = await saveSessionToDb(session);
  state.liveSegments = state.liveSession.segments;
  return state.liveSession;
}

function resetVadBuffer() {
  state.vadSpeechActive = false;
  state.vadTrailingSilenceSec = 0;
  state.vadChunks = [];
  state.vadUtteranceSamples = 0;
}

function handleLivePcmChunk(pcm, rms) {
  const chunkDur = pcm.length / SAMPLE_RATE;
  const nowSec = state.vadTotalSamples / SAMPLE_RATE;
  state.vadTotalSamples += pcm.length;
  const endSec = state.vadTotalSamples / SAMPLE_RATE;

  const isSpeech = rms >= state.settings.vadThreshold;
  const preRollMax = Math.floor(0.4 * SAMPLE_RATE);

  if (!state.vadSpeechActive) {
    if (!isSpeech) {
      // Keep rolling 0.4s pre-roll so speech onset is never clipped
      const merged = new Float32Array(state.vadPreRoll.length + pcm.length);
      merged.set(state.vadPreRoll, 0);
      merged.set(pcm, state.vadPreRoll.length);
      state.vadPreRoll = merged.length > preRollMax ? merged.slice(merged.length - preRollMax) : merged;
      return;
    }

    // Speech onset!
    state.vadSpeechActive = true;
    state.vadUtteranceStartSec = Math.max(0, nowSec - state.vadPreRoll.length / SAMPLE_RATE);
    state.vadTrailingSilenceSec = 0;
    state.vadChunks = [];
    state.vadUtteranceSamples = 0;
    if (state.vadPreRoll.length > 0) {
      state.vadChunks.push(state.vadPreRoll);
      state.vadUtteranceSamples += state.vadPreRoll.length;
      state.vadPreRoll = new Float32Array(0);
    }
    state.vadChunks.push(pcm);
    state.vadUtteranceSamples += pcm.length;
    updateLiveDockListening();
    return;
  }

  state.vadChunks.push(pcm);
  state.vadUtteranceSamples += pcm.length;
  const utteranceDur = state.vadUtteranceSamples / SAMPLE_RATE;

  if (isSpeech) {
    state.vadTrailingSilenceSec = 0;
  } else {
    state.vadTrailingSilenceSec += chunkDur;
  }

  updateLiveDockListening();

  const hitPause = state.vadTrailingSilenceSec >= state.settings.silenceCommitSec && utteranceDur >= 0.55;
  const hitMax = utteranceDur >= state.settings.maxUtteranceSec;

  if (hitPause || hitMax) {
    enqueueCurrentUtterance(endSec);
  }
}

function updateLiveDockListening() {
  if (!state.isRecording || state.isDemoRunning) return;
  const dur = (state.vadUtteranceSamples / SAMPLE_RATE).toFixed(1);
  if (state.vadSpeechActive) {
    $("#live-dock-text").innerHTML = `<span class="dock-placeholder">正在收音讲话中 (${dur}s)… 停顿后自动识别</span><span class="dock-caret"></span>`;
  }
}

function enqueueCurrentUtterance(endSec) {
  if (!state.vadSpeechActive || state.vadChunks.length === 0) return;
  const pcm = concatFloat32(state.vadChunks);
  const start = state.vadUtteranceStartSec;
  const end = Math.max(endSec, start + pcm.length / SAMPLE_RATE);
  resetVadBuffer();

  // Skip ultra-short clicks (< 0.35s)
  if (pcm.length < SAMPLE_RATE * 0.35) return;

  state.inferenceQueue.push({
    pcm,
    start: +start.toFixed(2),
    end: +end.toFixed(2),
    language: state.settings.language,
  });
  updateQueuePill();
  drainInferenceQueue();
}

function updateQueuePill() {
  const pendingCount = state.inferenceQueue.length + (state.workerBusy ? 1 : 0);
  $("#dock-queue").textContent = pendingCount > 0 ? `推理中 ${pendingCount}` : "队列 0";
}

async function drainInferenceQueue() {
  if (state.workerBusy || state.inferenceQueue.length === 0) return;
  state.workerBusy = true;
  updateQueuePill();

  while (state.inferenceQueue.length > 0) {
    const job = state.inferenceQueue.shift();
    updateQueuePill();
    $("#dock-status-text").textContent = "本机 WebGPU 正在转写这一句…";
    try {
      const res = await transcribePcmInWorker(job.pcm, job.language);
      $("#dock-latency").textContent = `${res.latencyMs} ms · RTF ${res.rtf}`;
      if (res.text) {
        await appendFinalSegment({
          text: res.text,
          start: job.start,
          end: job.end,
          language: res.language || job.language,
        });
      }
    } catch (err) {
      showToast(`WebGPU 推理出错: ${err.message}`, true);
    }
  }

  state.workerBusy = false;
  updateQueuePill();
  if (state.isRecording && !state.isDemoRunning) {
    $("#dock-status-text").textContent = `实时监听中 · WebGPU (${state.loadedVariant || "q4f16"})`;
    if (!state.vadSpeechActive) {
      $("#live-dock-text").innerHTML = `<span class="dock-placeholder">等待下一句语音…</span>`;
    }
  }
}

async function appendFinalSegment({ text, start, end, language = "Japanese", translation = "" }) {
  const session = await ensureLiveSession();
  const tokens = tokenizeFuriganaSync(text);
  const seg = {
    id: uid(),
    index: state.liveSegments.length + 1,
    start,
    end,
    text,
    tokens,
    translation,
    language,
    bookmarked: false,
    note: "",
    created_at: new Date().toISOString(),
  };

  state.liveSegments.push(seg);
  session.segments = state.liveSegments;
  await saveSessionToDb(session);

  $("#live-empty-state").classList.add("is-hidden");
  const card = buildSegmentCard(seg, {
    sessionObj: session,
    onMutated: () => renderBookmarksDrawer(),
  });
  $("#live-segment-list").appendChild(card);

  // If Kuromoji dictionary finishes loading slightly later, refresh furigana cleanly
  tokenizeFuriganaAsync(text).then(async (betterTokens) => {
    if (betterTokens.some((t) => t.is_kanji) && !seg.tokens.some((t) => t.is_kanji)) {
      seg.tokens = betterTokens;
      card.querySelector(".segment-jp").innerHTML = renderJapaneseHtml(seg.text, seg.tokens);
      await saveSessionToDb(session);
      renderStageOverlay();
    }
  });

  // Optional async translation
  if (state.settings.translationEnabled && !seg.translation && state.settings.translationBaseUrl) {
    const contextLines = state.liveSegments.slice(-3, -1).map((s) => s.text);
    translateSubtitleDirect(seg.text, {
      baseUrl: state.settings.translationBaseUrl,
      apiKey: state.settings.translationApiKey,
      model: state.settings.translationModel,
      targetLang: state.settings.translationTargetLang,
      contextLines,
    })
      .then(async (zh) => {
        if (!zh) return;
        seg.translation = zh;
        const tEl = card.querySelector(".segment-translation");
        tEl.textContent = zh;
        tEl.classList.remove("is-hidden");
        await saveSessionToDb(session);
        renderStageOverlay();
      })
      .catch(() => {});
  }

  updateLiveSessionMeta();
  renderBookmarksDrawer();
  renderStageOverlay();
  scrollLiveToBottom();
  refreshArchiveList();
}

async function startLiveSubtitles() {
  if (state.isRecording) return;
  const sourceMode = $("#select-audio-source").value;
  const deviceId = $("#select-mic-device").value;

  // Demo mode runs immediately without downloading weights
  if (sourceMode === "demo") {
    await startDemoStream();
    return;
  }

  if (state.modelStatus !== "ready") {
    if (state.modelStatus === "loading") {
      showToast("模型正在下载/加载中，请稍候完成后再开始收音");
      return;
    }
    showToast("请先点击「加载模型到本机 GPU」下载缓存 Qwen3-ASR 权重（或选演示流体验）");
    startLoadingModel(state.settings.modelId);
    return;
  }

  try {
    await ensureLiveSession();
    state.vadTotalSamples = Math.floor((state.liveSession.duration || 0) * SAMPLE_RATE);
    state.vadPreRoll = new Float32Array(0);
    resetVadBuffer();

    state.audioCapture = new AudioCaptureManager({
      onPCM: (pcm, rms) => handleLivePcmChunk(pcm, rms),
      onLevel: (rms) => updateAudioMeter(rms),
      onEnded: () => {
        showToast("共享的标签页音频已结束");
        stopLiveSubtitles();
      },
    });
    await state.audioCapture.start({ mode: sourceMode, deviceId });
    refreshAudioDevices();

    state.isRecording = true;
    state.isDemoRunning = false;
    state.liveStartTs = Date.now();

    $("#btn-toggle-live").classList.add("is-recording");
    $("#btn-live-label").textContent = "停止收音";
    $("#dock-pulse").classList.add("is-live");
    $("#stage-pulse").classList.add("is-live");
    $("#dock-status-text").textContent = `实时监听中 · WebGPU (${state.loadedVariant || "q4f16"})`;
    $("#live-dock-text").innerHTML = `<span class="dock-placeholder">正在监听麦克风/音源，检测到讲话后会自动断句识别…</span>`;
    $("#btn-force-commit").classList.remove("is-hidden");
    $(".audio-meter").classList.add("is-active");

    clearInterval(state.timerInterval);
    state.timerInterval = setInterval(() => {
      $("#live-timer").textContent = formatTime((Date.now() - state.liveStartTs) / 1000);
    }, 500);
  } catch (err) {
    showToast(err.message || "无法启动收音", true);
    await stopLiveSubtitles();
  }
}

async function startDemoStream() {
  await ensureLiveSession();
  state.isRecording = true;
  state.isDemoRunning = true;
  state.liveStartTs = Date.now();

  $("#btn-toggle-live").classList.add("is-recording");
  $("#btn-live-label").textContent = "停止演示";
  $("#dock-pulse").classList.add("is-live");
  $("#stage-pulse").classList.add("is-live");
  $("#dock-status-text").textContent = "日语课堂模拟演示运行中（免下载体验假名/笔记/大字模式）";
  $(".audio-meter").classList.add("is-active");

  clearInterval(state.timerInterval);
  state.timerInterval = setInterval(() => {
    $("#live-timer").textContent = formatTime((Date.now() - state.liveStartTs) / 1000);
    updateAudioMeter(0.02 + Math.random() * 0.045);
  }, 450);

  let charCursor = 0;
  clearInterval(state.demoInterval);
  state.demoInterval = setInterval(async () => {
    const item = DEMO_SENTENCES[state.demoIndex % DEMO_SENTENCES.length];
    charCursor += 6;
    if (charCursor < item.jp.length) {
      const partial = item.jp.slice(0, charCursor);
      const tokens = tokenizeFuriganaSync(partial);
      $("#live-dock-text").innerHTML = `${renderJapaneseHtml(partial, tokens)}<span class="dock-caret"></span>`;
      $("#dock-latency").textContent = "演示模式";
      renderStageOverlay(partial, tokens);
      return;
    }

    charCursor = 0;
    const idx = state.demoIndex++;
    const start = idx * 4.5;
    await appendFinalSegment({
      text: item.jp,
      start,
      end: start + 4.0,
      language: "Japanese",
      translation: item.zh,
    });
    $("#live-dock-text").innerHTML = `<span class="dock-placeholder">等待下一句…</span>`;
  }, 500);
}

async function stopLiveSubtitles() {
  if (state.isRecording && !state.isDemoRunning && state.vadSpeechActive) {
    enqueueCurrentUtterance(state.vadTotalSamples / SAMPLE_RATE);
  }

  state.isRecording = false;
  state.isDemoRunning = false;
  clearInterval(state.timerInterval);
  clearInterval(state.demoInterval);
  state.timerInterval = null;
  state.demoInterval = null;

  if (state.audioCapture) {
    await state.audioCapture.stop();
    state.audioCapture = null;
  }

  $("#btn-toggle-live").classList.remove("is-recording");
  $("#btn-live-label").textContent = "开始上课字幕";
  $("#dock-pulse").classList.remove("is-live");
  $("#stage-pulse").classList.remove("is-live");
  $("#dock-status-text").textContent = "已暂停收音 · 点击继续";
  $("#btn-force-commit").classList.add("is-hidden");
  $(".audio-meter").classList.remove("is-active");
  updateAudioMeter(0);
}

function updateAudioMeter(rms) {
  const bars = $$("#meter-bars span");
  const norm = Math.min(1, Math.max(0, rms * 14));
  bars.forEach((bar, i) => {
    const threshold = (i + 1) / bars.length;
    const h = norm >= threshold * 0.45 ? 5 + Math.round(norm * (10 + (i % 3) * 2)) : 4;
    bar.style.height = `${Math.min(16, h)}px`;
  });
}

function updateLiveSessionMeta() {
  const count = state.liveSegments.length;
  const bmCount = state.liveSegments.filter((s) => s.bookmarked || s.note).length;
  $("#live-session-meta").textContent = state.liveSession
    ? `已存入本机浏览器 · ${count} 句字幕${bmCount ? ` · ★${bmCount}` : ""}`
    : "本地浏览器保存 · 零上传";
}

function renderLiveTranscriptAll() {
  const list = $("#live-segment-list");
  list.innerHTML = "";
  const hasItems = state.liveSegments.length > 0;
  $("#live-empty-state").classList.toggle("is-hidden", hasItems);
  for (const seg of state.liveSegments) {
    list.appendChild(
      buildSegmentCard(seg, {
        sessionObj: state.liveSession,
        onMutated: () => renderBookmarksDrawer(),
      })
    );
  }
  renderBookmarksDrawer();
  renderStageOverlay();
  if (hasItems) scrollLiveToBottom();
}

function scrollLiveToBottom() {
  const scroller = $("#live-transcript-scroll");
  scroller.scrollTop = scroller.scrollHeight;
}

function renderBookmarksDrawer() {
  const listEl = $("#bookmarks-list");
  const items = state.liveSegments.filter((s) => s.bookmarked || s.note);
  $("#bookmark-count").textContent = String(items.length);

  if (items.length === 0) {
    listEl.innerHTML = `<p class="panel-empty">点击任意字幕卡片右上角的 ☆ 收藏重点句子，或添加课堂笔记，复习时可一键导出 Markdown。</p>`;
    return;
  }

  listEl.innerHTML = "";
  for (const seg of items) {
    const div = document.createElement("div");
    div.className = "bookmark-item";
    div.innerHTML = `
      <div class="bookmark-item-time">${seg.bookmarked ? "★ " : ""}${formatTime(seg.start)}</div>
      <div class="bookmark-item-text">${escapeHtml(seg.text)}</div>
      ${seg.note ? `<div class="bookmark-item-note">笔记：${escapeHtml(seg.note)}</div>` : ""}
    `;
    div.addEventListener("click", () => {
      const card = $(`#live-segment-list [data-segment-id="${seg.id}"]`);
      if (card) {
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.classList.add("is-playing");
        setTimeout(() => card.classList.remove("is-playing"), 1200);
      }
    });
    listEl.appendChild(div);
  }
}

async function openWordLookup(word) {
  const cleaned = String(word || "").trim();
  if (!cleaned) return;
  $("#live-layout").classList.remove("drawer-collapsed");
  $("#btn-toggle-drawer").classList.add("is-active");
  switchDrawerTab("lookup");
  $("#input-lookup").value = cleaned;

  const tokens = await tokenizeFuriganaAsync(cleaned);
  const reading = await toPlainReadingAsync(cleaned);
  const box = $("#lookup-result");
  box.classList.remove("is-hidden");
  $("#lookup-word").innerHTML = renderJapaneseHtml(cleaned, tokens);
  $("#lookup-reading").textContent = `平假名读音：${reading || cleaned}`;
  const q = encodeURIComponent(cleaned);
  $("#lookup-links").innerHTML = `
    <a class="lookup-ext-link" href="https://jisho.org/search/${q}" target="_blank" rel="noopener">Jisho 词典 ↗</a>
    <a class="lookup-ext-link" href="https://www.weblio.jp/content/${q}" target="_blank" rel="noopener">Weblio 日日 ↗</a>
    <a class="lookup-ext-link" href="https://dict.hjenglish.com/jp/jc/${q}" target="_blank" rel="noopener">沪江小D ↗</a>
    <a class="lookup-ext-link" href="https://translate.google.com/?sl=ja&tl=zh-CN&text=${q}&op=translate" target="_blank" rel="noopener">Google 翻译 ↗</a>
  `;
}

// ============================================================================
// Stage Fullscreen Overlay
// ============================================================================

function renderStageOverlay(partialText = null, partialTokens = null) {
  const overlay = $("#stage-overlay");
  if (overlay.classList.contains("is-hidden")) return;

  const recent = state.liveSegments.slice(-3);
  $("#stage-history").innerHTML = recent
    .map(
      (seg) => `
      <div class="stage-history-line">
        <div>${renderJapaneseHtml(seg.text, seg.tokens)}</div>
        ${seg.translation ? `<div class="stage-trans">${escapeHtml(seg.translation)}</div>` : ""}
      </div>
    `
    )
    .join("");

  const currentEl = $("#stage-current");
  if (partialText) {
    currentEl.innerHTML = `${renderJapaneseHtml(partialText, partialTokens)}<span class="dock-caret"></span>`;
  } else if (recent.length > 0) {
    const last = recent[recent.length - 1];
    currentEl.innerHTML = renderJapaneseHtml(last.text, last.tokens);
  } else {
    currentEl.textContent = "等待语音输入…";
  }
}

// ============================================================================
// In-Browser Recorded Audio/Video File Transcription
// ============================================================================

function handleSelectedFile(file) {
  if (!file) return;
  state.selectedFile = file;
  const mb = (file.size / (1024 * 1024)).toFixed(1);
  $("#dropzone-title").textContent = `已选择：${file.name} (${mb} MB)`;
  $("#dropzone-hint").textContent = "点击下方「开始浏览器本地转写」直接在 WebGPU 中识别";
  $("#btn-start-file-transcribe").disabled = false;
  if (!$("#file-title").value.trim()) {
    $("#file-title").value = file.name.replace(/\.[^.]+$/, "");
  }
}

async function runFileTranscription() {
  if (!state.selectedFile) return;
  if (state.modelStatus !== "ready") {
    showToast("请先回到「实时上课」页面加载 WebGPU 模型权重，再转写录音文件", true);
    switchView("live");
    return;
  }

  const btn = $("#btn-start-file-transcribe");
  const prog = $("#file-progress-text");
  btn.disabled = true;
  btn.textContent = "本地解码与转写中…";
  prog.textContent = "正在浏览器内解码音轨并重采样到 16kHz…";

  try {
    const { pcm, duration } = await decodeAudioFileTo16k(state.selectedFile);
    const chunks = splitAudioAtPauses(pcm, { targetSec: 16, minSec: 8, maxSec: 22 });
    const language = $("#file-language").value;
    const title = $("#file-title").value.trim() || state.selectedFile.name.replace(/\.[^.]+$/, "");

    const session = {
      id: uid(),
      title,
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      source: "file",
      model_id: state.loadedRepoId || state.settings.modelId,
      language,
      duration,
      segments: [],
    };

    if (state.fileAudioUrl) URL.revokeObjectURL(state.fileAudioUrl);
    state.fileAudioUrl = URL.createObjectURL(state.selectedFile);
    state.fileSession = session;

    $("#file-result-panel").classList.remove("is-hidden");
    $("#file-result-title").textContent = title;
    $("#file-audio-bar").classList.remove("is-hidden");
    const player = $("#file-audio-player");
    player.src = state.fileAudioUrl;
    attachAudioSync(player, "#file-segment-list");
    $("#file-segment-list").innerHTML = "";

    const tStart = performance.now();
    for (let i = 0; i < chunks.length; i++) {
      const ch = chunks[i];
      prog.textContent = `WebGPU 转写中：第 ${i + 1} / ${chunks.length} 段 (${formatTime(ch.start)} ~ ${formatTime(ch.end)})…`;
      const res = await transcribePcmInWorker(ch.pcm, language);
      if (res.text) {
        const tokens = await tokenizeFuriganaAsync(res.text);
        const seg = {
          id: uid(),
          index: session.segments.length + 1,
          start: +ch.start.toFixed(2),
          end: +ch.end.toFixed(2),
          text: res.text,
          tokens,
          translation: "",
          language: res.language || language,
          bookmarked: false,
          note: "",
          created_at: new Date().toISOString(),
        };
        session.segments.push(seg);
        $("#file-segment-list").appendChild(
          buildSegmentCard(seg, { sessionObj: session, seekAudioEl: player })
        );
      }
    }

    await saveSessionToDb(session);
    const totalSec = ((performance.now() - tStart) / 1000).toFixed(1);
    prog.textContent = `转写完成！共 ${session.segments.length} 段，耗时 ${totalSec}s`;
    $("#file-result-meta").textContent = `${session.segments.length} 段字幕 · 总时长 ${formatTime(duration)} · 模型 ${session.model_id.split("/").pop()}`;
    await refreshArchiveList();
    showToast("录播文件转写完成并已自动保存到本地浏览器");
  } catch (err) {
    prog.textContent = "";
    showToast(`转写失败: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "开始浏览器本地转写";
  }
}

function attachAudioSync(audioEl, listSelector) {
  audioEl.ontimeupdate = () => {
    const t = audioEl.currentTime;
    for (const card of $$(`${listSelector} .segment-card`)) {
      const start = parseFloat(card.dataset.start || "0");
      const end = parseFloat(card.dataset.end || "0");
      card.classList.toggle("is-playing", t >= start && t <= Math.max(end, start + 0.5));
    }
  };
}

// ============================================================================
// Archive View (IndexedDB)
// ============================================================================

async function refreshArchiveList(query = "") {
  const items = await listSessionsFromDb(query);
  state.archiveList = items;
  $("#archive-count").textContent = String(items.length);
  renderArchiveSidebar();
}

function renderArchiveSidebar() {
  const list = $("#archive-list");
  list.innerHTML = "";
  if (state.archiveList.length === 0) {
    list.innerHTML = `<p class="panel-empty">还没有保存的课堂记录。</p>`;
    return;
  }

  for (const item of state.archiveList) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `archive-item${state.archiveSession?.id === item.id ? " is-selected" : ""}`;
    const dateStr = (item.updated_at || "").slice(0, 16).replace("T", " ");
    const segCount = (item.segments || []).length;
    const bmCount = (item.segments || []).filter((s) => s.bookmarked).length;
    const preview = (item.segments || []).slice(0, 2).map((s) => s.text).join(" ").slice(0, 80);

    btn.innerHTML = `
      <div class="archive-item-head">
        <span class="archive-item-title">${escapeHtml(item.title)}</span>
        <span class="source-pill">${item.source === "file" ? "录播" : "实时"}</span>
      </div>
      <div class="archive-item-meta">${dateStr} · ${segCount} 句${bmCount ? ` · ★${bmCount}` : ""}</div>
      <div class="archive-item-preview">${escapeHtml(preview || "暂无字幕内容")}</div>
    `;
    btn.addEventListener("click", () => openArchiveSession(item.id));
    list.appendChild(btn);
  }
}

async function openArchiveSession(sessionId) {
  const session = await getSessionFromDb(sessionId);
  if (!session) return;
  state.archiveSession = session;
  renderArchiveSidebar();

  $("#archive-empty").classList.add("is-hidden");
  $("#archive-viewer").classList.remove("is-hidden");
  $("#archive-detail-title").value = session.title;
  $("#archive-detail-meta").textContent = `${(session.created_at || "").slice(0, 16).replace("T", " ")} · ${(session.segments || []).length} 句 · ${String(session.model_id || "").split("/").pop()}`;

  const list = $("#archive-segment-list");
  list.innerHTML = "";
  for (const seg of session.segments || []) {
    list.appendChild(
      buildSegmentCard(seg, {
        sessionObj: session,
        onMutated: () => refreshArchiveList($("#archive-search").value),
      })
    );
  }
}

// ============================================================================
// Settings Modal
// ============================================================================

function populateSettingsModal() {
  const s = state.settings;
  state.selectedModelInModal = s.modelId;

  const grid = $("#settings-model-grid");
  grid.innerHTML = "";
  for (const m of MODEL_PRESETS) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `model-card${m.id === state.selectedModelInModal ? " is-selected" : ""}`;
    card.innerHTML = `
      <div class="model-card-top">
        <span class="model-card-name">${escapeHtml(m.shortName)}</span>
        <span class="model-card-badge">${escapeHtml(m.badge)}</span>
      </div>
      <div class="model-card-specs">${escapeHtml(m.downloadSize)} · ${escapeHtml(m.memoryReq)}</div>
      <div class="model-card-desc">${escapeHtml(m.desc)}</div>
    `;
    card.addEventListener("click", () => {
      state.selectedModelInModal = m.id;
      $$("#settings-model-grid .model-card").forEach((el) => el.classList.remove("is-selected"));
      card.classList.add("is-selected");
    });
    grid.appendChild(card);
  }

  $("#set-mirror-origin").value = s.mirrorOrigin;
  $("#set-variant").value = s.variant || "auto";

  $("#set-silence-commit").value = String(s.silenceCommitSec);
  $("#val-silence-commit").textContent = `${s.silenceCommitSec}s`;

  $("#set-vad-threshold").value = String(s.vadThreshold);
  $("#val-vad-threshold").textContent = Number(s.vadThreshold).toFixed(3);

  $("#set-max-utterance").value = String(s.maxUtteranceSec);
  $("#val-max-utterance").textContent = `${s.maxUtteranceSec}s`;

  $("#set-translation-enabled").checked = Boolean(s.translationEnabled);
  $("#set-trans-url").value = s.translationBaseUrl || "";
  $("#set-trans-model").value = s.translationModel || "";
  $("#set-trans-key").value = s.translationApiKey || "";
  $("#set-trans-target").value = s.translationTargetLang || "简体中文";
}

function openSettingsModal() {
  populateSettingsModal();
  $("#settings-modal").classList.remove("is-hidden");
}

function closeSettingsModal() {
  $("#settings-modal").classList.add("is-hidden");
}

// ============================================================================
// Navigation & Event Wiring
// ============================================================================

function switchView(viewName) {
  state.view = viewName;
  $$(".mode-tab").forEach((btn) => btn.classList.toggle("is-active", btn.dataset.view === viewName));
  $$(".workspace").forEach((sec) => sec.classList.toggle("is-active", sec.id === `view-${viewName}`));
  if (viewName === "archive") refreshArchiveList($("#archive-search").value);
}

function switchDrawerTab(name) {
  $$(".drawer-tab").forEach((btn) => btn.classList.toggle("is-active", btn.dataset.drawer === name));
  $$(".drawer-panel").forEach((p) => p.classList.toggle("is-active", p.id === `drawer-${name}`));
}

function bindEvents() {
  $$(".mode-tab").forEach((btn) => btn.addEventListener("click", () => switchView(btn.dataset.view)));

  $("#btn-theme").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    updateSettings({ theme: next });
  });

  $("#btn-settings").addEventListener("click", openSettingsModal);
  $("#btn-model-status").addEventListener("click", openSettingsModal);
  $("#btn-close-settings").addEventListener("click", closeSettingsModal);
  $("#btn-cancel-settings").addEventListener("click", closeSettingsModal);
  $("#settings-modal").addEventListener("click", (ev) => {
    if (ev.target === $("#settings-modal")) closeSettingsModal();
  });

  // Inline quick loader card
  $("#quick-model-select").addEventListener("change", (ev) => {
    updateSettings({ modelId: ev.target.value });
  });
  $("#quick-mirror-select").addEventListener("change", (ev) => {
    updateSettings({ mirrorOrigin: ev.target.value });
  });
  $("#btn-quick-load-model").addEventListener("click", () => {
    if (state.modelStatus === "ready") {
      startLiveSubtitles();
    } else {
      startLoadingModel($("#quick-model-select").value);
    }
  });
  $("#btn-try-demo").addEventListener("click", () => {
    $("#select-audio-source").value = "demo";
    syncSourcePickerVisibility();
    startLiveSubtitles();
  });

  // Live capture controls
  $("#btn-toggle-live").addEventListener("click", () => {
    if (state.isRecording) stopLiveSubtitles();
    else startLiveSubtitles();
  });
  $("#select-audio-source").addEventListener("change", syncSourcePickerVisibility);
  $("#select-live-lang").addEventListener("change", (ev) => updateSettings({ language: ev.target.value }));

  $("#toggle-furigana").addEventListener("click", () => {
    updateSettings({ furiganaEnabled: !state.settings.furiganaEnabled });
  });
  $("#toggle-translation").addEventListener("click", () => {
    const next = !state.settings.translationEnabled;
    updateSettings({ translationEnabled: next });
    showToast(next ? "已开启自动中文翻译" : "已关闭自动中文翻译");
  });

  $("#btn-font-dec").addEventListener("click", () => {
    updateSettings({ fontSize: Math.max(15, (state.settings.fontSize || 22) - 2) });
  });
  $("#btn-font-inc").addEventListener("click", () => {
    updateSettings({ fontSize: Math.min(40, (state.settings.fontSize || 22) + 2) });
  });

  $("#btn-force-commit").addEventListener("click", () => {
    enqueueCurrentUtterance(state.vadTotalSamples / SAMPLE_RATE);
  });

  // Live export dropdown
  $("#btn-live-export").addEventListener("click", (ev) => {
    ev.stopPropagation();
    $("#live-export-menu").classList.toggle("is-hidden");
  });
  document.addEventListener("click", () => $("#live-export-menu").classList.add("is-hidden"));
  $$("#live-export-menu button").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.liveSession || state.liveSegments.length === 0) {
        showToast("当前还没有可导出的字幕", true);
        return;
      }
      downloadSessionExport(state.liveSession, btn.dataset.fmt);
    });
  });

  // Drawer & lookup & quick VAD sliders
  $("#btn-toggle-drawer").addEventListener("click", () => {
    const collapsed = $("#live-layout").classList.toggle("drawer-collapsed");
    $("#btn-toggle-drawer").classList.toggle("is-active", !collapsed);
  });
  $$(".drawer-tab").forEach((btn) => btn.addEventListener("click", () => switchDrawerTab(btn.dataset.drawer)));

  $("#btn-run-lookup").addEventListener("click", () => openWordLookup($("#input-lookup").value));
  $("#input-lookup").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") openWordLookup($("#input-lookup").value);
  });

  $("#quick-vad-slider").addEventListener("input", (ev) => {
    const val = parseFloat(ev.target.value);
    $("#quick-val-vad").textContent = val.toFixed(3);
    updateSettings({ vadThreshold: val });
  });
  $("#quick-silence-slider").addEventListener("input", (ev) => {
    const val = parseFloat(ev.target.value);
    $("#quick-val-silence").textContent = `${val}s`;
    updateSettings({ silenceCommitSec: val });
  });

  // Session title rename & new live session
  $("#live-session-title").addEventListener("change", async (ev) => {
    const title = ev.target.value.trim();
    if (!title || !state.liveSession) return;
    state.liveSession.title = title;
    await saveSessionToDb(state.liveSession);
    refreshArchiveList();
    showToast("课堂标题已更新");
  });

  $("#btn-new-live-session").addEventListener("click", async () => {
    if (state.isRecording) await stopLiveSubtitles();
    state.liveSession = null;
    state.liveSegments = [];
    $("#live-session-title").value = "日语课堂实时字幕";
    $("#live-timer").textContent = "00:00";
    renderLiveTranscriptAll();
    updateLiveSessionMeta();
    showToast("已开启新的空白课堂");
  });

  $("#btn-scroll-bottom").addEventListener("click", scrollLiveToBottom);

  // Stage mode
  $("#btn-stage-mode").addEventListener("click", () => {
    $("#stage-overlay").classList.remove("is-hidden");
    renderStageOverlay();
  });
  $("#stage-close-btn").addEventListener("click", () => $("#stage-overlay").classList.add("is-hidden"));
  $("#stage-furigana-btn").addEventListener("click", () => {
    updateSettings({ furiganaEnabled: !state.settings.furiganaEnabled });
  });
  $("#stage-font-dec").addEventListener("click", () => {
    state.stageFontSize = Math.max(24, state.stageFontSize - 4);
    document.documentElement.style.setProperty("--stage-size", `${state.stageFontSize}px`);
  });
  $("#stage-font-inc").addEventListener("click", () => {
    state.stageFontSize = Math.min(64, state.stageFontSize + 4);
    document.documentElement.style.setProperty("--stage-size", `${state.stageFontSize}px`);
  });

  // File dropzone & export
  const dropzone = $("#file-dropzone");
  const fileInput = $("#file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
  dropzone.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dropzone.classList.remove("is-dragover");
    if (ev.dataTransfer?.files?.[0]) handleSelectedFile(ev.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", (ev) => {
    if (ev.target.files?.[0]) handleSelectedFile(ev.target.files[0]);
  });
  $("#btn-start-file-transcribe").addEventListener("click", runFileTranscription);
  $$("[data-file-export]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.fileSession) downloadSessionExport(state.fileSession, btn.dataset.fileExport);
    });
  });

  // Archive
  let searchTimer = null;
  $("#archive-search").addEventListener("input", (ev) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => refreshArchiveList(ev.target.value), 180);
  });
  $("#archive-detail-title").addEventListener("change", async (ev) => {
    const title = ev.target.value.trim();
    if (!title || !state.archiveSession) return;
    state.archiveSession.title = title;
    await saveSessionToDb(state.archiveSession);
    refreshArchiveList($("#archive-search").value);
    showToast("标题已保存");
  });
  $("#btn-archive-continue").addEventListener("click", () => {
    if (!state.archiveSession) return;
    state.liveSession = state.archiveSession;
    state.liveSegments = [...(state.archiveSession.segments || [])];
    $("#live-session-title").value = state.archiveSession.title;
    renderLiveTranscriptAll();
    updateLiveSessionMeta();
    switchView("live");
    showToast("已载入该课堂记录，可继续实时追加字幕");
  });
  $$("[data-archive-export]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.archiveSession) downloadSessionExport(state.archiveSession, btn.dataset.archiveExport);
    });
  });
  $("#btn-archive-delete").addEventListener("click", async () => {
    if (!state.archiveSession) return;
    if (!confirm(`确定删除「${state.archiveSession.title}」吗？此操作无法撤销。`)) return;
    await deleteSessionFromDb(state.archiveSession.id);
    state.archiveSession = null;
    $("#archive-viewer").classList.add("is-hidden");
    $("#archive-empty").classList.remove("is-hidden");
    await refreshArchiveList($("#archive-search").value);
    showToast("已删除课堂记录");
  });

  // Settings modal controls
  $("#set-silence-commit").addEventListener("input", (e) => ($("#val-silence-commit").textContent = `${e.target.value}s`));
  $("#set-vad-threshold").addEventListener("input", (e) => ($("#val-vad-threshold").textContent = Number(e.target.value).toFixed(3)));
  $("#set-max-utterance").addEventListener("input", (e) => ($("#val-max-utterance").textContent = `${e.target.value}s`));

  const transPresets = {
    deepseek: { url: "https://api.deepseek.com/v1", model: "deepseek-chat" },
    qwen: { url: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen-plus" },
    ollama: { url: "http://localhost:11434/v1", model: "qwen2.5:7b" },
  };
  $$("[data-trans-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = transPresets[btn.dataset.transPreset];
      if (!p) return;
      $("#set-trans-url").value = p.url;
      $("#set-trans-model").value = p.model;
      $("#set-translation-enabled").checked = true;
    });
  });

  $("#btn-test-translation").addEventListener("click", async () => {
    const note = $("#trans-test-status");
    note.textContent = "正在测试翻译连接…";
    try {
      const zh = await translateSubtitleDirect("今日の日本語の授業を始めましょう。", {
        baseUrl: $("#set-trans-url").value.trim(),
        apiKey: $("#set-trans-key").value.trim(),
        model: $("#set-trans-model").value.trim(),
        targetLang: $("#set-trans-target").value.trim() || "简体中文",
      });
      note.textContent = `连接成功！译文：${zh}`;
    } catch (err) {
      note.textContent = err.message;
    }
  });

  $("#btn-clear-cache").addEventListener("click", () => {
    if (!confirm("确定清空浏览器本地缓存的 Qwen3-ASR 权重文件吗？下次使用需要重新下载。")) return;
    state.worker.postMessage({ type: "clear_cache" });
  });

  $("#btn-load-selected-model").addEventListener("click", () => {
    updateSettings({
      modelId: state.selectedModelInModal,
      mirrorOrigin: $("#set-mirror-origin").value,
      variant: $("#set-variant").value,
    });
    $("#quick-model-select").value = state.settings.modelId;
    $("#quick-mirror-select").value = state.settings.mirrorOrigin;
    closeSettingsModal();
    startLoadingModel(state.settings.modelId);
  });

  $("#btn-save-settings").addEventListener("click", () => {
    updateSettings({
      modelId: state.selectedModelInModal || state.settings.modelId,
      mirrorOrigin: $("#set-mirror-origin").value,
      variant: $("#set-variant").value,
      silenceCommitSec: parseFloat($("#set-silence-commit").value),
      vadThreshold: parseFloat($("#set-vad-threshold").value),
      maxUtteranceSec: parseFloat($("#set-max-utterance").value),
      translationEnabled: $("#set-translation-enabled").checked,
      translationBaseUrl: $("#set-trans-url").value.trim(),
      translationModel: $("#set-trans-model").value.trim(),
      translationApiKey: $("#set-trans-key").value.trim(),
      translationTargetLang: $("#set-trans-target").value.trim() || "简体中文",
    });
    $("#quick-model-select").value = state.settings.modelId;
    $("#quick-mirror-select").value = state.settings.mirrorOrigin;
    closeSettingsModal();
    showToast("设置已保存");
  });

  $("#btn-cancel-load").addEventListener("click", () => {
    if (state.modelStatus === "loading") {
      state.worker?.postMessage({ type: "cancel_load" });
    } else {
      $("#global-load-bar").classList.add("is-hidden");
    }
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      $("#stage-overlay").classList.add("is-hidden");
      closeSettingsModal();
      return;
    }
    const tag = (ev.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (ev.key === "f" || ev.key === "F") {
      updateSettings({ furiganaEnabled: !state.settings.furiganaEnabled });
    }
  });
}

async function bootstrap() {
  populateSelects();
  applyVisualSettings();
  bindEvents();
  // Detect WebGPU immediately on the main thread so status resolves in <50ms
  await detectGpuMainThread();
  initWorker();
  await refreshAudioDevices();
  await refreshArchiveList();
}

bootstrap();
