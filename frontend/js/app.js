/**
 * KotoSub · ことば字幕 — Main Frontend Application Controller
 * Connects to local FastAPI + MLX Qwen3-ASR-1.7B backend via REST & WebSocket.
 */

import { AudioCaptureManager, listAudioInputDevices } from "./audio.js";

const state = {
  view: "live",
  status: null,
  settings: null,
  modelPresets: [],
  hotwordPresets: [],

  // Live classroom state
  isRecording: false,
  liveSession: null,
  liveSegments: [],
  livePartial: null,
  liveStartTs: 0,
  timerInterval: null,
  demoInterval: null,
  ws: null,
  audioCapture: null,
  selectedModelInModal: "Qwen/Qwen3-ASR-1.7B",
  stageFontSize: 40,

  // File transcription state
  selectedFile: null,
  fileSession: null,

  // Archive state
  archiveList: [],
  archiveSession: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

// ============================================================================
// Utilities
// ============================================================================

function formatTime(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) {
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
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
  }, 3000);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `请求失败 (${resp.status})`);
  }
  return data;
}

/**
 * Render Japanese Ruby tokens as clean clickable HTML with <ruby><rt> furigana.
 */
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

function triggerSessionExport(sessionId, fmt) {
  if (!sessionId) {
    showToast("当前还没有可导出的课堂字幕", true);
    return;
  }
  const url = `/api/sessions/${encodeURIComponent(sessionId)}/export?fmt=${encodeURIComponent(fmt)}`;
  const a = document.createElement("a");
  a.href = url;
  a.download = "";
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// ============================================================================
// Bootstrap & Status Sync
// ============================================================================

async function bootstrap() {
  try {
    const data = await apiJson("/api/status");
    state.status = data.engine;
    state.settings = data.settings;
    state.modelPresets = data.model_presets || [];
    state.hotwordPresets = data.hotword_presets || [];
    state.selectedModelInModal = state.settings.model_id;

    applyVisualSettings();
    renderStatusIndicators();
    renderHotwordPresets();
    populateModelSelects();
    populateSettingsForm();
    await refreshAudioDevices();
    await refreshArchiveList();
  } catch (err) {
    showToast(`无法连接本地服务: ${err.message}`, true);
  }
}

function applyVisualSettings() {
  if (!state.settings) return;
  document.documentElement.setAttribute("data-theme", state.settings.theme || "light");
  document.documentElement.style.setProperty("--subtitle-size", `${state.settings.font_size || 22}px`);
  document.body.classList.toggle("no-furigana", !state.settings.furigana_enabled);

  $("#toggle-furigana").classList.toggle("is-active", Boolean(state.settings.furigana_enabled));
  $("#toggle-translation").classList.toggle("is-active", Boolean(state.settings.translation_enabled));
  $("#select-live-lang").value = state.settings.language || "Japanese";
  $("#input-hotwords").value = state.settings.hotwords || "";
  $("#file-language").value = state.settings.language || "Japanese";
  $("#file-context").value = state.settings.hotwords || "";
}

function renderStatusIndicators() {
  const eng = state.status;
  if (!eng) return;

  const dot = $("#model-status-dot");
  const label = $("#model-status-label");
  const banner = $("#runtime-banner");
  const bannerTag = $("#banner-tag");
  const bannerText = $("#banner-text");

  dot.className = "status-dot";
  const shortModel = (eng.loaded_model_id || eng.target_model_id || "Qwen3-ASR-1.7B").split("/").pop();

  if (eng.demo_active) {
    dot.classList.add("is-demo");
    label.textContent = `演示模式 · ${shortModel}`;
    banner.classList.remove("is-hidden");
    if (!eng.capabilities?.mlx_qwen3_asr_installed) {
      bannerTag.textContent = "演示模式";
      bannerText.textContent =
        "当前环境未安装 mlx-qwen3-asr（非 Apple Silicon 或未安装依赖），可直接使用「日语课堂演示流」体验全部功能；在 M3 MacBook 运行 ./start.sh 将自动启用 Metal GPU 推理。";
      // Default to demo audio source when MLX isn't available so one click works immediately
      if ($("#select-audio-source").value === "mic") {
        $("#select-audio-source").value = "demo";
        syncSourcePickerVisibility();
      }
    } else {
      bannerTag.textContent = "已开启模拟模式";
      bannerText.textContent = "你正在使用模拟课堂演示模式，可在右上角「设置」中关闭以切换回真实 M3 Metal GPU 识别。";
    }
  } else if (eng.status === "loading") {
    dot.classList.add("is-loading");
    label.textContent = `加载中 · ${shortModel}`;
    banner.classList.add("is-hidden");
  } else if (eng.status === "ready") {
    dot.classList.add("is-ready");
    label.textContent = `MLX 就绪 · ${shortModel}`;
    banner.classList.add("is-hidden");
  } else if (eng.status === "error") {
    dot.classList.add("is-error");
    label.textContent = "引擎异常";
    banner.classList.remove("is-hidden");
    bannerTag.textContent = "加载失败";
    bannerText.textContent = eng.error || "请检查模型名称或网络连接";
  } else {
    dot.classList.add("is-ready");
    label.textContent = `待机 · ${shortModel}`;
    banner.classList.add("is-hidden");
  }
}

async function persistSettingsPatch(patch) {
  if (!state.settings) return;
  const merged = { ...state.settings, ...patch };
  try {
    const res = await apiJson("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(merged),
    });
    state.settings = res.settings;
    state.status = res.engine;
    applyVisualSettings();
    renderStatusIndicators();
  } catch (err) {
    showToast(`保存设置失败: ${err.message}`, true);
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

function populateModelSelects() {
  const fileModel = $("#file-model");
  fileModel.innerHTML = "";
  for (const preset of state.modelPresets) {
    const opt = document.createElement("option");
    opt.value = preset.id;
    opt.textContent = `${preset.name} (${preset.memory})`;
    fileModel.appendChild(opt);
  }
  if (state.settings?.model_id) {
    fileModel.value = state.settings.model_id;
  }
}

function renderHotwordPresets() {
  const container = $("#hotword-preset-chips");
  container.innerHTML = "";
  for (const preset of state.hotwordPresets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-chip";
    btn.textContent = `+ ${preset.name}`;
    btn.title = preset.words;
    btn.addEventListener("click", () => {
      const box = $("#input-hotwords");
      const existing = new Set(box.value.split(/\s+/).filter(Boolean));
      for (const w of preset.words.split(/\s+/).filter(Boolean)) {
        existing.add(w);
      }
      box.value = Array.from(existing).join(" ");
      applyHotwordsToEngine();
    });
    container.appendChild(btn);
  }
}

// ============================================================================
// Segment Card Renderer (shared across Live, File, Archive)
// ============================================================================

function buildSegmentCard(seg, { sessionId, seekAudioEl = null, onSegmentUpdated = null }) {
  const card = document.createElement("article");
  card.className = `segment-card${seg.bookmarked ? " is-bookmarked" : ""}`;
  card.dataset.segmentId = seg.id;
  card.dataset.start = String(seg.start ?? 0);
  card.dataset.end = String(seg.end ?? 0);

  const timeRange = `${formatTime(seg.start)}`;

  card.innerHTML = `
    <div class="segment-meta-row">
      <div class="segment-time-group">
        <span class="segment-time${seekAudioEl ? " is-clickable" : ""}" title="${seekAudioEl ? "点击跳转到此句音频" : "出现时间"}">${timeRange}</span>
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

  // Seek audio on timestamp click
  if (seekAudioEl) {
    card.querySelector(".segment-time").addEventListener("click", () => {
      seekAudioEl.currentTime = Math.max(0, seg.start || 0);
      seekAudioEl.play().catch(() => {});
    });
  }

  // Click any kanji word to inspect reading & dictionary
  card.querySelector(".segment-jp").addEventListener("click", (ev) => {
    const target = ev.target.closest(".jp-word");
    if (target && target.dataset.lookup) {
      openWordLookup(target.dataset.lookup);
    }
  });

  // Action buttons
  card.querySelector('[data-act="bookmark"]').addEventListener("click", async () => {
    if (!sessionId) return;
    const next = !seg.bookmarked;
    try {
      const updated = await apiJson(`/api/sessions/${sessionId}/segments/${seg.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bookmarked: next }),
      });
      Object.assign(seg, updated);
      card.classList.toggle("is-bookmarked", seg.bookmarked);
      const btn = card.querySelector('[data-act="bookmark"]');
      btn.classList.toggle("is-starred", seg.bookmarked);
      btn.textContent = seg.bookmarked ? "★" : "☆";
      if (onSegmentUpdated) onSegmentUpdated(seg);
    } catch (err) {
      showToast(err.message, true);
    }
  });

  card.querySelector('[data-act="copy"]').addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(seg.text);
      showToast("已复制日语字幕");
    } catch {
      showToast("复制失败，请手动选中复制", true);
    }
  });

  card.querySelector('[data-act="translate"]').addEventListener("click", async (ev) => {
    const btn = ev.currentTarget;
    btn.disabled = true;
    btn.textContent = "…";
    try {
      const res = await apiJson("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: seg.text }),
      });
      const translation = res.translation || "";
      if (sessionId && translation) {
        await apiJson(`/api/sessions/${sessionId}/segments/${seg.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ translation }),
        });
      }
      seg.translation = translation;
      const tEl = card.querySelector(".segment-translation");
      tEl.textContent = translation;
      tEl.classList.toggle("is-hidden", !translation);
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
        if (!sessionId) return;
        const updated = await apiJson(`/api/sessions/${sessionId}/segments/${seg.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ note: val.trim() }),
        });
        Object.assign(seg, updated);
        const noteEl = card.querySelector(".segment-note");
        noteEl.querySelector(".segment-note-body").textContent = seg.note;
        noteEl.classList.toggle("is-hidden", !seg.note);
        if (onSegmentUpdated) onSegmentUpdated(seg);
      },
    });
  });

  card.querySelector('[data-act="edit"]').addEventListener("click", () => {
    openInlineEditor(card, {
      placeholder: "修改日语原文（保存后自动更新假名标注）",
      initialValue: seg.text || "",
      saveLabel: "更新原文",
      onSave: async (val) => {
        const cleaned = val.trim();
        if (!cleaned || !sessionId) return;
        const updated = await apiJson(`/api/sessions/${sessionId}/segments/${seg.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: cleaned }),
        });
        Object.assign(seg, updated);
        card.querySelector(".segment-jp").innerHTML = renderJapaneseHtml(seg.text, seg.tokens);
        if (onSegmentUpdated) onSegmentUpdated(seg);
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
// Live Classroom Recording & WebSocket Streaming
// ============================================================================

async function startLiveSubtitles() {
  if (state.isRecording) return;

  const sourceMode = $("#select-audio-source").value;
  const deviceId = $("#select-mic-device").value;
  const language = $("#select-live-lang").value;
  const context = $("#input-hotwords").value.trim();
  const title = $("#live-session-title").value.trim() || "日语课堂实时字幕";
  const isDemoSource = sourceMode === "demo" || Boolean(state.settings?.demo_mode);

  const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${wsProto}//${location.host}/ws/live`;

  setLiveUiConnecting();

  try {
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    await new Promise((resolve, reject) => {
      const timeout = setTimeout(() => reject(new Error("WebSocket 连接超时")), 8000);
      ws.onopen = () => {
        clearTimeout(timeout);
        resolve();
      };
      ws.onerror = () => {
        clearTimeout(timeout);
        reject(new Error("无法连接到本地字幕服务"));
      };
    });

    ws.onmessage = (event) => handleWsMessage(event.data);
    ws.onclose = () => {
      if (state.isRecording) {
        stopLiveSubtitles(false);
      }
    };

    // Start local audio capture BEFORE sending start (unless in demo stream mode)
    if (!isDemoSource) {
      state.audioCapture = new AudioCaptureManager({
        onPCM: (float32Chunk) => {
          if (state.ws && state.ws.readyState === WebSocket.OPEN) {
            state.ws.send(float32Chunk.buffer);
          }
        },
        onLevel: (rms) => updateAudioMeter(rms),
        onEnded: () => {
          showToast("共享的标签页音频已结束");
          stopLiveSubtitles(true);
        },
      });
      await state.audioCapture.start({ mode: sourceMode, deviceId });
      // Refresh device names now that mic permission has been granted
      refreshAudioDevices();
    }

    ws.send(
      JSON.stringify({
        type: "start",
        session_id: state.liveSession?.id || null,
        title,
        model_id: state.settings?.model_id || "Qwen/Qwen3-ASR-1.7B",
        language,
        context,
        chunk_size_sec: state.settings?.chunk_size_sec || 1.4,
        silence_commit_sec: state.settings?.silence_commit_sec || 1.1,
        vad_threshold: state.settings?.vad_threshold || 0.008,
        max_utterance_sec: state.settings?.max_utterance_sec || 20.0,
        demo_mode: isDemoSource,
      })
    );
  } catch (err) {
    showToast(err.message || "启动收音失败", true);
    await stopLiveSubtitles(false);
  }
}

async function stopLiveSubtitles(notifyServer = true) {
  state.isRecording = false;
  clearInterval(state.timerInterval);
  clearInterval(state.demoInterval);
  state.timerInterval = null;
  state.demoInterval = null;

  if (state.audioCapture) {
    await state.audioCapture.stop();
    state.audioCapture = null;
  }

  if (state.ws) {
    const ws = state.ws;
    state.ws = null;
    if (notifyServer && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "stop" }));
        setTimeout(() => ws.close(), 280);
      } catch {
        ws.close();
      }
    } else {
      ws.close();
    }
  }

  $("#btn-toggle-live").classList.remove("is-recording");
  $("#btn-live-label").textContent = "开始上课字幕";
  $("#dock-pulse").classList.remove("is-live");
  $("#stage-pulse").classList.remove("is-live");
  $("#dock-status-text").textContent = "已暂停收音 · 点击继续";
  $("#btn-force-commit").classList.add("is-hidden");
  $(".audio-meter").classList.remove("is-active");
  updateAudioMeter(0);
  refreshArchiveList();
}

function setLiveUiConnecting() {
  $("#btn-live-label").textContent = "连接中…";
  $("#dock-status-text").textContent = "正在初始化 Qwen3-ASR 流式引擎…";
}

function handleWsMessage(raw) {
  let msg;
  try {
    msg = JSON.parse(raw);
  } catch {
    return;
  }

  if (msg.type === "status") {
    $("#dock-status-text").textContent = msg.message || "加载模型中…";
    if (msg.status === "loading") {
      $("#model-status-dot").className = "status-dot is-loading";
      $("#model-status-label").textContent = "加载模型中…";
    }
    return;
  }

  if (msg.type === "started") {
    state.isRecording = true;
    state.liveSession = msg.session;
    state.liveSegments = msg.session.segments || [];
    if (msg.engine) {
      state.status = msg.engine;
      renderStatusIndicators();
    }

    $("#live-session-title").value = msg.session.title;
    $("#btn-toggle-live").classList.add("is-recording");
    $("#btn-live-label").textContent = "停止收音";
    $("#dock-pulse").classList.add("is-live");
    $("#stage-pulse").classList.add("is-live");
    $("#dock-status-text").textContent = msg.demo_active
      ? "日语课堂演示流运行中…"
      : "实时监听中 · Qwen3-ASR Metal GPU";
    $("#btn-force-commit").classList.toggle("is-hidden", Boolean(msg.demo_active));
    $(".audio-meter").classList.add("is-active");

    state.liveStartTs = Date.now();
    clearInterval(state.timerInterval);
    state.timerInterval = setInterval(() => {
      const elapsed = Math.floor((Date.now() - state.liveStartTs) / 1000);
      $("#live-timer").textContent = formatTime(elapsed);
    }, 500);

    // If demo mode is active, tick the server every 450ms for smooth progressive Japanese subtitles
    if (msg.demo_active) {
      clearInterval(state.demoInterval);
      state.demoInterval = setInterval(() => {
        if (state.ws && state.ws.readyState === WebSocket.OPEN) {
          state.ws.send(JSON.stringify({ type: "demo_tick" }));
          updateAudioMeter(0.02 + Math.random() * 0.05);
        }
      }, 450);
    }

    renderLiveTranscriptAll();
    updateLiveSessionMeta();
    return;
  }

  if (msg.type === "partial") {
    state.livePartial = msg;
    renderLiveDock(msg);
    renderStageOverlay();
    if (msg.latency_ms) {
      $("#dock-latency").textContent = `${Math.round(msg.latency_ms)} ms`;
    }
    return;
  }

  if (msg.type === "segment") {
    const seg = msg.segment;
    state.livePartial = null;
    state.liveSegments.push(seg);
    if (state.liveSession) {
      state.liveSession.segments = state.liveSegments;
    }

    $("#live-empty-state").classList.add("is-hidden");
    const list = $("#live-segment-list");
    const card = buildSegmentCard(seg, {
      sessionId: state.liveSession?.id,
      onSegmentUpdated: () => renderBookmarksDrawer(),
    });
    list.appendChild(card);

    // Clear live dock ready for next sentence
    $("#live-dock-text").innerHTML = `<span class="dock-placeholder">等待下一句语音…</span>`;
    if (msg.latency_ms) {
      $("#dock-latency").textContent = `${Math.round(msg.latency_ms)} ms`;
    }

    updateLiveSessionMeta();
    renderBookmarksDrawer();
    renderStageOverlay();
    scrollLiveToBottom();
    return;
  }

  if (msg.type === "translation") {
    const seg = state.liveSegments.find((s) => s.id === msg.segment_id);
    if (seg) {
      seg.translation = msg.translation;
      const card = $(`#live-segment-list [data-segment-id="${msg.segment_id}"]`);
      if (card) {
        const tEl = card.querySelector(".segment-translation");
        tEl.textContent = msg.translation;
        tEl.classList.remove("is-hidden");
      }
      renderStageOverlay();
    }
    return;
  }

  if (msg.type === "error") {
    showToast(msg.message || "识别过程中出现错误", true);
  }
}

function renderLiveDock(partial) {
  const dock = $("#live-dock-text");
  if (!partial || !partial.text) {
    dock.innerHTML = `<span class="dock-placeholder">监听中…</span>`;
    return;
  }

  if (partial.tokens && partial.tokens.length > 0) {
    dock.innerHTML = `${renderJapaneseHtml(partial.text, partial.tokens)}<span class="dock-caret"></span>`;
  } else {
    const stable = escapeHtml(partial.stable_text || "");
    const unstable = escapeHtml(partial.unstable_text || partial.text);
    dock.innerHTML = `<span>${stable}</span><span class="dock-unstable">${unstable}</span><span class="dock-caret"></span>`;
  }
}

function renderLiveTranscriptAll() {
  const list = $("#live-segment-list");
  list.innerHTML = "";
  const hasItems = state.liveSegments.length > 0;
  $("#live-empty-state").classList.toggle("is-hidden", hasItems);
  for (const seg of state.liveSegments) {
    list.appendChild(
      buildSegmentCard(seg, {
        sessionId: state.liveSession?.id,
        onSegmentUpdated: () => renderBookmarksDrawer(),
      })
    );
  }
  renderBookmarksDrawer();
  renderStageOverlay();
  if (hasItems) scrollLiveToBottom();
}

function updateLiveSessionMeta() {
  const count = state.liveSegments.length;
  const bmCount = state.liveSegments.filter((s) => s.bookmarked || s.note).length;
  $("#live-session-meta").textContent = state.liveSession
    ? `已自动保存 · ${count} 句字幕${bmCount ? ` · ${bmCount} 条重点` : ""}`
    : "新建课堂 · 自动保存";
}

function scrollLiveToBottom() {
  const scroller = $("#live-transcript-scroll");
  scroller.scrollTop = scroller.scrollHeight;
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

async function applyHotwordsToEngine() {
  const words = $("#input-hotwords").value.trim();
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(JSON.stringify({ type: "update_config", context: words }));
  }
  await persistSettingsPatch({ hotwords: words });
  showToast("课堂词表已实时应用到 Qwen3-ASR");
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
  const cleaned = (word || "").trim();
  if (!cleaned) return;

  // Ensure study drawer is visible and switched to Lookup tab
  $("#live-layout").classList.remove("drawer-collapsed");
  $("#btn-toggle-drawer").classList.add("is-active");
  switchDrawerTab("lookup");
  $("#input-lookup").value = cleaned;

  try {
    const res = await apiJson("/api/furigana", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: cleaned }),
    });
    const box = $("#lookup-result");
    box.classList.remove("is-hidden");
    $("#lookup-word").innerHTML = renderJapaneseHtml(cleaned, res.tokens);
    $("#lookup-reading").textContent = `平假名读音：${res.reading || cleaned}`;
    const q = encodeURIComponent(cleaned);
    $("#lookup-links").innerHTML = `
      <a class="lookup-ext-link" href="https://jisho.org/search/${q}" target="_blank" rel="noopener">Jisho 词典 ↗</a>
      <a class="lookup-ext-link" href="https://www.weblio.jp/content/${q}" target="_blank" rel="noopener">Weblio 日日 ↗</a>
      <a class="lookup-ext-link" href="https://dict.hjenglish.com/jp/jc/${q}" target="_blank" rel="noopener">沪江小D ↗</a>
      <a class="lookup-ext-link" href="https://translate.google.com/?sl=ja&tl=zh-CN&text=${q}&op=translate" target="_blank" rel="noopener">Google 翻译 ↗</a>
    `;
  } catch (err) {
    showToast(`查询读音失败: ${err.message}`, true);
  }
}

// ============================================================================
// Cinema / Stage Fullscreen Mode
// ============================================================================

function renderStageOverlay() {
  const overlay = $("#stage-overlay");
  if (overlay.classList.contains("is-hidden")) return;

  const historyEl = $("#stage-history");
  const currentEl = $("#stage-current");

  const recent = state.liveSegments.slice(-3);
  historyEl.innerHTML = recent
    .map(
      (seg) => `
      <div class="stage-history-line">
        <div>${renderJapaneseHtml(seg.text, seg.tokens)}</div>
        ${seg.translation ? `<div class="stage-trans">${escapeHtml(seg.translation)}</div>` : ""}
      </div>
    `
    )
    .join("");

  if (state.livePartial && state.livePartial.text) {
    currentEl.innerHTML = `${renderJapaneseHtml(state.livePartial.text, state.livePartial.tokens)}<span class="dock-caret"></span>`;
  } else if (recent.length > 0) {
    const last = recent[recent.length - 1];
    currentEl.innerHTML = renderJapaneseHtml(last.text, last.tokens);
  } else {
    currentEl.textContent = "等待语音输入…";
  }
}

// ============================================================================
// Recorded File Transcription
// ============================================================================

function handleSelectedFile(file) {
  if (!file) return;
  state.selectedFile = file;
  const mb = (file.size / (1024 * 1024)).toFixed(1);
  $("#dropzone-title").textContent = `已选择：${file.name} (${mb} MB)`;
  $("#dropzone-hint").textContent = "点击下方「开始本地转写」使用 Qwen3-ASR-1.7B 生成日语字幕";
  $("#btn-start-file-transcribe").disabled = false;
  if (!$("#file-title").value.trim()) {
    $("#file-title").value = file.name.replace(/\.[^.]+$/, "");
  }
}

async function runFileTranscription() {
  if (!state.selectedFile) return;
  const btn = $("#btn-start-file-transcribe");
  const prog = $("#file-progress-text");
  btn.disabled = true;
  btn.textContent = "本地转写中…";
  prog.textContent = "正在用 MLX Qwen3-ASR 解析音频与时间轴，请稍候…";

  try {
    const form = new FormData();
    form.append("file", state.selectedFile);
    form.append("title", $("#file-title").value.trim());
    form.append("model_id", $("#file-model").value);
    form.append("language", $("#file-language").value);
    form.append("context", $("#file-context").value.trim());
    form.append("return_timestamps", String($("#file-timestamps").checked));
    form.append("translate", String($("#file-translate").checked));

    const res = await apiJson("/api/transcribe-file", {
      method: "POST",
      body: form,
    });

    state.fileSession = res.session;
    prog.textContent = `转写完成！共 ${res.session.segments.length} 句，耗时 ${res.elapsed_sec}s${res.demo ? "（演示数据）" : ""}`;
    renderFileResult(res.session);
    await refreshArchiveList();
    showToast("录播字幕生成完成并已自动归档");
  } catch (err) {
    prog.textContent = "";
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "开始本地转写";
  }
}

function renderFileResult(session) {
  const panel = $("#file-result-panel");
  panel.classList.remove("is-hidden");
  $("#file-result-title").textContent = session.title;
  $("#file-result-meta").textContent = `${session.segments.length} 句字幕 · 模型 ${session.model_id} · 时长 ${formatTime(session.duration)}`;

  const audioBar = $("#file-audio-bar");
  const player = $("#file-audio-player");
  if (session.audio_filename) {
    audioBar.classList.remove("is-hidden");
    player.src = `/api/sessions/${encodeURIComponent(session.id)}/audio`;
    attachAudioSync(player, "#file-segment-list");
  } else {
    audioBar.classList.add("is-hidden");
  }

  const list = $("#file-segment-list");
  list.innerHTML = "";
  for (const seg of session.segments) {
    list.appendChild(
      buildSegmentCard(seg, {
        sessionId: session.id,
        seekAudioEl: session.audio_filename ? player : null,
      })
    );
  }
}

function attachAudioSync(audioEl, listSelector) {
  audioEl.ontimeupdate = () => {
    const t = audioEl.currentTime;
    const cards = $$(`${listSelector} .segment-card`);
    for (const card of cards) {
      const start = parseFloat(card.dataset.start || "0");
      const end = parseFloat(card.dataset.end || "0");
      card.classList.toggle("is-playing", t >= start && t <= Math.max(end, start + 0.5));
    }
  };
}

// ============================================================================
// Archive View
// ============================================================================

async function refreshArchiveList(query = "") {
  try {
    const url = query ? `/api/sessions?q=${encodeURIComponent(query)}` : "/api/sessions";
    const items = await apiJson(url);
    state.archiveList = items;
    $("#archive-count").textContent = String(items.length);
    renderArchiveSidebar();
  } catch {
    // Non-critical on startup
  }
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
    btn.innerHTML = `
      <div class="archive-item-head">
        <span class="archive-item-title">${escapeHtml(item.title)}</span>
        <span class="source-pill">${item.source === "file" ? "录播" : "实时"}</span>
      </div>
      <div class="archive-item-meta">${dateStr} · ${item.segment_count} 句${item.bookmark_count ? ` · ★${item.bookmark_count}` : ""}</div>
      <div class="archive-item-preview">${escapeHtml(item.preview || "暂无字幕内容")}</div>
    `;
    btn.addEventListener("click", () => openArchiveSession(item.id));
    list.appendChild(btn);
  }
}

async function openArchiveSession(sessionId) {
  try {
    const session = await apiJson(`/api/sessions/${encodeURIComponent(sessionId)}`);
    state.archiveSession = session;
    renderArchiveSidebar();

    $("#archive-empty").classList.add("is-hidden");
    $("#archive-viewer").classList.remove("is-hidden");
    $("#archive-detail-title").value = session.title;
    $("#archive-detail-meta").textContent = `${session.created_at.slice(0, 16).replace("T", " ")} · ${session.segments.length} 句 · 模型 ${session.model_id}`;

    const audioBar = $("#archive-audio-bar");
    const player = $("#archive-audio-player");
    if (session.audio_filename) {
      audioBar.classList.remove("is-hidden");
      player.src = `/api/sessions/${encodeURIComponent(session.id)}/audio`;
      attachAudioSync(player, "#archive-segment-list");
    } else {
      audioBar.classList.add("is-hidden");
      player.removeAttribute("src");
    }

    const list = $("#archive-segment-list");
    list.innerHTML = "";
    for (const seg of session.segments) {
      list.appendChild(
        buildSegmentCard(seg, {
          sessionId: session.id,
          seekAudioEl: session.audio_filename ? player : null,
          onSegmentUpdated: () => refreshArchiveList($("#archive-search").value),
        })
      );
    }
  } catch (err) {
    showToast(err.message, true);
  }
}

// ============================================================================
// Settings & Model Manager Modal
// ============================================================================

function populateSettingsForm() {
  if (!state.settings) return;
  const s = state.settings;
  state.selectedModelInModal = s.model_id;

  const grid = $("#settings-model-grid");
  grid.innerHTML = "";
  for (const preset of state.modelPresets) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = `model-card${preset.id === state.selectedModelInModal ? " is-selected" : ""}`;
    card.innerHTML = `
      <div class="model-card-top">
        <span class="model-card-name">${escapeHtml(preset.name)}</span>
        <span class="model-card-badge">${escapeHtml(preset.badge)}</span>
      </div>
      <div class="model-card-specs">内存 ${escapeHtml(preset.memory)} · 速度 ${escapeHtml(preset.speed)}</div>
      <div class="model-card-desc">${escapeHtml(preset.recommended_for)}</div>
    `;
    card.addEventListener("click", () => {
      state.selectedModelInModal = preset.id;
      $$("#settings-model-grid .model-card").forEach((el) => el.classList.remove("is-selected"));
      card.classList.add("is-selected");
    });
    grid.appendChild(card);
  }

  $("#set-chunk-size").value = String(s.chunk_size_sec);
  $("#val-chunk-size").textContent = `${s.chunk_size_sec}s`;

  $("#set-silence-commit").value = String(s.silence_commit_sec);
  $("#val-silence-commit").textContent = `${s.silence_commit_sec}s`;

  $("#set-vad-threshold").value = String(s.vad_threshold);
  $("#val-vad-threshold").textContent = Number(s.vad_threshold).toFixed(3);

  $("#set-max-utterance").value = String(s.max_utterance_sec);
  $("#val-max-utterance").textContent = `${s.max_utterance_sec}s`;

  $("#set-translation-enabled").checked = Boolean(s.translation_enabled);
  $("#set-trans-url").value = s.translation_base_url || "";
  $("#set-trans-model").value = s.translation_model || "";
  $("#set-trans-key").value = s.translation_api_key || "";
  $("#set-trans-target").value = s.translation_target_lang || "简体中文";
  $("#set-demo-mode").checked = Boolean(s.demo_mode);
}

function openSettingsModal() {
  populateSettingsForm();
  $("#settings-modal").classList.remove("is-hidden");
}

function closeSettingsModal() {
  $("#settings-modal").classList.add("is-hidden");
}

// ============================================================================
// View & Drawer Switching + Event Bindings
// ============================================================================

function switchView(viewName) {
  state.view = viewName;
  $$(".mode-tab").forEach((btn) => btn.classList.toggle("is-active", btn.dataset.view === viewName));
  $$(".workspace").forEach((sec) => sec.classList.toggle("is-active", sec.id === `view-${viewName}`));
  if (viewName === "archive") {
    refreshArchiveList($("#archive-search").value);
  }
}

function switchDrawerTab(name) {
  $$(".drawer-tab").forEach((btn) => btn.classList.toggle("is-active", btn.dataset.drawer === name));
  $$(".drawer-panel").forEach((p) => p.classList.toggle("is-active", p.id === `drawer-${name}`));
}

function bindEvents() {
  // Topbar view tabs
  $$(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  // Theme toggle
  $("#btn-theme").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    persistSettingsPatch({ theme: next });
  });

  // Settings modal triggers
  $("#btn-settings").addEventListener("click", openSettingsModal);
  $("#btn-model-status").addEventListener("click", openSettingsModal);
  $("#btn-banner-settings").addEventListener("click", openSettingsModal);
  $("#btn-close-settings").addEventListener("click", closeSettingsModal);
  $("#btn-cancel-settings").addEventListener("click", closeSettingsModal);
  $("#settings-modal").addEventListener("click", (ev) => {
    if (ev.target === $("#settings-modal")) closeSettingsModal();
  });

  // Live Start / Stop
  $("#btn-toggle-live").addEventListener("click", () => {
    if (state.isRecording) {
      stopLiveSubtitles(true);
    } else {
      startLiveSubtitles();
    }
  });

  $("#select-audio-source").addEventListener("change", syncSourcePickerVisibility);

  $("#select-live-lang").addEventListener("change", (ev) => {
    const lang = ev.target.value;
    persistSettingsPatch({ language: lang });
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "update_config", language: lang }));
    }
  });

  $("#toggle-furigana").addEventListener("click", () => {
    persistSettingsPatch({ furigana_enabled: !state.settings?.furigana_enabled });
  });

  $("#toggle-translation").addEventListener("click", () => {
    const next = !state.settings?.translation_enabled;
    persistSettingsPatch({ translation_enabled: next });
    showToast(next ? "已开启实时双语翻译" : "已关闭实时双语翻译");
  });

  $("#btn-font-dec").addEventListener("click", () => {
    const next = Math.max(15, (state.settings?.font_size || 22) - 2);
    persistSettingsPatch({ font_size: next });
  });

  $("#btn-font-inc").addEventListener("click", () => {
    const next = Math.min(40, (state.settings?.font_size || 22) + 2);
    persistSettingsPatch({ font_size: next });
  });

  $("#btn-force-commit").addEventListener("click", () => {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({ type: "flush" }));
    }
  });

  // Live Export dropdown
  $("#btn-live-export").addEventListener("click", (ev) => {
    ev.stopPropagation();
    $("#live-export-menu").classList.toggle("is-hidden");
  });
  document.addEventListener("click", () => $("#live-export-menu").classList.add("is-hidden"));
  $$("#live-export-menu button").forEach((btn) => {
    btn.addEventListener("click", () => {
      triggerSessionExport(state.liveSession?.id, btn.dataset.fmt);
    });
  });

  // Drawer collapse & tabs
  $("#btn-toggle-drawer").addEventListener("click", () => {
    const collapsed = $("#live-layout").classList.toggle("drawer-collapsed");
    $("#btn-toggle-drawer").classList.toggle("is-active", !collapsed);
  });
  $$(".drawer-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchDrawerTab(btn.dataset.drawer));
  });

  // Hotwords
  $("#btn-apply-hotwords").addEventListener("click", applyHotwordsToEngine);
  $("#btn-clear-hotwords").addEventListener("click", () => {
    $("#input-hotwords").value = "";
    applyHotwordsToEngine();
  });

  // Word lookup
  $("#btn-run-lookup").addEventListener("click", () => openWordLookup($("#input-lookup").value));
  $("#input-lookup").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") openWordLookup($("#input-lookup").value);
  });

  // Live session title rename & new session
  $("#live-session-title").addEventListener("change", async (ev) => {
    const title = ev.target.value.trim();
    if (!title || !state.liveSession) return;
    try {
      state.liveSession = await apiJson(`/api/sessions/${state.liveSession.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      });
      refreshArchiveList();
      showToast("课堂标题已更新");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  $("#btn-new-live-session").addEventListener("click", async () => {
    if (state.isRecording) {
      await stopLiveSubtitles(true);
    }
    state.liveSession = null;
    state.liveSegments = [];
    state.livePartial = null;
    $("#live-session-title").value = "日语课堂实时字幕";
    $("#live-timer").textContent = "00:00";
    $("#live-dock-text").innerHTML = `<span class="dock-placeholder">点击左上角「开始上课字幕」后，老师正在说的话会在此处实时浮现…</span>`;
    renderLiveTranscriptAll();
    updateLiveSessionMeta();
    showToast("已开启新的空白课堂");
  });

  $("#btn-scroll-bottom").addEventListener("click", scrollLiveToBottom);

  // Stage / Cinema fullscreen mode
  $("#btn-stage-mode").addEventListener("click", () => {
    $("#stage-overlay").classList.remove("is-hidden");
    renderStageOverlay();
  });
  $("#stage-close-btn").addEventListener("click", () => $("#stage-overlay").classList.add("is-hidden"));
  $("#stage-furigana-btn").addEventListener("click", () => {
    persistSettingsPatch({ furigana_enabled: !state.settings?.furigana_enabled });
  });
  $("#stage-font-dec").addEventListener("click", () => {
    state.stageFontSize = Math.max(24, state.stageFontSize - 4);
    document.documentElement.style.setProperty("--stage-size", `${state.stageFontSize}px`);
  });
  $("#stage-font-inc").addEventListener("click", () => {
    state.stageFontSize = Math.min(64, state.stageFontSize + 4);
    document.documentElement.style.setProperty("--stage-size", `${state.stageFontSize}px`);
  });

  // File dropzone & transcription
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
    btn.addEventListener("click", () => triggerSessionExport(state.fileSession?.id, btn.dataset.fileExport));
  });

  // Archive search & actions
  let searchTimer = null;
  $("#archive-search").addEventListener("input", (ev) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => refreshArchiveList(ev.target.value), 180);
  });

  $("#archive-detail-title").addEventListener("change", async (ev) => {
    const title = ev.target.value.trim();
    if (!title || !state.archiveSession) return;
    try {
      state.archiveSession = await apiJson(`/api/sessions/${state.archiveSession.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      });
      refreshArchiveList($("#archive-search").value);
      showToast("标题已保存");
    } catch (err) {
      showToast(err.message, true);
    }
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
    btn.addEventListener("click", () =>
      triggerSessionExport(state.archiveSession?.id, btn.dataset.archiveExport)
    );
  });

  $("#btn-archive-delete").addEventListener("click", async () => {
    if (!state.archiveSession) return;
    if (!confirm(`确定删除「${state.archiveSession.title}」吗？此操作无法撤销。`)) return;
    try {
      await apiJson(`/api/sessions/${state.archiveSession.id}`, { method: "DELETE" });
      state.archiveSession = null;
      $("#archive-viewer").classList.add("is-hidden");
      $("#archive-empty").classList.remove("is-hidden");
      await refreshArchiveList($("#archive-search").value);
      showToast("已删除课堂记录");
    } catch (err) {
      showToast(err.message, true);
    }
  });

  // Settings sliders live value preview
  $("#set-chunk-size").addEventListener("input", (e) => ($("#val-chunk-size").textContent = `${e.target.value}s`));
  $("#set-silence-commit").addEventListener("input", (e) => ($("#val-silence-commit").textContent = `${e.target.value}s`));
  $("#set-vad-threshold").addEventListener("input", (e) => ($("#val-vad-threshold").textContent = Number(e.target.value).toFixed(3)));
  $("#set-max-utterance").addEventListener("input", (e) => ($("#val-max-utterance").textContent = `${e.target.value}s`));

  // Translation quick presets
  const transPresets = {
    ollama: { url: "http://localhost:11434/v1", model: "qwen2.5:7b", key: "" },
    lmstudio: { url: "http://localhost:1234/v1", model: "qwen2.5-7b-instruct", key: "" },
    mlxlm: { url: "http://localhost:8080/v1", model: "mlx-community/Qwen2.5-7B-Instruct-4bit", key: "" },
    deepseek: { url: "https://api.deepseek.com/v1", model: "deepseek-chat", key: "" },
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
    note.textContent = "正在测试连接…";
    try {
      const res = await apiJson("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: "今日の日本語の授業を始めましょう。",
          base_url: $("#set-trans-url").value.trim(),
          model: $("#set-trans-model").value.trim(),
          api_key: $("#set-trans-key").value.trim(),
          target_lang: $("#set-trans-target").value.trim() || "简体中文",
        }),
      });
      note.textContent = `连接成功！测试译文：${res.translation}`;
    } catch (err) {
      note.textContent = err.message;
    }
  });

  $("#btn-load-selected-model").addEventListener("click", async () => {
    const btn = $("#btn-load-selected-model");
    const note = $("#settings-model-note");
    btn.disabled = true;
    btn.textContent = "加载中…";
    note.textContent = `正在加载 ${state.selectedModelInModal}，首次运行会下载模型权重…`;
    try {
      const res = await apiJson("/api/model/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: state.selectedModelInModal }),
      });
      state.status = res.engine;
      state.settings.model_id = state.selectedModelInModal;
      renderStatusIndicators();
      populateModelSelects();
      note.textContent = res.engine.demo_active
        ? `已切换到 ${state.selectedModelInModal}（当前为演示模式，部署到 M3 Mac 后将真实加载）`
        : `加载成功！耗时 ${res.engine.load_time_sec ?? "--"}s`;
      showToast("模型切换完成");
    } catch (err) {
      note.textContent = err.message;
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "加载所选模型";
    }
  });

  $("#btn-save-settings").addEventListener("click", async () => {
    await persistSettingsPatch({
      model_id: state.selectedModelInModal,
      chunk_size_sec: parseFloat($("#set-chunk-size").value),
      silence_commit_sec: parseFloat($("#set-silence-commit").value),
      vad_threshold: parseFloat($("#set-vad-threshold").value),
      max_utterance_sec: parseFloat($("#set-max-utterance").value),
      translation_enabled: $("#set-translation-enabled").checked,
      translation_base_url: $("#set-trans-url").value.trim(),
      translation_model: $("#set-trans-model").value.trim(),
      translation_api_key: $("#set-trans-key").value.trim(),
      translation_target_lang: $("#set-trans-target").value.trim() || "简体中文",
      demo_mode: $("#set-demo-mode").checked,
    });
    closeSettingsModal();
    showToast("设置已保存");
  });

  // Global keyboard shortcuts
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      $("#stage-overlay").classList.add("is-hidden");
      closeSettingsModal();
      return;
    }
    const tag = (ev.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    if (ev.key === "f" || ev.key === "F") {
      persistSettingsPatch({ furigana_enabled: !state.settings?.furigana_enabled });
    }
  });
}

bindEvents();
bootstrap();
