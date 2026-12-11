/**
 * Dedicated ES Module Web Worker running Qwen3-ASR (0.6B & 1.7B ONNX layout v2)
 * locally in the browser via onnxruntime-web on WebGPU (Apple Metal / D3D12 / Vulkan).
 */

import { clearModelCache, fetchModelFile, fetchModelJson, getCacheStats } from "./cache.js";
import { computeLogMel, prepareMelFilterbank } from "./mel.js";
import { audioTokenCount, buildPromptIds, createBpeDecoder, splitGeneratedIds } from "./tokenizer.js";

const ORT_VERSION = "1.31.1";
const ORT_CDN_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

const hasFloat16Array = typeof Float16Array !== "undefined";

function f32ToF16(src) {
  if (hasFloat16Array) {
    return new Uint16Array(new Float16Array(src).buffer);
  }
  const out = new Uint16Array(src.length);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let i = 0; i < src.length; i++) {
    f32[0] = src[i];
    const x = u32[0];
    const sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xff) - 112;
    const mant = (x >>> 13) & 0x3ff;
    out[i] = exp <= 0 ? sign : exp >= 31 ? sign | 0x7c00 : sign | (exp << 10) | mant;
  }
  return out;
}

function f16ToF32(src) {
  if (hasFloat16Array) {
    return new Float32Array(new Float16Array(src.buffer, src.byteOffset, src.length));
  }
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const h = src[i];
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    out[i] =
      e === 0
        ? s * Math.pow(2, -14) * (f / 1024)
        : e === 31
          ? f
            ? NaN
            : s * Infinity
          : s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  return out;
}

function argmax(arr) {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

// Runtime worker state
let ort = null;
let loadedRepoId = null;
let loadedVariant = null;
let promptConfig = null;
let filterbank = null;
let tokenizer = null;
let hiddenSize = 0;
let embI8 = null;
let embF16 = null;
let embF32 = null;
let embScales = null;
let encSess = null;
let initSess = null;
let stepSess = null;
let encMelType = "float32";
let initEmbType = "float32";
let stepEmbType = "float32";
let loadAbort = null;

function post(msg) {
  self.postMessage(msg);
}

function embedRowF32(id, out, offset) {
  const o = id * hiddenSize;
  if (embI8) {
    const scale = embScales[id];
    for (let i = 0; i < hiddenSize; i++) {
      out[offset + i] = embI8[o + i] * scale;
    }
  } else if (embF16) {
    out.set(f16ToF32(embF16.subarray(o, o + hiddenSize)), offset);
  } else if (embF32) {
    out.set(embF32.subarray(o, o + hiddenSize), offset);
  }
}

function makeTypedRow(id, dtype) {
  const row = new Float32Array(hiddenSize);
  embedRowF32(id, row, 0);
  return dtype === "float16" ? f32ToF16(row) : row;
}

function tensorToF32(t) {
  return t.type === "float16" ? f16ToF32(t.data) : t.data;
}

const ORT_CDNS = [
  `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
  `https://unpkg.com/onnxruntime-web@${ORT_VERSION}/dist/`,
];

async function detectGpu() {
  if (!navigator.gpu) {
    return { supported: false, shaderF16: false, info: null };
  }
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
    return { supported: false, shaderF16: false, info: null };
  }
  const info = adapter.info || {};
  return {
    supported: true,
    shaderF16: adapter.features.has("shader-f16"),
    info: {
      vendor: info.vendor || "",
      architecture: info.architecture || "",
      description: info.description || info.device || "WebGPU Adapter",
    },
  };
}

async function disposeSessions() {
  try { await encSess?.release?.(); } catch {}
  try { await initSess?.release?.(); } catch {}
  try { await stepSess?.release?.(); } catch {}
  encSess = null;
  initSess = null;
  stepSess = null;
  embI8 = null;
  embF16 = null;
  embF32 = null;
  embScales = null;
  loadedRepoId = null;
  loadedVariant = null;
}

async function ensureOrtLoaded() {
  if (ort) return ort;
  let lastErr = null;
  for (const base of ORT_CDNS) {
    try {
      const mod = await import(`${base}ort.webgpu.min.mjs`);
      ort = mod.default || mod;
      ort.env.wasm.wasmPaths = base;
      ort.env.wasm.numThreads = self.crossOriginIsolated
        ? Math.min(navigator.hardwareConcurrency || 4, 4)
        : 1;
      return ort;
    } catch (err) {
      lastErr = err;
    }
  }
  throw new Error(`加载 ONNX Runtime WebGPU 运行时失败（请检查网络能否访问 jsDelivr / unpkg CDN）: ${lastErr?.message || lastErr}`);
}

async function handleLoadModel({ repoId, mirrorOrigin = "https://huggingface.co", preferredVariant = "auto" }) {
  if (loadAbort) {
    loadAbort.abort();
  }
  loadAbort = new AbortController();
  const signal = loadAbort.signal;

  post({ type: "load_stage", stage: "正在检查 WebGPU 设备…", sub: "检测 GPU 与 shader-f16 支持", percent: 1 });
  const gpu = await detectGpu();
  if (!gpu.supported) {
    throw new Error("当前浏览器未检测到 WebGPU。请使用桌面版 Chrome 113+ 或 Edge（Apple Silicon Mac 自动走 Metal 加速）。");
  }

  post({ type: "load_stage", stage: "正在加载 ONNX Runtime WebGPU 运行时…", sub: `onnxruntime-web@${ORT_VERSION}`, percent: 3 });
  await ensureOrtLoaded();
  await disposeSessions();

  const baseUrl = `${mirrorOrigin.replace(/\/+$/, "")}/${repoId}/resolve/main`;
  post({ type: "load_stage", stage: "正在获取模型清单 prompt_config.json…", sub: `${baseUrl}/prompt_config.json`, percent: 5 });

  promptConfig = await fetchModelJson({ baseUrl, repoId, fileName: "prompt_config.json", signal });
  if (!promptConfig || !promptConfig.variants) {
    throw new Error("模型仓库缺少有效的 prompt_config.json (layout v2)。");
  }

  let variantKey = preferredVariant;
  if (!variantKey || variantKey === "auto") {
    variantKey = gpu.shaderF16 && promptConfig.variants.q4f16 ? "q4f16" : "q4";
  }
  if (!promptConfig.variants[variantKey]) {
    variantKey = Object.keys(promptConfig.variants)[0];
  }
  const variant = promptConfig.variants[variantKey];
  hiddenSize = promptConfig.decoder.hidden_size;

  const melFile = promptConfig.mel?.filters_file || "mel_filters.json";
  const embFile = promptConfig.embedding.file;
  const scalesFile = promptConfig.embedding.scales_file || null;

  const downloadSteps = [
    { fileName: melFile, label: "梅尔滤波器", weight: 1 },
    { fileName: "tokenizer.json", label: "Qwen3 词表", weight: 2 },
    ...(scalesFile ? [{ fileName: scalesFile, label: "嵌入缩放表", weight: 1 }] : []),
    { fileName: embFile, label: "Token 嵌入表", weight: 16 },
    { fileName: variant.encoder, label: "音频编码器 (Encoder)", weight: 24 },
    { fileName: variant.decoder_init, label: "解码器预填图 (Prefill)", weight: 2 },
    { fileName: variant.decoder_step, label: "解码器步进图 (Step)", weight: 2 },
    { fileName: variant.weights, label: "解码器量化权重 (INT4)", weight: 52 },
  ];

  const totalWeight = downloadSteps.reduce((acc, s) => acc + s.weight, 0);
  let completedWeight = 0;
  const buffers = {};

  for (let i = 0; i < downloadSteps.length; i++) {
    const step = downloadSteps[i];
    const stepTag = `[${i + 1}/${downloadSteps.length}]`;
    const buf = await fetchModelFile({
      baseUrl,
      repoId,
      fileName: step.fileName,
      signal,
      onProgress: ({ loaded, total, fromCache, speedBps }) => {
        const frac = total > 0 ? Math.min(1, loaded / total) : loaded > 0 ? 0.5 : 0.02;
        const pct = Math.min(92, Math.round(((completedWeight + step.weight * frac) / totalWeight) * 87) + 5);
        post({
          type: "download_progress",
          fileName: step.fileName,
          label: `${stepTag} ${step.label}`,
          loaded,
          total,
          fromCache,
          speedBps,
          percent: pct,
        });
      },
    });
    buffers[step.fileName] = buf;
    completedWeight += step.weight;
  }

  post({ type: "load_stage", stage: "解析词表与梅尔滤波器…", sub: "准备构建 WebGPU 计算图", percent: 93 });
  const td = new TextDecoder("utf-8");
  filterbank = prepareMelFilterbank(JSON.parse(td.decode(buffers[melFile])));
  tokenizer = createBpeDecoder(JSON.parse(td.decode(buffers["tokenizer.json"])));

  const embDtype = promptConfig.embedding.dtype;
  if (embDtype === "int8") {
    embI8 = new Int8Array(buffers[embFile]);
    embScales = new Float32Array(buffers[scalesFile]);
  } else if (embDtype === "float16") {
    embF16 = new Uint16Array(buffers[embFile]);
  } else {
    embF32 = new Float32Array(buffers[embFile]);
  }

  const kvOnGpu = {
    present_keys: "gpu-buffer",
    present_values: "gpu-buffer",
  };
  const sharedWeights = new Uint8Array(buffers[variant.weights]);
  const externalData = [{ path: variant.weights, data: sharedWeights }];

  post({ type: "load_stage", stage: `编译 WebGPU 计算图 (${variantKey}) — 1/3 Encoder…`, sub: "首次编译着色器需数秒，请稍候", percent: 95 });
  encSess = await ort.InferenceSession.create(new Uint8Array(buffers[variant.encoder]), {
    executionProviders: ["webgpu"],
    graphOptimizationLevel: "all",
  });
  delete buffers[variant.encoder];

  post({ type: "load_stage", stage: `编译 WebGPU 计算图 (${variantKey}) — 2/3 Decoder Prefill…`, sub: "上传量化权重到 GPU 显存", percent: 97 });
  initSess = await ort.InferenceSession.create(new Uint8Array(buffers[variant.decoder_init]), {
    executionProviders: ["webgpu"],
    graphOptimizationLevel: "all",
    externalData,
    preferredOutputLocation: kvOnGpu,
  });
  delete buffers[variant.decoder_init];

  post({ type: "load_stage", stage: `编译 WebGPU 计算图 (${variantKey}) — 3/3 Decoder Step…`, sub: "即将完成", percent: 99 });
  stepSess = await ort.InferenceSession.create(new Uint8Array(buffers[variant.decoder_step]), {
    executionProviders: ["webgpu"],
    graphOptimizationLevel: "all",
    externalData,
    preferredOutputLocation: kvOnGpu,
  });
  delete buffers[variant.decoder_step];

  const metaOf = (s) =>
    Object.fromEntries((s.inputNames || []).map((name, i) => [name, s.inputMetadata?.[i]?.type || "float32"]));
  encMelType = metaOf(encSess).mel || "float32";
  initEmbType = metaOf(initSess).input_embeds || "float32";
  stepEmbType = metaOf(stepSess).input_embeds || "float32";

  loadedRepoId = repoId;
  loadedVariant = variantKey;

  const cacheStats = await getCacheStats();
  post({
    type: "model_ready",
    repoId,
    variant: variantKey,
    gpu,
    cacheStats,
  });
}

async function handleTranscribe({ jobId, pcm, language = "Japanese", maxNewTokens = 220 }) {
  if (!encSess || !initSess || !stepSess || !promptConfig) {
    throw new Error("请先加载 WebGPU 模型权重。");
  }

  const t0 = performance.now();
  const audio = pcm instanceof Float32Array ? pcm : new Float32Array(pcm);
  const audioSec = audio.length / 16000;

  // 1. Whisper/Qwen3 log-mel spectrogram
  const mel = computeLogMel(audio, filterbank);
  const melTensor = new ort.Tensor(
    encMelType,
    encMelType === "float16" ? f32ToF16(mel.data) : mel.data,
    [1, mel.nMels, mel.T]
  );

  // 2. Audio Encoder
  const encOut = await encSess.run({ mel: melTensor });
  melTensor.dispose?.();
  const af = encOut.audio_features;
  const afF32 = tensorToF32(af);
  const nAudio = af.dims[1];
  af.dispose?.();

  // Sanity check against prompt_config formula
  audioTokenCount(mel.T, promptConfig.audio_tokens);

  // 3. Build prompt token embeddings + splice encoder audio features
  const built = buildPromptIds(nAudio, promptConfig, language);
  const seqLen = built.ids.length;
  const embedsF32 = new Float32Array(seqLen * hiddenSize);
  for (let i = 0; i < seqLen; i++) {
    embedRowF32(built.ids[i], embedsF32, i * hiddenSize);
  }
  embedsF32.set(afF32, built.audioStart * hiddenSize);

  const initEmbedsTensor = new ort.Tensor(
    initEmbType,
    initEmbType === "float16" ? f32ToF16(embedsF32) : embedsF32,
    [1, seqLen, hiddenSize]
  );
  const initPosTensor = new ort.Tensor(
    "int64",
    BigInt64Array.from({ length: seqLen }, (_, i) => BigInt(i)),
    [1, seqLen]
  );

  // 4. Decoder Prefill
  const initOut = await initSess.run({
    input_embeds: initEmbedsTensor,
    position_ids: initPosTensor,
  });
  initEmbedsTensor.dispose?.();
  initPosTensor.dispose?.();

  const logitsF32 = tensorToF32(initOut.logits);
  const vocabSize = initOut.logits.dims[initOut.logits.dims.length - 1];
  let nextToken = argmax(logitsF32.subarray(logitsF32.length - vocabSize));
  initOut.logits.dispose?.();

  let pk = initOut.present_keys;
  let pv = initOut.present_values;

  const eosSet = new Set(promptConfig.prompt.eos_ids || [151643, 151645]);
  const cap = Math.min(maxNewTokens, promptConfig.prompt.max_new_tokens || 256);
  // Adaptive decode budget prevents runaway repetition on noisy clips
  const dynamicCap = Math.min(cap, Math.max(48, Math.ceil(audioSec * 14)));
  const generated = [nextToken];
  let pos = seqLen;

  // 5. Autoregressive Greedy Decode with GPU-resident KV cache
  while (!eosSet.has(nextToken) && generated.length < dynamicCap) {
    const stepEmbTensor = new ort.Tensor(
      stepEmbType,
      makeTypedRow(nextToken, stepEmbType),
      [1, 1, hiddenSize]
    );
    const stepPosTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(pos)]), [1, 1]);

    const stepOut = await stepSess.run({
      input_embeds: stepEmbTensor,
      position_ids: stepPosTensor,
      past_keys: pk,
      past_values: pv,
    });

    stepEmbTensor.dispose?.();
    stepPosTensor.dispose?.();
    pk.dispose?.();
    pv.dispose?.();

    pk = stepOut.present_keys;
    pv = stepOut.present_values;

    const stepLogits = tensorToF32(stepOut.logits);
    nextToken = argmax(stepLogits.subarray(stepLogits.length - vocabSize));
    stepOut.logits.dispose?.();

    generated.push(nextToken);
    pos++;

    // Basic repetition guard (stop if same token loops 10 times)
    if (generated.length >= 10) {
      const tail = generated.slice(-10);
      if (tail.every((id) => id === nextToken)) {
        break;
      }
    }
  }

  pk.dispose?.();
  pv.dispose?.();

  const split = splitGeneratedIds(generated, promptConfig);
  const text = tokenizer.decode(split.textIds, { skipSpecial: true }).trim();
  const detectedLang = built.forced
    ? language
    : split.hadPrefix
      ? tokenizer.decode(split.prefixIds, { skipSpecial: true }).replace(/^language\s+/i, "").trim() || language
      : language;

  const latencyMs = Math.round(performance.now() - t0);
  const rtf = audioSec > 0 ? +(latencyMs / 1000 / audioSec).toFixed(3) : 0;

  post({
    type: "transcribe_result",
    jobId,
    text,
    language: detectedLang,
    audioSec: +audioSec.toFixed(2),
    latencyMs,
    rtf,
    tokensGenerated: generated.length,
  });
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  try {
    if (msg.type === "probe") {
      const gpu = await detectGpu();
      const cacheStats = await getCacheStats();
      post({ type: "probe_result", gpu, cacheStats, loadedRepoId, loadedVariant });
    } else if (msg.type === "load_model") {
      await handleLoadModel(msg);
    } else if (msg.type === "transcribe") {
      await handleTranscribe(msg);
    } else if (msg.type === "cancel_load") {
      if (loadAbort) {
        loadAbort.abort();
        loadAbort = null;
      }
      post({ type: "load_cancelled" });
    } else if (msg.type === "clear_cache") {
      await disposeSessions();
      await clearModelCache();
      const cacheStats = await getCacheStats();
      post({ type: "cache_cleared", cacheStats });
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      post({ type: "load_cancelled" });
      return;
    }
    post({
      type: "error",
      jobId: msg.jobId || null,
      action: msg.type,
      message: err?.message || String(err),
    });
  }
};
