/**
 * Pure-browser persistence: IndexedDB for lecture sessions + localStorage for settings.
 * Zero server required — every class note stays private on the user's device.
 */

const DB_NAME = "kotosub_webgpu_db";
const DB_VERSION = 1;
const STORE_SESSIONS = "sessions";
const SETTINGS_KEY = "kotosub_webgpu_settings_v1";

export const MODEL_PRESETS = [
  {
    id: "jiangzhuo9357/Qwen3-ASR-1.7B-ONNX",
    shortName: "Qwen3-ASR-1.7B (WebGPU)",
    badge: "日语高精度推荐",
    downloadSize: "约 1.9 GB (q4f16)",
    memoryReq: "推荐 16GB+ 内存 (M1/M2/M3/M4)",
    desc: "日语识别错误率较 0.6B 减半，专有名词与汉字准确率大幅领先，M3/M4 Chrome 上约 9x 实时速度。",
  },
  {
    id: "jiangzhuo9357/Qwen3-ASR-0.6B-ONNX",
    shortName: "Qwen3-ASR-0.6B (WebGPU)",
    badge: "轻量快启",
    downloadSize: "约 0.85 GB (q4f16)",
    memoryReq: "8GB 内存笔记本也能流畅运行",
    desc: "下载更快、显存占用更低，适合首次快速体验或 8GB 内存设备长时间上课。",
  },
];

export const MIRROR_PRESETS = [
  { id: "https://huggingface.co", label: "Hugging Face 官方源 (huggingface.co)" },
  { id: "https://hf-mirror.com", label: "HF-Mirror 国内加速镜像 (hf-mirror.com)" },
];

export const DEFAULT_SETTINGS = {
  modelId: "jiangzhuo9357/Qwen3-ASR-1.7B-ONNX",
  mirrorOrigin: "https://huggingface.co",
  variant: "auto", // auto | q4f16 | q4
  language: "Japanese",
  silenceCommitSec: 0.9,
  vadThreshold: 0.009,
  maxUtteranceSec: 13.0,
  furiganaEnabled: true,
  fontSize: 22,
  theme: "light",
  translationEnabled: false,
  translationBaseUrl: "http://localhost:11434/v1",
  translationApiKey: "",
  translationModel: "qwen2.5:7b",
  translationTargetLang: "简体中文",
};

export function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings) {
  const merged = { ...DEFAULT_SETTINGS, ...settings };
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(merged));
  } catch {
    // Ignore storage quota errors
  }
  return merged;
}

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_SESSIONS)) {
        const store = db.createObjectStore(STORE_SESSIONS, { keyPath: "id" });
        store.createIndex("updated_at", "updated_at", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function saveSessionToDb(session) {
  const db = await openDb();
  const copy = { ...session, updated_at: new Date().toISOString() };
  if (copy.segments && copy.segments.length > 0) {
    copy.duration = Math.max(copy.duration || 0, ...copy.segments.map((s) => s.end || 0));
  }
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_SESSIONS, "readwrite");
    tx.objectStore(STORE_SESSIONS).put(copy);
    tx.oncomplete = () => resolve(copy);
    tx.onerror = () => reject(tx.error);
  });
}

export async function getSessionFromDb(id) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_SESSIONS, "readonly");
    const req = tx.objectStore(STORE_SESSIONS).get(id);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

export async function listSessionsFromDb(query = "") {
  const db = await openDb();
  const all = await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_SESSIONS, "readonly");
    const req = tx.objectStore(STORE_SESSIONS).getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });

  const q = String(query || "").trim().toLowerCase();
  const filtered = q
    ? all.filter((s) => {
        const hay = [
          s.title || "",
          ...(s.segments || []).map((seg) => `${seg.text || ""} ${seg.note || ""}`),
        ]
          .join(" ")
          .toLowerCase();
        return hay.includes(q);
      })
    : all;

  filtered.sort((a, b) => String(b.updated_at || "").localeCompare(String(a.updated_at || "")));
  return filtered;
}

export async function deleteSessionFromDb(id) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_SESSIONS, "readwrite");
    tx.objectStore(STORE_SESSIONS).delete(id);
    tx.oncomplete = () => resolve(true);
    tx.onerror = () => reject(tx.error);
  });
}
