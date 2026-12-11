/**
 * Non-blocking Japanese Furigana client communicating with furigana-worker.js.
 * Loads Kuromoji dictionary lazily inside a background Web Worker ONLY when needed,
 * guaranteeing 0ms main-thread lag on initial page load.
 */

const KANJI_RE = /[\u4e00-\u9fff\u3400-\u4dbf々〆ヵヶ]/;

let worker = null;
let workerFailed = false;
let reqSeq = 0;
const pending = new Map();
const tokenCache = new Map();

export function katakanaToHiragana(str) {
  if (!str) return "";
  let out = "";
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    out += code >= 0x30a1 && code <= 0x30f6 ? String.fromCharCode(code - 0x60) : str[i];
  }
  return out;
}

export function splitOkurigana(surface, reading) {
  if (!surface) return [];
  if (!KANJI_RE.test(surface) || !reading || surface === reading) {
    return [{ surface, reading: reading || surface, is_kanji: false }];
  }
  let prefixLen = 0;
  const maxPrefix = Math.min(surface.length, reading.length);
  while (
    prefixLen < maxPrefix &&
    surface[prefixLen] === reading[prefixLen] &&
    !KANJI_RE.test(surface[prefixLen])
  ) {
    prefixLen++;
  }
  let suffixLen = 0;
  const maxSuffix = Math.min(surface.length - prefixLen, reading.length - prefixLen);
  while (
    suffixLen < maxSuffix &&
    surface[surface.length - 1 - suffixLen] === reading[reading.length - 1 - suffixLen] &&
    !KANJI_RE.test(surface[surface.length - 1 - suffixLen])
  ) {
    suffixLen++;
  }
  const tokens = [];
  if (prefixLen > 0) {
    const pref = surface.slice(0, prefixLen);
    tokens.push({ surface: pref, reading: pref, is_kanji: false });
  }
  const coreS = surface.slice(prefixLen, suffixLen > 0 ? surface.length - suffixLen : undefined);
  const coreR = reading.slice(prefixLen, suffixLen > 0 ? reading.length - suffixLen : undefined);
  if (coreS) {
    const isK = KANJI_RE.test(coreS) && Boolean(coreR) && coreS !== coreR;
    tokens.push({ surface: coreS, reading: isK ? coreR : coreS, is_kanji: isK });
  }
  if (suffixLen > 0) {
    const suff = surface.slice(surface.length - suffixLen);
    tokens.push({ surface: suff, reading: suff, is_kanji: false });
  }
  return tokens;
}

function getWorker() {
  if (worker || workerFailed || typeof Worker === "undefined") return worker;
  try {
    const url = new URL("./furigana-worker.js", import.meta.url);
    worker = new Worker(url); // classic worker for importScripts()
    worker.onmessage = (ev) => {
      const { id, tokens, reading } = ev.data || {};
      const entry = pending.get(id);
      if (entry) {
        pending.delete(id);
        tokenCache.set(entry.text, { tokens, reading });
        if (tokenCache.size > 500) {
          const firstKey = tokenCache.keys().next().value;
          tokenCache.delete(firstKey);
        }
        entry.resolve({ tokens, reading });
      }
    };
    worker.onerror = () => {
      workerFailed = true;
      for (const [, entry] of pending) {
        entry.resolve({
          tokens: [{ surface: entry.text, reading: entry.text, is_kanji: false }],
          reading: entry.text,
        });
      }
      pending.clear();
    };
  } catch {
    workerFailed = true;
  }
  return worker;
}

/**
 * Synchronous fast fallback (returns cached tokens if available, else plain text).
 */
export function tokenizeFuriganaSync(text) {
  const cleaned = String(text || "").trim();
  if (!cleaned) return [];
  const cached = tokenCache.get(cleaned);
  if (cached) return cached.tokens;
  return [{ surface: cleaned, reading: cleaned, is_kanji: false }];
}

/**
 * Non-blocking async Furigana annotation executed inside furigana-worker.js.
 */
export function tokenizeFuriganaAsync(text) {
  const cleaned = String(text || "").trim();
  if (!cleaned) return Promise.resolve([]);
  const cached = tokenCache.get(cleaned);
  if (cached) return Promise.resolve(cached.tokens);

  if (!KANJI_RE.test(cleaned)) {
    const plain = [{ surface: cleaned, reading: cleaned, is_kanji: false }];
    tokenCache.set(cleaned, { tokens: plain, reading: cleaned });
    return Promise.resolve(plain);
  }

  const w = getWorker();
  if (!w) {
    return Promise.resolve([{ surface: cleaned, reading: cleaned, is_kanji: false }]);
  }

  return new Promise((resolve) => {
    const id = ++reqSeq;
    const timer = setTimeout(() => {
      if (pending.has(id)) {
        pending.delete(id);
        resolve([{ surface: cleaned, reading: cleaned, is_kanji: false }]);
      }
    }, 15000);
    pending.set(id, {
      text: cleaned,
      resolve: (res) => {
        clearTimeout(timer);
        resolve(res.tokens);
      },
    });
    w.postMessage({ id, text: cleaned });
  });
}

export async function toPlainReadingAsync(text) {
  const cleaned = String(text || "").trim();
  if (!cleaned) return "";
  const tokens = await tokenizeFuriganaAsync(cleaned);
  return tokens.map((t) => (t.is_kanji ? t.reading : t.surface)).join("");
}
