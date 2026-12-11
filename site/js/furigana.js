/**
 * Pure-browser Japanese Furigana engine using Kuromoji (loaded lazily from jsDelivr CDN).
 * Strips shared Hiragana prefix/suffix okurigana so only Kanji receives <rt> readings.
 * Example: 食べる -> 食(た) + べる, お帰り -> お + 帰(かえ) + り.
 */

const KUROMOJI_SCRIPT = "https://cdn.jsdelivr.net/npm/kuromoji@0.1.2/build/kuromoji.js";
const KUROMOJI_DICT = "https://cdn.jsdelivr.net/npm/kuromoji@0.1.2/dict/";
const KANJI_RE = /[\u4e00-\u9fff\u3400-\u4dbf々〆ヵヶ]/;

let tokenizerPromise = null;
let tokenizerReady = null;
let loadStatus = "idle"; // idle | loading | ready | unavailable

export function katakanaToHiragana(str) {
  if (!str) return "";
  let out = "";
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    if (code >= 0x30a1 && code <= 0x30f6) {
      out += String.fromCharCode(code - 0x60);
    } else {
      out += str[i];
    }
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

function loadScriptOnce(src) {
  return new Promise((resolve, reject) => {
    if (window.kuromoji) {
      resolve(window.kuromoji);
      return;
    }
    const s = document.createElement("script");
    s.src = src;
    s.async = true;
    s.onload = () => (window.kuromoji ? resolve(window.kuromoji) : reject(new Error("kuromoji load failed")));
    s.onerror = () => reject(new Error("kuromoji CDN unavailable"));
    document.head.appendChild(s);
  });
}

/**
 * Lazily initialize Kuromoji Japanese dictionary in the background (cached by browser).
 */
export function initFuriganaEngine() {
  if (tokenizerPromise) return tokenizerPromise;
  loadStatus = "loading";
  tokenizerPromise = loadScriptOnce(KUROMOJI_SCRIPT)
    .then(
      (kuromoji) =>
        new Promise((resolve, reject) => {
          kuromoji.builder({ dicPath: KUROMOJI_DICT }).build((err, tokenizer) => {
            if (err) {
              loadStatus = "unavailable";
              reject(err);
              return;
            }
            tokenizerReady = tokenizer;
            loadStatus = "ready";
            resolve(tokenizer);
          });
        })
    )
    .catch((err) => {
      loadStatus = "unavailable";
      console.warn("Furigana dictionary unavailable, falling back to plain Japanese:", err);
      return null;
    });
  return tokenizerPromise;
}

export function getFuriganaStatus() {
  return loadStatus;
}

export function tokenizeFuriganaSync(text) {
  const cleaned = String(text || "").trim();
  if (!cleaned) return [];
  if (!tokenizerReady) {
    return [{ surface: cleaned, reading: cleaned, is_kanji: false }];
  }

  const raw = tokenizerReady.tokenize(cleaned);
  const out = [];
  for (const item of raw) {
    const surface = item.surface_form || "";
    if (!surface) continue;
    if (KANJI_RE.test(surface) && item.reading && item.reading !== "*") {
      const hira = katakanaToHiragana(item.reading);
      out.push(...splitOkurigana(surface, hira));
    } else {
      out.push({ surface, reading: surface, is_kanji: false });
    }
  }
  return out;
}

export async function tokenizeFuriganaAsync(text) {
  if (!tokenizerReady && loadStatus !== "unavailable") {
    await initFuriganaEngine();
  }
  return tokenizeFuriganaSync(text);
}

export function toPlainReadingSync(text) {
  const tokens = tokenizeFuriganaSync(text);
  return tokens.map((t) => (t.is_kanji ? t.reading : t.surface)).join("");
}
