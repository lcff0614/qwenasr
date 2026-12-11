/* Classic Web Worker running Kuromoji Japanese morphological analysis off the main thread. */

const KUROMOJI_SCRIPT = "https://cdn.jsdelivr.net/npm/kuromoji@0.1.2/build/kuromoji.js";
const KUROMOJI_DICT = "https://cdn.jsdelivr.net/npm/kuromoji@0.1.2/dict/";
const KANJI_RE = /[\u4e00-\u9fff\u3400-\u4dbf々〆ヵヶ]/;

let tokenizer = null;
let initPromise = null;

function katakanaToHiragana(str) {
  if (!str) return "";
  let out = "";
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    out += code >= 0x30a1 && code <= 0x30f6 ? String.fromCharCode(code - 0x60) : str[i];
  }
  return out;
}

function splitOkurigana(surface, reading) {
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

function ensureTokenizer() {
  if (tokenizer) return Promise.resolve(tokenizer);
  if (initPromise) return initPromise;

  initPromise = new Promise((resolve, reject) => {
    try {
      importScripts(KUROMOJI_SCRIPT);
      if (!self.kuromoji) {
        reject(new Error("kuromoji unavailable"));
        return;
      }
      self.kuromoji.builder({ dicPath: KUROMOJI_DICT }).build((err, tok) => {
        if (err) {
          reject(err);
          return;
        }
        tokenizer = tok;
        resolve(tok);
      });
    } catch (err) {
      reject(err);
    }
  });
  return initPromise;
}

self.onmessage = async (event) => {
  const { id, text } = event.data || {};
  const cleaned = String(text || "").trim();
  if (!cleaned) {
    self.postMessage({ id, tokens: [], reading: "" });
    return;
  }
  try {
    const tok = await ensureTokenizer();
    const raw = tok.tokenize(cleaned);
    const out = [];
    for (const item of raw) {
      const surface = item.surface_form || "";
      if (!surface) continue;
      if (KANJI_RE.test(surface) && item.reading && item.reading !== "*") {
        out.push(...splitOkurigana(surface, katakanaToHiragana(item.reading)));
      } else {
        out.push({ surface, reading: surface, is_kanji: false });
      }
    }
    const reading = out.map((t) => (t.is_kanji ? t.reading : t.surface)).join("");
    self.postMessage({ id, tokens: out, reading });
  } catch (err) {
    self.postMessage({
      id,
      tokens: [{ surface: cleaned, reading: cleaned, is_kanji: false }],
      reading: cleaned,
      error: err?.message || String(err),
    });
  }
};
