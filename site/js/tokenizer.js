/**
 * Qwen3-ASR ONNX layout-v2 prompt builder & GPT-2 byte-level BPE decoder.
 * Reads all token constants dynamically from the model repo's prompt_config.json,
 * supporting both Qwen3-ASR-0.6B-ONNX and Qwen3-ASR-1.7B-ONNX unchanged.
 */

const convOut = (t) => Math.floor((t + 1) / 2);

/**
 * Compute number of audio encoder output tokens for T mel frames.
 */
export function audioTokenCount(melFrames, audioTokensCfg = { conv_window: 100, tokens_per_window: 13 }) {
  const convWindow = audioTokensCfg?.conv_window || 100;
  const perWindow = audioTokensCfg?.tokens_per_window || 13;
  const remainder = melFrames % convWindow;
  return convOut(convOut(convOut(remainder))) + Math.floor(melFrames / convWindow) * perWindow;
}

const LANG_MAP = {
  japanese: "ja",
  ja: "ja",
  jp: "ja",
  chinese: "zh",
  zh: "zh",
  english: "en",
  en: "en",
  korean: "ko",
  ko: "ko",
  cantonese: "yue",
  yue: "yue",
};

/**
 * Normalize UI language value to a key in prompt_config.json's language_prefix_ids.
 */
export function normalizeLangKey(lang, promptConfig) {
  if (!lang || lang === "auto") return null;
  const lower = String(lang).trim().toLowerCase();
  const mapped = LANG_MAP[lower] || lower.split(/[-_]/)[0];
  const table = promptConfig?.language_prefix_ids || {};
  return mapped in table ? mapped : null;
}

/**
 * Build prompt token IDs:
 * prefix_ids + nAudio * audio_pad_id + suffix_ids + optional language_prefix_ids[langKey]
 */
export function buildPromptIds(nAudio, promptConfig, lang) {
  const p = promptConfig.prompt;
  const ids = [...p.prefix_ids];
  const audioStart = ids.length;
  for (let i = 0; i < nAudio; i++) {
    ids.push(p.audio_pad_id);
  }
  ids.push(...p.suffix_ids);

  const langKey = normalizeLangKey(lang, promptConfig);
  const forcedIds = langKey ? promptConfig.language_prefix_ids[langKey] : null;
  if (forcedIds && forcedIds.length > 0) {
    ids.push(...forcedIds);
  }
  return {
    ids,
    audioStart,
    forced: Boolean(forcedIds && forcedIds.length > 0),
    langKey,
  };
}

/**
 * Strip EOS tokens and split off any `language <Name><asr_text>` prefix.
 */
export function splitGeneratedIds(ids, promptConfig) {
  const eos = new Set(promptConfig.prompt.eos_ids || [151643, 151645]);
  const asrTextId = promptConfig.prompt.asr_text_id ?? 151704;
  const body = ids.filter((id) => !eos.has(id));
  const cut = body.indexOf(asrTextId);
  if (cut < 0) {
    return { prefixIds: [], textIds: body, hadPrefix: false };
  }
  return {
    prefixIds: body.slice(0, cut),
    textIds: body.slice(cut + 1),
    hadPrefix: true,
  };
}

function buildCharToByteMap() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b); // '!'..'~'
  for (let b = 0xa1; b <= 0xac; b++) bs.push(b);
  for (let b = 0xae; b <= 0xff; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  for (let i = 0; i < bs.length; i++) {
    map.set(String.fromCharCode(cs[i]), bs[i]);
  }
  return map;
}

/**
 * Create a fast byte-level BPE decoder from a parsed Hugging Face tokenizer.json object.
 */
export function createBpeDecoder(tokenizerJson) {
  const vocab = tokenizerJson?.model?.vocab || {};
  const idToToken = [];
  for (const [tok, id] of Object.entries(vocab)) {
    idToToken[id] = tok;
  }

  const special = new Map();
  for (const item of tokenizerJson?.added_tokens || []) {
    special.set(item.id, item.content);
  }

  const charToByte = buildCharToByteMap();
  const td = new TextDecoder("utf-8", { fatal: false });

  return {
    decode(ids, { skipSpecial = true } = {}) {
      const bytes = [];
      let out = "";
      const flush = () => {
        if (bytes.length > 0) {
          out += td.decode(new Uint8Array(bytes));
          bytes.length = 0;
        }
      };

      for (const id of ids) {
        if (special.has(id)) {
          flush();
          if (!skipSpecial) out += special.get(id);
          continue;
        }
        const tok = idToToken[id];
        if (tok === undefined) {
          flush();
          continue;
        }
        for (const ch of tok) {
          const b = charToByte.get(ch);
          if (b === undefined) {
            flush();
            out += ch;
          } else {
            bytes.push(b);
          }
        }
      }
      flush();
      return out;
    },
  };
}
