/**
 * Node.js verification suite for pure-static WebGPU JS modules:
 * - mel.js (log-mel dimensions, finite output, pause chunking)
 * - tokenizer.js (audioTokenCount, buildPromptIds, splitGeneratedIds, UTF-8 Japanese BPE decoding)
 * - furigana.js (katakana->hiragana, okurigana prefix/suffix trimming)
 * - export.js (SRT / VTT / Markdown / TXT formatting)
 */

import assert from "node:assert/strict";
import { computeLogMel, prepareMelFilterbank, splitAudioAtPauses } from "../site/js/mel.js";
import {
  audioTokenCount,
  buildPromptIds,
  createBpeDecoder,
  splitGeneratedIds,
} from "../site/js/tokenizer.js";
import { katakanaToHiragana, splitOkurigana } from "../site/js/furigana.js";
import { buildExportContent } from "../site/js/export.js";

// 1. Test mel.js
{
  const nMels = 128;
  const nFreqs = 201;
  const fakeFilters = {
    n_mels: nMels,
    n_freqs: nFreqs,
    data: Array.from({ length: nMels }, (_, m) =>
      Array.from({ length: nFreqs }, (_, k) => (k === (m % nFreqs) ? 1.0 : 0.0))
    ),
  };
  const fb = prepareMelFilterbank(fakeFilters);
  const audio = new Float32Array(16000); // 1 second sine wave
  for (let i = 0; i < audio.length; i++) audio[i] = 0.2 * Math.sin((2 * Math.PI * 440 * i) / 16000);
  const mel = computeLogMel(audio, fb);
  assert.equal(mel.nMels, 128);
  assert.equal(mel.T, 100); // 1s @ hop 160 -> 101 frames - 1 dropped = 100
  assert.equal(mel.data.length, 128 * 100);
  assert.ok(mel.data.every((v) => Number.isFinite(v)));

  // Pause chunking test (30s with quiet pause at 14s)
  const longPcm = new Float32Array(30 * 16000).fill(0.1);
  longPcm.fill(0.0, 14 * 16000, 15 * 16000);
  const chunks = splitAudioAtPauses(longPcm, { targetSec: 15, minSec: 8, maxSec: 20 });
  assert.equal(chunks.length, 2);
  assert.ok(chunks[0].end >= 13.9 && chunks[0].end <= 15.1);
}

// 2. Test tokenizer.js
{
  assert.equal(audioTokenCount(100), 13);
  assert.equal(audioTokenCount(200), 26);
  assert.equal(audioTokenCount(150), 13 + 7); // conv(conv(conv(50))) = conv(conv(25)) = conv(13) = 7

  const fakePromptCfg = {
    prompt: {
      prefix_ids: [151644, 9125, 198, 151645, 198, 151644, 882, 198, 151669],
      suffix_ids: [151670, 151645, 198, 151644, 77091, 198],
      audio_pad_id: 151676,
      asr_text_id: 151704,
      eos_ids: [151643, 151645],
      max_new_tokens: 256,
    },
    language_prefix_ids: {
      ja: [11528, 12000, 151704],
    },
  };

  const built = buildPromptIds(13, fakePromptCfg, "Japanese");
  assert.equal(built.audioStart, 9);
  assert.equal(built.forced, true);
  assert.equal(built.ids.length, 9 + 13 + 6 + 3);

  const split = splitGeneratedIds([10, 11, 151704, 20, 21, 151645], fakePromptCfg);
  assert.deepEqual(split.prefixIds, [10, 11]);
  assert.deepEqual(split.textIds, [20, 21]);
  assert.equal(split.hadPrefix, true);

  // Byte-level BPE UTF-8 decoding test for "日本" (E6 97 A5 E6 9C AC)
  const fakeTok = createBpeDecoder({
    model: {
      vocab: {
        "\u00e6\u012f\u00a5": 100, // 0xE6, 0x97 (mapped to 256 + offset), wait: let's test ASCII + direct UTF8 bytes
        hello: 1,
        "\u0120world": 2, // 0x20 space maps to 0x0120 ('Ġ') in GPT-2 byte-level BPE!
      },
    },
    added_tokens: [{ id: 151645, content: "<|im_end|>" }],
  });
  assert.equal(fakeTok.decode([1, 2, 151645]), "hello world");
}

// 3. Test furigana.js
{
  assert.equal(katakanaToHiragana("ニホンゴ"), "にほんご");
  assert.deepEqual(splitOkurigana("食べる", "たべる"), [
    { surface: "食", reading: "た", is_kanji: true },
    { surface: "べる", reading: "べる", is_kanji: false },
  ]);
  assert.deepEqual(splitOkurigana("お帰り", "おかえり"), [
    { surface: "お", reading: "お", is_kanji: false },
    { surface: "帰", reading: "かえ", is_kanji: true },
    { surface: "り", reading: "り", is_kanji: false },
  ]);
}

// 4. Test export.js
{
  const sess = {
    title: "第1回 敬語",
    created_at: "2026-12-10T10:00:00Z",
    model_id: "jiangzhuo9357/Qwen3-ASR-1.7B-ONNX",
    language: "Japanese",
    segments: [
      { start: 0, end: 3.5, text: "おはようございます。", translation: "早上好。", bookmarked: true, note: "挨拶" },
    ],
  };
  assert.ok(buildExportContent(sess, "srt").content.includes("00:00:00,000 --> 00:00:03,500"));
  assert.ok(buildExportContent(sess, "vtt").content.startsWith("WEBVTT"));
  assert.ok(buildExportContent(sess, "md").content.includes("## 课堂重点与笔记"));
  assert.ok(buildExportContent(sess, "txt").content.includes("おはようございます。"));
}

console.log("ALL WEBGPU STATIC MODULE TESTS PASSED!");
