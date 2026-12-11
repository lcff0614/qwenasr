/**
 * Whisper / Qwen3-ASR compatible 128-bin Log-Mel spectrogram extractor in pure JS.
 * Matches torch.stft(n_fft=400, hop_length=160, periodic Hann, center=True, reflect pad),
 * power spectrum, Slaney mel filterbank (128 x 201), log10(max(x, 1e-10)),
 * dynamic range clamp (max - 8), (x + 4) / 4, last frame dropped.
 */

export const SAMPLE_RATE = 16000;
const N_FFT = 400;
const HOP = 160;
const N_FREQS = N_FFT / 2 + 1; // 201

let dftTablesCache = null;

function getDftTables() {
  if (dftTablesCache) return dftTablesCache;
  const cos = new Float32Array(N_FREQS * N_FFT);
  const sin = new Float32Array(N_FREQS * N_FFT);
  for (let k = 0; k < N_FREQS; k++) {
    const base = k * N_FFT;
    const step = (2 * Math.PI * k) / N_FFT;
    for (let n = 0; n < N_FFT; n++) {
      const a = step * n;
      cos[base + n] = Math.cos(a);
      sin[base + n] = Math.sin(a);
    }
  }
  const win = new Float32Array(N_FFT);
  for (let n = 0; n < N_FFT; n++) {
    win[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT);
  }
  dftTablesCache = { cos, sin, win };
  return dftTablesCache;
}

/**
 * Flatten mel_filters.json ({ n_mels, n_freqs, data: number[][] }) once for fast matrix multiply.
 */
export function prepareMelFilterbank(filtersJson) {
  const nMels = filtersJson.n_mels || filtersJson.data.length;
  const nFreqs = filtersJson.n_freqs || N_FREQS;
  const flat = new Float32Array(nMels * nFreqs);
  for (let m = 0; m < nMels; m++) {
    const row = filtersJson.data[m];
    const base = m * nFreqs;
    for (let k = 0; k < nFreqs; k++) {
      flat[base + k] = row[k];
    }
  }
  return { nMels, nFreqs, flat };
}

/**
 * Compute log-mel spectrogram laid out as [nMels, T] Float32Array.
 */
export function computeLogMel(audio, filterbank) {
  const { cos, sin, win } = getDftTables();
  const { nMels, nFreqs, flat } = filterbank;
  const pad = N_FFT / 2;
  const L = audio.length;

  // Center reflect padding (clamped safely for very short clips)
  const padded = new Float32Array(L + 2 * pad);
  for (let i = 0; i < pad; i++) {
    const src = L > 1 ? Math.min(L - 1, pad - i) : 0;
    padded[i] = audio[src];
  }
  padded.set(audio, pad);
  for (let i = 0; i < pad; i++) {
    const src = L > 1 ? Math.max(0, L - 2 - i) : 0;
    padded[pad + L + i] = audio[src];
  }

  const nFrames = 1 + Math.floor((padded.length - N_FFT) / HOP);
  const T = Math.max(1, nFrames - 1); // drop last frame to match WhisperFeatureExtractor
  const out = new Float32Array(nMels * T);
  const frame = new Float32Array(N_FFT);
  const power = new Float32Array(nFreqs);

  let gmax = -Infinity;

  for (let t = 0; t < T; t++) {
    const off = t * HOP;
    for (let n = 0; n < N_FFT; n++) {
      frame[n] = padded[off + n] * win[n];
    }
    for (let k = 0; k < nFreqs; k++) {
      let re = 0;
      let im = 0;
      const base = k * N_FFT;
      for (let n = 0; n < N_FFT; n++) {
        const x = frame[n];
        re += x * cos[base + n];
        im -= x * sin[base + n];
      }
      power[k] = re * re + im * im;
    }
    for (let m = 0; m < nMels; m++) {
      let acc = 0;
      const fbase = m * nFreqs;
      for (let k = 0; k < nFreqs; k++) {
        acc += flat[fbase + k] * power[k];
      }
      const v = Math.log10(acc > 1e-10 ? acc : 1e-10);
      out[m * T + t] = v;
      if (v > gmax) gmax = v;
    }
  }

  const floor = gmax - 8.0;
  for (let i = 0; i < out.length; i++) {
    const clamped = out[i] > floor ? out[i] : floor;
    out[i] = (clamped + 4.0) * 0.25;
  }

  return { data: out, nMels, T };
}

/**
 * Split long 16kHz PCM audio into chunks around low-energy pause points (for file transcription).
 */
export function splitAudioAtPauses(pcm, { targetSec = 18, minSec = 8, maxSec = 24 } = {}) {
  const totalSamples = pcm.length;
  const maxSamples = Math.floor(maxSec * SAMPLE_RATE);
  const targetSamples = Math.floor(targetSec * SAMPLE_RATE);
  const minSamples = Math.floor(minSec * SAMPLE_RATE);

  if (totalSamples <= maxSamples) {
    return [{ start: 0, end: totalSamples / SAMPLE_RATE, pcm }];
  }

  const chunks = [];
  let cursor = 0;
  const winSize = Math.floor(0.1 * SAMPLE_RATE); // 100ms RMS window

  while (cursor < totalSamples) {
    const remaining = totalSamples - cursor;
    if (remaining <= maxSamples) {
      chunks.push({
        start: cursor / SAMPLE_RATE,
        end: totalSamples / SAMPLE_RATE,
        pcm: pcm.subarray(cursor, totalSamples),
      });
      break;
    }

    // Search for quietest 100ms window between minSamples and maxSamples
    const searchStart = cursor + minSamples;
    const searchEnd = Math.min(totalSamples - winSize, cursor + maxSamples);
    let bestCut = Math.min(totalSamples, cursor + targetSamples);
    let bestScore = Infinity;

    for (let pos = searchStart; pos < searchEnd; pos += winSize) {
      let sumSq = 0;
      for (let i = 0; i < winSize; i++) {
        const s = pcm[pos + i];
        sumSq += s * s;
      }
      const rms = Math.sqrt(sumSq / winSize);
      // Lightly bias toward targetSec while strongly preferring quiet pauses
      const distPenalty = Math.abs(pos - (cursor + targetSamples)) / maxSamples;
      const score = rms * 10 + distPenalty * 0.02;
      if (score < bestScore) {
        bestScore = score;
        bestCut = pos + Math.floor(winSize / 2);
      }
    }

    chunks.push({
      start: cursor / SAMPLE_RATE,
      end: bestCut / SAMPLE_RATE,
      pcm: pcm.subarray(cursor, bestCut),
    });
    cursor = bestCut;
  }

  return chunks;
}
