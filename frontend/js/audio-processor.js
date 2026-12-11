/**
 * AudioWorkletProcessor that downsamples incoming browser audio (typically 48kHz / 44.1kHz)
 * to 16kHz mono float32 PCM and posts ~250ms chunks + RMS level to the main thread.
 */
class PCM16kProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.chunkSamples = 4000; // 250ms at 16kHz
    this.outBuffer = new Float32Array(this.chunkSamples);
    this.outIndex = 0;
    this.ratio = sampleRate / this.targetRate;
    this.resamplePos = 0;
    this.prevSample = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;

    const ch0 = input[0];
    if (!ch0 || ch0.length === 0) return true;
    const ch1 = input.length > 1 ? input[1] : null;
    const len = ch0.length;

    // Mix down to mono
    const mono = new Float32Array(len);
    if (ch1) {
      for (let i = 0; i < len; i++) {
        mono[i] = 0.5 * (ch0[i] + ch1[i]);
      }
    } else {
      mono.set(ch0);
    }

    // Linear interpolation resampler to 16kHz
    let pos = this.resamplePos;
    while (pos < len) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx === 0 ? this.prevSample : mono[idx - 1];
      const s1 = mono[idx];
      const sample = s0 + (s1 - s0) * frac;

      this.outBuffer[this.outIndex++] = sample;
      if (this.outIndex >= this.chunkSamples) {
        let sumSq = 0;
        for (let k = 0; k < this.chunkSamples; k++) {
          sumSq += this.outBuffer[k] * this.outBuffer[k];
        }
        const rms = Math.sqrt(sumSq / this.chunkSamples);
        const packet = this.outBuffer.slice(0);
        this.port.postMessage({ pcm: packet, rms }, [packet.buffer]);
        this.outIndex = 0;
      }
      pos += this.ratio;
    }

    this.resamplePos = pos - len;
    this.prevSample = mono[len - 1];
    return true;
  }
}

registerProcessor("pcm-16k-processor", PCM16kProcessor);
