/**
 * Browser audio capture (Mic / BlackHole / Tab Audio) + pure-browser audio/video file decoder.
 * Uses relative URL for AudioWorklet so it works under GitHub Pages subpaths (/qwenasr/).
 */

export async function listAudioInputDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
    return [];
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter((d) => d.kind === "audioinput")
      .map((d, idx) => ({
        deviceId: d.deviceId,
        label: d.label || `麦克风设备 ${idx + 1}`,
      }));
  } catch {
    return [];
  }
}

/**
 * Decode any browser-supported audio/video file (MP3/M4A/WAV/OGG/MP4/WebM)
 * completely client-side into 16kHz mono Float32Array PCM.
 */
export async function decodeAudioFileTo16k(file) {
  const arrayBuf = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
    const targetRate = 16000;
    const targetLen = Math.max(1, Math.ceil(decoded.duration * targetRate));
    const offline = new OfflineAudioContext(1, targetLen, targetRate);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return {
      pcm: new Float32Array(rendered.getChannelData(0)),
      duration: decoded.duration,
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}

export class AudioCaptureManager {
  constructor({ onPCM, onLevel, onEnded }) {
    this.onPCM = onPCM;
    this.onLevel = onLevel;
    this.onEnded = onEnded;
    this.audioCtx = null;
    this.stream = null;
    this.sourceNode = null;
    this.workletNode = null;
    this.scriptNode = null;
    this.silentGain = null;
    this.active = false;
  }

  async start({ mode = "mic", deviceId = "" }) {
    if (this.active) {
      await this.stop();
    }

    if (!navigator.mediaDevices) {
      throw new Error("当前浏览器不支持音频采集，请使用 HTTPS 或 Chrome / Edge 访问。");
    }

    if (mode === "tab") {
      if (!navigator.mediaDevices.getDisplayMedia) {
        throw new Error("当前浏览器不支持共享标签页音频，请改用桌面版 Chrome / Edge。");
      }
      this.stream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });

      const audioTracks = this.stream.getAudioTracks();
      if (audioTracks.length === 0) {
        this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
        throw new Error("未检测到共享音频轨道，请在弹窗中勾选「同时共享标签页音频」。");
      }

      this.stream.getVideoTracks().forEach((track) => track.stop());
      audioTracks[0].addEventListener("ended", () => {
        if (this.active && this.onEnded) {
          this.onEnded();
        }
      });
    } else {
      const audioConstraints = {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: true,
        autoGainControl: true,
      };
      if (deviceId) {
        audioConstraints.deviceId = { exact: deviceId };
      }
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.audioCtx = new AudioCtx();
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }

    this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);
    this.silentGain = this.audioCtx.createGain();
    this.silentGain.gain.value = 0;
    this.silentGain.connect(this.audioCtx.destination);

    if (this.audioCtx.audioWorklet) {
      try {
        const workletUrl = new URL("./audio-processor.js", import.meta.url).href;
        await this.audioCtx.audioWorklet.addModule(workletUrl);
        this.workletNode = new AudioWorkletNode(this.audioCtx, "pcm-16k-processor");
        this.workletNode.port.onmessage = (event) => {
          if (!this.active) return;
          const { pcm, rms } = event.data;
          if (this.onLevel) this.onLevel(rms);
          if (this.onPCM && pcm) this.onPCM(pcm, rms);
        };
        this.sourceNode.connect(this.workletNode);
        this.workletNode.connect(this.silentGain);
        this.active = true;
        return;
      } catch (err) {
        console.warn("AudioWorklet fallback to ScriptProcessor:", err);
      }
    }

    this._setupFallbackProcessor();
    this.active = true;
  }

  _setupFallbackProcessor() {
    const bufferSize = 4096;
    const inRate = this.audioCtx.sampleRate;
    const targetRate = 16000;
    const ratio = inRate / targetRate;
    const pending = [];

    this.scriptNode = this.audioCtx.createScriptProcessor(bufferSize, 1, 1);
    this.scriptNode.onaudioprocess = (ev) => {
      if (!this.active) return;
      const input = ev.inputBuffer.getChannelData(0);
      const outLen = Math.floor(input.length / ratio);
      const down = new Float32Array(outLen);
      let sumSq = 0;
      for (let i = 0; i < outLen; i++) {
        const srcIdx = i * ratio;
        const idx0 = Math.floor(srcIdx);
        const idx1 = Math.min(idx0 + 1, input.length - 1);
        const frac = srcIdx - idx0;
        const val = input[idx0] + (input[idx1] - input[idx0]) * frac;
        down[i] = val;
        sumSq += val * val;
      }
      const rms = outLen > 0 ? Math.sqrt(sumSq / outLen) : 0;
      if (this.onLevel) this.onLevel(rms);

      pending.push(down);
      const total = pending.reduce((acc, arr) => acc + arr.length, 0);
      if (total >= 4000) {
        const merged = new Float32Array(total);
        let offset = 0;
        for (const chunk of pending) {
          merged.set(chunk, offset);
          offset += chunk.length;
        }
        pending.length = 0;
        if (this.onPCM) this.onPCM(merged, rms);
      }
    };

    this.sourceNode.connect(this.scriptNode);
    this.scriptNode.connect(this.silentGain);
  }

  async stop() {
    this.active = false;
    try {
      if (this.workletNode) {
        this.workletNode.port.onmessage = null;
        this.workletNode.disconnect();
      }
      if (this.scriptNode) {
        this.scriptNode.onaudioprocess = null;
        this.scriptNode.disconnect();
      }
      if (this.sourceNode) this.sourceNode.disconnect();
      if (this.silentGain) this.silentGain.disconnect();
      if (this.stream) {
        this.stream.getTracks().forEach((t) => t.stop());
      }
      if (this.audioCtx) {
        await this.audioCtx.close();
      }
    } catch {
      // Ignore cleanup errors
    } finally {
      this.workletNode = null;
      this.scriptNode = null;
      this.sourceNode = null;
      this.silentGain = null;
      this.stream = null;
      this.audioCtx = null;
    }
  }
}
