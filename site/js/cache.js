/**
 * Persistent browser storage for multi-GB ONNX weights using OPFS (Origin Private File System)
 * with Cache API fallback. Streams downloads so the UI displays smooth progress & speed.
 */

const CACHE_DIR_NAME = "kotosub-qwen3-asr-v1";
const CACHE_API_NAME = "kotosub-qwen3-asr-weights-v1";

function sanitizeKey(repoId, fileName) {
  return `${repoId.replace(/[^a-zA-Z0-9._-]/g, "_")}__${fileName.replace(/[^a-zA-Z0-9._-]/g, "_")}`;
}

async function getOpfsRoot() {
  if (!navigator?.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(CACHE_DIR_NAME, { create: true });
  } catch {
    return null;
  }
}

export async function readCachedArrayBuffer(repoId, fileName) {
  const key = sanitizeKey(repoId, fileName);

  // 1. Try OPFS
  const dir = await getOpfsRoot();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(key, { create: false });
      const file = await fh.getFile();
      if (file.size > 0) {
        return await file.arrayBuffer();
      }
    } catch {
      // Cache miss
    }
  }

  // 2. Fallback to Cache API
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_API_NAME);
      const match = await cache.match(`https://kotosub.cache/${key}`);
      if (match) {
        return await match.arrayBuffer();
      }
    } catch {
      // Ignore
    }
  }

  return null;
}

async function writeCachedBytes(repoId, fileName, chunksOrBuffer) {
  const key = sanitizeKey(repoId, fileName);
  const blob =
    chunksOrBuffer instanceof ArrayBuffer || chunksOrBuffer instanceof Uint8Array
      ? new Blob([chunksOrBuffer])
      : new Blob(chunksOrBuffer);

  const dir = await getOpfsRoot();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(key, { create: true });
      const writable = await fh.createWritable();
      await writable.write(blob);
      await writable.close();
      return;
    } catch (err) {
      console.warn("OPFS write failed, falling back to Cache API:", err);
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_API_NAME);
      await cache.put(
        `https://kotosub.cache/${key}`,
        new Response(blob, {
          headers: { "Content-Type": "application/octet-stream" },
        })
      );
    } catch (err) {
      console.warn("Cache API write failed (continuing in RAM):", err);
    }
  }
}

/**
 * Fetch a model file from cache or download with streaming progress reporting.
 * Returns an ArrayBuffer.
 */
export async function fetchModelFile({
  baseUrl,
  repoId,
  fileName,
  onProgress,
  signal,
}) {
  const cached = await readCachedArrayBuffer(repoId, fileName);
  if (cached) {
    if (onProgress) {
      onProgress({
        fileName,
        loaded: cached.byteLength,
        total: cached.byteLength,
        fromCache: true,
        speedBps: 0,
      });
    }
    return cached;
  }

  const url = `${baseUrl.replace(/\/+$/, "")}/${fileName}`;
  if (onProgress) {
    onProgress({ fileName, loaded: 0, total: 0, fromCache: false, speedBps: 0 });
  }

  let resp;
  try {
    resp = await fetch(url, { mode: "cors", signal });
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    throw new Error(`无法连接 ${baseUrl} 下载 ${fileName}（如在国内请将下载源切换为 HF-Mirror 国内镜像）`);
  }
  if (!resp.ok) {
    throw new Error(`下载 ${fileName} 失败 (HTTP ${resp.status})`);
  }

  const total = parseInt(resp.headers.get("content-length") || "0", 10) || 0;

  if (!resp.body || !resp.body.getReader) {
    const buf = await resp.arrayBuffer();
    await writeCachedBytes(repoId, fileName, buf);
    if (onProgress) {
      onProgress({ fileName, loaded: buf.byteLength, total: buf.byteLength, fromCache: false, speedBps: 0 });
    }
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  const startTime = performance.now();
  let lastEmit = -1;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (onProgress && (lastEmit < 0 || now - lastEmit >= 100)) {
      lastEmit = now;
      const elapsedSec = Math.max(0.05, (now - startTime) / 1000);
      onProgress({
        fileName,
        loaded,
        total,
        fromCache: false,
        speedBps: loaded / elapsedSec,
      });
    }
  }

  // Merge chunks into one contiguous ArrayBuffer
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }

  if (onProgress) {
    const elapsedSec = Math.max(0.05, (performance.now() - startTime) / 1000);
    onProgress({
      fileName,
      loaded,
      total: total || loaded,
      fromCache: false,
      speedBps: loaded / elapsedSec,
    });
  }

  // Persist asynchronously to OPFS / Cache API
  await writeCachedBytes(repoId, fileName, merged);
  return merged.buffer;
}

export async function fetchModelJson({ baseUrl, repoId, fileName, signal }) {
  const buf = await fetchModelFile({ baseUrl, repoId, fileName, signal });
  const text = new TextDecoder("utf-8").decode(buf);
  return JSON.parse(text);
}

/**
 * Inspect total cached weight size in bytes across OPFS and Cache API (with safety timeout).
 */
export async function getCacheStats() {
  const work = (async () => {
    let totalBytes = 0;
    let fileCount = 0;

    const dir = await getOpfsRoot();
    if (dir && typeof dir.values === "function") {
      try {
        for await (const handle of dir.values()) {
          if (handle.kind === "file") {
            const f = await handle.getFile();
            totalBytes += f.size;
            fileCount++;
          }
        }
      } catch {
        // Ignore OPFS iteration errors
      }
    }

    if (fileCount === 0 && typeof caches !== "undefined") {
      try {
        const cache = await caches.open(CACHE_API_NAME);
        const keys = await cache.keys();
        fileCount = keys.length;
      } catch {
        // Ignore
      }
    }

    return { totalBytes, fileCount };
  })();

  const timeout = new Promise((resolve) =>
    setTimeout(() => resolve({ totalBytes: 0, fileCount: 0 }), 2000)
  );
  return Promise.race([work, timeout]);
}

/**
 * Delete all cached model weights from OPFS and Cache API.
 */
export async function clearModelCache() {
  const dir = await getOpfsRoot();
  if (dir) {
    try {
      const names = [];
      for await (const [name] of dir.entries()) {
        names.push(name);
      }
      for (const name of names) {
        await dir.removeEntry(name, { recursive: true });
      }
    } catch {
      // Ignore
    }
  }
  if (typeof caches !== "undefined") {
    try {
      await caches.delete(CACHE_API_NAME);
    } catch {
      // Ignore
    }
  }
}
