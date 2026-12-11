# KotoSub · ことば字幕（纯静态 WebGPU 零安装版）

打开网页即用的 **纯浏览器本地推理日语课堂字幕网站**，由 GitHub Pages 托管静态页面，直接通过浏览器 **WebGPU + ONNX Runtime Web** 从 Hugging Face 下载并本地缓存 **Qwen3-ASR-1.7B / 0.6B** 量化权重，**无需安装 Python、无需运行命令行、音频绝不上传服务器**。

- **在线访问地址**：`https://lcff0614.github.io/qwenasr/`
- **本地 MLX 原生版（M3 MacBook 满血版）**：见 `main` 分支

---

## 核心特性

- **100% 浏览器端本地 WebGPU 推理**
  - 内置 `jiangzhuo9357/Qwen3-ASR-1.7B-ONNX`（日语高精度推荐，约 1.9 GB）与 `jiangzhuo9357/Qwen3-ASR-0.6B-ONNX`（轻量快启，约 0.85 GB）两档模型。
  - 自动检测 GPU `shader-f16` 能力（macOS Metal / Windows D3D12 自动选 `q4f16`，Linux Vulkan 自动回退 `q4`），KV Cache 常驻 GPU 显存。
  - 支持 **Hugging Face 官方源** 与 **`hf-mirror.com` 国内加速镜像** 一键切换；权重下载一次后写入浏览器 **OPFS** 本地磁盘缓存，后续打开无需重新下载。
- **教室麦克风 & 网页网课双实时收音**
  - **线下教室**：选「麦克风 / BlackHole」，直接用 MacBook 内置麦克风收音（开启降噪与自动增益），VAD 智能检测老师停顿并自动送入 WebGPU 断句识别。
  - **线上网课（YouTube / B站 / 网页 Zoom）**：选「浏览器标签页音频」，零插件抓取课程标签页声音。
- **纯前端日语学习工具链**
  - **智能汉字假名注音（ふりがな）**：纯前端 `kuromoji` 分词 + 智能剥离送假名（如 `食べる` 仅在 `食` 上标注 `た`），快捷键 `F` 一键开关，点击任意词汇查读音与词典。
  - **浏览器本地录播转写**：拖入 MP3 / M4A / WAV / MP4 / WebM，通过 Web Audio API 零依赖解码并按静音切段识别。
  - **本地课堂档案 & 导出**：课堂记录、重点书签、单句笔记全部保存在本机浏览器 `IndexedDB`，一键导出 **Markdown / SRT / WebVTT / TXT**。

---

## 推荐运行环境

- 桌面版 **Chrome 113+** 或 **Edge**（Apple Silicon Mac M1 / M2 / M3 / M4 自动走 Metal WebGPU 加速）
- 推荐 **16GB+ 内存** 运行 `Qwen3-ASR-1.7B`；**8GB 内存** 设备建议选择 `Qwen3-ASR-0.6B`

---

## 目录结构（`webgpu-static` 分支）

```text
├── .github/workflows/deploy-pages.yml  # GitHub Actions 自动部署 ./site 到 GitHub Pages
└── site/
    ├── .nojekyll
    ├── index.html                      # 单页静态应用入口
    ├── css/styles.css                  # 和纸与墨 / 深色暗房护眼样式
    └── js/
        ├── asr-worker.js               # Web Worker + onnxruntime-web WebGPU 推理引擎
        ├── cache.js                    # OPFS / Cache API 多 GB 权重流式下载与本地缓存
        ├── mel.js                      # Whisper/Qwen3 128-bin Log-Mel 特征提取 & 静音分段
        ├── tokenizer.js                # Qwen3 prompt_config.json 构建器 & 字节级 BPE 解码器
        ├── furigana.js                 # 纯前端 Kuromoji 假名注音与送假名剥离
        ├── audio.js & audio-processor.js # AudioWorklet 16kHz 采集 & 浏览器音视频解码
        ├── db.js                       # IndexedDB 课堂档案与设置持久化
        ├── export.js                   # 纯前端 SRT / VTT / Markdown / TXT 导出与直连翻译
        └── app.js                      # 主界面交互与 VAD 实时断句队列
```
