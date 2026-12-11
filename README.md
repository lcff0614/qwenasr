# KotoSub · ことば字幕

专为 **Apple Silicon MacBook（M1 / M2 / M3 / M4）** 打造的本地日语课堂实时字幕与录播转写网站，基于 **`Qwen3-ASR-1.7B`** 与 **[`mlx-qwen3-asr`](https://github.com/moona3k/mlx-qwen3-asr)** 在 Metal GPU 上原生离线运行。

## 核心功能

- **实时上课字幕（Live）**
  - 原生调用 `mlx-qwen3-asr` 流式接口（`Session.init_streaming` / `feed_audio` / `finish_streaming`），独享单线程 Metal Worker 避免竞态。
  - **能量门限 VAD + 0.4s 预录缓冲**：不漏掉老师开口的第一个音节，静音时不产生幻觉且 MacBook 静音省电；老师自然停顿后自动精校成句并持久化，连上 2~3 小时课程也能保持恒定低延迟。
  - 支持 **麦克风 / BlackHole 2ch** 收音（线下教室或桌面网课软件）以及 **浏览器标签页音频共享**（YouTube / B站 / 网页版 Zoom 零插件直接采集）。
- **日语学习专属增强**
  - **智能汉字仮名（ふりがな）**：自动为汉字添加平假名注音（智能剥离送假名，例如 `食べる` 仅在 `食` 上标注 `た`），快捷键 `F` 一键开关。
  - **课堂词表偏置（Hotwords / Context）**：内置日语课堂/敬语/JLPT/大学讲义词包，随时输入老师姓名与当天生词，实时传入 Qwen3-ASR `context` 参数提升识别准确率。
  - **点击查词 & 重点笔记**：点击任意汉字词查看读音并一键跳转 Jisho / Weblio / 沪江小D；支持重点收藏（★）、单句笔记、原文在线修正。
  - **大字提词模式（Stage Mode）** & **暗色护眼模式**：适合分屏放在 Zoom/PPT 旁边或暗光教室使用。
  - **可选实时双语中文翻译**：支持连接本地完全离线的 **Ollama / LM Studio / `mlx_lm.server`** 或 DeepSeek 等任意 OpenAI 兼容接口（异步翻译，不阻塞实时字幕）。
- **录播音视频转写（File）**
  - 支持 MP3 / M4A / WAV / MP4 / MOV / WebM，调用 `Qwen3-ASR-1.7B` + MLX `Qwen3-ForcedAligner-0.6B` 生成精确句级时间轴，内置同步音频播放器（点哪句跳哪句）。
- **本地课堂档案 & 多格式导出**
  - 所有课堂记录自动保存在本地 `data/sessions/`，支持全文检索，一键导出 **Markdown 课堂笔记（含重点与笔记）**、**SRT**、**WebVTT**、**TXT**。

---

## M3 MacBook 一键安装与启动

### 1. 环境准备

确保已安装 Python 3.10+ 和 `ffmpeg`（用于录播 MP3/M4A/MP4 解码）：

```bash
brew install ffmpeg
```

### 2. 一键启动

```bash
chmod +x start.sh
./start.sh
```

脚本会自动创建 `.venv`、安装 `mlx-qwen3-asr[aligner]` 与 Web 依赖，启动本地服务并在浏览器打开 `http://127.0.0.1:8000`。

> 首次点击「开始上课字幕」或在设置中点击「加载所选模型」时，会自动从 Hugging Face 下载并缓存 `Qwen/Qwen3-ASR-1.7B`（约 3.4 GB）。如果下载较慢，可先设置镜像：`export HF_ENDPOINT=https://hf-mirror.com`。

---

## M3 MacBook 模型选择建议

在页面右上角 **设置 → Qwen3-ASR 模型选择** 中可一键切换：

| 模型 ID | 内存占用 | 相对速度 | M3 MacBook 推荐场景 |
|---|---:|---:|---|
| `Qwen/Qwen3-ASR-1.7B`（默认） | ~3.4 GB | 1.0x | **16GB / 24GB 内存**，最高日语识别精度 |
| `moona3k/mlx-qwen3-asr-1.7b-8bit` | ~2.0 GB | 1.3x | **8GB / 16GB 内存推荐**，与 FP16 输出一致且更省内存 |
| `moona3k/mlx-qwen3-asr-1.7b-4bit` | ~1.2 GB | 1.7x | **实时字幕超低延迟**（8-bit 编码器 + 4-bit 解码器） |
| `Qwen/Qwen3-ASR-0.6B` | ~1.2 GB | 1.9x | 超轻量备选 |

---

## 线上网课收音指南（Zoom / Teams / 腾讯会议 / B站）

1. **网页版课程（Chrome / Edge 打开的网课、YouTube、B站、NHK）**
   - 直接在顶部音源下拉框选择 **「浏览器标签页音频（网课）」**，点击「开始上课字幕」后在弹窗选择课程标签页并勾选 **「同时共享标签页音频」**。
2. **桌面客户端网课（Zoom / Teams / 腾讯会议）**
   - 安装开源虚拟声卡 [BlackHole 2ch](https://existential.audio/blackhole/)：
     ```bash
     brew install blackhole-2ch
     ```
   - 打开 macOS 自带的 **「音频 MIDI 设置」** → 左下角 `+` → **「创建多输出设备」** → 同时勾选你的耳机/扬声器与 **BlackHole 2ch**。
   - 将系统（或 Zoom）的输出设备设为该「多输出设备」，然后在 KotoSub 的麦克风列表中选择 **BlackHole 2ch** 即可边听课边出实时字幕。

---

## 可选：开启本地离线双语翻译（Ollama）

如果想在 M3 MacBook 上完全离线同时看日语字幕 + 中文翻译：

```bash
brew install ollama
ollama serve
ollama pull qwen2.5:7b
```

然后在 KotoSub 右上角 **设置 → 可选双语中文翻译** 中点击「本地 Ollama (离线)」并勾选「启用自动翻译」即可。

---

## 项目结构

```text
├── start.sh                   # macOS 一键安装与启动脚本
├── requirements.txt           # Python 依赖（Apple Silicon 自动装 mlx-qwen3-asr[aligner]）
├── backend/
│   ├── main.py                # FastAPI REST API + /ws/live WebSocket 流式服务
│   ├── asr_engine.py          # MLX Qwen3-ASR 单线程 Metal 引擎 + VAD 分句 + 演示模式
│   ├── japanese_nlp.py        # 基于 pykakasi 的智能送假名剥离 Furigana 生成器
│   ├── translator.py          # 可选 OpenAI 兼容异步翻译客户端
│   ├── storage.py             # 本地 JSON 课堂档案存储与 SRT/VTT/MD/TXT 导出
│   ├── config.py              # M3 模型预设、日语词表预设与配置持久化
│   └── schemas.py             # Pydantic 数据结构定义
├── frontend/
│   ├── index.html             # 语义化 HTML5 页面（实时上课 / 录播转写 / 课堂记录 / 大字模式）
│   ├── css/styles.css         # 和纸与墨 / 暗房护眼设计系统（Vanilla CSS）
│   └── js/
│       ├── audio-processor.js # AudioWorklet 16kHz 单声道 Float32 PCM 重采样器
│       ├── audio.js           # 麦克风 / BlackHole / 浏览器标签页音频采集管理器
│       └── app.js             # 前端主交互逻辑
└── tests/                     # 后端 API、WebSocket 流式与 ASR 分句单元测试
```
