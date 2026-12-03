# System Requirements

This page lists everything you need to install before running **Open Anime Assistant**, either manually (local Python) or with Docker. For the step-by-step install guide, see the [README](../README.md#installation).

---

## 1. Hardware

| | Minimum | Recommended |
| :--- | :--- | :--- |
| **CPU** | 4 cores (x86_64 or ARM64) | 8+ cores |
| **RAM** | 8 GB | 16 GB+ (32 GB if you run a local LLM with Ollama on the same machine) |
| **Disk** | 15 GB free (manual install) / 25 GB free (Docker image) | 50 GB+ (local LLM models, OCR models, and workspaces up to 10 GiB) |
| **GPU** | Not required. OCR, document parsing, and the default ASR/TTS run on CPU | NVIDIA GPU (CUDA 12.x) helps if you run local LLMs, Whisper, or GPU TTS |
| **Audio** | A microphone and speakers/headphones for voice chat | Headset (reduces echo, so voice interruption works better) |

---

## 2. Operating System

| OS | Manual install | Docker |
| :--- | :--- | :--- |
| **Linux** (Ubuntu 22.04+, Debian 12+, Fedora, Arch) | ✅ | ✅ |
| **Windows 10/11** | ✅ (PowerShell) | ✅ (Docker Desktop + WSL 2) |
| **macOS 12+** (Intel / Apple Silicon) | ✅ | ✅ (Docker Desktop) |

**Client devices:** any modern browser, such as Chrome/Edge/Firefox on desktop, Safari on iOS, or Chrome on Android. Phones and other LAN devices need **HTTPS** before the browser will allow the microphone or camera (see [README → HTTPS](../README.md#https-for-mobile--lan-devices)).

---

## 3. Required Software

### For a manual (local Python) install

| Software | Version | Why it is needed | Install |
| :--- | :--- | :--- | :--- |
| **Git** | any recent | Cloning the repo **and the `frontend` submodule** | https://git-scm.com/downloads |
| **Python** | **3.10 – 3.12** (3.10 recommended, see `.python-version`) | Runs the server (`requires-python = ">=3.10,<3.13"`) | Installed automatically by `uv`, or https://www.python.org/downloads/ |
| **uv** (recommended) | 0.5+ | Fast installer and virtual environment manager that uses `uv.lock` | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (Linux/macOS) · `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"` (Windows) |
| **FFmpeg** | 4.x+ | Audio decoding/encoding for ASR, TTS, and `pydub` | Ubuntu/Debian: `sudo apt install ffmpeg` · macOS: `brew install ffmpeg` · Windows: `winget install ffmpeg` |

### For a Docker install

| Software | Version | Install |
| :--- | :--- | :--- |
| **Git** | any recent | https://git-scm.com/downloads |
| **Docker Engine** + **Docker Compose v2** | Docker 24+ / Compose 2.20+ (needs `profiles` support) | Linux: https://docs.docker.com/engine/install/ · Windows/macOS: Docker Desktop |
| **NVIDIA Container Toolkit** *(optional)* | latest | Only if you want GPU acceleration inside the container: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/ |

> [!NOTE]
> The Docker image is based on `nvidia/cuda:12.6.0-cudnn-runtime-ubuntu22.04`, so it is large (roughly 10–15 GB once built). It still runs on CPU-only machines. The CUDA libraries are simply unused without a GPU.

---

## 4. An LLM Backend (at least one)

The assistant needs at least one LLM. You can add or switch providers at any time in **Settings → LLM Providers** without restarting.

| Option | Cost | Notes |
| :--- | :--- | :--- |
| **Ollama** (local, default in `conf.default.yaml`) | Free | Install from https://ollama.com, then e.g. `ollama pull qwen2.5:7b`. Default URL: `http://localhost:11434/v1` |
| **LM Studio / llama.cpp server** (local) | Free | Any OpenAI-compatible local server |
| **Cloud APIs**: OpenAI, Anthropic Claude, Google Gemini, Groq, DeepSeek, Mistral, ZhiPu, OpenRouter, etc. | Paid / free tier | Paste the API key in the UI. Keys are encrypted at rest (AES-256-GCM) |

> [!TIP]
> For **tool calling** (Google Calendar via MCP, web search, workspace lookup), use a model that supports function calling well, such as Qwen 2.5/3, Llama 3.1+, GPT-4o/4.1, Claude, or Gemini.

---

## 5. Optional Services & Extras

| Feature | What to install | How |
| :--- | :--- | :--- |
| **High-accuracy Japanese manga OCR** | `manga-ocr` (CPU, downloads about 450 MB of model on first use) | `uv pip install -e ".[manga]"` |
| **Bilibili live chat integration** | `aiohttp`, `Brotli`, `yarl` | `uv pip install -e ".[bilibili]"` or `pip install -r requirements-bilibili.txt` |
| **LibreTranslate** (Stage-1 literal draft for manga/doc translation) | Docker | `docker compose --profile translate up -d libretranslate` |
| **n8n + Google Calendar** (reminders & proactive voice alerts) | Docker + a Google Cloud OAuth client (free) | `docker compose --profile n8n up -d n8n` → see [n8n_google_calendar.md](n8n_google_calendar.md) |
| **Cloudflare Tunnel** (public HTTPS domain) | A Cloudflare account + tunnel token | `docker compose --profile cloudflare up -d` |
| **stdio MCP servers** (e.g. `npx`/`uvx` based servers) | **Node.js 18+** (for `npx`) and/or **uv** (for `uvx`) on the host | Allowed launch commands: `docker`, `node`, `npx`, `python`, `python3`, `uvx`. HTTP MCP servers (like n8n) need nothing extra |
| **Cloud ASR/TTS** (Azure, ElevenLabs, Cartesia, OpenAI TTS, …) | An API key for that service | Add the key in **Settings → TTS Providers** |
| **Local GPU TTS/ASR** (GPT-SoVITS, Whisper, FunASR, MeloTTS) | A separate install or server for that engine, ideally with an NVIDIA GPU | See each engine's own docs. The Docker image already includes FunASR and MeloTTS |

> [!IMPORTANT]
> The Docker image does **not** include Node.js or `uvx`. If you need stdio MCP servers that run via `npx`/`uvx`, either run the server manually on the host, or use HTTP-based MCP servers (such as n8n's **MCP Server Trigger**).

---

## 6. Python Dependencies

All Python dependencies are declared in [`pyproject.toml`](../pyproject.toml) and pinned in [`uv.lock`](../uv.lock). [`requirements.txt`](../requirements.txt) is an exported pin list for plain `pip`/Docker installs.

| Group | Key packages |
| :--- | :--- |
| **Server & realtime** | `fastapi[standard]`, `uvicorn[standard]`, `websocket-client`, `httpx`, `cryptography` |
| **LLM clients** | `openai`, `anthropic`, `groq`, `letta-client`, `mcp[cli]` |
| **Voice (ASR/TTS/VAD)** | `sherpa-onnx`, `onnxruntime`, `edge-tts`, `azure-cognitiveservices-speech`, `elevenlabs`, `cartesia`, `pyttsx3`, `gradio-client`, `pydub`, `soundfile`, `torch` |
| **Documents & OCR** | `pymupdf`, `rapidocr-onnxruntime`, `pillow`, `python-docx`, `openpyxl`, `python-pptx`, `reportlab`, `chardet` |
| **Text & utils** | `numpy<2`, `scipy`, `pysbd`, `langdetect`, `loguru`, `pyyaml`, `ruamel-yaml`, `tomli`, `tqdm` |
| **Tools / MCP** | `duckduckgo-mcp-server` |
| **Dev** | `ruff`, `pre-commit` |
| **Extras** | `[manga]` → `manga-ocr` · `[bilibili]` → `aiohttp`, `Brotli`, `yarl` |

To regenerate `requirements.txt` after changing `pyproject.toml`:

```bash
uv pip compile pyproject.toml -o requirements.txt --no-deps --universal
```

---

## 7. Desktop Companion App (Rust + Tauri v2, Optional)

If you want the native floating desktop pet & Bubble Chat companion in `desktop/` (instead of only using the browser web UI):

| Platform | Runtime Requirements | Build-from-Source Requirements |
| :--- | :--- | :--- |
| **Linux** (Ubuntu / Debian / Mint) | `libwebkit2gtk-4.1-0`, `libayatana-appindicator3-1`, `libxss1` (X11 AFK sleep) | Rust (`rustup`), `cargo install tauri-cli --version "^2"`, plus `sudo apt install libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev patchelf libxss-dev` |
| **Windows 10/11** | WebView2 Runtime (pre-installed on Windows 10/11) | Rust (`rustup`) + MSVC Build Tools + `cargo install tauri-cli --version "^2"` — run `desktop\build-windows.bat`, or download the `.exe` from GitHub Actions |
| **macOS 12+** | Native WKWebView (built-in) | Xcode Command Line Tools, Rust (`rustup`), `cargo install tauri-cli --version "^2"` |

---

## 8. Network Ports

| Port | Service | Default bind |
| :--- | :--- | :--- |
| `12393` | Open Anime Assistant (web UI, REST, WebSocket) | `localhost` (manual) / `0.0.0.0` (Docker) |
| `11434` | Ollama (if used) | `localhost` |
| `5678` | n8n (optional profile) | `127.0.0.1` |
| `5000` | LibreTranslate (optional profile) | `127.0.0.1` |

Open port `12393` in your firewall only if other devices on your LAN need to connect.

