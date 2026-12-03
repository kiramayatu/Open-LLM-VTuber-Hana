# Open-Anime-Assistant

A self-hosted, voice-interactive **Open Anime Assistant & Productivity Studio** for desktop and mobile web. Built on top of the real-time voice/Live2D streaming core of [Open-LLM-VTuber](https://github.com/t41372/Open-LLM-VTuber), this project expands it into a full multi-LLM anime assistant with document OCR, in-place manga/manhwa/manhua translation, 3-tier personal memory, hybrid RAG, distilled skills, MCP integrations, persistent workspaces, and encrypted provider management.

---

## Key Features

### Hybrid Multi-LLM Role Router
- **4 Independent Model Roles**: Assign separate models/providers to **Main Brain**, **Vision Sidecar**, **Coding Specialist**, and **Automation / External Agent** directly from **Settings → LLM Providers**.
- **Vision Sidecar**: Analyze screen share and camera frames through a dedicated Vision model so text-only Main Brain models (e.g. `qwen3`, `MAGNUM_V4`) can see without multimodal errors.
- **Encrypted Provider Registry**: Stores API keys encrypted at rest (AES-256-GCM) in SQLite with live model discovery, connection testing, and hot-swapping without server restarts.

### Workspace Studio, CPU Document/OCR & Manga/Manhwa Translator
- **Right Side-Drawer + Expandable Studio**: Slide-over drawer keeps your VTuber visible on the left, with a 1-click **Expand** button for split-screen document and manga reading.
- **2 GiB / Workspace Storage (10 GiB Total) with Smart Compression**: Uploaded images are automatically optimized to WebP (`q=85`), OCR/text indexes are `zlib`-compressed in SQLite, and multi-page bundles use `ZIP_DEFLATED`.
- **Hybrid Document & OCR Pipeline (CPU)**:
  - Native lossless extraction for `.pdf` (PyMuPDF), `.docx`, `.xlsx`, `.pptx`, `.txt`, `.md`, `.csv`, `.json`, and code files.
  - CPU **RapidOCR** with automatic vertical strip slicing for tall manhwa/webtoon pages (`>2400px`).
  - Optional **`manga-ocr`** (CPU) + flood-fill closed speech-bubble detection & masking for high-accuracy vertical Japanese manga translation.
  - **2-Stage Natural Translation**: Optional local **LibreTranslate** literal draft polished by your **Main Brain LLM** into natural dialogue.
  - **Smart Delivery**: Single pages / short strips render inline in Chat (with full-screen lightbox zoom & download); long strips (`>3000px`) or multi-page chapters package into a ZIP bundle.
- **Grouped File Cards**: Derived outputs (`*_translated.webp`, `*_transcript.md`) nest cleanly in a collapsible dropdown under their parent file.

### Assistant Skills, `@filename` Mentions & Readable Chat
- **Live Assistant Skills**: Pin documents or write custom rules/glossaries in **Workspace Studio → Assistant Skills** with On/Off toggles and a live **Context Budget Meter** (`8,000` chars default).
- **Automatic AI Lookup & `@filename` Autocomplete**: Type `@` in chat to autocomplete workspace files, attach files directly with `📎` (or drag-and-drop), or simply ask your VTuber to search/read uploaded docs (`workspace_search_docs` / `workspace_read_doc`).
- **Markdown Chat & `⤢ Read Full` Reader Modal**: Renders headings, bold text, and lists cleanly in chat bubbles, with a 1-click centered **Reader Modal** (`Copy` + `Save .md`) for long document explanations.

### Voice, Smart TTS Budgeting & Multi-Format Avatars
- **TTS Provider Manager**: Encrypted UI registry with live voice discovery, audio preview, and instant switching (`edge_tts`, `openai_tts`, `piper_tts`, `sherpa_onnx_tts`, `elevenlabs_tts`, `cartesia`, `gpt_sovits`, `hana_tts`, etc.).
- **Smart Long-Response TTS Budgeting**: Normal chat and short answers speak in full; long structured explanations (e.g. full PDF summaries) speak a brief opening intro + cue (*"I've put the full details in the chat for you to read."*) and stream the rest silently to Chat.
- **Multi-Format Avatar Manager**: Upload and switch **Live2D**, **VRM 3D**, and **PNG** avatars directly from the UI with ZIP-slip and extension validation.

### Native Desktop Companion App (Rust + Tauri v2)
- **Lightweight Floating Chibi Pet**: Native Rust + Tauri v2 transparent desktop overlay (~30–60 MB RAM) with **7 customizable sprite animation slots** (**Idle**, **Walk**, **Sit & Watch**, **Speaking / Talking**, **Sleep (AFK)**, **Being Grabbed**, **Drop / Fall**) managed from a visual **Animations** tab with live animated thumbnails, plus **Compact / Full Live2D & VRM** overlay modes.
- **Interactive Bubble Chat & Live Screen Watch**: Right-click your companion to open the floating Bubble Chat with live continuous screen watching (`👁` / `/watch`), on-demand screen capture (`📷` / `/screen`), and quick slash commands (`/stealth`, `/avatar`, `/help`).
- **Alive Desktop Behavior & Voice Reactions**: Automatically sits and watches while you browse or game, curls up to sleep when you go AFK (OS-wide keyboard/mouse idle detection via X11 `libXss` / Win32 / macOS), reacts with cached TTS voice lines (`POST /api/tts/reaction` with LibreTranslate support) when poked, grabbed, or dropped, and lip-syncs her mouth when speaking.
- **Stealth / Privacy Mode**: Screen-capture protection (`set_content_protected`) with timed auto-disarm, boss-key hide/show shortcut, and meeting-app auto-hide.

### Mobile Web, Security & Self-Hosting
- **Mobile-Ready UI**: Responsive layout for iOS Safari & Android Chrome, multi-touch 2D/3D pinch-to-zoom, minimizable HUD, and real-time cross-device chat history sync.
- **API Key Authentication**: Bearer token & WebSocket auth across all REST and streaming endpoints.

---

## Architecture Overview

```mermaid
flowchart LR
    Client["Desktop & Mobile Web UI\n(Chat • HUD • Workspace Drawer • Avatar)"] <-->|"WS / REST (Bearer Auth)"| Server["FastAPI Server\n(run_server.py / routes.py)"]
    Server --> Pre["ASR • Vision Sidecar\n@filename Resolver • Active Skills"]
    Pre --> Agent["BasicMemoryAgent\n(Main Brain LLM)"]
    Agent <--> Tools["ToolExecutor\n(Workspace Lookup • Coding/Auto Roles\nArtifact Gen • MCP)"]
    Server --> OCR["Document/OCR & Manga Engine\n(PyMuPDF • RapidOCR • manga-ocr\nLibreTranslate + LLM Polish)"]
    OCR --> Store["Workspace & Knowledge Store\n(WebP • zlib SQLite • 2 GiB/ws)"]
    Agent --> Out["Sentence Divider -> Smart TTS Budget\n-> Audio + Lip-Sync + Expressions"]
    Out --> Client
```

---

## Requirements

Short version below. See **[docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)** for hardware, OS support, optional services, Python dependencies, and ports.

| | Manual install | Docker install |
| :--- | :--- | :--- |
| **Must install** | Git, Python 3.10–3.12 (or let `uv` install it), [uv](https://docs.astral.sh/uv/), FFmpeg | Git, Docker Engine + Compose v2 (or Docker Desktop) |
| **LLM backend** | At least one: [Ollama](https://ollama.com) (free, local) **or** a cloud API key (OpenAI, Claude, Gemini, Groq, DeepSeek, …) | Same |
| **Hardware** | 4+ CPU cores, 8 GB RAM (16 GB+ recommended), ~15 GB disk. GPU optional | Same, ~25 GB disk for the image |
| **Optional** | Node.js 18+ (for `npx` MCP servers), `manga-ocr` extra, LibreTranslate, n8n | NVIDIA Container Toolkit (GPU), compose profiles: `translate`, `n8n`, `cloudflare` |

---

## Installation

> [!IMPORTANT]
> The web UI lives in a **Git submodule** (`frontend/`). Always clone with `--recursive`, or run `git submodule update --init --recursive` after cloning. Without it the browser shows `{"detail":"Not Found"}`.

```bash
git clone --recursive https://github.com/kiramayatu/Open-anime-assistant.git
cd Open-anime-assistant
```

### Option A: Manual Install (Local Python)

#### 1. Install the system tools

<details>
<summary><b>Linux (Ubuntu / Debian)</b></summary>

```bash
sudo apt update && sudo apt install -y git ffmpeg curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```
</details>

<details>
<summary><b>macOS</b></summary>

```bash
brew install git ffmpeg uv
```
</details>

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
winget install Git.Git Gyan.FFmpeg
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
Restart the terminal afterwards so `git`, `ffmpeg`, and `uv` are on your `PATH`.
</details>

#### 2. Install Python dependencies

**With `uv` (recommended):** it creates `.venv/` and installs the exact versions from `uv.lock`:
```bash
uv sync

# Optional extras
uv pip install -e ".[manga]"      # high-accuracy Japanese manga OCR (CPU)
uv pip install -e ".[bilibili]"   # Bilibili live chat integration
```

**With plain `pip` (alternative):**
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                   # registers the open_assistant package
```

#### 3. Create your config

On first run, `conf.yaml` is copied automatically from `config_templates/conf.default.yaml`. You can also create it yourself:
```bash
cp config_templates/conf.default.yaml conf.yaml
```
Then edit `conf.yaml`:
- `system_config.api_key`: change `CHANGE-ME-TO-A-RANDOM-SECRET` to a long random string (e.g. `openssl rand -hex 32`). The web UI, `/api/proactive/speak`, and n8n use it as the Bearer token.
- `system_config.host`: keep `localhost` for this PC only, or use `0.0.0.0` so phones and other LAN devices can connect.

LLM, TTS, and MCP providers are easiest to manage in the web UI under **Settings** after the server starts.

#### 4. Set up an LLM
- **Local (free):** install [Ollama](https://ollama.com) and pull a tool-calling model, e.g. `ollama pull qwen2.5:7b`.
- **Cloud:** paste your API key in **Settings → LLM Providers** and pick a model.

#### 5. Run the server
```bash
uv run run_server.py
# or, with the activated venv: python run_server.py
```
Open **http://127.0.0.1:12393** in your browser. On the first run, some ASR/TTS models may be downloaded automatically, so the first startup can take a few minutes.

### Option B: Docker

#### 1. Prepare config and data folders
```bash
cp config_templates/conf.default.yaml conf.yaml   # compose mounts this file, so it must exist
mkdir -p data chat_history generated_files logs certs
```
Edit `conf.yaml` as in step 3 above. Inside Docker, `OLV_HOST=0.0.0.0` is already set for you.

> [!NOTE]
> To reach an LLM running on the **host** (e.g. Ollama) from inside the container, use `http://host.docker.internal:11434/v1` (Docker Desktop) or your host's LAN IP (Linux) instead of `localhost`.

#### 2. Build and start
```bash
docker compose up -d --build

# View logs
docker compose logs -f open-assistant
```
Open **http://127.0.0.1:12393**. The first build downloads a large CUDA base image plus Python packages, so expect it to take a while.

#### 3. What persists across rebuilds
Compose mounts these host folders, so your data survives `docker compose down` and image rebuilds:

| Host path | Contents |
| :--- | :--- |
| `./conf.yaml` | Main configuration |
| `./data/` | Encrypted LLM/TTS/MCP provider databases + AES master key |
| `./characters/`, `./live2d-models/`, `./avatars/`, `./backgrounds/` | Characters & avatars |
| `./chat_history/` | Conversation history |
| `./generated_files/` | Workspaces, uploads, memory & skills databases |
| `./logs/`, `./certs/` | Logs and TLS certificates |

#### 4. Optional sidecars (compose profiles)
```bash
# Local LibreTranslate (Stage-1 translation drafts on 127.0.0.1:5000)
docker compose --profile translate up -d libretranslate

# Self-hosted n8n for Google Calendar reminders (127.0.0.1:5678)
docker compose --profile n8n up -d n8n

# Public HTTPS/WSS via Cloudflare Tunnel
CLOUDFLARE_TUNNEL_TOKEN=your_tunnel_token \
OLV_ALLOWED_ORIGINS=https://vtuber.yourdomain.com \
docker compose --profile cloudflare up -d
```

#### 5. Updating
```bash
git pull --recurse-submodules
docker compose up -d --build        # Docker
uv sync                             # manual install
```

---

## HTTPS for Mobile & LAN Devices

> **Mobile mic & camera (`getUserMedia`)**: browsers only allow the mic and camera over **HTTPS** unless the page is on `localhost`. Use **Cloudflare Tunnel** (public domain) or the **built-in local HTTPS** (`--https`) for Wi-Fi/LAN access.

Built-in HTTPS generates a 2048-bit self-signed certificate (`certs/server.crt` & `certs/server.key`) that includes your LAN IPs:
```bash
# Docker:
OLV_HTTPS=true docker compose up -d

# Manual:
uv run run_server.py --host 0.0.0.0 --port 12393 --https

# With your own certificate:
uv run run_server.py --host 0.0.0.0 --port 12393 \
  --ssl-certfile /path/to/fullchain.pem \
  --ssl-keyfile /path/to/privkey.pem
```
Then open `https://<your-pc-ip>:12393` on your phone and accept the self-signed certificate warning once.

---

## Usage Guide

### 1. Google Calendar & Trigger Words
Once connected via **[docs/n8n_google_calendar.md](docs/n8n_google_calendar.md)** (with your calendar tools ticked in **Settings → MCP & Integrations → Test & Tools**), Hana uses your local clock and timezone automatically.

To prevent the LLM from bluffing or asking you for internal `Event_ID`s, the backend detects **calendar trigger words** (combining a **calendar noun** + an **action verb**) and forces direct MCP tool execution for that turn:

| Action | Trigger Nouns | Trigger Verbs | Example Prompt |
| :--- | :--- | :--- | :--- |
| **Create / Remind** | `calendar`, `event`, `meeting`, `appointment`, `reminder`, `schedule` | `add`, `create`, `schedule`, `remind`, `book`, `set` | *"Add a reminder to my calendar for 18:00 today: client meeting"* |
| **Check / List** | same | `check`, `list`, `show`, `what`, `do i have`, `any `, `agenda` | *"Do I have any appointments today?"* |
| **Update / Move** | same | `update`, `reschedule`, `move`, `change`, `delay`, `postpone` | *"Move my 18:00 meeting to 20:00"* |
| **Delete / Cancel** | same | `delete`, `remove`, `cancel` | *"Delete the Test Event from my Google Calendar"* |

> [!TIP]
> For **Update** and **Delete**, Hana automatically runs `Get_many_events_in_Google_Calendar` first to look up the `Event_ID` herself, then updates or deletes the matching event. For **15–20 minute early spoken reminders**, use the `Schedule Trigger → Get many events → Filter → Remove Duplicates → HTTP Request (/api/proactive/speak)` workflow in n8n.

### 2. Document OCR & Manga / Manhwa / Manhua Translation
- **Upload & Extract**: Drag and drop files into Chat (or click `📎`) or upload them in **Workspace Studio** (right side-drawer). Supports `.pdf`, `.docx`, `.xlsx`, `.pptx`, `.txt`, `.md`, `.csv`, `.json`, code files, and images (`.png`, `.jpg`, `.webp`).
- **Translate Manga / Manhwa / Documents**:
  - Open **Workspace Studio**, select an uploaded image/document, and use the **Translate** action—or ask Hana in chat (e.g., *"Translate @chapter1.png to English"*).
  - Tall webtoon/manhwa strips (`>2400px`) are automatically sliced for CPU **RapidOCR**; Japanese vertical manga uses optional **`manga-ocr`** with speech-bubble masking.
  - If the optional `libretranslate` sidecar is running, it produces a Stage-1 literal draft that your **Main Brain LLM** polishes into natural dialogue.
  - Short pages render inline in Chat (with lightbox zoom & download); long strips (`>3000px`) and multi-page batches package into a downloadable `.zip` bundle.

### 3. Workspace Studio, `@filename` Mentions & Assistant Skills
- **Reference Files (`@filename`)**: Type `@` in the chat input to autocomplete any file in your workspace, or simply ask Hana about your uploaded docs—she can search and read them automatically via `workspace_search_docs` and `workspace_read_doc`.
- **Assistant Skills**: Open **Workspace Studio → Assistant Skills** to pin rules, character sheets, or translation glossaries with On/Off toggles and a live **Context Budget Meter** (`8,000` chars default).
- **Reader Modal**: Long answers show a **`⤢ Read Full`** button to open a clean Markdown reader with **Copy** and **Save `.md`**.

### 4. Multi-LLM Roles, Vision, Voice & Avatars
- **Hybrid Role Router (**Settings → LLM Providers**)**: Assign separate providers/models to **Main Brain**, **Vision Sidecar**, **Coding Specialist**, and **Automation / External Agent**. API keys are encrypted at rest (AES-256-GCM).
- **Vision (Camera / Screen / Browser)**: Click **Camera**, **Screen**, or **Browser** below the chat box to share live frames—the **Vision Sidecar** describes what's on screen so even text-only Main Brain models can see.
- **Voice & TTS (**Settings → TTS Providers**)**: Switch TTS engines/voices with live audio preview. Long structured replies speak a short intro and stream the full text to Chat.
- **Avatars**: Upload and switch **Live2D**, **VRM 3D**, or **PNG** avatars directly from Settings.

### 5. MCP Integrations & Web Search
- Manage built-in (`ddg-search`, `time`) and custom HTTP/stdio MCP servers in **Settings → MCP & Integrations**.
- Click **Test & Tools** to discover tools and tick only the ones you want Hana to use—changes hot-reload across active sessions without a restart.

### 6. Native Desktop Companion App (`desktop/`)
- **Controls**:
  - **Left-click (tap)**: Poke / pet her (triggers a cached TTS voice reaction).
  - **Left-click & hold / drag**: Grab and swing her around, then release in mid-air to watch her fall & land with a bounce.
  - **Right-click**: Toggle **Bubble Chat** (use the `⚙` icon or system tray menu to open **Desktop Settings**).
- **Animations Tab**: Open **Desktop Settings → Animations** to assign animated WebP, GIF, or PNG sprites for **Idle**, **Walk**, **Sit & Watch**, **Speaking / Talking**, **Sleep (AFK)**, **Being Grabbed**, and **Drop / Fall** (sample sprites live in `desktop/assets/sprites/`).
- **Build & Install Standalone App** (so you don't need `cargo tauri dev` each time):
  - **Linux (`.deb`)**: `cd desktop/apps/desktop && cargo tauri build --bundles deb` → install `desktop/target/release/bundle/deb/Open Anime Assistant_0.1.0_amd64.deb`.
  - **Windows (`.exe` + NSIS installer)**: Double-click `desktop\build-windows.bat`, or run **GitHub Actions → Build Desktop Companion (Windows & Linux)** to download the compiled `.exe` artifact.

---

## Troubleshooting

| Problem | Fix |
| :--- | :--- |
| Browser shows `{"detail":"Not Found"}` | Frontend submodule missing → `git submodule update --init --recursive` |
| `ffmpeg` / audio decode errors | Install FFmpeg and make sure it is on your `PATH` |
| Mic/camera blocked on phone | Use HTTPS (`--https` or Cloudflare Tunnel) |
| Assistant says it "can't" use a tool (e.g. calendar) | Check **Settings → MCP & Integrations**: the server must be enabled and the tool ticked. Use a model that supports function calling |
| Docker container can't reach Ollama | Use `host.docker.internal` or the host LAN IP instead of `localhost` |
| `401 Unauthorized` from API / n8n | Send `Authorization: Bearer <system_config.api_key>` |

---

## CLI Flags & Environment Variables

| CLI Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--host` | `OLV_HOST` | `conf.yaml` (`localhost` / `0.0.0.0` in Docker) | Bind address |
| `--port` | `OLV_PORT` | `conf.yaml` (`12393`) | Bind port |
| `--https` | `OLV_HTTPS` | `false` | Enable built-in HTTPS/WSS with auto-generated cert |
| `--ssl-certfile` | `OLV_SSL_CERTFILE` | `certs/server.crt` | Custom TLS certificate PEM path |
| `--ssl-keyfile` | `OLV_SSL_KEYFILE` | `certs/server.key` | Custom TLS private key PEM path |
| `--verbose` | — | off | Verbose (debug) logging |
| `--hf_mirror` | — | off | Use a Hugging Face mirror for model downloads |
| — | `OLV_ALLOWED_ORIGINS` | Localhost & private LAN | Comma-separated extra CORS origins |
| — | `OLV_MAX_WORKSPACE_MB` | `2048` (`2 GiB`) | Max storage per workspace |
| — | `OLV_MAX_TOTAL_WORKSPACE_MB` | `10240` (`10 GiB`) | Max total storage across all workspaces |
| — | `OLV_TTS_MAX_CHARS_PER_TURN` | `2400` | Spoken TTS character budget before capping long explanations |
| — | `OLV_TTS_MAX_SENTENCES_PER_TURN` | `0` (no limit) | Spoken TTS sentence budget per turn |
| — | `OLV_TTS_CAP_ON_MARKDOWN` | `true` | Cap TTS when structured Markdown headings/lists begin |
| — | `LLM_PROVIDER_STORE_PATH` | `.llm_providers.sqlite3` | Encrypted LLM provider SQLite DB path |
| — | `TTS_PROVIDER_STORE_PATH` | `.tts_providers.sqlite3` | Encrypted TTS provider SQLite DB path |
| — | `MCP_STORE_PATH` | `.mcp_servers.sqlite3` | MCP server registry SQLite DB path |
| — | `LLM_PROVIDER_SECRET_KEY_PATH` | `.llm_provider_secret.key` | AES-256-GCM master key file path |

---

## Credits & Third-Party Licenses

- **Core Voice / Live2D Streaming Engine**: Originally forked from [Open-LLM-VTuber](https://github.com/t41372/Open-LLM-VTuber) (MIT License).
- **Live2D Sample Models**: Any included Live2D sample models are owned and copyrighted by Live2D Inc. and are governed separately by the [Live2D Free Material License Agreement](https://www.live2d.jp/en/terms/live2d-free-material-license-agreement/) and [Live2D Sample Model Terms of Use](https://www.live2d.com/eula/live2d-sample-model-terms_en.html).
