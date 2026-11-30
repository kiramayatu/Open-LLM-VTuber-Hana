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

## Quick Start (Local Python / `uv`)

1. **Install dependencies**:
   ```bash
   uv sync
   # Optional: high-accuracy vertical Japanese manga OCR (CPU)
   uv pip install -e ".[manga]"
   ```
2. **Configure `conf.yaml`**:
   Copy or edit your `conf.yaml` (set `system_config.api_key` and initial character/ASR/TTS settings). LLM and TTS providers can be managed directly in the web UI under **Settings**.
3. **Run the server**:
   ```bash
   uv run run_server.py
   ```
   Open `http://127.0.0.1:12393` in your browser.

---

## Docker Self-Hosting, Mobile Web & HTTPS Setup

> **Note for Mobile Mic & Camera (`getUserMedia`)**: Mobile browsers require **HTTPS** when connecting from any address other than `localhost`. Use **Cloudflare Tunnel** (recommended for a public domain) or **Built-in Local HTTPS (`--https`)** for local Wi-Fi/LAN access.

### 1. Standard Docker Compose
```bash
# Build and start
docker compose up -d --build

# View logs
docker compose logs -f open-assistant
```

### 2. Optional Sidecars (Cloudflare Tunnel & LibreTranslate)
```bash
# Expose publicly over HTTPS/WSS with Cloudflare Tunnel:
CLOUDFLARE_TUNNEL_TOKEN=your_tunnel_token \
OLV_ALLOWED_ORIGINS=https://vtuber.yourdomain.com \
docker compose --profile cloudflare up -d

# Start optional local LibreTranslate sidecar (Stage-1 drafts on 127.0.0.1:5000):
docker compose --profile translate up -d libretranslate
```

### 3. Direct Local Wi-Fi / LAN HTTPS (`--https`)
Generates a 2048-bit self-signed TLS certificate (`certs/server.crt` & `certs/server.key`) with your LAN IP SANs automatically:
```bash
# Via Docker:
OLV_HTTPS=true docker compose up -d

# Or locally via uv:
uv run run_server.py --host 0.0.0.0 --port 12393 --https

# Or with your own TLS certificate:
uv run run_server.py --host 0.0.0.0 --port 12393 \
  --ssl-certfile /path/to/fullchain.pem \
  --ssl-keyfile /path/to/privkey.pem
```

---

## CLI Flags & Environment Variables

| CLI Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--host` | `OLV_HOST` | `conf.yaml` (`127.0.0.1` / `0.0.0.0` in Docker) | Bind address |
| `--port` | `OLV_PORT` | `conf.yaml` (`12393`) | Bind port |
| `--https` | `OLV_HTTPS` | `false` | Enable built-in HTTPS/WSS with auto-generated cert |
| `--ssl-certfile` | `OLV_SSL_CERTFILE` | `certs/server.crt` | Custom TLS certificate PEM path |
| `--ssl-keyfile` | `OLV_SSL_KEYFILE` | `certs/server.key` | Custom TLS private key PEM path |
| — | `OLV_ALLOWED_ORIGINS` | Localhost & private LAN | Comma-separated extra CORS origins |
| — | `OLV_MAX_WORKSPACE_MB` | `2048` (`2 GiB`) | Max storage per workspace |
| — | `OLV_MAX_TOTAL_WORKSPACE_MB` | `10240` (`10 GiB`) | Max total storage across all workspaces |
| — | `OLV_TTS_MAX_CHARS_PER_TURN` | `320` | Spoken TTS character budget before capping long explanations |
| — | `OLV_TTS_MAX_SENTENCES_PER_TURN` | `3` | Spoken TTS sentence budget per turn |
| — | `OLV_TTS_CAP_ON_MARKDOWN` | `true` | Cap TTS when structured Markdown headings/lists begin |
| — | `LLM_PROVIDER_STORE_PATH` | `.llm_providers.sqlite3` | Encrypted LLM provider SQLite DB path |
| — | `TTS_PROVIDER_STORE_PATH` | `.tts_providers.sqlite3` | Encrypted TTS provider SQLite DB path |
| — | `LLM_PROVIDER_SECRET_KEY_PATH` | `.llm_provider_secret.key` | AES-256-GCM master key file path |

---

## Credits & Third-Party Licenses

- **Core Voice / Live2D Streaming Engine**: Originally forked from [Open Assistant](https://github.com/t41372/Open Assistant) (MIT License).
- **Live2D Sample Models**: Any included Live2D sample models are owned and copyrighted by Live2D Inc. and are governed separately by the [Live2D Free Material License Agreement](https://www.live2d.jp/en/terms/live2d-free-material-license-agreement/) and [Live2D Sample Model Terms of Use](https://www.live2d.com/eula/live2d-sample-model-terms_en.html).
