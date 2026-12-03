# Open Anime Assistant — Rust + Tauri v2 Desktop Companion

Lightweight **Linux (X11 / Wayland)** and **Windows (10/11)** desktop companion for **Open Anime Assistant**, built in Rust + Tauri v2 while keeping your existing Python backend and web UI intact.

## Features (All 5 Phases Complete)
- **2D Chibi Sprite Pet & Live2D / VRM Toggle (`oa-pet`)**:
  - Starts in ultra-low-resource **2D Chibi Sprite Pet** mode walking along the bottom taskbar/panel (idle, walk, sit, sleep, drag-and-drop with taskbar gravity, hover pause, click-through transparent background).
  - Switch on the fly to **Compact Live2D / VRM (280×320)** or **Full Live2D / VRM (380×440)** in Settings or via `/avatar live2d` — switching back to `/avatar chibi` unloads the WebGL iframe immediately to reclaim RAM.
- **Interactive Bubble Chat**:
  - Floating speech bubble anchored above the pet with **Expand to Full Studio (`□`)**, **Reset Chat (`↻`)**, **Settings (`⚙`)**, **Close (`×`)**, live streaming replies, proactive Google Calendar reminders, TTS audio playback, and inline **Screen Capture (`📷`)**.
  - Slash commands: `/screen [question]`, `/stealth [mins|off]`, `/avatar [chibi|live2d|full]`, `/studio`, `/settings`, `/walk`, `/clear`, `/help`.
- **Cron-Scheduled & On-Demand Screen Reading (`oa-os`)**:
  - **OFF by default** for zero idle resource usage.
  - On-demand capture via `📷`, `/screen`, System Tray, or global hotkey (`Ctrl+Shift+A`) with self-occlusion (briefly hides overlay so Hana never screenshots herself) and sends directly to your Python server's **Vision Sidecar**.
  - Optional interval or 5-field cron schedule (`*/15 9-17 * * 1-5`) with 64-bit perceptual **dHash** diffing (skips unchanged frames) and *Window-Title-Only* lightweight mode.
- **Timed Stealth Mode (`oa-os`)**:
  - **OFF by default** with configurable auto-off duration timer (e.g. `30 min`) so it never wastes background resources.
  - **Windows**: `WDA_EXCLUDEFROMCAPTURE` (`set_content_protected`) excludes all companion/studio windows from screenshots & Zoom/Teams/Discord/OBS screen sharing while staying visible on your monitor.
  - **Linux (Mint X11 & Wayland)**: Instant Boss Key (`Ctrl+Shift+H`), optional timed Meeting Auto-Hide (PipeWire / active meeting window check only while armed), and 1-click Hyprland `noscreenshare` rule copy button in Settings.
- **Dedicated Desktop Settings UI (`oa-settings`) & On-Demand Full Studio**:
  - Settings (`desktop.json` + `0600` `.api_key`) and Full Studio windows are destroyed on close to keep idle RAM minimal.
  - Optional **Launch at Login** (`tauri-plugin-autostart`), global shortcuts (`tauri-plugin-global-shortcut`), and **Auto-Start Local Python Backend** (`uv run run_server.py`).

## Prerequisites

### Linux Mint / Ubuntu / Debian
```bash
sudo apt update
sudo apt install -y \
  libwebkit2gtk-4.1-dev \
  build-essential \
  curl \
  wget \
  file \
  libxdo-dev \
  libssl-dev \
  libayatana-appindicator3-dev \
  librsvg2-dev \
  scrot \
  xdotool
```
*(Wayland wlroots users: also install `grim` for screen capture.)*

### Windows 10 / 11
- [Rustup](https://rustup.rs/) + Visual Studio C++ Build Tools (WebView2 is built into Windows 10/11).

## Running, Testing & Building Installers

```bash
cd desktop

# Run Rust unit tests across all 4 crates
cargo test -p oa-settings -p oa-pet -p oa-client -p oa-os

# Install Tauri CLI (once)
cargo install tauri-cli

# Run in dev mode
cargo tauri dev

# Build release installers (.deb / .AppImage on Linux, .msi / .exe on Windows)
cargo tauri build
```
