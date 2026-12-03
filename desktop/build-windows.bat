@echo off
setlocal
echo ============================================================
echo   Open Anime Assistant — Windows .exe & Installer Builder
echo ============================================================
cd /d "%~dp0apps\desktop"

where cargo >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Rust/Cargo not found. Install from https://rustup.rs/ first.
  pause
  exit /b 1
)

where cargo-tauri >nul 2>nul
if errorlevel 1 (
  echo Installing Tauri CLI v2...
  cargo install tauri-cli --version "^2" --locked
  if errorlevel 1 (
    echo [ERROR] Failed to install tauri-cli.
    pause
    exit /b 1
  )
)

echo Building standalone Windows .exe and NSIS installer...
cargo tauri build --bundles nsis
if errorlevel 1 (
  echo [ERROR] Build failed.
  pause
  exit /b 1
)

echo.
echo Build complete!
echo   Standalone EXE : desktop\target\release\open-anime-assistant-desktop.exe
echo   NSIS Installer : desktop\target\release\bundle\nsis\
pause

