//! Open Anime Assistant — Rust + Tauri v2 Desktop Companion (Phases 1–4).
//!
//! Windows:
//! - `overlay`: Transparent, frameless, always-on-top, click-through 2D Chibi pet + Interactive Bubble Chat.
//! - `settings`: Dedicated Desktop Settings Manager UI (destroyed on close to keep RAM low).
//! - `studio`: On-demand Full Web Studio loading the live Python server URL (destroyed on close).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use chrono::{DateTime, Local};
use oa_client::{build_ws_url, test_connection, ClientConfig, ConnectionTestResult};
use oa_os::backend::{find_backend_root, is_local_server_url, BackendProcess};
use oa_os::foreground::{read_active_window, ActiveWindowInfo};
use oa_os::scheduler::is_screen_read_due;
use oa_os::screenshot::{capture_screen, is_screen_changed, CapturedScreen};
use oa_os::stealth::{detect_active_meeting_or_screenshare, StealthController, StealthStatus};
use oa_pet::bubble::BubbleState;
use oa_pet::walker::{WalkerState, WorkArea};
use oa_settings::{DesktopSettings, SettingsStore};
use serde::Serialize;
use std::sync::Mutex;
use std::time::Duration;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{
    AppHandle, Emitter, LogicalPosition, LogicalSize, Manager, State, WebviewUrl,
    WebviewWindowBuilder,
};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt as AutostartExt};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

struct AppState {
    store: SettingsStore,
    settings: Mutex<DesktopSettings>,
    walker: Mutex<WalkerState>,
    bubble: Mutex<BubbleState>,
    stealth: Mutex<StealthController>,
    backend: Mutex<BackendProcess>,
    boss_hidden: Mutex<bool>,
    last_dhash: Mutex<Option<u64>>,
    last_screen_run: Mutex<Option<DateTime<Local>>>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct BootstrapPayload {
    settings: DesktopSettings,
    api_key: String,
    ws_url: String,
    walker: WalkerState,
    bubble: BubbleState,
    stealth: StealthStatus,
    work_area: WorkArea,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ScreenCapturePayload {
    prompt: String,
    window: ActiveWindowInfo,
    image: Option<CapturedScreen>,
    scheduled: bool,
}

fn current_work_area(app: &AppHandle) -> WorkArea {
    if let Ok(Some(mon)) = app.primary_monitor() {
        let scale = mon.scale_factor().max(1.0);
        let wa = mon.work_area();
        return WorkArea {
            x: (wa.position.x as f64 / scale) as f32,
            y: (wa.position.y as f64 / scale) as f32,
            width: (wa.size.width as f64 / scale) as f32,
            height: (wa.size.height as f64 / scale) as f32,
        };
    }
    WorkArea::default()
}

fn apply_content_protection_all(app: &AppHandle, protected: bool) {
    for label in ["overlay", "bubble", "settings", "studio"] {
        if let Some(win) = app.get_webview_window(label) {
            let _ = win.set_content_protected(protected);
        }
    }
}

fn position_bubble_above_pet(app: &AppHandle) {
    let Some(bubble) = app.get_webview_window("bubble") else {
        return;
    };
    let area = current_work_area(app);
    let bw = 400.0_f64;
    let bh = 320.0_f64;
    let (pet_cx, pet_top_y) = if let Some(pet) = app.get_webview_window("overlay") {
        let scale = pet.scale_factor().unwrap_or(1.0).max(1.0);
        let pos = pet.outer_position().ok();
        let size = pet.inner_size().ok();
        match (pos, size) {
            (Some(p), Some(s)) => (
                p.x as f64 / scale + (s.width as f64 / scale) / 2.0,
                p.y as f64 / scale,
            ),
            _ => (area.x as f64 + area.width as f64 - 140.0, area.y as f64 + area.height as f64 - 124.0),
        }
    } else {
        (area.x as f64 + area.width as f64 - 140.0, area.y as f64 + area.height as f64 - 124.0)
    };

    let min_x = area.x as f64 + 8.0;
    let max_x = (area.x as f64 + area.width as f64 - bw - 8.0).max(min_x);
    let min_y = area.y as f64 + 8.0;
    let max_y = (area.y as f64 + area.height as f64 - bh - 8.0).max(min_y);
    let bx = (pet_cx - bw / 2.0).clamp(min_x, max_x);
    let by = (pet_top_y - bh - 8.0).clamp(min_y, max_y);
    let _ = bubble.set_position(LogicalPosition::new(bx, by));
}

fn ensure_bubble_window(app: &AppHandle, show_and_focus: bool) -> tauri::Result<()> {
    if let Some(win) = app.get_webview_window("bubble") {
        position_bubble_above_pet(app);
        if show_and_focus {
            let _ = win.show();
            let _ = win.set_focus();
        }
        return Ok(());
    }
    let win = WebviewWindowBuilder::new(
        app,
        "bubble",
        WebviewUrl::App("bubble/index.html".into()),
    )
    .title("Hana Bubble Chat")
    .inner_size(400.0, 320.0)
    .transparent(true)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .resizable(false)
    .shadow(false)
    .visible(show_and_focus)
    .build()?;

    if let Some(state) = app.try_state::<AppState>() {
        if state.stealth.lock().unwrap().is_active() {
            let _ = win.set_content_protected(true);
        }
    }
    position_bubble_above_pet(app);
    if show_and_focus {
        let _ = win.set_focus();
    }
    Ok(())
}

#[tauri::command]
fn bubble_toggle(app: AppHandle) -> Result<bool, String> {
    if let Some(win) = app.get_webview_window("bubble") {
        if win.is_visible().unwrap_or(false) {
            let _ = win.hide();
            let _ = app.emit("desktop:bubble-visibility", false);
            return Ok(false);
        }
        position_bubble_above_pet(&app);
        let _ = win.show();
        let _ = win.set_focus();
        let _ = app.emit("desktop:bubble-visibility", true);
        return Ok(true);
    }
    ensure_bubble_window(&app, true).map_err(|e| e.to_string())?;
    let _ = app.emit("desktop:bubble-visibility", true);
    Ok(true)
}

#[tauri::command]
fn bubble_open(app: AppHandle) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("bubble") {
        if win.is_visible().unwrap_or(false) {
            return Ok(());
        }
    }
    ensure_bubble_window(&app, true).map_err(|e| e.to_string())?;
    let _ = app.emit("desktop:bubble-visibility", true);
    Ok(())
}

#[tauri::command]
fn bubble_close(app: AppHandle) {
    if let Some(win) = app.get_webview_window("bubble") {
        let _ = win.hide();
    }
    let _ = app.emit("desktop:bubble-visibility", false);
}

#[tauri::command]
fn pet_set_position(app: AppHandle, x: i32, y: i32) {
    if let Some(win) = app.get_webview_window("overlay") {
        let _ = win.set_position(LogicalPosition::new(x as f64, y as f64));
    }
    if let Some(bubble) = app.get_webview_window("bubble") {
        if bubble.is_visible().unwrap_or(false) {
            position_bubble_above_pet(&app);
        }
    }
}

fn ensure_overlay_window(app: &AppHandle) -> tauri::Result<()> {
    if let Some(win) = app.get_webview_window("overlay") {
        let _ = win.show();
        return Ok(());
    }
    let area = current_work_area(app);
    let (init_w, init_h) = if let Some(state) = app.try_state::<AppState>() {
        let cfg = state.settings.lock().unwrap().clone();
        match cfg.companion.avatar_mode {
            oa_settings::AvatarMode::CompactLive2d => (292.0_f32, 332.0_f32),
            oa_settings::AvatarMode::FullLive2d => (392.0_f32, 452.0_f32),
            oa_settings::AvatarMode::ChibiSprite => {
                let sc = cfg.companion.scale.clamp(0.55, 2.2);
                let sz = (192.0 * sc).round();
                (sz + 12.0, sz)
            }
        }
    } else {
        (204.0_f32, 192.0_f32)
    };
    let init_x = (area.x + area.width - init_w - 80.0).max(area.x);
    let init_y = (area.y + area.height - init_h).max(area.y);

    let win = WebviewWindowBuilder::new(
        app,
        "overlay",
        WebviewUrl::App("overlay/index.html".into()),
    )
    .title("Open Anime Assistant Companion")
    .inner_size(init_w as f64, init_h as f64)
    .position(init_x as f64, init_y as f64)
    .transparent(true)
    .decorations(false)
    .always_on_top(true)
    .skip_taskbar(true)
    .resizable(true)
    .shadow(false)
    .build()?;

    let _ = win.set_ignore_cursor_events(false);
    let _ = win.set_position(LogicalPosition::new(init_x as f64, init_y as f64));
    if let Some(state) = app.try_state::<AppState>() {
        if state.stealth.lock().unwrap().is_active() {
            let _ = win.set_content_protected(true);
        }
    }
    Ok(())
}

fn open_settings_window(app: &AppHandle) -> tauri::Result<()> {
    if let Some(win) = app.get_webview_window("settings") {
        let _ = win.show();
        let _ = win.set_focus();
        return Ok(());
    }
    let win = WebviewWindowBuilder::new(
        app,
        "settings",
        WebviewUrl::App("settings/index.html".into()),
    )
    .title("Open Anime Assistant — Desktop Settings")
    .inner_size(760.0, 620.0)
    .min_inner_size(640.0, 500.0)
    .center()
    .build()?;
    if let Some(state) = app.try_state::<AppState>() {
        if state.stealth.lock().unwrap().is_active() {
            let _ = win.set_content_protected(true);
        }
    }
    Ok(())
}

fn open_studio_window(_app: &AppHandle, state: &AppState) -> tauri::Result<()> {
    let cfg = state.settings.lock().unwrap().clone();
    let api_key = state.store.load_api_key();
    let base = cfg.connection.server_url.trim().trim_end_matches('/');
    let url = if api_key.is_empty() {
        base.to_string()
    } else {
        format!("{base}/?api_key={api_key}")
    };
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", &url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(&url).spawn();
    }
    Ok(())
}

fn custom_sprite_path(store: &SettingsStore, slot: Option<&str>) -> std::path::PathBuf {
    let fname = match slot.unwrap_or("idle") {
        "walk" => "custom_sprite_walk.txt",
        "sit" => "custom_sprite_sit.txt",
        "sleep" => "custom_sprite_sleep.txt",
        "drag" => "custom_sprite_drag.txt",
        "fall" => "custom_sprite_fall.txt",
        "talk" => "custom_sprite_talk.txt",
        _ => "custom_sprite.txt",
    };
    store.settings_path().with_file_name(fname)
}

fn custom_sprite_meta_path(store: &SettingsStore) -> std::path::PathBuf {
    store.settings_path().with_file_name("custom_sprite_meta.json")
}

fn read_sprite_meta(store: &SettingsStore) -> std::collections::HashMap<String, String> {
    std::fs::read_to_string(custom_sprite_meta_path(store))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn write_sprite_meta(
    store: &SettingsStore,
    meta: &std::collections::HashMap<String, String>,
) {
    let path = custom_sprite_meta_path(store);
    if let Ok(json) = serde_json::to_string_pretty(meta) {
        let _ = std::fs::write(path, json);
    }
}

#[tauri::command]
fn pet_save_custom_sprite(
    app: AppHandle,
    state: State<'_, AppState>,
    data_url: String,
    slot: Option<String>,
    file_name: Option<String>,
) -> Result<(), String> {
    let slot_name = slot.as_deref().unwrap_or("idle").to_string();
    let path = custom_sprite_path(&state.store, Some(&slot_name));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let trimmed = data_url.trim();
    let mut meta = read_sprite_meta(&state.store);
    if trimmed.is_empty() {
        let _ = std::fs::remove_file(&path);
        meta.remove(&slot_name);
    } else {
        if trimmed.len() > 16 * 1024 * 1024 {
            return Err("Sprite image exceeds 16 MB limit.".to_string());
        }
        std::fs::write(&path, trimmed).map_err(|e| e.to_string())?;
        let fname = file_name
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{slot_name}_sprite"));
        meta.insert(slot_name.clone(), fname);
    }
    write_sprite_meta(&state.store, &meta);
    let _ = app.emit(
        "desktop:custom-sprite-updated",
        serde_json::json!({ "slot": slot_name, "dataUrl": trimmed }),
    );
    Ok(())
}

#[tauri::command]
fn pet_load_custom_sprite(
    state: State<'_, AppState>,
    slot: Option<String>,
) -> String {
    let path = custom_sprite_path(&state.store, slot.as_deref());
    std::fs::read_to_string(path).unwrap_or_default()
}

#[tauri::command]
fn pet_sprite_inventory(state: State<'_, AppState>) -> serde_json::Value {
    let meta = read_sprite_meta(&state.store);
    let mut map = serde_json::Map::new();
    for slot in ["idle", "walk", "sit", "talk", "sleep", "drag", "fall"] {
        let path = custom_sprite_path(&state.store, Some(slot));
        let data_url = std::fs::read_to_string(&path).unwrap_or_default();
        let active = !data_url.trim().is_empty();
        let file_name = if active {
            meta.get(slot)
                .cloned()
                .unwrap_or_else(|| format!("custom_{slot}"))
        } else {
            String::new()
        };
        let size_kb = if active {
            // Base64 payload is ~4/3 of raw bytes
            (data_url.len() * 3 / 4) / 1024
        } else {
            0
        };
        map.insert(
            slot.to_string(),
            serde_json::json!({
                "active": active,
                "fileName": file_name,
                "sizeKb": size_kb,
                "dataUrl": data_url,
            }),
        );
    }
    serde_json::Value::Object(map)
}

#[tauri::command]
fn os_idle_seconds() -> u64 {
    oa_os::idle::system_idle_seconds()
}

#[tauri::command]
fn pet_set_speaking(app: AppHandle, speaking: bool) {
    let _ = app.emit("desktop:speaking-state", speaking);
}

#[tauri::command]
async fn pet_speak_reaction(
    state: State<'_, AppState>,
    text: String,
) -> Result<String, String> {
    let cfg = state.settings.lock().map_err(|e| e.to_string())?.clone();
    if !cfg.companion.voice_reactions {
        return Ok(String::new());
    }
    let api_key = state.store.load_api_key();
    let client_cfg = ClientConfig {
        server_url: cfg.connection.server_url,
        api_key,
        accept_self_signed_tls: cfg.connection.accept_self_signed_tls,
    };
    oa_client::synthesize_reaction_audio(&client_cfg, &text).await
}

/// Capture the current screen with self-occlusion (hides overlay briefly so Hana never captures herself).
async fn perform_screen_capture(
    app: &AppHandle,
    max_resolution: u32,
    window_title_only: bool,
) -> Result<(ActiveWindowInfo, Option<CapturedScreen>), String> {
    let win_info = tokio::task::spawn_blocking(read_active_window)
        .await
        .unwrap_or_default();

    if window_title_only {
        return Ok((win_info, None));
    }

    let overlay_was_visible = app
        .get_webview_window("overlay")
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false);
    let bubble_was_visible = app
        .get_webview_window("bubble")
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false);

    if overlay_was_visible {
        if let Some(w) = app.get_webview_window("overlay") {
            let _ = w.hide();
        }
    }
    if bubble_was_visible {
        if let Some(w) = app.get_webview_window("bubble") {
            let _ = w.hide();
        }
    }
    if overlay_was_visible || bubble_was_visible {
        tokio::time::sleep(Duration::from_millis(80)).await;
    }

    let res = tokio::task::spawn_blocking(move || capture_screen(max_resolution))
        .await
        .map_err(|e| format!("Capture task failed: {e}"))?;

    if overlay_was_visible {
        if let Some(w) = app.get_webview_window("overlay") {
            let _ = w.show();
            let _ = w.set_always_on_top(true);
        }
    }
    if bubble_was_visible {
        if let Some(w) = app.get_webview_window("bubble") {
            let _ = w.show();
            let _ = w.set_always_on_top(true);
        }
    }

    let frame = res?;
    Ok((win_info, Some(frame)))
}

#[tauri::command]
fn desktop_bootstrap(app: AppHandle, state: State<'_, AppState>) -> BootstrapPayload {
    let settings = state.settings.lock().unwrap().clone();
    let api_key = state.store.load_api_key();
    let ws_url = build_ws_url(&settings.connection.server_url, &api_key)
        .unwrap_or_else(|_| "ws://127.0.0.1:12393/client-ws".to_string());
    let walker = state.walker.lock().unwrap().clone();
    let bubble = state.bubble.lock().unwrap().clone();
    let stealth = state.stealth.lock().unwrap().status();
    let work_area = current_work_area(&app);
    BootstrapPayload {
        settings,
        api_key,
        ws_url,
        walker,
        bubble,
        stealth,
        work_area,
    }
}

#[tauri::command]
fn settings_get(state: State<'_, AppState>) -> DesktopSettings {
    state.settings.lock().unwrap().clone()
}

fn sync_autostart_and_shortcuts(app: &AppHandle, cfg: &DesktopSettings) {
    // 1. Sync Launch-at-Login
    let autolaunch = app.autolaunch();
    if cfg.hotkeys.launch_at_login {
        let _ = autolaunch.enable();
    } else {
        let _ = autolaunch.disable();
    }

    // 2. Re-register global shortcuts (best-effort; skips invalid/conflicting bindings)
    let gs = app.global_shortcut();
    let _ = gs.unregister_all();

    let toggle_hk = cfg.hotkeys.toggle_bubble.trim().to_string();
    if !toggle_hk.is_empty() {
        let _ = gs.on_shortcut(toggle_hk.as_str(), |app, _shortcut, event| {
            if event.state == ShortcutState::Pressed {
                let _ = ensure_overlay_window(app);
                let _ = bubble_toggle(app.clone());
            }
        });
    }

    let screen_hk = cfg.hotkeys.capture_screen.trim().to_string();
    if !screen_hk.is_empty() {
        let _ = gs.on_shortcut(screen_hk.as_str(), |app, _shortcut, event| {
            if event.state == ShortcutState::Pressed {
                let _ = ensure_overlay_window(app);
                let _ = app.emit("desktop:trigger-screen-capture", ());
            }
        });
    }

    let boss_hk = cfg.hotkeys.boss_key.trim().to_string();
    if !boss_hk.is_empty() {
        let _ = gs.on_shortcut(boss_hk.as_str(), |app, _shortcut, event| {
            if event.state == ShortcutState::Pressed {
                if let Some(state) = app.try_state::<AppState>() {
                    let _ = stealth_boss_toggle(app.clone(), state);
                }
            }
        });
    }
}

fn maybe_autostart_backend(cfg: &DesktopSettings, state: &AppState) {
    if !cfg.connection.auto_start_backend || !is_local_server_url(&cfg.connection.server_url) {
        return;
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(root) = find_backend_root(&cwd) {
            if let Err(err) = state.backend.lock().unwrap().start(&root) {
                tracing::warn!("Could not auto-start local Python backend: {err}");
            }
        }
    }
}

#[tauri::command]
fn settings_save(
    app: AppHandle,
    state: State<'_, AppState>,
    settings: DesktopSettings,
) -> Result<DesktopSettings, String> {
    let saved = state.store.save(&settings).map_err(|e| e.to_string())?;
    {
        let mut guard = state.settings.lock().unwrap();
        *guard = saved.clone();
    }
    {
        let mut walker = state.walker.lock().unwrap();
        walker.walk_enabled = saved.companion.walk_enabled;
        walker.walk_speed = saved.companion.walk_speed;
        walker.pause_on_hover = saved.companion.pause_on_hover;
    }
    {
        let mut bubble = state.bubble.lock().unwrap();
        bubble.auto_dismiss_secs = saved.bubble.auto_dismiss_secs;
    }
    // Sync Stealth controller with saved toggle
    let stealth_status = {
        let mut stealth = state.stealth.lock().unwrap();
        if saved.stealth.enabled && !stealth.is_active() {
            stealth.arm(saved.stealth.duration_minutes);
        } else if !saved.stealth.enabled && stealth.is_active() {
            stealth.disarm();
        }
        stealth.status()
    };
    apply_content_protection_all(&app, stealth_status.active);
    sync_autostart_and_shortcuts(&app, &saved);
    maybe_autostart_backend(&saved, &state);
    let _ = app.emit("desktop:stealth-updated", &stealth_status);
    let _ = app.emit("desktop:settings-updated", &saved);
    Ok(saved)
}

#[tauri::command]
fn api_key_get(state: State<'_, AppState>) -> String {
    state.store.load_api_key()
}

#[tauri::command]
fn api_key_set(app: AppHandle, state: State<'_, AppState>, api_key: String) -> Result<(), String> {
    state.store.save_api_key(&api_key).map_err(|e| e.to_string())?;
    let settings = state.settings.lock().unwrap().clone();
    let ws_url = build_ws_url(&settings.connection.server_url, &api_key)
        .unwrap_or_else(|_| "ws://127.0.0.1:12393/client-ws".to_string());
    let _ = app.emit("desktop:ws-url-updated", ws_url);
    Ok(())
}

#[tauri::command]
async fn settings_test_connection(
    server_url: String,
    api_key: String,
    accept_self_signed_tls: bool,
) -> ConnectionTestResult {
    test_connection(&ClientConfig {
        server_url,
        api_key,
        accept_self_signed_tls,
    })
    .await
}

#[tauri::command]
async fn screen_capture_now(
    app: AppHandle,
    state: State<'_, AppState>,
    prompt: Option<String>,
) -> Result<ScreenCapturePayload, String> {
    let cfg = state.settings.lock().unwrap().screen_read.clone();
    let (win_info, frame) =
        perform_screen_capture(&app, cfg.max_resolution, cfg.window_title_only).await?;
    if let Some(ref f) = frame {
        *state.last_dhash.lock().unwrap() = Some(f.dhash);
    }
    let default_prompt = if win_info.title.is_empty() {
        "Take a quick look at my current screen and let me know if I need anything.".to_string()
    } else {
        format!(
            "Here is my current screen (active window: {}). What do you see?",
            win_info.title
        )
    };
    Ok(ScreenCapturePayload {
        prompt: prompt.unwrap_or(default_prompt),
        window: win_info,
        image: frame,
        scheduled: false,
    })
}

#[tauri::command]
fn stealth_status(state: State<'_, AppState>) -> StealthStatus {
    state.stealth.lock().unwrap().status()
}

#[tauri::command]
fn stealth_arm(
    app: AppHandle,
    state: State<'_, AppState>,
    duration_minutes: u32,
) -> StealthStatus {
    let status = {
        let mut stealth = state.stealth.lock().unwrap();
        stealth.arm(duration_minutes);
        stealth.status()
    };
    apply_content_protection_all(&app, true);
    let _ = app.emit("desktop:stealth-updated", &status);
    status
}

#[tauri::command]
fn stealth_disarm(app: AppHandle, state: State<'_, AppState>) -> StealthStatus {
    let status = {
        let mut stealth = state.stealth.lock().unwrap();
        stealth.disarm();
        stealth.status()
    };
    apply_content_protection_all(&app, false);
    if !*state.boss_hidden.lock().unwrap() {
        if let Some(w) = app.get_webview_window("overlay") {
            let _ = w.show();
        }
    }
    let _ = app.emit("desktop:stealth-updated", &status);
    status
}

#[tauri::command]
fn stealth_boss_toggle(app: AppHandle, state: State<'_, AppState>) -> bool {
    let mut hidden = state.boss_hidden.lock().unwrap();
    *hidden = !*hidden;
    for label in ["overlay", "settings", "studio"] {
        if let Some(w) = app.get_webview_window(label) {
            if *hidden {
                let _ = w.hide();
            } else if label == "overlay" {
                let _ = w.show();
            }
        }
    }
    *hidden
}

#[tauri::command]
fn pet_set_hover(_app: AppHandle, _hovering: bool) {
    // Compact moving window is always interactive on the pet/bubble without blocking the desktop.
}

#[tauri::command]
fn pet_set_window_rect(app: AppHandle, x: i32, y: i32, width: u32, height: u32) {
    if let Some(win) = app.get_webview_window("overlay") {
        let target_w = width.max(100) as f64;
        let target_h = height.max(100) as f64;
        let cur_h = win
            .inner_size()
            .ok()
            .map(|s| s.height as f64 / win.scale_factor().unwrap_or(1.0).max(1.0))
            .unwrap_or(target_h);
        if target_h > cur_h {
            // Expanding upward: move up first, then resize so WM doesn't clamp & bounce.
            let _ = win.set_position(LogicalPosition::new(x as f64, y as f64));
            let _ = win.set_size(LogicalSize::new(target_w, target_h));
        } else {
            // Shrinking or walking: resize first, then position cleanly.
            let _ = win.set_size(LogicalSize::new(target_w, target_h));
            let _ = win.set_position(LogicalPosition::new(x as f64, y as f64));
        }
    }
}

#[tauri::command]
fn pet_toggle_walk(app: AppHandle, state: State<'_, AppState>) -> Result<bool, String> {
    let mut cfg = state.settings.lock().unwrap().clone();
    cfg.companion.walk_enabled = !cfg.companion.walk_enabled;
    let saved = settings_save(app, state, cfg)?;
    Ok(saved.companion.walk_enabled)
}

#[tauri::command]
fn studio_open(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    open_studio_window(&app, &state).map_err(|e| e.to_string())
}

#[tauri::command]
fn settings_open(app: AppHandle) -> Result<(), String> {
    open_settings_window(&app).map_err(|e| e.to_string())
}

#[tauri::command]
fn app_quit(app: AppHandle, state: State<'_, AppState>) {
    state.backend.lock().unwrap().stop();
    app.exit(0);
}

fn spawn_background_scheduler(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(5));
        loop {
            interval.tick().await;
            let Some(state) = app.try_state::<AppState>() else {
                continue;
            };

            // 1. Timed Stealth expiry + optional Linux Meeting Auto-Hide (ONLY when armed)
            let (stealth_active, meeting_watch) = {
                let cfg = state.settings.lock().unwrap().stealth.clone();
                let mut stealth = state.stealth.lock().unwrap();
                let expired = stealth.tick();
                if expired {
                    let st = stealth.status();
                    drop(stealth);
                    apply_content_protection_all(&app, false);
                    if !*state.boss_hidden.lock().unwrap() {
                        if let Some(w) = app.get_webview_window("overlay") {
                            let _ = w.show();
                        }
                    }
                    let _ = app.emit("desktop:stealth-updated", &st);
                    (false, false)
                } else {
                    (stealth.is_active(), cfg.meeting_auto_hide)
                }
            };

            if stealth_active && meeting_watch {
                let in_meeting = tokio::task::spawn_blocking(detect_active_meeting_or_screenshare)
                    .await
                    .unwrap_or(false);
                let mut stealth = state.stealth.lock().unwrap();
                if in_meeting != stealth.meeting_detected {
                    stealth.meeting_detected = in_meeting;
                    stealth.hidden_for_meeting = in_meeting;
                    let st = stealth.status();
                    drop(stealth);
                    if let Some(w) = app.get_webview_window("overlay") {
                        if in_meeting {
                            let _ = w.hide();
                        } else if !*state.boss_hidden.lock().unwrap() {
                            let _ = w.show();
                        }
                    }
                    let _ = app.emit("desktop:stealth-updated", &st);
                }
            }

            // 2. Scheduled Cron / Interval Screen Reading (ONLY when cron_enabled == true)
            let sr = state.settings.lock().unwrap().screen_read.clone();
            if sr.cron_enabled {
                let now = Local::now();
                let last_run = *state.last_screen_run.lock().unwrap();
                if is_screen_read_due(
                    sr.cron_enabled,
                    sr.interval_minutes,
                    &sr.cron_expression,
                    now,
                    last_run,
                ) {
                    *state.last_screen_run.lock().unwrap() = Some(now);
                    if let Ok((win_info, frame)) =
                        perform_screen_capture(&app, sr.max_resolution, sr.window_title_only).await
                    {
                        let should_emit = match (&frame, sr.skip_if_unchanged) {
                            (Some(f), true) => {
                                let mut prev = state.last_dhash.lock().unwrap();
                                let changed = is_screen_changed(*prev, f.dhash, 4);
                                *prev = Some(f.dhash);
                                changed
                            }
                            (Some(f), false) => {
                                *state.last_dhash.lock().unwrap() = Some(f.dhash);
                                true
                            }
                            (None, _) => !win_info.title.is_empty(),
                        };
                        if should_emit {
                            let payload = ScreenCapturePayload {
                                prompt: format!(
                                    "[Scheduled Screen Check — active window: {}] Briefly note anything helpful or stay quiet if nothing needs attention.",
                                    if win_info.title.is_empty() { "Unknown" } else { &win_info.title }
                                ),
                                window: win_info,
                                image: frame,
                                scheduled: true,
                            };
                            let _ = app.emit("desktop:screen-captured", &payload);
                        }
                    }
                }
            }
        }
    });
}

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let toggle_bubble = MenuItem::with_id(app, "toggle_bubble", "Toggle Bubble Chat", true, None::<&str>)?;
    let capture_screen = MenuItem::with_id(app, "capture_screen", "Capture Screen & Ask Hana", true, None::<&str>)?;
    let open_studio = MenuItem::with_id(app, "open_studio", "Open Web App in Browser", true, None::<&str>)?;
    let toggle_walk = MenuItem::with_id(app, "toggle_walk", "Toggle Walk Mode", true, None::<&str>)?;
    let stealth_30 = MenuItem::with_id(app, "stealth_30", "Arm Stealth Mode (30 min)", true, None::<&str>)?;
    let stealth_off = MenuItem::with_id(app, "stealth_off", "Disarm Stealth Mode", true, None::<&str>)?;
    let boss_toggle = MenuItem::with_id(app, "boss_toggle", "Boss Key (Hide / Restore All)", true, None::<&str>)?;
    let open_settings = MenuItem::with_id(app, "open_settings", "Desktop Settings...", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;

    let menu = Menu::with_items(
        app,
        &[
            &toggle_bubble,
            &capture_screen,
            &open_studio,
            &toggle_walk,
            &sep,
            &stealth_30,
            &stealth_off,
            &boss_toggle,
            &open_settings,
            &sep,
            &quit,
        ],
    )?;

    let mut tray_builder = TrayIconBuilder::with_id("oa-tray")
        .menu(&menu)
        .tooltip("Open Anime Assistant");
    if let Ok(icon) = tauri::image::Image::from_bytes(include_bytes!("../icons/32x32.png")) {
        tray_builder = tray_builder.icon(icon);
    }
    tray_builder
        .on_menu_event(|app, event| match event.id.as_ref() {
            "toggle_bubble" => {
                let _ = ensure_overlay_window(app);
                let _ = bubble_toggle(app.clone());
            }
            "capture_screen" => {
                let _ = ensure_overlay_window(app);
                let _ = app.emit("desktop:trigger-screen-capture", ());
            }
            "open_studio" => {
                let state = app.state::<AppState>();
                let _ = open_studio_window(app, &state);
            }
            "toggle_walk" => {
                let _ = app.emit("desktop:toggle-walk", ());
            }
            "stealth_30" => {
                let state = app.state::<AppState>();
                let _ = stealth_arm(app.clone(), state, 30);
            }
            "stealth_off" => {
                let state = app.state::<AppState>();
                let _ = stealth_disarm(app.clone(), state);
            }
            "boss_toggle" => {
                let state = app.state::<AppState>();
                let _ = stealth_boss_toggle(app.clone(), state);
            }
            "open_settings" => {
                let _ = open_settings_window(app);
            }
            "quit" => {
                if let Some(state) = app.try_state::<AppState>() {
                    state.backend.lock().unwrap().stop();
                }
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                let _ = ensure_overlay_window(app);
                let _ = bubble_toggle(app.clone());
            }
        })
        .build(app)?;
    Ok(())
}

fn main() {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        }
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let store = SettingsStore::default_store();
    let settings = store.load();
    let mut walker = WalkerState::new(WorkArea::default(), 112.0, 112.0);
    walker.walk_enabled = settings.companion.walk_enabled;
    walker.walk_speed = settings.companion.walk_speed;
    walker.pause_on_hover = settings.companion.pause_on_hover;

    let mut bubble = BubbleState::default();
    bubble.auto_dismiss_secs = settings.bubble.auto_dismiss_secs;

    let mut stealth = StealthController::new();
    if settings.stealth.enabled {
        stealth.arm(settings.stealth.duration_minutes);
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            None,
        ))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(AppState {
            store,
            settings: Mutex::new(settings.clone()),
            walker: Mutex::new(walker),
            bubble: Mutex::new(bubble),
            stealth: Mutex::new(stealth),
            backend: Mutex::new(BackendProcess::new()),
            boss_hidden: Mutex::new(false),
            last_dhash: Mutex::new(None),
            last_screen_run: Mutex::new(None),
        })
        .invoke_handler(tauri::generate_handler![
            desktop_bootstrap,
            settings_get,
            settings_save,
            api_key_get,
            api_key_set,
            settings_test_connection,
            screen_capture_now,
            stealth_status,
            stealth_arm,
            stealth_disarm,
            stealth_boss_toggle,
            pet_set_hover,
            pet_set_position,
            pet_set_window_rect,
            pet_toggle_walk,
            pet_save_custom_sprite,
            pet_load_custom_sprite,
            pet_sprite_inventory,
            os_idle_seconds,
            pet_set_speaking,
            pet_speak_reaction,
            bubble_toggle,
            bubble_open,
            bubble_close,
            studio_open,
            settings_open,
            app_quit,
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            build_tray(&handle)?;
            sync_autostart_and_shortcuts(&handle, &settings);
            if let Some(state) = handle.try_state::<AppState>() {
                maybe_autostart_backend(&settings, &state);
            }
            spawn_background_scheduler(handle.clone());
            if settings.companion.start_visible {
                let _ = ensure_overlay_window(&handle);
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Open Anime Assistant desktop app");
}
