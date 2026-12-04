//! Persistent desktop settings manager and restricted-permission API key store
//! for the Open Anime Assistant desktop companion.

use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DesktopSettings {
    #[serde(default)]
    pub connection: ConnectionSettings,
    #[serde(default)]
    pub companion: CompanionSettings,
    #[serde(default)]
    pub bubble: BubbleSettings,
    #[serde(default)]
    pub screen_read: ScreenReadSettings,
    #[serde(default)]
    pub stealth: StealthSettings,
    #[serde(default)]
    pub hotkeys: HotkeySettings,
}

impl Default for DesktopSettings {
    fn default() -> Self {
        Self {
            connection: ConnectionSettings::default(),
            companion: CompanionSettings::default(),
            bubble: BubbleSettings::default(),
            screen_read: ScreenReadSettings::default(),
            stealth: StealthSettings::default(),
            hotkeys: HotkeySettings::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ConnectionSettings {
    pub server_url: String,
    pub auto_start_backend: bool,
    pub accept_self_signed_tls: bool,
}

impl Default for ConnectionSettings {
    fn default() -> Self {
        Self {
            server_url: "http://127.0.0.1:12393".to_string(),
            auto_start_backend: false,
            accept_self_signed_tls: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum AvatarMode {
    ChibiSprite,
    CompactLive2d,
    FullLive2d,
}

impl Default for AvatarMode {
    fn default() -> Self {
        Self::ChibiSprite
    }
}

fn default_afk_sleep_secs() -> u32 {
    60
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct CompanionSettings {
    pub avatar_mode: AvatarMode,
    pub sprite_pack: String,
    pub scale: f32,
    pub opacity: f32,
    pub walk_enabled: bool,
    pub walk_speed: f32,
    pub pause_on_hover: bool,
    pub start_visible: bool,
    #[serde(default = "default_afk_sleep_secs")]
    pub afk_sleep_secs: u32,
    #[serde(default = "default_true")]
    pub voice_reactions: bool,
    #[serde(default)]
    pub monitor_index: Option<usize>,
}

impl Default for CompanionSettings {
    fn default() -> Self {
        Self {
            avatar_mode: AvatarMode::ChibiSprite,
            sprite_pack: "default-chibi".to_string(),
            scale: 1.0,
            opacity: 1.0,
            walk_enabled: true,
            walk_speed: 55.0,
            pause_on_hover: true,
            start_visible: true,
            afk_sleep_secs: default_afk_sleep_secs(),
            voice_reactions: true,
            monitor_index: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct BubbleSettings {
    pub theme: String,
    pub font_size: u16,
    pub auto_open_on_reminder: bool,
    pub auto_dismiss_secs: u32,
}

impl Default for BubbleSettings {
    fn default() -> Self {
        Self {
            theme: "glass".to_string(),
            font_size: 13,
            auto_open_on_reminder: true,
            auto_dismiss_secs: 0,
        }
    }
}

fn default_cache_frames() -> u32 {
    3
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ScreenReadSettings {
    pub cron_enabled: bool,
    pub interval_minutes: u32,
    pub cron_expression: String,
    pub skip_if_unchanged: bool,
    pub max_resolution: u32,
    pub window_title_only: bool,
    #[serde(default)]
    pub proactive_comment: bool,
    #[serde(default = "default_cache_frames")]
    pub cache_frames: u32,
    #[serde(default = "default_true")]
    pub include_running_apps: bool,
    #[serde(default = "default_true")]
    pub include_now_playing: bool,
}

impl Default for ScreenReadSettings {
    fn default() -> Self {
        Self {
            cron_enabled: false,
            interval_minutes: 5,
            cron_expression: String::new(),
            skip_if_unchanged: true,
            max_resolution: 1280,
            window_title_only: false,
            proactive_comment: false,
            cache_frames: default_cache_frames(),
            include_running_apps: true,
            include_now_playing: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StealthSettings {
    pub enabled: bool,
    pub duration_minutes: u32,
    pub meeting_auto_hide: bool,
}

impl Default for StealthSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            duration_minutes: 30,
            meeting_auto_hide: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HotkeySettings {
    pub toggle_bubble: String,
    pub capture_screen: String,
    pub push_to_talk: String,
    pub boss_key: String,
    pub launch_at_login: bool,
}

impl Default for HotkeySettings {
    fn default() -> Self {
        Self {
            toggle_bubble: "Ctrl+Shift+Space".to_string(),
            capture_screen: "Ctrl+Shift+A".to_string(),
            push_to_talk: "Ctrl+Shift+V".to_string(),
            boss_key: "Ctrl+Shift+H".to_string(),
            launch_at_login: false,
        }
    }
}

impl DesktopSettings {
    /// Clamp numeric settings to safe ranges and normalize URLs.
    pub fn sanitize(&mut self) {
        self.connection.server_url = self
            .connection
            .server_url
            .trim()
            .trim_end_matches('/')
            .to_string();
        if self.connection.server_url.is_empty() {
            self.connection.server_url = ConnectionSettings::default().server_url;
        }
        self.companion.scale = self.companion.scale.clamp(0.5, 2.5);
        self.companion.opacity = self.companion.opacity.clamp(0.25, 1.0);
        self.companion.walk_speed = self.companion.walk_speed.clamp(10.0, 220.0);
        self.bubble.font_size = self.bubble.font_size.clamp(11, 22);
        if !matches!(self.bubble.theme.as_str(), "dark" | "light" | "glass") {
            self.bubble.theme = "glass".to_string();
        }
        self.screen_read.interval_minutes = self.screen_read.interval_minutes.clamp(1, 240);
        self.screen_read.max_resolution = self.screen_read.max_resolution.clamp(640, 2560);
        self.stealth.duration_minutes = self.stealth.duration_minutes.min(480);
    }
}

/// Manages `desktop.json` and the restricted `.api_key` file inside a config directory.
#[derive(Debug, Clone)]
pub struct SettingsStore {
    config_dir: PathBuf,
}

impl SettingsStore {
    pub fn default_store() -> Self {
        let dir = directories::ProjectDirs::from("com", "open-anime-assistant", "desktop")
            .map(|p| p.config_dir().to_path_buf())
            .unwrap_or_else(|| PathBuf::from(".open-anime-assistant"));
        Self { config_dir: dir }
    }

    pub fn with_dir(config_dir: impl AsRef<Path>) -> Self {
        Self {
            config_dir: config_dir.as_ref().to_path_buf(),
        }
    }

    pub fn settings_path(&self) -> PathBuf {
        self.config_dir.join("desktop.json")
    }

    pub fn api_key_path(&self) -> PathBuf {
        self.config_dir.join(".api_key")
    }

    pub fn load(&self) -> DesktopSettings {
        let path = self.settings_path();
        match fs::read_to_string(&path) {
            Ok(raw) => {
                let mut parsed: DesktopSettings =
                    serde_json::from_str(&raw).unwrap_or_else(|_| DesktopSettings::default());
                parsed.sanitize();
                parsed
            }
            Err(_) => DesktopSettings::default(),
        }
    }

    pub fn save(&self, settings: &DesktopSettings) -> io::Result<DesktopSettings> {
        fs::create_dir_all(&self.config_dir)?;
        let mut clean = settings.clone();
        clean.sanitize();
        let json = serde_json::to_string_pretty(&clean)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let tmp = self.config_dir.join("desktop.json.tmp");
        fs::write(&tmp, json)?;
        fs::rename(&tmp, self.settings_path())?;
        Ok(clean)
    }

    pub fn load_api_key(&self) -> String {
        fs::read_to_string(self.api_key_path())
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    }

    pub fn save_api_key(&self, api_key: &str) -> io::Result<()> {
        fs::create_dir_all(&self.config_dir)?;
        let path = self.api_key_path();
        let trimmed = api_key.trim();
        if trimmed.is_empty() {
            if path.exists() {
                fs::remove_file(&path)?;
            }
            return Ok(());
        }
        fs::write(&path, trimmed)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(name: &str) -> SettingsStore {
        let dir = std::env::temp_dir().join(format!(
            "oa_settings_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        SettingsStore::with_dir(dir)
    }

    #[test]
    fn defaults_have_cron_and_stealth_disabled() {
        let cfg = DesktopSettings::default();
        assert!(!cfg.screen_read.cron_enabled);
        assert!(!cfg.stealth.enabled);
        assert_eq!(cfg.stealth.duration_minutes, 30);
        assert_eq!(cfg.companion.avatar_mode, AvatarMode::ChibiSprite);
        assert_eq!(cfg.connection.server_url, "http://127.0.0.1:12393");
    }

    #[test]
    fn sanitize_and_roundtrip_save_load() {
        let store = temp_store("roundtrip");
        let mut cfg = DesktopSettings::default();
        cfg.connection.server_url = " https://192.168.0.10:12393/ ".to_string();
        cfg.companion.scale = 9.9;
        cfg.companion.opacity = 0.05;
        cfg.stealth.enabled = true;
        cfg.stealth.duration_minutes = 45;

        let saved = store.save(&cfg).expect("save settings");
        assert_eq!(saved.connection.server_url, "https://192.168.0.10:12393");
        assert_eq!(saved.companion.scale, 2.5);
        assert_eq!(saved.companion.opacity, 0.25);

        let loaded = store.load();
        assert_eq!(loaded, saved);

        store.save_api_key("olv_secret_key_123").expect("save key");
        assert_eq!(store.load_api_key(), "olv_secret_key_123");
        store.save_api_key("").expect("clear key");
        assert_eq!(store.load_api_key(), "");
    }
}

