//! Timed Stealth Mode controller (OFF by default, auto-disarms after duration).
//!
//! - Windows 10 (2004+) / 11: `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` (`0x11`)
//!   keeps windows visible on your monitor while excluding them from screenshots & screen sharing.
//! - Linux (X11 & Wayland): Boss-key instant hide/restore, optional timed Meeting Auto-Hide
//!   (polls only while Stealth is armed), and Hyprland `noscreenshare` rule helper.

use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

pub const HYPRLAND_NOSCREENSHARE_RULE: &str =
    "windowrulev2 = noscreenshare, class:^(open-anime-assistant-desktop|Open Anime Assistant)$";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LinuxSessionKind {
    X11,
    Wayland,
    Hyprland,
    NonLinux,
}

pub fn detect_linux_session() -> LinuxSessionKind {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
            return LinuxSessionKind::Hyprland;
        }
        let st = std::env::var("XDG_SESSION_TYPE")
            .unwrap_or_default()
            .to_lowercase();
        if st == "wayland" || std::env::var_os("WAYLAND_DISPLAY").is_some() {
            LinuxSessionKind::Wayland
        } else {
            LinuxSessionKind::X11
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        LinuxSessionKind::NonLinux
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StealthStatus {
    pub active: bool,
    pub remaining_secs: Option<u64>,
    pub platform_mode: String,
    pub session_kind: LinuxSessionKind,
    pub meeting_detected: bool,
    pub hidden_for_meeting: bool,
    pub hyprland_rule: String,
}

#[derive(Debug, Default)]
pub struct StealthController {
    active: bool,
    expires_at: Option<Instant>,
    pub meeting_detected: bool,
    pub hidden_for_meeting: bool,
}

impl StealthController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Arm Stealth Mode. `duration_minutes == 0` means stay armed until manually disarmed.
    pub fn arm(&mut self, duration_minutes: u32) {
        self.active = true;
        self.expires_at = if duration_minutes > 0 {
            Some(Instant::now() + Duration::from_secs(u64::from(duration_minutes) * 60))
        } else {
            None
        };
    }

    /// Arm for an exact number of seconds (useful for tests & short timers).
    pub fn arm_for_secs(&mut self, secs: u64) {
        self.active = true;
        self.expires_at = if secs > 0 {
            Some(Instant::now() + Duration::from_secs(secs))
        } else {
            None
        };
    }

    pub fn disarm(&mut self) {
        self.active = false;
        self.expires_at = None;
        self.meeting_detected = false;
        self.hidden_for_meeting = false;
    }

    /// Returns `true` if Stealth Mode just expired and auto-disarmed.
    pub fn tick(&mut self) -> bool {
        if !self.active {
            return false;
        }
        if let Some(exp) = self.expires_at {
            if Instant::now() >= exp {
                self.disarm();
                return true;
            }
        }
        false
    }

    pub fn remaining_secs(&self) -> Option<u64> {
        if !self.active {
            return None;
        }
        self.expires_at.map(|exp| {
            exp.saturating_duration_since(Instant::now()).as_secs()
        })
    }

    pub fn status(&self) -> StealthStatus {
        let session_kind = detect_linux_session();
        let platform_mode = if cfg!(windows) {
            "win32_exclude_from_capture".to_string()
        } else if session_kind == LinuxSessionKind::Hyprland {
            "linux_hyprland_and_auto_hide".to_string()
        } else {
            "linux_boss_key_and_auto_hide".to_string()
        };
        StealthStatus {
            active: self.active,
            remaining_secs: self.remaining_secs(),
            platform_mode,
            session_kind,
            meeting_detected: self.meeting_detected,
            hidden_for_meeting: self.hidden_for_meeting,
            hyprland_rule: HYPRLAND_NOSCREENSHARE_RULE.to_string(),
        }
    }
}

/// Apply Windows `WDA_EXCLUDEFROMCAPTURE` (`0x11`) to a native HWND. No-op on Linux.
#[cfg(windows)]
pub fn set_hwnd_stealth(hwnd: isize, exclude: bool) -> bool {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::SetWindowDisplayAffinity;

    const WDA_NONE: u32 = 0x0;
    const WDA_EXCLUDEFROMCAPTURE: u32 = 0x11;

    if hwnd == 0 {
        return false;
    }
    let affinity = if exclude { WDA_EXCLUDEFROMCAPTURE } else { WDA_NONE };
    unsafe { SetWindowDisplayAffinity(hwnd as HWND, affinity) != 0 }
}

#[cfg(not(windows))]
pub fn set_hwnd_stealth(_hwnd: isize, _exclude: bool) -> bool {
    false
}

/// Lightweight Linux meeting / active screen-cast detector.
/// Should ONLY be called when Stealth Mode + `meeting_auto_hide` are explicitly armed.
#[cfg(target_os = "linux")]
pub fn detect_active_meeting_or_screenshare() -> bool {
    use std::process::Command;

    // 1. Check PipeWire for an active ScreenCast / Video/Source stream (Wayland/X11 Portal).
    if let Ok(out) = Command::new("pw-dump").output() {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout).to_lowercase();
            if text.contains("xdg-desktop-portal") && text.contains("\"state\": \"running\"") {
                return true;
            }
        }
    }

    // 2. Check active X11 window title for common meeting/screen-share apps.
    let active = crate::foreground::read_active_window();
    let title = active.title.to_lowercase();
    for needle in [
        "zoom meeting",
        "google meet",
        "meet - ",
        "microsoft teams",
        "obs ",
        "screen share",
    ] {
        if title.contains(needle) {
            return true;
        }
    }
    false
}

#[cfg(not(target_os = "linux"))]
pub fn detect_active_meeting_or_screenshare() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stealth_starts_off_and_auto_disarms_after_expiry() {
        let mut ctrl = StealthController::new();
        assert!(!ctrl.is_active());
        assert_eq!(ctrl.remaining_secs(), None);

        ctrl.arm(30);
        assert!(ctrl.is_active());
        assert!(ctrl.remaining_secs().unwrap() > 1700);
        assert!(!ctrl.tick());

        ctrl.expires_at = Some(Instant::now() - Duration::from_secs(1));
        assert!(ctrl.tick());
        assert!(!ctrl.is_active());
    }

    #[test]
    fn stealth_manual_mode_never_auto_expires() {
        let mut ctrl = StealthController::new();
        ctrl.arm(0);
        assert!(ctrl.is_active());
        assert_eq!(ctrl.remaining_secs(), None);
        assert!(!ctrl.tick());
        ctrl.disarm();
        assert!(!ctrl.is_active());
    }
}

