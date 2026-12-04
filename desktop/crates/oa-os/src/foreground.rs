//! Lightweight active window title reader (Linux Mint X11, Hyprland Wayland, Windows).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ActiveWindowInfo {
    pub title: String,
    pub app_name: String,
}

#[cfg(target_os = "linux")]
pub fn read_active_window() -> ActiveWindowInfo {
    use std::process::Command;

    // Hyprland IPC
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Ok(out) = Command::new("hyprctl").args(["activewindow", "-j"]).output() {
            if out.status.success() {
                if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                    return ActiveWindowInfo {
                        title: val["title"].as_str().unwrap_or_default().to_string(),
                        app_name: val["class"].as_str().unwrap_or_default().to_string(),
                    };
                }
            }
        }
    }

    // Linux X11 (Linux Mint / Cinnamon / XFCE / MATE) via xdotool
    if let Ok(out) = Command::new("xdotool")
        .args(["getactivewindow", "getwindowname"])
        .output()
    {
        if out.status.success() {
            let title = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !title.is_empty() {
                return ActiveWindowInfo {
                    app_name: title.split(" - ").last().unwrap_or("").to_string(),
                    title,
                };
            }
        }
    }

    // Fallback via xprop
    if let Ok(root) = Command::new("xprop")
        .args(["-root", "_NET_ACTIVE_WINDOW"])
        .output()
    {
        if root.status.success() {
            let line = String::from_utf8_lossy(&root.stdout);
            if let Some(wid) = line.split('#').nth(1).map(|s| s.trim().split(',').next().unwrap_or("").trim()) {
                if !wid.is_empty() && wid != "0x0" {
                    if let Ok(prop) = Command::new("xprop")
                        .args(["-id", wid, "WM_NAME"])
                        .output()
                    {
                        if prop.status.success() {
                            let s = String::from_utf8_lossy(&prop.stdout);
                            if let Some(quoted) = s.split('=').nth(1) {
                                let title = quoted.trim().trim_matches('"').to_string();
                                return ActiveWindowInfo {
                                    app_name: title.split(" - ").last().unwrap_or("").to_string(),
                                    title,
                                };
                            }
                        }
                    }
                }
            }
        }
    }

    ActiveWindowInfo::default()
}

#[cfg(windows)]
pub fn read_active_window() -> ActiveWindowInfo {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowTextW};

    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return ActiveWindowInfo::default();
        }
        let mut buf = [0u16; 512];
        let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if len <= 0 {
            return ActiveWindowInfo::default();
        }
        let title = String::from_utf16_lossy(&buf[..len as usize]);
        ActiveWindowInfo {
            app_name: title.split(" - ").last().unwrap_or("").to_string(),
            title,
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn read_active_window() -> ActiveWindowInfo {
    ActiveWindowInfo::default()
}

/// Filter out low-level OS/shell daemons so the LLM sees meaningful user apps & services.
fn is_noise_process(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.len() < 2 {
        return true;
    }
    const NOISE_EXACT: &[&str] = &[
        "systemd",
        "init",
        "bash",
        "sh",
        "zsh",
        "fish",
        "dash",
        "ps",
        "top",
        "grep",
        "awk",
        "sed",
        "xorg",
        "xwayland",
        "dbus-daemon",
        "dbus-broker",
        "pipewire",
        "pipewire-pulse",
        "wireplumber",
        "pulseaudio",
        "gnome-keyring-d",
        "ssh-agent",
        "gpg-agent",
        "dconf-service",
        "gvfsd",
        "at-spi-bus-laun",
        "at-spi2-registr",
        "xdg-desktop-por",
        "xdg-document-po",
        "xdg-permission-",
        "ibus-daemon",
        "fcitx",
        "fcitx5",
        "cinnamon-sessio",
        "csd-housekeepin",
        "csd-media-keys",
        "csd-power",
        "csd-xsettings",
        "polkit-gnome-au",
        "open-anime-assi",
        "open-anime-assistant-desktop",
        "explorer",
        "svchost",
        "dwm",
        "csrss",
        "wininit",
        "services",
        "lsass",
        "taskhostw",
        "sihost",
        "ctfmon",
        "conhost",
        "runtimebroker",
        "searchhost",
        "shellexperiencehost",
        "startmenuexperiencehost",
        "applicationframehost",
        "textinputhost",
        "system",
        "idle",
    ];
    if NOISE_EXACT.contains(&lower.as_str()) {
        return true;
    }
    const NOISE_PREFIXES: &[&str] = &[
        "kworker",
        "ksoftirqd",
        "kthreadd",
        "migration",
        "rcu_",
        "gvfs",
        "csd-",
        "gsd-",
        "xdg-",
        "at-spi",
        "ibus-",
        "evolution-",
        "tracker-",
        "webkit",
    ];
    NOISE_PREFIXES.iter().any(|p| lower.starts_with(p))
}

/// Return a deduplicated list of notable running user apps/services (capped at `limit`).
#[cfg(target_os = "linux")]
pub fn read_running_apps(limit: usize) -> Vec<String> {
    use std::collections::HashSet;
    use std::process::Command;

    if limit == 0 {
        return Vec::new();
    }

    let mut seen = HashSet::new();
    let mut apps = Vec::new();

    // 1. Prefer visible desktop windows via wmctrl -lx (if installed)
    if let Ok(out) = Command::new("wmctrl").args(["-lx"]).output() {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 3 {
                    let wm_class = parts[2]
                        .split('.')
                        .next_back()
                        .unwrap_or(parts[2])
                        .trim();
                    let key = wm_class.to_ascii_lowercase();
                    if !is_noise_process(wm_class) && seen.insert(key) {
                        apps.push(wm_class.to_string());
                        if apps.len() >= limit {
                            return apps;
                        }
                    }
                }
            }
        }
    }

    // 2. Supplement with active user processes sorted by CPU usage via ps
    let user = std::env::var("USER").unwrap_or_default();
    let mut cmd = Command::new("ps");
    if !user.is_empty() {
        cmd.args(["-u", &user, "-o", "comm=", "--sort=-%cpu"]);
    } else {
        cmd.args(["-eo", "comm=", "--sort=-%cpu"]);
    }
    if let Ok(out) = cmd.output() {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let name = line.trim();
                let key = name.to_ascii_lowercase();
                if !is_noise_process(name) && seen.insert(key) {
                    apps.push(name.to_string());
                    if apps.len() >= limit {
                        break;
                    }
                }
            }
        }
    }

    apps
}

#[cfg(windows)]
pub fn read_running_apps(limit: usize) -> Vec<String> {
    use std::collections::HashSet;
    use std::process::Command;

    if limit == 0 {
        return Vec::new();
    }
    let mut seen = HashSet::new();
    let mut apps = Vec::new();
    let ps = "Get-Process | Where-Object { $_.MainWindowTitle -ne '' } | Select-Object -ExpandProperty ProcessName -Unique";
    if let Ok(out) = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", ps])
        .output()
    {
        if out.status.success() {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                let name = line.trim();
                let key = name.to_ascii_lowercase();
                if !is_noise_process(name) && seen.insert(key) {
                    apps.push(name.to_string());
                    if apps.len() >= limit {
                        break;
                    }
                }
            }
        }
    }
    apps
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn read_running_apps(_limit: usize) -> Vec<String> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_filter_rejects_system_daemons_and_keeps_user_apps() {
        assert!(is_noise_process("systemd"));
        assert!(is_noise_process("kworker/u16:2"));
        assert!(is_noise_process("open-anime-assistant-desktop"));
        assert!(!is_noise_process("firefox"));
        assert!(!is_noise_process("code"));
        assert!(!is_noise_process("ollama"));
    }

    #[test]
    fn read_running_apps_respects_limit() {
        assert!(read_running_apps(0).is_empty());
        let apps = read_running_apps(5);
        assert!(apps.len() <= 5);
    }
}

