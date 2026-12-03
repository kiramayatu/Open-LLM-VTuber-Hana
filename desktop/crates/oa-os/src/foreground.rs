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

