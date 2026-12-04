//! Lightweight cross-platform "Now Playing" media detector.
//!
//! - Linux: MPRIS D-Bus via `playerctl` (if installed) or built-in `gdbus` (zero extra deps).
//! - Windows: Windows Runtime `GlobalSystemMediaTransportControlsSessionManager` via PowerShell.
//! - Zero GPU, zero disk storage, sub-50ms query.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct NowPlayingInfo {
    pub title: String,
    pub artist: String,
    pub album: String,
    pub player: String,
    pub status: String,
}

impl NowPlayingInfo {
    pub fn is_empty(&self) -> bool {
        self.title.trim().is_empty()
    }

    /// Format a compact summary for LLM context or UI badges, e.g.:
    /// `"Idol" by YOASOBI (Playing on chromium)`
    pub fn summary(&self) -> String {
        let title = self.title.trim();
        if title.is_empty() {
            return String::new();
        }
        let mut out = format!("\"{title}\"");
        let artist = self.artist.trim();
        if !artist.is_empty() {
            out.push_str(&format!(" by {artist}"));
        }
        let status = self.status.trim();
        let player = self.player.trim();
        match (!status.is_empty(), !player.is_empty()) {
            (true, true) => out.push_str(&format!(" ({status} on {player})")),
            (true, false) => out.push_str(&format!(" ({status})")),
            (false, true) => out.push_str(&format!(" (on {player})")),
            (false, false) => {}
        }
        out
    }
}

/// Extract a single-quoted GVariant string starting at `s` (after the opening `'`),
/// handling `\'` escapes, and return `(unescaped, remaining_slice)`.
fn parse_gvariant_quoted(s: &str) -> Option<(String, &str)> {
    let mut out = String::new();
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if ch == '\\' {
            if let Some((_, esc)) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    _ => out.push(esc),
                }
            }
        } else if ch == '\'' {
            return Some((out, &s[idx + 1..]));
        } else {
            out.push(ch);
        }
    }
    None
}

/// Extract the value of a string key like `'xesam:title': <'Song Name'>` from `gdbus` output.
pub fn extract_gvariant_string(text: &str, key: &str) -> Option<String> {
    let needle = format!("'{key}':");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let lt = rest.find('<')?;
    let after_lt = rest[lt + 1..].trim_start();
    // Skip optional type annotation like `string `
    let after_lt = after_lt.strip_prefix("string ").unwrap_or(after_lt);
    let after_quote = after_lt.strip_prefix('\'')?;
    let (val, _) = parse_gvariant_quoted(after_quote)?;
    Some(val)
}

/// Extract the value of a string-array key like `'xesam:artist': <['Artist A', 'Artist B']>` from `gdbus` output.
pub fn extract_gvariant_string_array(text: &str, key: &str) -> Vec<String> {
    let needle = format!("'{key}':");
    let Some(pos) = text.find(&needle) else {
        return Vec::new();
    };
    let rest = &text[pos + needle.len()..];
    let Some(lb) = rest.find('[') else {
        return Vec::new();
    };
    let mut slice = &rest[lb + 1..];
    let mut results = Vec::new();
    loop {
        slice = slice.trim_start();
        if slice.is_empty() || slice.starts_with(']') {
            break;
        }
        if let Some(after_q) = slice.strip_prefix('\'') {
            if let Some((val, rem)) = parse_gvariant_quoted(after_q) {
                if !val.trim().is_empty() {
                    results.push(val);
                }
                slice = rem.trim_start();
                if let Some(after_comma) = slice.strip_prefix(',') {
                    slice = after_comma;
                    continue;
                }
            }
            break;
        } else {
            break;
        }
    }
    results
}

/// Extract `org.mpris.MediaPlayer2.*` bus names from `gdbus` `ListNames` output.
pub fn extract_mpris_players(list_names_output: &str) -> Vec<String> {
    let mut players = Vec::new();
    let mut rest = list_names_output;
    while let Some(pos) = rest.find("'org.mpris.MediaPlayer2.") {
        let after_q = &rest[pos + 1..];
        if let Some((name, rem)) = parse_gvariant_quoted(after_q) {
            players.push(name);
            rest = rem;
        } else {
            break;
        }
    }
    players
}

fn friendly_player_name(bus_name: &str) -> String {
    let short = bus_name
        .strip_prefix("org.mpris.MediaPlayer2.")
        .unwrap_or(bus_name);
    // Strip `.instance1234` suffix used by Chromium/Firefox/Electron
    short.split('.').next().unwrap_or(short).to_string()
}

#[cfg(target_os = "linux")]
fn read_via_playerctl() -> Option<NowPlayingInfo> {
    use std::process::Command;

    let out = Command::new("playerctl")
        .args([
            "metadata",
            "--format",
            "{{status}}\t{{playerName}}\t{{title}}\t{{artist}}\t{{album}}",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let parts: Vec<&str> = line.split('\t').collect();
    if parts.len() < 3 {
        return None;
    }
    let status = parts[0].trim().to_string();
    if status.eq_ignore_ascii_case("stopped") {
        return None;
    }
    let title = parts[2].trim().to_string();
    if title.is_empty() {
        return None;
    }
    Some(NowPlayingInfo {
        title,
        artist: parts.get(3).map(|s| s.trim()).unwrap_or("").to_string(),
        album: parts.get(4).map(|s| s.trim()).unwrap_or("").to_string(),
        player: parts[1].trim().to_string(),
        status,
    })
}

#[cfg(target_os = "linux")]
fn read_via_gdbus() -> Option<NowPlayingInfo> {
    use std::process::Command;

    let names_out = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            "org.freedesktop.DBus",
            "--object-path",
            "/org/freedesktop/DBus",
            "--method",
            "org.freedesktop.DBus.ListNames",
        ])
        .output()
        .ok()?;
    if !names_out.status.success() {
        return None;
    }
    let players = extract_mpris_players(&String::from_utf8_lossy(&names_out.stdout));
    if players.is_empty() {
        return None;
    }

    let mut fallback_paused: Option<NowPlayingInfo> = None;

    for bus in players {
        let status_out = Command::new("gdbus")
            .args([
                "call",
                "--session",
                "--dest",
                &bus,
                "--object-path",
                "/org/mpris/MediaPlayer2",
                "--method",
                "org.freedesktop.DBus.Properties.Get",
                "org.mpris.MediaPlayer2.Player",
                "PlaybackStatus",
            ])
            .output();
        let status_raw = match status_out {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
            _ => continue,
        };
        let status = if status_raw.contains("'Playing'") {
            "Playing"
        } else if status_raw.contains("'Paused'") {
            "Paused"
        } else {
            continue;
        };

        let meta_out = Command::new("gdbus")
            .args([
                "call",
                "--session",
                "--dest",
                &bus,
                "--object-path",
                "/org/mpris/MediaPlayer2",
                "--method",
                "org.freedesktop.DBus.Properties.Get",
                "org.mpris.MediaPlayer2.Player",
                "Metadata",
            ])
            .output();
        let meta_raw = match meta_out {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).to_string(),
            _ => continue,
        };

        let title = extract_gvariant_string(&meta_raw, "xesam:title")
            .unwrap_or_default()
            .trim()
            .to_string();
        if title.is_empty() {
            continue;
        }
        let artists = extract_gvariant_string_array(&meta_raw, "xesam:artist");
        let artist = if !artists.is_empty() {
            artists.join(", ")
        } else {
            extract_gvariant_string(&meta_raw, "xesam:artist").unwrap_or_default()
        };
        let album = extract_gvariant_string(&meta_raw, "xesam:album").unwrap_or_default();

        let info = NowPlayingInfo {
            title,
            artist,
            album,
            player: friendly_player_name(&bus),
            status: status.to_string(),
        };

        if status == "Playing" {
            return Some(info);
        }
        if fallback_paused.is_none() {
            fallback_paused = Some(info);
        }
    }

    fallback_paused
}

/// Read the currently playing (or paused) media track from the OS, if any.
#[cfg(target_os = "linux")]
pub fn read_now_playing() -> Option<NowPlayingInfo> {
    if let Some(info) = read_via_playerctl() {
        return Some(info);
    }
    read_via_gdbus()
}

#[cfg(windows)]
pub fn read_now_playing() -> Option<NowPlayingInfo> {
    use std::process::Command;

    let ps = r#"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, $resultType) {
  $task = $asTaskGeneric.MakeGenericMethod($resultType).Invoke($null, @($op))
  $task.Wait() | Out-Null
  return $task.Result
}
[Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime] | Out-Null
$mgr = Await ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
$sess = $mgr.GetCurrentSession()
if ($null -eq $sess) { exit 0 }
$pb = $sess.GetPlaybackInfo().PlaybackStatus.ToString()
if ($pb -ne 'Playing' -and $pb -ne 'Paused') { exit 0 }
$props = Await ($sess.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
$app = $sess.SourceAppUserModelId
Write-Output ("$pb`t$app`t$($props.Title)`t$($props.Artist)`t$($props.AlbumTitle)")
"#;

    let out = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", ps])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let parts: Vec<&str> = line.split('\t').collect();
    if parts.len() < 3 {
        return None;
    }
    let title = parts[2].trim().to_string();
    if title.is_empty() {
        return None;
    }
    Some(NowPlayingInfo {
        title,
        artist: parts.get(3).map(|s| s.trim()).unwrap_or("").to_string(),
        album: parts.get(4).map(|s| s.trim()).unwrap_or("").to_string(),
        player: parts[1].trim().to_string(),
        status: parts[0].trim().to_string(),
    })
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn read_now_playing() -> Option<NowPlayingInfo> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gdbus_mpris_metadata_and_players() {
        let names = "(['org.freedesktop.DBus', 'org.mpris.MediaPlayer2.chromium.instance1234', 'org.mpris.MediaPlayer2.spotify'],)";
        let players = extract_mpris_players(names);
        assert_eq!(
            players,
            vec![
                "org.mpris.MediaPlayer2.chromium.instance1234",
                "org.mpris.MediaPlayer2.spotify"
            ]
        );
        assert_eq!(friendly_player_name(&players[0]), "chromium");
        assert_eq!(friendly_player_name(&players[1]), "spotify");

        let meta = "({'mpris:trackid': <objectpath '/track/1'>, 'xesam:title': <'Bling-Bang-Bang-Born'>, 'xesam:artist': <['Creepy Nuts']>, 'xesam:album': <'Otonoke'>},)";
        assert_eq!(
            extract_gvariant_string(meta, "xesam:title").as_deref(),
            Some("Bling-Bang-Bang-Born")
        );
        assert_eq!(
            extract_gvariant_string_array(meta, "xesam:artist"),
            vec!["Creepy Nuts"]
        );
        assert_eq!(
            extract_gvariant_string(meta, "xesam:album").as_deref(),
            Some("Otonoke")
        );
    }

    #[test]
    fn formats_now_playing_summary() {
        let info = NowPlayingInfo {
            title: "Idol".into(),
            artist: "YOASOBI".into(),
            album: "".into(),
            player: "spotify".into(),
            status: "Playing".into(),
        };
        assert_eq!(info.summary(), "\"Idol\" by YOASOBI (Playing on spotify)");
    }
}

