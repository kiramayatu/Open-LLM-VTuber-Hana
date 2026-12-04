//! Cross-platform screen capture, downscaling, and 64-bit perceptual dHash
//! so scheduled screen reading skips unchanged frames with near-zero overhead.

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CaptureRegion {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CapturedScreen {
    pub mime_type: String,
    pub data_url: String,
    pub width: u32,
    pub height: u32,
    pub byte_len: usize,
    pub dhash: u64,
}

/// Compute target `(width, height)` preserving aspect ratio within `max_long_edge`.
pub fn fit_dimensions(width: u32, height: u32, max_long_edge: u32) -> (u32, u32) {
    if width == 0 || height == 0 || max_long_edge == 0 {
        return (width, height);
    }
    let long = width.max(height);
    if long <= max_long_edge {
        return (width, height);
    }
    let scale = f64::from(max_long_edge) / f64::from(long);
    let dst_w = ((f64::from(width) * scale).round() as u32).max(1);
    let dst_h = ((f64::from(height) * scale).round() as u32).max(1);
    (dst_w, dst_h)
}

/// Compute a fast 64-bit difference hash (dHash) over a 9x8 grayscale thumbnail.
pub fn compute_dhash(img: &DynamicImage) -> u64 {
    let small = img.resize_exact(9, 8, FilterType::Triangle).to_luma8();
    let mut hash: u64 = 0;
    let mut bit: u32 = 0;
    for y in 0..8 {
        for x in 0..8 {
            let left = small.get_pixel(x, y)[0];
            let right = small.get_pixel(x + 1, y)[0];
            if left > right {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// Return `true` when the new screen hash differs enough from the previous frame.
pub fn is_screen_changed(prev_hash: Option<u64>, new_hash: u64, threshold: u32) -> bool {
    match prev_hash {
        None => true,
        Some(prev) => hamming_distance(prev, new_hash) >= threshold,
    }
}

/// Downscale raw PNG/image bytes to `max_long_edge`, compute dHash, and encode as `data:image/png;base64,...`.
pub fn process_captured_bytes(raw_bytes: &[u8], max_long_edge: u32) -> Result<CapturedScreen, String> {
    let img = image::load_from_memory(raw_bytes)
        .map_err(|e| format!("Failed to decode captured image: {e}"))?;
    let dhash = compute_dhash(&img);
    let (tw, th) = fit_dimensions(img.width(), img.height(), max_long_edge.clamp(640, 2560));
    let resized = if tw != img.width() || th != img.height() {
        img.resize_exact(tw, th, FilterType::Triangle)
    } else {
        img
    };

    let mut out = Cursor::new(Vec::new());
    resized
        .write_to(&mut out, ImageFormat::Png)
        .map_err(|e| format!("Failed to encode PNG: {e}"))?;
    let bytes = out.into_inner();
    let byte_len = bytes.len();
    let data_url = format!("data:image/png;base64,{}", BASE64.encode(&bytes));

    Ok(CapturedScreen {
        mime_type: "image/png".to_string(),
        data_url,
        width: resized.width(),
        height: resized.height(),
        byte_len,
        dhash,
    })
}

/// Capture the current screen (or a specific monitor `region`) on Linux (X11 / Wayland) or Windows.
pub fn capture_screen(
    max_long_edge: u32,
    region: Option<CaptureRegion>,
) -> Result<CapturedScreen, String> {
    let raw = capture_raw_png_bytes(region)?;
    process_captured_bytes(&raw, max_long_edge)
}

#[cfg(target_os = "linux")]
fn capture_raw_png_bytes(region: Option<CaptureRegion>) -> Result<Vec<u8>, String> {
    use std::fs;
    use std::process::Command;

    let tmp = std::env::temp_dir().join(format!("oa_capture_{}.png", std::process::id()));
    let tmp_str = tmp.to_string_lossy().to_string();
    let _ = fs::remove_file(&tmp);

    let valid_region = region.filter(|r| r.width > 0 && r.height > 0);
    let mut candidates: Vec<(&str, Vec<String>)> = Vec::new();

    if let Some(r) = valid_region {
        let grim_geom = format!("{},{} {}x{}", r.x, r.y, r.width, r.height);
        let x11_geom = format!("{}x{}+{}+{}", r.width, r.height, r.x.max(0), r.y.max(0));
        let scrot_area = format!("{},{},{},{}", r.x.max(0), r.y.max(0), r.width, r.height);
        // Wayland (wlroots: Hyprland / Sway — silent)
        candidates.push(("grim", vec!["-g".into(), grim_geom, tmp_str.clone()]));
        // Silent X11 capture tools first (only the focused monitor, zero flash)
        candidates.push(("maim", vec!["-g".into(), x11_geom.clone(), tmp_str.clone()]));
        candidates.push((
            "scrot",
            vec!["-z".into(), "-o".into(), "-a".into(), scrot_area, tmp_str.clone()],
        ));
        candidates.push((
            "import",
            vec!["-window".into(), "root".into(), "-crop".into(), x11_geom, tmp_str.clone()],
        ));
    }

    // Full-desktop silent fallbacks (if region capture isn't provided or fails)
    candidates.push(("grim", vec![tmp_str.clone()]));
    candidates.push(("maim", vec![tmp_str.clone()]));
    candidates.push(("scrot", vec!["-z".into(), "-o".into(), tmp_str.clone()]));
    candidates.push(("import", vec!["-window".into(), "root".into(), tmp_str.clone()]));
    // Last-resort desktop utilities
    candidates.push(("gnome-screenshot", vec!["-f".into(), tmp_str.clone()]));
    candidates.push(("xfce4-screenshooter", vec!["-f".into(), "-s".into(), tmp_str.clone()]));

    for (bin, args) in &candidates {
        if let Ok(status) = Command::new(bin).args(args).status() {
            if status.success() {
                if let Ok(bytes) = fs::read(&tmp) {
                    let _ = fs::remove_file(&tmp);
                    if !bytes.is_empty() {
                        return Ok(bytes);
                    }
                }
            }
        }
    }

    let _ = fs::remove_file(&tmp);
    Err(
        "No Linux screenshot utility found. Install `scrot` or `maim` (X11), or `grim` (Wayland)."
            .to_string(),
    )
}

#[cfg(windows)]
fn capture_raw_png_bytes(region: Option<CaptureRegion>) -> Result<Vec<u8>, String> {
    use std::fs;
    use std::process::Command;

    let tmp = std::env::temp_dir().join(format!("oa_capture_{}.png", std::process::id()));
    let tmp_str = tmp.to_string_lossy().replace('\'', "''");
    let _ = fs::remove_file(&tmp);

    let ps = if let Some(r) = region.filter(|r| r.width > 0 && r.height > 0) {
        format!(
            "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; \
             $bmp=New-Object System.Drawing.Bitmap {},{}; \
             $g=[System.Drawing.Graphics]::FromImage($bmp); \
             $g.CopyFromScreen({},{},0,0,$bmp.Size); \
             $bmp.Save('{tmp_str}',[System.Drawing.Imaging.ImageFormat]::Png); \
             $g.Dispose(); $bmp.Dispose();",
            r.width, r.height, r.x, r.y
        )
    } else {
        format!(
            "Add-Type -AssemblyName System.Windows.Forms,System.Drawing; \
             $b=[System.Windows.Forms.SystemInformation]::VirtualScreen; \
             $bmp=New-Object System.Drawing.Bitmap $b.Width,$b.Height; \
             $g=[System.Drawing.Graphics]::FromImage($bmp); \
             $g.CopyFromScreen($b.Left,$b.Top,0,0,$bmp.Size); \
             $bmp.Save('{tmp_str}',[System.Drawing.Imaging.ImageFormat]::Png); \
             $g.Dispose(); $bmp.Dispose();"
        )
    };

    let status = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps])
        .status()
        .map_err(|e| format!("PowerShell screen capture failed: {e}"))?;

    if status.success() {
        let bytes = fs::read(&tmp).map_err(|e| format!("Failed reading capture file: {e}"))?;
        let _ = fs::remove_file(&tmp);
        return Ok(bytes);
    }
    let _ = fs::remove_file(&tmp);
    Err("Windows screen capture command failed.".to_string())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn capture_raw_png_bytes(_region: Option<CaptureRegion>) -> Result<Vec<u8>, String> {
    Err("Screen capture is only implemented for Linux and Windows.".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    fn make_png(w: u32, h: u32, split_x: u32) -> Vec<u8> {
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let c = if x < split_x { 240 } else { 20 };
                img.put_pixel(x, y, Rgba([c, c, c, 255]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .unwrap();
        buf.into_inner()
    }

    #[test]
    fn downscales_and_detects_screen_change_via_dhash() {
        let a = process_captured_bytes(&make_png(2560, 1440, 1280), 1280).unwrap();
        assert_eq!(a.width, 1280);
        assert_eq!(a.height, 720);
        assert!(a.data_url.starts_with("data:image/png;base64,"));

        // Identical content -> unchanged
        let a2 = process_captured_bytes(&make_png(2560, 1440, 1280), 1280).unwrap();
        assert!(!is_screen_changed(Some(a.dhash), a2.dhash, 4));

        // Shifted bright/dark boundary -> changed
        let b = process_captured_bytes(&make_png(2560, 1440, 400), 1280).unwrap();
        assert!(is_screen_changed(Some(a.dhash), b.dhash, 4));
    }
}

