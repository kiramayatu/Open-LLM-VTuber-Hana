//! Cross-platform OS-wide keyboard/mouse AFK idle time detection (in seconds).

#[cfg(target_os = "linux")]
fn x11_screensaver_idle_ms() -> Option<u64> {
    use std::ffi::{c_int, c_ulong, c_void, CStr};

    #[repr(C)]
    struct XScreenSaverInfo {
        window: c_ulong,
        state: c_int,
        kind: c_int,
        til_or_since: c_ulong,
        idle: c_ulong,
        event_mask: c_ulong,
    }

    type XOpenDisplayFn = unsafe extern "C" fn(*const libc::c_char) -> *mut c_void;
    type XCloseDisplayFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type XDefaultRootWindowFn = unsafe extern "C" fn(*mut c_void) -> c_ulong;
    type XFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type XssAllocInfoFn = unsafe extern "C" fn() -> *mut XScreenSaverInfo;
    type XssQueryInfoFn =
        unsafe extern "C" fn(*mut c_void, c_ulong, *mut XScreenSaverInfo) -> c_int;

    unsafe {
        let x11 = libc::dlopen(
            CStr::from_bytes_with_nul_unchecked(b"libX11.so.6\0").as_ptr(),
            libc::RTLD_LAZY,
        );
        if x11.is_null() {
            return None;
        }
        let xss = libc::dlopen(
            CStr::from_bytes_with_nul_unchecked(b"libXss.so.1\0").as_ptr(),
            libc::RTLD_LAZY,
        );
        if xss.is_null() {
            libc::dlclose(x11);
            return None;
        }

        let open_sym = libc::dlsym(
            x11,
            CStr::from_bytes_with_nul_unchecked(b"XOpenDisplay\0").as_ptr(),
        );
        let close_sym = libc::dlsym(
            x11,
            CStr::from_bytes_with_nul_unchecked(b"XCloseDisplay\0").as_ptr(),
        );
        let root_sym = libc::dlsym(
            x11,
            CStr::from_bytes_with_nul_unchecked(b"XDefaultRootWindow\0").as_ptr(),
        );
        let free_sym = libc::dlsym(
            x11,
            CStr::from_bytes_with_nul_unchecked(b"XFree\0").as_ptr(),
        );
        let alloc_sym = libc::dlsym(
            xss,
            CStr::from_bytes_with_nul_unchecked(b"XScreenSaverAllocInfo\0").as_ptr(),
        );
        let query_sym = libc::dlsym(
            xss,
            CStr::from_bytes_with_nul_unchecked(b"XScreenSaverQueryInfo\0").as_ptr(),
        );

        let mut result = None;
        if !open_sym.is_null()
            && !close_sym.is_null()
            && !root_sym.is_null()
            && !free_sym.is_null()
            && !alloc_sym.is_null()
            && !query_sym.is_null()
        {
            let x_open: XOpenDisplayFn = std::mem::transmute(open_sym);
            let x_close: XCloseDisplayFn = std::mem::transmute(close_sym);
            let x_root: XDefaultRootWindowFn = std::mem::transmute(root_sym);
            let x_free: XFreeFn = std::mem::transmute(free_sym);
            let xss_alloc: XssAllocInfoFn = std::mem::transmute(alloc_sym);
            let xss_query: XssQueryInfoFn = std::mem::transmute(query_sym);

            let dpy = x_open(std::ptr::null());
            if !dpy.is_null() {
                let info = xss_alloc();
                if !info.is_null() {
                    let root = x_root(dpy);
                    if xss_query(dpy, root, info) != 0 {
                        result = Some((*info).idle as u64);
                    }
                    x_free(info as *mut c_void);
                }
                x_close(dpy);
            }
        }

        libc::dlclose(xss);
        libc::dlclose(x11);
        result
    }
}

#[cfg(target_os = "linux")]
fn parse_first_u64(s: &str) -> Option<u64> {
    let mut digits = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            digits.push(ch);
        } else if !digits.is_empty() {
            break;
        }
    }
    digits.parse::<u64>().ok()
}

/// Returns the number of seconds since the last OS-wide keyboard or mouse input.
pub fn system_idle_seconds() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // 1. Native X11 MIT-SCREEN-SAVER (libXss.so.1) — works on Cinnamon, XFCE, MATE, i3, KDE X11, GNOME X11!
        if let Some(ms) = x11_screensaver_idle_ms() {
            return ms / 1000;
        }

        use std::process::Command;

        // 2. xprintidle fallback
        if let Ok(out) = Command::new("xprintidle").output() {
            if out.status.success() {
                if let Some(ms) = parse_first_u64(&String::from_utf8_lossy(&out.stdout)) {
                    return ms / 1000;
                }
            }
        }

        // 3. GNOME / Wayland Mutter IdleMonitor fallback (returns uint64 milliseconds)
        if let Ok(out) = Command::new("gdbus")
            .args([
                "call",
                "--session",
                "--dest",
                "org.gnome.Mutter.IdleMonitor",
                "--object-path",
                "/org/gnome/Mutter/IdleMonitor/Core",
                "--method",
                "org.gnome.Mutter.IdleMonitor.GetIdletime",
            ])
            .output()
        {
            if out.status.success() {
                if let Some(ms) = parse_first_u64(&String::from_utf8_lossy(&out.stdout)) {
                    return ms / 1000;
                }
            }
        }

        0
    }

    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        if let Ok(out) = Command::new("ioreg")
            .args(["-c", "IOHIDSystem"])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    if line.contains("HIDIdleTime") {
                        if let Some(ns) = line
                            .split('=')
                            .nth(1)
                            .and_then(|v| v.trim().parse::<u64>().ok())
                        {
                            return ns / 1_000_000_000;
                        }
                    }
                }
            }
        }
        0
    }

    #[cfg(windows)]
    {
        use std::mem::size_of;
        #[repr(C)]
        struct LastInputInfo {
            cb_size: u32,
            dw_time: u32,
        }
        extern "system" {
            fn GetLastInputInfo(plii: *mut LastInputInfo) -> i32;
            fn GetTickCount() -> u32;
        }
        unsafe {
            let mut lii = LastInputInfo {
                cb_size: size_of::<LastInputInfo>() as u32,
                dw_time: 0,
            };
            if GetLastInputInfo(&mut lii) != 0 {
                let now = GetTickCount();
                let elapsed_ms = now.wrapping_sub(lii.dw_time);
                return (elapsed_ms / 1000) as u64;
            }
        }
        0
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        0
    }
}
