//! Optional managed launcher for the local Open Anime Assistant Python server (`run_server.py`).

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// Return `true` if `server_url` points to localhost / loopback.
pub fn is_local_server_url(server_url: &str) -> bool {
    let lower = server_url.trim().to_lowercase();
    lower.starts_with("http://127.0.0.1")
        || lower.starts_with("https://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("https://localhost")
}

/// Locate the repository root containing `run_server.py` relative to `start_dir`.
pub fn find_backend_root(start_dir: &Path) -> Option<PathBuf> {
    let mut cur = Some(start_dir);
    for _ in 0..6 {
        let dir = cur?;
        if dir.join("run_server.py").is_file() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

/// Managed handle for an auto-started local Python backend process.
#[derive(Debug, Default)]
pub struct BackendProcess {
    child: Option<Child>,
}

impl BackendProcess {
    pub fn new() -> Self {
        Self { child: None }
    }

    pub fn is_running(&mut self) -> bool {
        if let Some(ref mut child) = self.child {
            match child.try_wait() {
                Ok(None) => return true,
                _ => self.child = None,
            }
        }
        false
    }

    /// Spawn `uv run run_server.py` (falling back to `python3 run_server.py`) inside `root_dir`.
    pub fn start(&mut self, root_dir: &Path) -> Result<(), String> {
        if self.is_running() {
            return Ok(());
        }
        if !root_dir.join("run_server.py").is_file() {
            return Err(format!(
                "run_server.py not found in {}",
                root_dir.display()
            ));
        }

        let try_uv = Command::new("uv")
            .args(["run", "run_server.py"])
            .current_dir(root_dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();

        match try_uv {
            Ok(child) => {
                self.child = Some(child);
                Ok(())
            }
            Err(_) => {
                let py_bin = if cfg!(windows) { "python" } else { "python3" };
                let child = Command::new(py_bin)
                    .arg("run_server.py")
                    .current_dir(root_dir)
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .map_err(|e| format!("Failed to start local backend via uv or {py_bin}: {e}"))?;
                self.child = Some(child);
                Ok(())
            }
        }
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for BackendProcess {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_local_vs_remote_urls() {
        assert!(is_local_server_url("http://127.0.0.1:12393"));
        assert!(is_local_server_url("https://localhost:12393/"));
        assert!(!is_local_server_url("https://192.168.0.10:12393"));
        assert!(!is_local_server_url("https://vtuber.example.com"));
    }

    #[test]
    fn finds_repo_root_from_nested_dir() {
        let cwd = std::env::current_dir().unwrap();
        let found = find_backend_root(&cwd);
        assert!(found.is_some());
        assert!(found.unwrap().join("run_server.py").is_file());
    }
}

