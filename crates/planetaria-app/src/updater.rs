use serde::Deserialize;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

const REPO_LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/Lemomation/Planetaria/releases/latest";

#[derive(Debug, Clone, PartialEq)]
pub enum UpdateStatus {
    Checking,
    UpToDate,
    Available {
        version: String,
        download_url: String,
        size_bytes: u64,
    },
    Downloading {
        version: String,
        downloaded: u64,
        total: u64,
    },
    ReadyToInstall {
        version: String,
        temp_path: PathBuf,
    },
    Installing {
        version: String,
    },
    Installed {
        version: String,
    },
    Failed(String),
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    size: u64,
}

#[derive(Deserialize)]
struct GhRelease {
    tag_name: String,
    assets: Vec<GhAsset>,
}

fn parse_semver(tag: &str) -> Option<(u32, u32, u32)> {
    let clean = tag.trim().trim_start_matches('v');
    let mut parts = clean.split('.');
    let maj = parts.next()?.parse().ok()?;
    let min = parts.next().unwrap_or("0").parse().ok()?;
    let pat = parts
        .next()
        .unwrap_or("0")
        .split('-')
        .next()?
        .parse()
        .ok()?;
    Some((maj, min, pat))
}

/// Cleans up leftover `.old.exe` from a previous live self-update.
pub fn cleanup_old_exe() {
    if let Ok(cur) = std::env::current_exe() {
        let old = cur.with_extension("old.exe");
        if old.exists() {
            let _ = fs::remove_file(old);
        }
    }
}

pub fn spawn_update_check(status: Arc<Mutex<UpdateStatus>>) {
    std::thread::spawn(move || {
        let current = parse_semver(env!("CARGO_PKG_VERSION")).unwrap_or((0, 0, 0));
        let resp = ureq::get(REPO_LATEST_RELEASE_API)
            .set("User-Agent", "Planetaria-Updater")
            .set("Accept", "application/vnd.github+json")
            .call();

        let next_status = match resp {
            Ok(r) => match r.into_json::<GhRelease>() {
                Ok(rel) => {
                    let remote = parse_semver(&rel.tag_name);
                    let exe_asset = rel
                        .assets
                        .into_iter()
                        .find(|a| a.name.eq_ignore_ascii_case("Planetaria.exe"));
                    match (remote, exe_asset) {
                        (Some(rv), Some(asset)) if rv > current => UpdateStatus::Available {
                            version: rel.tag_name,
                            download_url: asset.browser_download_url,
                            size_bytes: asset.size,
                        },
                        _ => UpdateStatus::UpToDate,
                    }
                }
                Err(e) => UpdateStatus::Failed(format!("Parse error: {e}")),
            },
            Err(e) => UpdateStatus::Failed(format!("Offline or unreachable: {e}")),
        };

        if let Ok(mut guard) = status.lock() {
            *guard = next_status;
        }
    });
}

pub fn start_download(
    version: String,
    download_url: String,
    size_hint: u64,
    status: Arc<Mutex<UpdateStatus>>,
) {
    if let Ok(mut guard) = status.lock() {
        *guard = UpdateStatus::Downloading {
            version: version.clone(),
            downloaded: 0,
            total: size_hint,
        };
    }

    std::thread::spawn(move || {
        let result = (|| -> Result<PathBuf, String> {
            let resp = ureq::get(&download_url)
                .set("User-Agent", "Planetaria-Updater")
                .call()
                .map_err(|e| format!("Download failed: {e}"))?;

            let total = resp
                .header("Content-Length")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(size_hint);

            let temp_path = std::env::temp_dir().join("Planetaria-update-new.exe");
            let mut file =
                File::create(&temp_path).map_err(|e| format!("Temp file error: {e}"))?;
            let mut reader = resp.into_reader();
            let mut buf = vec![0u8; 64 * 1024];
            let mut downloaded: u64 = 0;

            loop {
                let n = reader
                    .read(&mut buf)
                    .map_err(|e| format!("Read stream error: {e}"))?;
                if n == 0 {
                    break;
                }
                file.write_all(&buf[..n])
                    .map_err(|e| format!("Write error: {e}"))?;
                downloaded += n as u64;
                if let Ok(mut guard) = status.lock() {
                    *guard = UpdateStatus::Downloading {
                        version: version.clone(),
                        downloaded,
                        total,
                    };
                }
            }
            file.flush().map_err(|e| format!("Flush error: {e}"))?;
            Ok(temp_path)
        })();

        if let Ok(mut guard) = status.lock() {
            match result {
                Ok(temp_path) => {
                    *guard = UpdateStatus::ReadyToInstall { version, temp_path };
                }
                Err(err) => {
                    *guard = UpdateStatus::Failed(err);
                }
            }
        }
    });
}

/// Greys out the window while replacing the running executable in-place via Windows NTFS rename.
pub fn install_downloaded_update(
    version: String,
    temp_path: PathBuf,
    status: Arc<Mutex<UpdateStatus>>,
) {
    if let Ok(mut guard) = status.lock() {
        *guard = UpdateStatus::Installing {
            version: version.clone(),
        };
    }

    std::thread::spawn(move || {
        // Brief pause so user clearly sees the greyed-out installing state
        std::thread::sleep(std::time::Duration::from_millis(450));

        let result = (|| -> Result<(), String> {
            let cur_exe =
                std::env::current_exe().map_err(|e| format!("Cannot locate current exe: {e}"))?;
            let old_exe = cur_exe.with_extension("old.exe");
            if old_exe.exists() {
                let _ = fs::remove_file(&old_exe);
            }
            fs::rename(&cur_exe, &old_exe)
                .map_err(|e| format!("Cannot stage running exe (check folder permissions): {e}"))?;
            if let Err(e) = fs::copy(&temp_path, &cur_exe) {
                // Roll back rename if copy failed
                let _ = fs::rename(&old_exe, &cur_exe);
                return Err(format!("Failed to write new exe: {e}"));
            }
            let _ = fs::remove_file(&temp_path);
            Ok(())
        })();

        if let Ok(mut guard) = status.lock() {
            match result {
                Ok(()) => {
                    *guard = UpdateStatus::Installed { version };
                }
                Err(err) => {
                    *guard = UpdateStatus::Failed(err);
                }
            }
        }
    });
}

pub fn restart_application() {
    if let Ok(cur_exe) = std::env::current_exe() {
        let _ = Command::new(cur_exe).spawn();
        std::process::exit(0);
    }
}
