use serde::Deserialize;
use std::fs::File;
use std::io::copy;
use std::process::Command;
use std::sync::{Arc, Mutex};

const REPO_LATEST_RELEASE_API: &str =
    "https://api.github.com/repos/Lemomation/Planetaria/releases/latest";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateStatus {
    Checking,
    UpToDate,
    Available {
        version: String,
        download_url: String,
    },
    Downloading {
        version: String,
    },
    Failed(String),
}

#[derive(Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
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
                    let setup_asset = rel
                        .assets
                        .into_iter()
                        .find(|a| a.name.eq_ignore_ascii_case("Planetaria-Setup.exe"));
                    match (remote, setup_asset) {
                        (Some(rv), Some(asset)) if rv > current => UpdateStatus::Available {
                            version: rel.tag_name,
                            download_url: asset.browser_download_url,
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

pub fn download_and_install_update(
    version: String,
    download_url: String,
    status: Arc<Mutex<UpdateStatus>>,
) {
    if let Ok(mut guard) = status.lock() {
        *guard = UpdateStatus::Downloading {
            version: version.clone(),
        };
    }

    std::thread::spawn(move || {
        let result = (|| -> Result<(), String> {
            let resp = ureq::get(&download_url)
                .set("User-Agent", "Planetaria-Updater")
                .call()
                .map_err(|e| format!("Download failed: {e}"))?;
            let installer_path = std::env::temp_dir().join("Planetaria-Setup.exe");
            let mut file =
                File::create(&installer_path).map_err(|e| format!("File create error: {e}"))?;
            let mut reader = resp.into_reader();
            copy(&mut reader, &mut file).map_err(|e| format!("Write error: {e}"))?;

            // Launch Inno Setup silently to upgrade and relaunch Planetaria
            Command::new(&installer_path)
                .args(["/SILENT", "/CLOSEAPPLICATIONS", "/RESTARTAPPLICATIONS"])
                .spawn()
                .map_err(|e| format!("Failed to launch installer: {e}"))?;

            std::process::exit(0);
        })();

        if let Err(err) = result {
            if let Ok(mut guard) = status.lock() {
                *guard = UpdateStatus::Failed(err);
            }
        }
    });
}
