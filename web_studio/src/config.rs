use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Runtime server configuration loaded from `.env` (next to exe or cwd) + process environment.
/// Default behavior assumes `h3rust-web.exe` was unzipped into the same directory as `h3rust.exe`.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub host: String,
    pub port: u16,
    pub exe_dir: PathBuf,
    pub h3rust_exe: PathBuf,
    pub ffmpeg_exe: PathBuf,
    pub ffprobe_exe: PathBuf,
    pub models_dir: Option<PathBuf>,
    pub cond_cache_dir: PathBuf,
    pub data_dir: PathBuf,
    pub env_file_used: Option<PathBuf>,
    pub enhancer_enabled: bool,
    pub enhancer_provider: String,
    pub enhancer_api_url: String,
    pub enhancer_model: String,
    pub enhancer_api_key: String,
    pub enhancer_vision: bool,
    pub remote_allow: bool,
    pub remote_token: String,
    pub remote_nodes_env: String,
}

fn parse_dotenv(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(raw) = fs::read_to_string(path) else {
        return map;
    };
    let text = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim().to_string();
            let mut val = v.trim().to_string();
            if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
            {
                val = val[1..val.len() - 1].to_string();
            }
            if !key.is_empty() {
                map.insert(key, val);
            }
        }
    }
    map
}

fn resolve_rel(base: &Path, val: &str) -> PathBuf {
    let p = PathBuf::from(val);
    if p.is_absolute() { p } else { base.join(p) }
}

impl AppConfig {
    pub fn load() -> Self {
        let exe_dir = env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let cwd = env::current_dir().unwrap_or_else(|_| exe_dir.clone());

        // Prefer `.env` next to executable, then current working directory
        let (env_file_used, dotenv) = if exe_dir.join(".env").is_file() {
            let p = exe_dir.join(".env");
            let m = parse_dotenv(&p);
            (Some(p), m)
        } else if cwd.join(".env").is_file() {
            let p = cwd.join(".env");
            let m = parse_dotenv(&p);
            (Some(p), m)
        } else {
            (None, HashMap::new())
        };

        let env_base = env_file_used
            .as_ref()
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| exe_dir.clone());

        let get_val = |keys: &[&str]| -> Option<String> {
            for &k in keys {
                if let Ok(v) = env::var(k) {
                    if !v.trim().is_empty() {
                        return Some(v.trim().to_string());
                    }
                }
                if let Some(v) = dotenv.get(k) {
                    if !v.trim().is_empty() {
                        return Some(v.trim().to_string());
                    }
                }
            }
            None
        };

        let host = get_val(&["H3RUST_WEB_HOST", "HOST"]).unwrap_or_else(|| "127.0.0.1".to_string());
        let port = get_val(&["H3RUST_WEB_PORT", "PORT"])
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(7860);

        // Default: same directory as h3rust-web.exe (portable ZIP unpacked into h3rust folder)
        let h3rust_exe = if let Some(v) = get_val(&["H3RUST_EXE", "H3RUST_PATH"]) {
            let p = resolve_rel(&env_base, &v);
            if p.is_dir() { p.join("h3rust.exe") } else { p }
        } else {
            let same_dir = exe_dir.join("h3rust.exe");
            let cwd_exe = cwd.join("h3rust.exe");
            let dev_rel = exe_dir.join("..\\..\\..\\target\\release\\h3rust.exe");
            let cwd_dev = cwd.join("target\\release\\h3rust.exe");
            let parent_dev = cwd.join("..\\target\\release\\h3rust.exe");
            if same_dir.is_file() {
                same_dir
            } else if cwd_exe.is_file() {
                cwd_exe
            } else if cwd_dev.is_file() {
                cwd_dev
            } else if parent_dev.is_file() {
                parent_dev
            } else if dev_rel.is_file() {
                dev_rel
            } else {
                same_dir
            }
        };

        let h3_dir = h3rust_exe
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| exe_dir.clone());

        let find_tool = |env_keys: &[&str], name: &str| -> PathBuf {
            if let Some(v) = get_val(env_keys) {
                return resolve_rel(&env_base, &v);
            }
            for cand in [exe_dir.join(name), h3_dir.join(name), cwd.join(name)] {
                if cand.is_file() {
                    return cand;
                }
            }
            PathBuf::from(name)
        };

        let ffmpeg_exe = find_tool(&["H3RUST_FFMPEG_EXE", "FFMPEG_EXE"], "ffmpeg.exe");
        let ffprobe_exe = find_tool(&["H3RUST_FFPROBE_EXE", "FFPROBE_EXE"], "ffprobe.exe");

        let models_dir = if let Some(v) = get_val(&["H3RUST_MODELS_DIR", "H3_MODELS_DIR"]) {
            Some(resolve_rel(&env_base, &v))
        } else {
            let cands = [
                h3_dir.join("models"),
                exe_dir.join("models"),
                PathBuf::from(r"D:\AI\MiniMax-H3\ComfyUI_windows_portable\ComfyUI\models"),
                PathBuf::from(r"D:\AI\ComfyUI-h3test\ComfyUI_windows_portable\ComfyUI\models"),
            ];
            cands.into_iter().find(|p| p.is_dir())
        };

        let data_dir = if let Some(v) = get_val(&["H3RUST_DATA_DIR", "STUDIO_DATA_DIR"]) {
            resolve_rel(&env_base, &v)
        } else {
            env_base.join("studio_data")
        };

        let cond_cache_dir = if let Some(v) = get_val(&["H3RUST_COND_CACHE_DIR", "H3_COND_CACHE_DIR"]) {
            resolve_rel(&env_base, &v)
        } else {
            data_dir.join("cond_cache")
        };

        let enhancer_enabled = get_val(&["ENHANCER_ENABLED"])
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let enhancer_provider = get_val(&["ENHANCER_PROVIDER"])
            .unwrap_or_else(|| "openai_compat".to_string());
        let enhancer_api_url = get_val(&["ENHANCER_API_URL"])
            .unwrap_or_else(|| "http://127.0.0.1:1234/v1/chat/completions".to_string());
        let enhancer_model = get_val(&["ENHANCER_MODEL"]).unwrap_or_default();
        let enhancer_api_key = get_val(&["ENHANCER_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"])
            .unwrap_or_default();
        let enhancer_vision = get_val(&["ENHANCER_VISION"])
            .map(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
            .unwrap_or(false);
        let remote_allow = get_val(&["H3RUST_REMOTE_ALLOW"])
            .map(|v| !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
            .unwrap_or(true);
        let remote_token = get_val(&["H3RUST_REMOTE_TOKEN"]).unwrap_or_default();
        let remote_nodes_env = get_val(&["H3RUST_REMOTE_NODES"]).unwrap_or_default();

        Self {
            host,
            port,
            exe_dir,
            h3rust_exe,
            ffmpeg_exe,
            ffprobe_exe,
            models_dir,
            cond_cache_dir,
            data_dir,
            env_file_used,
            enhancer_enabled,
            enhancer_provider,
            enhancer_api_url,
            enhancer_model,
            enhancer_api_key,
            enhancer_vision,
            remote_allow,
            remote_token,
            remote_nodes_env,
        }
    }
}
