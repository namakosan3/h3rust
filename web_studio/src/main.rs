mod config;
mod engine;
mod enhancer;
mod http;
mod json;
mod mcp;
mod media;
mod sha256;
mod store;

use config::AppConfig;
use engine::{JobManager, JobMeta, ModelInventory, PendingEnhance, align_h3_frames, detect_gpus, resolve_generation_plan, system_prompt_presets_json};
use enhancer::{EnhanceContext, EnhancerConfig};
use http::{HttpRequest, read_request, send_bytes, send_error, send_file, send_json};
use json::JsonValue;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use store::{CutLinkSource, CutRecord, ProjectStore, TakeAssets, TakeRecord, make_unique_id, now_unix_secs, sanitize_id};

const INDEX_HTML: &str = include_str!("../web/index.html");
const STYLE_CSS: &str = include_str!("../web/style.css");
const I18N_JS: &str = include_str!("../web/i18n.js");
const APP_JS: &str = include_str!("../web/app.js");

pub(crate) struct AppState {
    pub cfg: Arc<AppConfig>,
    pub store: Arc<Mutex<ProjectStore>>,
    pub jobs: Arc<JobManager>,
    pub mcp: Arc<mcp::McpState>,
}

fn main() {
    let cfg = Arc::new(AppConfig::load());
    let store = ProjectStore::new(&cfg.data_dir).unwrap_or_else(|e| {
        eprintln!("[ERROR] Failed to initialize studio_data: {}", e);
        std::process::exit(1);
    });
    let recovered = store.recover_stale_takes();
    if recovered > 0 {
        println!("[Startup] Recovered {} interrupted running/queued take(s) -> cancelled", recovered);
    }
    let state = Arc::new(AppState {
        cfg: Arc::clone(&cfg),
        store: Arc::new(Mutex::new(store)),
        jobs: JobManager::new(),
        mcp: Arc::new(mcp::McpState::new()),
    });

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("[ERROR] Failed to bind {}: {}", addr, e);
        std::process::exit(1);
    });

    println!("============================================================================");
    println!("  h3rust Web Studio Server");
    println!("  URL        : http://{}:{}", cfg.host, cfg.port);
    println!("  MCP URL    : http://{}:{}/mcp", cfg.host, cfg.port);
    println!(
        "  h3rust.exe : {} ({})",
        cfg.h3rust_exe.display(),
        if cfg.h3rust_exe.is_file() { "OK" } else { "NOT FOUND" }
    );
    println!("  ffmpeg     : {}", cfg.ffmpeg_exe.display());
    println!(
        "  models_dir : {}",
        cfg.models_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(auto-detect)".to_string())
    );
    println!("  data_dir   : {}", cfg.data_dir.display());
    if let Some(ref ef) = cfg.env_file_used {
        println!("  .env       : {}", ef.display());
    }
    println!("============================================================================");

    for conn in listener.incoming() {
        let Ok(stream) = conn else { continue };
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(stream, st));
    }
}

fn serve_web_asset(stream: &mut TcpStream, cfg: &AppConfig, file: &str, mime: &str, embedded: &str) {
    // Allow live override if `web/<file>` sits next to the executable
    let override_path = cfg.exe_dir.join("web").join(file);
    if override_path.is_file() {
        if let Ok(bytes) = fs::read(&override_path) {
            send_bytes(stream, 200, "OK", mime, &bytes);
            return;
        }
    }
    send_bytes(stream, 200, "OK", mime, embedded.as_bytes());
}

fn handle_client(mut stream: TcpStream, state: Arc<AppState>) {
    let req = match read_request(&mut stream) {
        Ok(r) => r,
        Err(_) => return,
    };

    // Streamable HTTP MCP endpoint (/mcp)
    if req.path == "/mcp" || req.path == "/mcp/" {
        mcp::handle_mcp_request(&mut stream, &req, &state);
        return;
    }

    // Static Web Studio UI
    if req.method == "GET" {
        match req.path.as_str() {
            "/" | "/index.html" => {
                serve_web_asset(&mut stream, &state.cfg, "index.html", "text/html; charset=utf-8", INDEX_HTML);
                return;
            }
            "/style.css" => {
                serve_web_asset(&mut stream, &state.cfg, "style.css", "text/css; charset=utf-8", STYLE_CSS);
                return;
            }
            "/i18n.js" => {
                serve_web_asset(&mut stream, &state.cfg, "i18n.js", "application/javascript; charset=utf-8", I18N_JS);
                return;
            }
            "/app.js" => {
                serve_web_asset(&mut stream, &state.cfg, "app.js", "application/javascript; charset=utf-8", APP_JS);
                return;
            }
            _ => {}
        }
    }

    let segs: Vec<&str> = req
        .path
        .trim_matches('/')
        .split('/')
        .filter(|s| !s.is_empty())
        .collect();

    if segs.first().copied() != Some("api") {
        send_error(&mut stream, 404, "not found");
        return;
    }

    match (req.method.as_str(), segs.as_slice()) {
        ("GET", ["api", "system"]) => handle_system(&mut stream, &state),
        ("GET", ["api", "enhancer", "config"]) => {
            let ecfg = EnhancerConfig::load(&state.cfg);
            send_json(&mut stream, 200, &ecfg.to_public_json());
        }
        ("POST", ["api", "enhancer", "config"]) => handle_save_enhancer_config(&mut stream, &req, &state),
        ("POST", ["api", "enhancer", "probe"]) => handle_probe_enhancer(&mut stream, &req, &state),
        ("GET", ["api", "gpus"]) => {
            let gpus = detect_gpus(&state.cfg);
            let mut m = JsonValue::obj();
            m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
            m.insert("worker".into(), state.jobs.worker_status_json());
            m.insert("workers".into(), state.jobs.workers_status_json());
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("GET", ["api", "worker", "status"]) => {
            let mut m = JsonValue::obj();
            m.insert("worker".into(), state.jobs.worker_status_json());
            m.insert("workers".into(), state.jobs.workers_status_json());
            if let Some(bus) = req.query.get("gpu_pci_bus").filter(|s| !s.trim().is_empty()) {
                m.insert("gpu_worker".into(), state.jobs.worker_status_for_gpu_json(bus));
            }
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("POST", ["api", "worker", "unload"]) => {
            let body = parse_body_json(&req).ok();
            let target_gpu = body
                .as_ref()
                .and_then(|b| b.get_str("gpu_pci_bus"))
                .filter(|s| !s.trim().is_empty());
            match state.jobs.unload_worker(target_gpu) {
                Ok((unloaded, unloaded_gpus)) => {
                    let gpus = detect_gpus(&state.cfg);
                    let was_gpu = unloaded_gpus.first().cloned();
                    let mut m = JsonValue::obj();
                    m.insert("ok".into(), JsonValue::Bool(true));
                    m.insert("unloaded".into(), JsonValue::Bool(unloaded));
                    m.insert(
                        "was_gpu".into(),
                        was_gpu.map(JsonValue::Str).unwrap_or(JsonValue::Null),
                    );
                    m.insert(
                        "unloaded_gpus".into(),
                        JsonValue::Array(unloaded_gpus.into_iter().map(JsonValue::Str).collect()),
                    );
                    m.insert("worker".into(), state.jobs.worker_status_json());
                    m.insert("workers".into(), state.jobs.workers_status_json());
                    m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
                    m.insert("queue".into(), state.jobs.queue_snapshot_json());
                    send_json(&mut stream, 200, &JsonValue::from_obj(m));
                }
                Err(e) => send_error(&mut stream, 409, &e),
            }
        }
        ("GET", ["api", "projects"]) => handle_list_projects(&mut stream, &state),
        ("POST", ["api", "projects"]) => handle_create_project(&mut stream, &req, &state),
        ("GET", ["api", "projects", pid]) => handle_get_project(&mut stream, pid, &state),
        ("PATCH", ["api", "projects", pid]) => handle_update_project(&mut stream, pid, &req, &state),
        ("DELETE", ["api", "projects", pid]) => handle_delete_project(&mut stream, pid, &state),
        ("POST", ["api", "projects", pid, "cuts"]) => handle_create_cut(&mut stream, pid, &req, &state),
        ("PATCH", ["api", "projects", pid, "cuts", cid]) => handle_update_cut(&mut stream, pid, cid, &req, &state),
        ("DELETE", ["api", "projects", pid, "cuts", cid]) => handle_delete_cut(&mut stream, pid, cid, &state),
        ("POST", ["api", "projects", pid, "assets"]) => handle_upload_asset(&mut stream, pid, &req, &state),
        ("GET", ["api", "projects", pid, "assets", aid]) => handle_get_asset(&mut stream, pid, aid, &req, &state),
        ("GET", ["api", "projects", pid, "outputs", fname]) => handle_get_project_file(&mut stream, pid, "outputs", fname, &req, &state),
        ("GET", ["api", "projects", pid, "renders", fname]) => handle_get_project_file(&mut stream, pid, "renders", fname, &req, &state),
        ("POST", ["api", "projects", pid, "preview-plan"]) => handle_preview_plan(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "enhance-prompt"]) => handle_enhance_prompt(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "generate"]) => handle_generate(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "takes", "delete"]) => handle_delete_takes(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "extract-frame"]) => handle_extract_frame(&mut stream, pid, &req, &state),
        ("POST", ["api", "projects", pid, "render-sequence"]) => handle_render_sequence(&mut stream, pid, &req, &state),
        ("DELETE", ["api", "projects", pid, "renders", rid]) => handle_delete_render(&mut stream, pid, rid, &state),
        ("GET", ["api", "queue"]) => {
            send_json(&mut stream, 200, &state.jobs.queue_snapshot_json());
        }
        ("POST", ["api", "queue", "clear"]) => {
            let body = parse_body_json(&req).ok();
            let target_gpu = body
                .as_ref()
                .and_then(|b| b.get_str("gpu_pci_bus"))
                .filter(|s| !s.trim().is_empty());
            let cleared = state.jobs.cancel_all_queued(&state.store, target_gpu);
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert("cleared".into(), JsonValue::Number(cleared as f64));
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("GET", ["api", "jobs"]) => {
            let mut m = JsonValue::obj();
            m.insert("jobs".into(), state.jobs.list_jobs_json());
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            send_json(&mut stream, 200, &JsonValue::from_obj(m));
        }
        ("GET", ["api", "jobs", jid]) => {
            if let Some(j) = state.jobs.get_job_json(jid) {
                send_json(&mut stream, 200, &j);
            } else {
                send_error(&mut stream, 404, "job not found");
            }
        }
        ("POST", ["api", "jobs", jid, "cancel"]) => match state.jobs.cancel_job(jid, &state.store) {
            Ok(immediate) => {
                let mut m = JsonValue::obj();
                m.insert("ok".into(), JsonValue::Bool(true));
                m.insert("immediate".into(), JsonValue::Bool(immediate));
                m.insert("queue".into(), state.jobs.queue_snapshot_json());
                send_json(&mut stream, 200, &JsonValue::from_obj(m));
            }
            Err(e) => send_error(&mut stream, 404, &e),
        },
        _ => send_error(&mut stream, 404, "unknown api endpoint"),
    }
}

fn parse_body_json(req: &HttpRequest) -> Result<JsonValue, String> {
    let s = std::str::from_utf8(&req.body).map_err(|_| "invalid utf8 body".to_string())?;
    json::parse_json(s)
}

fn handle_system(stream: &mut TcpStream, state: &AppState) {
    let gpus = detect_gpus(&state.cfg);
    let inv = ModelInventory::scan(&state.cfg);
    let mut m = JsonValue::obj();
    m.insert("host".into(), JsonValue::Str(state.cfg.host.clone()));
    m.insert("port".into(), JsonValue::Number(state.cfg.port as f64));
    m.insert(
        "h3rust_exe".into(),
        JsonValue::Str(state.cfg.h3rust_exe.to_string_lossy().to_string()),
    );
    m.insert("h3rust_found".into(), JsonValue::Bool(state.cfg.h3rust_exe.is_file()));
    m.insert(
        "ffmpeg_exe".into(),
        JsonValue::Str(state.cfg.ffmpeg_exe.to_string_lossy().to_string()),
    );
    m.insert(
        "data_dir".into(),
        JsonValue::Str(state.cfg.data_dir.to_string_lossy().to_string()),
    );
    m.insert(
        "cond_cache_dir".into(),
        JsonValue::Str(state.cfg.cond_cache_dir.to_string_lossy().to_string()),
    );
    m.insert(
        "env_file".into(),
        state
            .cfg
            .env_file_used
            .as_ref()
            .map(|p| JsonValue::Str(p.to_string_lossy().to_string()))
            .unwrap_or(JsonValue::Null),
    );
    m.insert("gpus".into(), JsonValue::Array(gpus.iter().map(|g| g.to_json()).collect()));
    m.insert("models".into(), inv.to_json());
    m.insert("system_prompts".into(), system_prompt_presets_json());
    m.insert("enhancer".into(), EnhancerConfig::load(&state.cfg).to_public_json());
    m.insert("worker".into(), state.jobs.worker_status_json());
    m.insert("workers".into(), state.jobs.workers_status_json());
    m.insert("queue".into(), state.jobs.queue_snapshot_json());
    m.insert(
        "running_job_id".into(),
        state
            .jobs
            .has_running_job()
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_list_projects(stream: &mut TcpStream, state: &AppState) {
    let st = state.store.lock().unwrap();
    let mut projects = match st.list_projects() {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };
    if projects.is_empty() {
        if let Ok(def) = st.create_project("デフォルトプロジェクト", 1280, 704, 24) {
            projects.push(def);
        }
    }
    let mut m = JsonValue::obj();
    m.insert(
        "projects".into(),
        JsonValue::Array(projects.iter().map(|p| p.summary_json()).collect()),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_create_project(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let name = body.get_str("name").unwrap_or("新規プロジェクト");
    let width = body.get_u64("default_width").unwrap_or(1280) as usize;
    let height = body.get_u64("default_height").unwrap_or(704) as usize;
    let fps = body.get_u64("default_fps").unwrap_or(24) as usize;
    let st = state.store.lock().unwrap();
    match st.create_project(name, width, height, fps) {
        Ok(p) => send_json(stream, 201, &p.to_json()),
        Err(e) => send_error(stream, 500, &e),
    }
}

fn handle_get_project(stream: &mut TcpStream, pid: &str, state: &AppState) {
    let st = state.store.lock().unwrap();
    match st.load_project(pid) {
        Ok(mut p) => {
            p.cuts.sort_by_key(|c| c.number);
            // Ensure each cut's active_take_id falls back to its latest completed take if unset/missing
            let mut repaired = false;
            for cut in &mut p.cuts {
                let valid = cut.active_take_id.as_ref().is_some_and(|aid| {
                    p.takes.iter().any(|t| t.id == *aid && t.status == "done")
                });
                if !valid {
                    if let Some(latest) = p
                        .takes
                        .iter()
                        .rev()
                        .find(|t| (t.cut_id == cut.id || t.cut_number == cut.number) && t.status == "done")
                    {
                        cut.active_take_id = Some(latest.id.clone());
                        repaired = true;
                    }
                }
            }
            if repaired {
                let _ = st.save_project(&p);
            }
            send_json(stream, 200, &p.to_json());
        }
        Err(e) => send_error(stream, 404, &e),
    }
}

fn handle_update_project(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    if let Some(sel_v) = body.get("last_selected_cut_id") {
        proj.last_selected_cut_id = sel_v.as_str().filter(|s| !s.is_empty()).map(String::from);
    }
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    m.insert(
        "last_selected_cut_id".into(),
        proj.last_selected_cut_id
            .clone()
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_delete_project(stream: &mut TcpStream, pid: &str, state: &AppState) {
    let st = state.store.lock().unwrap();
    match st.delete_project(pid) {
        Ok(()) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_create_cut(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let next_num = proj.cuts.iter().map(|c| c.number).max().map(|m| m + 1).unwrap_or(0);
    let number = body.get_i64("number").map(|n| n as i32).unwrap_or(next_num);
    let name = body
        .get_str("name")
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| format!("Cut {}", number));
    let link_source = body.get("link_source").and_then(CutLinkSource::from_json);
    let settings = body.get("settings").and_then(|s| match s {
        JsonValue::Object(_) => Some(s.clone()),
        _ => None,
    });
    let cut = CutRecord {
        id: make_unique_id("cut"),
        number,
        name,
        active_take_id: None,
        link_source,
        settings,
        created_at: now_unix_secs(),
    };
    proj.last_selected_cut_id = Some(cut.id.clone());
    proj.cuts.push(cut.clone());
    proj.cuts.sort_by_key(|c| c.number);
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    send_json(stream, 201, &cut.to_json());
}

fn handle_update_cut(stream: &mut TcpStream, pid: &str, cid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let Some(cut) = proj.cuts.iter_mut().find(|c| c.id == cid) else {
        send_error(stream, 404, "cut not found");
        return;
    };
    if let Some(n) = body.get_i64("number") {
        cut.number = n as i32;
    }
    if let Some(name) = body.get_str("name") {
        cut.name = if name.trim().is_empty() {
            format!("Cut {}", cut.number)
        } else {
            name.trim().to_string()
        };
    }
    if let Some(aid_v) = body.get("active_take_id") {
        cut.active_take_id = aid_v.as_str().map(String::from);
    }
    if let Some(ls_v) = body.get("link_source") {
        cut.link_source = CutLinkSource::from_json(ls_v);
    }
    if let Some(settings_v) = body.get("settings") {
        cut.settings = match settings_v {
            JsonValue::Object(_) => Some(settings_v.clone()),
            _ => None,
        };
    }
    let updated = cut.clone();
    if body.get_bool("select").unwrap_or(false) {
        proj.last_selected_cut_id = Some(updated.id.clone());
    }
    // Keep take cut_number / cut_name synchronized when a cut is renumbered or renamed
    for t in &mut proj.takes {
        if t.cut_id == updated.id {
            t.cut_number = updated.number;
            t.cut_name = updated.name.clone();
        }
    }
    proj.cuts.sort_by_key(|c| c.number);
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    send_json(stream, 200, &updated.to_json());
}

fn handle_delete_cut(stream: &mut TcpStream, pid: &str, cid: &str, state: &AppState) {
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    proj.cuts.retain(|c| c.id != cid);
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_upload_asset(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    if req.body.is_empty() {
        send_error(stream, 400, "empty upload body");
        return;
    }
    let orig_name = req
        .headers
        .get("x-filename")
        .map(|s| http::percent_decode(s))
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "upload.bin".to_string());
    let kind = req
        .headers
        .get("x-kind")
        .map(|s| s.as_str())
        .unwrap_or("ref_image");

    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    match st.store_asset(&mut proj, kind, &orig_name, &req.body) {
        Ok((meta, deduplicated)) => {
            let mut m = JsonValue::obj();
            m.insert("asset".into(), meta.to_json());
            m.insert("deduplicated".into(), JsonValue::Bool(deduplicated));
            send_json(stream, 201, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 500, &e),
    }
}

fn handle_get_asset(stream: &mut TcpStream, pid: &str, aid: &str, req: &HttpRequest, state: &AppState) {
    let (path, meta) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        };
        match st.asset_file_path(&proj, aid) {
            Ok(x) => x,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        }
    };
    let dl = req.query.get("download").map(|v| v == "1" || v == "true").unwrap_or(false);
    let range = req.headers.get("range").map(|s| s.as_str());
    send_file(stream, &path, range, if dl { Some(&meta.orig_name) } else { None });
}

fn handle_get_project_file(
    stream: &mut TcpStream,
    pid: &str,
    subdir: &str,
    fname: &str,
    req: &HttpRequest,
    state: &AppState,
) {
    // Reject path traversal
    if fname.contains('/') || fname.contains('\\') || fname.contains("..") {
        send_error(stream, 400, "invalid filename");
        return;
    }
    let path = {
        let st = state.store.lock().unwrap();
        let pdir = match st.project_dir(pid) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 400, &e);
                return;
            }
        };
        pdir.join(subdir).join(fname)
    };
    if !path.is_file() {
        send_error(stream, 404, "file not found");
        return;
    }
    let dl = req.query.get("download").map(|v| v == "1" || v == "true").unwrap_or(false);
    let dl_name = req.query.get("name").map(|s| s.as_str()).unwrap_or(fname);
    let range = req.headers.get("range").map(|s| s.as_str());
    send_file(stream, &path, range, if dl { Some(dl_name) } else { None });
}

pub(crate) fn build_take_from_body(body: &JsonValue, cut: &CutRecord) -> TakeRecord {
    let fps = (body.get_u64("fps").unwrap_or(24) as usize).clamp(8, 60);
    let duration_mode = body.get_str("duration_mode").unwrap_or("frames").to_string();
    let (raw_frames, duration_sec) = if duration_mode == "seconds" {
        let sec = body.get_f64("duration_sec").unwrap_or(5.0).clamp(0.2, 20.0);
        let rf = (sec * fps as f64).round().max(5.0) as usize;
        (rf, sec)
    } else {
        let rf = (body.get_u64("frames").unwrap_or(124) as usize).clamp(5, 362);
        (rf, rf as f64 / fps as f64)
    };
    let aligned_frames = align_h3_frames(raw_frames).min(362);
    let width = ((body.get_u64("width").unwrap_or(1280) as usize) / 32 * 32).clamp(256, 1920);
    let height = ((body.get_u64("height").unwrap_or(704) as usize) / 32 * 32).clamp(256, 1920);

    let seed = body.get_u64("seed").unwrap_or_else(|| {
        (now_unix_secs().wrapping_mul(1103515245).wrapping_add(12345)) % 2_147_483_647
    });
    let cfg_val = body.get_f64("cfg").unwrap_or(1.0).clamp(1.0, 15.0);

    TakeRecord {
        id: make_unique_id("take"),
        cut_id: cut.id.clone(),
        cut_number: cut.number,
        cut_name: cut.name.clone(),
        created_at: now_unix_secs(),
        elapsed_sec: 0.0,
        status: "running".to_string(),
        error: None,
        gpu_pci_bus: body.get_str("gpu_pci_bus").unwrap_or("").to_string(),
        gpu_name: body.get_str("gpu_name").unwrap_or("").to_string(),
        width,
        height,
        frames: raw_frames,
        aligned_frames,
        fps,
        duration_mode,
        duration_sec: (duration_sec * 100.0).round() / 100.0,
        seed,
        cfg: cfg_val,
        system_prompt_id: body.get_str("system_prompt_id").unwrap_or("none").to_string(),
        system_prompt: body.get_str("system_prompt").unwrap_or("").to_string(),
        prompt: body.get_str("prompt").unwrap_or("").to_string(),
        enhanced_prompt: body
            .get_str("enhanced_prompt")
            .filter(|s| !s.trim().is_empty())
            .map(String::from),
        negative_prompt: body.get_str("negative_prompt").unwrap_or("").to_string(),
        enhanced_negative_prompt: body
            .get_str("enhanced_negative_prompt")
            .filter(|s| !s.trim().is_empty())
            .map(String::from),
        auto_enhance: body.get_bool("auto_enhance"),
        enhance_style: body
            .get_str("enhance_style")
            .filter(|s| !s.trim().is_empty())
            .map(String::from),
        param_mode: body.get_str("param_mode").unwrap_or("auto").to_string(),
        priority: body.get_str("priority").unwrap_or("speed").to_string(),
        manual_params: body
            .get("manual_params")
            .cloned()
            .unwrap_or_else(|| JsonValue::Object(BTreeMap::new())),
        audio_mode: body.get_str("audio_mode").unwrap_or("auto").to_string(),
        resolved_model: String::new(),
        resolved_lora: String::new(),
        resolved_args: Vec::new(),
        assets: body.get("assets").map(TakeAssets::from_json).unwrap_or_default(),
        link_source: body.get("link_source").and_then(CutLinkSource::from_json),
        last_key_link_source: body
            .get("last_key_link_source")
            .and_then(CutLinkSource::from_json),
        video_preview: None,
        video_master: None,
        audio_wav: None,
        thumb: None,
    }
}

fn handle_preview_plan(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let inv = ModelInventory::scan(&state.cfg);
    let st = state.store.lock().unwrap();
    let proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let dummy_cut = CutRecord {
        id: "preview".into(),
        number: body.get_i64("cut_number").unwrap_or(0) as i32,
        name: body.get_str("cut_name").unwrap_or("Cut 0").to_string(),
        active_take_id: None,
        link_source: None,
        settings: None,
        created_at: 0,
    };
    let take = build_take_from_body(&body, &dummy_cut);
    let plan = match resolve_generation_plan(
        &state.cfg,
        &inv,
        &proj,
        &st,
        &take,
        Path::new("prompt.txt"),
        Path::new("output"),
        Path::new("cancel.flag"),
    ) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let mut m = JsonValue::obj();
    m.insert("model".into(), JsonValue::Str(plan.model));
    m.insert("lora".into(), JsonValue::Str(plan.lora));
    m.insert("fl2va_mode".into(), JsonValue::Bool(plan.fl2va_mode));
    m.insert("aligned_frames".into(), JsonValue::Number(take.aligned_frames as f64));
    m.insert(
        "aligned_sec".into(),
        JsonValue::Number(((take.aligned_frames as f64 / take.fps as f64) * 100.0).round() / 100.0),
    );
    m.insert("summary".into(), JsonValue::Str(plan.summary));
    m.insert("manual_params".into(), plan.manual_params);
    m.insert(
        "warning".into(),
        plan.warning.map(JsonValue::Str).unwrap_or(JsonValue::Null),
    );
    m.insert(
        "args".into(),
        JsonValue::Array(plan.args.into_iter().map(JsonValue::Str).collect()),
    );
    send_json(stream, 200, &JsonValue::from_obj(m));
}

pub(crate) fn submit_generation_job(
    state: &AppState,
    pid: &str,
    body: &JsonValue,
) -> Result<(String, String, String, bool, usize, String, Option<String>), (u16, String)> {
    let gpu_req = body.get_str("gpu_pci_bus").unwrap_or("");
    let will_queue = state.jobs.has_active_jobs_on_gpu(gpu_req);

    let inv = ModelInventory::scan(&state.cfg);
    let (take, plan, out_prefix, cancel_file, pending_enhance) = {
        let st = state.store.lock().unwrap();
        let mut proj = st.load_project(pid).map_err(|e| (404, e))?;

        // Resolve or create target cut (defaults to Cut number 0 if not specified!)
        let cut_id_req = body.get_str("cut_id").filter(|s| !s.is_empty());
        let cut_num_req = body.get_i64("cut_number").map(|n| n as i32);
        let cut_name_req = body.get_str("cut_name").map(|s| s.trim().to_string());

        let cut_idx = if let Some(cid) = cut_id_req {
            proj.cuts.iter().position(|c| c.id == cid)
        } else if let Some(cn) = cut_num_req {
            proj.cuts.iter().position(|c| c.number == cn)
        } else {
            proj.cuts.iter().position(|c| c.number == 0)
        };

        let cut = if let Some(idx) = cut_idx {
            if let Some(cn) = cut_num_req {
                proj.cuts[idx].number = cn;
            }
            if let Some(ref cname) = cut_name_req {
                if !cname.is_empty() {
                    proj.cuts[idx].name = cname.clone();
                }
            }
            if let Some(ls_v) = body.get("link_source") {
                proj.cuts[idx].link_source = CutLinkSource::from_json(ls_v);
            }
            proj.cuts[idx].clone()
        } else {
            let num = cut_num_req.unwrap_or(0);
            let name = cut_name_req
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Cut {}", num));
            let c = CutRecord {
                id: make_unique_id("cut"),
                number: num,
                name,
                active_take_id: None,
                link_source: body.get("link_source").and_then(CutLinkSource::from_json),
                settings: None,
                created_at: now_unix_secs(),
            };
            proj.cuts.push(c.clone());
            c
        };

        let mut take = build_take_from_body(body, &cut);

        let auto_enhance = body.get_bool("auto_enhance").unwrap_or(false);
        let enhance_style = body.get_str("enhance_style").unwrap_or("h3_enhance").to_string();
        let need_llm_enhance = auto_enhance
            && !take.prompt.trim().is_empty()
            && take.enhanced_prompt.is_none();
        let pending_enhance_ctx = if need_llm_enhance {
            let ecfg = EnhancerConfig::load(&state.cfg);
            let vision_images = if ecfg.send_vision {
                load_vision_images_for_enhance(&st, &proj, &take.assets)
            } else {
                Vec::new()
            };
            let ectx = EnhanceContext {
                prompt: take.prompt.clone(),
                system_prompt: take.system_prompt.clone(),
                negative_prompt: take.negative_prompt.clone(),
                style: enhance_style.clone(),
                duration_sec: take.aligned_frames as f64 / take.fps.max(1) as f64,
                fps: take.fps,
                has_first_key: take.assets.first_key.is_some()
                    || take.assets.keys.iter().any(|k| k.frame_idx == 0),
                has_last_key: take.assets.last_key.is_some()
                    || take
                        .assets
                        .keys
                        .iter()
                        .any(|k| k.frame_idx + 1 == take.aligned_frames),
                ref_image_count: take.assets.ref_images.len(),
                ref_video_count: take.assets.ref_videos.len(),
                has_audio: take.assets.audio.is_some(),
                is_silence: take.audio_mode == "silence",
                vision_images,
            };
            Some((ecfg, ectx))
        } else {
            None
        };

        // Persist the submitted Generation Settings on the Cut
        {
            let mut sm = JsonValue::obj();
            sm.insert("width".into(), JsonValue::Number(take.width as f64));
            sm.insert("height".into(), JsonValue::Number(take.height as f64));
            if let Some(rp) = body.get_str("res_preset") {
                sm.insert("res_preset".into(), JsonValue::Str(rp.to_string()));
            }
            sm.insert("duration_mode".into(), JsonValue::Str(take.duration_mode.clone()));
            sm.insert("frames".into(), JsonValue::Number(take.frames as f64));
            sm.insert("duration_sec".into(), JsonValue::Number(take.duration_sec));
            sm.insert("fps".into(), JsonValue::Number(take.fps as f64));
            sm.insert("seed".into(), JsonValue::Number(take.seed as f64));
            sm.insert("cfg".into(), JsonValue::Number(take.cfg));
            sm.insert("system_prompt_id".into(), JsonValue::Str(take.system_prompt_id.clone()));
            sm.insert("system_prompt".into(), JsonValue::Str(take.system_prompt.clone()));
            sm.insert("prompt".into(), JsonValue::Str(take.prompt.clone()));
            sm.insert("negative_prompt".into(), JsonValue::Str(take.negative_prompt.clone()));
            sm.insert("auto_enhance".into(), JsonValue::Bool(auto_enhance));
            sm.insert("enhance_style".into(), JsonValue::Str(enhance_style.clone()));
            sm.insert(
                "enhanced_prompt".into(),
                take.enhanced_prompt.clone().map(JsonValue::Str).unwrap_or(JsonValue::Null),
            );
            sm.insert(
                "enhanced_negative_prompt".into(),
                take.enhanced_negative_prompt
                    .clone()
                    .map(JsonValue::Str)
                    .unwrap_or(JsonValue::Null),
            );
            sm.insert("param_mode".into(), JsonValue::Str(take.param_mode.clone()));
            sm.insert("priority".into(), JsonValue::Str(take.priority.clone()));
            sm.insert("audio_mode".into(), JsonValue::Str(take.audio_mode.clone()));
            sm.insert("manual_params".into(), take.manual_params.clone());
            // Keep all attached cut materials (including unchecked ones) on cut.settings,
            // while TakeRecord.assets records strictly the enabled materials used for generation.
            let persisted_assets = body
                .get("cut_assets")
                .map(TakeAssets::from_json)
                .map(|a| a.to_json())
                .unwrap_or_else(|| take.assets.to_json());
            sm.insert("assets".into(), persisted_assets);
            if let Some(dm) = body.get("disabled_materials") {
                if matches!(dm, JsonValue::Object(_)) {
                    sm.insert("disabled_materials".into(), dm.clone());
                }
            }
            sm.insert(
                "link_source".into(),
                take.link_source
                    .as_ref()
                    .map(CutLinkSource::to_json)
                    .unwrap_or(JsonValue::Null),
            );
            if let Some(lk) = body.get("last_key_link_source") {
                sm.insert("last_key_link_source".into(), lk.clone());
            }
            if let Some(target_cut) = proj.cuts.iter_mut().find(|c| c.id == cut.id) {
                target_cut.settings = Some(JsonValue::from_obj(sm));
                target_cut.link_source = take.link_source.clone();
            }
            proj.last_selected_cut_id = Some(cut.id.clone());
        }

        let odir = st.outputs_dir(&proj.id).map_err(|e| (500, e))?;
        let _ = fs::create_dir_all(&odir);

        let eff_prompt = take.enhanced_prompt.as_deref().unwrap_or(&take.prompt);
        let combined_prompt = match (take.system_prompt.trim().is_empty(), eff_prompt.trim().is_empty()) {
            (true, _) => eff_prompt.to_string(),
            (false, true) => take.system_prompt.clone(),
            (false, false) => format!("{}\n\n{}", take.system_prompt.trim(), eff_prompt.trim()),
        };
        let prompt_file = odir.join(format!("{}_prompt.txt", take.id));
        fs::write(&prompt_file, combined_prompt.as_bytes())
            .map_err(|e| (500, format!("write prompt file: {}", e)))?;
        let out_prefix = odir.join(&take.id);
        let cancel_file = odir.join(format!("{}.cancel", take.id));

        let plan = resolve_generation_plan(
            &state.cfg,
            &inv,
            &proj,
            &st,
            &take,
            &prompt_file,
            &out_prefix,
            &cancel_file,
        )
        .map_err(|e| (400, e))?;

        take.status = if will_queue {
            "queued".to_string()
        } else {
            "running".to_string()
        };
        take.resolved_model = plan.model.clone();
        take.resolved_lora = plan.lora.clone();
        take.resolved_args = plan.args.clone();
        proj.takes.push(take.clone());
        proj.cuts.sort_by_key(|c| c.number);
        st.save_project(&proj).map_err(|e| (500, e))?;
        let pending_enhance = pending_enhance_ctx.map(|(ecfg, ectx)| PendingEnhance {
            ecfg,
            ectx,
            prompt_file,
            take_snapshot: take.clone(),
        });
        (take, plan, out_prefix, cancel_file, pending_enhance)
    };

    let keep_model = body.get_bool("keep_model").unwrap_or(false);
    let raw_prompt_one_line: String = take
        .prompt
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let prompt_preview: String = if raw_prompt_one_line.chars().count() > 96 {
        let mut s: String = raw_prompt_one_line.chars().take(95).collect();
        s.push('…');
        s
    } else {
        raw_prompt_one_line
    };
    let gpu_label = if take.gpu_pci_bus.is_empty() {
        "auto".to_string()
    } else {
        format!("PCI {}", take.gpu_pci_bus)
    };
    let specs = format!(
        "{}×{} · {}f@{}fps · seed {} · CFG {:.1} · {}",
        take.width, take.height, take.aligned_frames, take.fps, take.seed, take.cfg, gpu_label
    );
    let meta = JobMeta {
        cut_id: take.cut_id.clone(),
        cut_number: take.cut_number,
        cut_name: take.cut_name.clone(),
        prompt_preview,
        summary: plan.summary.clone(),
        specs,
        gpu_pci_bus: take.gpu_pci_bus.clone(),
        model_label: plan.model.clone(),
    };
    match state.jobs.enqueue_generation(
        Arc::clone(&state.cfg),
        Arc::clone(&state.store),
        pid.to_string(),
        take.id.clone(),
        meta,
        plan.args.clone(),
        out_prefix,
        cancel_file,
        keep_model,
        pending_enhance,
    ) {
        Ok((job_id, queued, queue_position)) => Ok((
            job_id,
            take.id,
            take.cut_id,
            queued,
            queue_position,
            plan.summary,
            plan.warning,
        )),
        Err(e) => {
            let st = state.store.lock().unwrap();
            if let Ok(mut proj) = st.load_project(pid) {
                if let Some(t) = proj.takes.iter_mut().find(|x| x.id == take.id) {
                    t.status = "failed".to_string();
                    t.error = Some(e.clone());
                }
                let _ = st.save_project(&proj);
            }
            Err((500, e))
        }
    }
}

fn handle_generate(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    match submit_generation_job(state, pid, &body) {
        Ok((job_id, take_id, _cut_id, queued, queue_position, summary, warning)) => {
            let take_json = {
                let st = state.store.lock().unwrap();
                st.load_project(pid)
                    .ok()
                    .and_then(|p| p.takes.into_iter().find(|t| t.id == take_id))
                    .map(|t| t.to_json())
                    .unwrap_or(JsonValue::Null)
            };
            let mut m = JsonValue::obj();
            m.insert("job_id".into(), JsonValue::Str(job_id));
            m.insert("queued".into(), JsonValue::Bool(queued));
            m.insert("queue_position".into(), JsonValue::Number(queue_position as f64));
            m.insert("queue".into(), state.jobs.queue_snapshot_json());
            m.insert("take".into(), take_json);
            m.insert("summary".into(), JsonValue::Str(summary));
            m.insert(
                "warning".into(),
                warning.map(JsonValue::Str).unwrap_or(JsonValue::Null),
            );
            send_json(stream, 201, &JsonValue::from_obj(m));
        }
        Err((status, e)) => send_error(stream, status, &e),
    }
}

fn handle_delete_takes(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let ids: Vec<String> = body
        .get("take_ids")
        .and_then(JsonValue::as_array)
        .map(|a| a.iter().filter_map(JsonValue::as_str).map(String::from).collect())
        .unwrap_or_default();
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let live_active = state.jobs.active_take_ids();
    match st.delete_takes(&mut proj, &ids, &live_active) {
        Ok((deleted, skipped_protected)) => {
            let mut m = JsonValue::obj();
            m.insert("deleted".into(), JsonValue::Number(deleted as f64));
            m.insert(
                "skipped_protected".into(),
                JsonValue::Number(skipped_protected as f64),
            );
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_extract_frame(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let take_id = match body.get_str("take_id") {
        Some(t) => t.to_string(),
        None => {
            send_error(stream, 400, "missing take_id");
            return;
        }
    };
    let mode = body.get_str("mode").unwrap_or("last").to_string();
    let time_sec = body.get_f64("time_sec");
    let frame_idx = body.get_u64("frame_idx");

    let (src_video, source_cut_id, source_cut_number) = {
        let st = state.store.lock().unwrap();
        let proj = match st.load_project(pid) {
            Ok(p) => p,
            Err(e) => {
                send_error(stream, 404, &e);
                return;
            }
        };
        let Some(take) = proj.takes.iter().find(|t| t.id == take_id) else {
            send_error(stream, 404, "take not found");
            return;
        };
        let odir = match st.outputs_dir(&proj.id) {
            Ok(d) => d,
            Err(e) => {
                send_error(stream, 500, &e);
                return;
            }
        };
        let vpath = take
            .video_master
            .as_ref()
            .map(|n| odir.join(n))
            .filter(|p| p.is_file())
            .or_else(|| take.video_preview.as_ref().map(|n| odir.join(n)).filter(|p| p.is_file()));
        let Some(vp) = vpath else {
            send_error(stream, 404, "take video file not found");
            return;
        };
        (vp, take.cut_id.clone(), take.cut_number)
    };

    let extracted = match media::extract_frame_png(&state.cfg, &src_video, &mode, time_sec, frame_idx) {
        Ok(x) => x,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };

    let orig_name = if mode == "first" {
        format!("cut{}_first.png", source_cut_number)
    } else if extracted.is_last_frame {
        format!("cut{}_last.png", source_cut_number)
    } else {
        format!("cut{}_{:.2}s.png", source_cut_number, extracted.point_sec)
    };

    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let (asset, _) = match st.store_asset(&mut proj, "extracted_frame", &orig_name, &extracted.png_bytes) {
        Ok(a) => a,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };

    let link = CutLinkSource {
        source_cut_id,
        source_cut_number,
        source_take_id: take_id,
        point_sec: extracted.point_sec,
        point_frame: extracted.point_frame,
        is_last_frame: extracted.is_last_frame,
    };

    let mut m = JsonValue::obj();
    m.insert("asset".into(), asset.to_json());
    m.insert("link_source".into(), link.to_json());
    m.insert("total_duration_sec".into(), JsonValue::Number(extracted.total_duration_sec));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

fn handle_render_sequence(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let start_cut = body.get_i64("start_cut").unwrap_or(0) as i32;
    let end_cut = body.get_i64("end_cut").unwrap_or(9999) as i32;
    let name = body.get_str("name").unwrap_or("");
    let mut out_overrides: HashMap<String, f64> = HashMap::new();
    if let Some(obj) = body.get("out_overrides").and_then(JsonValue::as_object) {
        for (k, v) in obj {
            if let Some(sec) = v.as_f64() {
                if sec > 0.05 {
                    out_overrides.insert(k.clone(), sec);
                }
            }
        }
    }

    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    match media::render_cut_sequence(&state.cfg, &st, &mut proj, start_cut, end_cut, name, &out_overrides) {
        Ok(rec) => {
            let mut m = JsonValue::obj();
            m.insert("render".into(), rec.to_json());
            send_json(stream, 201, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_delete_render(stream: &mut TcpStream, pid: &str, rid: &str, state: &AppState) {
    if sanitize_id(rid).is_err() {
        send_error(stream, 400, "invalid render id");
        return;
    }
    let st = state.store.lock().unwrap();
    let mut proj = match st.load_project(pid) {
        Ok(p) => p,
        Err(e) => {
            send_error(stream, 404, &e);
            return;
        }
    };
    let rdir = match st.renders_dir(&proj.id) {
        Ok(d) => d,
        Err(e) => {
            send_error(stream, 500, &e);
            return;
        }
    };
    proj.renders.retain(|r| {
        if r.id == rid {
            let _ = fs::remove_file(rdir.join(&r.file_name));
            false
        } else {
            true
        }
    });
    if let Err(e) = st.save_project(&proj) {
        send_error(stream, 500, &e);
        return;
    }
    let mut m = JsonValue::obj();
    m.insert("ok".into(), JsonValue::Bool(true));
    send_json(stream, 200, &JsonValue::from_obj(m));
}

pub(crate) fn load_vision_images_for_enhance(
    st: &ProjectStore,
    proj: &store::ProjectData,
    assets: &TakeAssets,
) -> Vec<(String, Vec<u8>, String)> {
    // Collect all attached keyframes and reference images (up to 4 unique images, max 8 MiB each)
    let mut candidates: Vec<(String, &str)> = Vec::new();
    if let Some(ref aid) = assets.first_key {
        candidates.push(("Start Keyframe".to_string(), aid.as_str()));
    }
    if let Some(ref aid) = assets.last_key {
        candidates.push(("End Keyframe".to_string(), aid.as_str()));
    }
    for k in &assets.keys {
        candidates.push((format!("Keyframe f{}", k.frame_idx), k.asset.as_str()));
    }
    for (idx, aid) in assets.ref_images.iter().enumerate() {
        candidates.push((format!("<Picture {}>", idx + 1), aid.as_str()));
    }

    // Deduplicate identical asset IDs while combining their role labels
    let mut ordered: Vec<(String, String)> = Vec::new();
    for (role, aid) in candidates {
        if let Some(entry) = ordered.iter_mut().find(|(id, _)| id == aid) {
            entry.1.push_str(" / ");
            entry.1.push_str(&role);
        } else if ordered.len() < 4 {
            ordered.push((aid.to_string(), role));
        }
    }

    let mut out = Vec::new();
    for (aid, role) in ordered {
        let Ok((path, meta)) = st.asset_file_path(proj, &aid) else {
            continue;
        };
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        if bytes.len() > 8 * 1024 * 1024 {
            continue;
        }
        let mime = store::mime_from_ext(&meta.ext).to_string();
        out.push((role, bytes, mime));
    }
    out
}

fn build_enhancer_cfg_override(base: &EnhancerConfig, body: &JsonValue) -> EnhancerConfig {
    let mut c = base.clone();
    if let Some(b) = body.get_bool("enabled_by_default") {
        c.enabled_by_default = b;
    }
    if let Some(s) = body.get_str("provider").filter(|s| !s.is_empty()) {
        c.provider = s.to_string();
    }
    if let Some(s) = body.get_str("api_url") {
        c.api_url = s.trim().to_string();
    }
    if let Some(s) = body.get_str("model") {
        c.model = s.trim().to_string();
    }
    if let Some(s) = body.get_str("api_key") {
        if !s.trim().is_empty() {
            c.api_key = s.trim().to_string();
        }
    }
    if body.get_bool("clear_api_key").unwrap_or(false) {
        c.api_key.clear();
    }
    if let Some(b) = body.get_bool("send_vision") {
        c.send_vision = b;
    }
    if let Some(b) = body.get_bool("enable_thinking") {
        c.enable_thinking = b;
    }
    if let Some(mt) = body.get_f64("max_tokens") {
        if mt >= 1.0 {
            c.max_tokens = (mt.round() as u32).clamp(128, 16384);
        }
    }
    if let Some(ts) = body.get_f64("timeout_sec") {
        if ts >= 1.0 {
            c.timeout_sec = (ts.round() as u32).clamp(10, 1800);
        }
    }
    if let Some(t) = body.get_f64("temperature") {
        c.temperature = t.clamp(0.0, 1.5);
    }
    if let Some(val) = body.get("top_p") {
        if matches!(val, JsonValue::Null) {
            c.top_p = None;
        } else if let Some(p) = val.as_f64() {
            c.top_p = if p > 0.0 { Some(p.clamp(0.01, 1.0)) } else { None };
        }
    }
    if let Some(val) = body.get("top_k") {
        if matches!(val, JsonValue::Null) {
            c.top_k = None;
        } else if let Some(k) = val.as_f64() {
            c.top_k = if k >= 1.0 {
                Some((k.round() as u32).clamp(1, 1000))
            } else {
                None
            };
        }
    }
    if let Some(s) = body.get_str("default_style").filter(|s| !s.is_empty()) {
        c.default_style = s.to_string();
    }
    if let Some(obj) = body.get("custom_system_prompts").and_then(JsonValue::as_object) {
        c.custom_system_prompts.clear();
        for (k, v) in obj {
            if let Some(txt) = v.as_str() {
                let def = enhancer::default_system_prompt_for(k);
                if !txt.trim().is_empty() && txt.trim() != def.trim() {
                    c.custom_system_prompts.insert(k.clone(), txt.to_string());
                }
            }
        }
    }
    c
}

fn handle_save_enhancer_config(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let current = EnhancerConfig::load(&state.cfg);
    let mut next = build_enhancer_cfg_override(&current, &body);
    next.configured = true;
    if let Err(e) = next.save(&state.cfg) {
        send_error(stream, 500, &e);
        return;
    }
    send_json(stream, 200, &next.to_public_json());
}

fn handle_probe_enhancer(stream: &mut TcpStream, req: &HttpRequest, state: &AppState) {
    let body = parse_body_json(req).unwrap_or_else(|_| JsonValue::Object(BTreeMap::new()));
    let current = EnhancerConfig::load(&state.cfg);
    let probe_cfg = build_enhancer_cfg_override(&current, &body);
    match enhancer::probe_models(&probe_cfg) {
        Ok(models) => {
            let mut m = JsonValue::obj();
            m.insert("ok".into(), JsonValue::Bool(true));
            m.insert(
                "models".into(),
                JsonValue::Array(models.into_iter().map(JsonValue::Str).collect()),
            );
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}

fn handle_enhance_prompt(stream: &mut TcpStream, pid: &str, req: &HttpRequest, state: &AppState) {
    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(e) => {
            send_error(stream, 400, &e);
            return;
        }
    };
    let ecfg = EnhancerConfig::load(&state.cfg);
    let assets = body.get("assets").map(TakeAssets::from_json).unwrap_or_default();
    let fps = (body.get_u64("fps").unwrap_or(24) as usize).clamp(8, 60);
    let duration_mode = body.get_str("duration_mode").unwrap_or("frames");
    let raw_frames = if duration_mode == "seconds" {
        (body.get_f64("duration_sec").unwrap_or(5.0) * fps as f64).round().max(5.0) as usize
    } else {
        body.get_u64("frames").unwrap_or(124) as usize
    };
    let aligned_frames = align_h3_frames(raw_frames).min(362);

    let vision_images = if ecfg.send_vision {
        let st = state.store.lock().unwrap();
        st.load_project(pid)
            .ok()
            .map(|proj| load_vision_images_for_enhance(&st, &proj, &assets))
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let ectx = EnhanceContext {
        prompt: body.get_str("prompt").unwrap_or("").to_string(),
        system_prompt: body.get_str("system_prompt").unwrap_or("").to_string(),
        negative_prompt: body.get_str("negative_prompt").unwrap_or("").to_string(),
        style: body.get_str("enhance_style").unwrap_or("h3_enhance").to_string(),
        duration_sec: aligned_frames as f64 / fps.max(1) as f64,
        fps,
        has_first_key: assets.first_key.is_some()
            || assets.keys.iter().any(|k| k.frame_idx == 0),
        has_last_key: assets.last_key.is_some()
            || assets.keys.iter().any(|k| k.frame_idx + 1 == aligned_frames),
        ref_image_count: assets.ref_images.len(),
        ref_video_count: assets.ref_videos.len(),
        has_audio: assets.audio.is_some(),
        is_silence: body.get_str("audio_mode").unwrap_or("auto") == "silence",
        vision_images,
    };

    match enhancer::enhance_prompt(&ecfg, &ectx) {
        Ok(res) => {
            let mut m = JsonValue::obj();
            m.insert("enhanced_prompt".into(), JsonValue::Str(res.enhanced_prompt));
            m.insert(
                "enhanced_negative".into(),
                res.enhanced_negative.map(JsonValue::Str).unwrap_or(JsonValue::Null),
            );
            m.insert("model_used".into(), JsonValue::Str(res.model_used));
            send_json(stream, 200, &JsonValue::from_obj(m));
        }
        Err(e) => send_error(stream, 400, &e),
    }
}
