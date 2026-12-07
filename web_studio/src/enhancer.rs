use crate::config::AppConfig;
use crate::json::{self, JsonValue};
use crate::store::make_unique_id;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

pub const DEFAULT_SYS_H3_ENHANCE: &str = "You are an expert prompt engineer specializing in MiniMax H3 audio-video generation (I2V / FL2V / Ref2VA / T2VA).
Translate (if Japanese/non-English) and enhance the user's direction into a vivid, well-structured English prompt optimized for MiniMax H3.

Rules:
1. Output ONLY the final English prompt text (no preamble, no explanations, no markdown code blocks).
2. Stay strictly faithful to the user's core intent, characters, emotions, and timing beats. Do NOT invent new characters, unexpected scene cuts, or unrelated objects.
3. Preserve any explicit reference tags verbatim: <Picture 1>, <Picture 2>, <Video 1>, <Audio 1>, etc.
4. Keep the clip as ONE continuous shot unless the user explicitly asks for a cut. Enrich with MiniMax H3-effective details:
   - Clear subject pose, micro-expressions, gaze direction, and natural secondary motion (hair, clothing, breathing)
   - Explicit camera framing and smooth camera movement (or steady locked camera if appropriate)
   - Lighting direction, color atmosphere, depth, and environmental motion (dust, wind, reflections)
   - Clear second-by-second pacing fitting the target clip duration
   - Coherent ambient soundscape / foley matching the visuals (unless silent mode is active)
5. Keep length concise and information-dense (typically 100-220 words) so MiniMax H3 tracks every beat accurately.";

pub const DEFAULT_SYS_H3_STRUCTURED: &str = "You are an expert prompt engineer for MiniMax H3 audio-video generation.
Convert and enhance the user's Japanese (or English) direction into MiniMax H3's structured English prompt format.

Rules:
1. Output ONLY the final structured English prompt text using the exact section headers below (no preamble, no explanations, no markdown code fences).
2. Stay strictly faithful to the user's core intent, characters, emotions, and timing beats. Do NOT invent new characters or scene cuts.
3. Preserve all reference tags verbatim (<Picture 1>, <Picture 2>, <Video 1>, <Audio 1>, etc.).
4. Keep the entire output concise and information-dense (around 220-380 words total) so MiniMax H3 tracks every beat accurately without verbosity.
5. Use these exact sections (omit subject_definitions only if no references or keyframes exist):

subject_definitions:
(Define each attached <Picture N>, <Video N>, or keyframe role briefly.)

summary:
(One continuous shot summary: visual style, setting, subject, overall action arc, and target duration.)

retention_analysis:
(What must stay strictly consistent from the keyframes/references: character identity, clothes, lighting, art style, background.)

detailed_description:
(Camera framing & movement, spatial layout, lighting/atmosphere, fine secondary motion, and concise second-by-second TIMING AND CAMERA beats covering 0s to the end of the clip. Explicitly state mouth closed during silent beats if applicable. No subtitles or readable text.)

overall_soundscape:
(Coherent environmental sounds, foley, and voice/dialogue cues matching the visuals, or Silence if silent mode is active.)

non_diegetic_music:
(Background music description, or N/A if none requested.)";

pub const DEFAULT_SYS_TRANSLATE_FAITHFUL: &str = "You are a precise translator for MiniMax H3 video generation prompts.
Translate the user's Japanese (or mixed-language) prompt into clean, natural, direct English suitable for MiniMax H3.

Rules:
1. Output ONLY the final English prompt text (no preamble, no explanations, no markdown fences).
2. Stay strictly faithful to every detail, timing beat, camera instruction, and mood in the user's prompt. Do NOT add extra plot elements, objects, or stylistic flourishes that were not requested.
3. Preserve all reference tags verbatim: <Picture 1>, <Picture 2>, <Video 1>, <Audio 1>, etc.";

pub fn default_system_prompt_for(style: &str) -> &'static str {
    match style {
        "h3_structured" => DEFAULT_SYS_H3_STRUCTURED,
        "translate_faithful" => DEFAULT_SYS_TRANSLATE_FAITHFUL,
        _ => DEFAULT_SYS_H3_ENHANCE,
    }
}

pub fn default_system_prompts_json() -> JsonValue {
    let mut m = JsonValue::obj();
    m.insert("h3_enhance".into(), JsonValue::Str(DEFAULT_SYS_H3_ENHANCE.to_string()));
    m.insert("h3_structured".into(), JsonValue::Str(DEFAULT_SYS_H3_STRUCTURED.to_string()));
    m.insert(
        "translate_faithful".into(),
        JsonValue::Str(DEFAULT_SYS_TRANSLATE_FAITHFUL.to_string()),
    );
    JsonValue::from_obj(m)
}

#[derive(Debug, Clone)]
pub struct EnhancerConfig {
    pub configured: bool,
    pub enabled_by_default: bool,
    /// "openai_compat" (LM Studio / Ollama / llama.cpp / OpenAI) | "gemini" | "anthropic"
    pub provider: String,
    pub api_url: String,
    pub model: String,
    pub api_key: String,
    pub send_vision: bool,
    pub enable_thinking: bool,
    pub max_tokens: u32,
    pub timeout_sec: u32,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub default_style: String,
    /// Optional per-style user overrides (style_key -> custom system prompt text)
    pub custom_system_prompts: BTreeMap<String, String>,
}

impl EnhancerConfig {
    pub fn load(cfg: &AppConfig) -> Self {
        let env_configured = cfg.enhancer_enabled
            || !cfg.enhancer_model.trim().is_empty()
            || !cfg.enhancer_api_key.trim().is_empty();
        let mut c = Self {
            configured: env_configured,
            enabled_by_default: env_configured,
            provider: cfg.enhancer_provider.clone(),
            api_url: cfg.enhancer_api_url.clone(),
            model: cfg.enhancer_model.clone(),
            api_key: cfg.enhancer_api_key.clone(),
            send_vision: cfg.enhancer_vision,
            enable_thinking: false,
            max_tokens: 1536,
            timeout_sec: 180,
            temperature: 0.4,
            top_p: None,
            top_k: None,
            default_style: "h3_enhance".to_string(),
            custom_system_prompts: BTreeMap::new(),
        };
        let p = Self::config_path(cfg);
        if let Ok(raw) = fs::read_to_string(&p) {
            if let Ok(v) = json::parse_json(&raw) {
                c.configured = true;
                c.enabled_by_default = v.get_bool("enabled_by_default").unwrap_or(true);
                if let Some(s) = v.get_str("provider") {
                    if !s.is_empty() {
                        c.provider = s.to_string();
                    }
                }
                if let Some(s) = v.get_str("api_url") {
                    c.api_url = s.to_string();
                }
                if let Some(s) = v.get_str("model") {
                    c.model = s.to_string();
                }
                if let Some(s) = v.get_str("api_key") {
                    if !s.is_empty() {
                        c.api_key = s.to_string();
                    }
                }
                if let Some(b) = v.get_bool("send_vision") {
                    c.send_vision = b;
                }
                if let Some(b) = v.get_bool("enable_thinking") {
                    c.enable_thinking = b;
                }
                if let Some(mt) = v.get_f64("max_tokens") {
                    if mt >= 1.0 {
                        c.max_tokens = (mt.round() as u32).clamp(128, 16384);
                    }
                }
                if let Some(ts) = v.get_f64("timeout_sec") {
                    if ts >= 1.0 {
                        c.timeout_sec = (ts.round() as u32).clamp(10, 1800);
                    }
                }
                if let Some(t) = v.get_f64("temperature") {
                    c.temperature = t.clamp(0.0, 1.5);
                }
                if let Some(p) = v.get_f64("top_p") {
                    c.top_p = if p > 0.0 { Some(p.clamp(0.01, 1.0)) } else { None };
                }
                if let Some(k) = v.get_f64("top_k") {
                    c.top_k = if k >= 1.0 {
                        Some((k.round() as u32).clamp(1, 1000))
                    } else {
                        None
                    };
                }
                if let Some(s) = v.get_str("default_style") {
                    if !s.is_empty() {
                        c.default_style = s.to_string();
                    }
                }
                if let Some(obj) = v.get("custom_system_prompts").and_then(JsonValue::as_object) {
                    for (k, val) in obj {
                        if let Some(txt) = val.as_str() {
                            if !txt.trim().is_empty() {
                                c.custom_system_prompts.insert(k.clone(), txt.to_string());
                            }
                        }
                    }
                }
            }
        }
        if !c.model.trim().is_empty() || !c.api_key.trim().is_empty() {
            c.configured = true;
        }
        c
    }

    pub fn effective_system_prompt(&self, style: &str) -> String {
        if let Some(custom) = self.custom_system_prompts.get(style) {
            if !custom.trim().is_empty() {
                return custom.clone();
            }
        }
        default_system_prompt_for(style).to_string()
    }

    pub fn config_path(cfg: &AppConfig) -> PathBuf {
        cfg.data_dir.join("enhancer_config.json")
    }

    pub fn save(&self, cfg: &AppConfig) -> Result<(), String> {
        fs::create_dir_all(&cfg.data_dir).map_err(|e| format!("mkdir data_dir: {}", e))?;
        let mut m = JsonValue::obj();
        m.insert("enabled_by_default".into(), JsonValue::Bool(self.enabled_by_default));
        m.insert("provider".into(), JsonValue::Str(self.provider.clone()));
        m.insert("api_url".into(), JsonValue::Str(self.api_url.clone()));
        m.insert("model".into(), JsonValue::Str(self.model.clone()));
        m.insert("api_key".into(), JsonValue::Str(self.api_key.clone()));
        m.insert("send_vision".into(), JsonValue::Bool(self.send_vision));
        m.insert("enable_thinking".into(), JsonValue::Bool(self.enable_thinking));
        m.insert("max_tokens".into(), JsonValue::Number(self.max_tokens as f64));
        m.insert("timeout_sec".into(), JsonValue::Number(self.timeout_sec as f64));
        m.insert("temperature".into(), JsonValue::Number(self.temperature));
        m.insert(
            "top_p".into(),
            self.top_p.map(JsonValue::Number).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "top_k".into(),
            self.top_k
                .map(|k| JsonValue::Number(k as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert("default_style".into(), JsonValue::Str(self.default_style.clone()));
        let mut csp = JsonValue::obj();
        for (k, v) in &self.custom_system_prompts {
            if !v.trim().is_empty() {
                csp.insert(k.clone(), JsonValue::Str(v.clone()));
            }
        }
        m.insert("custom_system_prompts".into(), JsonValue::from_obj(csp));
        let p = Self::config_path(cfg);
        fs::write(&p, JsonValue::from_obj(m).to_pretty_string())
            .map_err(|e| format!("save enhancer_config.json: {}", e))
    }

    pub fn to_public_json(&self) -> JsonValue {
        let mut m = JsonValue::obj();
        m.insert("configured".into(), JsonValue::Bool(self.configured));
        m.insert("enabled_by_default".into(), JsonValue::Bool(self.enabled_by_default));
        m.insert("provider".into(), JsonValue::Str(self.provider.clone()));
        m.insert("api_url".into(), JsonValue::Str(self.api_url.clone()));
        m.insert("model".into(), JsonValue::Str(self.model.clone()));
        m.insert("has_api_key".into(), JsonValue::Bool(!self.api_key.trim().is_empty()));
        m.insert("send_vision".into(), JsonValue::Bool(self.send_vision));
        m.insert("enable_thinking".into(), JsonValue::Bool(self.enable_thinking));
        m.insert("max_tokens".into(), JsonValue::Number(self.max_tokens as f64));
        m.insert("timeout_sec".into(), JsonValue::Number(self.timeout_sec as f64));
        m.insert("temperature".into(), JsonValue::Number(self.temperature));
        m.insert(
            "top_p".into(),
            self.top_p.map(JsonValue::Number).unwrap_or(JsonValue::Null),
        );
        m.insert(
            "top_k".into(),
            self.top_k
                .map(|k| JsonValue::Number(k as f64))
                .unwrap_or(JsonValue::Null),
        );
        m.insert("default_style".into(), JsonValue::Str(self.default_style.clone()));
        let mut csp = JsonValue::obj();
        for (k, v) in &self.custom_system_prompts {
            csp.insert(k.clone(), JsonValue::Str(v.clone()));
        }
        m.insert("custom_system_prompts".into(), JsonValue::from_obj(csp));
        m.insert("default_system_prompts".into(), default_system_prompts_json());
        JsonValue::from_obj(m)
    }
}

pub struct EnhanceContext {
    pub prompt: String,
    pub system_prompt: String,
    pub negative_prompt: String,
    /// "h3_enhance" (MiniMax H3 full enhancement + JP->EN) | "translate_faithful" (faithful JP->EN only)
    pub style: String,
    pub duration_sec: f64,
    pub fps: usize,
    pub has_first_key: bool,
    pub has_last_key: bool,
    pub ref_image_count: usize,
    pub ref_video_count: usize,
    pub has_audio: bool,
    pub is_silence: bool,
    /// Attached vision images in order: (role_label, raw_bytes, mime_type)
    pub vision_images: Vec<(String, Vec<u8>, String)>,
}

pub struct EnhanceResult {
    pub enhanced_prompt: String,
    pub enhanced_negative: Option<String>,
    pub model_used: String,
}

pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i] as u32;
        let b1 = if i + 1 < bytes.len() { bytes[i + 1] as u32 } else { 0 };
        let b2 = if i + 2 < bytes.len() { bytes[i + 2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if i + 1 < bytes.len() {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if i + 2 < bytes.len() {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
        i += 3;
    }
    out
}

pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut vals: Vec<u8> = Vec::with_capacity(input.len());
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' => vals.push(b - b'A'),
            b'a'..=b'z' => vals.push(b - b'a' + 26),
            b'0'..=b'9' => vals.push(b - b'0' + 52),
            b'+' | b'-' => vals.push(62),
            b'/' | b'_' => vals.push(63),
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => {}
            _ => return Err(format!("invalid base64 byte: 0x{:02x}", b)),
        }
    }
    let mut out = Vec::with_capacity(vals.len() * 3 / 4);
    let mut i = 0;
    while i < vals.len() {
        let rem = vals.len() - i;
        if rem == 1 {
            return Err("invalid base64 length".to_string());
        }
        let a = vals[i] as u32;
        let b = vals[i + 1] as u32;
        let c = if rem > 2 { vals[i + 2] as u32 } else { 0 };
        let d = if rem > 3 { vals[i + 3] as u32 } else { 0 };
        let triple = (a << 18) | (b << 12) | (c << 6) | d;
        out.push(((triple >> 16) & 0xFF) as u8);
        if rem > 2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if rem > 3 {
            out.push((triple & 0xFF) as u8);
        }
        i += 4;
    }
    Ok(out)
}

fn strip_think_tags(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    while let Some(a) = s.find("<think>") {
        if let Some(b) = s[a..].find("</think>") {
            s.replace_range(a..a + b + 8, "");
        } else {
            break;
        }
    }
    let s = s.trim();
    // Strip accidental markdown code fences
    let s = s
        .strip_prefix("```text")
        .or_else(|| s.strip_prefix("```"))
        .unwrap_or(s)
        .trim();
    let s = s.strip_suffix("```").unwrap_or(s).trim();
    s.to_string()
}

fn run_curl_json(url: &str, headers: &[String], body_json: &str, timeout_sec: u32) -> Result<String, String> {
    let tmp_body = std::env::temp_dir().join(format!("{}.json", make_unique_id("enh_req")));
    let tmp_cfg = std::env::temp_dir().join(format!("{}.cfg", make_unique_id("enh_hdr")));
    fs::write(&tmp_body, body_json.as_bytes()).map_err(|e| format!("write req tmp: {}", e))?;

    // Pass headers via curl config file so API keys never appear in process command line
    let mut cfg_txt = String::new();
    for h in headers {
        let escaped = h.replace('\\', "\\\\").replace('"', "\\\"");
        cfg_txt.push_str(&format!("header = \"{}\"\n", escaped));
    }
    fs::write(&tmp_cfg, cfg_txt.as_bytes()).map_err(|e| format!("write hdr tmp: {}", e))?;

    let timeout_str = timeout_sec.clamp(10, 1800).to_string();
    let out = Command::new("curl.exe")
        .args(["-sS", "--max-time", &timeout_str, "-X", "POST", "-K"])
        .arg(&tmp_cfg)
        .arg("--data-binary")
        .arg(format!("@{}", tmp_body.display()))
        .arg(url)
        .output();

    let _ = fs::remove_file(&tmp_body);
    let _ = fs::remove_file(&tmp_cfg);

    let out = out.map_err(|e| format!("curl.exe 起動失敗: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "LLM API 接続失敗: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

/// Probe models endpoint on OpenAI-compatible servers (LM Studio / Ollama / llama.cpp)
pub fn probe_models(ecfg: &EnhancerConfig) -> Result<Vec<String>, String> {
    if ecfg.provider == "gemini" {
        return Ok(vec![
            "gemini-2.5-flash".to_string(),
            "gemini-2.5-pro".to_string(),
            "gemini-2.0-flash".to_string(),
        ]);
    }
    if ecfg.provider == "anthropic" {
        return Ok(vec![
            "claude-sonnet-4-20250514".to_string(),
            "claude-3-5-haiku-latest".to_string(),
        ]);
    }
    // Derive `/v1/models` from `api_url`
    let base = ecfg
        .api_url
        .trim()
        .trim_end_matches('/')
        .strip_suffix("/chat/completions")
        .unwrap_or_else(|| ecfg.api_url.trim().trim_end_matches('/'));
    let models_url = if base.ends_with("/models") {
        base.to_string()
    } else if base.ends_with("/v1") {
        format!("{}/models", base)
    } else {
        format!("{}/v1/models", base)
    };

    let tmp_cfg = std::env::temp_dir().join(format!("{}.cfg", make_unique_id("enh_probe")));
    let mut cfg_txt = String::new();
    if !ecfg.api_key.trim().is_empty() {
        cfg_txt.push_str(&format!(
            "header = \"Authorization: Bearer {}\"\n",
            ecfg.api_key.trim()
        ));
    }
    let _ = fs::write(&tmp_cfg, cfg_txt.as_bytes());
    let out = Command::new("curl.exe")
        .args(["-sS", "--max-time", "8", "-K"])
        .arg(&tmp_cfg)
        .arg(&models_url)
        .output();
    let _ = fs::remove_file(&tmp_cfg);

    let out = out.map_err(|e| format!("curl.exe 失敗: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "接続できませんでした ({}): {}",
            models_url,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let val = json::parse_json(&txt).map_err(|_| format!("JSON 応答解析失敗: {}", txt.chars().take(160).collect::<String>()))?;
    let mut ids = Vec::new();
    if let Some(arr) = val.get("data").and_then(JsonValue::as_array) {
        for item in arr {
            if let Some(id) = item.get_str("id") {
                ids.push(id.to_string());
            }
        }
    }
    Ok(ids)
}

fn build_meta_instructions(ecfg: &EnhancerConfig, ctx: &EnhanceContext) -> (String, String) {
    let sys = ecfg.effective_system_prompt(&ctx.style);

    let mut cond_lines = Vec::new();
    cond_lines.push(format!("Target duration: {:.2} seconds ({} fps)", ctx.duration_sec, ctx.fps));
    if ctx.has_first_key && ctx.has_last_key {
        cond_lines.push("Mode: First + Last keyframe (FL2V). Start naturally from the first keyframe and land smoothly on the last keyframe.".to_string());
    } else if ctx.has_first_key {
        cond_lines.push("Mode: Start keyframe (I2V). Retain the character, setting, lighting, and art style of the start keyframe.".to_string());
    }
    if ctx.ref_image_count > 0 {
        cond_lines.push(format!("Reference images attached: {} (<Picture 1>..<Picture {}>)", ctx.ref_image_count, ctx.ref_image_count));
    }
    if ecfg.send_vision && !ctx.vision_images.is_empty() {
        let labels: Vec<String> = ctx
            .vision_images
            .iter()
            .enumerate()
            .map(|(i, (role, _, _))| format!("Image {} = {}", i + 1, role))
            .collect();
        cond_lines.push(format!(
            "Vision images attached to this message in order: {}. Inspect ALL attached images carefully and reflect every attached reference/keyframe accurately.",
            labels.join(", ")
        ));
    }
    if ctx.ref_video_count > 0 {
        cond_lines.push(format!("Reference guide video attached: {} (<Video 1>)", ctx.ref_video_count));
    }
    if ctx.is_silence {
        cond_lines.push("Audio: Silent / mouth closed (no speech).".to_string());
    } else if ctx.has_audio {
        cond_lines.push("Audio: External dialogue/audio track provided.".to_string());
    }
    if !ctx.system_prompt.trim().is_empty() {
        cond_lines.push(format!("Style / System guideline already prepended separately (do not repeat verbatim, stay consistent with it): {}", ctx.system_prompt.trim()));
    }

    let user_msg = format!(
        "Context:\n- {}\n\nUser prompt to translate & enhance into English for MiniMax H3:\n{}",
        cond_lines.join("\n- "),
        ctx.prompt.trim()
    );
    (sys, user_msg)
}

fn call_llm_text(
    ecfg: &EnhancerConfig,
    sys_prompt: &str,
    user_text: &str,
    vision_images: &[(String, Vec<u8>, String)],
    max_tokens: u32,
) -> Result<(String, String), String> {
    match ecfg.provider.as_str() {
        "gemini" => {
            if ecfg.api_key.trim().is_empty() {
                return Err("Gemini API キーが未設定です（エンハンサー設定または .env の ENHANCER_API_KEY を指定してください）".to_string());
            }
            let model = if ecfg.model.trim().is_empty() {
                "gemini-2.5-flash"
            } else {
                ecfg.model.trim()
            };
            let url = if ecfg.api_url.trim().is_empty() || ecfg.api_url.contains("127.0.0.1") {
                format!(
                    "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
                    model
                )
            } else {
                ecfg.api_url.trim().to_string()
            };

            let mut parts = Vec::new();
            for (_role, bytes, mime) in vision_images {
                let mut idata = JsonValue::obj();
                idata.insert("mime_type".into(), JsonValue::Str(mime.clone()));
                idata.insert("data".into(), JsonValue::Str(base64_encode(bytes)));
                let mut pm = JsonValue::obj();
                pm.insert("inline_data".into(), JsonValue::from_obj(idata));
                parts.push(JsonValue::from_obj(pm));
            }
            let mut tp = JsonValue::obj();
            tp.insert("text".into(), JsonValue::Str(user_text.to_string()));
            parts.push(JsonValue::from_obj(tp));

            let mut content = JsonValue::obj();
            content.insert("role".into(), JsonValue::Str("user".into()));
            content.insert("parts".into(), JsonValue::Array(parts));

            let mut sys_part = JsonValue::obj();
            sys_part.insert("text".into(), JsonValue::Str(sys_prompt.to_string()));
            let mut sys_inst = JsonValue::obj();
            sys_inst.insert("parts".into(), JsonValue::Array(vec![JsonValue::from_obj(sys_part)]));

            let mut gcfg = JsonValue::obj();
            gcfg.insert("temperature".into(), JsonValue::Number(ecfg.temperature));
            gcfg.insert("maxOutputTokens".into(), JsonValue::Number(max_tokens as f64));
            if let Some(p) = ecfg.top_p {
                gcfg.insert("topP".into(), JsonValue::Number(p));
            }
            if let Some(k) = ecfg.top_k {
                gcfg.insert("topK".into(), JsonValue::Number(k as f64));
            }

            let mut root = JsonValue::obj();
            root.insert("system_instruction".into(), JsonValue::from_obj(sys_inst));
            root.insert("contents".into(), JsonValue::Array(vec![JsonValue::from_obj(content)]));
            root.insert("generationConfig".into(), JsonValue::from_obj(gcfg));

            let headers = vec![
                "Content-Type: application/json".to_string(),
                format!("x-goog-api-key: {}", ecfg.api_key.trim()),
            ];
            let resp = run_curl_json(
                &url,
                &headers,
                &JsonValue::from_obj(root).to_json_string(),
                ecfg.timeout_sec,
            )?;
            let v = json::parse_json(&resp).map_err(|_| format!("Gemini 応答解析エラー: {}", resp.chars().take(240).collect::<String>()))?;
            if let Some(err) = v.get("error").and_then(|e| e.get_str("message")) {
                return Err(format!("Gemini API エラー: {}", err));
            }
            let text = v
                .get("candidates")
                .and_then(JsonValue::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("content"))
                .and_then(|c| c.get("parts"))
                .and_then(JsonValue::as_array)
                .and_then(|p| p.iter().filter_map(|x| x.get_str("text")).next())
                .ok_or_else(|| format!("Gemini 応答にテキストがありません: {}", resp.chars().take(240).collect::<String>()))?;
            Ok((strip_think_tags(text), model.to_string()))
        }
        "anthropic" => {
            if ecfg.api_key.trim().is_empty() {
                return Err("Anthropic API キーが未設定です（ENHANCER_API_KEY を指定してください）".to_string());
            }
            let model = if ecfg.model.trim().is_empty() {
                "claude-sonnet-4-20250514"
            } else {
                ecfg.model.trim()
            };
            let url = if ecfg.api_url.trim().is_empty() || ecfg.api_url.contains("127.0.0.1") {
                "https://api.anthropic.com/v1/messages".to_string()
            } else {
                ecfg.api_url.trim().to_string()
            };

            let mut blocks = Vec::new();
            for (_role, bytes, mime) in vision_images {
                let mut src = JsonValue::obj();
                src.insert("type".into(), JsonValue::Str("base64".into()));
                src.insert("media_type".into(), JsonValue::Str(mime.clone()));
                src.insert("data".into(), JsonValue::Str(base64_encode(bytes)));
                let mut ib = JsonValue::obj();
                ib.insert("type".into(), JsonValue::Str("image".into()));
                ib.insert("source".into(), JsonValue::from_obj(src));
                blocks.push(JsonValue::from_obj(ib));
            }
            let mut tb = JsonValue::obj();
            tb.insert("type".into(), JsonValue::Str("text".into()));
            tb.insert("text".into(), JsonValue::Str(user_text.to_string()));
            blocks.push(JsonValue::from_obj(tb));

            let mut msg = JsonValue::obj();
            msg.insert("role".into(), JsonValue::Str("user".into()));
            msg.insert("content".into(), JsonValue::Array(blocks));

            let mut root = JsonValue::obj();
            root.insert("model".into(), JsonValue::Str(model.to_string()));
            root.insert("max_tokens".into(), JsonValue::Number(max_tokens as f64));
            root.insert("temperature".into(), JsonValue::Number(ecfg.temperature));
            if let Some(p) = ecfg.top_p {
                root.insert("top_p".into(), JsonValue::Number(p));
            }
            if let Some(k) = ecfg.top_k {
                root.insert("top_k".into(), JsonValue::Number(k as f64));
            }
            root.insert("system".into(), JsonValue::Str(sys_prompt.to_string()));
            root.insert("messages".into(), JsonValue::Array(vec![JsonValue::from_obj(msg)]));

            let headers = vec![
                "Content-Type: application/json".to_string(),
                format!("x-api-key: {}", ecfg.api_key.trim()),
                "anthropic-version: 2023-06-01".to_string(),
            ];
            let resp = run_curl_json(
                &url,
                &headers,
                &JsonValue::from_obj(root).to_json_string(),
                ecfg.timeout_sec,
            )?;
            let v = json::parse_json(&resp).map_err(|_| format!("Anthropic 応答解析エラー: {}", resp.chars().take(240).collect::<String>()))?;
            if let Some(err) = v.get("error").and_then(|e| e.get_str("message")) {
                return Err(format!("Anthropic API エラー: {}", err));
            }
            let text = v
                .get("content")
                .and_then(JsonValue::as_array)
                .and_then(|a| a.iter().filter_map(|x| x.get_str("text")).next())
                .ok_or_else(|| format!("Anthropic 応答にテキストがありません: {}", resp.chars().take(240).collect::<String>()))?;
            Ok((strip_think_tags(text), model.to_string()))
        }
        _ => {
            // OpenAI-compatible (LM Studio, Ollama, llama-server, OpenAI, OpenRouter, etc.)
            let raw_url = ecfg.api_url.trim();
            let url = if raw_url.is_empty() {
                "http://127.0.0.1:1234/v1/chat/completions".to_string()
            } else if raw_url.ends_with("/chat/completions") {
                raw_url.to_string()
            } else if raw_url.ends_with("/v1") || raw_url.ends_with("/v1/") {
                format!("{}/chat/completions", raw_url.trim_end_matches('/'))
            } else {
                format!("{}/v1/chat/completions", raw_url.trim_end_matches('/'))
            };

            let mut model = ecfg.model.trim().to_string();
            if model.is_empty() {
                if let Ok(found) = probe_models(ecfg) {
                    if let Some(first) = found.into_iter().next() {
                        model = first;
                    }
                }
            }
            if model.is_empty() {
                model = "local-model".to_string();
            }

            let mut sys_m = JsonValue::obj();
            sys_m.insert("role".into(), JsonValue::Str("system".into()));
            sys_m.insert("content".into(), JsonValue::Str(sys_prompt.to_string()));

            let mut usr_m = JsonValue::obj();
            usr_m.insert("role".into(), JsonValue::Str("user".into()));
            if !vision_images.is_empty() {
                let mut content_parts = Vec::with_capacity(1 + vision_images.len());
                let mut tpart = JsonValue::obj();
                tpart.insert("type".into(), JsonValue::Str("text".into()));
                tpart.insert("text".into(), JsonValue::Str(user_text.to_string()));
                content_parts.push(JsonValue::from_obj(tpart));
                for (_role, bytes, mime) in vision_images {
                    let mut url_obj = JsonValue::obj();
                    url_obj.insert(
                        "url".into(),
                        JsonValue::Str(format!("data:{};base64,{}", mime, base64_encode(bytes))),
                    );
                    let mut ipart = JsonValue::obj();
                    ipart.insert("type".into(), JsonValue::Str("image_url".into()));
                    ipart.insert("image_url".into(), JsonValue::from_obj(url_obj));
                    content_parts.push(JsonValue::from_obj(ipart));
                }
                usr_m.insert("content".into(), JsonValue::Array(content_parts));
            } else {
                usr_m.insert("content".into(), JsonValue::Str(user_text.to_string()));
            }

            let mut root = JsonValue::obj();
            root.insert("model".into(), JsonValue::Str(model.clone()));
            root.insert("temperature".into(), JsonValue::Number(ecfg.temperature));
            root.insert("max_tokens".into(), JsonValue::Number(max_tokens as f64));
            if let Some(p) = ecfg.top_p {
                root.insert("top_p".into(), JsonValue::Number(p));
            }
            if let Some(k) = ecfg.top_k {
                root.insert("top_k".into(), JsonValue::Number(k as f64));
            }
            // Pass enable_thinking on local/OpenAI-compat servers (oMLX / vLLM / llama-server / LM Studio)
            // Defaults to false (OFF) so reasoning models don't burn thousands of hidden thinking tokens.
            if !url.contains("api.openai.com") {
                let mut ctk = JsonValue::obj();
                ctk.insert("enable_thinking".into(), JsonValue::Bool(ecfg.enable_thinking));
                root.insert("chat_template_kwargs".into(), JsonValue::from_obj(ctk));
            }
            root.insert(
                "messages".into(),
                JsonValue::Array(vec![JsonValue::from_obj(sys_m), JsonValue::from_obj(usr_m)]),
            );

            let mut headers = vec!["Content-Type: application/json".to_string()];
            if !ecfg.api_key.trim().is_empty() {
                headers.push(format!("Authorization: Bearer {}", ecfg.api_key.trim()));
            }
            let resp = run_curl_json(
                &url,
                &headers,
                &JsonValue::from_obj(root).to_json_string(),
                ecfg.timeout_sec,
            )?;
            let v = json::parse_json(&resp).map_err(|_| {
                format!(
                    "LLM API 応答解析失敗 ({}): {}",
                    url,
                    resp.chars().take(240).collect::<String>()
                )
            })?;
            if let Some(err) = v.get("error").and_then(|e| e.get_str("message").or_else(|| e.as_str())) {
                return Err(format!("LLM API エラー: {}", err));
            }
            let text = v
                .get("choices")
                .and_then(JsonValue::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("message"))
                .and_then(|m| m.get_str("content"))
                .ok_or_else(|| {
                    format!(
                        "LLM 応答に choices[0].message.content がありません: {}",
                        resp.chars().take(240).collect::<String>()
                    )
                })?;
            Ok((strip_think_tags(text), model))
        }
    }
}

pub fn enhance_prompt(ecfg: &EnhancerConfig, ctx: &EnhanceContext) -> Result<EnhanceResult, String> {
    if ctx.prompt.trim().is_empty() {
        return Err("プロンプトが空です。日本語または英語の指示を入力してください。".to_string());
    }
    let (sys, user_msg) = build_meta_instructions(ecfg, ctx);
    let vision_slice: &[(String, Vec<u8>, String)] = if ecfg.send_vision {
        &ctx.vision_images
    } else {
        &[]
    };
    let main_max_tokens = ecfg.max_tokens.clamp(128, 16384);
    let (enhanced_prompt, model_used) = call_llm_text(ecfg, &sys, &user_msg, vision_slice, main_max_tokens)?;

    // Always enhance/translate negative prompt when provided (Japanese or English)
    let neg_max_tokens = if ecfg.enable_thinking {
        main_max_tokens
    } else {
        main_max_tokens.min(512)
    };
    let enhanced_negative = if !ctx.negative_prompt.trim().is_empty() {
        let neg_sys = if ctx.style == "translate_faithful" {
            "Translate this negative prompt for MiniMax H3 video generation faithfully into concise comma-separated English keywords. Output ONLY the English comma-separated list, no commentary."
        } else {
            "Translate (if Japanese/non-English) and refine this negative prompt for MiniMax H3 video generation into a concise, effective comma-separated list of English negative keywords while staying faithful to the user's intent. Output ONLY the final English comma-separated list, no preamble or commentary."
        };
        match call_llm_text(ecfg, neg_sys, ctx.negative_prompt.trim(), &[], neg_max_tokens) {
            Ok((neg_en, _)) if !neg_en.is_empty() => Some(neg_en),
            _ => None,
        }
    } else {
        None
    };

    Ok(EnhanceResult {
        enhanced_prompt,
        enhanced_negative,
        model_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_and_fences() {
        let s = "<think>reasoning here</think>\n```text\nA boy blinks slowly.\n```";
        assert_eq!(strip_think_tags(s), "A boy blinks slowly.");
    }

    #[test]
    fn base64_basic() {
        assert_eq!(base64_encode(b"hello"), "aGVsbG8=");
    }
}
