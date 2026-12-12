use crate::config::AppConfig;
use crate::json::JsonValue;
use crate::store::{ProjectData, ProjectStore, RenderRecord, make_unique_id, now_unix_secs};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone)]
pub struct VideoProbe {
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub duration_sec: f64,
    pub nb_frames: u64,
    pub has_audio: bool,
}

pub fn probe_video(cfg: &AppConfig, path: &Path) -> VideoProbe {
    let mut res = VideoProbe {
        width: 1280,
        height: 704,
        fps: 24.0,
        duration_sec: 5.0,
        nb_frames: 120,
        has_audio: false,
    };
    let Ok(out) = Command::new(&cfg.ffprobe_exe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,nb_frames,duration:format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
    else {
        return res;
    };
    if !out.status.success() {
        return res;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let mut cur_type = String::new();
    for line in txt.lines() {
        let Some((k, v)) = line.trim().split_once('=') else {
            continue;
        };
        match k {
            "codec_type" => {
                cur_type = v.to_string();
                if v == "audio" {
                    res.has_audio = true;
                }
            }
            "width" if cur_type == "video" => {
                if let Ok(n) = v.parse::<usize>() {
                    if n > 0 {
                        res.width = n;
                    }
                }
            }
            "height" if cur_type == "video" => {
                if let Ok(n) = v.parse::<usize>() {
                    if n > 0 {
                        res.height = n;
                    }
                }
            }
            "r_frame_rate" if cur_type == "video" => {
                if let Some((a, b)) = v.split_once('/') {
                    let num = a.parse::<f64>().unwrap_or(24.0);
                    let den = b.parse::<f64>().unwrap_or(1.0);
                    if den > 0.0 && num > 0.0 {
                        res.fps = num / den;
                    }
                }
            }
            "nb_frames" if cur_type == "video" => {
                if let Ok(n) = v.parse::<u64>() {
                    if n > 0 {
                        res.nb_frames = n;
                    }
                }
            }
            "duration" => {
                if let Ok(d) = v.parse::<f64>() {
                    if d > 0.0 {
                        res.duration_sec = d;
                    }
                }
            }
            _ => {}
        }
    }
    if res.nb_frames == 0 || (res.nb_frames == 120 && res.duration_sec > 0.0) {
        let est = (res.duration_sec * res.fps).round() as u64;
        if est > 0 {
            res.nb_frames = est;
        }
    }
    res
}

pub fn make_thumbnail(cfg: &AppConfig, src_video: &Path, dst_jpg: &Path) -> Result<(), String> {
    let out = Command::new(&cfg.ffmpeg_exe)
        .args(["-y", "-v", "error", "-i"])
        .arg(src_video)
        .args(["-vf", "scale=384:-2", "-frames:v", "1", "-q:v", "4"])
        .arg(dst_jpg)
        .output()
        .map_err(|e| format!("ffmpeg thumb: {}", e))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).to_string());
    }
    Ok(())
}

pub struct ExtractedFrame {
    pub png_bytes: Vec<u8>,
    pub point_sec: f64,
    pub point_frame: u64,
    pub is_last_frame: bool,
    pub total_duration_sec: f64,
}

/// Extract either the very last frame, a frame at `time_sec`, or an exact `frame_idx` as PNG bytes.
pub fn extract_frame_png(
    cfg: &AppConfig,
    src_video: &Path,
    mode: &str,
    time_sec: Option<f64>,
    frame_idx: Option<u64>,
) -> Result<ExtractedFrame, String> {
    let probe = probe_video(cfg, src_video);
    let tmp_png = std::env::temp_dir().join(format!("{}.png", make_unique_id("frame")));

    let (point_sec, point_frame, is_last_frame) = match mode {
        "first" => {
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-i"])
                .arg(src_video)
                .args(["-frames:v", "1", "-q:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract first: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                return Err(format!(
                    "先頭フレーム抽出失敗: {}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            (0.0, 0, false)
        }
        "last" => {
            // Grab exact final frame reliably by seeking near EOF and updating single output image
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-sseof", "-0.5", "-i"])
                .arg(src_video)
                .args(["-update", "1", "-q:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract last: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                // Fallback without -sseof for very short clips
                let out2 = Command::new(&cfg.ffmpeg_exe)
                    .args(["-y", "-v", "error", "-i"])
                    .arg(src_video)
                    .args(["-update", "1", "-q:v", "1"])
                    .arg(&tmp_png)
                    .output()
                    .map_err(|e| format!("ffmpeg extract last fallback: {}", e))?;
                if !out2.status.success() || !tmp_png.is_file() {
                    return Err(format!(
                        "最終フレーム抽出失敗: {}",
                        String::from_utf8_lossy(&out2.stderr)
                    ));
                }
            }
            let pf = probe.nb_frames.saturating_sub(1);
            (probe.duration_sec, pf, true)
        }
        "frame" => {
            let max_f = probe.nb_frames.saturating_sub(1);
            let f = frame_idx.unwrap_or(max_f).min(max_f);
            let t = f as f64 / probe.fps.max(1.0);
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-i"])
                .arg(src_video)
                .args(["-vf", &format!("select=eq(n\\,{})", f), "-frames:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract frame: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                return Err(format!(
                    "フレーム {} 抽出失敗: {}",
                    f,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            (t, f, f >= max_f)
        }
        _ => {
            // "time"
            let max_t = (probe.duration_sec - 0.001).max(0.0);
            let t = time_sec.unwrap_or(max_t).clamp(0.0, max_t);
            let pf = (t * probe.fps).round() as u64;
            let is_last = (probe.duration_sec - t) <= (1.5 / probe.fps.max(1.0));
            let out = Command::new(&cfg.ffmpeg_exe)
                .args(["-y", "-v", "error", "-ss", &format!("{:.4}", t), "-i"])
                .arg(src_video)
                .args(["-frames:v", "1"])
                .arg(&tmp_png)
                .output()
                .map_err(|e| format!("ffmpeg extract time: {}", e))?;
            if !out.status.success() || !tmp_png.is_file() {
                return Err(format!(
                    "時刻 {:.2}s フレーム抽出失敗: {}",
                    t,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            (t, pf, is_last)
        }
    };

    let bytes = fs::read(&tmp_png).map_err(|e| format!("read extracted png: {}", e))?;
    let _ = fs::remove_file(&tmp_png);
    Ok(ExtractedFrame {
        png_bytes: bytes,
        point_sec: (point_sec * 1000.0).round() / 1000.0,
        point_frame,
        is_last_frame,
        total_duration_sec: probe.duration_sec,
    })
}

/// Render a seamless stitched video from cuts in `[start_cut..=end_cut]`, skipping any gapped cut numbers.
/// When cut[i+1] was linked from a mid-point of cut[i], cut[i] is automatically trimmed at that exact point!
pub fn render_cut_sequence(
    cfg: &AppConfig,
    store: &ProjectStore,
    proj: &mut ProjectData,
    start_cut: i32,
    end_cut: i32,
    render_name: &str,
    out_overrides: &HashMap<String, f64>, // optional cut_id -> explicit trim_end_sec
) -> Result<RenderRecord, String> {
    let (lo, hi) = if start_cut <= end_cut {
        (start_cut, end_cut)
    } else {
        (end_cut, start_cut)
    };

    // Collect cuts in range, sorted ascending by cut.number (gapped numbers naturally skipped!)
    let mut selected_cuts: Vec<_> = proj
        .cuts
        .iter()
        .filter(|c| c.number >= lo && c.number <= hi && c.adopted)
        .cloned()
        .collect();
    selected_cuts.sort_by_key(|c| c.number);

    let odir = store.outputs_dir(&proj.id)?;

    struct SegInfo {
        cut_id: String,
        cut_number: i32,
        cut_name: String,
        take_id: String,
        video_path: PathBuf,
        probe: VideoProbe,
        trim_end_sec: Option<f64>,
        link_source: Option<crate::store::CutLinkSource>,
    }

    let mut segs: Vec<SegInfo> = Vec::new();
    for cut in selected_cuts {
        // Choose active_take_id, or latest completed take for this cut
        let take_opt = cut
            .active_take_id
            .as_ref()
            .and_then(|aid| proj.takes.iter().find(|t| t.id == *aid && t.status == "done"))
            .or_else(|| {
                proj.takes
                    .iter()
                    .rev()
                    .find(|t| t.cut_id == cut.id && t.status == "done")
            });
        let Some(take) = take_opt else {
            continue;
        };
        // Prefer preview MP4 (8-bit H.264) or master MP4 (10-bit HEVC)
        let vpath = if let Some(ref mp) = take.video_master {
            let p = odir.join(mp);
            if p.is_file() {
                p
            } else if let Some(ref pp) = take.video_preview {
                odir.join(pp)
            } else {
                continue;
            }
        } else if let Some(ref pp) = take.video_preview {
            odir.join(pp)
        } else {
            continue;
        };
        if !vpath.is_file() {
            continue;
        }
        let probe = probe_video(cfg, &vpath);
        let link_source = take.link_source.clone().or_else(|| cut.link_source.clone());
        segs.push(SegInfo {
            cut_id: cut.id.clone(),
            cut_number: cut.number,
            cut_name: cut.name.clone(),
            take_id: take.id.clone(),
            video_path: vpath,
            probe,
            trim_end_sec: out_overrides.get(&cut.id).copied(),
            link_source,
        });
    }

    if segs.is_empty() {
        return Err(format!(
            "カット番号 {}〜{} の範囲に採用済み（採用チェックON）の生成済み動画が見つかりません。",
            lo, hi
        ));
    }

    // Auto-trim cut[i] if cut[i+1] was started from a mid-point of cut[i]!
    for i in 0..segs.len().saturating_sub(1) {
        if segs[i].trim_end_sec.is_some() {
            continue;
        }
        if let Some(ref link) = segs[i + 1].link_source {
            let matches_prev =
                link.source_cut_id == segs[i].cut_id || link.source_take_id == segs[i].take_id;
            if matches_prev && !link.is_last_frame && link.point_sec > 0.05 {
                let capped = link.point_sec.min(segs[i].probe.duration_sec);
                segs[i].trim_end_sec = Some(capped);
            }
        }
    }

    let target_w = segs[0].probe.width;
    let target_h = segs[0].probe.height;
    let target_fps = segs[0].probe.fps.round().max(1.0) as usize;

    let render_id = make_unique_id("render");
    let file_name = format!("{}.mp4", render_id);
    let rdir = store.renders_dir(&proj.id)?;
    fs::create_dir_all(&rdir).map_err(|e| format!("mkdir renders: {}", e))?;
    let out_mp4 = rdir.join(&file_name);

    let mut cmd = Command::new(&cfg.ffmpeg_exe);
    cmd.args(["-y", "-v", "error"]);
    for seg in &segs {
        cmd.arg("-i").arg(&seg.video_path);
    }

    let mut filters = Vec::new();
    let mut concat_inputs = String::new();
    let mut total_dur = 0.0f64;
    let mut seg_json_arr = Vec::new();

    for (idx, seg) in segs.iter().enumerate() {
        let use_dur = seg.trim_end_sec.unwrap_or(seg.probe.duration_sec);
        total_dur += use_dur;

        let v_trim = if let Some(te) = seg.trim_end_sec {
            format!("trim=start=0:end={:.4},setpts=PTS-STARTPTS,", te)
        } else {
            "setpts=PTS-STARTPTS,".to_string()
        };
        filters.push(format!(
            "[{i}:v]{vt}scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p[v{i}]",
            i = idx,
            vt = v_trim,
            w = target_w,
            h = target_h,
            fps = target_fps
        ));

        if seg.probe.has_audio {
            let a_trim = if let Some(te) = seg.trim_end_sec {
                format!("atrim=start=0:end={:.4},asetpts=PTS-STARTPTS,", te)
            } else {
                "asetpts=PTS-STARTPTS,".to_string()
            };
            filters.push(format!(
                "[{i}:a]{at}aresample=48000,aformat=channel_layouts=stereo[a{i}]",
                i = idx,
                at = a_trim
            ));
        } else {
            filters.push(format!(
                "anullsrc=r=48000:cl=stereo,atrim=0:{dur:.4},asetpts=PTS-STARTPTS[a{i}]",
                dur = use_dur.max(0.05),
                i = idx
            ));
        }
        concat_inputs.push_str(&format!("[v{i}][a{i}]", i = idx));

        let mut sm = JsonValue::obj();
        sm.insert("cut_id".into(), JsonValue::Str(seg.cut_id.clone()));
        sm.insert("cut_number".into(), JsonValue::Number(seg.cut_number as f64));
        sm.insert("cut_name".into(), JsonValue::Str(seg.cut_name.clone()));
        sm.insert("take_id".into(), JsonValue::Str(seg.take_id.clone()));
        sm.insert("source_duration_sec".into(), JsonValue::Number((seg.probe.duration_sec * 100.0).round() / 100.0));
        sm.insert("used_duration_sec".into(), JsonValue::Number((use_dur * 100.0).round() / 100.0));
        sm.insert("trimmed".into(), JsonValue::Bool(seg.trim_end_sec.is_some()));
        seg_json_arr.push(JsonValue::from_obj(sm));
    }

    filters.push(format!(
        "{}concat=n={}:v=1:a=1[vout][aout]",
        concat_inputs,
        segs.len()
    ));
    let filter_complex = filters.join(";");

    let out = cmd
        .args([
            "-filter_complex",
            &filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
        ])
        .arg(&out_mp4)
        .output()
        .map_err(|e| format!("ffmpeg concat 起動失敗: {}", e))?;

    if !out.status.success() || !out_mp4.is_file() {
        return Err(format!(
            "連続レンダリング失敗: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    let final_probe = probe_video(cfg, &out_mp4);
    let rec = RenderRecord {
        id: render_id,
        name: if render_name.trim().is_empty() {
            format!("Cut {} 〜 Cut {}", lo, hi)
        } else {
            render_name.trim().to_string()
        },
        created_at: now_unix_secs(),
        start_cut: lo,
        end_cut: hi,
        file_name,
        duration_sec: (final_probe.duration_sec.max(total_dur) * 100.0).round() / 100.0,
        segments: JsonValue::Array(seg_json_arr),
    };
    proj.renders.push(rec.clone());
    store.save_project(proj)?;
    Ok(rec)
}
