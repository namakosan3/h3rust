use crate::json::JsonValue;
use crate::store::mime_from_ext;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::path::Path;

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: HashMap<String, String>,
    pub headers: HashMap<String, String>, // lowercased keys
    pub body: Vec<u8>,
}

pub fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(h) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(h, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

pub fn percent_encode_rfc5987(s: &str) -> String {
    let mut out = String::new();
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    if n == 0 {
        return Err("empty connection".to_string());
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed request line".to_string());
    }
    let method = parts[0].to_string();
    let raw_target = parts[1];
    let (raw_path, raw_query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_target, None),
    };
    let path = percent_decode(raw_path);
    let mut query = HashMap::new();
    if let Some(q) = raw_query {
        for pair in q.split('&') {
            if pair.is_empty() {
                continue;
            }
            if let Some((k, v)) = pair.split_once('=') {
                query.insert(percent_decode(k), percent_decode(v));
            } else {
                query.insert(percent_decode(pair), String::new());
            }
        }
    }

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // Cap upload size at 2 GiB
    if content_len > 2 * 1024 * 1024 * 1024 {
        return Err("payload too large".to_string());
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).map_err(|e| format!("read body: {}", e))?;
    }

    Ok(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    })
}

pub fn send_bytes(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) {
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

pub fn send_json(stream: &mut TcpStream, status: u16, val: &JsonValue) {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        404 => "Not Found",
        409 => "Conflict",
        _ => "Internal Server Error",
    };
    let s = val.to_json_string();
    send_bytes(
        stream,
        status,
        reason,
        "application/json; charset=utf-8",
        s.as_bytes(),
    );
}

pub fn send_error(stream: &mut TcpStream, status: u16, msg: &str) {
    let mut m = JsonValue::obj();
    m.insert("error".into(), JsonValue::Str(msg.to_string()));
    send_json(stream, status, &JsonValue::from_obj(m));
}

/// Stream a file with full HTTP `Range: bytes=start-end` support (for smooth HTML5 video/audio seeking)
/// and optional `download_name` (`Content-Disposition: attachment`).
pub fn send_file(
    stream: &mut TcpStream,
    path: &Path,
    range_header: Option<&str>,
    download_name: Option<&str>,
) {
    let Ok(mut f) = File::open(path) else {
        send_error(stream, 404, "file not found");
        return;
    };
    let Ok(meta) = f.metadata() else {
        send_error(stream, 404, "file metadata error");
        return;
    };
    let total = meta.len();
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("bin");
    let mime = mime_from_ext(ext);

    let disp = if let Some(name) = download_name {
        let ascii_fb: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
            .collect();
        let enc = percent_encode_rfc5987(name);
        format!(
            "Content-Disposition: attachment; filename=\"{}\"; filename*=UTF-8''{}\r\n",
            ascii_fb, enc
        )
    } else {
        String::new()
    };

    // Parse optional single byte range
    let mut start = 0u64;
    let mut end = total.saturating_sub(1);
    let mut is_partial = false;
    if total > 0 {
        if let Some(rh) = range_header {
            if let Some(spec) = rh.strip_prefix("bytes=") {
                if let Some((a, b)) = spec.split(',').next().unwrap_or("").split_once('-') {
                    let a = a.trim();
                    let b = b.trim();
                    if !a.is_empty() {
                        if let Ok(s) = a.parse::<u64>() {
                            start = s;
                            if !b.is_empty() {
                                if let Ok(e) = b.parse::<u64>() {
                                    end = e.min(total - 1);
                                }
                            }
                            if start < total && start <= end {
                                is_partial = true;
                            }
                        }
                    } else if let Ok(suffix) = b.parse::<u64>() {
                        let take = suffix.min(total);
                        start = total - take;
                        end = total - 1;
                        is_partial = true;
                    }
                }
            }
        }
    }

    let send_len = if total == 0 { 0 } else { end - start + 1 };
    let hdr = if is_partial {
        format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Type: {}\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {}-{}/{}\r\nContent-Length: {}\r\n{}Connection: close\r\n\r\n",
            mime, start, end, total, send_len, disp
        )
    } else {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\n{}Connection: close\r\n\r\n",
            mime, send_len, disp
        )
    };
    if stream.write_all(hdr.as_bytes()).is_err() {
        return;
    }
    if send_len == 0 {
        let _ = stream.flush();
        return;
    }
    if f.seek(SeekFrom::Start(start)).is_err() {
        return;
    }
    let mut remaining = send_len;
    let mut buf = [0u8; 64 * 1024];
    while remaining > 0 {
        let want = (remaining as usize).min(buf.len());
        match f.read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => {
                if stream.write_all(&buf[..n]).is_err() {
                    break;
                }
                remaining -= n as u64;
            }
            Err(_) => break,
        }
    }
    let _ = stream.flush();
}
