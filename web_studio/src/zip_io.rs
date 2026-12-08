//! Pure-Rust ZIP64 Store streaming writer & safe project ZIP extractor (zero external crates).
//!
//! - Writing uses Store (method 0) + UTF-8 flag + ZIP64 extensions when needed (>4 GiB or >=65535 entries),
//!   providing exact pre-computed archive size (for HTTP Content-Length) and O(1) streaming memory usage.
//! - Reading parses the Central Directory (including ZIP64), strictly validates every entry path against
//!   Zip Slip and an explicit project file whitelist (`project.json`, `assets/*`, `outputs/*`, `renders/*`),
//!   extracts Store entries directly in pure Rust with CRC32 verification, and falls back to Windows
//!   .NET `System.IO.Compression.ZipFile` (entry-by-entry with sanitized paths) if any entry uses Deflate.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const ZIP_U32_MAX: u64 = 0xFFFF_FFFF;
const ZIP_U16_MAX: usize = 0xFFFF;
const IO_BUF_SIZE: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// IEEE 802.3 CRC32
// ---------------------------------------------------------------------------

pub struct Crc32 {
    state: u32,
}

impl Crc32 {
    pub fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        let mut c = self.state;
        for &b in bytes {
            c ^= b as u32;
            for _ in 0..8 {
                let mask = (c & 1).wrapping_neg();
                c = (c >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        self.state = c;
    }

    pub fn finalize(self) -> u32 {
        !self.state
    }
}

pub fn crc32_bytes(bytes: &[u8]) -> u32 {
    let mut h = Crc32::new();
    h.update(bytes);
    h.finalize()
}

pub fn crc32_file(path: &Path) -> Result<(u32, u64), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut h = Crc32::new();
    let mut buf = vec![0u8; IO_BUF_SIZE];
    let mut total: u64 = 0;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {}", path.display(), e))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        total += n as u64;
    }
    Ok((h.finalize(), total))
}

// ---------------------------------------------------------------------------
// ZIP64 Store Streaming Writer
// ---------------------------------------------------------------------------

pub enum ZipEntrySource {
    Bytes(Vec<u8>),
    File(PathBuf),
}

pub struct PreparedZipEntry {
    pub name: String,
    pub crc32: u32,
    pub size: u64,
    pub source: ZipEntrySource,
}

impl PreparedZipEntry {
    pub fn from_bytes(name: impl Into<String>, bytes: Vec<u8>) -> Self {
        let crc = crc32_bytes(&bytes);
        let size = bytes.len() as u64;
        Self {
            name: name.into(),
            crc32: crc,
            size,
            source: ZipEntrySource::Bytes(bytes),
        }
    }

    pub fn from_file(name: impl Into<String>, path: PathBuf) -> Result<Self, String> {
        let (crc, size) = crc32_file(&path)?;
        Ok(Self {
            name: name.into(),
            crc32: crc,
            size,
            source: ZipEntrySource::File(path),
        })
    }
}

fn entry_local_extra_len(size: u64) -> usize {
    if size >= ZIP_U32_MAX {
        20 // header(4) + uncomp(8) + comp(8)
    } else {
        0
    }
}

fn entry_cd_extra_len(size: u64, local_offset: u64) -> usize {
    let mut payload = 0usize;
    if size >= ZIP_U32_MAX {
        payload += 16;
    }
    if local_offset >= ZIP_U32_MAX {
        payload += 8;
    }
    if payload > 0 {
        4 + payload
    } else {
        0
    }
}

/// Compute exact final byte length of the ZIP64 Store archive for a list of prepared entries.
pub fn compute_zip64_store_size(entries: &[PreparedZipEntry]) -> u64 {
    let mut offset: u64 = 0;
    let mut cd_size: u64 = 0;
    for e in entries {
        let name_len = e.name.len() as u64;
        let local_extra = entry_local_extra_len(e.size) as u64;
        let cd_extra = entry_cd_extra_len(e.size, offset) as u64;
        offset += 30 + name_len + local_extra + e.size;
        cd_size += 46 + name_len + cd_extra;
    }
    let cd_offset = offset;
    let need_zip64_eocd =
        entries.len() >= ZIP_U16_MAX || cd_size >= ZIP_U32_MAX || cd_offset >= ZIP_U32_MAX;
    let zip64_tail: u64 = if need_zip64_eocd { 56 + 20 } else { 0 };
    cd_offset + cd_size + zip64_tail + 22
}

/// Stream a complete standard ZIP / ZIP64 (Store, UTF-8) archive to `out`.
pub fn write_zip64_store<W: Write>(
    entries: &[PreparedZipEntry],
    out: &mut W,
) -> Result<u64, String> {
    let mut written: u64 = 0;
    let mut offsets: Vec<u64> = Vec::with_capacity(entries.len());
    let mut io_buf = vec![0u8; IO_BUF_SIZE];

    // DOS timestamp: 2026-01-01 00:00:00 (neutral deterministic fallback)
    let dos_time: u16 = 0;
    let dos_date: u16 = ((2026 - 1980) << 9) | (1 << 5) | 1;

    for e in entries {
        let local_offset = written;
        offsets.push(local_offset);
        let name_bytes = e.name.as_bytes();
        let need_z64_size = e.size >= ZIP_U32_MAX;
        let extra_len = entry_local_extra_len(e.size);
        let ver_needed: u16 = if need_z64_size { 45 } else { 20 };
        let hdr_size_u32: u32 = if need_z64_size {
            0xFFFF_FFFF
        } else {
            e.size as u32
        };

        let mut lfh = Vec::with_capacity(30 + name_bytes.len() + extra_len);
        lfh.extend_from_slice(&0x0403_4b50u32.to_le_bytes()); // Local file header signature
        lfh.extend_from_slice(&ver_needed.to_le_bytes());
        lfh.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 filename flag
        lfh.extend_from_slice(&0u16.to_le_bytes()); // Store (0)
        lfh.extend_from_slice(&dos_time.to_le_bytes());
        lfh.extend_from_slice(&dos_date.to_le_bytes());
        lfh.extend_from_slice(&e.crc32.to_le_bytes());
        lfh.extend_from_slice(&hdr_size_u32.to_le_bytes());
        lfh.extend_from_slice(&hdr_size_u32.to_le_bytes());
        lfh.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        lfh.extend_from_slice(&(extra_len as u16).to_le_bytes());
        lfh.extend_from_slice(name_bytes);
        if need_z64_size {
            lfh.extend_from_slice(&0x0001u16.to_le_bytes()); // ZIP64 extra ID
            lfh.extend_from_slice(&16u16.to_le_bytes());
            lfh.extend_from_slice(&e.size.to_le_bytes());
            lfh.extend_from_slice(&e.size.to_le_bytes());
        }
        out.write_all(&lfh).map_err(|err| format!("zip write header: {}", err))?;
        written += lfh.len() as u64;

        match &e.source {
            ZipEntrySource::Bytes(b) => {
                out.write_all(b).map_err(|err| format!("zip write bytes: {}", err))?;
                written += b.len() as u64;
            }
            ZipEntrySource::File(p) => {
                let mut f = File::open(p).map_err(|err| format!("open {}: {}", p.display(), err))?;
                let mut copied: u64 = 0;
                loop {
                    let n = f
                        .read(&mut io_buf)
                        .map_err(|err| format!("read {}: {}", p.display(), err))?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&io_buf[..n])
                        .map_err(|err| format!("zip stream file: {}", err))?;
                    copied += n as u64;
                }
                if copied != e.size {
                    return Err(format!(
                        "file size changed during backup for {}: expected {}, read {}",
                        e.name, e.size, copied
                    ));
                }
                written += copied;
            }
        }
    }

    let cd_offset = written;
    for (e, &local_offset) in entries.iter().zip(offsets.iter()) {
        let name_bytes = e.name.as_bytes();
        let need_z64_size = e.size >= ZIP_U32_MAX;
        let need_z64_off = local_offset >= ZIP_U32_MAX;
        let extra_len = entry_cd_extra_len(e.size, local_offset);
        let ver_needed: u16 = if need_z64_size || need_z64_off { 45 } else { 20 };
        let hdr_size_u32: u32 = if need_z64_size {
            0xFFFF_FFFF
        } else {
            e.size as u32
        };
        let hdr_off_u32: u32 = if need_z64_off {
            0xFFFF_FFFF
        } else {
            local_offset as u32
        };

        let mut cd = Vec::with_capacity(46 + name_bytes.len() + extra_len);
        cd.extend_from_slice(&0x0201_4b50u32.to_le_bytes()); // Central directory signature
        cd.extend_from_slice(&((3u16 << 8) | ver_needed).to_le_bytes()); // Version made by
        cd.extend_from_slice(&ver_needed.to_le_bytes());
        cd.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8
        cd.extend_from_slice(&0u16.to_le_bytes()); // Store
        cd.extend_from_slice(&dos_time.to_le_bytes());
        cd.extend_from_slice(&dos_date.to_le_bytes());
        cd.extend_from_slice(&e.crc32.to_le_bytes());
        cd.extend_from_slice(&hdr_size_u32.to_le_bytes());
        cd.extend_from_slice(&hdr_size_u32.to_le_bytes());
        cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        cd.extend_from_slice(&(extra_len as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes()); // comment len
        cd.extend_from_slice(&0u16.to_le_bytes()); // disk start
        cd.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        cd.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        cd.extend_from_slice(&hdr_off_u32.to_le_bytes());
        cd.extend_from_slice(name_bytes);
        if extra_len > 0 {
            let payload_len = (extra_len - 4) as u16;
            cd.extend_from_slice(&0x0001u16.to_le_bytes());
            cd.extend_from_slice(&payload_len.to_le_bytes());
            if need_z64_size {
                cd.extend_from_slice(&e.size.to_le_bytes());
                cd.extend_from_slice(&e.size.to_le_bytes());
            }
            if need_z64_off {
                cd.extend_from_slice(&local_offset.to_le_bytes());
            }
        }
        out.write_all(&cd).map_err(|err| format!("zip write cd: {}", err))?;
        written += cd.len() as u64;
    }

    let cd_size = written - cd_offset;
    let total_entries = entries.len() as u64;
    let need_zip64_eocd =
        entries.len() >= ZIP_U16_MAX || cd_size >= ZIP_U32_MAX || cd_offset >= ZIP_U32_MAX;

    if need_zip64_eocd {
        let zip64_eocd_offset = written;
        let mut z64 = Vec::with_capacity(56);
        z64.extend_from_slice(&0x0606_4b50u32.to_le_bytes()); // ZIP64 EOCD signature
        z64.extend_from_slice(&44u64.to_le_bytes()); // size of remaining record
        z64.extend_from_slice(&45u16.to_le_bytes()); // version made by
        z64.extend_from_slice(&45u16.to_le_bytes()); // version needed
        z64.extend_from_slice(&0u32.to_le_bytes()); // disk number
        z64.extend_from_slice(&0u32.to_le_bytes()); // disk with cd
        z64.extend_from_slice(&total_entries.to_le_bytes());
        z64.extend_from_slice(&total_entries.to_le_bytes());
        z64.extend_from_slice(&cd_size.to_le_bytes());
        z64.extend_from_slice(&cd_offset.to_le_bytes());
        out.write_all(&z64).map_err(|err| format!("zip write z64 eocd: {}", err))?;
        written += z64.len() as u64;

        let mut loc = Vec::with_capacity(20);
        loc.extend_from_slice(&0x0706_4b50u32.to_le_bytes()); // ZIP64 EOCD locator
        loc.extend_from_slice(&0u32.to_le_bytes()); // disk with z64 eocd
        loc.extend_from_slice(&zip64_eocd_offset.to_le_bytes());
        loc.extend_from_slice(&1u32.to_le_bytes()); // total disks
        out.write_all(&loc).map_err(|err| format!("zip write z64 loc: {}", err))?;
        written += loc.len() as u64;
    }

    let eocd_entries_u16: u16 = if entries.len() >= ZIP_U16_MAX {
        0xFFFF
    } else {
        entries.len() as u16
    };
    let eocd_cd_size_u32: u32 = if cd_size >= ZIP_U32_MAX {
        0xFFFF_FFFF
    } else {
        cd_size as u32
    };
    let eocd_cd_off_u32: u32 = if cd_offset >= ZIP_U32_MAX {
        0xFFFF_FFFF
    } else {
        cd_offset as u32
    };

    let mut eocd = Vec::with_capacity(22);
    eocd.extend_from_slice(&0x0605_4b50u32.to_le_bytes()); // EOCD signature
    eocd.extend_from_slice(&0u16.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes());
    eocd.extend_from_slice(&eocd_entries_u16.to_le_bytes());
    eocd.extend_from_slice(&eocd_entries_u16.to_le_bytes());
    eocd.extend_from_slice(&eocd_cd_size_u32.to_le_bytes());
    eocd.extend_from_slice(&eocd_cd_off_u32.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out.write_all(&eocd).map_err(|err| format!("zip write eocd: {}", err))?;
    written += eocd.len() as u64;

    out.flush().map_err(|err| format!("zip flush: {}", err))?;
    Ok(written)
}

// ---------------------------------------------------------------------------
// Safe ZIP / ZIP64 Central Directory Parser & Project Extractor
// ---------------------------------------------------------------------------

struct CdEntry {
    raw_name: String,
    method: u16,
    crc32: u32,
    comp_size: u64,
    uncomp_size: u64,
    local_offset: u64,
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn parse_central_directory(f: &mut File) -> Result<Vec<CdEntry>, String> {
    let file_len = f
        .metadata()
        .map_err(|e| format!("stat zip: {}", e))?
        .len();
    if file_len < 22 {
        return Err("ZIP ファイルが小さすぎます（破損または ZIP 形式ではありません）".to_string());
    }

    let tail_len = file_len.min(65535 + 22) as usize;
    let tail_start = file_len - tail_len as u64;
    f.seek(SeekFrom::Start(tail_start))
        .map_err(|e| format!("seek eocd: {}", e))?;
    let mut tail = vec![0u8; tail_len];
    f.read_exact(&mut tail)
        .map_err(|e| format!("read eocd: {}", e))?;

    let mut eocd_pos_in_tail = None;
    for i in (0..=tail_len - 22).rev() {
        if read_u32_le(&tail, i) == 0x0605_4b50 {
            let comment_len = read_u16_le(&tail, i + 20) as usize;
            if i + 22 + comment_len == tail_len {
                eocd_pos_in_tail = Some(i);
                break;
            }
        }
    }
    let eocd_rel = eocd_pos_in_tail
        .ok_or_else(|| "有効な ZIP ファイルではありません（EOCD が見つかりません）".to_string())?;
    let eocd_abs = tail_start + eocd_rel as u64;

    let mut entry_count = read_u16_le(&tail, eocd_rel + 10) as u64;
    let mut cd_size = read_u32_le(&tail, eocd_rel + 12) as u64;
    let mut cd_offset = read_u32_le(&tail, eocd_rel + 16) as u64;

    // Check for ZIP64 EOCD Locator immediately preceding EOCD
    if eocd_abs >= 20 {
        let loc_abs = eocd_abs - 20;
        let mut loc = [0u8; 20];
        f.seek(SeekFrom::Start(loc_abs))
            .map_err(|e| format!("seek z64 loc: {}", e))?;
        f.read_exact(&mut loc)
            .map_err(|e| format!("read z64 loc: {}", e))?;
        if read_u32_le(&loc, 0) == 0x0706_4b50 {
            let z64_off = read_u64_le(&loc, 8);
            if z64_off + 56 > file_len {
                return Err("ZIP64 EOCD オフセットが不正です".to_string());
            }
            let mut z64 = [0u8; 56];
            f.seek(SeekFrom::Start(z64_off))
                .map_err(|e| format!("seek z64 eocd: {}", e))?;
            f.read_exact(&mut z64)
                .map_err(|e| format!("read z64 eocd: {}", e))?;
            if read_u32_le(&z64, 0) != 0x0606_4b50 {
                return Err("ZIP64 EOCD シグネチャが不正です".to_string());
            }
            entry_count = read_u64_le(&z64, 32);
            cd_size = read_u64_le(&z64, 40);
            cd_offset = read_u64_le(&z64, 48);
        }
    }

    if cd_offset.saturating_add(cd_size) > file_len {
        return Err("ZIP Central Directory の範囲が不正です".to_string());
    }
    if cd_size > 256 * 1024 * 1024 {
        return Err("ZIP Central Directory が大きすぎます".to_string());
    }

    f.seek(SeekFrom::Start(cd_offset))
        .map_err(|e| format!("seek cd: {}", e))?;
    let mut cd_buf = vec![0u8; cd_size as usize];
    f.read_exact(&mut cd_buf)
        .map_err(|e| format!("read cd: {}", e))?;

    let mut entries = Vec::with_capacity((entry_count as usize).min(100_000));
    let mut pos = 0usize;
    while pos < cd_buf.len() {
        if pos + 46 > cd_buf.len() || read_u32_le(&cd_buf, pos) != 0x0201_4b50 {
            return Err("ZIP Central Directory エントリが破損しています".to_string());
        }
        let method = read_u16_le(&cd_buf, pos + 10);
        let crc32 = read_u32_le(&cd_buf, pos + 16);
        let mut comp_size = read_u32_le(&cd_buf, pos + 20) as u64;
        let mut uncomp_size = read_u32_le(&cd_buf, pos + 24) as u64;
        let name_len = read_u16_le(&cd_buf, pos + 28) as usize;
        let extra_len = read_u16_le(&cd_buf, pos + 30) as usize;
        let comment_len = read_u16_le(&cd_buf, pos + 32) as usize;
        let mut local_offset = read_u32_le(&cd_buf, pos + 42) as u64;

        let name_start = pos + 46;
        let extra_start = name_start + name_len;
        let next_pos = extra_start + extra_len + comment_len;
        if next_pos > cd_buf.len() {
            return Err("ZIP Central Directory エントリ長が不正です".to_string());
        }

        let raw_name = String::from_utf8_lossy(&cd_buf[name_start..extra_start]).to_string();

        // Parse ZIP64 extended information extra field (0x0001) if present
        let mut ep = extra_start;
        let extra_end = extra_start + extra_len;
        while ep + 4 <= extra_end {
            let hdr_id = read_u16_le(&cd_buf, ep);
            let data_len = read_u16_le(&cd_buf, ep + 2) as usize;
            ep += 4;
            if ep + data_len > extra_end {
                break;
            }
            if hdr_id == 0x0001 {
                let mut zp = ep;
                let zend = ep + data_len;
                if uncomp_size == ZIP_U32_MAX && zp + 8 <= zend {
                    uncomp_size = read_u64_le(&cd_buf, zp);
                    zp += 8;
                }
                if comp_size == ZIP_U32_MAX && zp + 8 <= zend {
                    comp_size = read_u64_le(&cd_buf, zp);
                    zp += 8;
                }
                if local_offset == ZIP_U32_MAX && zp + 8 <= zend {
                    local_offset = read_u64_le(&cd_buf, zp);
                }
            }
            ep += data_len;
        }

        entries.push(CdEntry {
            raw_name,
            method,
            crc32,
            comp_size,
            uncomp_size,
            local_offset,
        });
        pos = next_pos;
    }

    Ok(entries)
}

fn sanitize_project_rel_path(norm: &str) -> Result<Option<String>, String> {
    if norm.is_empty() || norm.ends_with('/') {
        return Ok(None); // directory entry
    }
    if norm.contains('\0') || norm.starts_with('/') || norm.contains(':') {
        return Err(format!("不正なパスを含む ZIP です: {}", norm));
    }
    let parts: Vec<&str> = norm.split('/').collect();
    if parts.iter().any(|p| p.is_empty() || *p == "." || *p == "..") {
        return Err(format!("危険な相対パスを含む ZIP です: {}", norm));
    }
    // Ignore macOS archive clutter
    if parts[0] == "__MACOSX" || parts.last().copied() == Some(".DS_Store") {
        return Ok(None);
    }
    match parts.as_slice() {
        ["project.json"] => Ok(Some("project.json".to_string())),
        [dir, fname] if matches!(*dir, "assets" | "outputs" | "renders") => {
            Ok(Some(format!("{}/{}", dir, fname)))
        }
        _ => Ok(None), // ignore unknown metadata files safely
    }
}

/// Extract a validated h3rust project backup ZIP into `dest_dir`.
/// Returns `(extracted_file_count, total_extracted_bytes)`.
pub fn extract_project_zip(zip_path: &Path, dest_dir: &Path) -> Result<(usize, u64), String> {
    let mut f = File::open(zip_path).map_err(|e| format!("open backup zip: {}", e))?;
    let cd_entries = parse_central_directory(&mut f)?;
    if cd_entries.is_empty() {
        return Err("ZIP ファイルが空です".to_string());
    }

    // Detect optional single top-level wrapper folder (e.g. `proj_xxx/project.json`)
    let norm_names: Vec<String> = cd_entries
        .iter()
        .map(|e| e.raw_name.replace('\\', "/"))
        .collect();
    let has_root_project_json = norm_names.iter().any(|n| n == "project.json");
    let strip_prefix: Option<String> = if has_root_project_json {
        None
    } else {
        let mut found: Option<String> = None;
        for n in &norm_names {
            if let Some((prefix, rest)) = n.split_once('/') {
                if rest == "project.json" && !prefix.is_empty() && prefix != "__MACOSX" {
                    found = Some(format!("{}/", prefix));
                    break;
                }
            }
        }
        found
    };

    // Map & validate all whitelisted entries
    let mut plan: Vec<(&CdEntry, String)> = Vec::new();
    let mut seen_rel: HashSet<String> = HashSet::new();
    let mut has_project_json = false;
    let mut has_deflate = false;

    for (entry, norm) in cd_entries.iter().zip(norm_names.iter()) {
        let stripped = match &strip_prefix {
            Some(pfx) => match norm.strip_prefix(pfx) {
                Some(rest) => rest,
                None => continue,
            },
            None => norm.as_str(),
        };
        let Some(rel) = sanitize_project_rel_path(stripped)? else {
            continue;
        };
        if !seen_rel.insert(rel.clone()) {
            continue;
        }
        if rel == "project.json" {
            has_project_json = true;
        }
        if entry.method == 8 {
            has_deflate = true;
        } else if entry.method == 0 {
            if entry.comp_size != entry.uncomp_size {
                return Err(format!(
                    "ZIP エントリサイズが不正です: {} (comp={}, uncomp={})",
                    entry.raw_name, entry.comp_size, entry.uncomp_size
                ));
            }
        } else {
            return Err(format!(
                "未対応の ZIP 圧縮方式 ({}) が含まれています: {}",
                entry.method, entry.raw_name
            ));
        }
        plan.push((entry, rel));
    }

    if !has_project_json {
        return Err("バックアップ ZIP 内に project.json が見つかりません".to_string());
    }

    fs::create_dir_all(dest_dir.join("assets")).map_err(|e| format!("mkdir assets: {}", e))?;
    fs::create_dir_all(dest_dir.join("outputs")).map_err(|e| format!("mkdir outputs: {}", e))?;
    fs::create_dir_all(dest_dir.join("renders")).map_err(|e| format!("mkdir renders: {}", e))?;

    if !has_deflate {
        // Pure-Rust fast streaming extraction with CRC32 verification
        let mut buf = vec![0u8; IO_BUF_SIZE];
        let mut count = 0usize;
        let mut total_bytes = 0u64;
        for (entry, rel) in plan {
            f.seek(SeekFrom::Start(entry.local_offset))
                .map_err(|e| format!("seek entry {}: {}", rel, e))?;
            let mut lfh = [0u8; 30];
            f.read_exact(&mut lfh)
                .map_err(|e| format!("read local header {}: {}", rel, e))?;
            if read_u32_le(&lfh, 0) != 0x0403_4b50 {
                return Err(format!("ZIP ローカルヘッダ破損: {}", rel));
            }
            let nlen = read_u16_le(&lfh, 26) as u64;
            let elen = read_u16_le(&lfh, 28) as u64;
            f.seek(SeekFrom::Current((nlen + elen) as i64))
                .map_err(|e| format!("seek entry data {}: {}", rel, e))?;

            let out_path = dest_dir.join(&rel);
            let mut out_file =
                File::create(&out_path).map_err(|e| format!("create {}: {}", rel, e))?;
            let mut remaining = entry.uncomp_size;
            let mut crc = Crc32::new();
            while remaining > 0 {
                let to_read = (remaining as usize).min(buf.len());
                f.read_exact(&mut buf[..to_read])
                    .map_err(|e| format!("read entry {}: {}", rel, e))?;
                out_file
                    .write_all(&buf[..to_read])
                    .map_err(|e| format!("write entry {}: {}", rel, e))?;
                crc.update(&buf[..to_read]);
                remaining -= to_read as u64;
            }
            let actual_crc = crc.finalize();
            if actual_crc != entry.crc32 {
                return Err(format!(
                    "CRC32 不一致（ZIP 破損）: {} (expected {:08x}, got {:08x})",
                    rel, entry.crc32, actual_crc
                ));
            }
            count += 1;
            total_bytes += entry.uncomp_size;
        }
        return Ok((count, total_bytes));
    }

    // Fallback for externally Deflate-compressed ZIPs: safe entry-by-entry extraction via .NET ZipFile
    extract_deflate_via_powershell(zip_path, dest_dir, strip_prefix.as_deref(), &plan)
}

fn extract_deflate_via_powershell(
    zip_path: &Path,
    dest_dir: &Path,
    strip_prefix: Option<&str>,
    plan: &[(&CdEntry, String)],
) -> Result<(usize, u64), String> {
    let mut allowed_map = String::new();
    for (entry, rel) in plan {
        allowed_map.push_str(&entry.raw_name.replace('\\', "/"));
        allowed_map.push('\t');
        allowed_map.push_str(rel);
        allowed_map.push('\n');
    }
    let manifest_path = dest_dir.join("_extract_manifest.tsv");
    fs::write(&manifest_path, allowed_map.as_bytes())
        .map_err(|e| format!("write extract manifest: {}", e))?;

    let script = r#"
param([string]$ZipPath, [string]$DestDir, [string]$ManifestPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$map = @{}
foreach ($line in [System.IO.File]::ReadAllLines($ManifestPath, [System.Text.Encoding]::UTF8)) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    $parts = $line -split "`t", 2
    if ($parts.Length -eq 2) { $map[$parts[0]] = $parts[1] }
}
$arc = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
try {
    foreach ($e in $arc.Entries) {
        $norm = $e.FullName.Replace('\', '/')
        if ($map.ContainsKey($norm)) {
            $rel = $map[$norm]
            $outPath = Join-Path $DestDir ($rel.Replace('/', [System.IO.Path]::DirectorySeparatorChar))
            $parent = Split-Path -Parent $outPath
            if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
            $inStream = $e.Open()
            try {
                $outStream = [System.IO.File]::Create($outPath)
                try { $inStream.CopyTo($outStream) } finally { $outStream.Dispose() }
            } finally { $inStream.Dispose() }
        }
    }
} finally {
    $arc.Dispose()
}
"#;
    let script_path = dest_dir.join("_extract_zip.ps1");
    fs::write(&script_path, script.as_bytes()).map_err(|e| format!("write extract ps1: {}", e))?;

    let _ = strip_prefix;
    let out = std::process::Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script_path)
        .arg(zip_path)
        .arg(dest_dir)
        .arg(&manifest_path)
        .output()
        .map_err(|e| format!("ZIP 展開プロセス起動失敗: {}", e))?;

    let _ = fs::remove_file(&manifest_path);
    let _ = fs::remove_file(&script_path);

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ZIP 展開エラー: {}", stderr.trim()));
    }
    let total_bytes: u64 = plan.iter().map(|(e, _)| e.uncomp_size).sum();
    Ok((plan.len(), total_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_standard_vector() {
        assert_eq!(crc32_bytes(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn zip_store_roundtrip_and_zip_slip_guard() {
        let tmp = std::env::temp_dir().join(format!("h3_zip_test_{}", crate::store::make_unique_id("t")));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let zip_path = tmp.join("backup.zip");
        let out_dir = tmp.join("extracted");

        let entries = vec![
            PreparedZipEntry::from_bytes("project.json", b"{\"id\":\"proj_1\",\"name\":\"Test\"}".to_vec()),
            PreparedZipEntry::from_bytes("assets/abc123.png", vec![1, 2, 3, 4, 5, 6, 7, 8]),
            PreparedZipEntry::from_bytes("outputs/take1.mp4", vec![9; 4096]),
        ];
        let expected_size = compute_zip64_store_size(&entries);
        {
            let mut f = File::create(&zip_path).unwrap();
            let actual = write_zip64_store(&entries, &mut f).unwrap();
            assert_eq!(actual, expected_size);
        }

        let (count, bytes) = extract_project_zip(&zip_path, &out_dir).unwrap();
        assert_eq!(count, 3);
        assert_eq!(bytes, 29 + 8 + 4096);
        assert_eq!(fs::read(out_dir.join("assets/abc123.png")).unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(fs::read(out_dir.join("outputs/take1.mp4")).unwrap(), vec![9; 4096]);

        // Zip Slip rejection check
        assert!(sanitize_project_rel_path("../evil.txt").is_err());
        assert!(sanitize_project_rel_path("/etc/passwd").is_err());
        assert!(sanitize_project_rel_path("C:/Windows/win.ini").is_err());
        assert_eq!(sanitize_project_rel_path("assets/abc.png").unwrap().as_deref(), Some("assets/abc.png"));
        assert_eq!(sanitize_project_rel_path("unknown/foo.txt").unwrap(), None);

        let _ = fs::remove_dir_all(&tmp);
    }
}
