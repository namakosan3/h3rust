#![allow(dead_code)]

use crate::json;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const TOKEN_ENDOFTEXT: i32 = 151643;
pub const TOKEN_VISION_START: i32 = 151652;
pub const TOKEN_VISION_END: i32 = 151653;

/// Normalize prompt text to match Python / ComfyUI universal-newline text loading:
/// strips a leading UTF-8 BOM (`\u{FEFF}`) and converts `\r\n` / lone `\r` to `\n`.
/// Without this, Windows CRLF prompt files introduce extra `\r` tokens into Qwen3-VL.
pub fn normalize_prompt_text(s: &str) -> String {
    let stripped = s.strip_prefix('\u{FEFF}').unwrap_or(s);
    if !stripped.contains('\r') {
        return stripped.to_string();
    }
    let mut out = String::with_capacity(stripped.len());
    let mut chars = stripped.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(c);
        }
    }
    out
}

/// Zero-crate Qwen2.5 / Qwen3-VL Byte-Level BPE Tokenizer with MiniMax H3 special tokens.
pub struct QwenTokenizer {
    vocab: HashMap<String, i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    special_tokens: Vec<(String, i32)>,
}

impl QwenTokenizer {
    pub fn load<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref();
        let vocab_str = fs::read_to_string(dir.join("vocab.json"))
            .map_err(|e| format!("read vocab.json: {}", e))?;
        let vocab_json = json::parse_json(&vocab_str)?;
        let obj = vocab_json
            .as_object()
            .ok_or("vocab.json is not a JSON object")?;
        let mut vocab = HashMap::with_capacity(obj.len() + 32);
        for (k, v) in obj {
            let id = v.as_i64().ok_or("bad vocab id")? as i32;
            vocab.insert(k.clone(), id);
        }

        // Standard Qwen special tokens + MiniMax H3 extra tokens
        let mut special_tokens: Vec<(String, i32)> = vec![
            ("<|endoftext|>".into(), 151643),
            ("<|im_start|>".into(), 151644),
            ("<|im_end|>".into(), 151645),
            ("<|object_ref_start|>".into(), 151646),
            ("<|object_ref_end|>".into(), 151647),
            ("<|box_start|>".into(), 151648),
            ("<|box_end|>".into(), 151649),
            ("<|quad_start|>".into(), 151650),
            ("<|quad_end|>".into(), 151651),
            ("<|vision_start|>".into(), 151652),
            ("<|vision_end|>".into(), 151653),
            ("<|vision_pad|>".into(), 151654),
            ("<|image_pad|>".into(), 151655),
            ("<|video_pad|>".into(), 151656),
            ("<d>".into(), 151669),
            ("</d>".into(), 151670),
            ("<|cutoff|>".into(), 151671),
            ("<|lyrics_start|>".into(), 151672),
            ("<|lyrics_end|>".into(), 151673),
            ("<|caption_start|>".into(), 151674),
            ("<|caption_end|>".into(), 151675),
        ];
        // Sort longest first for greedy matching
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        for (tok, id) in &special_tokens {
            vocab.insert(tok.clone(), *id);
        }

        let merges_str = fs::read_to_string(dir.join("merges.txt"))
            .map_err(|e| format!("read merges.txt: {}", e))?;
        let mut bpe_ranks = HashMap::with_capacity(160000);
        let mut rank = 0usize;
        for line in merges_str.lines() {
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = line.split_once(' ') {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        }

        let byte_encoder = build_gpt2_byte_encoder();
        Ok(Self {
            vocab,
            bpe_ranks,
            byte_encoder,
            special_tokens,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut ids = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            // Check special tokens first
            let rem = &text[pos..];
            let mut matched_special = false;
            for (sp, id) in &self.special_tokens {
                if rem.starts_with(sp.as_str()) {
                    ids.push(*id);
                    pos += sp.len();
                    matched_special = true;
                    break;
                }
            }
            if matched_special {
                continue;
            }

            // Find next special token boundary
            let mut next_sp = text.len();
            for (sp, _) in &self.special_tokens {
                if let Some(off) = rem.find(sp.as_str()) {
                    next_sp = next_sp.min(pos + off);
                }
            }
            let chunk = &text[pos..next_sp];
            for piece in pretokenize_qwen2(chunk) {
                let encoded: String = piece
                    .as_bytes()
                    .iter()
                    .map(|&b| self.byte_encoder[b as usize])
                    .collect();
                for tok in self.bpe(&encoded) {
                    if let Some(&id) = self.vocab.get(&tok) {
                        ids.push(id);
                    }
                }
            }
            pos = next_sp;
        }
        ids
    }

    fn bpe(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(String, String)> = None;
            for i in 0..(word.len() - 1) {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&r) = self.bpe_ranks.get(&key) {
                    if r < best_rank {
                        best_rank = r;
                        best_pair = Some(key);
                    }
                }
            }
            let Some((first, second)) = best_pair else {
                break;
            };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() == 1 {
                break;
            }
        }
        word
    }
}

fn build_gpt2_byte_encoder() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

/// Qwen2 regex pre-tokenizer implemented directly in pure Rust (zero crates):
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
fn pretokenize_qwen2(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let len = s.len();
    let mut i = 0usize;

    let peek_char = |idx: usize| -> Option<(char, usize)> {
        if idx >= len {
            None
        } else {
            let ch = s[idx..].chars().next()?;
            Some((ch, ch.len_utf8()))
        }
    };

    while i < len {
        // 1. Contractions: 's|'t|'re|'ve|'m|'ll|'d (case-insensitive, UTF-8 byte-safe)
        if bytes[i] == b'\'' {
            let b1 = bytes.get(i + 1).map(|b| b.to_ascii_lowercase());
            let b2 = bytes.get(i + 2).map(|b| b.to_ascii_lowercase());
            let clen = match (b1, b2) {
                (Some(b'r'), Some(b'e'))
                | (Some(b'v'), Some(b'e'))
                | (Some(b'l'), Some(b'l')) => 3,
                (Some(b's'), _) | (Some(b't'), _) | (Some(b'm'), _) | (Some(b'd'), _) => 2,
                _ => 0,
            };
            if clen > 0 {
                out.push(&s[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let (c0, l0) = peek_char(i).unwrap();

        // 2. Single Unicode digit \p{N}
        if c0.is_numeric() {
            out.push(&s[i..i + l0]);
            i += l0;
            continue;
        }

        // 3. [^\r\n\p{L}\p{N}]?\p{L}+
        if c0.is_alphabetic() {
            let mut j = i + l0;
            while let Some((c, l)) = peek_char(j) {
                if c.is_alphabetic() {
                    j += l;
                } else {
                    break;
                }
            }
            out.push(&s[i..j]);
            i = j;
            continue;
        }
        if c0 != '\r' && c0 != '\n' {
            if let Some((c1, l1)) = peek_char(i + l0) {
                if c1.is_alphabetic() {
                    let mut j = i + l0 + l1;
                    while let Some((c, l)) = peek_char(j) {
                        if c.is_alphabetic() {
                            j += l;
                        } else {
                            break;
                        }
                    }
                    out.push(&s[i..j]);
                    i = j;
                    continue;
                }
            }
        }

        // 4. Optional single space + non-ws/non-letter/non-number run + [\r\n]*
        let mut j = i;
        let starts_space = c0 == ' ';
        if starts_space {
            if let Some((c1, _)) = peek_char(i + 1) {
                if !c1.is_whitespace() && !c1.is_alphabetic() && !c1.is_numeric() {
                    j = i + 1;
                }
            }
        }
        if !c0.is_whitespace() || j > i {
            let mut k = j;
            while let Some((c, l)) = peek_char(k) {
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    k += l;
                } else {
                    break;
                }
            }
            if k > j {
                while let Some((c, l)) = peek_char(k) {
                    if c == '\r' || c == '\n' {
                        k += l;
                    } else {
                        break;
                    }
                }
                out.push(&s[i..k]);
                i = k;
                continue;
            }
        }

        // 5. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if c0.is_whitespace() {
            let mut k = i;
            let mut last_nl_end = None;
            while let Some((c, l)) = peek_char(k) {
                if c.is_whitespace() {
                    k += l;
                    if c == '\r' || c == '\n' {
                        last_nl_end = Some(k);
                    }
                } else {
                    break;
                }
            }
            if let Some(nl_end) = last_nl_end {
                out.push(&s[i..nl_end]);
                i = nl_end;
            } else if k < len && k > i + l0 {
                // \s+(?!\S): leave the final space for the next token!
                let prev_char_len = s[i..k].chars().next_back().unwrap().len_utf8();
                let split = k - prev_char_len;
                out.push(&s[i..split]);
                i = split;
            } else {
                out.push(&s[i..k]);
                i = k;
            }
            continue;
        }

        // Fallback single char
        out.push(&s[i..i + l0]);
        i += l0;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_prompt_strips_bom_and_crlf() {
        assert_eq!(normalize_prompt_text("\u{FEFF}a\r\nb\rc\n"), "a\nb\nc\n");
        assert_eq!(normalize_prompt_text("plain\ntext"), "plain\ntext");
        assert_eq!(normalize_prompt_text("a\r\n\r\nb"), "a\n\nb");
    }

    #[test]
    fn pretokenize_handles_utf8_after_apostrophe() {
        // Previously panicked on slicing mid-UTF-8 char after '\''
        let pieces = pretokenize_qwen2("Quell'あいうえお It's we'RE I'll 'll");
        assert!(!pieces.is_empty());
        assert!(pieces.contains(&"'s"));
        assert!(pieces.contains(&"'RE"));
        assert!(pieces.contains(&"'ll"));
        // Leading space + apostrophe binds as " '" followed by "ll" (matches HF Qwen2Tokenizer)
        assert!(pieces.contains(&" '"));
        assert_eq!(pieces.concat(), "Quell'あいうえお It's we'RE I'll 'll");
    }
}
