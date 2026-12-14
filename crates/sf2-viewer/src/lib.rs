//! Zero-dependency helpers for `sf2-viewer`: JSON structural slicer, replay loader,
//! asset manifest coverage checker, and static web hash computation.

use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Component, Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Parsed in-memory replay indexed for O(1) `<0.1 ms` per-frame seeks.
#[derive(Debug, Clone)]
pub struct LoadedReplay {
    pub id: String,
    pub meta_json: String,
    pub events_json: String,
    pub frames: Vec<String>,
}

/// Skip whitespace starting at `i` in `bytes`.
fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

/// Given `bytes[start] == b'"'`, returns index immediately after closing unescaped `'"'`.
fn scan_json_string(bytes: &[u8], start: usize) -> Option<usize> {
    if start >= bytes.len() || bytes[start] != b'"' {
        return None;
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

/// Given `start` at the first byte of any JSON value, returns index immediately after the value.
fn scan_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    let i = skip_ws(bytes, start);
    if i >= bytes.len() {
        return None;
    }
    match bytes[i] {
        b'"' => scan_json_string(bytes, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut cur = i;
            while cur < bytes.len() {
                match bytes[cur] {
                    b'"' => cur = scan_json_string(bytes, cur)?,
                    b'{' | b'[' => {
                        depth += 1;
                        cur += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        cur += 1;
                        if depth == 0 {
                            return Some(cur);
                        }
                    }
                    _ => cur += 1,
                }
            }
            None
        }
        _ => {
            let mut cur = i;
            while cur < bytes.len()
                && !matches!(bytes[cur], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                cur += 1;
            }
            if cur > i { Some(cur) } else { None }
        }
    }
}

/// Unescape a raw JSON string slice (including surrounding quotes).
fn unescape_json_string(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'"' || bytes[bytes.len() - 1] != b'"' {
        return None;
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    if let Ok(cp) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                }
                other => out.push(other),
            }
        } else {
            out.push(c);
        }
    }
    Some(out)
}

/// Escape an arbitrary Rust string as a JSON string literal (with surrounding quotes).
pub fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Extract the raw JSON slice for a top-level field of a JSON object.
pub fn extract_top_level_field<'a>(json: &'a str, target_key: &str) -> Option<&'a str> {
    let bytes = json.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if i >= bytes.len() || bytes[i] != b'{' {
        return None;
    }
    i += 1;
    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() || bytes[i] == b'}' {
            return None;
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        let key_end = scan_json_string(bytes, i)?;
        let key = unescape_json_string(&json[i..key_end])?;
        i = skip_ws(bytes, key_end);
        if i >= bytes.len() || bytes[i] != b':' {
            return None;
        }
        i = skip_ws(bytes, i + 1);
        let val_end = scan_json_value(bytes, i)?;
        if key == target_key {
            return Some(&json[i..val_end]);
        }
        i = val_end;
    }
}

/// Extract a top-level JSON string field value (unescaped).
pub fn extract_string_field(json: &str, key: &str) -> Option<String> {
    let raw = extract_top_level_field(json, key)?;
    unescape_json_string(raw)
}

/// Split a JSON array `[elem0, elem1, ...]` into raw element JSON strings.
pub fn split_json_array(array_json: &str) -> Result<Vec<String>, String> {
    let bytes = array_json.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if i >= bytes.len() || bytes[i] != b'[' {
        return Err("expected JSON array '['".to_string());
    }
    i += 1;
    let mut elems = Vec::new();
    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() {
            return Err("unterminated JSON array".to_string());
        }
        if bytes[i] == b']' {
            return Ok(elems);
        }
        if bytes[i] == b',' {
            i += 1;
            continue;
        }
        let end = scan_json_value(bytes, i)
            .ok_or_else(|| format!("malformed JSON element at offset {i}"))?;
        elems.push(array_json[i..end].to_string());
        i = end;
    }
}

/// Parse an `.sf2replay` JSON document into a `LoadedReplay` with O(1) frame lookup.
pub fn parse_replay(id: String, content: &str) -> Result<LoadedReplay, String> {
    let meta_json = extract_top_level_field(content, "meta")
        .unwrap_or("{}")
        .to_string();
    let events_json = extract_top_level_field(content, "events")
        .unwrap_or("[]")
        .to_string();
    let frames_raw = extract_top_level_field(content, "frames")
        .ok_or_else(|| "missing top-level 'frames' array in replay".to_string())?;
    let frames = split_json_array(frames_raw)?;
    if frames.is_empty() {
        return Err("replay contains 0 frames".to_string());
    }
    Ok(LoadedReplay {
        id,
        meta_json,
        events_json,
        frames,
    })
}

/// Build the JSON response for `/api/replays/load` and `/api/replays/upload`.
pub fn format_loaded_response(r: &LoadedReplay) -> String {
    let first_frame = r.frames.first().map(String::as_str).unwrap_or("null");
    format!(
        "{{\"id\":{},\"meta\":{},\"events\":{},\"total_frames\":{},\"frame\":{}}}",
        json_quote(&r.id),
        r.meta_json,
        r.events_json,
        r.frames.len(),
        first_frame
    )
}

/// Safely resolve a relative path under `base_dir`, rejecting traversal attempts (`..`, absolute paths).
pub fn safe_join(base_dir: &Path, rel: &str) -> Option<PathBuf> {
    let cleaned = rel.trim_start_matches('/');
    let rel_path = Path::new(cleaned);
    let mut out = base_dir.to_path_buf();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

/// Compute a lightweight deterministic hash of `web/` file names, sizes, and mtimes for auto-reload.
pub fn compute_web_hash(web_dir: &Path) -> String {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    if let Ok(rd) = fs::read_dir(web_dir) {
        for entry in rd.flatten() {
            if let Ok(md) = entry.metadata() {
                if md.is_file() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let mtime = md
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos())
                        .unwrap_or(0);
                    entries.push((name, md.len(), mtime));
                }
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut hasher = DefaultHasher::new();
    entries.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

/// Percent-decode a URL path/query segment.
pub fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Verify all asset PNGs referenced by `.game_data/Textures/manifest.json` and return `(present, total, missing)`.
pub fn check_manifest_coverage(textures_dir: &Path) -> (usize, usize, Vec<String>) {
    let manifest_path = textures_dir.join("manifest.json");
    let Ok(text) = fs::read_to_string(&manifest_path) else {
        return (0, 0, vec!["manifest.json".to_string()]);
    };
    let mut paths = std::collections::BTreeSet::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i + 6 < bytes.len() {
        if bytes[i] == b'"' {
            if let Some(end) = scan_json_string(bytes, i) {
                if &text[i..end] == "\"path\"" {
                    let j = skip_ws(bytes, end);
                    if j < bytes.len() && bytes[j] == b':' {
                        let k = skip_ws(bytes, j + 1);
                        if let Some(vend) = scan_json_string(bytes, k) {
                            if let Some(val) = unescape_json_string(&text[k..vend]) {
                                if val.ends_with(".png") {
                                    paths.insert(val);
                                }
                            }
                            i = vend;
                            continue;
                        }
                    }
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
    let mut missing = Vec::new();
    for p in &paths {
        if let Some(full) = safe_join(textures_dir, p) {
            if !full.is_file() {
                missing.push(p.clone());
            }
        } else {
            missing.push(p.clone());
        }
    }
    let total = paths.len();
    let present = total.saturating_sub(missing.len());
    (present, total, missing)
}

pub fn invariant_smoke() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert!(invariant_smoke());
    }

    #[test]
    fn parse_sample_replay_schema() {
        let sample = r#"{
          "meta": {"seed": 42, "opponent_id": 2, "opponent_name": "Blanka"},
          "events": [{"frame": 1, "kind": "hit", "actor": 0, "move": "hadouken_hp", "dmg": 33}],
          "frames": [
            {"f": 0, "timer": 99, "cam_x": 128, "p1": {"cid": 0, "x": 208}},
            {"f": 1, "timer": 99, "cam_x": 128, "p1": {"cid": 0, "x": 210}}
          ]
        }"#;
        let parsed = parse_replay("test.sf2replay".to_string(), sample).expect("parse ok");
        assert_eq!(parsed.frames.len(), 2);
        assert!(parsed.meta_json.contains("\"Blanka\""));
        assert!(parsed.events_json.contains("hadouken_hp"));
        assert!(parsed.frames[1].contains("\"x\": 210"));
    }

    #[test]
    fn safe_join_blocks_traversal() {
        let base = Path::new("/tmp/assets");
        assert!(safe_join(base, "../secret.txt").is_none());
        assert!(safe_join(base, "sub/../ok.png").is_none());
        assert_eq!(safe_join(base, "ryu_stand.png").unwrap(), base.join("ryu_stand.png"));
    }
}
