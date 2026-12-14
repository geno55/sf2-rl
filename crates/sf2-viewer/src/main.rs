//! Zero-dependency HTTP/1.1 visual replay verifier server (`sf2-viewer`).
//!
//! Serves the SF2 SNES HTML5 Canvas replay verifier (`web/`), extracted authentic SNES PNG
//! sprites/stages/portraits/HUD (`.game_data/Textures/`), and O(1) `<2 ms` frame seeks over
//! `.sf2replay` files in `replays/`.

use sf2_viewer::{
    check_manifest_coverage, compute_web_hash, extract_string_field, extract_top_level_field,
    format_loaded_response, json_quote, parse_replay, percent_decode, safe_join, LoadedReplay,
};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

struct ServerState {
    web_dir: PathBuf,
    textures_dir: PathBuf,
    replays_dir: PathBuf,
    boot_id: String,
    active_replay: RwLock<Option<LoadedReplay>>,
}

struct HttpRequest {
    method: String,
    path: String,
    query: String,
    body: Vec<u8>,
}

fn parse_args() -> (u16, PathBuf) {
    let mut port: u16 = 8080;
    let mut root: Option<PathBuf> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" | "-p" => {
                if let Some(val) = args.next() {
                    port = val.parse().expect("invalid --port value");
                }
            }
            "--root" | "-r" => {
                if let Some(val) = args.next() {
                    root = Some(PathBuf::from(val));
                }
            }
            "--help" | "-h" => {
                println!("Usage: sf2-viewer [--port <port>] [--root <project_root>]");
                std::process::exit(0);
            }
            other => {
                eprintln!("[sf2-viewer] ignoring unknown argument: {other}");
            }
        }
    }
    let resolved_root = root.unwrap_or_else(|| {
        let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        if cwd.join("web").is_dir() {
            cwd
        } else if let Ok(exe) = env::current_exe() {
            // Walk upward from target/release/sf2-viewer(.exe) to find project root containing web/
            for anc in exe.ancestors() {
                if anc.join("web").is_dir() {
                    return anc.to_path_buf();
                }
            }
            cwd
        } else {
            cwd
        }
    });
    (port, resolved_root)
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = request_line.trim_end().split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(None);
    }
    let method = parts[0].to_string();
    let raw_target = parts[1];
    let (raw_path, raw_query) = match raw_target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_target, ""),
    };
    let path = percent_decode(raw_path);
    let query = raw_query.to_string();

    let mut content_length: usize = 0;
    let mut expect_continue = false;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line)?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let k_lower = k.trim().to_ascii_lowercase();
            let v_trim = v.trim();
            if k_lower == "content-length" {
                content_length = v_trim.parse().unwrap_or(0);
            } else if k_lower == "expect" && v_trim.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        }
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    // Cap body at 64 MiB for local replay uploads
    let mut body = vec![0u8; content_length.min(64 * 1024 * 1024)];
    if !body.is_empty() {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        body,
    }))
}

fn send_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    cache_control: &str,
    body: &[u8],
) {
    let header = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: {cache_control}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn send_json(stream: &mut TcpStream, status: &str, body: &str) {
    send_response(
        stream,
        status,
        "application/json; charset=utf-8",
        "no-cache",
        body.as_bytes(),
    );
}

fn send_error(stream: &mut TcpStream, status: &str, msg: &str) {
    let body = format!("{{\"error\":{}}}", json_quote(msg));
    send_json(stream, status, &body);
}

fn mime_type_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" | "htm" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" | "sf2replay" => "application/json; charset=utf-8",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        _ => "application/octet-stream",
    }
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(percent_decode(v));
            }
        }
    }
    None
}

fn list_replays_json(replays_dir: &Path) -> String {
    let mut items: Vec<(u64, String)> = Vec::new();
    if let Ok(rd) = fs::read_dir(replays_dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if ext != "sf2replay" && ext != "json" {
                continue;
            }
            let filename = entry.file_name().to_string_lossy().into_owned();
            let md = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let size = md.len();
            let mtime = md
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            // Read first 8 KiB (enough for `meta` at start of file; fallback to full read if needed)
            let meta_json = fs::read_to_string(&path)
                .ok()
                .and_then(|txt| extract_top_level_field(&txt, "meta").map(|s| s.to_string()))
                .unwrap_or_else(|| "{}".to_string());

            let item = format!(
                "{{\"id\":{},\"filename\":{},\"size_bytes\":{},\"mtime_secs\":{},\"meta\":{}}}",
                json_quote(&filename),
                json_quote(&filename),
                size,
                mtime,
                meta_json
            );
            items.push((mtime, item));
        }
    }
    // Sort newest first, then lexicographically
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let joined: Vec<String> = items.into_iter().map(|(_, s)| s).collect();
    format!("[{}]", joined.join(","))
}

fn load_replay_by_id(state: &ServerState, id: &str) -> Result<String, (String, String)> {
    let path = safe_join(&state.replays_dir, id)
        .ok_or_else(|| ("400 Bad Request".to_string(), "invalid replay id".to_string()))?;
    if !path.is_file() {
        return Err((
            "404 Not Found".to_string(),
            format!("replay not found: {id}"),
        ));
    }
    let content = fs::read_to_string(&path).map_err(|e| {
        (
            "500 Internal Server Error".to_string(),
            format!("failed reading replay {id}: {e}"),
        )
    })?;
    let parsed = parse_replay(id.to_string(), &content)
        .map_err(|e| ("400 Bad Request".to_string(), format!("invalid replay: {e}")))?;
    let resp = format_loaded_response(&parsed);
    if let Ok(mut guard) = state.active_replay.write() {
        *guard = Some(parsed);
    }
    Ok(resp)
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    let req = match read_http_request(&mut stream) {
        Ok(Some(r)) => r,
        _ => return,
    };

    if req.method == "OPTIONS" {
        send_response(&mut stream, "204 No Content", "text/plain", "no-cache", b"");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/health") => {
            send_json(&mut stream, "200 OK", "{\"ok\":true}");
        }
        ("GET", "/api/version") => {
            let web_hash = compute_web_hash(&state.web_dir);
            let body = format!(
                "{{\"boot_id\":{},\"web_hash\":{}}}",
                json_quote(&state.boot_id),
                json_quote(&web_hash)
            );
            send_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/api/assets/manifest") => {
            let manifest_path = state.textures_dir.join("manifest.json");
            match fs::read(&manifest_path) {
                Ok(bytes) => send_response(
                    &mut stream,
                    "200 OK",
                    "application/json; charset=utf-8",
                    "no-cache",
                    &bytes,
                ),
                Err(_) => send_error(
                    &mut stream,
                    "404 Not Found",
                    "manifest.json not found — run scripts/extract_textures.py",
                ),
            }
        }
        ("GET", "/api/replays") => {
            let body = list_replays_json(&state.replays_dir);
            send_json(&mut stream, "200 OK", &body);
        }
        ("POST", "/api/replays/load") => {
            let body_str = String::from_utf8_lossy(&req.body);
            let Some(id) = extract_string_field(&body_str, "id") else {
                send_error(&mut stream, "400 Bad Request", "missing 'id' field");
                return;
            };
            match load_replay_by_id(&state, &id) {
                Ok(resp) => send_json(&mut stream, "200 OK", &resp),
                Err((status, msg)) => send_error(&mut stream, &status, &msg),
            }
        }
        ("POST", "/api/replays/upload") => {
            let body_str = String::from_utf8_lossy(&req.body);
            let upload_id = query_param(&req.query, "name")
                .unwrap_or_else(|| "uploaded.sf2replay".to_string());
            match parse_replay(upload_id, &body_str) {
                Ok(parsed) => {
                    let resp = format_loaded_response(&parsed);
                    if let Ok(mut guard) = state.active_replay.write() {
                        *guard = Some(parsed);
                    }
                    send_json(&mut stream, "200 OK", &resp);
                }
                Err(e) => send_error(
                    &mut stream,
                    "400 Bad Request",
                    &format!("invalid uploaded replay: {e}"),
                ),
            }
        }
        ("GET", "/api/frame") => {
            let tick: usize = query_param(&req.query, "tick")
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            if let Ok(guard) = state.active_replay.read() {
                if let Some(ref replay) = *guard {
                    let idx = tick.min(replay.frames.len().saturating_sub(1));
                    send_json(&mut stream, "200 OK", &replay.frames[idx]);
                    return;
                }
            }
            send_error(&mut stream, "404 Not Found", "no replay loaded");
        }
        ("GET", p) if p.starts_with("/assets/") => {
            let rel = &p["/assets/".len()..];
            match safe_join(&state.textures_dir, rel) {
                Some(full) if full.is_file() => match fs::read(&full) {
                    Ok(bytes) => send_response(
                        &mut stream,
                        "200 OK",
                        mime_type_for(&full),
                        "public, max-age=300",
                        &bytes,
                    ),
                    Err(e) => send_error(
                        &mut stream,
                        "500 Internal Server Error",
                        &format!("failed to read asset: {e}"),
                    ),
                },
                _ => send_error(
                    &mut stream,
                    "404 Not Found",
                    &format!("asset not found: {rel}"),
                ),
            }
        }
        ("GET", p) => {
            let rel = if p == "/" {
                "index.html"
            } else {
                p.trim_start_matches('/')
            };
            match safe_join(&state.web_dir, rel) {
                Some(full) if full.is_file() => match fs::read(&full) {
                    Ok(bytes) => send_response(
                        &mut stream,
                        "200 OK",
                        mime_type_for(&full),
                        "no-cache",
                        &bytes,
                    ),
                    Err(e) => send_error(
                        &mut stream,
                        "500 Internal Server Error",
                        &format!("failed to read static file: {e}"),
                    ),
                },
                _ => send_error(&mut stream, "404 Not Found", &format!("not found: {p}")),
            }
        }
        _ => send_error(&mut stream, "405 Method Not Allowed", "method not allowed"),
    }
}

fn main() {
    let (port, root) = parse_args();
    let web_dir = root.join("web");
    let textures_dir = root.join(".game_data").join("Textures");
    let replays_dir = root.join("replays");
    let _ = fs::create_dir_all(&replays_dir);

    let boot_id = format!(
        "{:x}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );

    let (present, total, missing) = check_manifest_coverage(&textures_dir);
    let pct = if total > 0 {
        100.0 * (present as f64) / (total as f64)
    } else {
        0.0
    };
    eprintln!(
        "[sf2-viewer] root={} | textures={}/{} ({:.1}%)",
        root.display(),
        present,
        total,
        pct
    );
    if !missing.is_empty() {
        eprintln!(
            "[sf2-viewer] WARNING: missing {} texture(s): {:?}",
            missing.len(),
            missing
        );
    }

    let state = Arc::new(ServerState {
        web_dir,
        textures_dir,
        replays_dir,
        boot_id,
        active_replay: RwLock::new(None),
    });

    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("[sf2-viewer] failed to bind {addr}: {e}");
        std::process::exit(1);
    });
    eprintln!("[sf2-viewer] listening on http://{addr}");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&state);
                thread::spawn(move || handle_client(stream, st));
            }
            Err(e) => {
                eprintln!("[sf2-viewer] accept error: {e}");
            }
        }
    }
}
