//! Loopback-only HTTP + SSE tracing server for `apr profile --web` (`APR-PROFILE-WASM-MVU-001`).

use crate::error::CliError;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener};
use std::path::Path;

const COOP: &str =
    "Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\n";
const NC: &str = "Cache-Control: no-cache\r\n";
const HTML: &str = "text/html; charset=utf-8";
const TXT: &str = "text/plain; charset=utf-8";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct WebHotspot {
    pub(crate) name: String,
    pub(crate) time_ms: f64,
    pub(crate) percent: f64,
    pub(crate) delta_ms: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProfileWebSnapshot {
    pub(crate) model: String,
    pub(crate) backend: String,
    pub(crate) apr_tps: f64,
    pub(crate) llama_tps: Option<f64>,
    pub(crate) p50_ms: f64,
    pub(crate) p99_ms: f64,
    pub(crate) compare_llamacpp: bool,
    pub(crate) hotspots: Vec<WebHotspot>,
}

fn web_err(ctx: &str, e: impl std::fmt::Display) -> CliError {
    CliError::ValidationFailed(format!("{ctx}: {e}"))
}

impl ProfileWebSnapshot {
    pub(crate) fn from_model_path(
        path: &Path,
        backend: &str,
        compare_llamacpp: bool,
        mut hotspots: Vec<WebHotspot>,
    ) -> Result<Self, CliError> {
        if !path.exists() {
            return Err(CliError::FileNotFound(path.to_path_buf()));
        }
        hotspots.sort_by(|a, b| {
            b.delta_ms
                .total_cmp(&a.delta_ms)
                .then_with(|| b.time_ms.total_cmp(&a.time_ms))
        });
        Ok(Self {
            model: path.display().to_string(),
            backend: backend.to_string(),
            compare_llamacpp,
            hotspots,
            ..Self::default()
        })
    }
}

pub(crate) fn run_web(
    file: &Path,
    no_gpu: bool,
    port: u16,
    compare_llamacpp: bool,
) -> Result<(), CliError> {
    let backend = if no_gpu { "cpu" } else { "webgpu" };
    let snap = ProfileWebSnapshot::from_model_path(file, backend, compare_llamacpp, Vec::new())?;
    let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port))
        .map_err(|e| web_err("bind", e))?;
    let bound = listener
        .local_addr()
        .map_err(|e| web_err("addr", e))?
        .port();
    eprintln!("apr profile --web listening on http://127.0.0.1:{bound}");
    serve_on_listener(&listener, &snap, None)?;
    Ok(())
}

pub(crate) fn serve_on_listener(
    listener: &TcpListener,
    snap: &ProfileWebSnapshot,
    max_requests: Option<usize>,
) -> Result<usize, CliError> {
    let mut handled = 0usize;
    for stream in listener.incoming() {
        let mut s = stream.map_err(|e| web_err("accept", e))?;
        let mut line = String::new();
        BufReader::new(s.try_clone().map_err(|e| web_err("clone", e))?)
            .read_line(&mut line)
            .map_err(|e| web_err("read", e))?;
        s.write_all(route_request(line.trim(), snap)?.as_bytes())
            .map_err(|e| web_err("write", e))?;
        handled += 1;
        if max_requests.is_some_and(|n| handled >= n) {
            break;
        }
    }
    Ok(handled)
}

fn esc(v: &str) -> String {
    v.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn resp(st: &str, ct: &str, ex: &str, body: &str) -> String {
    format!("HTTP/1.1 {st}\r\nContent-Type: {ct}\r\n{ex}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
}

fn render_cockpit(s: &ProfileWebSnapshot) -> String {
    let cmp = if s.compare_llamacpp {
        "compare: llamacpp"
    } else {
        "mode: single"
    };
    let b = esc(&s.backend);
    let m = esc(&s.model);
    let n = s.hotspots.len();
    format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile --web</title><style>body{{margin:0;padding:12px 16px;background:#0b1020;color:#e5eefc;font:13px ui-monospace,monospace}}.bar{{display:flex;gap:12px;padding-left:12px}}</style></head><body><header class=\"bar\"><span>apr profile --web</span><span>tier: {b}</span><span>{cmp}</span><span>apr_tps: {:.1}</span><a href=\"/api/export.json\">Export JSON Log</a><a href=\"/static-report\">Static Report</a></header><main><section id=\"stage\" data-stream=\"/api/trace/stream\">Model: {m}</section><aside>p50: {:.2} ms | p99: {:.2} ms | hotspots: {n}</aside></main></body></html>", s.apr_tps, s.p50_ms, s.p99_ms)
}

fn render_report(s: &ProfileWebSnapshot) -> String {
    let mut rows = String::new();
    for h in &s.hotspots {
        let n = esc(&h.name);
        rows.push_str(&format!(
            "<tr><td>{n}</td><td>{:.2}</td><td>{:.1}%</td><td>{:+.2}</td></tr>",
            h.time_ms, h.percent, h.delta_ms
        ));
    }
    let m = esc(&s.model);
    format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile static report</title></head><body><h1>{m}</h1><table><tbody>{rows}</tbody></table></body></html>")
}

pub(crate) fn route_request(req: &str, s: &ProfileWebSnapshot) -> Result<String, CliError> {
    let mut parts = req.split_whitespace();
    if parts.next().unwrap_or("") != "GET" {
        return Ok(resp(
            "405 Method Not Allowed",
            TXT,
            "",
            "Method Not Allowed\n",
        ));
    }
    match parts.next().unwrap_or("").split('?').next().unwrap_or("") {
        "/" => Ok(resp("200 OK", HTML, COOP, &render_cockpit(s))),
        "/api/trace/stream" => {
            let j = serde_json::to_string(s).map_err(|e| web_err("serialize", e))?;
            let body = format!("event: trace\ndata: {j}\n\n");
            Ok(resp("200 OK", "text/event-stream", NC, &body))
        }
        "/api/trace/snapshot" | "/api/export.json" => {
            let j = serde_json::to_string(s).map_err(|e| web_err("serialize", e))?;
            Ok(resp("200 OK", "application/json", NC, &j))
        }
        "/static-report" => Ok(resp("200 OK", HTML, "", &render_report(s))),
        _ => Ok(resp("404 Not Found", TXT, "", "Not Found\n")),
    }
}

#[cfg(test)]
#[path = "profile_web_tests.rs"]
mod tests;
