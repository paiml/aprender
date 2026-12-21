//! Loopback-only HTTP + SSE server for `apr profile --web` (`APR-PROFILE-WASM-MVU-001`).
use crate::error::CliError;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream};
use std::{path::Path, sync::mpsc::Sender, time::Duration};
const COOP: &str =
    "Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\n";
const NC: &str = "Cache-Control: no-cache\r\n";
const HTML: &str = "text/html; charset=utf-8";
const TXT: &str = "text/plain; charset=utf-8";
pub(crate) const IO_TIMEOUT: Duration = Duration::from_secs(2);
pub(crate) const MAX_REQ_BYTES: u64 = 4096;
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
        p: &Path,
        no_gpu: bool,
        cmp: bool,
        mut hs: Vec<WebHotspot>,
    ) -> Result<Self, CliError> {
        if !p.exists() {
            return Err(CliError::FileNotFound(p.to_path_buf()));
        }
        hs.sort_by(|a, b| {
            b.delta_ms
                .total_cmp(&a.delta_ms)
                .then_with(|| b.time_ms.total_cmp(&a.time_ms))
        });
        let backend = ["webgpu", "cpu"][usize::from(no_gpu)].to_string();
        Ok(Self {
            model: p.display().to_string(),
            backend,
            compare_llamacpp: cmp,
            hotspots: hs,
            ..Self::default()
        })
    }
}
pub(crate) fn bind_loopback(port: u16) -> Result<TcpListener, CliError> {
    TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).map_err(|e| web_err("bind", e))
}
pub(crate) fn run_web(f: &Path, ng: bool, port: u16, cmp: bool) -> Result<(), CliError> {
    run_web_with_sink(f, ng, port, cmp, &mut std::io::stderr(), None).map(|_| ())
}
pub(crate) fn run_web_with_sink(
    f: &Path,
    ng: bool,
    port: u16,
    cmp: bool,
    out: &mut dyn Write,
    limit: Option<(usize, Sender<u16>)>,
) -> Result<usize, CliError> {
    let snap = ProfileWebSnapshot::from_model_path(f, ng, cmp, Vec::new())?;
    let l = bind_loopback(port)?;
    let b = l.local_addr().map_err(|e| web_err("addr", e))?.port();
    let t = &snap.backend;
    let m =
        format!("apr profile --web listening on http://127.0.0.1:{b} (tier={t} compare={cmp})\n");
    out.write_all(m.as_bytes())
        .map_err(|e| web_err("banner", e))?;
    let max = match limit {
        Some((n, tx)) => Some(tx.send(b).map(|()| n).map_err(|e| web_err("ready", e))?),
        None => None,
    };
    serve_on_listener(&l, &snap, max, IO_TIMEOUT, &mut |e| eprintln!("{e}"))
}
fn handle_conn(mut s: TcpStream, snap: &ProfileWebSnapshot, t: Duration) -> Result<(), String> {
    let r = s.set_read_timeout(Some(t));
    r.and_then(|()| s.set_write_timeout(Some(t)))
        .map_err(|e| format!("timeout error: {e}"))?;
    let c = s.try_clone().map_err(|e| format!("clone error: {e}"))?;
    let mut line = String::new();
    let mut br = BufReader::new(c.take(MAX_REQ_BYTES));
    br.read_line(&mut line)
        .map_err(|e| format!("read error: {e}"))?;
    let out = route_request(line.trim(), snap).map_err(|e| format!("route error: {e}"))?;
    s.write_all(out.as_bytes())
        .map_err(|e| format!("write error: {e}"))
}
pub(crate) fn serve_on_listener(
    l: &TcpListener,
    snap: &ProfileWebSnapshot,
    max: Option<usize>,
    t: Duration,
    log: &mut dyn FnMut(&str),
) -> Result<usize, CliError> {
    let mut n = 0usize;
    for conn in l.incoming() {
        match conn {
            Ok(s) => handle_conn(s, snap, t).unwrap_or_else(|e| log(&e)),
            Err(e) => {
                log(&format!("accept error: {e}"));
                continue;
            }
        }
        n += 1;
        if max.is_some_and(|m| n >= m) {
            break;
        }
    }
    Ok(n)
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
    let cmp = ["mode: single", "compare: llamacpp"][usize::from(s.compare_llamacpp)];
    let (b, m, n) = (esc(&s.backend), esc(&s.model), s.hotspots.len());
    format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile --web</title><style>body{{margin:0;padding:12px 16px;background:#0b1020;color:#e5eefc;font:13px ui-monospace,monospace}}.bar{{display:flex;gap:12px;padding-left:12px}}</style></head><body><header class=\"bar\"><span>apr profile --web</span><span>tier: {b}</span><span>{cmp}</span><span>apr_tps: {:.1}</span><a href=\"/api/export.json\">Export JSON Log</a><a href=\"/static-report\">Static Report</a></header><main><section id=\"stage\" data-stream=\"/api/trace/stream\">Model: {m}</section><aside>p50: {:.2} ms | p99: {:.2} ms | hotspots: {n}</aside></main></body></html>", s.apr_tps, s.p50_ms, s.p99_ms)
}
fn render_report(s: &ProfileWebSnapshot) -> String {
    let mut rows = String::new();
    for h in &s.hotspots {
        let (n, t, p, d) = (esc(&h.name), h.time_ms, h.percent, h.delta_ms);
        rows.push_str(&format!(
            "<tr><td>{n}</td><td>{t:.2}</td><td>{p:.1}%</td><td>{d:+.2}</td></tr>"
        ));
    }
    format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile static report</title></head><body><h1>{}</h1><table><tbody>{rows}</tbody></table></body></html>", esc(&s.model))
}
pub(crate) fn route_request(req: &str, s: &ProfileWebSnapshot) -> Result<String, CliError> {
    let mut parts = req.split_whitespace();
    if parts.next().unwrap_or("") != "GET" {
        let st = "405 Method Not Allowed";
        return Ok(resp(st, TXT, "", "Method Not Allowed\n"));
    }
    let j = || serde_json::to_string(s).map_err(|e| web_err("serialize", e));
    let ok = |ct, ex, b: &str| Ok(resp("200 OK", ct, ex, b));
    match parts.next().unwrap_or("").split('?').next().unwrap_or("") {
        "/" => ok(HTML, COOP, &render_cockpit(s)),
        "/api/trace/stream" => {
            let sse = format!("event: trace\ndata: {}\n\n", j()?);
            ok("text/event-stream", NC, &sse)
        }
        "/api/trace/snapshot" | "/api/export.json" => ok("application/json", NC, &j()?),
        "/static-report" => ok(HTML, "", &render_report(s)),
        _ => Ok(resp("404 Not Found", TXT, "", "Not Found\n")),
    }
}
#[cfg(test)]
#[path = "profile_web_tests.rs"]
mod tests;
