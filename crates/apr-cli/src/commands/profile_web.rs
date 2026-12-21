//! Loopback-only `axum` HTTP + SSE server for `apr profile --web` (`APR-PROFILE-WASM-MVU-001`).
use crate::error::CliError;
use serde::{Deserialize, Serialize};
use std::{io::Read, path::Path, time::Instant};
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct WebHotspot {
    pub(crate) name: String,
    pub(crate) time_ms: f64,
    pub(crate) percent: f64,
    pub(crate) bytes: u64,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProfileWebSnapshot {
    pub(crate) model: String,
    pub(crate) backend: String,
    pub(crate) compare_llamacpp: bool,
    pub(crate) model_bytes: u64,
    pub(crate) probe_ms: f64,
    pub(crate) hotspots: Vec<WebHotspot>,
}
pub(crate) fn missing_inference_err() -> Result<(), CliError> {
    let m = "feature: apr profile --web requires `inference`";
    Err(CliError::ValidationFailed(m.into()))
}
pub(crate) fn sort_hotspots(hs: &mut [WebHotspot]) {
    hs.sort_by(|a, b| b.time_ms.total_cmp(&a.time_ms).then(b.bytes.cmp(&a.bytes)));
}
impl ProfileWebSnapshot {
    pub(crate) fn from_probe(
        p: &Path,
        (no_gpu, cmp): (bool, bool),
        stat: (u64, f64),
        hdr: (u64, f64),
    ) -> Self {
        let (probe_ms, d) = (stat.1 + hdr.1, (stat.1 + hdr.1).max(1e-9));
        let mk = |n: &str, ms: f64, bytes: u64| WebHotspot {
            name: n.into(),
            time_ms: ms,
            percent: (ms / d) * 100.0,
            bytes,
        };
        let mut hotspots = vec![
            mk("file_metadata", stat.1, stat.0),
            mk("header_read", hdr.1, hdr.0),
        ];
        sort_hotspots(&mut hotspots);
        Self {
            model: p.display().to_string(),
            backend: ["webgpu", "cpu"][usize::from(no_gpu)].to_string(),
            compare_llamacpp: cmp,
            model_bytes: stat.0,
            probe_ms,
            hotspots,
        }
    }
    pub(crate) fn from_model_path(p: &Path, no_gpu: bool, cmp: bool) -> Result<Self, CliError> {
        if !p.exists() {
            return Err(CliError::FileNotFound(p.to_path_buf()));
        }
        let (t0, mut buf) = (Instant::now(), [0u8; 4096]);
        let bytes = std::fs::metadata(p)?.len();
        let (stat_ms, t1) = (t0.elapsed().as_secs_f64() * 1e3, Instant::now());
        let read_n = std::fs::File::open(p)?.read(&mut buf)? as u64;
        let hdr = (read_n, t1.elapsed().as_secs_f64() * 1e3);
        Ok(Self::from_probe(p, (no_gpu, cmp), (bytes, stat_ms), hdr))
    }
}
fn esc(v: &str) -> String {
    let v = v.replace('&', "&amp;").replace('<', "&lt;");
    v.replace('>', "&gt;").replace('"', "&quot;")
}
fn render_cockpit(s: &ProfileWebSnapshot) -> String {
    let cmp = ["mode: single", "compare: llamacpp"][usize::from(s.compare_llamacpp)];
    let (b, m, n) = (esc(&s.backend), esc(&s.model), s.hotspots.len());
    format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile --web</title><style>body{{margin:0;padding:12px 16px;background:#0b1020;color:#e5eefc;font:13px ui-monospace,monospace}}.bar{{display:flex;gap:12px;padding-left:12px}}</style></head><body><header class=\"bar\"><span>apr profile --web</span><span>tier: {b}</span><span>{cmp}</span><span>bytes: {}</span><a href=\"/api/export.json\">Export JSON Log</a><a href=\"/static-report\">Static Report</a></header><main><section id=\"stage\" data-stream=\"/api/trace/stream\">Model: {m}</section><aside>probe: {:.3} ms | hotspots: {n}</aside></main></body></html>", s.model_bytes, s.probe_ms)
}
fn render_report(s: &ProfileWebSnapshot) -> String {
    let mut rows = String::new();
    for h in &s.hotspots {
        let (n, t, p, b) = (esc(&h.name), h.time_ms, h.percent, h.bytes);
        rows.push_str(&format!(
            "<tr><td>{n}</td><td>{t:.3}</td><td>{p:.1}%</td><td>{b}</td></tr>"
        ));
    }
    format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile static report</title></head><body><h1>{}</h1><table><tbody>{rows}</tbody></table></body></html>", esc(&s.model))
}
#[cfg(feature = "inference")]
pub(crate) fn build_router(snap: ProfileWebSnapshot) -> axum::Router {
    use axum::{extract::State, routing::get, Router};
    type S = State<std::sync::Arc<ProfileWebSnapshot>>;
    type H = (&'static str, &'static str);
    const CT: &str = "content-type";
    const CC: &str = "cache-control";
    const HTML: &str = "text/html; charset=utf-8";
    const COOP: H = ("cross-origin-opener-policy", "same-origin");
    const COEP: H = ("cross-origin-embedder-policy", "require-corp");
    async fn root(State(s): S) -> ([H; 3], String) {
        ([(CT, HTML), COOP, COEP], render_cockpit(&s))
    }
    async fn stream(State(s): S) -> ([H; 2], String) {
        let j = serde_json::to_string(s.as_ref()).expect("json");
        let h = [(CT, "text/event-stream"), (CC, "no-cache")];
        (h, format!("event: trace\ndata: {j}\n\n"))
    }
    async fn json(State(s): S) -> ([H; 2], String) {
        let j = serde_json::to_string(s.as_ref()).expect("json");
        ([(CT, "application/json"), (CC, "no-cache")], j)
    }
    async fn report(State(s): S) -> ([H; 1], String) {
        ([(CT, HTML)], render_report(&s))
    }
    Router::new()
        .route("/", get(root))
        .route("/api/trace/stream", get(stream))
        .route("/api/trace/snapshot", get(json))
        .route("/api/export.json", get(json))
        .route("/static-report", get(report))
        .with_state(std::sync::Arc::new(snap))
}
#[cfg(feature = "inference")]
pub(crate) async fn serve_with_shutdown(
    snap: ProfileWebSnapshot,
    port: u16,
    out: &mut (dyn std::io::Write + Send),
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<std::net::SocketAddr, CliError> {
    let addr = std::net::SocketAddrV4::new(std::net::Ipv4Addr::LOCALHOST, port);
    let (t, c) = (&snap.backend, snap.compare_llamacpp);
    let l = tokio::net::TcpListener::bind(addr).await.map_err(|e| {
        CliError::ValidationFailed(format!("bind {addr} (tier={t} compare={c}): {e}"))
    })?;
    let bound = l.local_addr()?;
    let m = format!("apr profile --web listening on http://{bound} (tier={t} compare={c})\n");
    out.write_all(m.as_bytes())?;
    axum::serve(l, build_router(snap))
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(bound)
}
#[cfg(feature = "inference")]
pub(crate) async fn wait_signal_or_pend(
    sig: impl std::future::Future<Output = std::io::Result<()>>,
    out: &mut (dyn std::io::Write + Send),
) {
    if let Err(e) = sig.await {
        let m = format!("apr profile --web ctrl_c error: {e}; keeping server alive\n");
        let _ = out.write_all(m.as_bytes());
        std::future::pending::<()>().await;
    }
}
#[cfg(feature = "inference")]
pub(crate) fn run_web(f: &Path, ng: bool, port: u16, cmp: bool) -> Result<(), CliError> {
    let snap = ProfileWebSnapshot::from_model_path(f, ng, cmp)?;
    let mut b = tokio::runtime::Builder::new_current_thread();
    let rt = b.enable_all().build()?;
    let (mut err, mut s_err) = (std::io::stderr(), std::io::stderr());
    let shut = async move { wait_signal_or_pend(tokio::signal::ctrl_c(), &mut s_err).await };
    rt.block_on(serve_with_shutdown(snap, port, &mut err, shut))
        .map(|_| ())
}
#[cfg(not(feature = "inference"))]
pub(crate) fn run_web(f: &Path, ng: bool, _port: u16, cmp: bool) -> Result<(), CliError> {
    let _ = ProfileWebSnapshot::from_model_path(f, ng, cmp)?;
    missing_inference_err()
}
#[cfg(test)]
#[path = "profile_web_tests.rs"]
mod tests;
