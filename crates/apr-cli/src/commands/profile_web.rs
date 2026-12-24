//! Loopback-only `axum` HTTP + SSE server for `apr profile --web` (`APR-PROFILE-WASM-MVU-001`).
use crate::error::CliError;
use serde::{Deserialize, Serialize};
use std::io::{stderr, ErrorKind, Read, Write};
use std::{future::*, net::*, path::Path, sync::Arc};
type IoRes = std::io::Result<()>;
type Out<'a> = &'a mut (dyn Write + Send);
type CliRes<T> = Result<T, CliError>;
type AddrRes = CliRes<SocketAddr>;
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct WebHotspot {
    pub(crate) name: String,
    pub(crate) bytes: u64,
    pub(crate) percent: f64,
}
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProfileWebSnapshot {
    pub(crate) model: String,
    pub(crate) backend: String,
    pub(crate) compare_llamacpp: bool,
    pub(crate) model_bytes: u64,
    pub(crate) hotspots: Vec<WebHotspot>,
}
pub(crate) fn sort_hotspots(hs: &mut [WebHotspot]) {
    hs.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
}
#[cfg(any(target_os = "linux", test))]
fn has_numbered_prefix(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix)
        .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
}
#[cfg(any(target_os = "linux", test))]
fn has_openable_device(dir: &Path, prefix: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        e.file_name()
            .to_str()
            .is_some_and(|n| has_numbered_prefix(n, prefix))
            && std::fs::File::open(e.path()).is_ok()
    })
}
#[cfg(any(target_os = "linux", test))]
pub(crate) fn probe_gpu_in_dev(dev_root: &Path) -> bool {
    has_openable_device(dev_root, "nvidia") || has_openable_device(&dev_root.join("dri"), "renderD")
}
pub(crate) fn host_has_gpu_adapter() -> bool {
    #[cfg(target_os = "linux")]
    {
        probe_gpu_in_dev(Path::new("/dev"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        crate::commands::profile::query_nvidia_smi_gpu_name().is_some()
    }
}
pub(crate) fn select_web_backend(no_gpu: bool, has_gpu_adapter: bool) -> &'static str {
    if !no_gpu && has_gpu_adapter {
        "webgpu"
    } else {
        "cpu"
    }
}
impl ProfileWebSnapshot {
    pub(crate) fn from_model_path(p: &Path, no_gpu: bool, cmp: bool) -> CliRes<Self> {
        Self::from_model_path_with_gpu(p, no_gpu, cmp, host_has_gpu_adapter())
    }
    pub(crate) fn from_model_path_with_gpu(
        p: &Path,
        no_gpu: bool,
        cmp: bool,
        has_gpu_adapter: bool,
    ) -> CliRes<Self> {
        let meta = std::fs::metadata(p).map_err(|e| match e.kind() {
            ErrorKind::NotFound => CliError::FileNotFound(p.to_path_buf()),
            _ => CliError::Io(e),
        })?;
        if !meta.is_file() {
            let msg = format!("{} is not a regular file", p.display());
            return Err(CliError::ValidationFailed(msg));
        }
        let (bytes, d) = (meta.len(), meta.len().max(1) as f64);
        let n = (std::fs::File::open(p)?.read(&mut [0u8; 4096])? as u64).min(bytes);
        let rem = bytes.saturating_sub(n);
        let mk = |k: &str, b| WebHotspot {
            name: k.into(),
            bytes: b,
            percent: b as f64 / d * 100.0,
        };
        let mut hotspots = vec![mk("header_read", n), mk("body_remaining", rem)];
        sort_hotspots(&mut hotspots);
        Ok(Self {
            model: p.display().to_string(),
            backend: select_web_backend(no_gpu, has_gpu_adapter).to_string(),
            compare_llamacpp: cmp,
            model_bytes: bytes,
            hotspots,
        })
    }
}
fn esc(v: &str) -> String {
    let v = v.replace('&', "&amp;").replace('<', "&lt;");
    v.replace('>', "&gt;").replace('"', "&quot;")
}
pub(crate) fn build_router(snap: ProfileWebSnapshot) -> axum::Router {
    use axum::{extract::State, routing::get, Router};
    type S = State<Arc<ProfileWebSnapshot>>;
    type H = (&'static str, &'static str);
    const HTML: H = ("content-type", "text/html; charset=utf-8");
    const NC: H = ("cache-control", "no-cache");
    const COOP: H = ("cross-origin-opener-policy", "same-origin");
    const COEP: H = ("cross-origin-embedder-policy", "require-corp");
    async fn root(State(s): S) -> ([H; 3], String) {
        let cmp = ["mode: single", "compare: llamacpp"][usize::from(s.compare_llamacpp)];
        let (b, m, n) = (esc(&s.backend), esc(&s.model), s.hotspots.len());
        let body = format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile --web</title><style>body{{margin:0;padding:12px 16px;background:#0b1020;color:#e5eefc;font:13px ui-monospace,monospace}}.bar{{display:flex;gap:12px;padding-left:12px}}</style></head><body><header class=\"bar\"><span>apr profile --web</span><span>tier: {b}</span><span>{cmp}</span><span>bytes: {}</span><a href=\"/api/export.json\">Export JSON Log</a><a href=\"/static-report\">Static Report</a></header><main><section id=\"stage\" data-stream=\"/api/trace/stream\">Model: {m}</section><aside>hotspots: {n}</aside></main></body></html>", s.model_bytes);
        ([HTML, COOP, COEP], body)
    }
    async fn stream(State(s): S) -> ([H; 2], String) {
        let j = serde_json::to_string(s.as_ref()).expect("json");
        let h = [("content-type", "text/event-stream"), NC];
        (h, format!("event: trace\ndata: {j}\n\n"))
    }
    async fn json(State(s): S) -> ([H; 2], String) {
        let j = serde_json::to_string(s.as_ref()).expect("json");
        ([("content-type", "application/json"), NC], j)
    }
    async fn report(State(s): S) -> ([H; 1], String) {
        let mut rows = String::new();
        for h in &s.hotspots {
            let (n, b, p) = (esc(&h.name), h.bytes, h.percent);
            let tr = format!("<tr><td>{n}</td><td>{b}</td><td>{p:.1}%</td></tr>");
            rows.push_str(&tr);
        }
        let body = format!("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>apr profile static report</title></head><body><h1>{}</h1><table><tbody>{rows}</tbody></table></body></html>", esc(&s.model));
        ([HTML], body)
    }
    Router::new()
        .route("/", get(root))
        .route("/api/trace/stream", get(stream))
        .route("/api/trace/snapshot", get(json))
        .route("/api/export.json", get(json))
        .route("/static-report", get(report))
        .with_state(Arc::new(snap))
}
pub(crate) async fn drive_serve(f: impl Future<Output = IoRes>, b: SocketAddr) -> AddrRes {
    f.await?;
    Ok(b)
}
pub(crate) async fn serve_with_shutdown(
    snap: ProfileWebSnapshot,
    port: u16,
    out: Out<'_>,
    sh: impl Future<Output = ()> + Send + 'static,
) -> CliRes<SocketAddr> {
    let addr = SocketAddrV4::new(Ipv4Addr::LOCALHOST, port);
    let (t, c) = (&snap.backend, snap.compare_llamacpp);
    let err = |e| CliError::ValidationFailed(format!("bind {addr} (tier={t} compare={c}): {e}"));
    let l = tokio::net::TcpListener::bind(addr).await.map_err(err)?;
    let bound = l.local_addr()?;
    let m = format!("apr profile --web listening on http://{bound} (tier={t} compare={c})\n");
    out.write_all(m.as_bytes())?;
    let s = axum::serve(l, build_router(snap)).with_graceful_shutdown(sh);
    drive_serve(s.into_future(), bound).await
}
pub(crate) fn run_web_with(
    f: &Path,
    ng: bool,
    port: u16,
    cmp: bool,
    out: Out<'_>,
    sig: impl Future<Output = IoRes> + Send + 'static,
) -> CliRes<()> {
    let snap = ProfileWebSnapshot::from_model_path(f, ng, cmp)?;
    let (tx, mut rx) = tokio::sync::oneshot::channel();
    let shut = async move { _ = sig.await.map_err(|e| tx.send(e)) };
    tokio::runtime::Runtime::new()?.block_on(serve_with_shutdown(snap, port, out, shut))?;
    rx.try_recv().map_or(Ok(()), |e| Err(CliError::Io(e)))
}
pub(crate) fn run_web(f: &Path, ng: bool, port: u16, cmp: bool) -> CliRes<()> {
    run_web_with(f, ng, port, cmp, &mut stderr(), tokio::signal::ctrl_c())
}
#[cfg(test)]
#[path = "profile_web_tests.rs"]
mod tests;
