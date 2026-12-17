//! Full-stack HTTP/HTTPS/MCP -> kernel request trace correlation & `cbtop` ring buffer.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

pub const DEFAULT_TRACE_RING_CAPACITY: usize = 256;
static ID_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    let n = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    n.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1)
}

fn clean_ms(v: f64) -> f64 {
    (v.is_finite() && v >= 0.0).then_some(v).unwrap_or(0.0)
}

/// Validate W3C Trace Context v00 `traceparent`, refusing CRLF, bad version/len, or all-zero IDs.
pub fn parse_traceparent(hdr: &str) -> Option<(String, String)> {
    let hex =
        |s: &str, n| s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    let p: Vec<&str> = hdr.trim().split('-').collect();
    if hdr.bytes().any(|b| matches!(b, b'\r' | b'\n')) || p.len() != 4 || p[0] != "00" {
        return None;
    }
    let ok = hex(p[1], 32) && hex(p[2], 16) && hex(p[3], 2);
    let nz = p[1].bytes().any(|b| b != b'0') && p[2].bytes().any(|b| b != b'0');
    (ok && nz).then(|| (p[1].into(), p[2].into()))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TraceSurface {
    #[default]
    Http,
    Https,
    Mcp,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestTraceContext {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub request_id: String,
    pub surface: TraceSurface,
    pub route: String,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub brick_timings: Vec<(String, f64)>,
}

impl RequestTraceContext {
    pub fn from_headers(tp: Option<&str>, rid: Option<&str>, s: TraceSurface, route: &str) -> Self {
        let (tid, pid) = tp.and_then(parse_traceparent).map_or_else(
            || (format!("{:016x}{:016x}", next_id(), next_id()), None),
            |(t, p)| (t, Some(p)),
        );
        let ok = |c: &char| c.is_ascii_graphic() && !matches!(c, ';' | ',' | '"' | '\\');
        let r: String = rid
            .unwrap_or_default()
            .chars()
            .filter(ok)
            .take(128)
            .collect();
        let req_id = if r.is_empty() { tid.clone() } else { r };
        Self {
            trace_id: tid,
            span_id: format!("{:016x}", next_id()),
            parent_span_id: pid,
            request_id: req_id,
            surface: s,
            route: route.into(),
            ..Self::default()
        }
    }

    pub fn to_server_timing_header(&self) -> String {
        let (ttft, tot) = (clean_ms(self.ttft_ms), clean_ms(self.total_ms));
        let mut s = format!("ttft;dur={ttft:.3}, total;dur={tot:.3}");
        let ok = |c: &char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
        for (n, ms) in &self.brick_timings {
            let t: String = n.chars().filter(ok).collect();
            let k = if t.is_empty() { "unknown" } else { &t };
            s.push_str(&format!(", brick.{k};dur={:.3}", clean_ms(*ms)));
        }
        s
    }

    pub fn to_chrome_trace_event_json(&self) -> serde_json::Value {
        let dur = (clean_ms(self.total_ms) * 1000.0).round() as u64;
        serde_json::json!({
            "name": self.route, "cat": "apr.request", "ph": "X", "ts": 0, "dur": dur, "pid": 1, "tid": 1,
            "args": { "trace_id": self.trace_id, "span_id": self.span_id, "parent_span_id": self.parent_span_id, "request_id": self.request_id, "surface": self.surface, "ttft_ms": self.ttft_ms, "total_ms": self.total_ms, "brick_timings": self.brick_timings }
        })
    }
}

#[derive(Debug)]
pub struct RequestTraceRing {
    pub capacity: usize,
    inner: Mutex<(VecDeque<RequestTraceContext>, u64)>,
}

impl RequestTraceRing {
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        let inner = Mutex::new((VecDeque::with_capacity(capacity), 0));
        Self { capacity, inner }
    }
    fn lock(&self) -> MutexGuard<'_, (VecDeque<RequestTraceContext>, u64)> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn push(&self, ctx: RequestTraceContext) {
        let mut g = self.lock();
        if g.0.len() >= self.capacity {
            g.0.pop_front();
            g.1 = g.1.saturating_add(1);
        }
        g.0.push_back(ctx);
    }
    pub fn snapshot(&self) -> Vec<RequestTraceContext> {
        self.lock().0.iter().cloned().collect()
    }
    pub fn len(&self) -> usize {
        self.lock().0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn dropped_count(&self) -> u64 {
        self.lock().1
    }
    pub fn clear(&self) {
        let mut g = self.lock();
        g.0.clear();
        g.1 = 0;
    }
}

#[cfg(feature = "inference")]
async fn trace_mw(
    axum::extract::State(ring): axum::extract::State<std::sync::Arc<RequestTraceRing>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::http::header::{HeaderName, HeaderValue};
    let mut ctx = {
        let h = |k| req.headers().get(k).and_then(|v| v.to_str().ok());
        let (tp, rid) = (h("traceparent"), h("x-request-id"));
        RequestTraceContext::from_headers(tp, rid, TraceSurface::Http, req.uri().path())
    };
    let t0 = std::time::Instant::now();
    let mut resp = next.run(req).await;
    ctx.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tp = format!("00-{}-{}-01", ctx.trace_id, ctx.span_id);
    let st = ctx.to_server_timing_header();
    let hdrs = resp.headers_mut();
    for (k, v) in [
        ("x-request-id", ctx.request_id.as_str()),
        ("traceparent", &tp),
        ("server-timing", &st),
    ] {
        if let Ok(hv) = HeaderValue::from_str(v) {
            hdrs.insert(HeaderName::from_static(k), hv);
        }
    }
    ring.push(ctx);
    resp
}

#[cfg(feature = "inference")]
pub fn trace_correlation_layer(
    ring: std::sync::Arc<RequestTraceRing>,
    router: axum::Router,
) -> axum::Router {
    router.layer(axum::middleware::from_fn_with_state(ring, trace_mw))
}

#[cfg(test)]
#[path = "request_trace_tests.rs"]
mod tests;
