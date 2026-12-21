//! Fixed-capacity 1,024-entry instrumentation ring buffer with zero-dep JSON export.

use alloc::collections::VecDeque;
use alloc::string::{String, ToString};
use core::fmt::Write;

/// Maximum entries retained in the instrumentation ring buffer.
pub const LOG_RING_CAPACITY: usize = 1024;

/// Single structured instrumentation log entry.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEvent {
    pub ts_ms: u64,
    pub level: &'static str,
    pub stage: &'static str,
    pub msg: String,
}

/// Fixed-capacity 1,024-entry instrumentation ring buffer with zero-dependency JSON export.
#[derive(Debug, Default)]
pub struct LogRing {
    entries: VecDeque<LogEvent>,
}

impl LogRing {
    /// Create a new empty [`LogRing`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: VecDeque::with_capacity(LOG_RING_CAPACITY),
        }
    }

    /// Append an event, evicting the oldest entry if at capacity.
    pub fn push(
        &mut self,
        ts_ms: u64,
        level: &'static str,
        stage: &'static str,
        msg: impl Into<String>,
    ) {
        if self.entries.len() >= LOG_RING_CAPACITY {
            self.entries.pop_front();
        }
        self.entries.push_back(LogEvent {
            ts_ms,
            level,
            stage,
            msg: msg.into(),
        });
    }

    /// Number of retained entries (`<= LOG_RING_CAPACITY`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the ring buffer has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Hand-rolled JSON array serializer (zero `serde_json` bloat in WASM).
    #[must_use]
    pub fn export_json(&self) -> String {
        let mut out = String::from("[");
        for (i, e) in self.entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"ts_ms\":");
            out.push_str(&e.ts_ms.to_string());
            out.push_str(",\"level\":\"");
            out.push_str(e.level);
            out.push_str("\",\"stage\":\"");
            out.push_str(e.stage);
            out.push_str("\",\"msg\":\"");
            escape_json_str(&e.msg, &mut out);
            out.push_str("\"}");
        }
        out.push(']');
        out
    }
}

const JSON_ESCAPES: &[(char, &str)] = &[
    ('"', "\\\""),
    ('\\', "\\\\"),
    ('\n', "\\n"),
    ('\r', "\\r"),
    ('\t', "\\t"),
];

fn escape_json_str(s: &str, out: &mut String) {
    for ch in s.chars() {
        if let Some(&(_, esc)) = JSON_ESCAPES.iter().find(|&&(k, _)| k == ch) {
            out.push_str(esc);
        } else if (ch as u32) < 0x20 {
            let _ = write!(out, "\\u{:04x}", ch as u32);
        } else {
            out.push(ch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn log_ring_bounded_and_json_escaped() {
        let mut ring = LogRing::new();
        for i in 0..(LOG_RING_CAPACITY + 20) {
            ring.push(i as u64, "info", "render", format!("frame \"#{i}\""));
        }
        assert_eq!(ring.len(), LOG_RING_CAPACITY);
        let json = ring.export_json();
        assert!(json.starts_with('[') && json.ends_with(']'));
        assert!(json.contains("\\\"#1043\\\""));
        assert!(!json.contains("\\\"#0\\\""));
    }
}
