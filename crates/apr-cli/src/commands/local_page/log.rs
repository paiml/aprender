//! Bounded event log with per-(kind, run/build) latest snapshots.
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
pub(crate) const RING_CAP: usize = 10_000;
type Row = (u64, Arc<str>);
#[derive(Default)]
pub(crate) struct EventLog(u64, VecDeque<Row>, HashMap<(String, String), Row>);
impl EventLog {
    pub(crate) fn push(&mut self, line: String) -> Option<u64> {
        let ok = !line.contains(['\n', '\r']);
        let Some(Value::Object(m)) = ok.then(|| serde_json::from_str(&line).ok()).flatten() else {
            eprintln!("local_page: ignored invalid event line");
            return None;
        };
        self.0 += 1;
        let f = |k| m.get(k).and_then(Value::as_str);
        let (a, b) = (
            f("kind").unwrap_or(""),
            f("run").or_else(|| f("build")).unwrap_or(""),
        );
        let arc: Arc<str> = Arc::from(line);
        if self.1.len() == RING_CAP {
            self.1.pop_front();
        }
        self.1.push_back((self.0, Arc::clone(&arc)));
        self.2.insert((a.into(), b.into()), (self.0, arc));
        Some(self.0)
    }
    fn snap(&self, max: u64) -> Vec<Arc<str>> {
        let mut v: Vec<_> = self.2.values().filter(|(i, _)| *i < max).collect();
        v.sort_by_key(|(i, _)| *i);
        v.into_iter().map(|(_, s)| Arc::clone(s)).collect()
    }
    pub(crate) fn state_json(&self) -> String {
        format!(
            r#"{{"last_id":{},"events":[{}]}}"#,
            self.0,
            self.snap(u64::MAX).join(",")
        )
    }
    pub(crate) fn after(&self, seen: u64, conn: bool) -> (Vec<(Option<u64>, Arc<str>)>, u64) {
        let oldest = self.1.front().map_or(self.0 + 1, |(i, _)| *i);
        if seen.saturating_add(1) < oldest || seen > self.0 {
            let mut out = vec![(None, Arc::from(r#"{"kind":"reset"}"#))];
            out.extend(self.snap(oldest).into_iter().map(|s| (None, s)));
            out.extend(self.1.iter().map(|(i, s)| (Some(*i), Arc::clone(s))));
            return (out, self.0);
        }
        let m = self
            .2
            .iter()
            .filter(|((k, _), _)| k == "meta")
            .map(|(_, v)| v);
        let m = conn
            .then(|| m.max_by_key(|(i, _)| *i).filter(|(i, _)| *i <= seen))
            .flatten();
        let mut out: Vec<_> = m.map(|(_, s)| (None, Arc::clone(s))).into_iter().collect();
        out.extend(
            self.1
                .iter()
                .filter(|r| r.0 > seen)
                .map(|(i, s)| (Some(*i), Arc::clone(s))),
        );
        (out, self.0)
    }
}
