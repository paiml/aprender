//! The state of the page: nothing but what the events said.

use super::{Event, Meta, Part, Point, Run, Source, Token, Totals};
use std::collections::VecDeque;

/// Tokens kept for the moving strip.
pub const STRIP_LEN: usize = 120;
/// Points kept of the history of one run.
pub const HISTORY_LEN: usize = 10_000;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct History {
    pub points: VecDeque<Point>,
    /// Older points that have fallen out.
    pub dropped: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Build {
    pub name: String,
    /// `None` until a token or a report of this build has arrived.
    pub totals: Option<Totals>,
    pub reported: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    /// Id of the last event applied.
    pub last_id: u64,
    pub meta: Option<Meta>,
    pub runs: Vec<(Run, History)>,
    pub builds: Vec<Build>,
    /// The build that got numbers last.
    pub current: Option<String>,
    pub strip: VecDeque<Token>,
}

/// A number that is not finite was not measured.
pub(super) fn finite(v: Option<f64>) -> Option<f64> {
    v.filter(|x| x.is_finite())
}

/// A sum with a sample that was not measured was not measured.
fn add(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    finite(Some(a? + b?))
}

fn finite_parts(parts: &[Part]) -> Vec<Part> {
    parts.iter().map(|(k, v)| (k.clone(), finite(*v))).collect()
}

impl State {
    /// Fold one event. `meta` opens every connection and is applied whatever its id; any
    /// other event at or behind `last_id` has been seen and is ignored.
    pub fn apply(&mut self, id: u64, event: &Event) {
        if let Event::Meta(meta) = event {
            if meta.source == Source::Profile {
                self.build(&meta.build);
            }
            self.meta = Some(meta.clone());
            return;
        }
        if id <= self.last_id {
            return;
        }
        self.last_id = id;
        match event {
            Event::Meta(_) => {}
            Event::Run(run) => self.run(&run.run).0 = run.clone(),
            Event::Point { run, point } => {
                let history = &mut self.run(run).1;
                history.points.push_back(point.clone());
                if history.points.len() > HISTORY_LEN {
                    history.points.pop_front();
                    history.dropped += 1;
                }
            }
            Event::Token { build, token } => self.token(build, token),
            Event::Report { build, totals } => {
                let totals = Totals {
                    tokens: totals.tokens,
                    wall_ms: finite(totals.wall_ms),
                    parts: finite_parts(&totals.parts),
                };
                self.current = Some(build.clone());
                let build = self.build(build);
                (build.totals, build.reported) = (Some(totals), true);
            }
        }
    }

    fn run(&mut self, id: &str) -> &mut (Run, History) {
        let at = self.runs.iter().position(|(r, _)| r.run == id);
        let at = at.unwrap_or_else(|| {
            let run = Run {
                run: id.into(),
                name: id.into(),
                ..Run::default()
            };
            self.runs.push((run, History::default()));
            self.runs.len() - 1
        });
        &mut self.runs[at]
    }

    fn build(&mut self, name: &str) -> &mut Build {
        let at = self.builds.iter().position(|b| b.name == name);
        let at = at.unwrap_or_else(|| {
            self.builds.push(Build {
                name: name.into(),
                totals: None,
                reported: false,
            });
            self.builds.len() - 1
        });
        &mut self.builds[at]
    }

    fn token(&mut self, name: &str, token: &Token) {
        self.current = Some(name.into());
        self.strip.push_back(token.clone());
        if self.strip.len() > STRIP_LEN {
            self.strip.pop_front();
        }
        let build = self.build(name);
        // A token after the report belongs to a new run of this build.
        if std::mem::take(&mut build.reported) {
            build.totals = None;
        }
        let totals = build.totals.get_or_insert_with(|| Totals {
            tokens: Some(0),
            wall_ms: Some(0.0),
            parts: Vec::new(),
        });
        totals.tokens = totals.tokens.map(|n| n + 1);
        totals.wall_ms = add(totals.wall_ms, token.wall_ms);
        for (name, ms) in &token.parts {
            match totals.parts.iter_mut().find(|(n, _)| n == name) {
                Some((_, sum)) => *sum = add(*sum, *ms),
                None => totals.parts.push((name.clone(), finite(*ms))),
            }
        }
    }
}
