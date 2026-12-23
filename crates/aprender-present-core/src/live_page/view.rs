//! What a page of each kind shows: its controls, its values and its state as text.
//! The page, `apr test web` and the contract all read the two lists here.

use super::{finite, Build, Event, History, Meta, Run, Source, State, Totals};

pub const BOARD_CONTROLS: [&str; 3] = ["run", "pause", "log-scale"];
pub const PROFILE_CONTROLS: [&str; 2] = ["pause", "part"];

#[rustfmt::skip]
pub const BOARD_VALUES: [&str; 10] =
    ["runs", "status", "epoch", "step", "loss", "lr", "grad-norm", "speed", "time-left", "history"];
#[rustfmt::skip]
pub const PROFILE_VALUES: [&str; 9] =
    ["model", "backend", "build", "clock", "parts", "unaccounted", "wall", "tokens", "builds"];

pub const NOT_MEASURED: &str = "not measured";

/// A time in milliseconds as the page writes it.
pub fn ms(v: Option<f64>) -> String {
    or_not(finite(v), |x| format!("{x:.1} ms"))
}

fn or_not<T>(v: Option<T>, show: impl FnOnce(T) -> String) -> String {
    v.map_or_else(|| NOT_MEASURED.into(), show)
}

/// Unrounded, so that a small learning rate never reads as 0.
pub(super) fn number(v: Option<f64>) -> String {
    or_not(finite(v), |x| x.to_string())
}

fn count(v: Option<u64>) -> String {
    or_not(v, |x| x.to_string())
}

fn of(v: Option<u64>, max: Option<u64>) -> String {
    or_not(v, |x| {
        max.map_or_else(|| x.to_string(), |m| format!("{x} of {m}"))
    })
}

fn join<T>(items: &[T], sep: &str, show: impl Fn(&T) -> String) -> String {
    items.iter().map(show).collect::<Vec<_>>().join(sep)
}

impl Totals {
    /// Wall clock that no part accounts for. Negative when the parts add up to more.
    pub fn unaccounted(&self) -> Option<f64> {
        let parts: Option<f64> = self.parts.iter().map(|(_, v)| finite(*v)).sum();
        finite(Some(finite(self.wall_ms)? - parts?))
    }

    pub fn per_token(&self) -> Option<f64> {
        let tokens = self.tokens.filter(|&n| n > 0)?;
        finite(Some(self.wall_ms? / tokens as f64)).filter(|&v| v > 0.0)
    }
}

impl State {
    /// Speed of a build against the first build in the table that has numbers; above 1
    /// is faster. A build without numbers has none.
    pub fn ratio(&self, build: &str) -> Option<f64> {
        let per_token = |b: &Build| b.totals.as_ref()?.per_token();
        let own = per_token(self.builds.iter().find(|b| b.name == build)?)?;
        finite(Some(self.builds.iter().find_map(per_token)? / own))
    }

    /// Totals of the build that got numbers last.
    pub fn current_totals(&self) -> Option<&Totals> {
        let name = self.current.as_deref()?;
        self.builds.iter().find(|b| b.name == name)?.totals.as_ref()
    }
}

/// The state together with what the viewer has chosen.
#[derive(Debug, Clone, Default)]
pub struct Page {
    live: State,
    frozen: Option<State>,
    pub run: Option<String>,
    pub part: Option<String>,
    pub log_scale: bool,
}

impl Page {
    /// Events are folded in while the page is paused, too.
    pub fn apply(&mut self, id: u64, event: &Event) {
        self.live.apply(id, event);
    }

    /// The state on screen: the live one, or the copy taken at the pause.
    pub fn shown(&self) -> &State {
        self.frozen.as_ref().unwrap_or(&self.live)
    }

    pub fn paused(&self) -> bool {
        self.frozen.is_some()
    }

    pub fn toggle_pause(&mut self) {
        self.frozen = (!self.paused()).then(|| self.live.clone());
    }

    /// The chosen run, else the first.
    pub fn chosen(&self) -> Option<&(Run, History)> {
        let runs = &self.shown().runs;
        let hit = runs.iter().find(|(r, _)| self.run.as_ref() == Some(&r.run));
        hit.or_else(|| runs.first())
    }

    /// Every value of the page, in the order of `BOARD_VALUES` or `PROFILE_VALUES`.
    pub fn values(&self) -> Vec<(&'static str, String)> {
        match &self.shown().meta {
            None => Vec::new(),
            Some(m) if m.source == Source::Board => {
                BOARD_VALUES.into_iter().zip(self.board()).collect()
            }
            Some(m) => PROFILE_VALUES.into_iter().zip(self.profile(m)).collect(),
        }
    }

    fn board(&self) -> [String; 10] {
        let runs = join(&self.shown().runs, "; ", |(r, _)| {
            let (step, loss) = (count(r.step), number(r.loss));
            format!("{}, {}, step {step}, loss {loss}", r.name, r.status)
        });
        let Some((r, history)) = self.chosen() else {
            let mut none = [NOT_MEASURED; 10].map(String::from);
            none[0] = "no runs".into();
            return none;
        };
        let mut points = format!("{} points", history.points.len());
        if history.dropped > 0 {
            points += &format!(", {} older fallen out", history.dropped);
        }
        [
            runs,
            r.status.clone(),
            of(r.epoch, r.epochs),
            of(r.step, r.steps),
            number(r.loss),
            number(r.lr),
            number(r.grad_norm),
            or_not(finite(r.tokens_per_s), |x| format!("{x:.1} tokens/s")),
            or_not(finite(r.eta_s), |x| format!("{x:.0} s")),
            points,
        ]
    }

    fn profile(&self, meta: &Meta) -> [String; 9] {
        let state = self.shown();
        let totals = state.current_totals();
        let clock = state.strip.back().and_then(|t| t.clock);
        let parts = totals.filter(|t| !t.parts.is_empty());
        [
            meta.model.clone(),
            meta.backend.clone(),
            state.current.clone().unwrap_or_else(|| meta.build.clone()),
            or_not(clock, |c| {
                let mhz = or_not(finite(c.mhz), |x| format!("{x:.0} MHz"));
                format!("core {}, {mhz}", count(c.core))
            }),
            or_not(parts, |t| {
                join(&t.parts, "; ", |(k, v)| format!("{k} {}", ms(*v)))
            }),
            ms(totals.and_then(Totals::unaccounted)),
            ms(totals.and_then(|t| t.wall_ms)),
            count(totals.and_then(|t| t.tokens)),
            join(&state.builds, "; ", |b| {
                let per_token = ms(b.totals.as_ref().and_then(Totals::per_token));
                let ratio = state.ratio(&b.name);
                let ratio = ratio.map_or_else(String::new, |r| format!(", {r:.2}x"));
                format!("{}, {per_token} per token{ratio}", b.name)
            }),
        ]
    }

    /// The text of the hidden element `live-profile-v1`.
    pub fn text(&self) -> String {
        let demo = self.shown().meta.as_ref().is_some_and(|m| m.demo);
        let banner = if demo { "SYNTHETIC\n" } else { "" };
        banner.to_string() + &join(&self.values(), "\n", |(k, v)| format!("{k}: {v}"))
    }
}
