//! `speed-ab`: is a new `apr` slower than the last one on this machine?
//!
//! Runs `apr bench MODEL --json` of both programs by turns, so a slow minute hits both. A round
//! counts only when little else ran beside it. The new one is SLOWER when each of its runs took
//! longer than each run of the old one and its median is over the limit: with five rounds equal
//! programs give the first by chance once in 252 times. A median over the limit without that is UNCLEAR, never OK.

use std::fmt::Write as _;

/// One run of `apr bench`.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub median_ms: f64,
    /// What it ran on, which model and how much work: both programs must give the same.
    pub setup: String,
    /// Processor cores that other programs used meanwhile, as a share of all cores.
    pub foreign: f64,
}

#[derive(clap::Args)]
pub struct Options {
    /// Rounds that must count, at least 5; at most twice as many are run.
    #[arg(long, default_value_t = 5)]
    pub rounds: usize,
    /// How much slower the median may be, in percent.
    #[arg(long, default_value_t = 10.0)]
    pub limit_pct: f64,
    /// Share of all cores that other programs may use in a round that counts, in percent.
    #[arg(long, default_value_t = 5.0)]
    pub foreign_pct: f64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Verdict {
    Ok,
    Slower,
    Unclear,
}

fn median(runs: &[f64]) -> f64 {
    let mut sorted = runs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    match sorted.len() % 2 {
        1 => sorted[mid],
        _ => f64::midpoint(sorted[mid - 1], sorted[mid]),
    }
}

/// Both lists hold milliseconds of rounds that count, and are not empty.
pub fn judge(old: &[f64], new: &[f64], limit_pct: f64) -> Verdict {
    if median(new) <= median(old) * (1.0 + limit_pct / 100.0) {
        return Verdict::Ok;
    }
    let slowest_old = old.iter().copied().fold(f64::MIN, f64::max);
    let fastest_new = new.iter().copied().fold(f64::MAX, f64::min);
    if fastest_new > slowest_old {
        Verdict::Slower
    } else {
        Verdict::Unclear
    }
}

/// The rounds so far: milliseconds of those that count, and a line on each.
#[derive(Default)]
struct Rounds {
    old: Vec<f64>,
    new: Vec<f64>,
    setup: Option<String>,
    report: String,
}

impl Rounds {
    fn add(&mut self, old: Run, new: Run, foreign_pct: f64) -> Result<(), String> {
        let setup = self.setup.get_or_insert(old.setup.clone());
        if let Some(other) = [old.setup, new.setup].iter().find(|s| *s != setup) {
            return Err(format!("speed-ab: not comparable: {setup} and {other}"));
        }
        let foreign = old.foreign.max(new.foreign) * 100.0;
        let mut note = ", does not count";
        if foreign <= foreign_pct {
            self.old.push(old.median_ms);
            self.new.push(new.median_ms);
            note = "";
        }
        let (o, n) = (old.median_ms, new.median_ms);
        let line = format!("old {o:.0} ms, new {n:.0} ms, others {foreign:.1} %{note}");
        let _ = writeln!(self.report, "{line}");
        Ok(())
    }

    /// The report and the exit code: 0 not slower, 1 slower, 2 not decided.
    fn result(mut self, options: &Options) -> (String, u8) {
        let (counted, wanted) = (self.old.len(), options.rounds);
        if counted < wanted {
            let why = format!("{counted} of {wanted} rounds count, the machine is too busy");
            let _ = writeln!(self.report, "NOT MEASURED: {why}");
            return (self.report, 2);
        }
        let limit = options.limit_pct;
        let (word, code) = match judge(&self.old, &self.new, limit) {
            Verdict::Ok => ("OK", 0),
            Verdict::Slower => ("SLOWER", 1),
            Verdict::Unclear => ("UNCLEAR, measure again", 2),
        };
        let (o, n) = (median(&self.old), median(&self.new));
        let change = (n / o - 1.0) * 100.0;
        let line =
            format!("median old {o:.0} ms, new {n:.0} ms, {change:+.1} %, limit +{limit:.1} %");
        let _ = writeln!(
            self.report,
            "{word}: {line}; {}",
            self.setup.unwrap_or_default()
        );
        (self.report, code)
    }
}

/// Measures by turns until `rounds` count, in at most twice as many. `bench` gets true for the
/// new program. Returns the report and the exit code.
pub fn compare(
    options: &Options,
    bench: &mut dyn FnMut(bool) -> Result<Run, String>,
) -> Result<(String, u8), String> {
    let mut limits = [options.limit_pct, options.foreign_pct].into_iter();
    if options.rounds < 5 || !limits.all(|l| l.is_finite() && l >= 0.0) {
        return Err("speed-ab: wants at least 5 rounds, and limits of 0 or more".into());
    }
    let mut rounds = Rounds::default();
    for round in 1..=options.rounds * 2 {
        // The order changes, so that neither always runs on the warmer machine.
        let new_first = round % 2 == 0;
        let (first, second) = (bench(new_first)?, bench(!new_first)?);
        let (old, new) = if new_first {
            (second, first)
        } else {
            (first, second)
        };
        rounds.add(old, new, options.foreign_pct)?;
        if rounds.old.len() == options.rounds {
            break;
        }
    }
    Ok(rounds.result(options))
}

#[cfg(test)]
#[path = "speed_ab_tests.rs"]
mod tests;
