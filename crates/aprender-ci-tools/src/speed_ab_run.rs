//! The measuring part of `speed-ab`: runs `apr bench` and sees how busy the machine was.

use crate::speed_ab::{compare, Options, Run};
use std::path::Path;
use std::process::{Command, Stdio};

/// The time, and what must be equal on both sides, of one `apr bench --json` output.
pub fn parse(json: &str) -> Result<(f64, String), String> {
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let text = |key: &str| v[key].as_str().ok_or(format!("no `{key}`"));
    let ms = v["median_time_ms"].as_f64().filter(|ms| *ms > 0.0);
    let setup = format!(
        "{}, model {}",
        text("compute_class")?,
        text("model_sha256")?
    );
    Ok((ms.ok_or("no `median_time_ms` over 0")?, setup))
}

/// Ticks all cores were busy, ticks they had in all, and ticks of our own finished children.
fn ticks() -> Result<(f64, f64, f64), String> {
    let read = |path: &str| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    let numbers = |line: &str| -> Vec<f64> {
        let words = line.split_whitespace();
        words.filter_map(|word| word.parse().ok()).collect()
    };
    let (stat, own) = (read("/proc/stat")?, read("/proc/self/stat")?);
    let all = numbers(stat.lines().next().unwrap_or_default());
    // After the name in brackets: the state, then numbers; 12 and 13 are the children's times.
    let own = numbers(own.rsplit(')').next().unwrap_or_default());
    if all.len() < 8 || own.len() < 14 {
        return Err("speed-ab: /proc/stat or /proc/self/stat has another form".into());
    }
    // user nice system idle iowait irq softirq steal; guest time is in user already.
    let total: f64 = all[..8].iter().sum();
    Ok((total - all[3] - all[4], total, own[12] + own[13]))
}

fn bench(apr: &Path, model: &Path) -> Command {
    let mut command = Command::new(apr);
    command.arg("bench").arg(model).arg("--json");
    command
}

fn measure(mut command: Command) -> Result<Run, String> {
    let apr = Path::new(command.get_program()).to_path_buf();
    let before = ticks()?;
    let out = command.stdin(Stdio::null()).output();
    let out = out.map_err(|e| format!("speed-ab: {}: {e}", apr.display()))?;
    let after = ticks()?;
    // The exit code also says whether a speed target was met, so the numbers decide.
    let (median_ms, setup) = parse(&String::from_utf8_lossy(&out.stdout)).map_err(|e| {
        let said = String::from_utf8_lossy(&out.stderr);
        let last = said.lines().last().unwrap_or_default();
        format!("speed-ab: {}: {}, {e}: {last}", apr.display(), out.status)
    })?;
    let foreign = (after.0 - before.0) - (after.2 - before.2);
    let foreign = (foreign / (after.1 - before.1).max(1.0)).max(0.0);
    Ok(Run {
        median_ms,
        setup,
        foreign,
    })
}

/// The report on `old` and `new`, two `apr` programs, and the exit code of `compare`.
pub fn run(
    options: &Options,
    old: &Path,
    new: &Path,
    model: &Path,
) -> Result<(String, u8), String> {
    compare(options, &mut |is_new| {
        measure(bench(if is_new { new } else { old }, model))
    })
}

#[cfg(test)]
#[path = "speed_ab_run_tests.rs"]
mod tests;
