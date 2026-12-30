//! The measuring part of `speed-ab`: runs `apr bench` and sees how busy the machine was.
//!
//! Processor only, and GGUF models only. When CUDA fails, `apr bench` runs on the processor and
//! still says `cuda`; for other formats it hides a failed generation.

use crate::speed_ab::{compare, Options, Run};
use std::io::Read as _;
use std::path::Path;
use std::process::{Command, Stdio};

/// The time, and what must be equal on both sides, of one `apr bench --json` output.
///
/// The tokens belong to it: `apr bench` prints the time of a generation that failed too, and a
/// program that stops early is not faster.
pub fn parse(json: &str) -> Result<(f64, String), String> {
    let v: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let text = |key: &str| v[key].as_str().ok_or(format!("no `{key}`"));
    let count = |key: &str| {
        let count = v[key].as_u64().filter(|count| *count > 0);
        count.ok_or(format!("no `{key}` over 0"))
    };
    let class = text("compute_class")?;
    if class != "cpu" {
        return Err(format!("ran on `{class}`, not on the processor"));
    }
    let ms = v["median_time_ms"].as_f64().filter(|ms| *ms > 0.0);
    let setup = format!(
        "{class}, model {}, {} tokens in {} runs",
        text("model_sha256")?,
        count("total_tokens")?,
        count("n")?
    );
    Ok((ms.ok_or("no `median_time_ms` over 0")?, setup))
}

/// Ticks all cores were busy, ticks they had in all, and ticks of our own finished children.
type Ticks = (f64, f64, f64);

/// The share of all cores that was used by neither us nor our children.
fn foreign(before: Ticks, after: Ticks) -> Result<f64, String> {
    let all = after.1 - before.1;
    if all <= 0.0 {
        return Err("speed-ab: the times in /proc/stat stand still".into());
    }
    let busy = (after.0 - before.0) - (after.2 - before.2);
    Ok((busy / all).max(0.0))
}

fn ticks() -> Result<Ticks, String> {
    let read = |path: &str| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    ticks_in(&read("/proc/stat")?, &read("/proc/self/stat")?)
}

/// The same from the text of /proc/stat and /proc/self/stat.
fn ticks_in(stat: &str, own: &str) -> Result<Ticks, String> {
    let numbers = |line: &str| -> Vec<f64> {
        let words = line.split_whitespace();
        words.filter_map(|word| word.parse().ok()).collect()
    };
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
    command.arg("bench").arg(model).args(["--no-gpu", "--json"]);
    command
}

fn measure(mut command: Command) -> Result<Run, String> {
    let apr = Path::new(command.get_program()).to_path_buf();
    let before = ticks()?;
    let out = command.stdin(Stdio::null()).output();
    let out = out.map_err(|e| format!("speed-ab: {}: {e}", apr.display()))?;
    let after = ticks()?;
    if out.status.code().is_none() {
        return Err(format!("speed-ab: {}: {}", apr.display(), out.status));
    }
    // Its exit code also says whether a speed target was met: slow is no failure here.
    let (median_ms, setup) = parse(&String::from_utf8_lossy(&out.stdout)).map_err(|e| {
        let said = String::from_utf8_lossy(&out.stderr);
        let last = said.lines().last().unwrap_or_default();
        format!("speed-ab: {}: {}, {e}: {last}", apr.display(), out.status)
    })?;
    Ok(Run {
        median_ms,
        setup,
        foreign: foreign(before, after)?,
    })
}

/// The report on `old` and `new`, two `apr` programs, and the exit code of `compare`.
pub fn run(
    options: &Options,
    old: &Path,
    new: &Path,
    model: &Path,
) -> Result<(String, u8), String> {
    let mut magic = [0; 4];
    let read = std::fs::File::open(model).and_then(|mut file| file.read_exact(&mut magic));
    read.map_err(|e| format!("speed-ab: {}: {e}", model.display()))?;
    if &magic != b"GGUF" {
        return Err(format!("speed-ab: {}: not a GGUF model", model.display()));
    }
    compare(options, &mut |is_new| {
        measure(bench(if is_new { new } else { old }, model))
    })
}

#[cfg(test)]
#[path = "speed_ab_run_tests.rs"]
mod tests;
