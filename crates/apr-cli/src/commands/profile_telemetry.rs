/// Wall clock and parts of the same passes, all in milliseconds.
#[derive(Debug, Clone)]
struct Measured {
    wall_ms: f64,
    parts: Vec<(String, f64)>,
    unaccounted_ms: f64,
    load_ms: f64,
}

impl Measured {
    /// `wall_ms` has its own clock, so parts that add up to more than it are refused.
    fn new(wall_ms: f64, parts: Vec<(String, f64)>, load_ms: f64) -> Result<Self, String> {
        let sum: f64 = parts.iter().map(|(_, ms)| *ms).sum();
        let bad = |ms: f64| !ms.is_finite() || ms < 0.0;
        if parts.is_empty()
            || bad(wall_ms)
            || wall_ms == 0.0
            || parts.iter().any(|(_, ms)| bad(*ms))
        {
            return Err(format!(
                "no usable measurement: wall {wall_ms} ms, {parts:?}"
            ));
        }
        if sum > wall_ms * (1.0 + 1e-9) {
            return Err(format!(
                "parts ({sum:.3} ms) exceed the wall clock ({wall_ms:.3} ms): a part is counted twice"
            ));
        }
        Ok(Self {
            wall_ms,
            parts,
            unaccounted_ms: (wall_ms - sum).max(0.0),
            load_ms,
        })
    }

    fn unaccounted_high(&self) -> bool {
        self.unaccounted_ms > 0.10 * self.wall_ms
    }
}

fn require_measured(results: &RealProfileResults) -> Result<(), CliError> {
    if results.measured.is_some() {
        return Ok(());
    }
    Err(CliError::ValidationFailed(format!(
        "{} was not measured (backend: {})",
        results.model_path, results.backend
    )))
}

fn wall_clock_text(measured: Option<&Measured>) -> String {
    let Some(m) = measured else {
        return "  not measured".to_string();
    };
    let pct = m.unaccounted_ms / m.wall_ms * 100.0;
    let warning = if m.unaccounted_high() {
        "\n  Warning: more than 10% of the wall clock is in no part"
    } else {
        ""
    };
    format!(
        "  Wall clock:  {:.3} ms\n  Unaccounted: {:.3} ms ({pct:.1}%){warning}",
        m.wall_ms, m.unaccounted_ms
    )
}
