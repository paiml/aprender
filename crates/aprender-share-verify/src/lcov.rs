/// Parsed LCOV coverage summary computed strictly from line execution counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LcovSummary {
    pub covered_lines: u64,
    pub total_lines: u64,
}

impl LcovSummary {
    /// True iff at least one instrumented line exists and every instrumented line is covered.
    #[must_use]
    pub const fn is_100_percent(self) -> bool {
        self.total_lines > 0 && self.covered_lines == self.total_lines
    }

    /// Integer percentage scaled by 100 (`0..=10000`, where `10000` == `100.00%`).
    #[must_use]
    pub fn percent_x100(self) -> u64 {
        if self.total_lines == 0 {
            return 0;
        }
        (self.covered_lines.saturating_mul(10_000)) / self.total_lines
    }
}

fn parse_da_hits(line: &str) -> Result<bool, String> {
    let payload = &line[3..];
    let (line_no_raw, hits_raw) = payload
        .split_once(',')
        .ok_or_else(|| format!("malformed LCOV DA record `{line}`"))?;
    let _line_no: u64 = line_no_raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid LCOV line number in `{line}`"))?;
    let hits_field = hits_raw.split(',').next().unwrap_or(hits_raw);
    let hits: u64 = hits_field
        .trim()
        .parse()
        .map_err(|_| format!("invalid LCOV hit count in `{line}`"))?;
    Ok(hits > 0)
}

fn parse_summary_count(line: &str, prefix: &str) -> Result<u64, String> {
    line[prefix.len()..]
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid LCOV summary count `{line}`"))
}

struct LcovAccum {
    total_lines: u64,
    covered_lines: u64,
    da_count: u64,
    da_hits: u64,
    summary_total: Option<u64>,
    summary_hits: Option<u64>,
}

impl LcovAccum {
    const fn new() -> Self {
        Self {
            total_lines: 0,
            covered_lines: 0,
            da_count: 0,
            da_hits: 0,
            summary_total: None,
            summary_hits: None,
        }
    }

    fn reconcile_da_summary(&self) -> Result<(u64, u64), String> {
        if let Some(lf) = self.summary_total.filter(|&lf| lf != self.da_count) {
            return Err(format!(
                "inconsistent LCOV: LF ({lf}) does not match DA count ({})",
                self.da_count
            ));
        }
        if let Some(lh) = self.summary_hits.filter(|&lh| lh != self.da_hits) {
            return Err(format!(
                "inconsistent LCOV: LH ({lh}) does not match DA hits ({})",
                self.da_hits
            ));
        }
        Ok((self.da_count, self.da_hits))
    }

    fn apply_summary_only(&self) -> Result<(u64, u64), String> {
        match (self.summary_total, self.summary_hits) {
            (Some(lf), Some(lh)) => Ok((lf, lh)),
            (Some(lf), None) => Ok((lf, 0)),
            (None, Some(lh)) => Err(format!(
                "invalid LCOV: LH ({lh}) present without LF or DA records"
            )),
            (None, None) => Ok((0, 0)),
        }
    }

    fn flush_record(&mut self) -> Result<(), String> {
        if let (Some(lf), Some(lh)) = (self.summary_total, self.summary_hits) {
            if lh > lf {
                return Err(format!("invalid LCOV: LH ({lh}) exceeds LF ({lf})"));
            }
        }
        let (add_total, add_covered) = if self.da_count > 0 {
            self.reconcile_da_summary()?
        } else {
            self.apply_summary_only()?
        };
        self.total_lines += add_total;
        self.covered_lines += add_covered;
        self.da_count = 0;
        self.da_hits = 0;
        self.summary_total = None;
        self.summary_hits = None;
        Ok(())
    }
}

/// Parse an LCOV report fail-closed, rejecting empty/vacuous coverage logs and forged/inconsistent counts.
///
/// # Errors
///
/// Returns `Err` on malformed LCOV lines, inconsistent `DA`/`LF`/`LH` counts, `LH > LF`, or zero executable lines.
pub fn parse_lcov(text: &str) -> Result<LcovSummary, String> {
    let mut acc = LcovAccum::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with("SF:") {
            acc.flush_record()?;
        } else if line.starts_with("DA:") {
            acc.da_count += 1;
            if parse_da_hits(line)? {
                acc.da_hits += 1;
            }
        } else if line.starts_with("LF:") {
            acc.summary_total = Some(parse_summary_count(line, "LF:")?);
        } else if line.starts_with("LH:") {
            acc.summary_hits = Some(parse_summary_count(line, "LH:")?);
        } else if line == "end_of_record" {
            acc.flush_record()?;
        }
    }
    acc.flush_record()?;

    if acc.total_lines == 0 {
        return Err("LCOV contains 0 executable lines (vacuous)".to_string());
    }
    Ok(LcovSummary {
        covered_lines: acc.covered_lines,
        total_lines: acc.total_lines,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_100_percent_and_partial_lcov_and_rejects_vacuous_or_malformed() {
        let full = "TN:\nSF:src/lib.rs\nDA:1,1\nDA:2,5,deadbeef\nLF:2\nLH:2\nend_of_record\n";
        let s = parse_lcov(full).expect("valid 100%");
        assert!(s.is_100_percent());
        assert_eq!(s.percent_x100(), 10_000);

        let partial = "SF:a.rs\nDA:1,1\nDA:2,0\nend_of_record\n";
        let sp = parse_lcov(partial).expect("valid partial");
        assert!(!sp.is_100_percent());
        assert_eq!(sp.percent_x100(), 5_000);

        let lf_only = "SF:b.rs\nLF:4\nLH:4\nend_of_record\n";
        assert!(parse_lcov(lf_only).expect("lf fallback").is_100_percent());

        let two_files_summary_only = "SF:src/a.rs\nLF:5\nLH:5\nSF:src/b.rs\nLF:5\nLH:4\n";
        let sum_multi = parse_lcov(two_files_summary_only).expect("flush on SF:");
        assert_eq!(sum_multi.total_lines, 10);
        assert_eq!(sum_multi.covered_lines, 9);

        assert!(parse_lcov("").is_err());
        assert!(parse_lcov("DA:1\n").is_err());
        assert!(parse_lcov("DA:bad,1\n").is_err());
        assert!(parse_lcov("DA:1,bad\n").is_err());
        assert!(parse_lcov("LF:bad\n").is_err());
        assert!(parse_lcov("LH:bad\n").is_err());
        assert_eq!(
            LcovSummary {
                covered_lines: 0,
                total_lines: 0
            }
            .percent_x100(),
            0
        );
    }

    #[test]
    fn must_refuse_forged_lh_gt_lf_and_da_summary_contradictions() {
        for forged in [
            "SF:a.rs\nLF:1\nLH:999\nend_of_record\n",
            "SF:a.rs\nLF:0\nLH:5\nend_of_record\n",
            "SF:a.rs\nDA:1,1\nLF:100\nLH:1\nend_of_record\n",
            "SF:a.rs\nDA:1,1\nDA:2,0\nLF:2\nLH:2\nend_of_record\n",
            "SF:a.rs\nLH:5\nend_of_record\n",
        ] {
            assert!(
                parse_lcov(forged).is_err(),
                "must refuse forged/contradictory LCOV: {forged:?}"
            );
        }
    }
}
