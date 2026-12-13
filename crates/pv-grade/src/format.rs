use std::fmt::Write as _;
use std::str::FromStr;

use serde_json::{json, Value};

use crate::{GradeError, Verdict};

const VERDICT_SCHEMA: &str = "pv-grade/verdict/v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictFormat {
    Text,
    Json,
    Coursera,
    Edx,
}

impl VerdictFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Json => "json",
            Self::Coursera => "coursera",
            Self::Edx => "edx",
        }
    }
}

impl FromStr for VerdictFormat {
    type Err = GradeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "text" => Ok(Self::Text),
            "json" => Ok(Self::Json),
            "coursera" => Ok(Self::Coursera),
            "edx" => Ok(Self::Edx),
            _ => Err(GradeError::Unsupported(format!("format `{s}`"))),
        }
    }
}

fn summary_text(v: &Verdict) -> String {
    let verdict = if v.passed { "PASS" } else { "FAIL" };
    let floor = if v.required_floor_passed {
        "PASS"
    } else {
        "FAIL"
    };
    let mut out = format!(
        "{} | lab={} tier={} verdict={verdict} score={}/{} ({:.1}%) pass_mark={:.1}% required_floor={floor}",
        v.mode(), v.lab_id, v.tier, v.earned_points, v.total_points, v.score * 100.0, v.pass_mark * 100.0,
    );
    for cl in &v.clauses {
        let hint = cl
            .hint
            .as_deref()
            .map_or_else(String::new, |h| format!(" (hint: {h})"));
        let _ = write!(
            out,
            "\n[{}] {} ({}/{}): {}{hint}",
            cl.status.as_str(),
            cl.id,
            cl.earned_points,
            cl.max_points,
            cl.message,
        );
    }
    out
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

impl Verdict {
    pub fn format(&self, fmt: VerdictFormat) -> Result<String, GradeError> {
        format_verdict(self, fmt)
    }
}

pub fn format_verdict(v: &Verdict, fmt: VerdictFormat) -> Result<String, GradeError> {
    let score = v.score.clamp(0.0, 1.0);
    let val: Value = match fmt {
        VerdictFormat::Text => return Ok(v.format_text()),
        VerdictFormat::Json => {
            let clauses: Vec<Value> = v
                .clauses
                .iter()
                .map(|cl| {
                    json!({
                        "id": cl.id, "behaviour_clause_id": cl.behaviour_clause_id,
                        "status": cl.status.as_str(), "points": cl.earned_points,
                        "max_points": cl.max_points, "required": cl.required,
                        "message": cl.message, "hint": cl.hint,
                    })
                })
                .collect();
            json!({
                "schema": VERDICT_SCHEMA, "mode": v.mode(), "lab_id": v.lab_id,
                "tier": v.tier, "passed": v.passed, "exit_code": v.exit_code(),
                "score": v.score, "pass_mark": v.pass_mark,
                "earned_points": v.earned_points, "total_points": v.total_points,
                "required_floor_passed": v.required_floor_passed,
                "contract_sha256": v.contract_sha, "submission_sha256": v.submission_sha,
                "evidence_sha256": v.evidence_sha, "clauses": clauses,
            })
        }
        VerdictFormat::Coursera => json!({
            "fractionalScore": score, "isCorrect": v.passed,
            "mode": v.mode(), "feedback": summary_text(v),
        }),
        VerdictFormat::Edx => json!({
            "correct": v.passed, "score": score, "mode": v.mode(),
            "msg": format!("<pre>{}</pre>", escape_html(&summary_text(v))),
        }),
    };
    serde_json::to_string_pretty(&val).map_err(|e| GradeError::Malformed(e.to_string()))
}
