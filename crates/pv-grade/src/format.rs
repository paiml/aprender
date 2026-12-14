use std::fmt::Write as _;
use std::str::FromStr;

use serde::Serialize;

use crate::{GradeError, Verdict};

const VERDICT_SCHEMA: &str = "pv-grade/verdict/v1";

#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictFormat { Text, Json, Coursera, Edx }

#[rustfmt::skip]
impl VerdictFormat {
    pub fn as_str(self) -> &'static str {
        match self { Self::Text => "text", Self::Json => "json", Self::Coursera => "coursera", Self::Edx => "edx" }
    }
}

#[rustfmt::skip]
impl FromStr for VerdictFormat {
    type Err = GradeError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "text" => Ok(Self::Text), "json" => Ok(Self::Json),
            "coursera" => Ok(Self::Coursera), "edx" => Ok(Self::Edx),
            _ => Err(GradeError::Unsupported(format!("format `{s}`"))),
        }
    }
}

#[rustfmt::skip]
#[derive(Serialize)]
struct JsonClause<'a> {
    id: &'a str, behaviour_clause_id: &'a str, status: &'static str,
    points: u64, max_points: u64, required: bool, message: &'a str, hint: Option<&'a str>,
}

#[rustfmt::skip]
#[derive(Serialize)]
struct JsonVerdict<'a> {
    schema: &'static str, mode: &'static str, lab_id: &'a str, tier: &'a str,
    passed: bool, exit_code: i32, score: f64, pass_mark: f64,
    earned_points: u64, total_points: u64, required_floor_passed: bool,
    contract_sha256: &'a str, submission_sha256: &'a str, evidence_sha256: &'a str,
    clauses: Vec<JsonClause<'a>>,
}

#[rustfmt::skip]
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CourseraPayload { fractional_score: f64, is_correct: bool, mode: &'static str, feedback: String }

#[rustfmt::skip]
#[derive(Serialize)]
struct EdxPayload { correct: bool, score: f64, mode: &'static str, msg: String }

#[rustfmt::skip]
fn pf(b: bool) -> &'static str { if b { "PASS" } else { "FAIL" } }

#[rustfmt::skip]
fn summary_text(v: &Verdict) -> String {
    let mut out = format!(
        "{} | lab={} tier={} verdict={} score={}/{} ({:.1}%) pass_mark={:.1}% required_floor={}",
        v.mode(), v.lab_id, v.tier, pf(v.passed), v.earned_points, v.total_points,
        v.score * 100.0, v.pass_mark * 100.0, pf(v.required_floor_passed),
    );
    for cl in &v.clauses {
        let hint = cl.hint.as_deref().map_or_else(String::new, |h| format!(" (hint: {h})"));
        let _ = write!(out, "\n[{}] {} ({}/{}): {}{hint}", cl.status.as_str(), cl.id, cl.earned_points, cl.max_points, cl.message);
    }
    out
}

#[rustfmt::skip]
fn escape_html(s: &str) -> String { s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;") }

#[rustfmt::skip]
fn to_json<T: Serialize>(value: &T) -> Result<String, GradeError> {
    serde_json::to_string_pretty(value).map_err(|e| GradeError::Malformed(e.to_string()))
}

#[rustfmt::skip]
impl Verdict {
    pub fn format(&self, fmt: VerdictFormat) -> Result<String, GradeError> { format_verdict(self, fmt) }
}

#[rustfmt::skip]
pub fn format_verdict(v: &Verdict, fmt: VerdictFormat) -> Result<String, GradeError> {
    let score = v.score.clamp(0.0, 1.0);
    match fmt {
        VerdictFormat::Text => Ok(v.format_text()),
        VerdictFormat::Json => to_json(&JsonVerdict {
            schema: VERDICT_SCHEMA, mode: v.mode(), lab_id: &v.lab_id, tier: &v.tier,
            passed: v.passed, exit_code: v.exit_code(), score: v.score, pass_mark: v.pass_mark,
            earned_points: v.earned_points, total_points: v.total_points,
            required_floor_passed: v.required_floor_passed,
            contract_sha256: &v.contract_sha, submission_sha256: &v.submission_sha,
            evidence_sha256: &v.evidence_sha,
            clauses: v.clauses.iter().map(|cl| JsonClause {
                id: &cl.id, behaviour_clause_id: &cl.behaviour_clause_id,
                status: cl.status.as_str(), points: cl.earned_points,
                max_points: cl.max_points, required: cl.required,
                message: &cl.message, hint: cl.hint.as_deref(),
            }).collect(),
        }),
        VerdictFormat::Coursera => to_json(&CourseraPayload {
            fractional_score: score, is_correct: v.passed, mode: v.mode(), feedback: summary_text(v),
        }),
        VerdictFormat::Edx => to_json(&EdxPayload {
            correct: v.passed, score, mode: v.mode(),
            msg: format!("<pre>{}</pre>", escape_html(&summary_text(v))),
        }),
    }
}
