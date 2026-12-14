use std::collections::BTreeMap;
use std::fmt::Write;

use crate::validate::validate_evidence_with_sha;
use crate::{contract_sha256, parse_grading_contract, GradeError, GradingContract};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GradeOptions {
    pub public_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClauseStatus {
    Pass,
    Fail,
    NotRun,
}

impl ClauseStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::NotRun => "NOT_RUN",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClauseVerdict {
    pub id: String,
    pub behaviour_clause_id: String,
    pub status: ClauseStatus,
    pub earned_points: u64,
    pub max_points: u64,
    pub required: bool,
    pub message: String,
    pub hint: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub lab_id: String,
    pub tier: String,
    pub public_only: bool,
    pub passed: bool,
    pub score: f64,
    pub pass_mark: f64,
    pub earned_points: u64,
    pub total_points: u64,
    pub required_floor_passed: bool,
    pub contract_sha: String,
    pub submission_sha: String,
    pub evidence_sha: String,
    pub clauses: Vec<ClauseVerdict>,
}

fn pf(b: bool) -> &'static str {
    if b {
        "PASS"
    } else {
        "FAIL"
    }
}

impl Verdict {
    pub fn exit_code(&self) -> i32 {
        i32::from(!self.passed)
    }

    pub fn mode(&self) -> &'static str {
        if self.public_only || matches!(self.tier.as_str(), "practice" | "browser_practice") {
            "PRACTICE"
        } else {
            "GRADED"
        }
    }

    pub fn format_text(&self) -> String {
        let mut out = format!(
            "mode: {} lab: {} tier: {} verdict: {}\nscore: {}/{} ({:.1}%) pass_mark: {:.1}% required_floor: {}\ncontract_sha: {}\nsubmission_sha: {}\nevidence_sha: {}\n",
            self.mode(), self.lab_id, self.tier, pf(self.passed),
            self.earned_points, self.total_points, self.score * 100.0,
            self.pass_mark * 100.0, pf(self.required_floor_passed),
            self.contract_sha, self.submission_sha, self.evidence_sha,
        );
        for cl in &self.clauses {
            let req = if cl.required { "required" } else { "optional" };
            let hint = cl.hint.as_deref().unwrap_or("-");
            let _ = writeln!(
                out,
                "[{}] {} ({}) {}/{} pts [{req}] message: {} | hint: {hint}",
                cl.status.as_str(),
                cl.id,
                cl.behaviour_clause_id,
                cl.earned_points,
                cl.max_points,
                cl.message,
            );
        }
        out
    }
}

fn unsup(m: impl Into<String>) -> GradeError {
    GradeError::Unsupported(m.into())
}

fn check_supported(c: &GradingContract, public_only: bool) -> Result<u64, GradeError> {
    if !matches!(
        c.tier.as_str(),
        "practice" | "graded" | "browser_practice" | "graded_container"
    ) {
        return Err(unsup(format!("tier `{}`", c.tier)));
    }
    let prac = matches!(c.tier.as_str(), "practice" | "browser_practice");
    if let Some(cl) = c.clauses.iter().find(|cl| {
        !matches!(cl.visibility.as_str(), "public" | "private")
            || (prac && cl.visibility == "private")
    }) {
        return Err(unsup(format!(
            "clause `{}`: visibility `{}` in `{}` tier",
            cl.id, cl.visibility, c.tier
        )));
    }
    let total = c
        .clauses
        .iter()
        .filter(|cl| !public_only || cl.visibility == "public")
        .try_fold(0_u64, |a, cl| a.checked_add(cl.points))
        .ok_or_else(|| GradeError::Malformed("points overflow".into()))?;
    let msg = if public_only {
        "zero public clauses"
    } else {
        "zero graded clauses"
    };
    (total > 0).then_some(total).ok_or_else(|| unsup(msg))
}

pub fn judge_facts(
    c: &GradingContract,
    contract_sha: &str,
    submission_sha: &str,
    evidence_sha: &str,
    facts: &BTreeMap<String, bool>,
) -> Result<Verdict, GradeError> {
    judge_facts_with_options(
        c,
        contract_sha,
        submission_sha,
        evidence_sha,
        facts,
        GradeOptions::default(),
    )
}

pub fn judge_facts_with_options(
    c: &GradingContract,
    contract_sha: &str,
    submission_sha: &str,
    evidence_sha: &str,
    facts: &BTreeMap<String, bool>,
    opts: GradeOptions,
) -> Result<Verdict, GradeError> {
    let total_points = check_supported(c, opts.public_only)?;
    let (mut earned_points, mut required_floor_passed) = (0_u64, true);
    let mut clauses = Vec::new();
    for cl in c
        .clauses
        .iter()
        .filter(|cl| !opts.public_only || cl.visibility == "public")
    {
        let status = match facts.get(&cl.behaviour_clause_id) {
            Some(true) => ClauseStatus::Pass,
            Some(false) => ClauseStatus::Fail,
            None => ClauseStatus::NotRun,
        };
        let pts = if status == ClauseStatus::Pass {
            cl.points
        } else {
            0
        };
        earned_points += pts;
        required_floor_passed &= !cl.required || status == ClauseStatus::Pass;
        clauses.push(ClauseVerdict {
            id: cl.id.clone(),
            behaviour_clause_id: cl.behaviour_clause_id.clone(),
            status,
            earned_points: pts,
            max_points: cl.points,
            required: cl.required,
            message: cl.message.clone(),
            hint: cl.hint.clone(),
        });
    }
    let score = earned_points as f64 / total_points as f64;
    Ok(Verdict {
        lab_id: c.lab_id.clone(),
        tier: c.tier.clone(),
        public_only: opts.public_only,
        passed: required_floor_passed && score >= c.pass_mark,
        score,
        pass_mark: c.pass_mark,
        earned_points,
        total_points,
        required_floor_passed,
        contract_sha: contract_sha.into(),
        submission_sha: submission_sha.into(),
        evidence_sha: evidence_sha.into(),
        clauses,
    })
}

pub fn judge_contract(contract_yaml: &str, evidence_nt: &str) -> Result<Verdict, GradeError> {
    judge_contract_with_options(contract_yaml, evidence_nt, GradeOptions::default())
}

pub fn judge_contract_with_options(
    contract_yaml: &str,
    evidence_nt: &str,
    opts: GradeOptions,
) -> Result<Verdict, GradeError> {
    let c = parse_grading_contract(contract_yaml)?;
    check_supported(&c, opts.public_only)?;
    let (contract_sha, evidence_sha) =
        (contract_sha256(contract_yaml), contract_sha256(evidence_nt));
    let (sub_sha, facts) = validate_evidence_with_sha(evidence_nt, &c.lab_id, &contract_sha)?;
    judge_facts_with_options(&c, &contract_sha, &sub_sha, &evidence_sha, &facts, opts)
}
