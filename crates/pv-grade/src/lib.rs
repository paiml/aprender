use std::collections::BTreeSet;

use provable_contracts::ontology::{ntriples, rdf::Graph};
use serde::{de::DeserializeOwned, Deserialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

mod artifact;
mod evidence;
mod format;
mod judge;
mod sandbox;
pub mod selftest;
mod validate;

pub use artifact::{artifact_to_ntriples, parse_artifact_to_rdf, ArtifactFormat};
pub use evidence::{CaseFact, CaseStatus, EvidenceBuilder};
pub use format::{format_verdict, VerdictFormat};
pub use judge::{
    judge_contract, judge_contract_with_options, judge_facts, judge_facts_with_options,
    ClauseStatus, ClauseVerdict, GradeOptions, Verdict,
};
pub use sandbox::{enforce_sandbox_limits, SandboxLimits, SandboxOutcome};
pub use selftest::{
    find_dead_clauses, render_selftest, run_selftest, run_selftest_with_eval, starter_compiles,
    InvariantResult, SelftestReceipt,
};
pub use validate::{
    check_grading_contract_against_behaviour, contract_graph, validate_evidence_graph,
};

pub const GRADING_CONTRACT_SHAPE_YAML: &str = include_str!("../shapes/grading-contract.yaml");
pub const EVIDENCE_GRAPH_SHAPE_YAML: &str = include_str!("../shapes/evidence-graph.yaml");
pub const GRADE_NS: &str = "https://ont.paiml.dev/v1alpha1/grade/";

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GradeError {
    #[error("malformed input: {0}")]
    Malformed(String),
    #[error("nothing judged: empty evidence graph")]
    EmptyEvidence,
    #[error("nothing judged: contract SHA mismatch (expected {0}, got {1})")]
    ContractShaMismatch(String, String),
    #[error("nothing judged: unsupported {0}")]
    Unsupported(String),
    #[error("shape violation: {0}")]
    ShapeViolation(String),
    #[error("orphan clause `{0}` references unknown behaviour clause `{1}`")]
    OrphanClause(String, String),
}

impl GradeError {
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Malformed(_) => 2,
            Self::EmptyEvidence | Self::ContractShaMismatch(_, _) | Self::Unsupported(_) => 3,
            Self::ShapeViolation(_) | Self::OrphanClause(_, _) => 1,
        }
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BehaviourClause {
    pub id: String,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BehaviourContract {
    pub lab_id: String,
    pub clauses: Vec<BehaviourClause>,
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct GradingClause {
    pub id: String,
    pub behaviour_clause_id: String,
    pub points: u64,
    pub required: bool,
    pub visibility: String,
    pub message: String,
    pub hint: Option<String>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GradingContract {
    pub lab_id: String,
    pub tier: String,
    pub pass_mark: f64,
    pub clauses: Vec<GradingClause>,
}

pub fn contract_sha256(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn from_yaml<T: DeserializeOwned>(yaml: &str) -> Result<T, GradeError> {
    serde_yaml::from_str(yaml).map_err(|e| GradeError::Malformed(e.to_string()))
}

fn uniq<'a, I: Iterator<Item = &'a str>>(items: I) -> Result<(), GradeError> {
    let mut seen = BTreeSet::new();
    for s in items {
        if s.trim().is_empty() || !seen.insert(s) {
            return Err(GradeError::Malformed(format!("invalid id `{s}`")));
        }
    }
    Ok(())
}

pub fn parse_behaviour_contract(yaml: &str) -> Result<BehaviourContract, GradeError> {
    let c: BehaviourContract = from_yaml(yaml)?;
    if c.lab_id.trim().is_empty() || c.clauses.is_empty() {
        return Err(GradeError::Malformed("empty lab_id or clauses".into()));
    }
    uniq(c.clauses.iter().map(|cl| cl.id.as_str()))?;
    Ok(c)
}

pub fn parse_grading_contract(yaml: &str) -> Result<GradingContract, GradeError> {
    let c: GradingContract = from_yaml(yaml)?;
    let ok_pm = c.pass_mark.is_finite() && (0.0..=1.0).contains(&c.pass_mark);
    if c.lab_id.trim().is_empty() || !ok_pm || c.clauses.is_empty() {
        return Err(GradeError::Malformed("invalid grading header".into()));
    }
    uniq(c.clauses.iter().map(|cl| cl.id.as_str()))?;
    uniq(c.clauses.iter().map(|cl| cl.behaviour_clause_id.as_str()))?;
    let sum = c
        .clauses
        .iter()
        .try_fold(0_u64, |a, cl| a.checked_add(cl.points));
    if sum.unwrap_or(0) == 0 || c.clauses.iter().any(|cl| cl.message.trim().is_empty()) {
        return Err(GradeError::Malformed(
            "invalid clauses or zero points".into(),
        ));
    }
    Ok(c)
}

pub fn parse_evidence_ntriples(nt: &str) -> Result<Graph, GradeError> {
    let g = ntriples::parse(nt).map_err(GradeError::Malformed)?;
    if g.is_empty() {
        Err(GradeError::EmptyEvidence)
    } else {
        Ok(g)
    }
}
