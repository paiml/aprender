//! PVG-S4a: Facts-only Rust-code evidence emitter (`EvidenceBuilder`).
//!
//! Records per-case execution facts (`runStatus`, `exitCode`, `outputSha256`)
//! without emitting pass/fail verdict strings so the judge alone decides verdicts.

use std::collections::BTreeMap;

use provable_contracts::ontology::rdf::{iri_path, Graph, Term, RDF_TYPE};

use crate::{contract_sha256, GradeError, GRADE_NS};

fn iri(local: &str) -> String {
    format!("{GRADE_NS}{local}")
}

/// Execution outcome of a single test case observed by a runner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseStatus {
    /// Test case executed to completion within sandbox limits.
    Ran,
    /// Test case exceeded wall-clock timeout.
    TimedOut,
    /// Test case output exceeded the byte cap.
    OutputCapped,
    /// Starter or submission code failed to compile.
    CompileFailed,
    /// Test case attempted disallowed network I/O.
    NetworkBlocked,
}

impl CaseStatus {
    /// Canonical lowercase fact string emitted into RDF N-Triples.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ran => "ran",
            Self::TimedOut => "timed_out",
            Self::OutputCapped => "output_capped",
            Self::CompileFailed => "compile_failed",
            Self::NetworkBlocked => "network_blocked",
        }
    }
}

/// One observed execution fact for a behaviour clause (no verdict strings).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseFact {
    pub clause_id: String,
    pub status: CaseStatus,
    pub exit_code: i32,
    pub output_sha256: String,
}

/// Deterministic N-Triples evidence graph builder for runners (PVG-S4a).
#[derive(Debug, Clone)]
pub struct EvidenceBuilder {
    runner_name: String,
    runner_version: String,
    lab_id: String,
    contract_sha: String,
    submission_sha: String,
    limits_applied: bool,
    facts: BTreeMap<String, CaseFact>,
}

impl EvidenceBuilder {
    /// Start building an evidence graph for a lab run.
    pub fn new(
        runner_name: impl Into<String>,
        runner_version: impl Into<String>,
        lab_id: impl Into<String>,
        contract_sha: impl Into<String>,
        submission_sha: impl Into<String>,
        limits_applied: bool,
    ) -> Result<Self, GradeError> {
        let runner_name = runner_name.into();
        let runner_version = runner_version.into();
        let lab_id = lab_id.into();
        let contract_sha = contract_sha.into();
        let submission_sha = submission_sha.into();
        if runner_name.trim().is_empty()
            || runner_version.trim().is_empty()
            || lab_id.trim().is_empty()
        {
            return Err(GradeError::Malformed("empty runner or lab metadata".into()));
        }
        if !is_hex64(&contract_sha) || !is_hex64(&submission_sha) {
            return Err(GradeError::Malformed(
                "contract/submission sha must be 64 lowercase hex".into(),
            ));
        }
        Ok(Self {
            runner_name,
            runner_version,
            lab_id,
            contract_sha,
            submission_sha,
            limits_applied,
            facts: BTreeMap::new(),
        })
    }

    /// Record a single case execution fact, digesting `output` with SHA-256.
    pub fn record_case(
        &mut self,
        clause_id: impl Into<String>,
        status: CaseStatus,
        exit_code: i32,
        output: &str,
    ) -> Result<&mut Self, GradeError> {
        let clause_id = clause_id.into();
        if clause_id.trim().is_empty() {
            return Err(GradeError::Malformed("empty clause_id".into()));
        }
        if self.facts.contains_key(&clause_id) {
            return Err(GradeError::Malformed(format!(
                "duplicate clause_id `{clause_id}`"
            )));
        }
        let fact = CaseFact {
            clause_id: clause_id.clone(),
            status,
            exit_code,
            output_sha256: contract_sha256(output),
        };
        self.facts.insert(clause_id, fact);
        Ok(self)
    }

    /// Build the canonical RDF graph of facts (no PASS/FAIL verdict strings).
    pub fn build_graph(&self) -> Result<Graph, GradeError> {
        if self.facts.is_empty() {
            return Err(GradeError::EmptyEvidence);
        }
        let mut g = Graph::new();
        let root = iri_path("grade/evidence", &[&self.lab_id, &self.submission_sha]);
        g.insert(&root, RDF_TYPE, Term::iri(iri("EvidenceGraph")));
        g.insert(&root, iri("runnerName"), Term::string(&self.runner_name));
        g.insert(
            &root,
            iri("runnerVersion"),
            Term::string(&self.runner_version),
        );
        g.insert(&root, iri("labId"), Term::string(&self.lab_id));
        g.insert(&root, iri("contractSha"), Term::string(&self.contract_sha));
        g.insert(
            &root,
            iri("submissionSha"),
            Term::string(&self.submission_sha),
        );
        g.insert(
            &root,
            iri("limitsApplied"),
            Term::boolean(self.limits_applied),
        );

        for fact in self.facts.values() {
            let fnode = iri_path("grade/fact", &[&self.lab_id, &fact.clause_id]);
            g.insert(&root, iri("fact"), Term::iri(&fnode));
            g.insert(&fnode, iri("clauseId"), Term::string(&fact.clause_id));
            g.insert(&fnode, iri("runStatus"), Term::string(fact.status.as_str()));
            g.insert(
                &fnode,
                iri("exitCode"),
                Term::integer(u64::from(fact.exit_code.unsigned_abs())),
            );
            g.insert(
                &fnode,
                iri("exitCodeSigned"),
                Term::string(fact.exit_code.to_string()),
            );
            g.insert(
                &fnode,
                iri("outputSha256"),
                Term::string(&fact.output_sha256),
            );
        }
        Ok(g)
    }

    /// Emit deterministic sorted N-Triples for the recorded facts.
    pub fn to_ntriples(&self) -> Result<String, GradeError> {
        let g = self.build_graph()?;
        Ok(g.to_ntriples())
    }
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
