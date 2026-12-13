use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use provable_contracts::ontology::ntriples;
use provable_contracts::ontology::rdf::{Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_STRING};
use provable_contracts::ontology::shapes::{parse_shapes_str, validate};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

pub const GRADING_CONTRACT_SHAPE_YAML: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/shapes/grading-contract.yaml"
));
pub const EVIDENCE_GRAPH_SHAPE_YAML: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/shapes/evidence-graph.yaml"
));
pub const GRADE_NS: &str = "https://ont.paiml.dev/v1alpha1/grade/";

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GradeError {
    #[error("malformed input: {0}")]
    Malformed(String),
    #[error("nothing judged: empty evidence graph")]
    EmptyEvidence,
    #[error("nothing judged: contract SHA mismatch (expected {0}, got {1})")]
    ContractShaMismatch(String, String),
    #[error("shape violation: {0}")]
    ShapeViolation(String),
    #[error("orphan clause `{0}` references unknown behaviour clause `{1}`")]
    OrphanClause(String, String),
    #[error("nothing judged: unsupported clause `{0}` kind `{1}`")]
    UnsupportedClause(String, String),
}

impl GradeError {
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Malformed(_) => 2,
            Self::EmptyEvidence
            | Self::ContractShaMismatch(_, _)
            | Self::UnsupportedClause(_, _) => 3,
            Self::ShapeViolation(_) | Self::OrphanClause(_, _) => 1,
        }
    }
}

fn default_pass_mark() -> f64 {
    0.8
}

#[derive(Debug, Clone, Deserialize)]
pub struct BehaviourClause {
    pub id: String,
}
#[derive(Debug, Clone, Deserialize)]
pub struct BehaviourContract {
    pub lab_id: String,
    pub clauses: Vec<BehaviourClause>,
}
#[derive(Debug, Clone, Deserialize)]
pub struct GradingClause {
    pub id: String,
    pub behaviour_clause_id: String,
    pub points: u64,
    pub required: bool,
    pub visibility: String,
    pub message: String,
    pub hint: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
}
#[derive(Debug, Clone, Deserialize)]
pub struct GradingContract {
    pub lab_id: String,
    pub tier: String,
    #[serde(default = "default_pass_mark")]
    pub pass_mark: f64,
    pub clauses: Vec<GradingClause>,
}
#[derive(Debug, Clone, PartialEq)]
pub struct GradeVerdict {
    pub passed: bool,
    pub earned_points: u64,
    pub total_points: u64,
    pub score: f64,
    pub failed_clauses: Vec<String>,
}

#[must_use]
pub fn contract_sha256(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .fold(String::with_capacity(64), |mut h, b| {
            let _ = write!(h, "{b:02x}");
            h
        })
}

fn iri(local: &str) -> String {
    format!("{GRADE_NS}{local}")
}

fn contract_graph(c: &GradingContract) -> Graph {
    let mut g = Graph::new();
    let s = format!("{GRADE_NS}contract/{}", c.lab_id);
    g.insert(&s, RDF_TYPE, Term::iri(iri("GradingContract")));
    g.insert(&s, iri("labId"), Term::string(&c.lab_id));
    g.insert(&s, iri("tier"), Term::string(&c.tier));
    g.insert(&s, iri("passMark"), Term::double(c.pass_mark));
    for cl in &c.clauses {
        let ci = format!("{GRADE_NS}clause/{}/{}", c.lab_id, cl.id);
        g.insert(&s, iri("clause"), Term::iri(&ci));
        g.insert(&ci, iri("clauseId"), Term::string(&cl.id));
        g.insert(
            &ci,
            iri("behaviourClauseId"),
            Term::string(&cl.behaviour_clause_id),
        );
        g.insert(&ci, iri("points"), Term::integer(cl.points));
        g.insert(&ci, iri("required"), Term::boolean(cl.required));
        g.insert(&ci, iri("visibility"), Term::string(&cl.visibility));
        g.insert(&ci, iri("message"), Term::string(&cl.message));
        if let Some(h) = &cl.hint {
            g.insert(&ci, iri("hint"), Term::string(h));
        }
    }
    g
}

fn validate_shape(g: &Graph, stem: &str, yaml: &str) -> Result<(), GradeError> {
    let r = validate(
        g,
        &parse_shapes_str(stem, yaml).map_err(GradeError::Malformed)?,
    );
    if r.focus_nodes_n == 0 {
        return Err(GradeError::EmptyEvidence);
    }
    if !r.conforms() {
        let m: Vec<&str> = r.results.iter().map(|x| x.message.as_str()).collect();
        return Err(GradeError::ShapeViolation(m.join("; ")));
    }
    Ok(())
}

fn parse_grading(yaml: &str) -> Result<GradingContract, GradeError> {
    let c: GradingContract =
        serde_yaml::from_str(yaml).map_err(|e| GradeError::Malformed(e.to_string()))?;
    if !c.pass_mark.is_finite() || c.pass_mark <= 0.0 || c.pass_mark > 1.0 {
        return Err(GradeError::Malformed(format!(
            "pass_mark must be finite in (0.0, 1.0], got {}",
            c.pass_mark
        )));
    }
    if let Some(bad) = c
        .clauses
        .iter()
        .find(|cl| matches!(cl.kind.as_deref(), Some(k) if k != "fact"))
    {
        return Err(GradeError::UnsupportedClause(
            bad.id.clone(),
            bad.kind.clone().unwrap_or_default(),
        ));
    }
    validate_shape(
        &contract_graph(&c),
        "grading-contract",
        GRADING_CONTRACT_SHAPE_YAML,
    )?;
    Ok(c)
}

pub fn check_grading_contract_against_behaviour(
    grading_yaml: &str,
    behaviour_yaml: &str,
) -> Result<GradingContract, GradeError> {
    let g = parse_grading(grading_yaml)?;
    let b: BehaviourContract =
        serde_yaml::from_str(behaviour_yaml).map_err(|e| GradeError::Malformed(e.to_string()))?;
    if g.lab_id != b.lab_id {
        return Err(GradeError::ShapeViolation(format!(
            "lab_id mismatch: {} != {}",
            g.lab_id, b.lab_id
        )));
    }
    let known: BTreeSet<&str> = b.clauses.iter().map(|c| c.id.as_str()).collect();
    if let Some(bad) = g
        .clauses
        .iter()
        .find(|c| !known.contains(c.behaviour_clause_id.as_str()))
    {
        return Err(GradeError::OrphanClause(
            bad.id.clone(),
            bad.behaviour_clause_id.clone(),
        ));
    }
    Ok(g)
}

fn lit<'a>(g: &'a Graph, s: &Term, p: &str, dt: &str) -> Option<&'a str> {
    g.objects_of(s, p)
        .into_iter()
        .find_map(|t| t.as_literal().filter(|(_, d)| *d == dt).map(|(v, _)| v))
}

impl GradeVerdict {
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        i32::from(!self.passed)
    }
}

fn score_evidence(g: &Graph, focus: &Term, c: &GradingContract) -> GradeVerdict {
    let mut facts = BTreeMap::new();
    let (cid_p, ok_p, st_p) = (iri("clauseId"), iri("passed"), iri("status"));
    for f in g.objects_of(focus, &iri("fact")) {
        if let Some(cid) = lit(g, f, &cid_p, XSD_STRING) {
            let not_run = lit(g, f, &st_p, XSD_STRING) == Some("NOT_RUN");
            let ok = !not_run && lit(g, f, &ok_p, XSD_BOOLEAN) == Some("true");
            facts
                .entry(cid.to_string())
                .and_modify(|p: &mut bool| *p &= ok)
                .or_insert(ok);
        }
    }
    let (mut earned, mut total, mut req_ok, mut failed) = (0_u64, 0_u64, true, Vec::new());
    for cl in &c.clauses {
        total += cl.points;
        if facts.get(&cl.behaviour_clause_id).copied().unwrap_or(false) {
            earned += cl.points;
        } else {
            failed.push(cl.behaviour_clause_id.clone());
            req_ok &= !cl.required;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let score = if total > 0 {
        earned as f64 / total as f64
    } else {
        0.0
    };
    GradeVerdict {
        passed: req_ok && score >= c.pass_mark,
        earned_points: earned,
        total_points: total,
        score,
        failed_clauses: failed,
    }
}

#[must_use]
pub fn render_text(verdict: &GradeVerdict, contract: &GradingContract) -> String {
    let mut out = String::new();
    let status = if verdict.passed { "PASS" } else { "FAIL" };
    let _ = writeln!(
        out,
        "{status} lab={} score={:.4} ({}/{}) pass_mark={:.4}",
        contract.lab_id,
        verdict.score,
        verdict.earned_points,
        verdict.total_points,
        contract.pass_mark,
    );
    for failed_id in &verdict.failed_clauses {
        if let Some(cl) = contract
            .clauses
            .iter()
            .find(|c| c.behaviour_clause_id == *failed_id)
        {
            match &cl.hint {
                Some(h) => {
                    let _ = writeln!(
                        out,
                        "  FAIL {} ({}): {} (hint: {h})",
                        cl.id, cl.behaviour_clause_id, cl.message
                    );
                }
                None => {
                    let _ = writeln!(
                        out,
                        "  FAIL {} ({}): {}",
                        cl.id, cl.behaviour_clause_id, cl.message
                    );
                }
            }
        } else {
            let _ = writeln!(out, "  FAIL ({failed_id})");
        }
    }
    out
}

pub fn judge_evidence(
    evidence_nt: &str,
    grading_yaml: &str,
) -> Result<(GradingContract, GradeVerdict), GradeError> {
    let c = parse_grading(grading_yaml)?;
    let g = ntriples::parse(evidence_nt).map_err(GradeError::Malformed)?;
    if g.is_empty() {
        return Err(GradeError::EmptyEvidence);
    }
    validate_shape(&g, "evidence-graph", EVIDENCE_GRAPH_SHAPE_YAML)?;
    let nodes = g.instances_of(&iri("EvidenceGraph"));
    let focus = nodes.first().ok_or(GradeError::EmptyEvidence)?;
    let sval = |p| lit(&g, focus, &iri(p), XSD_STRING).unwrap_or_default();
    let (exp_sha, got_sha) = (contract_sha256(grading_yaml), sval("contractSha"));
    if got_sha != exp_sha {
        return Err(GradeError::ContractShaMismatch(exp_sha, got_sha.into()));
    }
    if sval("labId") != c.lab_id {
        return Err(GradeError::ShapeViolation(format!(
            "lab_id mismatch: {} != {}",
            sval("labId"),
            c.lab_id
        )));
    }
    let verdict = score_evidence(&g, focus, &c);
    Ok((c, verdict))
}

pub fn check_evidence_against_contract(
    evidence_nt: &str,
    grading_yaml: &str,
) -> Result<GradeVerdict, GradeError> {
    judge_evidence(evidence_nt, grading_yaml).map(|(_, v)| v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use provable_contracts::ontology::shapes::Report;
    macro_rules! fx {
        ($n:literal) => {
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/", $n))
        };
    }
    const GC: &str = fx!("grading_contract.yaml");
    const BC: &str = fx!("behaviour_contract.yaml");
    fn ev(nt: &str) -> Result<GradeVerdict, GradeError> {
        check_evidence_against_contract(nt, GC)
    }
    fn gc(y: &str) -> Result<GradingContract, GradeError> {
        check_grading_contract_against_behaviour(y, BC)
    }
    fn val_ev(nt: &str) -> Report {
        let s = parse_shapes_str("evidence-graph", EVIDENCE_GRAPH_SHAPE_YAML).expect("shape");
        validate(&ntriples::parse(nt).expect("nt"), &s)
    }

    #[test]
    fn embedded_shapes_parse_cleanly() {
        let (a, b) = (GRADING_CONTRACT_SHAPE_YAML, EVIDENCE_GRAPH_SHAPE_YAML);
        assert_eq!(
            parse_shapes_str("grading-contract", a).expect("gc").len(),
            1
        );
        assert_eq!(parse_shapes_str("evidence-graph", b).expect("eg").len(), 1);
    }

    #[test]
    fn valid_contract_and_pass_fail_evidence_validate() {
        assert_eq!(gc(GC).expect("valid").clauses.len(), 3);
        let p = ev(fx!("evidence_pass.nt")).expect("pass");
        assert!(p.passed && p.earned_points == 100 && p.failed_clauses.is_empty());
        assert!(!ev(fx!("evidence_fail.nt")).expect("fail").passed);
    }

    #[test]
    fn g5_orphan_clause_fails_closed_naming_c999() {
        let e = gc(fx!("grading_contract_orphan.yaml")).expect_err("orphan");
        assert_eq!((e.exit_code(), e.to_string().contains("c999")), (1, true));
        assert_eq!(e, GradeError::OrphanClause("g1".into(), "c999".into()));
    }

    #[test]
    fn p2_sha_mismatch_fails_closed() {
        let e = ev(fx!("evidence_sha_mismatch.nt")).expect_err("sha");
        assert_eq!(e.exit_code(), 3);
        assert!(matches!(e, GradeError::ContractShaMismatch(_, _)));
    }

    #[test]
    fn p1_empty_evidence_returns_empty_evidence_and_zero_focus_nodes() {
        assert_eq!(val_ev(fx!("evidence_empty.nt")).focus_nodes_n, 0);
        let e = ev(fx!("evidence_empty.nt")).expect_err("empty");
        assert_eq!((e.exit_code(), e), (3, GradeError::EmptyEvidence));
    }

    #[test]
    fn hostile_evidence_shape_validates_without_accepting_literal_pass() {
        let r = val_ev(fx!("evidence_hostile.nt"));
        assert!(r.conforms() && r.focus_nodes_n == 1, "{:?}", r.results);
        let v = ev(fx!("evidence_hostile.nt")).expect("verdict");
        assert!(!v.passed);
        assert_eq!(v.exit_code(), 1);
    }

    fn base_evidence(sha: &str, facts_nt: &str) -> String {
        format!(
            "<https://ont.paiml.dev/v1alpha1/grade/ev/t> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <https://ont.paiml.dev/v1alpha1/grade/EvidenceGraph> .\n\
             <https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/runnerName> \"pv-runner\" .\n\
             <https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/runnerVersion> \"0.1.0\" .\n\
             <https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/labId> \"lab-01\" .\n\
             <https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/contractSha> \"{sha}\" .\n\
             <https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/submissionSha> \"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\" .\n\
             <https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/limitsApplied> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n\
             {facts_nt}"
        )
    }

    #[test]
    fn p4_required_floor_fails_even_when_score_exceeds_pass_mark() {
        let contract = "lab_id: lab-01\ntier: graded\nclauses:\n\
            - {id: g1, behaviour_clause_id: c1, points: 10, required: true, visibility: public, message: \"must build\", hint: \"fix compile\"}\n\
            - {id: g2, behaviour_clause_id: c2, points: 90, required: false, visibility: public, message: \"tests failed\"}\n";
        let sha = contract_sha256(contract);
        let facts = "<https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/fact> <https://ont.paiml.dev/v1alpha1/grade/fact/1> .\n\
            <https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/fact> <https://ont.paiml.dev/v1alpha1/grade/fact/2> .\n\
            <https://ont.paiml.dev/v1alpha1/grade/fact/1> <https://ont.paiml.dev/v1alpha1/grade/clauseId> \"c1\" .\n\
            <https://ont.paiml.dev/v1alpha1/grade/fact/1> <https://ont.paiml.dev/v1alpha1/grade/passed> \"false\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n\
            <https://ont.paiml.dev/v1alpha1/grade/fact/2> <https://ont.paiml.dev/v1alpha1/grade/clauseId> \"c2\" .\n\
            <https://ont.paiml.dev/v1alpha1/grade/fact/2> <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n";
        let (c, v) = judge_evidence(&base_evidence(&sha, facts), contract).expect("verdict");
        assert!((c.pass_mark - 0.8).abs() < f64::EPSILON);
        assert_eq!((v.earned_points, v.total_points, v.score), (90, 100, 0.9));
        assert!(!v.passed);
        assert_eq!(v.exit_code(), 1);
    }

    #[test]
    fn p8_unsupported_clause_kind_exits_3_naming_clause_id() {
        let contract = "lab_id: lab-01\ntier: graded\nclauses:\n\
            - {id: g_custom, behaviour_clause_id: c1, points: 100, required: true, visibility: public, message: \"custom\", kind: \"sparql_custom\"}\n";
        let err = check_evidence_against_contract(fx!("evidence_empty.nt"), contract)
            .expect_err("unsupported");
        assert_eq!(err.exit_code(), 3);
        assert!(matches!(err, GradeError::UnsupportedClause(_, _)));
        assert!(err.to_string().contains("g_custom"), "{err}");
    }

    #[test]
    fn not_run_status_is_never_credited_and_invalid_pass_mark_refused() {
        let sha = contract_sha256(GC);
        let facts = "<https://ont.paiml.dev/v1alpha1/grade/ev/t> <https://ont.paiml.dev/v1alpha1/grade/fact> <https://ont.paiml.dev/v1alpha1/grade/fact/1> .\n\
            <https://ont.paiml.dev/v1alpha1/grade/fact/1> <https://ont.paiml.dev/v1alpha1/grade/clauseId> \"c1\" .\n\
            <https://ont.paiml.dev/v1alpha1/grade/fact/1> <https://ont.paiml.dev/v1alpha1/grade/status> \"NOT_RUN\" .\n\
            <https://ont.paiml.dev/v1alpha1/grade/fact/1> <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n";
        let v = check_evidence_against_contract(&base_evidence(&sha, facts), GC).expect("verdict");
        assert!(!v.passed);
        assert_eq!(v.earned_points, 0);
        assert_eq!(v.failed_clauses, vec!["c1", "c2", "c3"]);

        for bad_pm in ["0.0", "1.5", ".nan"] {
            let bad = format!("lab_id: lab-01\ntier: graded\npass_mark: {bad_pm}\nclauses: []\n");
            let e = check_evidence_against_contract(fx!("evidence_empty.nt"), &bad)
                .expect_err("bad pass_mark");
            assert_eq!(e.exit_code(), 2, "{bad_pm}: {e}");
        }
    }

    #[test]
    fn render_text_is_deterministic_and_shows_failed_messages_and_hints() {
        let (c, v_fail) = judge_evidence(fx!("evidence_fail.nt"), GC).expect("fail");
        let a = render_text(&v_fail, &c);
        let b = render_text(&v_fail, &c);
        assert_eq!(a, b);
        assert!(
            a.starts_with("FAIL lab=lab-01 score=0.4000 (40/100)"),
            "{a}"
        );
        assert!(
            a.contains("unit tests failed (hint: check test output)"),
            "{a}"
        );
        assert!(a.contains("edge cases failed"), "{a}");

        let (c_pass, v_pass) = judge_evidence(fx!("evidence_pass.nt"), GC).expect("pass");
        let p = render_text(&v_pass, &c_pass);
        assert_eq!(
            p,
            "PASS lab=lab-01 score=1.0000 (100/100) pass_mark=0.8000\n"
        );
    }
}
