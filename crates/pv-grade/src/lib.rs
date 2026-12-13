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
}

impl GradeError {
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Malformed(_) => 2,
            Self::EmptyEvidence | Self::ContractShaMismatch(_, _) => 3,
            Self::ShapeViolation(_) | Self::OrphanClause(_, _) => 1,
        }
    }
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
}
#[derive(Debug, Clone, Deserialize)]
pub struct GradingContract {
    pub lab_id: String,
    pub tier: String,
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
    validate_shape(
        &contract_graph(&c),
        "grading-contract",
        GRADING_CONTRACT_SHAPE_YAML,
    )?;
    Ok(c)
}

fn known_clauses(
    behaviour_yaml: &str,
    expected_lab_id: &str,
) -> Result<BTreeSet<String>, GradeError> {
    if let Ok(b) = serde_yaml::from_str::<BehaviourContract>(behaviour_yaml) {
        if expected_lab_id != b.lab_id {
            return Err(GradeError::ShapeViolation(format!(
                "lab_id mismatch: {expected_lab_id} != {}",
                b.lab_id
            )));
        }
        return Ok(b.clauses.into_iter().map(|c| c.id).collect());
    }
    let c = provable_contracts::schema::parse_contract_str(behaviour_yaml)
        .map_err(|e| GradeError::Malformed(e.to_string()))?;
    let known: BTreeSet<String> = c
        .requires
        .into_iter()
        .chain(c.ensures)
        .map(|cl| cl.id)
        .chain(c.proof_obligations.into_iter().filter_map(|po| po.id))
        .chain(c.falsification_tests.into_iter().map(|ft| ft.id))
        .chain(c.type_invariants.into_iter().map(|ti| ti.name))
        .chain(c.equations.into_keys())
        .filter(|id| !id.trim().is_empty())
        .collect();
    if known.is_empty() {
        return Err(GradeError::Malformed(
            "behaviour contract defines no clauses".into(),
        ));
    }
    Ok(known)
}

pub fn check_grading_contract_against_behaviour(
    grading_yaml: &str,
    behaviour_yaml: &str,
) -> Result<GradingContract, GradeError> {
    let g = parse_grading(grading_yaml)?;
    let known = known_clauses(behaviour_yaml, &g.lab_id)?;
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

fn score_evidence(g: &Graph, focus: &Term, c: &GradingContract) -> GradeVerdict {
    let mut facts = BTreeMap::new();
    let (cid_p, ok_p) = (iri("clauseId"), iri("passed"));
    for f in g.objects_of(focus, &iri("fact")) {
        if let Some(cid) = lit(g, f, &cid_p, XSD_STRING) {
            let ok = lit(g, f, &ok_p, XSD_BOOLEAN) == Some("true");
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

pub fn check_evidence_against_contract(
    evidence_nt: &str,
    grading_yaml: &str,
) -> Result<GradeVerdict, GradeError> {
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
    Ok(score_evidence(&g, focus, &c))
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
        assert!(!ev(fx!("evidence_hostile.nt")).expect("verdict").passed);
    }

    #[test]
    fn kernel_contract_clauses_and_lab_tiers_validate_and_reject_orphan() {
        const KERNEL_YAML: &str = r#"
metadata:
  version: 1.0.0
  created: '2026-02-18'
  author: PAIML Engineering
  description: Softmax kernel contract
requires:
  - {id: PRE-1, statement: non-empty finite input, formal_status: prose}
ensures:
  - {id: POST-1, statement: output sums to 1, formal_status: prose}
equations:
  softmax:
    formula: "sigma(x)_i = exp(x_i) / sum(exp(x))"
proof_obligations:
  - {id: OB-1, type: invariant, property: sum equals 1}
  - {id: SM54B5-PRE-001, type: precondition, property: finite input}
falsification_tests:
  - {id: FALSIFY-1, rule: sum equals 1, prediction: ok, if_fails: drift}
type_invariants:
  - {name: ValidProb, type: ProbVec, predicate: "!self.is_empty()"}
"#;
        for tier in ["browser_practice", "graded_container"] {
            let g = format!(
                "lab_id: softmax-lab\ntier: {tier}\npass_mark: 0.8\nclauses:\n\
                 - {{id: g1, behaviour_clause_id: PRE-1, points: 25, required: true, visibility: public, message: m}}\n\
                 - {{id: g2, behaviour_clause_id: POST-1, points: 25, required: true, visibility: public, message: m}}\n\
                 - {{id: g3, behaviour_clause_id: OB-1, points: 25, required: true, visibility: public, message: m}}\n\
                 - {{id: g4, behaviour_clause_id: FALSIFY-1, points: 25, required: true, visibility: public, message: m}}\n\
                 - {{id: g5, behaviour_clause_id: softmax, points: 0, required: false, visibility: public, message: m}}\n\
                 - {{id: g6, behaviour_clause_id: ValidProb, points: 0, required: false, visibility: public, message: m}}\n"
            );
            assert_eq!(
                check_grading_contract_against_behaviour(&g, KERNEL_YAML)
                    .expect("kernel contract")
                    .clauses
                    .len(),
                6
            );
        }
        let orphan = "lab_id: softmax-lab\ntier: graded_container\npass_mark: 0.8\nclauses:\n\
            - {id: g1, behaviour_clause_id: c999, points: 100, required: true, visibility: public, message: m}\n";
        let e = check_grading_contract_against_behaviour(orphan, KERNEL_YAML).expect_err("orphan");
        assert_eq!(
            (e.exit_code(), e),
            (1, GradeError::OrphanClause("g1".into(), "c999".into()))
        );
    }
}
