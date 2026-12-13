pub mod selftest;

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

pub(crate) fn parse_grading(yaml: &str) -> Result<GradingContract, GradeError> {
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

fn single_lit<'a>(
    g: &'a Graph,
    s: &Term,
    p: &str,
    dt: &str,
) -> Result<Option<&'a str>, GradeError> {
    let mut vals = g
        .objects_of(s, p)
        .into_iter()
        .filter_map(|t| t.as_literal().filter(|(_, d)| *d == dt).map(|(v, _)| v));
    let first = vals.next();
    if vals.next().is_some() {
        return Err(GradeError::Malformed(format!(
            "duplicate `{p}` literal on {s:?}"
        )));
    }
    Ok(first)
}

impl GradeVerdict {
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        i32::from(!self.passed)
    }
}

fn collect_facts(g: &Graph, focus: &Term) -> Result<BTreeMap<String, bool>, GradeError> {
    let mut facts = BTreeMap::new();
    let (cid_p, ok_p, st_p) = (iri("clauseId"), iri("passed"), iri("status"));
    for f in g.objects_of(focus, &iri("fact")) {
        let cid = single_lit(g, f, &cid_p, XSD_STRING)?.ok_or_else(|| {
            GradeError::Malformed(format!("missing grade:clauseId literal on {f:?}"))
        })?;
        let not_run = single_lit(g, f, &st_p, XSD_STRING)? == Some("NOT_RUN");
        let ok = match single_lit(g, f, &ok_p, XSD_BOOLEAN)? {
            Some("true") => !not_run,
            Some("false") => false,
            other => {
                return Err(GradeError::Malformed(format!(
                    "invalid grade:passed literal for `{cid}`: {other:?}"
                )));
            }
        };
        facts
            .entry(cid.to_string())
            .and_modify(|p: &mut bool| *p &= ok)
            .or_insert(ok);
    }
    Ok(facts)
}

fn score_evidence(
    g: &Graph,
    focus: &Term,
    c: &GradingContract,
) -> Result<GradeVerdict, GradeError> {
    if !c.pass_mark.is_finite() || c.pass_mark <= 0.0 || c.pass_mark > 1.0 {
        return Err(GradeError::Malformed(format!(
            "pass_mark must be finite in (0.0, 1.0], got {}",
            c.pass_mark
        )));
    }
    let facts = collect_facts(g, focus)?;
    let (mut earned, mut total, mut req_ok, mut failed) = (0_u64, 0_u64, true, Vec::new());
    for cl in &c.clauses {
        total = total
            .checked_add(cl.points)
            .ok_or_else(|| GradeError::Malformed("total points overflow".into()))?;
        if facts.get(&cl.behaviour_clause_id).copied().unwrap_or(false) {
            earned += cl.points;
        } else {
            failed.push(cl.behaviour_clause_id.clone());
            req_ok &= !cl.required;
        }
    }
    if total == 0 {
        return Err(GradeError::Malformed(
            "grading contract defines zero total points".into(),
        ));
    }
    #[allow(clippy::cast_precision_loss)]
    let score = earned as f64 / total as f64;
    Ok(GradeVerdict {
        passed: req_ok && score >= c.pass_mark,
        earned_points: earned,
        total_points: total,
        score,
        failed_clauses: failed,
    })
}

#[must_use]
pub fn render_text(verdict: &GradeVerdict, contract: &GradingContract) -> String {
    render(verdict, contract, GradeFormat::Text, false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradeFormat {
    Text,
    Json,
    Coursera,
    Edx,
}

impl std::str::FromStr for GradeFormat {
    type Err = GradeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "text" => Ok(Self::Text),
            "json" => Ok(Self::Json),
            "coursera" => Ok(Self::Coursera),
            "edx" => Ok(Self::Edx),
            _ => Err(GradeError::Malformed(format!(
                "unsupported format `{s}` (supported: text, json, coursera, edx)"
            ))),
        }
    }
}

pub fn filter_contract_for_visibility(
    contract: &GradingContract,
    public_only: bool,
) -> Result<GradingContract, GradeError> {
    if !public_only {
        return Ok(contract.clone());
    }
    let clauses: Vec<GradingClause> = contract
        .clauses
        .iter()
        .filter(|cl| cl.visibility == "public")
        .cloned()
        .collect();
    if clauses.is_empty() {
        return Err(GradeError::EmptyEvidence);
    }
    Ok(GradingContract {
        clauses,
        ..contract.clone()
    })
}

fn failed_clauses_for<'a>(
    verdict: &GradeVerdict,
    contract: &'a GradingContract,
) -> Vec<&'a GradingClause> {
    verdict
        .failed_clauses
        .iter()
        .filter_map(|id| {
            contract
                .clauses
                .iter()
                .find(|c| c.behaviour_clause_id == *id)
        })
        .collect()
}

fn feedback_string(failed: &[&GradingClause], passed: bool) -> String {
    if failed.is_empty() {
        return if passed { "Passed" } else { "Failed" }.into();
    }
    failed
        .iter()
        .map(|cl| match &cl.hint {
            Some(h) => format!(
                "{} ({}): {} (hint: {h})",
                cl.id, cl.behaviour_clause_id, cl.message
            ),
            None => format!("{} ({}): {}", cl.id, cl.behaviour_clause_id, cl.message),
        })
        .collect::<Vec<_>>()
        .join("; ")
}

#[must_use]
pub fn render(
    verdict: &GradeVerdict,
    contract: &GradingContract,
    format: GradeFormat,
    public_only: bool,
) -> String {
    let mode = if public_only { "PRACTICE" } else { "GRADED" };
    let failed = failed_clauses_for(verdict, contract);
    if format == GradeFormat::Text {
        let mut out = String::new();
        let prefix = if public_only { "PRACTICE " } else { "" };
        let status = if verdict.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "{prefix}{status} lab={} score={:.4} ({}/{}) pass_mark={:.4}",
            contract.lab_id,
            verdict.score,
            verdict.earned_points,
            verdict.total_points,
            contract.pass_mark
        );
        for id in &verdict.failed_clauses {
            match contract
                .clauses
                .iter()
                .find(|c| c.behaviour_clause_id == *id)
            {
                Some(cl) => {
                    let h = cl
                        .hint
                        .as_deref()
                        .map_or(String::new(), |x| format!(" (hint: {x})"));
                    let _ = writeln!(
                        out,
                        "  FAIL {} ({}): {}{h}",
                        cl.id, cl.behaviour_clause_id, cl.message
                    );
                }
                None => {
                    let _ = writeln!(out, "  FAIL ({id})");
                }
            }
        }
        return out;
    }
    let val = match format {
        GradeFormat::Text => unreachable!(),
        GradeFormat::Json => {
            let items: Vec<_> = failed
                .iter()
                .map(|cl| serde_json::json!({"id": cl.id, "behaviour_clause_id": cl.behaviour_clause_id, "message": cl.message, "hint": cl.hint}))
                .collect();
            serde_json::json!({
                "mode": mode, "public_only": public_only, "lab_id": contract.lab_id, "tier": contract.tier,
                "passed": verdict.passed, "score": verdict.score, "earned_points": verdict.earned_points,
                "total_points": verdict.total_points, "pass_mark": contract.pass_mark, "failed_clauses": items
            })
        }
        GradeFormat::Coursera => serde_json::json!({
            "fractionalScore": verdict.score, "score": verdict.score, "passed": verdict.passed, "mode": mode,
            "lab_id": contract.lab_id, "earned_points": verdict.earned_points, "total_points": verdict.total_points,
            "feedback": feedback_string(&failed, verdict.passed)
        }),
        GradeFormat::Edx => serde_json::json!({
            "correct": verdict.passed, "score": verdict.score, "mode": mode, "lab_id": contract.lab_id,
            "earned_points": verdict.earned_points, "total_points": verdict.total_points,
            "msg": feedback_string(&failed, verdict.passed)
        }),
    };
    format!(
        "{}\n",
        serde_json::to_string(&val).unwrap_or_else(|_| "{}".into())
    )
}

pub fn judge_evidence_with_options(
    evidence_nt: &str,
    grading_yaml: &str,
    public_only: bool,
) -> Result<(GradingContract, GradeVerdict), GradeError> {
    let full = parse_grading(grading_yaml)?;
    let c = filter_contract_for_visibility(&full, public_only)?;
    let g = ntriples::parse(evidence_nt).map_err(GradeError::Malformed)?;
    if g.is_empty() {
        return Err(GradeError::EmptyEvidence);
    }
    validate_shape(&g, "evidence-graph", EVIDENCE_GRAPH_SHAPE_YAML)?;
    let nodes = g.instances_of(&iri("EvidenceGraph"));
    if nodes.is_empty() {
        return Err(GradeError::EmptyEvidence);
    }
    if nodes.len() > 1 {
        return Err(GradeError::ShapeViolation(format!(
            "expected exactly 1 EvidenceGraph node, found {}",
            nodes.len()
        )));
    }
    let focus = &nodes[0];
    let sval = |p: &str| -> Result<&str, GradeError> {
        single_lit(&g, focus, &iri(p), XSD_STRING)?
            .ok_or_else(|| GradeError::Malformed(format!("missing `{p}` literal")))
    };
    let (exp_sha, got_sha) = (contract_sha256(grading_yaml), sval("contractSha")?);
    if got_sha != exp_sha {
        return Err(GradeError::ContractShaMismatch(exp_sha, got_sha.into()));
    }
    let got_lab = sval("labId")?;
    if got_lab != c.lab_id {
        return Err(GradeError::ShapeViolation(format!(
            "lab_id mismatch: {got_lab} != {}",
            c.lab_id
        )));
    }
    let verdict = score_evidence(&g, focus, &c)?;
    Ok((c, verdict))
}

pub fn judge_evidence(
    evidence_nt: &str,
    grading_yaml: &str,
) -> Result<(GradingContract, GradeVerdict), GradeError> {
    judge_evidence_with_options(evidence_nt, grading_yaml, false)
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

    #[test]
    fn p6_public_only_excludes_private_clauses_and_recomputes_score() {
        let (c, v) =
            judge_evidence_with_options(fx!("evidence_fail.nt"), GC, true).expect("public");
        assert_eq!((v.earned_points, v.total_points, v.passed), (40, 80, false));
        assert!(!v.failed_clauses.contains(&"c3".to_string()));
        for fmt in [
            GradeFormat::Text,
            GradeFormat::Json,
            GradeFormat::Coursera,
            GradeFormat::Edx,
        ] {
            let out = render(&v, &c, fmt, true);
            assert!(out.contains("PRACTICE"), "{fmt:?}: {out}");
            for secret in ["g3", "c3", "edge cases failed"] {
                assert!(!out.contains(secret), "{fmt:?} leaked {secret}: {out}");
            }
        }
        let all_priv = "lab_id: lab-01\ntier: graded\nclauses:\n\
            - {id: g3, behaviour_clause_id: c3, points: 100, required: true, visibility: private, message: \"secret\"}\n";
        let e = judge_evidence_with_options(fx!("evidence_pass.nt"), all_priv, true)
            .expect_err("empty");
        assert_eq!((e.exit_code(), e), (3, GradeError::EmptyEvidence));
    }

    #[test]
    fn p7_json_coursera_edx_preserve_verdict_and_are_deterministic() {
        let (c, v) = judge_evidence_with_options(fx!("evidence_fail.nt"), GC, false).expect("fail");
        for (fmt, pass_k) in [
            (GradeFormat::Json, "passed"),
            (GradeFormat::Coursera, "passed"),
            (GradeFormat::Edx, "correct"),
        ] {
            let s = render(&v, &c, fmt, false);
            assert_eq!(s, render(&v, &c, fmt, false));
            let val: serde_json::Value = serde_json::from_str(&s).expect("json");
            assert_eq!(
                (
                    &val["mode"],
                    &val[pass_k],
                    &val["earned_points"],
                    &val["total_points"]
                ),
                (
                    &serde_json::json!("GRADED"),
                    &serde_json::json!(v.passed),
                    &serde_json::json!(v.earned_points),
                    &serde_json::json!(v.total_points)
                )
            );
            assert!((val["score"].as_f64().expect("score") - v.score).abs() < 1e-12);
            if fmt == GradeFormat::Coursera {
                assert!((val["fractionalScore"].as_f64().expect("fs") - v.score).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn total_zero_and_invalid_pass_mark_fail_malformed() {
        let zero_gc = "lab_id: lab-01\ntier: graded\npass_mark: 0.0\nclauses:\n\
            - {id: g1, behaviour_clause_id: c1, points: 0, required: false, visibility: public, message: m}\n";
        let nt = fx!("evidence_pass.nt").replace(&contract_sha256(GC), &contract_sha256(zero_gc));
        assert!(matches!(
            check_evidence_against_contract(&nt, zero_gc),
            Err(GradeError::Malformed(_))
        ));
        for bad_pm in ["1.5", "-0.1", ".nan"] {
            let bad_gc = GC.replace("pass_mark: 0.8", &format!("pass_mark: {bad_pm}"));
            let bad_nt =
                fx!("evidence_pass.nt").replace(&contract_sha256(GC), &contract_sha256(&bad_gc));
            assert!(matches!(
                check_evidence_against_contract(&bad_nt, &bad_gc),
                Err(GradeError::Malformed(_))
            ));
        }
    }

    #[test]
    fn multiple_evidence_graph_nodes_fail_shape_violation() {
        let extra = format!(
            "{}{}",
            fx!("evidence_pass.nt"),
            fx!("evidence_pass.nt")
                .replace("/ev/pass>", "/ev/pass2>")
                .replace("/fact/pass/", "/fact/pass2/")
        );
        let e = ev(&extra).expect_err("multiple EvidenceGraph nodes");
        assert!(matches!(e, GradeError::ShapeViolation(_)), "got {e:?}");
    }

    #[test]
    fn duplicate_or_invalid_passed_literal_fails_malformed() {
        let dup = format!(
            "{}<https://ont.paiml.dev/v1alpha1/grade/fact/pass/1> <https://ont.paiml.dev/v1alpha1/grade/passed> \"false\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n",
            fx!("evidence_pass.nt")
        );
        let dup_g = ntriples::parse(&dup).expect("nt");
        let focus = &dup_g.instances_of(&iri("EvidenceGraph"))[0];
        assert!(matches!(
            collect_facts(&dup_g, focus),
            Err(GradeError::Malformed(_))
        ));
        assert!(matches!(
            ev(&dup),
            Err(GradeError::ShapeViolation(_) | GradeError::Malformed(_))
        ));
        let bad_bool = fx!("evidence_pass.nt").replace(
            "\"true\"^^<http://www.w3.org/2001/XMLSchema#boolean>",
            "\"yes\"^^<http://www.w3.org/2001/XMLSchema#boolean>",
        );
        let bad_g = ntriples::parse(&bad_bool).expect("nt");
        assert!(matches!(
            collect_facts(&bad_g, &bad_g.instances_of(&iri("EvidenceGraph"))[0]),
            Err(GradeError::Malformed(_))
        ));
        assert!(matches!(
            ev(&bad_bool),
            Err(GradeError::ShapeViolation(_) | GradeError::Malformed(_))
        ));
        let dup_cid = format!(
            "{}<https://ont.paiml.dev/v1alpha1/grade/fact/pass/1> <https://ont.paiml.dev/v1alpha1/grade/clauseId> \"c2\" .\n",
            fx!("evidence_pass.nt")
        );
        let dup_cg = ntriples::parse(&dup_cid).expect("nt");
        assert!(matches!(
            collect_facts(&dup_cg, &dup_cg.instances_of(&iri("EvidenceGraph"))[0]),
            Err(GradeError::Malformed(_))
        ));
        let dup_sha = format!(
            "{}<https://ont.paiml.dev/v1alpha1/grade/ev/pass> <https://ont.paiml.dev/v1alpha1/grade/contractSha> \"{}\" .\n",
            fx!("evidence_pass.nt"),
            "0".repeat(64)
        );
        let sha_g = ntriples::parse(&dup_sha).expect("nt");
        let sha_f = &sha_g.instances_of(&iri("EvidenceGraph"))[0];
        assert!(matches!(
            single_lit(&sha_g, sha_f, &iri("contractSha"), XSD_STRING),
            Err(GradeError::Malformed(_))
        ));
    }

    #[test]
    fn lab_id_mismatch_in_behaviour_and_evidence_fails_shape_violation() {
        let wrong_lab_gc = GC.replace("lab_id: lab-01", "lab_id: other-lab");
        let e1 =
            check_grading_contract_against_behaviour(&wrong_lab_gc, BC).expect_err("lab mismatch");
        assert!(matches!(e1, GradeError::ShapeViolation(_)), "got {e1:?}");
        let nt_bad_sha =
            fx!("evidence_pass.nt").replace(&contract_sha256(GC), &contract_sha256(&wrong_lab_gc));
        let e2 = check_evidence_against_contract(&nt_bad_sha, &wrong_lab_gc)
            .expect_err("ev lab mismatch");
        assert!(matches!(e2, GradeError::ShapeViolation(_)), "got {e2:?}");
    }

    #[test]
    fn malformed_yaml_and_ntriples_fail_closed() {
        let e1 = check_grading_contract_against_behaviour(":::not yaml", BC).expect_err("bad yaml");
        assert!(matches!(e1, GradeError::Malformed(_)), "got {e1:?}");
        let e2 = ev("not valid ntriples <unclosed").expect_err("bad nt");
        assert!(matches!(e2, GradeError::Malformed(_)), "got {e2:?}");
    }
}
