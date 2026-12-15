use std::collections::{BTreeMap, BTreeSet};

use provable_contracts::ontology::rdf::{iri_path, Graph, Term, RDF_TYPE, XSD_BOOLEAN, XSD_STRING};
use provable_contracts::ontology::shapes::{instances_closed, parse_shapes_str, validate};

use crate::*;

fn iri(local: &str) -> String {
    format!("{GRADE_NS}{local}")
}

fn sv(m: impl Into<String>) -> GradeError {
    GradeError::ShapeViolation(m.into())
}

pub fn contract_graph(c: &GradingContract) -> Graph {
    let mut g = Graph::new();
    let s = iri_path("grade/contract", &[&c.lab_id]);
    g.insert(&s, RDF_TYPE, Term::iri(iri("GradingContract")));
    g.insert(&s, iri("labId"), Term::string(&c.lab_id));
    g.insert(&s, iri("tier"), Term::string(&c.tier));
    g.insert(&s, iri("passMark"), Term::double(c.pass_mark));
    for cl in &c.clauses {
        let ci = iri_path("grade/clause", &[&c.lab_id, &cl.id]);
        let bci = &cl.behaviour_clause_id;
        g.insert(&s, iri("clause"), Term::iri(&ci));
        g.insert(&ci, iri("clauseId"), Term::string(&cl.id));
        g.insert(&ci, iri("behaviourClauseId"), Term::string(bci));
        g.insert(&ci, iri("visibility"), Term::string(&cl.visibility));
        g.insert(&ci, iri("message"), Term::string(&cl.message));
        g.insert(&ci, iri("points"), Term::integer(cl.points));
        g.insert(&ci, iri("required"), Term::boolean(cl.required));
        if let Some(h) = &cl.hint {
            g.insert(&ci, iri("hint"), Term::string(h));
        }
    }
    g
}

fn check_shape(g: &Graph, stem: &str, yaml: &str) -> Result<(), GradeError> {
    let sh = parse_shapes_str(stem, yaml).map_err(GradeError::Malformed)?;
    let r = validate(g, &sh);
    if r.focus_nodes_n == 0 {
        return Err(GradeError::EmptyEvidence);
    }
    let msgs: Vec<&str> = r.results.iter().map(|x| x.message.as_str()).collect();
    r.conforms()
        .then_some(())
        .ok_or_else(|| sv(msgs.join("; ")))
}

fn lit<'a>(g: &'a Graph, s: &Term, p: &str, dt: &str) -> Result<&'a str, GradeError> {
    let objs = g.objects_of(s, &iri(p));
    if objs.len() > 1 {
        return Err(GradeError::Malformed(format!("duplicate `{p}`")));
    }
    match objs.first().copied().and_then(Term::as_literal) {
        Some((v, d)) if d == dt => Ok(v),
        _ => Err(GradeError::Malformed(format!("missing/invalid `{p}`"))),
    }
}

fn bool_lit(g: &Graph, s: &Term, p: &str) -> Result<bool, GradeError> {
    lit(g, s, p, XSD_BOOLEAN)?
        .parse()
        .map_err(|_| GradeError::Malformed(format!("bad `{p}`")))
}

pub fn check_grading_contract_against_behaviour(
    g_yaml: &str,
    b_yaml: &str,
) -> Result<GradingContract, GradeError> {
    let g = parse_grading_contract(g_yaml)?;
    let b = parse_behaviour_contract(b_yaml)?;
    let cg = contract_graph(&g);
    check_shape(&cg, "grading-contract", GRADING_CONTRACT_SHAPE_YAML)?;
    (b.lab_id == g.lab_id)
        .then_some(())
        .ok_or_else(|| sv("lab_id mismatch"))?;
    let prac = matches!(g.tier.as_str(), "practice" | "browser_practice");
    if prac && g.clauses.iter().any(|c| c.visibility == "private") {
        return Err(sv("private clause forbidden in practice tier"));
    }
    let known: BTreeSet<&str> = b.clauses.iter().map(|c| c.id.as_str()).collect();
    for cl in &g.clauses {
        if !known.contains(cl.behaviour_clause_id.as_str()) {
            return Err(GradeError::OrphanClause(
                cl.id.clone(),
                cl.behaviour_clause_id.clone(),
            ));
        }
    }
    Ok(g)
}

pub fn validate_evidence_graph(
    nt: &str,
    lab_id: &str,
    sha: &str,
) -> Result<BTreeMap<String, bool>, GradeError> {
    validate_evidence_with_sha(nt, lab_id, sha).map(|(_, facts)| facts)
}

pub(crate) fn validate_evidence_with_sha(
    nt: &str,
    lab_id: &str,
    sha: &str,
) -> Result<(String, BTreeMap<String, bool>), GradeError> {
    let g = parse_evidence_ntriples(nt)?;
    let forb = ["clock", "hostname", "random", "verdict", "passFail"];
    if let Some(t) = g
        .iter()
        .find(|t| forb.contains(&t.predicate.rsplit(['/', '#']).next().unwrap_or("")))
    {
        return Err(sv(format!("forbidden predicate `{}`", t.predicate)));
    }
    check_shape(&g, "evidence-graph", EVIDENCE_GRAPH_SHAPE_YAML)?;
    let focus = match instances_closed(&g, &iri("EvidenceGraph")).as_slice() {
        [] => return Err(GradeError::EmptyEvidence),
        [node] => node.clone(),
        many => return Err(sv(format!("expected 1 EvidenceGraph, got {}", many.len()))),
    };
    bool_lit(&g, &focus, "limitsApplied")?
        .then_some(())
        .ok_or_else(|| sv("limitsApplied must be true"))?;
    let got_sha = lit(&g, &focus, "contractSha", XSD_STRING)?;
    if got_sha != sha {
        return Err(GradeError::ContractShaMismatch(sha.into(), got_sha.into()));
    }
    (lit(&g, &focus, "labId", XSD_STRING)? == lab_id)
        .then_some(())
        .ok_or_else(|| sv("lab_id mismatch"))?;
    let sub_sha = lit(&g, &focus, "submissionSha", XSD_STRING)?.to_string();
    let mut facts = BTreeMap::new();
    for f in g.objects_of(&focus, &iri("fact")) {
        let cid = lit(&g, f, "clauseId", XSD_STRING)?;
        let decided = decide_fact_passed(&g, f)?;
        *facts.entry(cid.to_string()).or_insert(true) &= decided;
    }
    Ok((sub_sha, facts))
}

fn decide_fact_passed(g: &Graph, f: &Term) -> Result<bool, GradeError> {
    let has_status = !g.objects_of(f, &iri("runStatus")).is_empty();
    let has_passed = !g.objects_of(f, &iri("passed")).is_empty();
    if has_status && has_passed {
        return Err(sv(
            "facts-only runner must not emit both runStatus and passed",
        ));
    }
    if has_status {
        let status = lit(g, f, "runStatus", XSD_STRING)?;
        let exit_signed = lit(g, f, "exitCodeSigned", XSD_STRING)?;
        return Ok(status == "ran" && exit_signed == "0");
    }
    if has_passed {
        return bool_lit(g, f, "passed");
    }
    Err(sv(
        "fact must carry either (runStatus, exitCodeSigned) or legacy passed",
    ))
}
