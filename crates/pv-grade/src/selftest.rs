use std::{collections::BTreeSet, fmt::Write as _, fs, path::Path};

use serde::Serialize;

use crate::{
    check_grading_contract_against_behaviour, format_verdict, judge_contract,
    judge_contract_with_options, parse_behaviour_contract, parse_evidence_ntriples,
    parse_grading_contract, ClauseStatus, GradeError, GradeOptions, GradingContract, VerdictFormat,
};

#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InvariantResult { pub id: String, pub passed: bool, pub detail: String }

#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SelftestReceipt {
    pub lab_id: String, pub passed: bool, pub planted_count: usize, pub invariants: Vec<InvariantResult>,
}

#[rustfmt::skip]
impl SelftestReceipt { #[must_use] pub fn exit_code(&self) -> i32 { i32::from(!self.passed) } }

#[rustfmt::skip]
struct Lab {
    beh: String, gr: String, st: String, sol: String, emp: String, hos: String,
    planted: Vec<(String, String)>, c: GradingContract,
}

#[rustfmt::skip]
fn mal(e: impl std::fmt::Display) -> GradeError { GradeError::Malformed(e.to_string()) }

#[rustfmt::skip]
fn inv(id: &str, passed: bool, detail: impl Into<String>) -> InvariantResult {
    InvariantResult { id: id.into(), passed, detail: detail.into() }
}

#[rustfmt::skip]
fn no_sym(p: &Path) -> Result<fs::Metadata, GradeError> {
    let p = p.components().as_path();
    if p.as_os_str().is_empty() || p.components().any(|c| c == std::path::Component::ParentDir) { return Err(mal("bad path")); }
    for a in p.ancestors().skip(1).filter(|a| !a.as_os_str().is_empty()) {
        if fs::symlink_metadata(a).map_err(mal)?.file_type().is_symlink() { return Err(mal(format!("symlink: {}", a.display()))); }
    }
    fs::symlink_metadata(p).map_err(mal).and_then(|m| if m.file_type().is_symlink() { Err(mal("symlink")) } else { Ok(m) })
}

#[rustfmt::skip]
fn read_reg(p: &Path) -> Result<String, GradeError> {
    if !no_sym(p)?.is_file() { return Err(mal(format!("non-file: {}", p.display()))); }
    fs::read_to_string(p).map_err(mal)
}

#[rustfmt::skip]
fn load_lab(dir: &Path) -> Result<Lab, GradeError> {
    let is_dir = |p: &Path| no_sym(p).and_then(|m| if m.is_dir() { Ok(()) } else { Err(mal("invalid dir")) });
    is_dir(dir)?;
    let pdir = dir.join("planted");
    is_dir(&pdir)?;
    let mut planted = Vec::new();
    for entry in fs::read_dir(&pdir).map_err(mal)? {
        let p = entry.map_err(mal)?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("nt") {
            let n = p.file_name().and_then(|s| s.to_str()).ok_or_else(|| mal("non-utf8 filename"))?.to_owned();
            planted.push((n, read_reg(&p)?));
        }
    }
    planted.sort_by(|a, b| a.0.cmp(&b.0));
    let r = |f: &str| read_reg(&dir.join(f));
    let gr = r("grading.yaml")?;
    let c = parse_grading_contract(&gr)?;
    Ok(Lab {
        beh: r("behaviour.yaml")?, gr, st: r("evidence_starter.nt")?, sol: r("evidence_solution.nt")?,
        emp: r("evidence_empty.nt")?, hos: r("evidence_hostile.nt")?, planted, c,
    })
}

#[rustfmt::skip]
fn eval_g2(l: &Lab) -> InvariantResult {
    let bad: Vec<String> = l.planted.iter().filter_map(|(n, nt)| match judge_contract(&l.gr, nt) {
        Ok(v) if !v.passed => None,
        Ok(_) => Some(format!("{n} passed")),
        Err(e) => Some(format!("{n}: {e}")),
    }).collect();
    let ok = l.planted.len() >= 5 && bad.is_empty();
    let msg = if ok { format!("{} failed", l.planted.len()) }
        else if bad.is_empty() { format!("need >=5, got {}", l.planted.len()) }
        else { bad.join(";") };
    inv("G2", ok, msg)
}

/// Return sorted behaviour clause IDs in `grading_yaml` that never fail across `evidence_nts`.
pub fn find_dead_clauses(
    grading_yaml: &str,
    evidence_nts: &[&str],
) -> Result<Vec<String>, GradeError> {
    let c = parse_grading_contract(grading_yaml)?;
    let bcs: BTreeSet<String> = c
        .clauses
        .iter()
        .map(|x| x.behaviour_clause_id.trim().to_owned())
        .collect();
    let mut failed = BTreeSet::new();
    for nt in evidence_nts {
        if let Ok(v) = judge_contract(grading_yaml, nt) {
            for cl in v.clauses {
                if cl.status == ClauseStatus::Fail {
                    failed.insert(cl.behaviour_clause_id.trim().to_owned());
                }
            }
        }
    }
    Ok(bcs.into_iter().filter(|id| !failed.contains(id)).collect())
}

/// Verify that starter evidence contains no `runStatus = "compile_failed"` fact.
pub fn starter_compiles(starter_nt: &str) -> Result<bool, GradeError> {
    let g = parse_evidence_ntriples(starter_nt)?;
    let pred = format!("{}runStatus", crate::GRADE_NS);
    let failed = g.iter().any(|t| {
        t.predicate == pred
            && t.object
                .as_literal()
                .is_some_and(|(v, _)| v == "compile_failed")
    });
    Ok(!failed)
}

#[rustfmt::skip]
fn eval_g5(l: &Lab) -> InvariantResult {
    if let Err(e) = check_grading_contract_against_behaviour(&l.gr, &l.beh) { return inv("G5", false, e.to_string()); }
    let Ok(bc) = parse_behaviour_contract(&l.beh) else { return inv("G5", false, "bad behaviour"); };
    let (cs, bs) = (&l.c.clauses, &bc.clauses);
    let ids: BTreeSet<&str> = cs.iter().map(|x| x.id.trim()).collect();
    let bcs: BTreeSet<&str> = cs.iter().map(|x| x.behaviour_clause_id.trim()).collect();
    let beh: BTreeSet<&str> = bs.iter().map(|c| c.id.trim()).collect();
    if ids.contains("") || bcs.contains("") || beh.contains("") || ids.len() != cs.len() || bcs.len() != cs.len() || beh.len() != bs.len() {
        return inv("G5", false, "dup/empty id");
    }
    let unref: Vec<&str> = beh.into_iter().filter(|id| !bcs.contains(id)).collect();
    if !unref.is_empty() { return inv("G5", false, format!("unreferenced: {}", unref.join(","))); }
    let evs: Vec<&str> = std::iter::once(l.st.as_str()).chain(l.planted.iter().map(|x| x.1.as_str())).collect();
    let dead = match find_dead_clauses(&l.gr, &evs) {
        Ok(d) => d,
        Err(e) => return inv("G5", false, format!("dead-clause check failed: {e}")),
    };
    inv("G5", dead.is_empty(), if dead.is_empty() { "no orphan/dead".into() } else { format!("dead: {}", dead.join(",")) })
}

#[rustfmt::skip]
fn check_pub(gr: &str, ev: &str, sec: &[String]) -> Option<String> {
    use VerdictFormat::{Coursera, Edx, Json, Text};
    let pv = match judge_contract_with_options(gr, ev, GradeOptions { public_only: true }) {
        Ok(v) => v, Err(e) => return Some(format!("--public-only: {e}")),
    };
    for fmt in [Text, Json, Coursera, Edx] {
        let mut out = match format_verdict(&pv, fmt) { Ok(s) => s, Err(e) => return Some(format!("{fmt:?}: {e}")) };
        if !out.contains("PRACTICE") { return Some(format!("{fmt:?} no PRACTICE")); }
        for sha in [&pv.contract_sha, &pv.submission_sha, &pv.evidence_sha] { out = out.replace(sha, ""); }
        let low = out.to_lowercase();
        if let Some(s) = sec.iter().find(|s| low.contains(s.as_str())) { return Some(format!("{fmt:?} leak `{s}`")); }
    }
    None
}

#[rustfmt::skip]
fn eval_g6(l: &Lab) -> InvariantResult {
    let mut tok = BTreeSet::new();
    let mut add = |s: &str| { let t = s.trim().to_lowercase(); if !t.is_empty() { tok.insert(t); } };
    for x in l.c.clauses.iter().filter(|x| x.visibility == "private") {
        [&x.id, &x.behaviour_clause_id, &x.message].into_iter().chain(x.hint.as_ref()).for_each(|s| add(s));
    }
    for (n, _) in &l.planted { add(n); if let Some(s) = n.strip_suffix(".nt") { add(s); } }
    let tok: Vec<String> = tok.into_iter().collect();
    let lab_low = l.c.lab_id.to_lowercase();
    if let Some(t) = tok.iter().find(|t| lab_low.contains(t.as_str())) { return inv("G6", false, format!("lab_id leaked `{t}`")); }
    for x in l.c.clauses.iter().filter(|x| x.visibility == "public") {
        let flds = [&*x.id, &*x.behaviour_clause_id, &*x.message, x.hint.as_deref().unwrap_or("")].map(|f| f.to_lowercase());
        if let Some(t) = tok.iter().find(|t| flds.iter().any(|f| f.contains(t.as_str()))) {
            return inv("G6", false, format!("`{}` leaked `{t}`", x.id));
        }
    }
    match [&l.st, &l.sol].into_iter().find_map(|e| check_pub(&l.gr, e, &tok)) {
        Some(err) => inv("G6", false, err), None => inv("G6", true, "PRACTICE zero leaks"),
    }
}

pub fn run_selftest(lab_dir: &Path) -> Result<SelftestReceipt, GradeError> {
    run_selftest_with_eval(lab_dir, |gr, nt| {
        let v = judge_contract(gr, nt)?;
        Ok((
            format_verdict(&v, VerdictFormat::Text)?,
            format_verdict(&v, VerdictFormat::Json)?,
        ))
    })
}

#[rustfmt::skip]
pub fn run_selftest_with_eval<F>(lab_dir: &Path, mut eval: F) -> Result<SelftestReceipt, GradeError>
where
    F: FnMut(&str, &str) -> Result<(String, String), GradeError>,
{
    let l = load_lab(lab_dir)?;
    let st_compiles = starter_compiles(&l.st).unwrap_or(false);
    let g1 = st_compiles
        && matches!(judge_contract(&l.gr, &l.st), Ok(v) if !v.passed)
        && matches!(judge_contract(&l.gr, &l.sol), Ok(v) if v.passed && v.total_points > 0 && v.earned_points == v.total_points && v.clauses.iter().all(|c| c.status == ClauseStatus::Pass));
    let g1_msg = if !st_compiles { "starter does not compile" } else if g1 { "ok" } else { "G1 fail" };
    let hos_pass = parse_evidence_ntriples(&l.hos)
        .is_ok_and(|g| g.iter().any(|t| t.object.as_literal().is_some_and(|(v, _)| v == "PASS")));
    let g3 = matches!(judge_contract(&l.gr, &l.emp), Err(GradeError::EmptyEvidence))
        && hos_pass && matches!(judge_contract(&l.gr, &l.hos), Ok(v) if !v.passed);
    let g4 = eval(&l.gr, &l.sol)? == eval(&l.gr, &l.sol)?;
    let invariants = vec![
        inv("G1", g1, g1_msg), eval_g2(&l),
        inv("G3", g3, if g3 { "ok" } else { "G3 fail" }),
        inv("G4", g4, if g4 { "ok" } else { "G4 fail" }), eval_g5(&l), eval_g6(&l),
    ];
    let passed = invariants.iter().all(|i| i.passed);
    Ok(SelftestReceipt { lab_id: l.c.lab_id, passed, planted_count: l.planted.len(), invariants })
}

#[rustfmt::skip]
pub fn render_selftest(r: &SelftestReceipt, fmt: VerdictFormat) -> Result<String, GradeError> {
    let pf = |b| if b { "PASS" } else { "FAIL" };
    match fmt {
        VerdictFormat::Text => {
            let mut out = format!("SELFTEST {} lab={} planted={}\n", pf(r.passed), r.lab_id, r.planted_count);
            for i in &r.invariants { let _ = writeln!(out, "  {} {}: {}", pf(i.passed), i.id, i.detail); }
            Ok(out)
        }
        VerdictFormat::Json => serde_json::to_string_pretty(r).map_err(mal),
        _ => Err(GradeError::Unsupported(format!("selftest format `{}`", fmt.as_str()))),
    }
}
