use std::{collections::BTreeSet, fmt::Write as _, fs, path::Path};

use serde::Serialize;

use crate::{
    check_grading_contract_against_behaviour, judge_evidence, judge_evidence_with_options,
    parse_grading, render, GradeError, GradeFormat, GradingContract,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InvariantResult {
    pub id: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SelftestReceipt {
    pub lab_id: String,
    pub passed: bool,
    pub planted_count: usize,
    pub invariants: Vec<InvariantResult>,
}

impl SelftestReceipt {
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        i32::from(!self.passed)
    }
}

struct Lab {
    beh: String,
    gr: String,
    st: String,
    sol: String,
    emp: String,
    hos: String,
    planted: Vec<(String, String)>,
    c: GradingContract,
}

fn inv(id: &str, passed: bool, detail: impl Into<String>) -> InvariantResult {
    InvariantResult {
        id: id.into(),
        passed,
        detail: detail.into(),
    }
}

fn read(p: &Path) -> Result<String, GradeError> {
    fs::read_to_string(p).map_err(|e| GradeError::Malformed(format!("{}: {e}", p.display())))
}

fn load_lab(dir: &Path) -> Result<Lab, GradeError> {
    let mut planted = Vec::new();
    for e in fs::read_dir(dir.join("planted")).map_err(|e| GradeError::Malformed(e.to_string()))? {
        let p = e.map_err(|e| GradeError::Malformed(e.to_string()))?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("nt") {
            if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                planted.push((n.to_owned(), read(&p)?));
            }
        }
    }
    planted.sort_by(|a, b| a.0.cmp(&b.0));
    let gr = read(&dir.join("grading.yaml"))?;
    let c = parse_grading(&gr)?;
    let r = |f| read(&dir.join(f));
    Ok(Lab {
        beh: r("behaviour.yaml")?,
        gr,
        st: r("evidence_starter.nt")?,
        sol: r("evidence_solution.nt")?,
        emp: r("evidence_empty.nt")?,
        hos: r("evidence_hostile.nt")?,
        planted,
        c,
    })
}

fn eval_g2(l: &Lab) -> InvariantResult {
    let mut bad = Vec::new();
    for (n, nt) in &l.planted {
        match judge_evidence(nt, &l.gr) {
            Ok((_, v)) if !v.passed => {}
            Ok(_) => bad.push(format!("{n} passed")),
            Err(e) => bad.push(format!("{n}: {e}")),
        }
    }
    let ok = l.planted.len() >= 5 && bad.is_empty();
    inv(
        "G2",
        ok,
        if ok {
            format!("{} failed", l.planted.len())
        } else {
            bad.join(";")
        },
    )
}

fn eval_g5(l: &Lab) -> InvariantResult {
    if let Err(e) = check_grading_contract_against_behaviour(&l.gr, &l.beh) {
        return inv("G5", false, e.to_string());
    }
    let (mut ids, mut bcs) = (BTreeSet::new(), BTreeSet::new());
    for x in &l.c.clauses {
        ids.insert(x.id.trim());
        bcs.insert(x.behaviour_clause_id.trim());
    }
    let n = l.c.clauses.len();
    if ids.contains("") || bcs.contains("") || ids.len() != n || bcs.len() != n {
        return inv("G5", false, "dup/empty id");
    }
    let failed: BTreeSet<String> = [&l.st]
        .into_iter()
        .chain(l.planted.iter().map(|x| &x.1))
        .filter_map(|nt| judge_evidence(nt, &l.gr).ok())
        .flat_map(|(_, v)| v.failed_clauses)
        .collect();
    let dead: Vec<&str> = bcs.into_iter().filter(|id| !failed.contains(*id)).collect();
    if dead.is_empty() {
        return inv("G5", true, "no orphan/dead");
    }
    inv("G5", false, format!("dead: {}", dead.join(",")))
}

fn check_pub(ev: &str, gr: &str, sec: &[&str]) -> Option<String> {
    use GradeFormat::*;
    let Ok((pc, pv)) = judge_evidence_with_options(ev, gr, true) else {
        return Some("--public-only failed".into());
    };
    for fmt in [Text, Json, Coursera, Edx] {
        let out = render(&pv, &pc, fmt, true);
        if !out.contains("PRACTICE") {
            return Some(format!("{fmt:?} no PRACTICE"));
        }
        if let Some(s) = sec.iter().find(|s| !s.is_empty() && out.contains(**s)) {
            return Some(format!("{fmt:?} leak `{s}`"));
        }
    }
    None
}

fn eval_g6(l: &Lab) -> InvariantResult {
    let (mut sec, mut tok) = (Vec::new(), Vec::new());
    for (n, _) in &l.planted {
        tok.push(n.as_str());
        tok.extend(n.strip_suffix(".nt"));
    }
    for x in l.c.clauses.iter().filter(|x| x.visibility == "private") {
        sec.extend([&*x.id, &*x.behaviour_clause_id, &*x.message]);
        tok.push(&x.message);
        if let Some(h) = &x.hint {
            sec.push(h);
            tok.push(h);
        }
    }
    for x in l.c.clauses.iter().filter(|x| x.visibility == "public") {
        let hay = format!("{} {}", x.message, x.hint.as_deref().unwrap_or(""));
        if let Some(t) = tok.iter().find(|t| !t.is_empty() && hay.contains(**t)) {
            return inv("G6", false, format!("`{}` leaked `{t}`", x.id));
        }
    }
    let m = [&l.st, &l.sol]
        .into_iter()
        .find_map(|e| check_pub(e, &l.gr, &sec));
    if let Some(err) = m {
        return inv("G6", false, err);
    }
    inv("G6", true, "PRACTICE zero leaks")
}

type EvalPair = (String, String, f64, bool);

fn eval_pair(nt: &str, gr: &str) -> Result<EvalPair, GradeError> {
    use GradeFormat::*;
    let (c, v) = judge_evidence(nt, gr)?;
    let (t, j) = (render(&v, &c, Text, false), render(&v, &c, Json, false));
    Ok((t, j, v.score, v.passed))
}

fn run_selftest_lab<F: FnMut(&str, &str) -> Result<EvalPair, GradeError>>(
    l: &Lab,
    mut f: F,
) -> Result<SelftestReceipt, GradeError> {
    let s1 = matches!(judge_evidence(&l.st, &l.gr), Ok((_, v)) if !v.passed);
    let (_, v2) = judge_evidence(&l.sol, &l.gr)?;
    let g1 = s1 && v2.passed && v2.total_points > 0 && v2.earned_points == v2.total_points;
    let (er, hr) = (judge_evidence(&l.emp, &l.gr), judge_evidence(&l.hos, &l.gr));
    let g3 = matches!(er, Err(GradeError::EmptyEvidence))
        && l.hos.contains("PASS")
        && matches!(hr, Ok((_, v)) if !v.passed);
    let g4 = f(&l.sol, &l.gr)? == f(&l.sol, &l.gr)?;
    let invariants = vec![
        inv("G1", g1, if g1 { "starter fail" } else { "G1 fail" }),
        eval_g2(l),
        inv("G3", g3, if g3 { "empty+hostile ok" } else { "G3 fail" }),
        inv("G4", g4, if g4 { "deterministic" } else { "G4 fail" }),
        eval_g5(l),
        eval_g6(l),
    ];
    let (lab_id, planted_count) = (l.c.lab_id.clone(), l.planted.len());
    let passed = invariants.iter().all(|i| i.passed);
    Ok(SelftestReceipt {
        lab_id,
        passed,
        planted_count,
        invariants,
    })
}

pub fn run_selftest(lab_dir: &Path) -> Result<SelftestReceipt, GradeError> {
    run_selftest_lab(&load_lab(lab_dir)?, eval_pair)
}

pub fn render_selftest(r: &SelftestReceipt, fmt: GradeFormat) -> Result<String, GradeError> {
    match fmt {
        GradeFormat::Text => {
            let s = if r.passed { "PASS" } else { "FAIL" };
            let mut out = format!(
                "SELFTEST {s} lab={} planted={}\n",
                r.lab_id, r.planted_count
            );
            for i in &r.invariants {
                let st = if i.passed { "PASS" } else { "FAIL" };
                let _ = writeln!(out, "  {st} {}: {}", i.id, i.detail);
            }
            Ok(out)
        }
        GradeFormat::Json => Ok(serde_json::to_string(r).unwrap_or_default() + "\n"),
        _ => Err(GradeError::Malformed("need text or json".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const LAB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/selftest_lab");

    fn fail(id: &str, f: impl FnOnce(&mut Lab)) {
        let mut l = load_lab(Path::new(LAB)).unwrap();
        f(&mut l);
        let r = run_selftest_lab(&l, eval_pair).unwrap();
        let got: Vec<_> = r
            .invariants
            .iter()
            .filter(|i| !i.passed)
            .map(|i| &i.id)
            .collect();
        assert!(!r.passed && got == [id], "{got:?}");
    }

    fn rehash(l: &mut Lab, gr: String) {
        l.gr = gr;
        let old = "555c8ed34f5fa79c3782311dfdb4b1a24b796c210134bdf13e599a573a84d8d2";
        let new = crate::contract_sha256(&l.gr);
        l.c = parse_grading(&l.gr).expect("gr");
        for s in [&mut l.st, &mut l.sol, &mut l.hos]
            .into_iter()
            .chain(l.planted.iter_mut().map(|x| &mut x.1))
        {
            *s = s.replace(old, &new);
        }
    }

    #[test]
    fn canonical_selftest_lab_passes_all_six_invariants() {
        let r = run_selftest(Path::new(LAB)).expect("ok");
        assert!(r.passed && r.exit_code() == 0 && r.planted_count == 5 && r.invariants.len() == 6);
        let t = render_selftest(&r, GradeFormat::Text).expect("text");
        assert_eq!(t, render_selftest(&r, GradeFormat::Text).expect("det"));
        assert!(t.starts_with("SELFTEST PASS lab=selftest-lab planted=5"));
    }

    #[test]
    fn planted_defects_catch_all_six_invariants() {
        fail("G1", |l| l.st = l.sol.clone());
        fail("G2", |l| l.planted[2].1 = l.sol.clone());
        fail("G2", |l| drop(l.planted.pop()));
        let cl = "<urn:s> <https://ont.paiml.dev/v1alpha1/grade/claim> \"PASS\" .\n";
        fail("G3", |l| l.hos = format!("{}{cl}", l.sol));
        let (l4, mut n) = (load_lab(Path::new(LAB)).unwrap(), 0_u32);
        let r4 = run_selftest_lab(&l4, |_, _| {
            n += 1;
            Ok((n.to_string(), "".into(), 1.0, true))
        })
        .unwrap();
        assert!(!r4.passed && r4.invariants.iter().any(|i| i.id == "G4" && !i.passed));
        let orph = "  - {id: g3, behaviour_clause_id: c999, points: 0, required: false, visibility: public, message: x}\n";
        fail("G5", |l| rehash(l, format!("{}{orph}", l.gr)));
        let bad6 = l4.gr.replace("cargo check", "wrong_01");
        fail("G6", |l| rehash(l, bad6));
    }
}
