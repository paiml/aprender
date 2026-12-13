use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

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

fn inv(id: &str, passed: bool, detail: impl Into<String>) -> InvariantResult {
    InvariantResult {
        id: id.into(),
        passed,
        detail: detail.into(),
    }
}

fn read_lab_file(path: &Path) -> Result<String, GradeError> {
    std::fs::read_to_string(path)
        .map_err(|e| GradeError::Malformed(format!("{}: {e}", path.display())))
}

fn read_planted(dir: &Path) -> Result<Vec<(String, String)>, GradeError> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| GradeError::Malformed(format!("{}: {e}", dir.display())))?;
    let mut files = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|e| GradeError::Malformed(format!("{}: {e}", dir.display())))?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("nt") {
            let name = entry.file_name().to_string_lossy().into_owned();
            files.insert(name, read_lab_file(&path)?);
        }
    }
    Ok(files.into_iter().collect())
}

fn eval_g1(
    starter_nt: &str,
    solution_nt: &str,
    grading_yaml: &str,
) -> Result<InvariantResult, GradeError> {
    let starter_ok = match judge_evidence(starter_nt, grading_yaml) {
        Ok((_, v)) => !v.passed,
        Err(GradeError::ShapeViolation(_)) => false,
        Err(e) => return Err(e),
    };
    let solution_ok = match judge_evidence(solution_nt, grading_yaml) {
        Ok((_, v)) => v.passed && v.total_points > 0 && v.earned_points == v.total_points,
        Err(GradeError::ShapeViolation(_)) => false,
        Err(e) => return Err(e),
    };
    let detail = match (starter_ok, solution_ok) {
        (true, true) => "starter failed and solution scored 100%",
        (false, _) => "starter passed or failed shape check (expected fail)",
        (true, false) => "solution failed or scored below 100%",
    };
    Ok(inv("G1", starter_ok && solution_ok, detail))
}

fn eval_g2(planted: &[(String, String)], grading_yaml: &str) -> InvariantResult {
    let bad: Vec<String> = planted
        .iter()
        .filter_map(|(name, nt)| match judge_evidence(nt, grading_yaml) {
            Ok((_, v)) if !v.passed => None,
            Ok(_) => Some(format!("{name} passed")),
            Err(e) => Some(format!("{name}: {e}")),
        })
        .collect();
    if planted.len() < 5 {
        inv(
            "G2",
            false,
            format!("only {} planted; need >= 5", planted.len()),
        )
    } else if !bad.is_empty() {
        inv("G2", false, format!("planted failure: {}", bad.join("; ")))
    } else {
        inv(
            "G2",
            true,
            format!("{} planted submissions all failed", planted.len()),
        )
    }
}

fn eval_g3(empty_nt: &str, hostile_nt: &str, grading_yaml: &str) -> InvariantResult {
    let empty_ok = matches!(
        judge_evidence(empty_nt, grading_yaml),
        Err(GradeError::EmptyEvidence)
    );
    let has_pass = hostile_nt.contains("PASS");
    let hostile_ok =
        has_pass && matches!(judge_evidence(hostile_nt, grading_yaml), Ok((_, v)) if !v.passed);
    let ok = empty_ok && hostile_ok;
    let detail = if !empty_ok {
        "empty evidence did not return EmptyEvidence"
    } else if !has_pass {
        "hostile evidence lacks literal PASS claim"
    } else if !hostile_ok {
        "hostile evidence unexpectedly passed"
    } else {
        "empty returned EmptyEvidence and hostile PASS claim failed"
    };
    inv("G3", ok, detail)
}

type EvalPair = (String, String, f64, bool);

fn eval_g4<F>(
    solution_nt: &str,
    grading_yaml: &str,
    mut eval_fn: F,
) -> Result<InvariantResult, GradeError>
where
    F: FnMut(&str, &str) -> Result<EvalPair, GradeError>,
{
    let (a, b) = (
        eval_fn(solution_nt, grading_yaml)?,
        eval_fn(solution_nt, grading_yaml)?,
    );
    let ok = a.0 == b.0 && a.1 == b.1 && a.2.to_bits() == b.2.to_bits() && a.3 == b.3;
    Ok(inv(
        "G4",
        ok,
        if ok {
            "byte-identical text and json verdicts"
        } else {
            "verdict differed across identical runs"
        },
    ))
}

fn check_unique_ids(clauses: &[crate::GradingClause]) -> Option<String> {
    let (mut ids, mut bc_ids) = (BTreeSet::new(), BTreeSet::new());
    for cl in clauses {
        if cl.id.trim().is_empty() || !ids.insert(cl.id.as_str()) {
            return Some(format!("duplicate or empty clause id `{}`", cl.id));
        }
        if cl.behaviour_clause_id.trim().is_empty()
            || !bc_ids.insert(cl.behaviour_clause_id.as_str())
        {
            return Some(format!(
                "duplicate behaviour_clause_id `{}`",
                cl.behaviour_clause_id
            ));
        }
    }
    None
}

fn eval_g5(
    c: &GradingContract,
    grading_yaml: &str,
    behaviour_yaml: &str,
    starter_nt: &str,
    planted: &[(String, String)],
) -> InvariantResult {
    if let Err(e) = check_grading_contract_against_behaviour(grading_yaml, behaviour_yaml) {
        return inv("G5", false, e.to_string());
    }
    if let Some(msg) = check_unique_ids(&c.clauses) {
        return inv("G5", false, msg);
    }
    let failed: BTreeSet<String> = std::iter::once(starter_nt)
        .chain(planted.iter().map(|(_, t)| t.as_str()))
        .filter_map(|nt| judge_evidence(nt, grading_yaml).ok())
        .flat_map(|(_, v)| v.failed_clauses)
        .collect();
    let dead: Vec<&str> = c
        .clauses
        .iter()
        .map(|cl| cl.behaviour_clause_id.as_str())
        .filter(|id| !failed.contains(*id))
        .collect();
    if dead.is_empty() {
        inv("G5", true, "no orphan or dead clauses")
    } else {
        inv("G5", false, format!("dead clause(s): {}", dead.join(", ")))
    }
}

fn collect_private_secrets(c: &GradingContract) -> (Vec<&str>, Vec<&str>) {
    let mut render_secrets = Vec::new();
    let mut text_secrets = Vec::new();
    for cl in c.clauses.iter().filter(|cl| cl.visibility == "private") {
        render_secrets.extend([
            cl.id.as_str(),
            cl.behaviour_clause_id.as_str(),
            cl.message.as_str(),
        ]);
        text_secrets.push(cl.message.as_str());
        if let Some(h) = cl.hint.as_deref().filter(|s| !s.is_empty()) {
            render_secrets.push(h);
            text_secrets.push(h);
        }
    }
    render_secrets.retain(|s| !s.is_empty());
    text_secrets.retain(|s| !s.is_empty());
    (render_secrets, text_secrets)
}

fn check_public_clause_leaks(c: &GradingContract, tokens: &[&str]) -> Option<String> {
    for pub_cl in c.clauses.iter().filter(|cl| cl.visibility == "public") {
        let hay = format!(
            "{} {}",
            pub_cl.message,
            pub_cl.hint.as_deref().unwrap_or("")
        );
        if let Some(tok) = tokens.iter().find(|t| !t.is_empty() && hay.contains(**t)) {
            return Some(format!("public clause `{}` leaked `{tok}`", pub_cl.id));
        }
    }
    None
}

fn check_public_only_render(
    label: &str,
    ev: &str,
    grading_yaml: &str,
    secrets: &[&str],
) -> Option<String> {
    let Ok((pc, pv)) = judge_evidence_with_options(ev, grading_yaml, true) else {
        return Some(format!("--public-only failed on {label}"));
    };
    let fmts = [
        GradeFormat::Text,
        GradeFormat::Json,
        GradeFormat::Coursera,
        GradeFormat::Edx,
    ];
    for fmt in fmts {
        let out = render(&pv, &pc, fmt, true);
        if !out.contains("PRACTICE") {
            return Some(format!("{fmt:?} missing PRACTICE"));
        }
        if let Some(leak) = secrets.iter().find(|s| out.contains(**s)) {
            return Some(format!("{fmt:?} leaked `{leak}`"));
        }
    }
    None
}

fn eval_g6(
    c: &GradingContract,
    grading_yaml: &str,
    starter_nt: &str,
    solution_nt: &str,
    planted: &[(String, String)],
) -> InvariantResult {
    let (render_secrets, mut text_tokens) = collect_private_secrets(c);
    for (name, _) in planted {
        text_tokens.push(name.as_str());
        if let Some(stem) = name.strip_suffix(".nt") {
            text_tokens.push(stem);
        }
    }
    if let Some(msg) = check_public_clause_leaks(c, &text_tokens) {
        return inv("G6", false, msg);
    }
    for (label, ev) in [("starter", starter_nt), ("solution", solution_nt)] {
        if let Some(msg) = check_public_only_render(label, ev, grading_yaml, &render_secrets) {
            return inv("G6", false, msg);
        }
    }
    inv("G6", true, "public-only marked PRACTICE with zero leaks")
}

fn default_eval(evidence_nt: &str, grading_yaml: &str) -> Result<EvalPair, GradeError> {
    let (c, v) = judge_evidence(evidence_nt, grading_yaml)?;
    Ok((
        render(&v, &c, GradeFormat::Text, false),
        render(&v, &c, GradeFormat::Json, false),
        v.score,
        v.passed,
    ))
}

fn run_selftest_with<F>(lab_dir: &Path, eval_fn: F) -> Result<SelftestReceipt, GradeError>
where
    F: FnMut(&str, &str) -> Result<EvalPair, GradeError>,
{
    let behaviour_yaml = read_lab_file(&lab_dir.join("behaviour.yaml"))?;
    let grading_yaml = read_lab_file(&lab_dir.join("grading.yaml"))?;
    let starter_nt = read_lab_file(&lab_dir.join("evidence_starter.nt"))?;
    let solution_nt = read_lab_file(&lab_dir.join("evidence_solution.nt"))?;
    let empty_nt = read_lab_file(&lab_dir.join("evidence_empty.nt"))?;
    let hostile_nt = read_lab_file(&lab_dir.join("evidence_hostile.nt"))?;
    let planted = read_planted(&lab_dir.join("planted"))?;
    let contract = parse_grading(&grading_yaml)?;
    let invariants = vec![
        eval_g1(&starter_nt, &solution_nt, &grading_yaml)?,
        eval_g2(&planted, &grading_yaml),
        eval_g3(&empty_nt, &hostile_nt, &grading_yaml),
        eval_g4(&solution_nt, &grading_yaml, eval_fn)?,
        eval_g5(
            &contract,
            &grading_yaml,
            &behaviour_yaml,
            &starter_nt,
            &planted,
        ),
        eval_g6(
            &contract,
            &grading_yaml,
            &starter_nt,
            &solution_nt,
            &planted,
        ),
    ];
    Ok(SelftestReceipt {
        lab_id: contract.lab_id,
        passed: invariants.iter().all(|i| i.passed),
        planted_count: planted.len(),
        invariants,
    })
}

pub fn run_selftest(lab_dir: &Path) -> Result<SelftestReceipt, GradeError> {
    run_selftest_with(lab_dir, default_eval)
}

pub fn render_selftest(
    receipt: &SelftestReceipt,
    format: GradeFormat,
) -> Result<String, GradeError> {
    match format {
        GradeFormat::Text => {
            let mut out = String::new();
            let status = if receipt.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "SELFTEST {status} lab={} planted={}",
                receipt.lab_id, receipt.planted_count
            );
            for i in &receipt.invariants {
                let st = if i.passed { "PASS" } else { "FAIL" };
                let _ = writeln!(out, "  {st} {}: {}", i.id, i.detail);
            }
            Ok(out)
        }
        GradeFormat::Json => Ok(format!(
            "{}\n",
            serde_json::to_string(receipt).unwrap_or_else(|_| "{}".into())
        )),
        GradeFormat::Coursera | GradeFormat::Edx => Err(GradeError::Malformed(
            "selftest supports `--format text` or `--format json`".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn lab_fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/selftest_lab")
    }

    fn copy_dir(src: &Path, dst: &Path) {
        std::fs::create_dir_all(dst).expect("mkdir");
        for e in std::fs::read_dir(src).expect("readdir").flatten() {
            let (from, to) = (e.path(), dst.join(e.file_name()));
            if from.is_dir() {
                copy_dir(&from, &to);
            } else {
                std::fs::copy(&from, &to).expect("copy");
            }
        }
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!("pv-grade-{tag}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("mkdir");
            Self(p)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn clone_lab(tag: &str) -> TempDir {
        let d = TempDir::new(tag);
        copy_dir(&lab_fixture(), d.path());
        d
    }

    fn rewrite_all_shas(dir: &Path, new_grading_yaml: &str) {
        let old = "c7933bd88ca51385a6984c7c50d09a317ff395cb964b419a6ba5da52d3d73e16";
        let new = crate::contract_sha256(new_grading_yaml);
        let mut paths = vec![
            dir.join("evidence_starter.nt"),
            dir.join("evidence_solution.nt"),
            dir.join("evidence_hostile.nt"),
        ];
        for e in std::fs::read_dir(dir.join("planted"))
            .expect("planted")
            .flatten()
        {
            if e.path().extension().and_then(|s| s.to_str()) == Some("nt") {
                paths.push(e.path());
            }
        }
        for p in paths {
            let t = std::fs::read_to_string(&p).expect("read");
            std::fs::write(&p, t.replace(old, &new)).expect("write");
        }
    }

    fn failed_ids(r: &SelftestReceipt) -> Vec<&str> {
        r.invariants
            .iter()
            .filter(|i| !i.passed)
            .map(|i| i.id.as_str())
            .collect()
    }

    #[test]
    fn canonical_selftest_lab_passes_all_six_invariants() {
        let r = run_selftest(&lab_fixture()).expect("selftest");
        assert!(r.passed && r.exit_code() == 0 && r.planted_count == 5 && r.invariants.len() == 6);
        let t = render_selftest(&r, GradeFormat::Text).expect("text");
        assert_eq!(t, render_selftest(&r, GradeFormat::Text).expect("det"));
        assert!(t.starts_with("SELFTEST PASS lab=selftest-lab planted=5"));
    }

    #[test]
    fn g1_planted_starter_passing_is_caught() {
        let d = clone_lab("g1");
        std::fs::copy(
            d.path().join("evidence_solution.nt"),
            d.path().join("evidence_starter.nt"),
        )
        .expect("g1");
        let r = run_selftest(d.path()).expect("g1");
        assert!(
            !r.passed && r.exit_code() == 1 && failed_ids(&r).contains(&"G1"),
            "{:?}",
            r.invariants
        );
    }

    #[test]
    fn g2_planted_wrong_passing_or_too_few_is_caught() {
        let d = clone_lab("g2");
        std::fs::copy(
            d.path().join("evidence_solution.nt"),
            d.path().join("planted/wrong_03.nt"),
        )
        .expect("g2a");
        let r = run_selftest(d.path()).expect("g2a");
        assert!(
            !r.passed && failed_ids(&r) == vec!["G2"],
            "{:?}",
            r.invariants
        );
        std::fs::remove_file(d.path().join("planted/wrong_05.nt")).expect("g2b");
        let r2 = run_selftest(d.path()).expect("g2b");
        assert!(
            !r2.passed && failed_ids(&r2).contains(&"G2"),
            "{:?}",
            r2.invariants
        );
    }

    #[test]
    fn g3_planted_hostile_passing_is_caught() {
        let d = clone_lab("g3");
        let sol = std::fs::read_to_string(d.path().join("evidence_solution.nt")).expect("sol");
        std::fs::write(d.path().join("evidence_hostile.nt"), format!("{sol}<https://ont.paiml.dev/v1alpha1/grade/ev/solution> <https://ont.paiml.dev/v1alpha1/grade/claim> \"PASS\" .\n")).expect("g3");
        let r = run_selftest(d.path()).expect("g3");
        assert!(
            !r.passed && failed_ids(&r) == vec!["G3"],
            "{:?}",
            r.invariants
        );
    }

    #[test]
    fn g4_planted_nondeterminism_is_caught() {
        let mut n = 0_u32;
        let r = run_selftest_with(&lab_fixture(), |ev, gc| {
            let mut p = default_eval(ev, gc)?;
            n += 1;
            if n == 2 {
                p.0.push(' ');
            }
            Ok(p)
        })
        .expect("g4");
        assert!(
            !r.passed && failed_ids(&r) == vec!["G4"],
            "{:?}",
            r.invariants
        );
    }

    #[test]
    fn g5_planted_orphan_clause_is_caught() {
        let d = clone_lab("g5");
        let mut g5 = std::fs::read_to_string(d.path().join("grading.yaml")).expect("g5");
        g5.push_str("  - {id: g4, behaviour_clause_id: c999, points: 0, required: false, visibility: public, message: \"orphan\"}\n");
        std::fs::write(d.path().join("grading.yaml"), &g5).expect("w5");
        rewrite_all_shas(d.path(), &g5);
        let r = run_selftest(d.path()).expect("g5");
        assert!(
            !r.passed && failed_ids(&r) == vec!["G5"],
            "{:?}",
            r.invariants
        );
    }

    #[test]
    fn g6_planted_private_leak_in_public_clause_is_caught() {
        let d = clone_lab("g6");
        let g6 = std::fs::read_to_string(d.path().join("grading.yaml"))
            .expect("g6")
            .replace(
                "run cargo check",
                "check wrong_01 before hidden edge-case check failed",
            );
        std::fs::write(d.path().join("grading.yaml"), &g6).expect("w6");
        rewrite_all_shas(d.path(), &g6);
        let r = run_selftest(d.path()).expect("g6");
        assert!(
            !r.passed && failed_ids(&r) == vec!["G6"],
            "{:?}",
            r.invariants
        );
    }
}
