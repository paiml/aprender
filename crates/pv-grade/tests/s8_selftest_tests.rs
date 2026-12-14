use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use pv_grade::{
    contract_sha256, format_verdict, judge_contract_with_options, render_selftest, run_selftest,
    run_selftest_with_eval, GradeError, GradeOptions, VerdictFormat,
};
use serde_json::Value;

const LAB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/selftest_lab");
const ORIG_SHA: &str = "7eb87351594e326944f8ae51c81b4294b35c68c044753e139721708bb4eb5ddb";
static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempLab {
    dir: PathBuf,
}

impl TempLab {
    fn copy_canonical() -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("pv_grade_s8_{}_{id}", std::process::id()));
        copy_dir(Path::new(LAB), &dir);
        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }

    fn read(&self, rel: &str) -> String {
        fs::read_to_string(self.dir.join(rel)).expect("read lab file")
    }

    fn write(&self, rel: &str, text: &str) {
        fs::write(self.dir.join(rel), text).expect("write lab file");
    }

    fn rehash_grading(&self, new_gr: &str) {
        self.write("grading.yaml", new_gr);
        let new_sha = contract_sha256(new_gr);
        for rel in [
            "evidence_starter.nt",
            "evidence_solution.nt",
            "evidence_hostile.nt",
            "planted/wrong_01.nt",
            "planted/wrong_02.nt",
            "planted/wrong_03.nt",
            "planted/wrong_04.nt",
            "planted/wrong_05.nt",
        ] {
            let updated = self.read(rel).replace(ORIG_SHA, &new_sha);
            self.write(rel, &updated);
        }
    }
}

impl Drop for TempLab {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("mkdir dst");
    for entry in fs::read_dir(src).expect("read_dir src") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file_type");
        let target = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("copy file");
        }
    }
}

fn assert_fails_only(dir: &Path, expected_inv: &str) {
    let r = run_selftest(dir).expect("selftest runs and returns receipt");
    assert!(!r.passed, "expected selftest failure for {expected_inv}");
    assert_eq!(r.exit_code(), 1);
    let failed: Vec<&str> = r
        .invariants
        .iter()
        .filter(|i| !i.passed)
        .map(|i| i.id.as_str())
        .collect();
    assert_eq!(failed, vec![expected_inv], "receipt: {r:?}");
}

fn append_passing_fact(nt: &str, clause_id: &str) -> String {
    let subj = nt.split_whitespace().next().expect("subject iri");
    let fact_iri = format!("<https://ont.paiml.dev/v1alpha1/grade/fact/extra/{clause_id}>");
    format!(
        "{nt}{subj} <https://ont.paiml.dev/v1alpha1/grade/fact> {fact_iri} .\n\
         {fact_iri} <https://ont.paiml.dev/v1alpha1/grade/clauseId> \"{clause_id}\" .\n\
         {fact_iri} <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"^^<http://www.w3.org/2001/XMLSchema#boolean> .\n"
    )
}

#[test]
fn canonical_selftest_lab_passes_all_six_invariants_and_renders() {
    let r = run_selftest(Path::new(LAB)).expect("canonical selftest passes");
    assert!(r.passed);
    assert_eq!(r.exit_code(), 0);
    assert_eq!(r.lab_id, "selftest-lab");
    assert_eq!(r.planted_count, 5);
    assert_eq!(r.invariants.len(), 6);
    assert!(r.invariants.iter().all(|i| i.passed));

    let t1 = render_selftest(&r, VerdictFormat::Text).expect("render text 1");
    let t2 = render_selftest(&r, VerdictFormat::Text).expect("render text 2");
    assert_eq!(t1, t2);
    assert!(t1.starts_with("SELFTEST PASS lab=selftest-lab planted=5\n"));
    for id in ["G1", "G2", "G3", "G4", "G5", "G6"] {
        assert!(t1.contains(&format!("PASS {id}:")), "missing {id} in {t1}");
    }

    let j1 = render_selftest(&r, VerdictFormat::Json).expect("render json 1");
    let j2 = render_selftest(&r, VerdictFormat::Json).expect("render json 2");
    assert_eq!(j1, j2);
    let v: Value = serde_json::from_str(&j1).expect("valid json");
    assert_eq!(v["lab_id"], "selftest-lab");
    assert_eq!(v["passed"], true);
    assert_eq!(v["planted_count"], 5);
    assert_eq!(
        v["invariants"].as_array().expect("invariants array").len(),
        6
    );

    for bad_fmt in [VerdictFormat::Coursera, VerdictFormat::Edx] {
        let err = render_selftest(&r, bad_fmt).expect_err("unsupported selftest format");
        assert!(matches!(err, GradeError::Unsupported(_)));
        assert_eq!(err.exit_code(), 3);
    }

    let gr = fs::read_to_string(Path::new(LAB).join("grading.yaml")).expect("read gr");
    let sol = fs::read_to_string(Path::new(LAB).join("evidence_solution.nt")).expect("read sol");
    let pv = judge_contract_with_options(&gr, &sol, GradeOptions { public_only: true })
        .expect("public_only verdict");
    for fmt in [
        VerdictFormat::Text,
        VerdictFormat::Json,
        VerdictFormat::Coursera,
        VerdictFormat::Edx,
    ] {
        let out = format_verdict(&pv, fmt).expect("format public verdict");
        assert!(out.contains("PRACTICE"));
        for secret in ["g2", "c2", "hidden edge check failed", "hidden edge hint"] {
            assert!(!out.contains(secret), "{fmt:?} leaked {secret}");
        }
    }
}

#[test]
fn planted_defect_g1_starter_passes_and_solution_fails() {
    let lab = TempLab::copy_canonical();
    lab.write("evidence_starter.nt", &lab.read("evidence_solution.nt"));
    assert_fails_only(lab.path(), "G1");

    let lab2 = TempLab::copy_canonical();
    lab2.write("evidence_solution.nt", &lab2.read("evidence_starter.nt"));
    assert_fails_only(lab2.path(), "G1");
}

#[test]
fn planted_defect_g2_too_few_and_passing_planted() {
    let lab_few = TempLab::copy_canonical();
    fs::remove_file(lab_few.path().join("planted/wrong_05.nt")).expect("remove wrong_05");
    assert_fails_only(lab_few.path(), "G2");

    let lab_pass = TempLab::copy_canonical();
    lab_pass.write(
        "planted/wrong_03.nt",
        &lab_pass.read("evidence_solution.nt"),
    );
    assert_fails_only(lab_pass.path(), "G2");
}

#[test]
fn planted_defect_g3_hostile_passing_and_non_empty_empty_graph() {
    let lab_hostile = TempLab::copy_canonical();
    let claim = "<https://ont.paiml.dev/v1alpha1/grade/ev/solution> <https://ont.paiml.dev/v1alpha1/grade/claim> \"PASS\" .\n";
    let poisoned = format!("{}{claim}", lab_hostile.read("evidence_solution.nt"));
    lab_hostile.write("evidence_hostile.nt", &poisoned);
    assert_fails_only(lab_hostile.path(), "G3");

    let lab_nonempty = TempLab::copy_canonical();
    lab_nonempty.write(
        "evidence_empty.nt",
        &lab_nonempty.read("evidence_starter.nt"),
    );
    assert_fails_only(lab_nonempty.path(), "G3");
}

#[test]
fn planted_defect_g4_nondeterministic_judge_output() {
    let mut n = 0_u32;
    let r = run_selftest_with_eval(Path::new(LAB), |_, _| {
        n += 1;
        Ok((format!("run-{n}"), format!("{{\"run\":{n}}}")))
    })
    .expect("selftest runs with custom eval");
    assert!(!r.passed);
    assert_eq!(r.exit_code(), 1);
    let failed: Vec<&str> = r
        .invariants
        .iter()
        .filter(|i| !i.passed)
        .map(|i| i.id.as_str())
        .collect();
    assert_eq!(failed, vec!["G4"]);
}

#[test]
fn planted_defect_g5_orphan_and_dead_clause() {
    let lab_orphan = TempLab::copy_canonical();
    let orphan_gr = format!(
        "{}  - {{id: g3, behaviour_clause_id: c999, points: 0, required: false, visibility: public, message: orphan check}}\n",
        lab_orphan.read("grading.yaml")
    );
    lab_orphan.rehash_grading(&orphan_gr);
    assert_fails_only(lab_orphan.path(), "G5");

    let lab_dead = TempLab::copy_canonical();
    lab_dead.write(
        "behaviour.yaml",
        "lab_id: selftest-lab\nclauses: [{id: c1}, {id: c2}, {id: c3}]\n",
    );
    let dead_gr = format!(
        "{}  - {{id: g3, behaviour_clause_id: c3, points: 0, required: false, visibility: public, message: always passes}}\n",
        lab_dead.read("grading.yaml")
    );
    lab_dead.rehash_grading(&dead_gr);
    for rel in [
        "evidence_starter.nt",
        "evidence_solution.nt",
        "planted/wrong_01.nt",
        "planted/wrong_02.nt",
        "planted/wrong_03.nt",
        "planted/wrong_04.nt",
        "planted/wrong_05.nt",
    ] {
        let updated = append_passing_fact(&lab_dead.read(rel), "c3");
        lab_dead.write(rel, &updated);
    }
    assert_fails_only(lab_dead.path(), "G5");
}

#[test]
fn planted_defect_g6_leaked_private_hint_planted_name_and_no_public() {
    let lab_hint = TempLab::copy_canonical();
    let leak_hint = lab_hint
        .read("grading.yaml")
        .replace("run cargo check", "check hidden edge hint");
    lab_hint.rehash_grading(&leak_hint);
    assert_fails_only(lab_hint.path(), "G6");

    let lab_planted = TempLab::copy_canonical();
    let leak_planted = lab_planted
        .read("grading.yaml")
        .replace("run cargo check", "see wrong_01");
    lab_planted.rehash_grading(&leak_planted);
    assert_fails_only(lab_planted.path(), "G6");

    let lab_no_pub = TempLab::copy_canonical();
    let no_pub = lab_no_pub
        .read("grading.yaml")
        .replace("visibility: public", "visibility: private");
    lab_no_pub.rehash_grading(&no_pub);
    assert_fails_only(lab_no_pub.path(), "G6");
}
