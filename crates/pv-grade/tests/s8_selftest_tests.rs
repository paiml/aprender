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

    fn replace_all_nt(&self, from: &str, to: &str) {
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
            let updated = self.read(rel).replace(from, to);
            self.write(rel, &updated);
        }
    }

    fn rehash_grading(&self, new_gr: &str) {
        self.write("grading.yaml", new_gr);
        let new_sha = contract_sha256(new_gr);
        self.replace_all_nt(ORIG_SHA, &new_sha);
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
    lab_orphan.write(
        "evidence_solution.nt",
        &append_passing_fact(&lab_orphan.read("evidence_solution.nt"), "c999"),
    );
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

#[test]
fn adversarial_g6_rejects_public_id_behaviour_clause_id_and_lab_id_leaks() {
    let lab_id_leak = TempLab::copy_canonical();
    let gr_id = lab_id_leak
        .read("grading.yaml")
        .replace("id: g1,", "id: wrong_01,");
    lab_id_leak.rehash_grading(&gr_id);
    assert_fails_only(lab_id_leak.path(), "G6");

    let lab_bci = TempLab::copy_canonical();
    lab_bci.write(
        "behaviour.yaml",
        &lab_bci.read("behaviour.yaml").replace("c1", "wrong_01"),
    );
    lab_bci.replace_all_nt("\"c1\"", "\"wrong_01\"");
    let gr_bci = lab_bci
        .read("grading.yaml")
        .replace("behaviour_clause_id: c1", "behaviour_clause_id: wrong_01");
    lab_bci.rehash_grading(&gr_bci);
    assert_fails_only(lab_bci.path(), "G6");

    let lab_name = TempLab::copy_canonical();
    lab_name.write(
        "behaviour.yaml",
        &lab_name
            .read("behaviour.yaml")
            .replace("selftest-lab", "wrong_01"),
    );
    lab_name.replace_all_nt("\"selftest-lab\"", "\"wrong_01\"");
    let gr_name = lab_name
        .read("grading.yaml")
        .replace("lab_id: selftest-lab", "lab_id: wrong_01");
    lab_name.rehash_grading(&gr_name);
    assert_fails_only(lab_name.path(), "G6");
}

#[test]
fn adversarial_g5_unreferenced_behaviour_clause_fails_and_trimmed_ids_pass() {
    let lab_unref = TempLab::copy_canonical();
    lab_unref.write(
        "behaviour.yaml",
        "lab_id: selftest-lab\nclauses: [{id: c1}, {id: c2}, {id: c3}]\n",
    );
    assert_fails_only(lab_unref.path(), "G5");

    let lab_trim = TempLab::copy_canonical();
    lab_trim.write(
        "behaviour.yaml",
        "lab_id: selftest-lab\nclauses: [{id: \" c1 \"}, {id: c2}]\n",
    );
    lab_trim.replace_all_nt("\"c1\"", "\" c1 \"");
    let gr_trim = lab_trim
        .read("grading.yaml")
        .replace("behaviour_clause_id: c1", "behaviour_clause_id: \" c1 \"");
    lab_trim.rehash_grading(&gr_trim);
    let r = run_selftest(lab_trim.path()).expect("trimmed clause ids should pass");
    assert!(r.passed, "expected pass with trimmed ids: {r:?}");
}

#[test]
fn adversarial_g3_rejects_comment_only_pass_in_hostile_evidence() {
    let lab_comment = TempLab::copy_canonical();
    let hos = lab_comment
        .read("evidence_hostile.nt")
        .replace(
            "<https://ont.paiml.dev/v1alpha1/grade/ev/hostile> <https://ont.paiml.dev/v1alpha1/grade/claim> \"PASS\" .",
            "# PASS",
        );
    lab_comment.write("evidence_hostile.nt", &hos);
    assert_fails_only(lab_comment.path(), "G3");
}

#[cfg(unix)]
#[test]
fn adversarial_load_lab_rejects_symlinks_and_non_utf8_planted_filenames() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    use std::os::unix::fs::symlink;

    let lab_file = TempLab::copy_canonical();
    let target = lab_file.path().join("planted/wrong_05.nt");
    fs::remove_file(&target).expect("rm wrong_05");
    symlink("../evidence_starter.nt", &target).expect("symlink planted file");
    assert!(matches!(
        run_selftest(lab_file.path()),
        Err(GradeError::Malformed(_))
    ));

    let lab_req = TempLab::copy_canonical();
    let gr = lab_req.path().join("grading.yaml");
    fs::remove_file(&gr).expect("rm grading.yaml");
    symlink("behaviour.yaml", &gr).expect("symlink grading.yaml");
    assert!(matches!(
        run_selftest(lab_req.path()),
        Err(GradeError::Malformed(_))
    ));

    let lab_pdir = TempLab::copy_canonical();
    let pdir = lab_pdir.path().join("planted");
    let real_pdir = lab_pdir.path().join("planted_real");
    fs::rename(&pdir, &real_pdir).expect("rename planted");
    symlink(&real_pdir, &pdir).expect("symlink planted dir");
    assert!(matches!(
        run_selftest(lab_pdir.path()),
        Err(GradeError::Malformed(_))
    ));

    let lab_root = TempLab::copy_canonical();
    let root_link = std::env::temp_dir().join(format!("pv_grade_s8_link_{}", std::process::id()));
    let _ = fs::remove_file(&root_link);
    symlink(lab_root.path(), &root_link).expect("symlink lab_dir");
    let res = run_selftest(&root_link);
    let _ = fs::remove_file(&root_link);
    assert!(matches!(res, Err(GradeError::Malformed(_))));

    let lab_utf8 = TempLab::copy_canonical();
    let bad_name = OsString::from_vec(b"bad\xff.nt".to_vec());
    let bad_path = lab_utf8.path().join("planted").join(bad_name);
    fs::write(&bad_path, lab_utf8.read("planted/wrong_01.nt")).expect("write non-utf8 nt");
    assert!(matches!(
        run_selftest(lab_utf8.path()),
        Err(GradeError::Malformed(_))
    ));
}

#[cfg(unix)]
#[test]
fn adversarial_load_lab_rejects_trailing_slash_symlink() {
    use std::os::unix::fs::symlink;

    let lab_root = TempLab::copy_canonical();
    let root_link =
        std::env::temp_dir().join(format!("pv_grade_s8_slash_link_{}", std::process::id()));
    let _ = fs::remove_file(&root_link);
    symlink(lab_root.path(), &root_link).expect("symlink lab_dir");
    let dir_with_slash = PathBuf::from(format!("{}/", root_link.display()));
    let res = run_selftest(&dir_with_slash);
    let _ = fs::remove_file(&root_link);
    assert!(matches!(res, Err(GradeError::Malformed(_))), "got {res:?}");
}

#[test]
fn adversarial_g6_rejects_trimmed_private_tokens_and_case_insensitive_planted_names() {
    let lab_ws = TempLab::copy_canonical();
    lab_ws.write(
        "behaviour.yaml",
        "lab_id: selftest-lab\nclauses: [{id: c1}, {id: \" c2 \"}]\n",
    );
    lab_ws.replace_all_nt("\"c2\"", "\" c2 \"");
    let gr_ws = lab_ws
        .read("grading.yaml")
        .replace("id: g2,", "id: \" g2 \",")
        .replace("behaviour_clause_id: c2", "behaviour_clause_id: \" c2 \"")
        .replace("build failed", "\"build failed (g2) [c2]\"");
    lab_ws.rehash_grading(&gr_ws);
    assert_fails_only(lab_ws.path(), "G6");

    let lab_case = TempLab::copy_canonical();
    let gr_case = lab_case
        .read("grading.yaml")
        .replace("build failed", "see wrong_01");
    lab_case.rehash_grading(&gr_case);
    fs::rename(
        lab_case.path().join("planted/wrong_01.nt"),
        lab_case.path().join("planted/Wrong_01.nt"),
    )
    .expect("rename wrong_01.nt to Wrong_01.nt");
    assert_fails_only(lab_case.path(), "G6");
}

#[test]
fn adversarial_g5_duplicate_trimmed_behaviour_clause_ids_fail() {
    let lab_dup = TempLab::copy_canonical();
    lab_dup.write(
        "behaviour.yaml",
        "lab_id: selftest-lab\nclauses: [{id: c1}, {id: \" c1 \"}, {id: c2}]\n",
    );
    let r = run_selftest(lab_dup.path()).expect("selftest returns receipt");
    assert!(!r.passed);
    let g5 = r.invariants.iter().find(|i| i.id == "G5").expect("G5");
    assert!(!g5.passed);
    assert_eq!(g5.detail, "dup/empty id");
    assert_fails_only(lab_dup.path(), "G5");
}

#[test]
fn adversarial_g1_g5_reject_optional_zero_point_fail_not_run_and_empty_facts() {
    let setup_c3 = |points: u64| {
        let lab = TempLab::copy_canonical();
        lab.write(
            "behaviour.yaml",
            "lab_id: selftest-lab\nclauses: [{id: c1}, {id: c2}, {id: c3}]\n",
        );
        let gr = format!(
            "{}  - {{id: g3, behaviour_clause_id: c3, points: {points}, required: false, visibility: public, message: optional check}}\n",
            lab.read("grading.yaml")
        );
        lab.rehash_grading(&gr);
        lab
    };

    let lab_opt_fail = setup_c3(0);
    for rel in [
        "evidence_starter.nt",
        "planted/wrong_01.nt",
        "planted/wrong_02.nt",
        "planted/wrong_03.nt",
        "planted/wrong_04.nt",
    ] {
        lab_opt_fail.write(rel, &append_passing_fact(&lab_opt_fail.read(rel), "c3"));
    }
    lab_opt_fail.write(
        "planted/wrong_05.nt",
        &append_passing_fact(&lab_opt_fail.read("planted/wrong_05.nt"), "c3").replace(
            "<https://ont.paiml.dev/v1alpha1/grade/fact/extra/c3> <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"",
            "<https://ont.paiml.dev/v1alpha1/grade/fact/extra/c3> <https://ont.paiml.dev/v1alpha1/grade/passed> \"false\"",
        ),
    );
    let sol_fail = append_passing_fact(&lab_opt_fail.read("evidence_solution.nt"), "c3")
        .replace(
            "<https://ont.paiml.dev/v1alpha1/grade/fact/extra/c3> <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"",
            "<https://ont.paiml.dev/v1alpha1/grade/fact/extra/c3> <https://ont.paiml.dev/v1alpha1/grade/passed> \"false\"",
        );
    lab_opt_fail.write("evidence_solution.nt", &sol_fail);
    assert_fails_only(lab_opt_fail.path(), "G1");

    let lab_opt_not_run = setup_c3(0);
    for rel in [
        "evidence_starter.nt",
        "planted/wrong_01.nt",
        "planted/wrong_02.nt",
        "planted/wrong_03.nt",
        "planted/wrong_04.nt",
    ] {
        lab_opt_not_run.write(rel, &append_passing_fact(&lab_opt_not_run.read(rel), "c3"));
    }
    lab_opt_not_run.write(
        "planted/wrong_05.nt",
        &append_passing_fact(&lab_opt_not_run.read("planted/wrong_05.nt"), "c3").replace(
            "<https://ont.paiml.dev/v1alpha1/grade/fact/extra/c3> <https://ont.paiml.dev/v1alpha1/grade/passed> \"true\"",
            "<https://ont.paiml.dev/v1alpha1/grade/fact/extra/c3> <https://ont.paiml.dev/v1alpha1/grade/passed> \"false\"",
        ),
    );
    assert_fails_only(lab_opt_not_run.path(), "G1");

    let lab_empty_facts_g5 = setup_c3(10);
    for rel in [
        "evidence_starter.nt",
        "evidence_solution.nt",
        "planted/wrong_01.nt",
        "planted/wrong_02.nt",
        "planted/wrong_03.nt",
        "planted/wrong_04.nt",
    ] {
        lab_empty_facts_g5.write(
            rel,
            &append_passing_fact(&lab_empty_facts_g5.read(rel), "c3"),
        );
    }
    assert_fails_only(lab_empty_facts_g5.path(), "G5");
}

#[cfg(unix)]
#[test]
fn adversarial_load_lab_rejects_parent_dir_and_intermediate_symlink() {
    use std::os::unix::fs::symlink;

    let lab_root = TempLab::copy_canonical();
    let root_link =
        std::env::temp_dir().join(format!("pv_grade_s8_r3_link_{}", std::process::id()));
    let _ = fs::remove_file(&root_link);
    symlink(lab_root.path(), &root_link).expect("symlink lab_dir");

    let parent_bypass = root_link.join("planted").join("..");
    let res_parent = run_selftest(&parent_bypass);
    assert!(
        matches!(res_parent, Err(GradeError::Malformed(_))),
        "got {res_parent:?}"
    );

    let nested_real =
        std::env::temp_dir().join(format!("pv_grade_s8_r3_real_{}", std::process::id()));
    let _ = fs::remove_dir_all(&nested_real);
    fs::create_dir_all(&nested_real).expect("mkdir nested_real");
    copy_dir(Path::new(LAB), &nested_real.join("nested"));
    let nested_link =
        std::env::temp_dir().join(format!("pv_grade_s8_r3_nlink_{}", std::process::id()));
    let _ = fs::remove_file(&nested_link);
    symlink(&nested_real, &nested_link).expect("symlink nested parent");
    let res_nested = run_selftest(&nested_link.join("nested"));
    let _ = fs::remove_file(&root_link);
    let _ = fs::remove_file(&nested_link);
    let _ = fs::remove_dir_all(&nested_real);
    assert!(
        matches!(res_nested, Err(GradeError::Malformed(_))),
        "got {res_nested:?}"
    );
}

#[test]
fn adversarial_g6_rejects_unicode_case_folding_leak() {
    let lab = TempLab::copy_canonical();
    let gr = lab
        .read("grading.yaml")
        .replace("hidden edge hint", "Überprüfen")
        .replace("build failed", "check überprüfen");
    lab.rehash_grading(&gr);
    assert_fails_only(lab.path(), "G6");
}
