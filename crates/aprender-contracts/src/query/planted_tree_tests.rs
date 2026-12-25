//! A planted tree for the cross-project tests: one checkout and its neighbours, all made here.
//!
//! `CrossProjectIndex::build` reads every folder beside the checkout it is given. A test that hands
//! it the real checkout searches whatever happens to lie there.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::types::ContractEntry;
use super::ContractIndex;

const APRENDER_LIB: &str = "#[contract(\"softmax-kernel-v1\", equation = \"softmax\")]\n\
pub fn softmax() {}\n\
#[contract(\"kmeans-kernel-v1\", equation = \"assign\")]\n\
pub fn assign() {}\n";

const APRENDER_METRICS: &str = "#[contract(\"metrics-regression-v1\", equation = \"r_squared\")]\n\
pub fn r_squared() {}\n";

const TRUENO_LIB: &str = "// KAIZEN-015: fused softmax backward\n\
#[contract(\"softmax-kernel-v1\", equation = \"softmax\")]\n\
pub fn softmax() {}\n";

const ENTRENAR_BINDING: &str = "version: 1.0.0\ntarget_crate: entrenar\nbindings:\n\
- {contract: softmax-kernel-v1.yaml, equation: softmax, status: partial}\n\
- {contract: kmeans-kernel-v1.yaml, equation: assign, status: not_implemented}\n";

const OUTSIDER_BINDING: &str = "version: 1.0.0\ntarget_crate: outsider\nbindings:\n\
- {contract: softmax-kernel-v1.yaml, equation: softmax, status: implemented}\n";

pub(super) struct PlantedTree {
    dir: tempfile::TempDir,
}

impl PlantedTree {
    /// `checkout` (the contracts repo) beside three neighbours: `aprender` (annotations),
    /// `entrenar` (a binding file) and `trueno` (an annotation, a KAIZEN comment, a git commit).
    ///
    /// Not neighbours: `notes` has no `Cargo.toml`, and `elsewhere/outsider` lies one level down.
    pub(super) fn new() -> Self {
        let tree = Self {
            dir: tempfile::tempdir().expect("tempdir"),
        };
        for name in ["checkout", "aprender", "entrenar", "trueno"] {
            let manifest = format!("[package]\nname = \"{name}\"\n");
            tree.put(&format!("{name}/Cargo.toml"), &manifest);
        }
        // The checkout has annotations of its own: the index must leave the checkout out.
        tree.put("checkout/src/lib.rs", APRENDER_LIB);
        tree.put("notes/src/lib.rs", APRENDER_LIB);
        tree.put("aprender/src/lib.rs", APRENDER_LIB);
        tree.put("aprender/src/metrics/mod.rs", APRENDER_METRICS);
        tree.put("entrenar/binding.yaml", ENTRENAR_BINDING);
        tree.put("trueno/src/lib.rs", TRUENO_LIB);
        tree.put(
            "elsewhere/outsider/contracts/outsider/binding.yaml",
            OUTSIDER_BINDING,
        );
        commit(&tree.path("trueno"), "perf: KAIZEN-016 after C-SM-001");
        tree
    }

    pub(super) fn path(&self, relative: &str) -> PathBuf {
        self.dir.path().join(relative)
    }

    /// Two contracts of the checkout: one found by "softmax", one by "clustering".
    pub(super) fn index(&self) -> ContractIndex {
        ContractIndex::from_entries(vec![
            self.entry("softmax-kernel-v1", "softmax", "softmax", 0),
            self.entry("kmeans-kernel-v1", "clustering", "assign", 1),
        ])
    }

    fn entry(&self, stem: &str, words: &str, equation: &str, kani: usize) -> ContractEntry {
        let path = self.path(&format!("checkout/contracts/{stem}.yaml"));
        ContractEntry {
            stem: stem.into(),
            path: path.display().to_string(),
            description: words.into(),
            equations: vec![equation.into()],
            obligation_types: vec![],
            properties: vec![],
            references: vec![],
            depends_on: vec![],
            is_registry: false,
            kind: Default::default(),
            obligation_count: kani + 2,
            falsification_count: 0,
            kani_count: kani,
            corpus_text: words.into(),
        }
    }

    fn put(&self, relative: &str, text: &str) {
        let path = self.path(relative);
        std::fs::create_dir_all(path.parent().expect("a planted file has a folder"))
            .expect("mkdir");
        std::fs::write(path, text).expect("write a planted file");
    }
}

/// One new commit in a repository of its own. The caller's git variables and hooks stay out of it.
pub(super) fn commit(repo: &Path, subject: &str) {
    for args in [
        &["init", "-q"][..],
        &["config", "user.name", "planted"],
        &["config", "user.email", "planted@example.invalid"],
        &["config", "commit.gpgsign", "false"],
        &["config", "core.hooksPath", ".no-hooks"],
        &["commit", "-q", "--allow-empty", "-m", subject],
    ] {
        let status = Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_COMMON_DIR")
            .env_remove("GIT_INDEX_FILE")
            .status()
            .expect("git is runnable");
        assert!(status.success(), "git {args:?} failed");
    }
}
