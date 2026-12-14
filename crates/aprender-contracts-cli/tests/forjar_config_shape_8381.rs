//! #8381 PVG-SH2: the forjar config shape accepts the valid fixture and refuses every rejecting fixture.
//!
//! Exit 0 is the only pass. Each `reject-*.nt` must exit 1 and must report the one component it was written to
//! break, so a constraint that silently stops firing fails here.

use std::path::{Path, PathBuf};
use std::process::Command;

use provable_contracts::ontology::{ntriples, shapes};

const SHAPE_STEM: &str = "forjar-config-shape-v1";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn shape_path() -> PathBuf {
    root().join("tests/fixtures/ont/forjar-config-shape/forjar-config-shape-v1.yaml")
}

fn fixture_dir() -> PathBuf {
    root().join("tests/fixtures/ont/forjar-config-shape")
}

fn pv_exit(data: &Path) -> i32 {
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .arg("shape-validate")
        .arg(data)
        .arg("--shapes")
        .arg(shape_path())
        .output()
        .expect("pv spawns");
    out.status.code().expect("pv exits with a code")
}

fn components(data: &Path) -> Vec<&'static str> {
    let text = std::fs::read_to_string(data).expect("fixture reads");
    let graph = ntriples::parse(&text).expect("fixture parses");
    let shape_text = std::fs::read_to_string(shape_path()).expect("shape reads");
    let parsed = shapes::parse_shapes_str(SHAPE_STEM, &shape_text).expect("shape parses");
    shapes::validate(&graph, &parsed)
        .results
        .iter()
        .map(|r| r.component)
        .collect()
}

/// Each rejecting fixture, and the one component it is written to break.
const REJECTS: &[(&str, &str)] = &[
    ("reject-config-without-resource.nt", "minCount"),
    ("reject-missing-resource-type.nt", "minCount"),
    ("reject-two-machines.nt", "maxCount"),
    ("reject-unknown-resource-type.nt", "in"),
    ("reject-bad-file-mode.nt", "pattern"),
    ("reject-empty-name.nt", "minLength"),
    ("reject-literal-machine.nt", "nodeKind"),
    ("reject-machine-not-a-machine.nt", "class"),
    ("reject-resource-not-a-resource.nt", "class"),
    ("reject-address-typed.nt", "datatype"),
];

#[test]
fn the_valid_fixture_conforms_at_exit_0() {
    let valid = fixture_dir().join("valid.nt");
    assert_eq!(pv_exit(&valid), 0, "valid.nt must conform");
    assert!(
        components(&valid).is_empty(),
        "valid.nt must report nothing"
    );
}

#[test]
fn every_rejecting_fixture_is_refused_at_exit_1_for_its_constraint() {
    for (name, component) in REJECTS {
        let fixture = fixture_dir().join(name);
        assert_eq!(pv_exit(&fixture), 1, "{name} must be refused at exit 1");
        assert!(
            components(&fixture).contains(component),
            "{name} must fail the `{component}` constraint, got {:?}",
            components(&fixture)
        );
    }
}

#[test]
fn every_fixture_on_disk_is_covered_by_the_test() {
    let mut on_disk: Vec<String> = std::fs::read_dir(fixture_dir())
        .expect("fixture directory reads")
        .map(|e| {
            e.expect("directory entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .filter(|n| n.ends_with(".nt"))
        .collect();
    on_disk.sort();
    let mut known: Vec<String> = REJECTS.iter().map(|(n, _)| (*n).to_string()).collect();
    known.push("valid.nt".to_string());
    known.sort();
    assert_eq!(on_disk, known, "a fixture with no expectation is untested");
}
