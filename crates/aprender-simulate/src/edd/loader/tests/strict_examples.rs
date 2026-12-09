//! Strict-loader gate for the shipped example YAMLs (#8208, NB-SIM-003 Part 2).
//!
//! Every `.yaml` under `examples/experiments/` (recursively) must:
//! 1. be found (anti-vacuity: exactly [`EXPECTED_EXAMPLE_COUNT`] files),
//! 2. load cleanly under its strict `deny_unknown_fields` loader family, and
//! 3. be REFUSED once an unknown key is planted at the top level or in the
//!    nested `meta`/`metadata` block, with the error naming `extra_key`.

use crate::demos::orbit_engine::OrbitConfig;
use crate::demos::tsp_instance::TspInstanceYaml;
use crate::edd::loader::ExperimentYaml;
use std::path::{Path, PathBuf};

/// Number of shipped example YAMLs (7 top-level + 10 under `tps/`).
const EXPECTED_EXAMPLE_COUNT: usize = 17;

/// Unknown key injected by the planted-defect mutations.
const PLANTED_KEY: &str = "extra_key";

/// Loader family a shipped example is deserialized by.
#[derive(Clone, Copy, Debug)]
enum Family {
    /// `TspInstanceYaml` (`bay_area_tsp.yaml`).
    Tsp,
    /// `OrbitConfig` (`orbit_earth_sun.yaml`).
    Orbit,
    /// `ExperimentYaml` (the remaining 15 experiment specs).
    Experiment,
}

fn examples_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/experiments")
}

fn collect_yaml(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).expect("examples directory readable");
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_yaml(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "yaml") {
            out.push(path);
        }
    }
}

fn all_examples() -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_yaml(&examples_dir(), &mut files);
    files.sort();
    files
}

fn family_of(path: &Path) -> Family {
    match path.file_name().and_then(|name| name.to_str()) {
        Some("bay_area_tsp.yaml") => Family::Tsp,
        Some("orbit_earth_sun.yaml") => Family::Orbit,
        _ => Family::Experiment,
    }
}

/// Strict parse of `yaml` under the family's loader. `Err` carries the
/// Debug-rendered error so the `unknown field` text is always present.
fn load(family: Family, yaml: &str) -> Result<(), String> {
    match family {
        Family::Tsp => TspInstanceYaml::from_yaml(yaml)
            .map(|_| ())
            .map_err(|e| format!("{e:?}")),
        Family::Orbit => serde_yaml::from_str::<OrbitConfig>(yaml)
            .map(|_| ())
            .map_err(|e| format!("{e:?}")),
        Family::Experiment => ExperimentYaml::from_yaml(yaml)
            .map(|_| ())
            .map_err(|e| format!("{e:?}")),
    }
}

/// Re-serialize `yaml` with `extra_key: 1` injected at the top level, or inside
/// the nested `meta` (Tsp/Orbit) / `metadata` (Experiment) block.
fn inject_unknown(yaml: &str, family: Family, nested: bool) -> String {
    let mut doc: serde_yaml::Value = serde_yaml::from_str(yaml).expect("example is valid YAML");
    let root = doc
        .as_mapping_mut()
        .expect("example top level is a mapping");
    let slot = if nested {
        let key = match family {
            Family::Experiment => "metadata",
            Family::Tsp | Family::Orbit => "meta",
        };
        root.get_mut(key)
            .and_then(serde_yaml::Value::as_mapping_mut)
            .expect("nested block is a mapping")
    } else {
        root
    };
    let value: serde_yaml::Value = serde_yaml::from_str("1").expect("scalar parses");
    slot.insert(serde_yaml::Value::String(PLANTED_KEY.to_string()), value);
    serde_yaml::to_string(&doc).expect("mutated example re-serializes")
}

#[test]
fn strict_examples_anti_vacuity_count_is_exact() {
    let files = all_examples();
    assert_eq!(
        files.len(),
        EXPECTED_EXAMPLE_COUNT,
        "expected {EXPECTED_EXAMPLE_COUNT} shipped examples, found {}: {files:?}",
        files.len()
    );
}

#[test]
fn strict_examples_every_example_loads_with_zero_ignored_keys() {
    for path in all_examples() {
        let yaml = std::fs::read_to_string(&path).expect("example readable");
        if let Err(err) = load(family_of(&path), &yaml) {
            panic!("{} refused by strict loader: {err}", path.display());
        }
    }
}

#[test]
fn strict_examples_planted_unknown_key_is_refused_for_every_example() {
    let files = all_examples();
    assert_eq!(files.len(), EXPECTED_EXAMPLE_COUNT, "anti-vacuity");
    for path in &files {
        let family = family_of(path);
        let yaml = std::fs::read_to_string(path).expect("example readable");
        for nested in [false, true] {
            let mutated = inject_unknown(&yaml, family, nested);
            let err = match load(family, &mutated) {
                Ok(()) => panic!(
                    "{} ({family:?}, nested={nested}): planted `{PLANTED_KEY}` was accepted",
                    path.display()
                ),
                Err(err) => err,
            };
            assert!(
                err.contains("unknown field") && err.contains(PLANTED_KEY),
                "{} ({family:?}, nested={nested}): wrong refusal: {err}",
                path.display()
            );
        }
    }
}
