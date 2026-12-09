//! NB-SIM-003 Part 2 (demo slice): the shipped demo YAMLs load strictly and every
//! unknown key, top-level or nested, is refused by name.

use super::orbit_engine::OrbitConfig;
use super::tsp_engine::TspConfig;
use super::tsp_instance::TspInstanceYaml;
use serde::de::DeserializeOwned;
use serde_yaml::Value;

const TSP_YAML: &str = include_str!("../../examples/experiments/bay_area_tsp.yaml");
const ORBIT_YAML: &str = include_str!("../../examples/experiments/orbit_earth_sun.yaml");

/// Every mapping in the shipped TSP file that a loader reads.
const TSP_PATHS: &[&str] = &[
    "simulation",
    "meta",
    "cities/0",
    "cities/0/coords",
    "algorithm",
    "algorithm/params",
];

/// Every mapping in the shipped orbit file that the loader reads.
const ORBIT_PATHS: &[&str] = &[
    "simulation",
    "meta",
    "reproducibility",
    "scenario",
    "scenario/central_body",
    "scenario/orbiter",
    "integrator",
    "jidoka",
    "falsification",
    "falsification/criteria/0",
    "metamorphic_relations/0",
    "visualization",
];

/// Parse `yaml`, insert `planted_key` into the mapping at `path` ("" = root), re-serialise.
fn inject(yaml: &str, path: &str, planted_key: &str) -> String {
    let mut doc: Value = serde_yaml::from_str(yaml).expect("shipped YAML parses as a value");
    let mut node = &mut doc;
    for seg in path.split('/').filter(|s| !s.is_empty()) {
        node = match seg.parse::<usize>() {
            Ok(i) => node.get_mut(i),
            Err(_) => node.get_mut(seg),
        }
        .unwrap_or_else(|| panic!("path {path} missing at {seg}"));
    }
    node.as_mapping_mut()
        .unwrap_or_else(|| panic!("path {path} is not a mapping"))
        .insert(Value::from(planted_key), Value::from(1));
    serde_yaml::to_string(&doc).expect("value serialises")
}

/// The shipped file loads, and a key planted at the root and at every path is refused by name.
fn assert_strict<T: DeserializeOwned>(yaml: &str, paths: &[&str]) {
    serde_yaml::from_str::<T>(yaml).expect("shipped file must load strictly");
    for path in std::iter::once(&"").chain(paths) {
        let key = format!("planted_{}", path.replace('/', "_"));
        let err = serde_yaml::from_str::<T>(&inject(yaml, path, &key))
            .err()
            .unwrap_or_else(|| panic!("planted key at '{path}' was accepted"))
            .to_string();
        assert!(
            err.contains("unknown field") && err.contains(&key),
            "error for '{path}' does not name {key}: {err}"
        );
    }
}

#[test]
fn nb_sim_003_tsp_config_strict() {
    assert_strict::<TspConfig>(TSP_YAML, TSP_PATHS);
}

#[test]
fn nb_sim_003_tsp_instance_strict() {
    assert_strict::<TspInstanceYaml>(TSP_YAML, TSP_PATHS);
}

#[test]
fn nb_sim_003_orbit_config_strict() {
    assert_strict::<OrbitConfig>(ORBIT_YAML, ORBIT_PATHS);
}

#[test]
fn nb_sim_003_new_fields_hold_shipped_values() {
    let tsp = TspInstanceYaml::from_yaml(TSP_YAML).expect("tsp loads");
    let sim = tsp.simulation.expect("simulation header is modelled");
    assert_eq!(sim.sim_type, "tsp");
    assert_eq!(sim.name, "20-City California TSP");

    let orbit: OrbitConfig = serde_yaml::from_str(ORBIT_YAML).expect("orbit loads");
    let viz = orbit.visualization.expect("visualization is modelled");
    assert_eq!(viz.orbit_trail_length, 1000);
    assert!((viz.time_scale - 1.0).abs() < f64::EPSILON);
    assert!(viz.show_vectors);
}
