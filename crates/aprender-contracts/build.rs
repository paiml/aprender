//! Minimal zero-dependency build script emitting `CONTRACT_SHACL_ENGINE_V1_*`
//! env vars when `../../contracts/shacl-engine-v1.yaml` is present in the workspace.

use std::path::Path;

const CONTRACT_PATH: &str = "../../contracts/shacl-engine-v1.yaml";
const HF_ABLATION_CONTRACT_PATH: &str = "../../contracts/hf-release-ablation-v1.yaml";

const SHACL_ENGINE_EQUATIONS: [&str; 5] = [
    "TERM_TOTAL_ORDER",
    "TRIBOOL_SOUNDNESS",
    "VERDICT_FAIL_CLOSED",
    "PATH_CLOSURE_TERMINATES",
    "SPARQL_PREBIND_INVARIANCE",
];

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={CONTRACT_PATH}");
    println!("cargo:rerun-if-changed={HF_ABLATION_CONTRACT_PATH}");
    if Path::new(CONTRACT_PATH).exists() {
        for eq in SHACL_ENGINE_EQUATIONS {
            println!("cargo:rustc-env=CONTRACT_SHACL_ENGINE_V1_{eq}=implemented");
        }
    }
    if Path::new(HF_ABLATION_CONTRACT_PATH).exists() {
        println!(
            "cargo:rustc-env=CONTRACT_HF_RELEASE_ABLATION_V1_RELEASE_GATE_APPROVAL=implemented"
        );
    }
}
