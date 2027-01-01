#![doc = include_str!("../README.md")]
// `.unwrap()` is banned in production via workspace `.clippy.toml`, but is
// idiomatic in `#[cfg(test)]` assertions (including the `include!`-ed
// `*_tests.rs` modules). Allow it only under `cfg(test)`.
#![cfg_attr(test, allow(clippy::disallowed_methods))]

pub mod artifact_binding;
pub mod audit;
pub(crate) mod auto_exempt;
pub mod axioms;
pub mod binding;
pub mod book_gen;
pub mod browser_policy;
pub mod build_helper;
pub mod bundle_hygiene;
pub mod codegen;
pub mod coq_gen;
pub mod coverage;
pub mod diff;
pub mod discharge;
pub mod doc_integrity;
pub mod dockerfile_verifier;
pub mod entity_style;
pub mod entity_taxonomy;
pub mod error;
pub mod explain;
pub mod extract;
pub mod finetune_recipe_verifier;
pub mod flux_gen;
pub mod fuzz_gen;
pub mod generate;
pub mod graph;
pub mod hf_scaffold;
pub mod infer;
pub mod invariant_gen;
pub mod kani_assume;
pub mod kani_gen;
pub mod kernels;
pub mod latex;
pub mod lean_gen;
pub mod levels;
pub mod lint;
pub mod mirai_gen;
pub mod model_graph;
pub mod obligation_matrix;
pub mod ontology;
pub(crate) mod par;
pub mod pipeline;
pub mod plugin_protocol;
pub mod plugin_runner;
pub mod pr_runner_labels;
pub mod probar_gen;
pub mod proof_gate;
pub mod proof_status;
pub mod query;
pub mod readme_gen;
pub mod reverse_coverage;
pub mod roofline;
pub mod scaffold;
pub mod schema;
pub mod scoring;
pub mod shader_verifier;
pub mod tla_gen;
pub mod traits;
pub mod tree;

#[cfg(test)]
mod crux_contract_tests;
pub mod crux_kani;
#[cfg(test)]
mod release_train_tests;
