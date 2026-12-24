#![allow(clippy::disallowed_methods)]
//! M004-M006, M009, M011-M020: Measurement Tools (cbtop) Falsification Tests
//!
//! Per spec: docs/specifications/archive/qwen2.5-coder-showcase-demo.md S9.4
//!
//! These tests check the arithmetic the cbtop measurement tool relies on.
//! Measurement tools must be accurate and reliable for optimization.
//!
//! FALSIFICATION: If measurement is unreliable, optimization is impossible.
//!
//! M001-M003, M007, M008 and M010 run the `apr` binary, so they live in the package that builds it:
//! `crates/apr-cli/tests/cbtop_measurement/mod.rs` (`cargo test -p apr-cli --test cli_commands cbtop_measurement::`).

include!("../includes/falsification_measurement.rs");
include!("../includes/falsification_measurement_scoring.rs");
