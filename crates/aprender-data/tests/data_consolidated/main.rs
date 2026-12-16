//! Consolidated integration tests for `aprender-data`.

#![allow(clippy::expect_used, clippy::unwrap_used, deprecated, non_snake_case)]

mod cli_repl_tests;
mod contract_traits;
#[cfg(feature = "doctest")]
mod doctest_parsing_test;
mod example_scenarios;
#[cfg(feature = "repl")]
mod repl_mutation_targets;
#[cfg(feature = "repl")]
mod repl_property_tests;
mod tui_snapshot_tests;
