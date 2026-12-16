//! Consolidated integration tests for `aprender-orchestrate`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

#[cfg(feature = "banco")]
mod banco_browser;
#[cfg(feature = "banco")]
mod banco_coverage;
#[cfg(feature = "banco")]
mod banco_endpoints;
#[cfg(feature = "banco")]
mod banco_workflows;
#[cfg(feature = "agents")]
mod code_smoke;
mod property_test;
