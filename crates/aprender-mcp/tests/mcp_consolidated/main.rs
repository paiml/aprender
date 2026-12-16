//! Consolidated integration tests for `aprender-mcp` (12 binaries -> 1).

#![allow(clippy::unwrap_used, clippy::disallowed_methods)]

#[cfg(feature = "apr-tools")]
mod falsify_inventory_001;
#[cfg(feature = "apr-tools")]
mod falsify_inventory_002;
#[cfg(feature = "apr-tools")]
mod falsify_inventory_003;
#[cfg(feature = "apr-tools")]
mod falsify_m1;
#[cfg(feature = "apr-tools")]
mod falsify_mcp_003;
#[cfg(feature = "apr-tools")]
mod falsify_mcp_006;
#[cfg(feature = "apr-tools")]
mod falsify_mcp_e2e_001;
#[cfg(feature = "apr-tools")]
mod falsify_mcp_progress_001;
#[cfg(feature = "apr-tools")]
mod falsify_mcp_progress_002;
#[cfg(feature = "apr-tools")]
mod falsify_schema;
mod falsify_toolset_generic;
mod job_toolset_mcp;
