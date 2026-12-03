//! CI and build helpers ported from `scripts/**/*.py` (C301: no Python in the build; the
//! inventory and port order are in PY-INV). Each module is one port and prints
//! byte-for-byte what its original printed; `scripts/tests/ci_tools_py_parity_test.sh`
//! runs the same cases through both, with the `.py` original as the external validator.
//! Exception: `dogfood_baseline`'s `.py` original is deleted, so its oracle is the frozen
//! `PY_GOLDEN` test in that module, not the parity script.

pub mod coverage_report_scope;
pub mod dag_status;
pub mod dogfood_baseline;
pub mod git_patch_id;
pub mod ladder_cells_io;
pub mod ladder_cells_judge;
pub mod ladder_cells_produce;
pub mod llama_fit_verdict;
pub mod lockfile_registry_packages;
pub mod nextest_fail_fast;
pub mod package_include_diff;
pub mod publishable_crates;
pub mod pyjson;
pub mod pystr;
pub mod spec_conformance_andon;
pub mod spec_conformance_dag;
pub mod spec_conformance_ledger;
pub mod spec_conformance_run;
pub mod spec_conformance_sec6;
pub mod tarball_build_errors;
pub mod tarball_shrink_report;
pub mod tarball_workspace;
