//! Verification, SHACL graph extraction, 100-point rubric scoring, canonical
//! `attestation.json` sealing, and brand-safe SVG badge generation for
//! shareable sovereign artifacts (`APR-SHARE-VERIFY-001`).

#![deny(unsafe_code)]
#![deny(clippy::unwrap_used)]

pub mod badge;
pub mod bundle;
pub mod lcov;
pub mod manifest;
pub mod notebook;
pub mod rdf;
pub mod scoring;
pub mod verify;

pub use badge::{check_svg_brand_safety, render_badge, BadgeInput, BadgeTheme};
pub use bundle::{
    check_apr_bytes, check_wasm_bytes, check_zero_js_and_scripts, load_bundle_assets,
    AprInspection, BundleAssets, WasmInspection,
};
pub use lcov::{parse_lcov, LcovSummary};
pub use manifest::{
    contains_banned_proven_word, find_satd, is_lower_hex, is_safe_rel_path, resolve_bundle_layout,
    sha256_hex, BundleKind, BundleLayout, VerifyManifest,
};
pub use notebook::{canonical_notebook_output_sha256, verify_notebook_bytes, NotebookCellInfo};
pub use rdf::{encode_iri_segment, extract_bundle_rdf};
pub use scoring::{
    verify_attestation_digest, Attestation, ComplianceReport, GateId, GateRecord, Grade,
    ScoreBreakdown,
};
pub use verify::{load_bundle_sigma, verify_bundle, VerifyOptions};
