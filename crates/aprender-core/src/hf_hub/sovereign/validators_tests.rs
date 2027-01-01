//! Unit tests for sovereign publish identifier, hex digest, and path validators.

use super::*;
use crate::publish_sovereign::is_valid_hex_digest;

const LOWER_HEX64: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn hex_digest_requires_lowercase_64_hex() {
    assert!(is_valid_hex_digest(LOWER_HEX64));
    assert!(!is_valid_hex_digest(&"0".repeat(64)));
    assert!(!is_valid_hex_digest(&LOWER_HEX64.to_uppercase()));
    assert!(!is_valid_hex_digest("0123"));
    assert!(!is_valid_hex_digest(
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"
    ));
}

#[test]
fn hf_repo_id_rejects_malformed_and_traversal_slugs() {
    assert!(is_valid_hf_repo_id("paiml/wapr-moonshine-245m-rlvr"));
    assert!(is_valid_hf_repo_id("Qwen/Qwen3.5-9B"));
    assert!(!is_valid_hf_repo_id("/"));
    assert!(!is_valid_hf_repo_id("org/"));
    assert!(!is_valid_hf_repo_id("/repo"));
    assert!(!is_valid_hf_repo_id("../a"));
    assert!(!is_valid_hf_repo_id("org/repo name"));
    assert!(!is_valid_hf_repo_id("org/repo\nlicense: mit"));
    assert!(!is_valid_hf_repo_id("a/b/c"));
}

#[test]
fn release_tag_and_pipeline_tag_validation() {
    assert!(is_valid_release_tag("v0.85.0"));
    assert!(is_valid_release_tag("v0.85.0-rc.1+build7"));
    assert!(!is_valid_release_tag(""));
    assert!(!is_valid_release_tag("v0.85.0 "));
    assert!(!is_valid_release_tag("../v1"));
    assert!(!is_valid_release_tag("v1/v2"));

    assert!(is_valid_pipeline_tag("text-generation"));
    assert!(is_valid_pipeline_tag("automatic-speech-recognition"));
    assert!(!is_valid_pipeline_tag(""));
    assert!(!is_valid_pipeline_tag("-text"));
    assert!(!is_valid_pipeline_tag("Text-Generation"));
    assert!(!is_valid_pipeline_tag("text: generation"));
}

#[test]
fn safe_rel_path_rejects_traversal_and_absolute_paths() {
    assert!(is_safe_rel_path(Path::new("model.apr")));
    assert!(is_safe_rel_path(Path::new("shards/train-00000.parquet")));
    assert!(!is_safe_rel_path(Path::new("")));
    assert!(!is_safe_rel_path(Path::new("/etc/passwd")));
    assert!(!is_safe_rel_path(Path::new("../model.apr")));
    assert!(!is_safe_rel_path(Path::new("a/../../b")));
    assert!(!is_safe_rel_path(Path::new("bad\nname.apr")));
}
