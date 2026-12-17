use super::*;
use crate::commands::run::{resolve_model, ModelSource};
use std::fs;

fn touch(path: &Path) {
    fs::write(path, b"GGUF").expect("create test file");
}

#[test]
fn single_gguf_in_dir_resolves_to_that_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("qwen4-q4km.gguf");
    touch(&model);
    touch(&dir.path().join("README.md"));

    assert_eq!(resolve_model_dir_gguf(dir.path()), Ok(model.clone()));
    assert_eq!(
        resolve_model(&ModelSource::Local(dir.path().to_path_buf()), false, true)
            .expect("resolve_model single gguf dir"),
        model
    );
}

#[test]
fn split_two_shard_gguf_dir_resolves_to_shard_one() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf");
    let shard2 = dir.path().join("Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf");
    touch(&shard1);
    touch(&shard2);

    assert_eq!(resolve_model_dir_gguf(dir.path()), Ok(shard1.clone()));
    assert_eq!(
        resolve_model(&ModelSource::Local(dir.path().to_path_buf()), false, true)
            .expect("resolve_model split gguf dir"),
        shard1
    );
}

#[test]
fn ambiguous_multiple_non_shard_ggufs_fails_closed_listing_candidates() {
    let dir = tempfile::tempdir().expect("tempdir");
    touch(&dir.path().join("a.gguf"));
    touch(&dir.path().join("b.gguf"));

    let err = resolve_model_dir_gguf(dir.path()).expect_err("ambiguous dir must fail");
    assert!(err.contains("ambiguous GGUF directory"), "{err}");
    assert!(err.contains("a.gguf") && err.contains("b.gguf"), "{err}");

    let cli_err = resolve_model(&ModelSource::Local(dir.path().to_path_buf()), false, true)
        .expect_err("resolve_model must fail closed on ambiguous GGUF dir")
        .to_string();
    assert!(cli_err.contains("ambiguous GGUF directory"), "{cli_err}");
}

#[test]
fn ambiguous_multiple_shard_ones_fails_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    touch(&dir.path().join("modelA-00001-of-00002.gguf"));
    touch(&dir.path().join("modelB-00001-of-00002.gguf"));

    let err = resolve_model_dir_gguf(dir.path()).expect_err("two shard-1 files must fail");
    assert!(err.contains("ambiguous GGUF directory"), "{err}");
    assert!(
        err.contains("modelA-00001-of-00002.gguf") && err.contains("modelB-00001-of-00002.gguf"),
        "{err}"
    );
}

#[test]
fn empty_dir_returns_error_and_falls_through_in_resolve_local_path() {
    let dir = tempfile::tempdir().expect("tempdir");

    let err = resolve_model_dir_gguf(dir.path()).expect_err("empty dir must error");
    assert!(err.contains("no .gguf files found"), "{err}");

    // resolve_local_path lets empty dirs fall through to the existing downstream error.
    assert_eq!(
        resolve_local_path(dir.path()).expect("fall through on empty dir"),
        dir.path().to_path_buf()
    );
}

#[test]
fn safetensors_hf_dir_is_preserved_untouched() {
    let dir = tempfile::tempdir().expect("tempdir");
    touch(&dir.path().join("config.json"));
    touch(&dir.path().join("model.safetensors"));
    touch(&dir.path().join("extra.gguf"));

    assert!(resolve_model_dir_gguf(dir.path()).is_err());
    assert_eq!(
        resolve_model(&ModelSource::Local(dir.path().to_path_buf()), false, true)
            .expect("safetensors dir must remain untouched"),
        dir.path().to_path_buf()
    );
}

#[cfg(unix)]
#[test]
fn symlink_gguf_entry_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let outside = tempfile::tempdir().expect("outside tempdir");
    let target = outside.path().join("real.gguf");
    touch(&target);
    std::os::unix::fs::symlink(&target, dir.path().join("link.gguf")).expect("create symlink");

    let err = resolve_model_dir_gguf(dir.path()).expect_err("symlink gguf must be refused");
    assert!(err.contains("symlink"), "{err}");
}

#[cfg(unix)]
#[test]
fn symlink_model_dir_is_refused() {
    let outside = tempfile::tempdir().expect("outside");
    let real_dir = tempfile::tempdir().expect("real dir");
    touch(&real_dir.path().join("model.gguf"));
    let link_dir = outside.path().join("link_model_dir");
    std::os::unix::fs::symlink(real_dir.path(), &link_dir).expect("symlink dir");

    let err_dir = resolve_model_dir_gguf(&link_dir).expect_err("symlink dir must fail");
    assert!(err_dir.contains("symlink"), "{err_dir}");
    let err_local = resolve_local_path(&link_dir)
        .expect_err("resolve_local_path must refuse symlink dir")
        .to_string();
    assert!(err_local.contains("symlink"), "{err_local}");
}

#[cfg(unix)]
#[test]
fn single_file_symlink_gguf_is_allowed_for_hf_cache_snapshots() {
    let base = tempfile::tempdir().expect("tempdir");
    let blobs = base.path().join("blobs");
    let snapshot = base.path().join("snapshot");
    std::fs::create_dir_all(&blobs).expect("mkdir blobs");
    std::fs::create_dir_all(&snapshot).expect("mkdir snapshot");
    let blob = blobs.join("sha256-model.gguf");
    touch(&blob);
    let link = snapshot.join("model.gguf");
    std::os::unix::fs::symlink(&blob, &link).expect("symlink snapshot file");

    let resolved = resolve_local_path(&link).expect("single-file symlink .gguf must be allowed");
    assert_eq!(resolved, link);
}

#[test]
fn lone_non_first_shard_is_refused_as_incomplete_split_set() {
    let dir = tempfile::tempdir().expect("tempdir");
    touch(&dir.path().join("model-00002-of-00002.gguf"));

    let err = resolve_model_dir_gguf(dir.path()).expect_err("lone shard 2 must fail");
    assert!(err.contains("incomplete split GGUF set"), "{err}");

    let cli_err = resolve_model(&ModelSource::Local(dir.path().to_path_buf()), false, true)
        .expect_err("resolve_model must refuse lone shard 2")
        .to_string();
    assert!(cli_err.contains("incomplete split GGUF set"), "{cli_err}");
}

#[test]
fn lone_first_shard_missing_sibling_is_refused_as_incomplete_split_set() {
    let dir = tempfile::tempdir().expect("tempdir");
    touch(&dir.path().join("model-00001-of-00002.gguf"));

    let err = resolve_model_dir_gguf(dir.path()).expect_err("missing shard 2 must fail");
    assert!(err.contains("incomplete split GGUF set"), "{err}");
    assert!(err.contains("missing shard 2 of 2"), "{err}");
}
