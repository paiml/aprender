use super::{cache_stem_for_ref, is_explicit_file_ref, remove_from_cache_dir, remove_in_cache_dir};
use crate::error::CliError;
use pacha::fetcher::{FetchConfig, ModelFetcher};

#[test]
fn is_explicit_file_ref_detects_any_extension_and_rejects_bare_repo() {
    for explicit in [
        "hf://org/m/a.bin",
        "hf://org/m/b.gguf",
        "hf://org/m/model.safetensors",
        "hf://org/m/weights",
        "org/m/a.bin",
        "hf://org/m/sub/dir/a.bin",
    ] {
        assert!(
            is_explicit_file_ref(explicit),
            "expected explicit: {explicit}"
        );
    }
    for bare in ["hf://org/m", "org/m", "llama3", "", "hf://org/"] {
        assert!(!is_explicit_file_ref(bare), "expected bare: {bare}");
    }
}

#[test]
fn explicit_file_rm_bin_preserves_sibling_gguf_and_leaves_no_dangling_record() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");
    std::fs::create_dir_all(&cache).expect("mkdir cache");

    let uri_bin = "hf://org/m/a.bin";
    let uri_gguf = "hf://org/m/b.gguf";
    let p_bin = cache.join(format!("{}.bin", cache_stem_for_ref(uri_bin)));
    let p_gguf = cache.join(format!("{}.gguf", cache_stem_for_ref(uri_gguf)));
    std::fs::write(&p_bin, b"bin-weights").expect("write a.bin");
    std::fs::write(&p_gguf, b"gguf-weights").expect("write b.gguf");

    let mut fetcher =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("open store");
    fetcher.record_model("org/m", &p_bin).expect("record a.bin");
    fetcher
        .record_model("org/m", &p_gguf)
        .expect("record b.gguf");
    assert_eq!(fetcher.list().len(), 2);

    // Removing a missing explicit `.bin` ref must fail closed and leave BOTH siblings intact.
    let miss = remove_in_cache_dir(&cache, "hf://org/m/missing.bin", true)
        .expect_err("missing .bin must return FileNotFound");
    assert!(
        matches!(miss, CliError::FileNotFound(ref p) if p == std::path::Path::new("hf://org/m/missing.bin")),
        "expected FileNotFound, got {miss:?}"
    );
    assert!(p_bin.exists() && p_gguf.exists());

    // Prove `scan_cache_dir` / `remove_from_cache_dir` does NOT match `.bin`, so `.bin` MUST go
    // through `remove_recorded_explicit_file` fallback.
    assert_eq!(
        remove_from_cache_dir(&cache, uri_bin).expect("scan_cache_dir check"),
        None,
        ".bin is not scanned by remove_from_cache_dir; fallback branch must handle it"
    );

    // Removing `a.bin` must delete ONLY `a.bin` and its manifest record — sibling `b.gguf` and its record survive!
    remove_in_cache_dir(&cache, uri_bin, true).expect("rm a.bin");
    assert!(!p_bin.exists(), "a.bin must be deleted");
    assert!(p_gguf.exists(), "sibling b.gguf must survive rm a.bin");
    assert_eq!(std::fs::read(&p_gguf).unwrap(), b"gguf-weights");

    let after_bin = ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
        .expect("reopen store after rm a.bin")
        .list();
    assert_eq!(
        after_bin.len(),
        1,
        "a.bin record must be removed without dangling: {after_bin:?}"
    );
    assert_eq!(after_bin[0].name, "org/m");
    assert_eq!(after_bin[0].path, p_gguf);

    // Removing `b.gguf` deletes `b.gguf` and leaves the manifest completely empty.
    remove_in_cache_dir(&cache, uri_gguf, true).expect("rm b.gguf");
    assert!(!p_gguf.exists(), "b.gguf must be deleted");
    let after_gguf = ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
        .expect("reopen store after rm b.gguf")
        .list();
    assert!(
        after_gguf.is_empty(),
        "store must be empty after removing both files: {after_gguf:?}"
    );
}

#[test]
fn bare_repo_rm_still_deletes_via_store_name() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");
    std::fs::create_dir_all(&cache).expect("mkdir cache");

    let uri = "hf://org/solo/model.gguf";
    let p_gguf = cache.join(format!("{}.gguf", cache_stem_for_ref(uri)));
    std::fs::write(&p_gguf, b"solo-weights").expect("write solo.gguf");

    let mut fetcher =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("open store");
    fetcher
        .record_model("org/solo", &p_gguf)
        .expect("record solo");

    remove_in_cache_dir(&cache, "org/solo", true).expect("rm bare org/solo");
    assert!(!p_gguf.exists(), "bare org/solo rm must delete file");
    let after = ModelFetcher::with_cache_dir(cache, FetchConfig::default())
        .expect("reopen store")
        .list();
    assert!(after.is_empty(), "store must be empty: {after:?}");
}

#[test]
fn symlink_cache_path_drops_manifest_record_and_manifest_write_error_propagates() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let real_cache = tmp.path().join("real_pacha");
    let link_cache = tmp.path().join("link_pacha");
    std::fs::create_dir_all(&real_cache).expect("mkdir real_cache");
    std::os::unix::fs::symlink(&real_cache, &link_cache).expect("symlink cache dir");

    // Record via real_cache, remove via symlinked link_cache: canonical parent match must drop record.
    let uri = "hf://org/sym/model.gguf";
    let p_real = real_cache.join(format!("{}.gguf", cache_stem_for_ref(uri)));
    std::fs::write(&p_real, b"sym-weights").expect("write model");
    let mut fetcher =
        ModelFetcher::with_cache_dir(real_cache.clone(), FetchConfig::default()).expect("store");
    fetcher
        .record_model("org/sym", &p_real)
        .expect("record via real_cache");

    remove_in_cache_dir(&link_cache, uri, true).expect("rm via symlinked cache dir");
    assert!(!p_real.exists(), "file must be deleted via symlink");
    let after_sym = ModelFetcher::with_cache_dir(real_cache.clone(), FetchConfig::default())
        .expect("reopen real_cache")
        .list();
    assert!(
        after_sym.is_empty(),
        "symlinked rm must drop manifest record: {after_sym:?}"
    );

    // Replace manifest.json with a directory so rename fails: remove_in_cache_dir must propagate Err.
    let uri_err = "hf://org/err/a.bin";
    let p_err = real_cache.join(format!("{}.bin", cache_stem_for_ref(uri_err)));
    std::fs::write(&p_err, b"err-weights").expect("write a.bin");
    let mut fetcher2 =
        ModelFetcher::with_cache_dir(real_cache.clone(), FetchConfig::default()).expect("store2");
    fetcher2
        .record_model("org/err", &p_err)
        .expect("record a.bin");
    let manifest_path = real_cache.join("manifest.json");
    std::fs::remove_file(&manifest_path).expect("rm manifest.json");
    std::fs::create_dir(&manifest_path).expect("block manifest.json with dir");

    let err = fetcher2
        .remove_entry_by_path(&p_err)
        .expect_err("rename over directory must fail instead of swallowing error");
    assert!(!err.to_string().is_empty());

    // Clean up blocking dir before tempdir drop.
    let _ = std::fs::remove_dir(&manifest_path);
}
