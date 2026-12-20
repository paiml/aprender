use super::{cache_stem_for_ref, is_explicit_file_ref, remove_in_cache_dir};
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
