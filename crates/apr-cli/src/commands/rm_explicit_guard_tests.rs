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
    // through `resolve_recorded_explicit_file` fallback.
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

    // Block `manifest.json.tmp` with a directory so `manifest.json` loads normally while
    // `save_manifest_checked()` fails with EISDIR: `remove_in_cache_dir` must propagate Err
    // AND leave the file intact on disk (manifest-first ordering prevents dangling records).
    let uri_err = "hf://org/err/a.bin";
    let p_err = real_cache.join(format!("{}.bin", cache_stem_for_ref(uri_err)));
    std::fs::write(&p_err, b"err-weights").expect("write a.bin");
    let mut fetcher2 =
        ModelFetcher::with_cache_dir(real_cache.clone(), FetchConfig::default()).expect("store2");
    fetcher2
        .record_model("org/err", &p_err)
        .expect("record a.bin");
    let tmp_blocker = real_cache.join("manifest.json.tmp");
    std::fs::create_dir(&tmp_blocker).expect("block manifest.json.tmp with dir");

    let err = remove_in_cache_dir(&real_cache, uri_err, true)
        .expect_err("manifest save failure must propagate through remove_in_cache_dir");
    assert!(
        err.to_string().contains("Failed to remove "),
        "unexpected error: {err}"
    );
    assert!(
        p_err.exists(),
        "file must remain on disk when manifest save fails (no dangling record)"
    );
    let _ = std::fs::remove_dir(&tmp_blocker);
}

#[test]
fn explicit_file_guard_blocks_name_wide_delete_and_handles_symlink_bin_relative_and_unrecorded() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");
    let sub = cache.join("sub");
    std::fs::create_dir_all(&sub).expect("mkdir sub");

    // 1. Non-tautological `!is_explicit_file_ref` mutant killer:
    // Both files are recorded under the store name `"org/m/a.bin"`. If `!is_explicit_file_ref`
    // is removed, `fetcher.remove("hf://org/m/a.bin")` matches `"org/m/a.bin"` and wipes BOTH!
    let uri_a = "hf://org/m/a.bin";
    let p_a = cache.join(format!("{}.bin", cache_stem_for_ref(uri_a)));
    let p_sib = cache.join(format!("{}.gguf", cache_stem_for_ref("hf://org/m/b.gguf")));
    std::fs::write(&p_a, b"a-bin").expect("write a");
    std::fs::write(&p_sib, b"b-gguf").expect("write b");
    let mut fetcher =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("store");
    fetcher
        .record_model("org/m/a.bin", &p_a)
        .expect("record a under explicit name");
    fetcher
        .record_model("org/m/a.bin", &p_sib)
        .expect("record sibling under same name");

    remove_in_cache_dir(&cache, uri_a, true).expect("rm explicit a.bin");
    assert!(!p_a.exists(), "a.bin must be deleted");
    assert!(
        p_sib.exists(),
        "sibling b.gguf must survive when store name collides with explicit ref"
    );
    let remaining = ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
        .expect("reopen")
        .list();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].path, p_sib);

    // 2. Symlink-to-sibling safety: BOTH `b_target.gguf` AND `alias_x.gguf` (symlink -> `b_target.gguf`)
    // are recorded under `org/s`. Removing `alias_x.gguf` MUST unlink ONLY `alias_x.gguf` and drop ONLY
    // its record — sibling `b_target.gguf` (file + record) MUST survive!
    let p_target = cache.join("b_target.gguf");
    std::fs::write(&p_target, b"target-gguf").expect("write target");
    let alias_link = cache.join("alias_x.gguf");
    std::os::unix::fs::symlink(&p_target, &alias_link).expect("symlink to sibling");
    let mut f2 =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("store2");
    f2.record_model("org/s", &p_target).expect("record target");
    f2.record_model("org/s", &alias_link)
        .expect("record alias symlink");
    assert!(!ModelFetcher::paths_match(&alias_link, &p_target));

    remove_in_cache_dir(&cache, alias_link.to_str().expect("utf8"), true)
        .expect("rm symlink alias_x.gguf");
    assert!(
        alias_link.symlink_metadata().is_err(),
        "alias_x.gguf symlink must be unlinked"
    );
    assert!(p_target.exists(), "sibling b_target.gguf must survive");
    let after_alias = ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
        .expect("reopen after alias rm")
        .list();
    assert!(
        after_alias
            .iter()
            .any(|m| m.name == "org/s" && m.path == p_target),
        "b_target.gguf record must survive symlink alias removal: {after_alias:?}"
    );
    assert!(
        !after_alias.iter().any(|m| m.path == alias_link),
        "alias_x.gguf record must be dropped: {after_alias:?}"
    );
    remove_in_cache_dir(&cache, p_target.to_str().expect("utf8"), true)
        .expect("clean up b_target.gguf");

    // 3. Relative-segment (`sub/../`) path matches and drops manifest record.
    let rel_sib = sub.join("..").join(p_sib.file_name().expect("fname"));
    remove_in_cache_dir(&cache, rel_sib.to_str().expect("utf8"), true)
        .expect("rm via relative sub/.. path");
    assert!(!p_sib.exists(), "relative-path target must be deleted");
    assert!(
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
            .expect("reopen")
            .list()
            .is_empty(),
        "all recorded entries must be dropped"
    );

    // 4. `remove_file_and_record` bool contract: `false` on unrecorded orphan file, `Ok(())` on CLI rm.
    let orphan = cache.join("unrecorded_orphan.gguf");
    std::fs::write(&orphan, b"orphan").expect("write orphan");
    let mut f3 =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("store3");
    assert!(!f3.remove_file_and_record(&orphan).expect("bool false"));
    assert!(!orphan.exists());
    let orphan2 = cache.join("unrecorded_orphan2.gguf");
    std::fs::write(&orphan2, b"orphan2").expect("write orphan2");
    remove_in_cache_dir(&cache, "unrecorded_orphan2.gguf", false).expect("rm unrecorded orphan2");
    assert!(!orphan2.exists());
}

#[test]
fn fetcher_remove_cache_key_branch_persists_manifest_before_unlink() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");
    std::fs::create_dir_all(&cache).expect("mkdir cache");

    // Seed a cache-key ("1.0") entry in manifest.json matching `ModelFetcher::cache_key("my-local-alias")`,
    // which exercises `ModelFetcher::remove`'s first branch (fetcher.rs:405-411).
    let alias_ref = "my-local-alias";
    let key = alias_ref;
    let p_alias = cache.join(format!("{key}.gguf"));
    std::fs::write(&p_alias, b"alias-weights").expect("write alias file");
    let entry = vec![pacha::cache::CacheEntry::new(
        key,
        "1.0",
        13,
        String::new(),
        p_alias.clone(),
    )];
    std::fs::write(
        cache.join("manifest.json"),
        serde_json::to_string_pretty(&entry).expect("json"),
    )
    .expect("write manifest");

    let mut fetcher =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("open store");
    assert_eq!(fetcher.list().len(), 1);

    // Block manifest.json.tmp: cache-key branch must fail BEFORE unlinking the file.
    let tmp_blocker = cache.join("manifest.json.tmp");
    std::fs::create_dir(&tmp_blocker).expect("block manifest.json.tmp");
    assert!(
        fetcher.remove(alias_ref).is_err(),
        "cache-key remove must propagate save_manifest_checked error"
    );
    assert!(
        p_alias.exists(),
        "file must stay on disk when manifest save fails on cache-key branch"
    );
    std::fs::remove_dir(&tmp_blocker).expect("unblock manifest.json.tmp");

    // Reopen fresh fetcher and remove cleanly: manifest on disk MUST be empty (no dangling entry).
    let mut fetcher2 =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("reopen");
    assert!(fetcher2.remove(alias_ref).expect("remove cache-key entry"));
    assert!(!p_alias.exists(), "cache-key file must be unlinked");
    let reloaded = ModelFetcher::with_cache_dir(cache, FetchConfig::default())
        .expect("reload after remove")
        .list();
    assert!(
        reloaded.is_empty(),
        "manifest on disk must not retain dangling cache-key entry: {reloaded:?}"
    );
}

#[test]
fn name_wide_and_path_remove_roll_back_manifest_on_save_or_unlink_failure() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");
    std::fs::create_dir_all(&cache).expect("mkdir cache");

    // 1. Name-wide branch manifest-save failure: file stays on disk and record remains in memory + disk.
    let p_nw = cache.join("nw.gguf");
    std::fs::write(&p_nw, b"nw-bytes").expect("write nw");
    let mut fetcher =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("open");
    fetcher.record_model("org/nw", &p_nw).expect("record nw");
    let tmp_blocker = cache.join("manifest.json.tmp");
    std::fs::create_dir(&tmp_blocker).expect("block manifest.json.tmp");
    assert!(
        fetcher.remove("org/nw").is_err(),
        "name-wide remove must propagate save_manifest_checked error"
    );
    assert!(
        p_nw.exists(),
        "name-wide file must stay on disk when save fails"
    );
    assert_eq!(fetcher.list().len(), 1, "in-memory record must roll back");
    std::fs::remove_dir(&tmp_blocker).expect("unblock");

    // 2. Name-wide branch unlink failure (target is a directory -> EISDIR): manifest MUST roll back!
    let dir_target = cache.join("dir_model.gguf");
    std::fs::create_dir(&dir_target).expect("mkdir dir_model");
    fetcher
        .record_model("org/nw_dir", &dir_target)
        .expect("record dir");
    assert!(
        fetcher.remove("org/nw_dir").is_err(),
        "name-wide remove must propagate unlink error (kills `? -> .ok()`)"
    );
    assert!(dir_target.exists(), "dir target must remain");
    let after_nw_err = ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
        .expect("reopen after nw unlink err")
        .list();
    assert!(
        after_nw_err.iter().any(|m| m.name == "org/nw_dir"),
        "manifest record must be rolled back on name-wide unlink failure: {after_nw_err:?}"
    );

    // 3. `remove_file_and_record` unlink failure (EISDIR): manifest MUST roll back!
    let mut f2 =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("open2");
    assert!(
        f2.remove_file_and_record(&dir_target).is_err(),
        "remove_file_and_record must propagate unlink error"
    );
    let after_path_err = ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
        .expect("reopen after path unlink err")
        .list();
    assert!(
        after_path_err.iter().any(|m| m.name == "org/nw_dir"),
        "manifest record must be rolled back on path unlink failure: {after_path_err:?}"
    );

    // 4. 2-file `skip(i)` mutant killer: `01_ok.gguf` unlinks cleanly at i=0, `02_dir.gguf` fails at i=1.
    // `skip(1)` must re-insert ONLY `02_dir.gguf` (NOT already-deleted `01_ok.gguf`!).
    let p_first = cache.join("01_ok.gguf");
    let p_second_dir = cache.join("02_dir.gguf");
    std::fs::write(&p_first, b"first-ok").expect("write 01_ok");
    std::fs::create_dir(&p_second_dir).expect("mkdir 02_dir");
    let mut f3 =
        ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default()).expect("open3");
    f3.record_model("org/two_fail", &p_first)
        .expect("record 01_ok");
    f3.record_model("org/two_fail", &p_second_dir)
        .expect("record 02_dir");
    assert!(
        f3.remove("org/two_fail").is_err(),
        "2nd entry unlink failure must return Err"
    );
    assert!(!p_first.exists(), "1st file was unlinked before 2nd failed");
    assert!(p_second_dir.exists(), "2nd dir must still exist");
    let after_two = ModelFetcher::with_cache_dir(cache.clone(), FetchConfig::default())
        .expect("reopen after 2-file partial failure")
        .list();
    assert!(
        !after_two.iter().any(|m| m.path == p_first),
        "already-unlinked 1st file must NOT be re-inserted (kills skip(i) -> skip(0)): {after_two:?}"
    );
    assert!(
        after_two
            .iter()
            .any(|m| m.name == "org/two_fail" && m.path == p_second_dir),
        "failed 2nd entry MUST be rolled back into manifest: {after_two:?}"
    );

    // 5. Explicit-file ref whose manifest record is keyed by cache-key ("1.0") is cleaned by path.
    let explicit_uri = "hf://org/ck/explicit.gguf";
    let p_ck = cache.join(format!("{}.gguf", cache_stem_for_ref(explicit_uri)));
    std::fs::write(&p_ck, b"ck-explicit").expect("write ck explicit");
    let mut manifest_entries: Vec<pacha::cache::CacheEntry> = serde_json::from_str(
        &std::fs::read_to_string(cache.join("manifest.json")).expect("read manifest"),
    )
    .expect("parse manifest");
    manifest_entries.push(pacha::cache::CacheEntry::new(
        "hf_org_ck_explicit.gguf",
        "1.0",
        11,
        String::new(),
        p_ck.clone(),
    ));
    std::fs::write(
        cache.join("manifest.json"),
        serde_json::to_string_pretty(&manifest_entries).expect("json"),
    )
    .expect("write manifest");
    remove_in_cache_dir(&cache, explicit_uri, true).expect("rm explicit cache-key entry");
    assert!(!p_ck.exists(), "explicit cache-key file must be deleted");
    let after_ck = ModelFetcher::with_cache_dir(cache, FetchConfig::default())
        .expect("reopen after explicit ck rm")
        .list();
    assert!(
        !after_ck.iter().any(|m| m.path == p_ck),
        "explicit cache-key record must be dropped by remove_file_and_record: {after_ck:?}"
    );
}
