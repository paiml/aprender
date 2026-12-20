use super::*;
use crate::commands::pull::{
    build_single_cache_path, remove_in_cache_dir, run_single_file_streaming, run_with_endpoint,
};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct MockHub {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

fn mock_hub_body(line: &str) -> &'static [u8] {
    const ROUTES: &[(&str, &[u8])] = &[
        (
            "/api/models/org/sharded-repo/revision/v1 ",
            br#"{"siblings":[{"rfilename":"m-00001-of-00002.gguf"},{"rfilename":"m-00002-of-00002.gguf"}]}"#,
        ),
        (
            "/api/models/org/m/revision/v1 ",
            br#"{"siblings":[{"rfilename":"v1-only.gguf"}]}"#,
        ),
        (
            "/api/models/org/m ",
            br#"{"siblings":[{"rfilename":"main-only.gguf"}]}"#,
        ),
        ("/v1/", b"v1-gguf-bytes"),
    ];
    ROUTES
        .iter()
        .find_map(|(pat, body)| line.contains(pat).then_some(*body))
        .unwrap_or(b"main-gguf-bytes")
}

impl MockHub {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
        let addr = listener.local_addr().expect("addr");
        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (seen_c, stop_c) = (Arc::clone(&seen), Arc::clone(&stop));
        let handle = std::thread::spawn(move || {
            while !stop_c.load(Ordering::SeqCst) {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                if stop_c.load(Ordering::SeqCst) {
                    break;
                }
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                let line = String::from_utf8_lossy(&buf[..n])
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string();
                seen_c.lock().expect("lock").push(line.clone());
                let body = mock_hub_body(&line);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(body);
            }
        });
        Self {
            addr,
            seen,
            stop,
            handle: Some(handle),
        }
    }
    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for MockHub {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn validate_and_resolve_hf_revision_pins_allowlist_and_boundaries() {
    assert_eq!(resolve_hf_revision("hf://org/repo", None).unwrap(), "main");
    assert_eq!(resolve_hf_revision("org/repo", Some("v1")).unwrap(), "v1");
    for ok in ["v1.2", "release_1", "a-b"] {
        assert_eq!(resolve_hf_revision("hf://org/repo", Some(ok)).unwrap(), ok);
    }
    let ok128 = "a".repeat(128);
    assert_eq!(
        resolve_hf_revision("hf://org/repo", Some(&ok128)).unwrap(),
        ok128
    );
    let err129 = resolve_hf_revision("hf://org/repo", Some(&"a".repeat(129)))
        .unwrap_err()
        .to_string();
    assert!(err129.contains("forbidden char"), "got: {err129}");

    for bad in [
        "",
        ".",
        "..",
        "a..b",
        "-v1",
        "v1\u{200B}",
        "v1\u{202E}",
        "refs/pr/3",
        "a:b",
        "a?b",
        "a#b",
        "a\\b",
        "v1%2f2",
        "a b",
        "a\tb",
        "a\nb",
        "a\0b",
        "a://b",
    ] {
        let e = resolve_hf_revision("hf://org/repo", Some(bad))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("Invalid revision '{bad}':")),
            "got: {e}"
        );
    }
    for non_hf in [
        "https://example.com/m.gguf",
        "/models/x.gguf",
        "./local/x.gguf",
        "llama3",
    ] {
        assert_eq!(resolve_hf_revision(non_hf, Some("main")).unwrap(), "main");
        let e = resolve_hf_revision(non_hf, Some("v1"))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!(
                "--revision is only supported for HuggingFace sources, got: {non_hf}"
            )),
            "got: {e}"
        );
    }
}

#[test]
fn pull_and_rm_revision_round_trip_preserves_main_and_avoids_at_collision() {
    let hub = MockHub::start();
    let ep = hub.url();
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");
    let uri = "hf://org/m/model.gguf";

    // Pin exact `single_cache_key` & `store_name_for_ref` literals (kills `(rev != DEFAULT_REV) -> true`).
    assert_eq!(single_cache_key(uri, "main"), "hf://org/m/model.gguf");
    assert_eq!(single_cache_key(uri, "v1"), "hf://org/m/model.gguf\0rev=v1");
    assert_eq!(store_name_for_ref(uri, "main"), "org/m");
    assert_eq!(store_name_for_ref(uri, "v1"), "org/m@v1");
    assert_eq!(store_name_for_ref("hf://org/m", "v1"), "org/m@v1");
    assert_eq!(store_name_for_ref("org/m", "main"), "org/m");
    assert_eq!(store_name_for_ref("llama3", "main"), "llama3");

    // Pull main AND v1 (plus a 2nd cache-hit pull of v1) into the SAME cache directory.
    run_single_file_streaming(uri, "main", &ep, &cache, false).expect("pull main");
    run_single_file_streaming(uri, "v1", &ep, &cache, false).expect("pull v1");
    run_single_file_streaming(uri, "v1", &ep, &cache, false).expect("pull v1 cache hit");

    let (_, p_main) = build_single_cache_path(&cache, &single_cache_key(uri, "main"), "model.gguf");
    let (_, p_v1) = build_single_cache_path(&cache, &single_cache_key(uri, "v1"), "model.gguf");
    let expected_main_stem = blake3::hash(uri.as_bytes()).to_hex()[..16].to_string();
    assert_eq!(
        p_main.file_stem().and_then(|s| s.to_str()),
        Some(expected_main_stem.as_str()),
        "main stem must equal blake3(uri)[..16]"
    );
    assert_ne!(p_main, p_v1);
    assert_eq!(std::fs::read(&p_main).unwrap(), b"main-gguf-bytes");
    assert_eq!(std::fs::read(&p_v1).unwrap(), b"v1-gguf-bytes");

    // Non-default rev must record under `org/m@v1` without overwriting `org/m`.
    let fetcher = pacha::fetcher::ModelFetcher::with_cache_dir(
        cache.clone(),
        pacha::fetcher::FetchConfig::default(),
    )
    .expect("open pacha store");
    let list = fetcher.list();
    let main_entry = list
        .iter()
        .find(|m| m.name == "org/m")
        .expect("org/m recorded for main");
    let v1_entry = list
        .iter()
        .find(|m| m.name == "org/m@v1")
        .expect("org/m@v1 recorded for v1");
    assert_eq!(main_entry.path, p_main);
    assert_eq!(v1_entry.path, p_v1);

    // Unpulled rev (`v2`) must NOT touch `org/m` (`main`) store entry!
    let skip_err = remove_in_cache_dir(&cache, "org/m", Some("v2"), true)
        .expect_err("rm org/m --revision v2 must not delete main store entry");
    assert!(
        matches!(skip_err, CliError::FileNotFound(ref p) if p == std::path::Path::new("org/m")),
        "expected FileNotFound(org/m), got {skip_err:?}"
    );
    assert!(p_main.exists(), "main file must survive rm --revision v2");

    // `apr rm hf://org/m/model.gguf --revision v1` removes ONLY v1 + its `org/m@v1` store entry while `main` survives!
    remove_in_cache_dir(&cache, uri, Some("v1"), true).expect("rm v1 via remove_in_cache_dir");
    assert!(!p_v1.exists(), "v1 file must be deleted");
    assert!(p_main.exists(), "main file must survive rm --revision v1");
    let after_v1_rm = pacha::fetcher::ModelFetcher::with_cache_dir(
        cache.clone(),
        pacha::fetcher::FetchConfig::default(),
    )
    .expect("reopen store after v1 rm")
    .list();
    assert!(
        !after_v1_rm.iter().any(|m| m.name == "org/m@v1"),
        "org/m@v1 must not dangle after explicit-file rm --revision v1"
    );
    assert!(
        after_v1_rm.iter().any(|m| m.name == "org/m"),
        "org/m main entry must survive rm --revision v1"
    );
    let second_rm = remove_in_cache_dir(&cache, uri, Some("v1"), true)
        .expect_err("2nd rm v1 must return FileNotFound");
    assert!(
        matches!(second_rm, CliError::FileNotFound(ref p) if p == std::path::Path::new(uri)),
        "expected FileNotFound({uri}), got {second_rm:?}"
    );

    // `apr rm org/m` (default `main` branch) deletes `main` and leaves store empty.
    remove_in_cache_dir(&cache, "org/m", None, true).expect("rm main via default branch");
    assert!(!p_main.exists(), "main file must be deleted by default rm");
    let after_main_rm = pacha::fetcher::ModelFetcher::with_cache_dir(
        cache.clone(),
        pacha::fetcher::FetchConfig::default(),
    )
    .expect("reopen store after main rm")
    .list();
    assert!(
        after_main_rm.is_empty(),
        "store must be empty after removing both v1 and main: {after_main_rm:?}"
    );

    // Literal `model.gguf@v1` at main hashes distinctly from `model.gguf` at v1.
    let (_, p_lit) = build_single_cache_path(
        &cache,
        &single_cache_key("hf://org/m/model.gguf@v1", "main"),
        "model.gguf@v1",
    );
    assert_ne!(p_lit, p_v1);

    let reqs = hub.seen.lock().expect("lock").clone();
    drop(hub);
    assert!(reqs
        .iter()
        .any(|r| r.contains("/org/m/resolve/main/model.gguf ")));
    assert!(reqs
        .iter()
        .any(|r| r.contains("/org/m/resolve/v1/model.gguf ")));
}

#[test]
fn run_with_endpoint_threads_revision_into_tree_and_fails_closed_on_sharded() {
    let hub = MockHub::start();
    let ep = hub.url();
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");

    // Bare repo `hf://org/m --revision v1` via `run_with_endpoint` MUST list `/revision/v1` tree
    // and download `v1-only.gguf` (NOT `main-only.gguf`), AND `apr rm hf://org/m --revision v1`
    // must symmetrically delete the downloaded file!
    run_with_endpoint("hf://org/m", Some("v1"), &ep, Some(&cache), false)
        .expect("bare repo pull --revision v1");
    let (_, p_v1) = build_single_cache_path(
        &cache,
        &single_cache_key("hf://org/m/v1-only.gguf", "v1"),
        "v1-only.gguf",
    );
    assert!(
        p_v1.exists(),
        "bare repo pull --revision v1 must write file"
    );
    remove_in_cache_dir(&cache, "hf://org/m", Some("v1"), true)
        .expect("bare repo rm --revision v1 must remove pulled v1 file");
    assert!(
        !p_v1.exists(),
        "bare repo rm --revision v1 must delete file"
    );
    let bare_store = pacha::fetcher::ModelFetcher::with_cache_dir(
        cache.clone(),
        pacha::fetcher::FetchConfig::default(),
    )
    .expect("reopen store after bare rm")
    .list();
    assert!(
        bare_store.is_empty(),
        "store must be empty after bare-ref rm --revision v1: {bare_store:?}"
    );
    let second_bare_rm = remove_in_cache_dir(&cache, "hf://org/m", Some("v1"), true)
        .expect_err("2nd bare repo rm --revision v1 must fail with FileNotFound");
    assert!(
        matches!(second_bare_rm, CliError::FileNotFound(ref p) if p == std::path::Path::new("hf://org/m")),
        "expected FileNotFound(hf://org/m), got {second_bare_rm:?}"
    );

    // Sharded repo `hf://org/sharded-repo --revision v1` via `run_with_endpoint` MUST fail closed!
    let sharded_err = run_with_endpoint(
        "hf://org/sharded-repo",
        Some("v1"),
        &ep,
        Some(&cache),
        false,
    )
    .expect_err("run_with_endpoint sharded + v1 must fail closed");
    assert_eq!(
        sharded_err.to_string(),
        "Invalid APR format: --revision 'v1' is not yet supported for sharded repositories (org/sharded-repo)"
    );

    let reqs = hub.seen.lock().expect("lock").clone();
    drop(hub);
    assert!(reqs
        .iter()
        .any(|r| r.contains("/api/models/org/m/revision/v1 ")));
    assert!(reqs
        .iter()
        .any(|r| r.contains("/org/m/resolve/v1/v1-only.gguf ")));
    assert!(!reqs.iter().any(|r| r.contains("/api/models/org/m ")));
    assert!(reqs
        .iter()
        .any(|r| r.contains("/api/models/org/sharded-repo/revision/v1 ")));
}

#[test]
fn sharded_pull_refuses_non_default_revision_and_cli_rm_revision_dispatches() {
    use crate::commands::pull::{remove_for_rev, run_sharded};
    use crate::error::CliError;
    use crate::{execute_command, Cli, Commands};
    use clap::Parser;

    let err = run_sharded(
        "org",
        "sharded-repo",
        "v1",
        &["m-00001-of-00002.gguf".to_string()],
        false,
    )
    .expect_err("sharded + non-default rev must fail closed");
    assert_eq!(
        err.to_string(),
        "Invalid APR format: --revision 'v1' is not yet supported for sharded repositories (org/sharded-repo)"
    );

    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let cli =
                Cli::try_parse_from(["apr", "rm", "hf://org/m/model.gguf", "--revision", "v1"])
                    .expect("parse apr rm --revision");
            match cli.command.as_ref() {
                Commands::Rm {
                    model_ref,
                    revision,
                } => {
                    assert_eq!(model_ref, "hf://org/m/model.gguf");
                    assert_eq!(revision.as_deref(), Some("v1"));
                }
                other => panic!("expected Commands::Rm, got {other:?}"),
            }

            let cli_local = Cli::try_parse_from(["apr", "rm", "./local.gguf", "--revision", "v1"])
                .expect("parse apr rm local --revision");
            let dispatch_err =
                execute_command(&cli_local).expect_err("non-HF rm --revision must fail");
            assert_eq!(
                dispatch_err.to_string(),
                "Invalid APR format: --revision is only supported for HuggingFace sources, got: ./local.gguf"
            );
        })
        .expect("spawn 16MiB thread")
        .join()
        .expect("join CLI rm --revision test");

    let bad_rev = remove_for_rev("hf://org/m/model.gguf", Some("../bad"), false)
        .expect_err("traversal rev must fail in remove_for_rev");
    assert!(
        bad_rev.to_string().contains("Invalid revision '../bad'"),
        "unexpected error: {bad_rev}"
    );

    let sentinel = "hf://org/nonexistent-fuj05a2b-sentinel/model.gguf";
    let missing = remove_for_rev(sentinel, Some("v1"), true)
        .expect_err("missing revision entry must return FileNotFound");
    assert!(
        matches!(missing, CliError::FileNotFound(ref p) if p == std::path::Path::new(sentinel)),
        "expected FileNotFound({sentinel}), got {missing:?}"
    );
}

#[test]
fn explicit_file_rm_preserves_sibling_file_and_cleans_single_main_record() {
    let hub = MockHub::start();
    let ep = hub.url();
    let tmp = tempfile::tempdir().expect("tempdir");
    let cache = tmp.path().join("pacha");

    // Two files under the SAME repo@v1: removing a.gguf must NOT delete sibling b.gguf or its record.
    let uri_a = "hf://org/m/a.gguf";
    let uri_b = "hf://org/m/b.gguf";
    run_single_file_streaming(uri_a, "v1", &ep, &cache, false).expect("pull a v1");
    run_single_file_streaming(uri_b, "v1", &ep, &cache, false).expect("pull b v1");
    let (_, p_a) = build_single_cache_path(&cache, &single_cache_key(uri_a, "v1"), "a.gguf");
    let (_, p_b) = build_single_cache_path(&cache, &single_cache_key(uri_b, "v1"), "b.gguf");
    assert!(p_a.exists() && p_b.exists());

    remove_in_cache_dir(&cache, uri_a, Some("v1"), true).expect("rm a.gguf v1");
    assert!(!p_a.exists(), "a.gguf must be deleted");
    assert!(p_b.exists(), "sibling b.gguf must survive rm a.gguf");
    assert_eq!(std::fs::read(&p_b).unwrap(), b"v1-gguf-bytes");
    let after_a = pacha::fetcher::ModelFetcher::with_cache_dir(
        cache.clone(),
        pacha::fetcher::FetchConfig::default(),
    )
    .expect("reopen store")
    .list();
    assert!(
        after_a
            .iter()
            .any(|m| m.name == "org/m@v1" && m.path == p_b),
        "sibling b.gguf record must remain in store: {after_a:?}"
    );

    // Explicit-file default-rev (`main`) rm on a single-file repo deletes both file and store record.
    let uri_solo = "hf://org/solo/model.gguf";
    run_single_file_streaming(uri_solo, "main", &ep, &cache, false).expect("pull solo main");
    let (_, p_solo) =
        build_single_cache_path(&cache, &single_cache_key(uri_solo, "main"), "model.gguf");
    assert!(p_solo.exists());
    remove_in_cache_dir(&cache, uri_solo, None, true).expect("rm solo explicit file at main");
    assert!(!p_solo.exists(), "solo main file must be deleted");
    let after_solo = pacha::fetcher::ModelFetcher::with_cache_dir(
        cache.clone(),
        pacha::fetcher::FetchConfig::default(),
    )
    .expect("reopen store after solo rm")
    .list();
    assert!(
        !after_solo.iter().any(|m| m.name == "org/solo"),
        "org/solo record must be cleaned up on explicit-file default-rev rm: {after_solo:?}"
    );
}
