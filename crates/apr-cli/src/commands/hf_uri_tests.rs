use super::*;
use crate::commands::pull::{
    build_single_cache_path, fetch_safetensors_companions_for_rev, resolve_cache_dir_for_ref,
    resolve_hf_model, resolve_hf_model_for_rev, run_sharded, run_single_file_streaming,
    store_path_for_name, ResolvedModel,
};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn parse_hf_uri_rev_and_file_variants() {
    let p = parse_hf_uri("hf://unsloth/Qwen4-35B-A3B-GGUF@v1.2").expect("rev");
    assert_eq!(p.org, "unsloth");
    assert_eq!(p.repo, "Qwen4-35B-A3B-GGUF");
    assert_eq!(p.revision.as_deref(), Some("v1.2"));
    assert_eq!(p.file, None);

    let p = parse_hf_uri("hf://org/repo@v2/model.gguf").expect("rev before file");
    assert_eq!(p.revision.as_deref(), Some("v2"));
    assert_eq!(p.file.as_deref(), Some("model.gguf"));

    let p = parse_hf_uri("hf://org/repo/model.gguf@v3").expect("rev after file");
    assert_eq!(p.revision.as_deref(), Some("v3"));
    assert_eq!(p.file.as_deref(), Some("model.gguf"));

    let p = parse_hf_uri("hf://org/repo/models/x.gguf@v4").expect("nested subdir file");
    assert_eq!(p.revision.as_deref(), Some("v4"));
    assert_eq!(p.file.as_deref(), Some("models/x.gguf"));

    let p = parse_hf_uri("hf://org/repo/models/sub").expect("dotless path has no file");
    assert_eq!(p.file, None);
}

#[test]
fn parse_hf_uri_rejects_malformed_inputs_and_pins_errors() {
    for bad in [
        "org/repo",
        "hf://onlyorg",
        "hf:///repo",
        "hf://org/",
        "hf://org/repo:",
        "hf://org/repo@",
        "hf://../repo",
        "hf://org/..",
        "hf://org/repo@../etc",
        "hf://org/repo@https://evil",
        "hf://org/repo@a b",
        "hf://org/repo@a?b",
        "hf://org/repo@a#b",
        "hf://org/repo@a\\b",
        "hf://org/repo/../../other/model.gguf",
        "hf://org/repo/sub.v1/../model.gguf",
        "hf://org/repo/sub.v1//model.gguf",
        "hf://org/repo/sub.v1\\model.gguf",
        "hf://org/repo/./model.gguf",
        "hf://org/repo/a.b/./m.gguf",
        "hf://org/repo/a.b/%2e%2e/model.gguf",
        "hf://%2e%2e/repo/m.gguf",
        "hf://org/repo/x.y@a/%2e%2e/victim",
        "hf://org/repo/x.y@a/b",
        "hf://org/repo@v1%2f2",
        "hf://./bad/m.gguf",
        "hf://org/./m.gguf",
        "hf://org/repo@.",
        "hf://org/repo/m.gguf@.",
        "hf://org/re\u{1}po",
        "hf://org/repo/m\u{1}.gguf",
        "hf://org/re po",
        "hf://a b/repo",
        "hf://a:b/repo",
        "hf://a@b/repo/m.gguf",
        "hf://org/repo@a@b",
        "hf://org/repo@a:b",
        "hf://org/repo@v1/model.gguf@v2",
        "hf://org/repo@refs/pr/3",
        "hf://org/repo@feat/x/model.gguf",
        "hf://org/repo/x.y@a@b",
    ] {
        assert!(parse_hf_uri(bad).is_err(), "expected error for {bad:?}");
    }
    for slash_rev in ["hf://org/repo@refs/pr/3", "hf://org/repo@feat/x/model.gguf"] {
        let e = parse_hf_uri(slash_rev).unwrap_err().to_string();
        assert!(e.contains("forbidden char"), "{slash_rev} got: {e}");
    }
    let rev_err = parse_hf_uri("hf://org/repo@a:b").unwrap_err().to_string();
    assert!(
        rev_err.contains("Invalid revision 'a:b': forbidden char"),
        "got: {rev_err}"
    );
    let src_err = parse_hf_uri("org/repo").unwrap_err().to_string();
    assert!(
        src_err.contains("Invalid HuggingFace source: org/repo"),
        "got: {src_err}"
    );
}

#[test]
fn attach_revision_if_hf_attaches_hf_and_rejects_non_hf_strictly() {
    assert_eq!(
        attach_revision_if_hf("hf://org/repo", Some("v1")).expect("ok"),
        "hf://org/repo@v1"
    );
    assert_eq!(
        attach_revision_if_hf("org/repo", Some("v1")).expect("ok"),
        "org/repo@v1"
    );
    assert_eq!(
        attach_revision_if_hf("hf://org/repo", None).expect("ok"),
        "hf://org/repo"
    );
    assert_eq!(
        attach_revision_if_hf("https://example.com/m.gguf", None).expect("ok"),
        "https://example.com/m.gguf"
    );

    let conflict = attach_revision_if_hf("hf://org/repo@v2", Some("v1"))
        .unwrap_err()
        .to_string();
    assert!(conflict.contains("Conflicting @rev/v1"), "got: {conflict}");
    assert!(attach_revision_if_hf("hf://org/repo@v1/x.gguf", Some("main")).is_err());

    for bad in ["refs/pr/3", ".", "..", "v1%2f2", "a:b"] {
        assert!(
            attach_revision_if_hf("hf://org/repo", Some(bad)).is_err(),
            "expected err for {bad}"
        );
    }

    for non_hf in [
        "https://example.com/m.gguf",
        "/models/x.gguf",
        "./local/x.gguf",
        "llama3",
    ] {
        let err = attach_revision_if_hf(non_hf, Some("main"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!(
                "--revision is only supported for HuggingFace sources, got: {non_hf}"
            )),
            "expected strict non-HF refusal for {non_hf}, got: {err}"
        );
    }
}

#[test]
fn strip_hf_revision_routes_single_file_and_repo_end_to_end() {
    // End-to-end 1: single-file + --revision keeps SingleFile routing and preserves rev.
    let (clean_file, rev) =
        strip_hf_revision("hf://org/repo/model.gguf", Some("v1")).expect("single file + rev");
    assert_eq!(clean_file, "hf://org/repo/model.gguf");
    assert_eq!(rev, "v1");
    match resolve_hf_model(&clean_file).expect("resolve single") {
        ResolvedModel::SingleFile(u) => assert_eq!(u, "hf://org/repo/model.gguf"),
        other => panic!("expected SingleFile, got {other:?}"),
    }

    // End-to-end 2: hf://org/repo@v1 strips @v1 before resolve_hf_model so repo is clean.
    let (clean_repo, rev2) = strip_hf_revision("hf://org/repo@v1", None).expect("repo@v1");
    assert_eq!(clean_repo, "hf://org/repo");
    assert_eq!(rev2, "v1");

    // End-to-end 3: malformed HF URI errors loudly instead of falling back to "main".
    assert!(strip_hf_revision("hf://org/repo@a:b", None).is_err());

    // End-to-end 4: non-HF passes through without --revision, refuses with --revision.
    let (url, default_rev) =
        strip_hf_revision("https://example.com/m.gguf", None).expect("non-hf no rev");
    assert_eq!(url, "https://example.com/m.gguf");
    assert_eq!(default_rev, "main");
    assert!(strip_hf_revision("https://example.com/m.gguf", Some("v1")).is_err());
}

fn spawn_mock_hub(
    responses: Vec<&'static str>,
) -> (
    std::net::SocketAddr,
    Arc<Mutex<Vec<String>>>,
    std::thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen);
    let handle = std::thread::spawn(move || {
        for body in responses {
            let (mut s, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap_or(0);
            let line = String::from_utf8_lossy(&buf[..n])
                .lines()
                .next()
                .unwrap_or("")
                .to_string();
            seen_c.lock().expect("lock").push(line);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    (addr, seen, handle)
}

#[test]
fn sharded_safetensors_and_companions_honor_revision_never_main() {
    let _env_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Run sequentially under one test to avoid parallel HF_ENDPOINT env races.
    let (addr, seen, handle) = spawn_mock_hub(vec![
        r#"{"siblings":[{"rfilename":"model.safetensors.index.json"}]}"#,
        r#"{"weight_map":{"w":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        r#"{"tok":1}"#,
        r#"{"cfg":1}"#,
        r#"{"tc":1}"#,
        r#"sp-bytes"#,
    ]);

    let prev = std::env::var(super::super::hf_endpoint::HF_ENDPOINT_ENV).ok();
    std::env::set_var(
        super::super::hf_endpoint::HF_ENDPOINT_ENV,
        format!("http://{addr}"),
    );

    let resolved =
        resolve_hf_model_for_rev("hf://org/repo", "v2.0").expect("resolve sharded safetensors");
    match resolved {
        ResolvedModel::Sharded {
            org,
            repo,
            shard_files,
        } => {
            assert_eq!(org, "org");
            assert_eq!(repo, "repo");
            assert_eq!(shard_files.len(), 2);
        }
        other => panic!("expected Sharded, got {other:?}"),
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let model_path = tmp.path().join("abc123.safetensors");
    std::fs::write(&model_path, b"weights").expect("write model");
    fetch_safetensors_companions_for_rev(&model_path, "hf://org/repo/model.safetensors", "v2.0")
        .expect("fetch companions");

    if let Some(v) = prev {
        std::env::set_var(super::super::hf_endpoint::HF_ENDPOINT_ENV, v);
    } else {
        std::env::remove_var(super::super::hf_endpoint::HF_ENDPOINT_ENV);
    }
    handle.join().expect("mock hub thread");

    let reqs = seen.lock().expect("lock");
    assert_eq!(
        reqs.len(),
        6,
        "expected 2 resolve + 4 companion requests: {reqs:?}"
    );
    assert!(
        reqs[0].contains("/api/models/org/repo/revision/v2.0 "),
        "expected /revision/v2.0 in API req, got: {}",
        reqs[0]
    );
    assert!(
        reqs[1].contains("/org/repo/resolve/v2.0/model.safetensors.index.json "),
        "expected /resolve/v2.0/ in index req, got: {}",
        reqs[1]
    );
    for r in &reqs[2..] {
        assert!(
            r.contains("/org/repo/resolve/v2.0/") && !r.contains("/resolve/main/"),
            "companion request must use resolve/v2.0, got: {r}"
        );
    }
}

#[test]
fn revision_scoped_cache_keys_isolate_main_and_v1_single_and_sharded() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let model_ref = "hf://org/m/model.safetensors";

    let key_main = revision_scoped_key(model_ref, "main");
    let key_v1 = revision_scoped_key(model_ref, "v1");
    assert_eq!(key_main, model_ref);
    assert_eq!(key_v1, "hf://org/m/model.safetensors@v1");

    let (ext_main, path_main) = build_single_cache_path(tmp.path(), &key_main, "model.safetensors");
    let (ext_v1, path_v1) = build_single_cache_path(tmp.path(), &key_v1, "model.safetensors");
    assert_eq!(ext_main, "safetensors");
    assert_eq!(ext_v1, "safetensors");
    assert_ne!(
        path_main, path_v1,
        "main and --revision v1 must not share a single-file cache path"
    );

    // Populating main cache must NOT cause --revision v1 to see an existing cached file.
    std::fs::write(&path_main, b"main-weights").expect("write main cache");
    assert!(path_main.exists());
    assert!(
        !path_v1.exists(),
        "pulling --revision v1 must not hit main's cached file"
    );
    // Companion stems also differ because file_stem() comes from the revision-scoped cache path.
    assert_ne!(path_main.file_stem(), path_v1.file_stem());

    // Sharded repo cache dir key also isolates revisions.
    assert_eq!(revision_scoped_key("Qwen4-35B", "main"), "Qwen4-35B");
    assert_eq!(revision_scoped_key("Qwen4-35B", "v1"), "Qwen4-35B@v1");
}

struct EnvGuard(Vec<(&'static str, Option<String>)>);
impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in &self.0 {
            if let Some(val) = v {
                std::env::set_var(k, val);
            } else {
                std::env::remove_var(k);
            }
        }
    }
}

fn respond_rev_hub_req(stream: &mut std::net::TcpStream, seen: &Arc<Mutex<Vec<String>>>) {
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf).unwrap_or(0);
    let line = String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or("")
        .to_string();
    seen.lock().expect("lock").push(line.clone());
    let body: Option<&[u8]> = if line.contains("model.gguf") {
        Some(if line.contains("/v1/") {
            b"v1-gguf-bytes"
        } else {
            b"main-gguf-bytes"
        })
    } else if line.contains("model.safetensors.index.json") {
        Some(br#"{"weight_map":{"w":"s1.safetensors"}}"#)
    } else if line.contains("s1.safetensors") {
        Some(b"shard-1-bytes")
    } else if line.contains("config.json") {
        Some(b"{}")
    } else {
        None
    };
    if let Some(b) = body {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            b.len()
        );
        let _ = stream.write_all(hdr.as_bytes());
        let _ = stream.write_all(b);
    } else {
        let _ = stream
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    }
}

#[test]
fn mock_hub_single_and_sharded_pulls_fire_revision_urls_without_main_alias() {
    let _env_guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen);
    let handle = std::thread::spawn(move || {
        for _ in 0..14 {
            let Ok((mut s, _)) = listener.accept() else {
                break;
            };
            respond_rev_hub_req(&mut s, &seen_c);
        }
    });

    let tmp = tempfile::tempdir().expect("tempdir");
    let _restore = EnvGuard(vec![
        (
            super::super::hf_endpoint::HF_ENDPOINT_ENV,
            std::env::var(super::super::hf_endpoint::HF_ENDPOINT_ENV).ok(),
        ),
        ("XDG_CACHE_HOME", std::env::var("XDG_CACHE_HOME").ok()),
        ("HOME", std::env::var("HOME").ok()),
    ]);
    std::env::set_var(
        super::super::hf_endpoint::HF_ENDPOINT_ENV,
        format!("http://{addr}"),
    );
    std::env::set_var("XDG_CACHE_HOME", tmp.path().join("xdg"));
    std::env::set_var("HOME", tmp.path());

    // Single-file: pull main then v1 in same cache -> distinct store names & both GETs fire.
    run_single_file_streaming("hf://org/m/model.gguf", "main", false).expect("pull main");
    run_single_file_streaming("hf://org/m/model.gguf", "v1", false).expect("pull v1");
    let p_main = store_path_for_name("org/m").expect("main store entry");
    let p_v1 = store_path_for_name("org/m@v1").expect("v1 store entry");
    assert_ne!(p_main, p_v1, "store_path_for_name must isolate main vs v1");
    assert_eq!(
        std::fs::read(&p_main).expect("read main"),
        b"main-gguf-bytes"
    );
    assert_eq!(std::fs::read(&p_v1).expect("read v1"), b"v1-gguf-bytes");

    // Sharded: pull main then v1 in same temp HOME -> both succeed, distinct dirs, v1 GETs fire.
    let shards = vec!["s1.safetensors".to_string()];
    run_sharded("org", "m", "main", &shards, false).expect("sharded main");
    run_sharded("org", "m", "v1", &shards, false).expect("sharded v1");
    handle.join().expect("mock hub thread");

    let dir_main = resolve_cache_dir_for_ref("hf://org/m@main").expect("main dir");
    let dir_v1 = resolve_cache_dir_for_ref("hf://org/m@v1").expect("v1 dir");
    assert_ne!(
        dir_main, dir_v1,
        "sharded cache dirs must isolate main vs v1"
    );
    assert!(dir_main.join("s1.safetensors").is_file());
    assert!(dir_v1.join("s1.safetensors").is_file());

    let reqs = seen.lock().expect("lock");
    assert!(
        reqs.iter()
            .any(|r| r.contains("/org/m/resolve/main/model.gguf ")),
        "expected main single-file GET, saw: {reqs:?}"
    );
    assert!(
        reqs.iter()
            .any(|r| r.contains("/org/m/resolve/v1/model.gguf ")),
        "pulling v1 into same cache MUST fire v1 GET, saw: {reqs:?}"
    );
    assert!(
        reqs.iter()
            .any(|r| r.contains("/org/m/resolve/v1/model.safetensors.index.json ")),
        "run_sharded must request /resolve/v1/ index, saw: {reqs:?}"
    );
    assert!(
        reqs.iter()
            .any(|r| r.contains("/org/m/resolve/v1/s1.safetensors ")),
        "run_sharded must request /resolve/v1/ shard, saw: {reqs:?}"
    );
}
