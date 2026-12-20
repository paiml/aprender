use super::*;
use crate::commands::pull::{
    build_single_cache_path, cache_stem_for_ref, fetch_safetensors_companions_for_rev,
    resolve_cache_dir_for_ref_with_rev, resolve_hf_model_for_rev, run_sharded,
    run_single_file_streaming, store_path_for_name, ResolvedModel,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

static ENV_LOCK: Mutex<()> = Mutex::new(());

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

fn mock_body(line: &str) -> Option<&'static [u8]> {
    let routes: &[(&str, &[u8])] = &[
        (
            "/api/models/",
            br#"{"siblings":[{"rfilename":"model.safetensors.index.json"}]}"#,
        ),
        ("/v1/model.gguf", b"v1-gguf"),
        ("model.gguf", b"main-gguf"),
        (
            "model.safetensors.index.json",
            br#"{"weight_map":{"w":"s1.safetensors"}}"#,
        ),
        ("s1.safetensors", b"shard-1"),
        ("config.json", b"{}"),
    ];
    routes
        .iter()
        .find(|(k, _)| line.contains(k))
        .map(|(_, v)| *v)
}

fn respond_mock(stream: &mut TcpStream, seen: &Arc<Mutex<Vec<String>>>) {
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf).unwrap_or(0);
    let line = String::from_utf8_lossy(&buf[..n])
        .lines()
        .next()
        .unwrap_or("")
        .to_string();
    seen.lock().expect("lock").push(line.clone());
    match mock_body(&line) {
        Some(b) => {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                b.len()
            );
            let _ = stream.write_all(hdr.as_bytes());
            let _ = stream.write_all(b);
        }
        None => {
            let _ = stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
        }
    }
}

#[test]
fn resolve_hf_revision_validates_and_refuses_non_hf_strictly() {
    assert_eq!(resolve_hf_revision("hf://org/repo", None).unwrap(), "main");
    assert_eq!(
        resolve_hf_revision("https://example.com/m.gguf", None).unwrap(),
        "main"
    );
    assert_eq!(
        resolve_hf_revision("hf://org/repo", Some("v1.2")).unwrap(),
        "v1.2"
    );
    assert_eq!(resolve_hf_revision("org/repo", Some("v1")).unwrap(), "v1");
    for bad in [
        "",
        ".",
        "..",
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
        let err = resolve_hf_revision("hf://org/repo", Some(bad))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!("Invalid revision '{bad}':")),
            "expected Invalid revision for {bad:?}, got: {err}"
        );
    }
    let rev_err = resolve_hf_revision("hf://org/repo", Some("refs/pr/3"))
        .unwrap_err()
        .to_string();
    assert!(
        rev_err.contains("Invalid revision 'refs/pr/3': forbidden char"),
        "got: {rev_err}"
    );
    for non_hf in [
        "https://example.com/m.gguf",
        "/models/x.gguf",
        "./local/x.gguf",
        "llama3",
    ] {
        // Explicit `--revision main` is identical to absent for non-HF sources.
        assert_eq!(resolve_hf_revision(non_hf, Some("main")).unwrap(), "main");
        let err = resolve_hf_revision(non_hf, Some("v1"))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!(
                "--revision is only supported for HuggingFace sources, got: {non_hf}"
            )),
            "expected strict refusal for {non_hf}, got: {err}"
        );
    }
    // Exact length boundary: 128 Ok, 129 Err
    let ok128 = "a".repeat(128);
    assert_eq!(
        resolve_hf_revision("hf://org/repo", Some(&ok128)).unwrap(),
        ok128
    );
    let err129 = resolve_hf_revision("hf://org/repo", Some(&"a".repeat(129)))
        .unwrap_err()
        .to_string();
    assert!(err129.contains("forbidden char"), "got: {err129}");
    assert_eq!(revision_scoped_key("org/repo", "main"), "org/repo");
    assert_eq!(revision_scoped_key("org/repo", "v1"), "org/repo@v1");
    // Cache-key collision guard + apr rm cache_stem_for_ref parity
    let tmp = tempfile::tempdir().expect("tempdir");
    // Explicit directory + --revision v1 must return exact Err (not silently ignore --revision).
    let dir_err = resolve_cache_dir_for_ref_with_rev(tmp.path().to_str().unwrap(), Some("v1"))
        .unwrap_err()
        .to_string();
    assert!(
        dir_err.contains("--revision is only supported for HuggingFace sources"),
        "got: {dir_err}"
    );
    assert_eq!(
        resolve_cache_dir_for_ref_with_rev(tmp.path().to_str().unwrap(), Some("main")).unwrap(),
        tmp.path()
    );
    let (_, p_lit) = build_single_cache_path(
        tmp.path(),
        &revision_cache_key("hf://org/m/model.gguf@v1", "main"),
        "model.gguf@v1",
    );
    let (_, p_rev) = build_single_cache_path(
        tmp.path(),
        &revision_cache_key("hf://org/m/model.gguf", "v1"),
        "model.gguf",
    );
    assert_ne!(p_lit, p_rev);
    assert_eq!(
        cache_stem_for_ref("hf://org/m/model.gguf@v1"),
        p_rev.file_stem().unwrap().to_str().unwrap()
    );
    // Literal `@` inside filename (`model@v1.gguf`) must NOT be split as a revision.
    let (_, p_at_in_name) = build_single_cache_path(
        tmp.path(),
        &revision_cache_key("hf://org/m/model@v1.gguf", "main"),
        "model@v1.gguf",
    );
    assert_eq!(
        cache_stem_for_ref("hf://org/m/model@v1.gguf"),
        p_at_in_name.file_stem().unwrap().to_str().unwrap()
    );
    // Non-hf:// ref with @v1 must NOT trigger hf:// revision splitting (kills starts_with("hf://") guard).
    assert_eq!(
        cache_stem_for_ref("org/m/model.gguf@v1"),
        blake3::hash(b"org/m/model.gguf@v1").to_hex()[..16]
    );
    assert_eq!(
        cache_stem_for_ref("hf://org/m/model.gguf"),
        build_single_cache_path(tmp.path(), "hf://org/m/model.gguf", "model.gguf")
            .1
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
    );
}

#[test]
fn mock_hub_revision_propagates_to_single_sharded_and_companions_without_aliasing() {
    let _serial = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hub");
    let addr = listener.local_addr().expect("addr");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen);
    let handle = std::thread::spawn(move || {
        for _ in 0..22 {
            let Ok((mut s, _)) = listener.accept() else {
                break;
            };
            respond_mock(&mut s, &seen_c);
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

    run_single_file_streaming("hf://org/m/model.gguf", "main", false).expect("pull main");
    run_single_file_streaming("hf://org/m/model.gguf", "v1", false).expect("pull v1");
    let p_main = store_path_for_name("org/m").expect("main store");
    let p_v1 = store_path_for_name("org/m@v1").expect("v1 store");
    assert_ne!(p_main, p_v1);
    assert_eq!(std::fs::read(&p_main).unwrap(), b"main-gguf");
    assert_eq!(std::fs::read(&p_v1).unwrap(), b"v1-gguf");

    let shards = vec!["s1.safetensors".to_string()];
    run_sharded("org", "m", "main", &shards, false).expect("sharded main");
    run_sharded("org", "m", "v1", &shards, false).expect("sharded v1");
    let dir_main = resolve_cache_dir_for_ref_with_rev("org/m", None).expect("dir main");
    let dir_v1 = resolve_cache_dir_for_ref_with_rev("org/m", Some("v1")).expect("dir v1");
    assert_ne!(dir_main, dir_v1);
    assert!(dir_main.join("s1.safetensors").is_file());
    assert!(dir_v1.join("s1.safetensors").is_file());

    let resolved_main = resolve_hf_model_for_rev("hf://org/m", "main").expect("resolve main");
    assert!(matches!(resolved_main, ResolvedModel::Sharded { .. }));
    let resolved = resolve_hf_model_for_rev("hf://org/m", "v1").expect("resolve v1");
    assert!(matches!(resolved, ResolvedModel::Sharded { .. }));
    let st = tmp.path().join("stem.safetensors");
    std::fs::write(&st, b"w").unwrap();
    fetch_safetensors_companions_for_rev(&st, "hf://org/m/model.safetensors", "v1")
        .expect("companions v1");

    handle.join().expect("mock hub thread");
    let reqs = seen.lock().expect("lock");
    for must_have in [
        "/org/m/resolve/main/model.gguf ",
        "/org/m/resolve/v1/model.gguf ",
        "/org/m/resolve/v1/model.safetensors.index.json ",
        "/org/m/resolve/v1/s1.safetensors ",
        "/api/models/org/m/revision/main ",
        "/api/models/org/m/revision/v1 ",
        "/org/m/resolve/v1/config.json ",
    ] {
        assert!(
            reqs.iter().any(|r| r.contains(must_have)),
            "missing expected request {must_have:?} in {reqs:?}"
        );
    }
}
