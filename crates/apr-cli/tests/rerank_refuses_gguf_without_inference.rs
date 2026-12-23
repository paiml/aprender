//! What a build WITHOUT `inference` refuses by name. #7294 (EG-5, I-3): `apr rerank` refuses a GGUF file before
//! it reads `--vocab`. #7073: `apr run --backend` refuses a backend that is not compiled. The in-crate unit tests
//! cannot run there (the lib's test target does not compile under `--no-default-features`), so this drives the
//! built `apr` binary.
#![cfg(not(feature = "inference"))]

use std::io::Write;
use std::process::Command;

#[test]
fn rerank_refuses_gguf_magic_without_inference_before_the_vocab() {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(b"GGUF\x03\0\0\0").expect("write");
    let out = Command::new(env!("CARGO_BIN_EXE_apr"))
        .arg("rerank")
        .arg(file.path())
        .args(["--query", "q", "--passage", "p"])
        .args(["--vocab", "/nonexistent/eg5/vocab.txt"])
        .output()
        .expect("run apr");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(6), "{stderr}");
    assert!(stderr.contains("not GGUF"), "{stderr}");
    assert!(!stderr.contains("vocab"), "{stderr}");
}

#[test]
fn run_refuses_a_backend_that_is_not_compiled() {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    file.write_all(b"GGUF\x03\0\0\0").expect("write");
    for (backend, exit, reason) in [
        (
            "wgpu",
            9,
            "the wgpu backend is not compiled into this build",
        ),
        ("cuda", 5, "built WITHOUT the `cuda` feature"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_apr"))
            .arg("run")
            .arg(file.path())
            .args(["--backend", backend, "--prompt", "hi"])
            .output()
            .expect("run apr");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(exit), "{backend}: {stderr}");
        assert!(stderr.contains(reason), "{backend}: {stderr}");
    }
}
