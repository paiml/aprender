//! `speed-ab`: what is not a measurement exits 2, since 0 means "not slower" and 1 "slower".
#![cfg(target_os = "linux")]

use std::process::Command;

fn stderr_of_exit_2(args: &[&str]) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_aprender-ci-tools"));
    let out = command.arg("speed-ab").args(args).output().expect("spawn");
    assert_eq!(out.status.code(), Some(2), "{args:?}");
    assert!(out.stdout.is_empty(), "{args:?}");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_call_that_measures_nothing_exits_2() {
    let model = concat!(env!("CARGO_TARGET_TMPDIR"), "/speed_ab_cli.gguf");
    std::fs::write(model, "GGUF and no more").expect("write");
    assert!(stderr_of_exit_2(&[]).contains("<OLD> <NEW> <MODEL>"));
    let named_so = concat!(env!("CARGO_TARGET_TMPDIR"), "/speed_ab_text.gguf");
    std::fs::write(named_so, "plain text").expect("write");
    assert!(stderr_of_exit_2(&["/no/old", "/no/new", named_so]).contains("not a GGUF model"));
    let few = stderr_of_exit_2(&["/no/old", "/no/new", model, "--rounds", "1"]);
    assert!(few.contains("at least 5 rounds"), "{few}");
    // The old program runs first: this turns red when OLD and NEW are mixed up.
    let missing = stderr_of_exit_2(&["/no/old", "/no/new", model]);
    assert!(missing.contains("/no/old"), "{missing}");
}
