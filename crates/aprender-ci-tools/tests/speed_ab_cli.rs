//! `speed-ab`: what is not a measurement exits 2, since 0 means "not slower" and 1 "slower".
use std::process::Command;

#[test]
fn a_call_that_measures_nothing_exits_2() {
    for args in [
        &["speed-ab"][..],
        &["speed-ab", "/no/old", "/no/new", "m.gguf"],
        &["speed-ab", "/no/old", "/no/new", "m.apr"],
        &["speed-ab", "/no/old", "/no/new", "m.gguf", "--rounds", "1"],
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_aprender-ci-tools"));
        let out = command
            .args(args)
            .output()
            .expect("spawn aprender-ci-tools");
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(!out.stderr.is_empty() && out.stdout.is_empty(), "{args:?}");
    }
}
