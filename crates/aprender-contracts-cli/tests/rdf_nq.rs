//! PVSHACL-001 (aprender#8039) — `pv rdf nq`, driven through the BUILT binary: Turtle files to N-Quads, one graph
//! per file. Exit 0 all written, 1 a file that does not parse, 2 output not written. Only 0 is complete.

use std::path::Path;
use std::process::{Command, Output, Stdio};

const XSD: &str = "http://www.w3.org/2001/XMLSchema#";

fn pv(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir)
        .args(["rdf", "nq"])
        .args(args)
        .output()
        .expect("pv runs")
}

fn dir_with(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("scratch dir");
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).expect("input is written");
    }
    dir
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).expect("UTF-8")
}

#[test]
fn one_graph_per_file_in_argument_order() {
    let ttl = "_:x <x:p> \"a\\tb\\n\\\"c\\\"\\\\\\b\\f\", 7, \"v\"^^<x:dt> . _:x <x:p> 7 .";
    let dir = dir_with(&[("b.ttl", ttl), ("a.ttl", ttl)]);
    let b = dir.path().join("b.ttl");
    let b = b.to_str().expect("UTF-8");
    let out = pv(dir.path(), &[b, "a.ttl"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let a = dir.path().canonicalize().expect("real").join("a.ttl");
    let quads = |node: u32, graph: &str| {
        format!(
            "_:b{node} <x:p> \"7\"^^<{XSD}integer> <file://{graph}> .\n\
             _:b{node} <x:p> \"a\\tb\\n\\\"c\\\"\\\\\u{8}\\f\" <file://{graph}> .\n\
             _:b{node} <x:p> \"v\"^^<x:dt> <file://{graph}> .\n"
        )
    };
    let want = quads(0, b) + &quads(1, a.to_str().expect("UTF-8"));
    assert_eq!(text(&out.stdout), want);
    assert_eq!(pv(dir.path(), &[b, "a.ttl"]).stdout, out.stdout);
}

#[test]
fn the_file_is_the_base_and_odd_characters_of_its_path_are_encoded() {
    let dir = dir_with(&[("a b#%.ttl", "<> <#p> <o> .")]);
    let out = pv(dir.path(), &["a b#%.ttl"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let root = dir.path().canonicalize().expect("real");
    let root = root.to_str().expect("UTF-8");
    let file = format!("file://{root}/a%20b%23%25.ttl");
    assert_eq!(
        text(&out.stdout),
        format!("<{file}> <{file}#p> <file://{root}/o> <{file}> .\n")
    );
}

#[test]
fn dot_segments_leave_the_graph_name_and_brackets_are_encoded() {
    let dir = dir_with(&[("[1].ttl", "<> <x:p> <o> .")]);
    std::fs::create_dir(dir.path().join("sub")).expect("folder");
    let root = dir.path().canonicalize().expect("real");
    let file = format!("file://{}/%5B1%5D.ttl", root.to_str().expect("UTF-8"));
    let out = pv(&dir.path().join("sub"), &["./../[1].ttl"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let o = format!("file://{}/o", root.to_str().expect("UTF-8"));
    assert_eq!(
        text(&out.stdout),
        format!("<{file}> <x:p> <{o}> <{file}> .\n")
    );
}

#[test]
fn a_file_that_does_not_parse_or_read_exits_1_and_is_named() {
    let dir = dir_with(&[
        ("ok.ttl", "<x:s> <x:p> <x:o> ."),
        ("bad.ttl", "\n<x:s> <x:p> ."),
    ]);
    for (args, want) in [
        (vec!["bad.ttl"], "bad.ttl:2:13: expected an object"),
        (vec!["ok.ttl", "bad.ttl"], "bad.ttl:2:13:"),
        (vec!["absent.ttl", "ok.ttl"], "absent.ttl: "),
        (vec!["."], ".: "),
    ] {
        let out = pv(dir.path(), &args);
        assert_eq!(out.status.code(), Some(1), "{args:?}");
        assert!(
            text(&out.stderr).contains(want),
            "{args:?}: {}",
            text(&out.stderr)
        );
    }
    std::fs::write(dir.path().join("latin1.ttl"), b"<x:s> <x:p> \"\xe9\" .").expect("written");
    assert_eq!(pv(dir.path(), &["latin1.ttl"]).status.code(), Some(1));
}

#[test]
fn help_exits_0_and_no_file_is_a_usage_error() {
    let dir = dir_with(&[]);
    assert_eq!(pv(dir.path(), &["--help"]).status.code(), Some(0));
    assert_eq!(pv(dir.path(), &[]).status.code(), Some(2));
}

#[cfg(target_os = "linux")]
#[test]
fn output_that_cannot_be_written_is_never_exit_0() {
    // Small output (lost only at the last flush) and large output (lost mid-way).
    for n in [1, 5_000] {
        let body: String = (0..n).map(|i| format!("<x:s> <x:p> {i} .\n")).collect();
        let dir = dir_with(&[("a.ttl", &body)]);
        let full = std::fs::OpenOptions::new()
            .write(true)
            .open("/dev/full")
            .expect("/dev/full");
        let out = Command::new(env!("CARGO_BIN_EXE_pv"))
            .current_dir(dir.path())
            .args(["rdf", "nq", "a.ttl"])
            .stdin(Stdio::null())
            .stdout(Stdio::from(full))
            .stderr(Stdio::piped())
            .output()
            .expect("pv runs");
        assert_eq!(out.status.code(), Some(2), "{n}");
        assert!(text(&out.stderr).contains("cannot write the output"));
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_reader_that_stops_early_is_not_exit_0() {
    let body: String = (0..20_000)
        .map(|i| format!("<x:s> <x:p> {i} .\n"))
        .collect();
    let dir = dir_with(&[("a.ttl", &body)]);
    let mut child = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir.path())
        .args(["rdf", "nq", "a.ttl"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("pv runs");
    drop(child.stdout.take());
    let status = child.wait().expect("pv ends");
    assert_eq!(status.code(), Some(2));
}

/// Apache Jena names `v1+2 (a)/t.ttl` so; one name for a file, whoever reads it.
#[test]
fn a_file_name_is_encoded_as_jena_encodes_it() {
    let dir = dir_with(&[("a!$&'()*+,;=@~:_-é.ttl", "<> <x:p> <#f> .")]);
    let out = pv(dir.path(), &["a!$&'()*+,;=@~:_-é.ttl"]);
    assert_eq!(out.status.code(), Some(0), "{}", text(&out.stderr));
    let name = "/a%21%24%26%27%28%29%2A%2B%2C%3B%3D%40~:_-é.ttl#f> <file://";
    assert!(text(&out.stdout).contains(name), "{}", text(&out.stdout));
    let double = format!("/{}", dir.path().join("a!$&'()*+,;=@~:_-é.ttl").display());
    let again = pv(dir.path(), &[&double]);
    assert!(text(&again.stdout).starts_with("<file:///"), "{double}");
    assert!(!text(&again.stdout).contains("file:////"), "{double}");
}

#[cfg(unix)]
#[test]
fn the_file_that_is_read_is_the_file_that_is_named() {
    let dir = dir_with(&[("f.ttl", "<x:s> <x:p> 1 .")]);
    let real = dir.path().join("real/sub");
    std::fs::create_dir_all(&real).expect("folders");
    std::fs::write(dir.path().join("real/f.ttl"), "<x:s> <x:p> 2 .").expect("written");
    std::os::unix::fs::symlink(&real, dir.path().join("link")).expect("link");
    let out = pv(dir.path(), &["link/../f.ttl"]);
    assert_eq!(out.stdout, pv(dir.path(), &["f.ttl"]).stdout);
    assert!(text(&out.stdout).contains("\"1\""), "{}", text(&out.stdout));
}

#[test]
fn a_file_name_that_is_no_iri_is_refused() {
    for name in ["a\u{1}.ttl", "a\u{e000}.ttl", "a\u{2028}.ttl"] {
        let dir = dir_with(&[(name, "<x:s> <x:p> <x:o> .")]);
        let out = pv(dir.path(), &[name]);
        assert_eq!(out.status.code(), Some(1), "{name:?}");
        assert!(out.stdout.is_empty(), "{name:?}");
    }
}

#[test]
fn only_a_ttl_file_is_read_as_turtle() {
    let dir = dir_with(&[("a.nt", "<x:s> <x:p> 1 ."), ("a", "<x:s> <x:p> 1 .")]);
    for name in ["a.nt", "a"] {
        let out = pv(dir.path(), &[name]);
        assert_eq!(out.status.code(), Some(1), "{name}");
        assert!(text(&out.stderr).contains("not a .ttl file"), "{name}");
    }
}
