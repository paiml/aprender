//! aprender#8039 — `pv shacl validate`, driven through the BUILT binary. Exit 0 conforms, 1 does not, 2 an input
//! that could not be read, 3 nothing was judged. Only 0 is a pass.

use std::process::{Command, Stdio};

const SHAPES: &str = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/> .\n\
ex:S a sh:NodeShape ; sh:targetClass ex:Page ;\n  sh:property [ sh:path ex:title ; sh:minCount 1 ; sh:message \"a\\ttitle\" ] .\n";

const PAGE: &str = "<http://example.org/p> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Page> .\n";
const TITLE: &str = "<http://example.org/p> <http://example.org/title> \"Home\" .\n";

/// Run `pv shacl validate` in a scratch directory holding `files`.
fn run(files: &[(&str, &str)], args: &[&str]) -> (i32, String, String) {
    let dir = tempfile::tempdir().expect("scratch dir");
    for (name, text) in files {
        std::fs::write(dir.path().join(name), text).expect("input is written");
    }
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir.path())
        .args(["shacl", "validate"])
        .args(args)
        .output()
        .expect("pv runs");
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (
        out.status.code().unwrap_or(-1),
        text(&out.stdout),
        text(&out.stderr),
    )
}

const ONE: &[&str] = &["--shapes", "s.ttl", "--data", "d.nt"];

#[test]
fn a_conforming_graph_exits_0_and_prints_nothing() {
    let data = format!("{PAGE}{TITLE}");
    let got = run(&[("s.ttl", SHAPES), ("d.nt", &data)], ONE);
    assert_eq!(got, (0, String::new(), String::new()));
}

#[test]
fn a_violation_exits_1_with_one_line_per_result() {
    let (code, out, _) = run(&[("s.ttl", SHAPES), ("d.nt", PAGE)], ONE);
    assert_eq!(code, 1);
    assert_eq!(
        out,
        "Violation\thttp://example.org/p\thttp://example.org/title\tminCount\ta\\ttitle\thttp://example.org/S\n"
    );
}

#[test]
fn a_warning_is_not_conformance() {
    let shapes = SHAPES.replace("sh:minCount 1", "sh:minCount 1 ; sh:severity sh:Warning");
    let (code, out, _) = run(&[("s.ttl", &shapes), ("d.nt", PAGE)], ONE);
    assert_eq!((code, out.starts_with("Warning\t")), (1, true), "{out}");
}

#[test]
fn several_files_are_one_graph_and_keep_their_blank_nodes_apart() {
    let shapes =
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/> .\n\
ex:S sh:targetSubjectsOf ex:p ; sh:property [ sh:path ex:p ; sh:maxCount 1 ] .\n";
    let data = "@prefix ex: <http://example.org/> .\n_:a ex:p 1 .\n";
    let more = "_:a <http://example.org/p> \"2\" .\n";
    let got = run(
        &[("s.ttl", shapes), ("d.ttl", data), ("e.nt", more)],
        &["--shapes", "s.ttl", "--data", "d.ttl", "--data", "e.nt"],
    );
    assert_eq!(got.0, 0, "{got:?}");
    let target = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n\
<http://example.org/S> sh:property [ sh:path <http://example.org/title> ; sh:minCount 1 ] .\n";
    let split = SHAPES.replace(
        "sh:property [ sh:path ex:title ; sh:minCount 1 ; sh:message \"a\\ttitle\" ] .",
        "a sh:NodeShape .",
    );
    let (code, out, err) = run(
        &[("s.ttl", &split), ("t.ttl", target), ("d.nt", PAGE)],
        &["--shapes", "s.ttl", "--shapes", "t.ttl", "--data", "d.nt"],
    );
    assert_eq!(code, 1, "{out}{err}");
}

#[test]
fn what_can_not_be_read_or_parsed_exits_2_and_names_the_place() {
    let data = format!("{PAGE}{TITLE}");
    for (files, args, want) in [
        (vec![("s.ttl", SHAPES)], ONE, "d.nt"),
        (vec![("d.nt", data.as_str())], ONE, "s.ttl"),
        (
            vec![
                ("s.ttl", SHAPES),
                ("d.nt", "<http://example.org/p> <x> .\n"),
            ],
            ONE,
            "d.nt:1:",
        ),
        (
            vec![("s.ttl", "@prefix sh: <x> \n"), ("d.nt", data.as_str())],
            ONE,
            "s.ttl:",
        ),
        (
            vec![("s.ttl", SHAPES), ("d.json", "{}")],
            &["--shapes", "s.ttl", "--data", "d.json"][..],
            "neither",
        ),
    ] {
        let (code, out, err) = run(&files, args);
        assert_eq!((code, out.as_str()), (2, ""), "{err}");
        assert!(err.contains(want), "{want}: {err}");
    }
    // a usage error is not a verdict either
    assert_eq!(run(&[], &["--shapes", "s.ttl"]).0, 2);
}

#[test]
fn nothing_judged_exits_3() {
    let data = format!("{PAGE}{TITLE}");
    for (shapes, data, want) in [
        (SHAPES.to_string(), "", "no shape has a focus node"),
        (SHAPES.to_string(), TITLE, "no shape has a focus node"),
        (
            SHAPES.replace("sh:minCount 1", "sh:languageIn ()"),
            data.as_str(),
            "sh:languageIn",
        ),
        (
            SHAPES.replace("sh:targetClass ex:Page ;", ""),
            data.as_str(),
            "no shape with a target",
        ),
    ] {
        let (code, out, err) = run(&[("s.ttl", &shapes), ("d.nt", data)], ONE);
        assert_eq!((code, out.as_str()), (3, ""), "{err}");
        assert!(err.contains(want), "{want}: {err}");
    }
}

#[test]
fn a_report_that_can_not_be_written_is_not_a_verdict() {
    let Ok(full) = std::fs::OpenOptions::new().write(true).open("/dev/full") else {
        return; // no such device here
    };
    let dir = tempfile::tempdir().expect("scratch dir");
    for (name, text) in [("s.ttl", SHAPES), ("d.nt", PAGE)] {
        std::fs::write(dir.path().join(name), text).expect("input is written");
    }
    let status = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir.path())
        .args(["shacl", "validate"])
        .args(ONE)
        .stdin(Stdio::null())
        .stdout(full)
        .stderr(Stdio::null())
        .status()
        .expect("pv runs");
    assert_eq!(status.code(), Some(2));
}

/// A relative IRI resolves against the path as given. Resolving a link to its target would move the class a
/// shape targets, the shape would judge nothing, and the run would pass.
#[cfg(unix)]
#[test]
fn a_linked_shapes_file_resolves_against_the_link() {
    let dir = tempfile::tempdir().expect("scratch dir");
    std::fs::create_dir(dir.path().join("real")).expect("folder");
    let shapes = SHAPES.replace("sh:targetClass ex:Page", "sh:targetClass <Page>, ex:Other");
    std::fs::write(dir.path().join("real/s.ttl"), shapes).expect("input is written");
    let data =
        "<x> a <Page> .\n<y> a <http://example.org/Other> ; <http://example.org/title> 1 .\n";
    std::fs::write(dir.path().join("d.ttl"), data).expect("input is written");
    std::os::unix::fs::symlink("real/s.ttl", dir.path().join("s.ttl")).expect("link");
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir.path())
        .args(["shacl", "validate", "--shapes", "s.ttl", "--data", "d.ttl"])
        .stdin(Stdio::null())
        .output()
        .expect("pv runs");
    assert_eq!(out.status.code(), Some(1), "{out:?}");
}
