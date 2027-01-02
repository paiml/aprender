//! aprender#8039 — `pv shacl validate`, driven through the BUILT binary. Exit 0 conforms, 1 does not, 2 an input
//! that could not be read, 3 nothing was judged. Only 0 is a pass.

use std::process::{Command, Stdio};

const SHAPES: &str = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/> .\n\
ex:S a sh:NodeShape ; sh:targetClass ex:Page ;\n  sh:property [ sh:path ex:title ; sh:minCount 1 ; sh:message \"a\\ttitle\" ] .\n";

const PAGE: &str = "<http://example.org/p> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Page> .\n";
const TITLE: &str = "<http://example.org/p> <http://example.org/title> \"Home\" .\n";
const XSD: &str = "http://www.w3.org/2001/XMLSchema#";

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

/// Apache Jena reads only the last of several files, without a word.
#[test]
fn a_second_file_is_refused() {
    let data = format!("{PAGE}{TITLE}");
    let files = [("s.ttl", SHAPES), ("d.nt", data.as_str())];
    for more in [["--shapes", "s.ttl"], ["--data", "d.nt"]] {
        let (code, out, err) = run(&files, &[ONE, &more].concat());
        assert_eq!((code, out.as_str()), (2, ""), "{err}");
    }
}

#[test]
fn blank_nodes_of_the_two_files_stay_apart() {
    let shapes = format!("{SHAPES}_:b ex:title 1 .\n");
    let data = "_:b a <http://example.org/Page> .\n";
    let args = ["--shapes", "s.ttl", "--data", "d.ttl"];
    assert_eq!(run(&[("s.ttl", &shapes), ("d.ttl", data)], &args).0, 1);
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

/// The exit codes of `pv rdf nq FILE`, and of `pv shacl validate` with FILE as data and with FILE as shapes.
fn both_commands(dir: &std::path::Path, file: &str) -> [Option<i32>; 3] {
    [
        vec!["rdf", "nq", file],
        vec!["shacl", "validate", "--shapes", "s.ttl", "--data", file],
        vec!["shacl", "validate", "--shapes", file, "--data", "d.nt"],
    ]
    .map(|args| {
        let pv = Command::new(env!("CARGO_BIN_EXE_pv"))
            .current_dir(dir)
            .args(args)
            .output()
            .expect("pv runs");
        assert!(pv.stdout.is_empty() || pv.status.success(), "{file}");
        pv.status.code()
    })
}

/// A folder with shapes and data that conform.
fn conforming() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("scratch dir");
    std::fs::write(dir.path().join("s.ttl"), SHAPES).expect("shapes");
    std::fs::write(dir.path().join("d.nt"), format!("{PAGE}{TITLE}")).expect("data");
    dir
}

/// One text that is good as shapes and as data that conform, and then `more`.
fn both_and(more: &str) -> String {
    format!("{SHAPES}{PAGE}{TITLE}{more}\n")
}

/// Both commands have one reader: the same planted text is refused by both, whatever it is planted as.
#[test]
fn a_text_that_is_refused_is_refused_by_both_commands() {
    let dir = conforming();
    let bad = [
        "<x:s> <x:p> \"abc\"^^<http://w3id.org/awslabs/neptune/SPARQL-CDTs/List> .",
        "<x:s> <x:p> \"a\"^^<x:dt> .",
        "<x:s> <x:p> \"2026\"^^<http://www.w3.org/2001/XMLSchema#gYear> .",
        "@base <news:> .",
        "@base <http://e/%zz> .",
        "@prefix e: <http:x> .",
        "<x:s> <x:p> <http://[zz]/> .",
        "<x:s> <x:p> <mailto://h> .",
        "<x:s> <x:p> <x:a/../b> .",
        "<x:s> <x:p> <File:///a> .",
        "<x:s> <x:p> \"\u{ffff}\" .",
        "<x:s> <x:p\u{fffd} .",
        "<x:s> a.5 .",
        "<x:s> <x:p> <x:o>",
    ];
    for text in bad {
        for mark in ["", "\u{feff}"] {
            let text = format!("{mark}{}", both_and(text));
            std::fs::write(dir.path().join("x.ttl"), &text).expect("written");
            let codes = both_commands(dir.path(), "x.ttl");
            assert_eq!(codes, [Some(1), Some(2), Some(2)], "{text}");
        }
    }
    let good = both_and("<x:s> <x:p> <o>, 1, true, \"a\" .");
    std::fs::write(dir.path().join("x.ttl"), good).expect("written");
    assert_eq!(both_commands(dir.path(), "x.ttl"), [Some(0); 3]);
    // the one difference: `sh:datatype` judges a text that is not valid for its datatype
    let number = format!("<x:s> <x:p> \"a\"^^<{XSD}integer> .");
    std::fs::write(dir.path().join("x.ttl"), both_and(&number)).expect("written");
    let codes = both_commands(dir.path(), "x.ttl");
    assert_eq!(codes[..2], [Some(1), Some(0)]);
}

#[cfg(unix)]
#[test]
fn a_path_that_is_refused_is_refused_by_both_commands() {
    let dir = conforming();
    let at = |name: &str| dir.path().join(name);
    std::fs::create_dir_all(at("other/deep")).expect("folders");
    std::os::unix::fs::symlink("other/deep", at("link")).expect("link");
    let bad = [
        "b:c.ttl",
        "x#.ttl",
        "x%41.ttl",
        "x\u{1}.ttl",
        "x\u{e000}.ttl",
        "x",
        "x.TTL",
    ];
    for name in bad.into_iter().chain(["x.ttl", "other/x.ttl"]) {
        std::fs::write(at(name), both_and("<x:s> <x:p> <o> .")).expect("written");
    }
    for path in bad
        .into_iter()
        .chain(["x.ttl/", "link/../x.ttl", "nosuch/../x.ttl", "nosuch.ttl"])
    {
        let codes = both_commands(dir.path(), path);
        assert_eq!(codes, [Some(1), Some(2), Some(2)], "{path:?}");
    }
    for path in ["x.ttl", "./b:c.ttl", "other/../x.ttl", "other/x.ttl"] {
        assert_eq!(both_commands(dir.path(), path), [Some(0); 3], "{path}");
    }
}

#[test]
fn a_file_of_n_triples_is_not_read_as_turtle() {
    for text in [
        "@prefix e: <http://e/> .\n",
        "<x:s> a <x:T> .\n",
        "<x:s> <x:p> <x:o> ; <x:q> <x:o> .\n",
        "<x:s> <x:p> <x:o> , <x:q> .\n",
        "<x:s> <x:p> [] .\n",
        "<x:s> <x:p> ( ) .\n",
        "<x:s> <x:p> 1 .\n",
        "<x:s> <x:p> \"\"\"x\"\"\" .\n",
        "<x:s> <x:p> 'x' .\n",
        "<x:s> <x:p> <o> .\n",
        "<x:s> <x:p> \"\\r\" .\r\n<x:s> <x:p> true .\n",
    ] {
        for mark in ["", "\u{feff}"] {
            let data = format!("{mark}{PAGE}{TITLE}{text}");
            let (code, out, err) = run(&[("s.ttl", SHAPES), ("d.nt", &data)], ONE);
            assert_eq!((code, out.as_str()), (2, ""), "{text}{err}");
        }
    }
    let fine =
        format!("# a\r\n{PAGE}\r{TITLE}<x:s> <x:p> \"\\\"\" . _:b <x:p> \"\"^^<{XSD}string> . # b");
    assert_eq!(run(&[("s.ttl", SHAPES), ("d.nt", &fine)], ONE).0, 0);
}

/// Apache Jena counts a character outside the BMP as two, and lets `$` match before one final line end. Reading
/// either differently would pass what it fails: at the top level for the length, under `sh:not` for the pattern.
#[test]
fn lengths_and_line_ends_are_read_as_jena_reads_them() {
    let emoji = "\"\\U0001F600\"";
    for (constraint, value, want) in [
        ("sh:property [ sh:path <x:p> ; sh:maxLength 1 ]", emoji, 1),
        ("sh:property [ sh:path <x:p> ; sh:minLength 2 ]", emoji, 0),
        (
            "sh:property [ sh:path <x:p> ; sh:pattern \"^abc$\" ]",
            "\"abc\\n\"",
            0,
        ),
        (
            "sh:property [ sh:path <x:p> ; sh:pattern \"^abc$\" ]",
            "\"abc\\r\\n\"",
            0,
        ),
        (
            "sh:property [ sh:path <x:p> ; sh:pattern \"^abc$\" ]",
            "\"abc\\n\\n\"",
            1,
        ),
        (
            "sh:not [ sh:property [ sh:path <x:p> ; sh:pattern \"^abc$\" ] ]",
            "\"abc\\n\"",
            1,
        ),
    ] {
        let shapes = format!(
            "@prefix sh: <http://www.w3.org/ns/shacl#> .\n<x:S> sh:targetSubjectsOf <x:p> ; {constraint} .\n"
        );
        let data = format!("<x:a> <x:p> {value} .\n");
        let got = run(
            &[("s.ttl", &shapes), ("d.ttl", &data)],
            &["--shapes", "s.ttl", "--data", "d.ttl"],
        );
        assert_eq!(got.0, want, "{constraint} {value}: {got:?}");
    }
}

/// One shape on the subjects of `<x:p>` with `constraint`, and `<x:a> <x:p> value`: the exit code and both streams.
fn verdict(constraint: &str, data: &str) -> (i32, String, String) {
    let prefixes = "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n\
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n";
    let shapes = format!("{prefixes}<x:S> sh:targetSubjectsOf <x:p> ; {constraint} .\n");
    let data = format!("{prefixes}<x:a> {data} .\n");
    run(
        &[("s.ttl", &shapes), ("d.ttl", &data)],
        &["--shapes", "s.ttl", "--data", "d.ttl"],
    )
}

/// An unordered pair is a result, which `sh:not` turns into a pass, and Jena orders more than this engine does
/// (`xsd:time`), and dates with and without a zone by another rule. Such a pair gives no verdict.
#[test]
fn a_pair_that_jena_may_order_otherwise_exits_2() {
    let less = "sh:property [ sh:path <x:p> ; sh:lessThan <x:q> ]";
    let not = format!("sh:not [ {less} ]");
    let at = |p: &str, q: &str, t: &str| format!("<x:p> \"{p}\"^^xsd:{t} ; <x:q> \"{q}\"^^xsd:{t}");
    for (constraint, data, why) in [
        (
            not.as_str(),
            at("09:00:00", "17:00:00", "time"),
            "is not supported",
        ),
        (less, at("09:00:00", "17:00:00", "time"), "is not supported"),
        (
            not.as_str(),
            at("2026-01-01Z", "2026-01-02", "date"),
            "is not judged",
        ),
        (
            less,
            at("2026-01-01Z", "2026-01-02", "date"),
            "is not judged",
        ),
    ] {
        let (code, out, err) = verdict(constraint, &data);
        assert_eq!((code, out.as_str()), (2, ""), "{data}: {err}");
        assert!(err.contains(why), "{err}");
    }
    let both = at("2026-01-01Z", "2026-01-02Z", "date");
    assert_eq!(verdict(less, &both).0, 0);
}

/// What Apache Jena fails must not pass, and what both know to be wrong is refused.
#[test]
fn terms_and_numbers_are_read_so_that_nothing_jena_fails_passes() {
    let on = |c: &str| format!("sh:property [ sh:path <x:p> ; {c} ]");
    let one = "\"1\"^^xsd:boolean";
    let float = |v: &str| format!("<x:p> \"{v}\"^^xsd:float");
    for (constraint, data, want) in [
        // only the term `true` deactivates
        (
            on(&format!("sh:minCount 2 ; sh:deactivated {one}")),
            "<x:p> 1".to_string(),
            1,
        ),
        (
            format!("sh:node <x:N> . <x:N> sh:deactivated {one} ; sh:property [ sh:path <x:q> ; sh:minCount 1 ]"),
            "<x:p> 1".to_string(),
            1,
        ),
        (
            on("sh:minCount 2 ; sh:deactivated true"),
            "<x:p> 1".to_string(),
            0,
        ),
        // a float is what a float holds
        (on("sh:maxExclusive 1.0"), float("0.99999999"), 1),
        (on("sh:minExclusive 1.0"), float("1.00000001"), 1),
        (
            on("sh:lessThan <x:q>"),
            format!("{} ; <x:q> \"1.0\"^^xsd:float", float("0.99999999")),
            1,
        ),
        (on("sh:maxInclusive 16777216"), float("16777217"), 0),
        // strings are ordered by UTF-16 unit
        (
            on("sh:lessThan <x:q>"),
            "<x:p> \"\\uFFFD\" ; <x:q> \"\\U00010000\"".to_string(),
            1,
        ),
        // the empty list is no path
        (on("sh:maxCount 0") .replace("sh:path <x:p>", "sh:path ()"), "<x:p> 1".to_string(), 3),
        (
            on("sh:maxCount 0").replace("sh:path <x:p>", "sh:path ( <x:p> () )"),
            "<x:p> 1".to_string(),
            3,
        ),
        // Java folds case in ASCII only, and Java does not read a count with a space in it
        (
            on("sh:pattern \"^\\\\w+$\" ; sh:flags \"i\""),
            "<x:p> \"\\u017F\"".to_string(),
            3,
        ),
        (on("sh:pattern \"^a{ 2 }$\""), "<x:p> \"aa\"".to_string(), 3),
    ] {
        let got = verdict(&constraint, &data);
        assert_eq!(got.0, want, "{constraint} {data}: {got:?}");
    }
}

#[test]
fn a_literal_that_is_not_judged_is_no_verdict() {
    let not = |c: &str| format!("sh:not [ sh:property [ sh:path <x:p> ; {c} ] ]");
    for (constraint, value) in [
        (not("sh:datatype xsd:integer"), "\" 5\"^^xsd:integer"),
        (not("sh:datatype xsd:boolean"), "\"true\\n\"^^xsd:boolean"),
        (not("sh:maxInclusive 9"), "\"\\u00A05\"^^xsd:integer"),
        (not("sh:minInclusive 1"), "\"NaN\"^^xsd:double"),
        (not("sh:minInclusive 0"), "\"-0.0\"^^xsd:double"),
        (not("sh:minInclusive 0"), "\"-1e-50\"^^xsd:float"),
    ] {
        let (code, out, err) = verdict(&constraint, &format!("<x:p> {value}"));
        assert_eq!((code, out.as_str()), (2, ""), "{value}: {err}");
        assert!(err.contains("is not judged"), "{err}");
    }
    let bound = "sh:property [ sh:path <x:p> ; sh:maxInclusive \"NaN\"^^xsd:double ]";
    assert_eq!(verdict(bound, "<x:p> 1").0, 3);
    // a string keeps its spaces, and a plain zero is a zero
    let kept = "sh:property [ sh:path <x:p> ; sh:minCount 1 ]";
    assert_eq!(verdict(kept, "<x:p> \" 5 \", 0.0e0, -0.0, -0").0, 0);
}

#[test]
fn help_exits_0() {
    assert_eq!(run(&[], &["--help"]).0, 0);
}

// ── PVSHACL-002 Phase 0 PR-2: consolidated `pv shacl` subcommands ───────────

const PR2_WARN_SHAPES: &str = "\
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:WarnShape a sh:NodeShape ;
  sh:targetClass ex:Item ;
  sh:property [
    sh:path ex:label ;
    sh:minCount 1 ;
    sh:severity sh:Warning ;
    sh:message \"label recommended\"
  ] .
";

const PR2_ITEM_NO_LABEL: &str =
    "<http://example.org/i1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Item> .\n";
const PR2_UNRELATED_DATA: &str =
    "<http://example.org/o1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Other> .\n";

fn run_pv_in(dir: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_pv"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("pv runs");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn shacl_validate_w3c_vs_consumer_policies() {
    let dir = tempfile::tempdir().expect("test");
    std::fs::write(dir.path().join("s.ttl"), PR2_WARN_SHAPES).expect("test");
    std::fs::write(dir.path().join("item.nt"), PR2_ITEM_NO_LABEL).expect("test");
    std::fs::write(dir.path().join("other.nt"), PR2_UNRELATED_DATA).expect("test");

    // Pure W3C mode: warning-only conforms (exit 0) and 0-focus-nodes conforms (exit 0).
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "item.nt", "--w3c", "--format",
            "json",
        ],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let json: serde_json::Value = serde_json::from_str(&out).expect("valid JSON report");
    assert_eq!(json["conforms"], true);
    assert_eq!(json["results"].as_array().expect("test").len(), 1);

    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "other.nt", "--w3c",
        ],
    );
    assert_eq!(
        code, 0,
        "0 focus nodes conforms in --w3c mode; stderr={err}\nstdout={out}"
    );

    // Consumer policy --require-focus: 0 focus nodes fails closed with exit 3.
    let (code, _, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "s.ttl",
            "--data",
            "other.nt",
            "--require-focus",
        ],
    );
    assert_eq!(
        code, 3,
        "expected exit 3 on --require-focus with 0 focus nodes; stderr={err}"
    );

    // Consumer policy --strict-severity --format json: warning-only exits 1, conforms == false, exit_code == 1.
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "s.ttl",
            "--data",
            "item.nt",
            "--strict-severity",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 1,
        "expected exit 1 on --strict-severity with warning; stderr={err}\nstdout={out}"
    );
    let strict_json: serde_json::Value = serde_json::from_str(&out).expect("strict JSON");
    assert_eq!(strict_json["conforms"], false);
    assert_eq!(strict_json["exit_code"], 1);

    // Consumer policy --strict-severity --format text agrees with JSON (non-conforming, exit 1).
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "s.ttl",
            "--data",
            "item.nt",
            "--strict-severity",
            "--format",
            "text",
        ],
    );
    assert_eq!(
        code, 1,
        "expected exit 1 on --strict-severity text; stderr={err}\nstdout={out}"
    );
    assert!(out.contains("non-conforming"), "{out}");

    // Passing --format json WITHOUT --w3c on 0 focus nodes must fail closed with exit 3.
    let (code, _, err) = run_pv_in(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "other.nt", "--format", "json",
        ],
    );
    assert_eq!(
        code, 3,
        "expected exit 3 on --format json without --w3c when 0 focus nodes; stderr={err}"
    );
}

#[test]
fn shacl_check_explain_stats_aliases_work() {
    let dir = tempfile::tempdir().expect("test");
    std::fs::write(dir.path().join("s.ttl"), PR2_WARN_SHAPES).expect("test");
    std::fs::write(dir.path().join("item.nt"), PR2_ITEM_NO_LABEL).expect("test");

    let (code, out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "s.ttl"]);
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");

    let (code, out, err) = run_pv_in(
        dir.path(),
        &["shacl", "explain", "--shapes", "s.ttl", "item.nt"],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    assert!(out.contains("WarnShape"), "{out}");

    let (code, out, err) = run_pv_in(
        dir.path(),
        &["shacl", "stats", "--shapes", "s.ttl", "item.nt"],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let stats: serde_json::Value = serde_json::from_str(&out).expect("stats JSON");
    assert_eq!(stats["conforms"], true);
}

#[test]
fn shacl_convert_yaml_to_lossless_turtle_and_fail_closed() {
    let dir = tempfile::tempdir().expect("test");
    let yaml = "\
shape:
  targetClass: ont:Contract
  closed: true
  allowEmpty: 'empty by design'
  properties:
    - {path: ont:id, minCount: 1, maxCount: 1}
";
    std::fs::write(dir.path().join("c.yaml"), yaml).expect("test");
    std::fs::write(
        dir.path().join("empty.yaml"),
        "metadata:\n  version: '1.0.0'\n",
    )
    .expect("test");

    // Convert to file and verify lossless #4837 rdf:type + ont:allowEmpty + valid SHACL check.
    let (code, _, err) = run_pv_in(
        dir.path(),
        &["shacl", "convert", "c.yaml", "--out", "c.ttl"],
    );
    assert_eq!(code, 0, "stderr={err}");
    let ttl = std::fs::read_to_string(dir.path().join("c.ttl")).expect("test");
    assert!(ttl.contains("sh:closed true ;"), "{ttl}");
    assert!(
        ttl.contains("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
        "{ttl}"
    );
    assert!(
        ttl.contains("ont:allowEmpty \"empty by design\" ;"),
        "{ttl}"
    );

    let (chk_code, _, chk_err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "c.ttl"]);
    assert_eq!(
        chk_code, 0,
        "converted Turtle must pass pv shacl check: {chk_err}"
    );

    // Fail-closed: YAML with zero shapes exits 3.
    let (code, _, err) = run_pv_in(dir.path(), &["shacl", "convert", "empty.yaml"]);
    assert_eq!(code, 3, "expected exit 3 on zero shapes; stderr={err}");

    // Fail-closed: missing file exits 2.
    let (code, _, err) = run_pv_in(dir.path(), &["shacl", "convert", "does-not-exist.yaml"]);
    assert_eq!(code, 2, "expected exit 2 on missing file; stderr={err}");

    // Sibling ontology.yaml entity_type_target_class resolution works on contract YAMLs.
    std::fs::write(
        dir.path().join("ontology.yaml"),
        "entity_type_target_class:\n  pv-contract: ont:Contract\n",
    )
    .expect("write ontology.yaml");
    std::fs::write(
        dir.path().join("contract.yaml"),
        "entity: {type: pv-contract}\nshape:\n  properties:\n    - {path: ont:id, minCount: 1}\n",
    )
    .expect("write contract.yaml");
    let (code, out, err) = run_pv_in(dir.path(), &["shacl", "convert", "contract.yaml"]);
    assert_eq!(code, 0, "stderr={err}");
    assert!(
        out.contains("sh:targetClass <https://ont.paiml.dev/v1alpha1/Contract> ;"),
        "{out}"
    );

    // Fail-closed: unsupported SHACL construct in YAML exits 3 (Refused).
    std::fs::write(
        dir.path().join("unsup.yaml"),
        "shape:\n  targetClass: ont:Contract\n  sparql: 'SELECT $this WHERE {}'\n",
    )
    .expect("write unsup.yaml");
    let (code, _, err) = run_pv_in(dir.path(), &["shacl", "convert", "unsup.yaml"]);
    assert_eq!(
        code, 3,
        "expected exit 3 on unsupported YAML construct; stderr={err}"
    );

    // Fail-closed: unknown sh:* predicate in RDF shapes exits 3 (Refused) in --format json mode.
    std::fs::write(
        dir.path().join("unknown_sh.ttl"),
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/> .\nex:S a sh:NodeShape ; sh:targetClass ex:Item ; sh:unknownFuturePred true .\n",
    )
    .expect("write unknown_sh.ttl");
    std::fs::write(dir.path().join("item.nt"), PR2_ITEM_NO_LABEL).expect("write item.nt");
    let (code, _, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "unknown_sh.ttl",
            "--data",
            "item.nt",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 3,
        "expected exit 3 on unknown sh:* predicate; stderr={err}"
    );
}

// ── PVSHACL-002 Phase 1 PR-1: `pv shacl check` Meta-SHACL (`shacl-shacl`) ────

#[test]
fn shacl_check_enforces_meta_shacl_and_preserves_refused_dominance() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Valid shapes graph passes both DX-3 and Meta-SHACL.
    std::fs::write(dir.path().join("ok.ttl"), PR2_WARN_SHAPES).expect("write ok.ttl");
    let (code, out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "ok.ttl"]);
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    assert!(out.contains("meta-shacl OK"), "stdout={out}");

    // 2. Planted Meta-SHACL defect: sh:PropertyShape missing sh:path -> exit 2 (Malformed).
    std::fs::write(
        dir.path().join("bad_meta.ttl"),
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/> .\nex:P a sh:PropertyShape ; sh:minCount 1 .\n",
    )
    .expect("write bad_meta.ttl");
    let (code, _, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "bad_meta.ttl"]);
    assert_eq!(
        code, 2,
        "expected exit 2 on meta-shacl violation; stderr={err}"
    );
    assert!(
        err.contains("meta-shacl") || err.contains("sh:path"),
        "expected meta-shacl diagnostic in stderr={err}"
    );

    // 3. Refused(3) dominance: forbidden SPARQL (SERVICE) MUST exit 3 even when a malformed regex
    //    defect (exit 2) is also present in the same shapes file.
    std::fs::write(
        dir.path().join("refused_wins.ttl"),
        "@prefix sh: <http://www.w3.org/ns/shacl#> .\n@prefix ex: <http://example.org/> .\nex:S a sh:NodeShape ;\n  sh:targetClass ex:Item ;\n  sh:property [ sh:path ex:p ; sh:pattern \"[\" ] ;\n  sh:sparql [ sh:select \"SELECT $this WHERE { SERVICE <http://example.org/ep> { $this ?p ?o } }\" ] .\n",
    )
    .expect("write refused_wins.ttl");
    let (code, _, err) = run_pv_in(
        dir.path(),
        &["shacl", "check", "--shapes", "refused_wins.ttl"],
    );
    assert_eq!(
        code, 3,
        "Refused(3) must dominate Malformed(2) regex/meta-shacl defects; stderr={err}"
    );
}

// ── PVSHACL-002 Phase 1 PR-2: `--format sarif` & `pv shacl stats` constraint_counters ──

#[test]
fn shacl_validate_sarif_and_stats_constraint_counters() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shapes = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:ItemShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:property [
        sh:path ex:label ;
        sh:minCount 1 ;
        sh:datatype xsd:string ;
    ] .
"#;
    let ok_data = "<http://example.org/i1> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Item> .\n<http://example.org/i1> <http://example.org/label> \"ok\" .\n";
    let bad_data = "<http://example.org/i2> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Item> .\n";
    std::fs::write(dir.path().join("s.ttl"), shapes).expect("write s.ttl");
    std::fs::write(dir.path().join("ok.nt"), ok_data).expect("write ok.nt");
    std::fs::write(dir.path().join("bad.nt"), bad_data).expect("write bad.nt");

    // 1. Conforming SARIF -> exit 0, version 2.1.0, empty results.
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "ok.nt", "--format", "sarif",
        ],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let doc: serde_json::Value = serde_json::from_str(&out).expect("valid sarif json");
    assert_eq!(doc["version"], "2.1.0");
    assert_eq!(doc["runs"][0]["tool"]["driver"]["name"], "pv");
    assert!(doc["runs"][0]["results"]
        .as_array()
        .is_some_and(Vec::is_empty));

    // 2. Violating SARIF -> exit 1, level == "error".
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl", "validate", "--shapes", "s.ttl", "--data", "bad.nt", "--format", "sarif",
        ],
    );
    assert_eq!(code, 1, "stderr={err}\nstdout={out}");
    let doc: serde_json::Value = serde_json::from_str(&out).expect("valid sarif json");
    assert_eq!(doc["version"], "2.1.0");
    let results = doc["runs"][0]["results"].as_array().expect("results array");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["level"], "error");

    // 3. `pv shacl stats` JSON carries `constraint_counters`.
    let (code, out, err) = run_pv_in(
        dir.path(),
        &["shacl", "stats", "--shapes", "s.ttl", "ok.nt"],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let stats_doc: serde_json::Value = serde_json::from_str(&out).expect("valid stats json");
    let counters = stats_doc["constraint_counters"]
        .as_array()
        .expect("constraint_counters array");
    assert!(
        counters.iter().any(|c| {
            c["component"] == "sh:MinCountConstraintComponent"
                && c["evaluated"].as_u64() == Some(1)
                && c["value_nodes"].as_u64() == Some(1)
        }),
        "expected MinCount counter in {out}"
    );
}

// ── PVSHACL-002 Phase 2 PR-1: unified `pv extract` native `shapes/*.ttl` merger ──

#[test]
fn extract_merges_native_ttl_shapes_checks_drift_and_refuses_collisions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let contracts = dir.path().join("contracts");
    let shapes_dir = contracts.join("shapes");
    std::fs::create_dir_all(&shapes_dir).expect("mkdir contracts/shapes");

    let contract_yaml = r#"
metadata:
  version: "1.0.0"
  description: "cli extract merger test"
  kind: schema
shape:
  targetClass: Contract
  properties:
    - path: id
      minCount: 1
"#;
    std::fs::write(contracts.join("cli-base-v1.yaml"), contract_yaml).expect("write yaml");

    let native_ttl = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ont: <https://ont.paiml.dev/v1alpha1/> .

<https://ont.paiml.dev/v1alpha1/shape/cli-native-extra> a sh:NodeShape ;
    sh:targetClass ont:Contract ;
    sh:property [
        sh:path <https://ont.paiml.dev/v1alpha1/version> ;
        sh:minCount 1 ;
    ] .
"#;
    std::fs::write(shapes_dir.join("01-extra.ttl"), native_ttl).expect("write native ttl");

    // 1. `pv extract contracts` merges YAML + native .ttl into canonical shapes.ttl.
    let (code, out, err) = run_pv_in(dir.path(), &["extract", "contracts"]);
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let report: serde_json::Value = serde_json::from_str(&out).expect("extract json");
    assert_eq!(
        report["shapes_n"], 2,
        "expected 1 YAML + 1 native shape: {out}"
    );
    let merged_ttl =
        std::fs::read_to_string(contracts.join("shapes.ttl")).expect("read shapes.ttl");
    assert!(
        merged_ttl.contains("cli-native-extra") && merged_ttl.contains("cli-base-v1"),
        "merged shapes.ttl must include both YAML and native shapes"
    );

    // 2. `pv extract --check contracts` exits 0 on fresh extraction.
    let (code, out, err) = run_pv_in(dir.path(), &["extract", "--check", "contracts"]);
    assert_eq!(
        code, 0,
        "fresh --check must pass: stderr={err}\nstdout={out}"
    );

    // 3. Mutating shapes.ttl causes `pv extract --check` to exit 1.
    std::fs::write(contracts.join("shapes.ttl"), "# drifted\n").expect("drift shapes.ttl");
    let (code, _out, _err) = run_pv_in(dir.path(), &["extract", "--check", "contracts"]);
    assert_eq!(code, 1, "drifted shapes.ttl must fail --check with exit 1");

    // 4. Adding a cross-file IRI collision causes `pv extract` to exit 3 (Refused).
    std::fs::write(shapes_dir.join("02-collision.ttl"), native_ttl).expect("write collision");
    let (code, _out, err) = run_pv_in(dir.path(), &["extract", "contracts"]);
    assert_eq!(
        code, 3,
        "cross-file IRI collision must be refused with exit 3; stderr={err}"
    );
    assert!(err.contains("collision"), "stderr={err}");
}

// ── PVSHACL-002 Phase 3 PR-4: `pv shacl infer`, `pv shacl validate --af-infer`, & `pv shacl check` AF ──

fn sha256_hex_bytes(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[test]
fn shacl_infer_single_pass_vs_fixpoint_and_sha256_receipt() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shapes = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:ReachShape a sh:NodeShape ;
    sh:targetClass ex:Node ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:predicate derived:reach ;
        sh:object [ sh:path ex:edge ] ;
    ] ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:predicate derived:reach ;
        sh:object [ sh:path ( derived:reach derived:reach ) ] ;
    ] .
"#;
    let data = r#"
@prefix ex: <http://example.org/> .
ex:a a ex:Node ; ex:edge ex:b .
ex:b a ex:Node ; ex:edge ex:c .
ex:c a ex:Node ; ex:edge ex:d .
ex:d a ex:Node .
"#;
    std::fs::write(dir.path().join("reach.ttl"), shapes).expect("write reach.ttl");
    std::fs::write(dir.path().join("chain.ttl"), data).expect("write chain.ttl");

    // 0. `pv shacl check` passes and reports AF rules/strata.
    let (code, out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "reach.ttl"]);
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    assert!(out.contains("AF rule(s)"), "expected AF summary in {out}");

    // 1. `--single-pass` derives only 1-hop pairs and writes matching SHA-256 receipt.
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "infer",
            "--shapes",
            "reach.ttl",
            "--data",
            "chain.ttl",
            "--single-pass",
            "--out",
            "sp.nt",
            "--combined-out",
            "sp_combined.nt",
            "--receipt",
            "sp_receipt.json",
        ],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let sp_derived = std::fs::read_to_string(dir.path().join("sp.nt")).expect("read sp.nt");
    let sp_combined =
        std::fs::read_to_string(dir.path().join("sp_combined.nt")).expect("read sp_combined.nt");
    let sp_receipt: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("sp_receipt.json")).expect("read sp_receipt.json"),
    )
    .expect("valid receipt json");
    assert_eq!(sp_receipt["mode"], "single-pass");
    assert_eq!(
        sp_receipt["derived_ntriples_sha256"],
        sha256_hex_bytes(sp_derived.as_bytes())
    );
    assert_eq!(
        sp_receipt["combined_ntriples_sha256"],
        sha256_hex_bytes(sp_combined.as_bytes())
    );
    let sp_count = sp_receipt["derived_triples_count"]
        .as_u64()
        .expect("sp count");
    assert_eq!(
        sp_count, 3,
        "single-pass must derive 3 direct edges: {sp_derived}"
    );
    assert!(
        !sp_derived.contains(
            "<http://example.org/a> <https://paiml.com/ont/derived/reach> <http://example.org/d>"
        ),
        "single-pass must not derive 3-hop edge a->d"
    );

    // 2. `--fixpoint` derives full transitive closure (6 edges: a->b,a->c,a->d,b->c,b->d,c->d).
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "infer",
            "--shapes",
            "reach.ttl",
            "--data",
            "chain.ttl",
            "--fixpoint",
            "--out",
            "fp1.nt",
            "--combined-out",
            "fp1_combined.nt",
            "--receipt",
            "fp1_receipt.json",
        ],
    );
    assert_eq!(code, 0, "stderr={err}");
    let fp1_derived = std::fs::read_to_string(dir.path().join("fp1.nt")).expect("read fp1.nt");
    let fp1_combined =
        std::fs::read_to_string(dir.path().join("fp1_combined.nt")).expect("read fp1_combined.nt");
    let fp1_receipt: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("fp1_receipt.json"))
            .expect("read fp1_receipt.json"),
    )
    .expect("valid receipt json");
    assert_eq!(fp1_receipt["mode"], "fixpoint");
    assert_eq!(fp1_receipt["derived_triples_count"].as_u64(), Some(6));
    assert!(
        fp1_derived.contains(
            "<http://example.org/a> <https://paiml.com/ont/derived/reach> <http://example.org/d>"
        ),
        "fixpoint must derive transitive a->d: {fp1_derived}"
    );
    assert_eq!(
        fp1_receipt["derived_ntriples_sha256"],
        sha256_hex_bytes(fp1_derived.as_bytes())
    );
    assert_eq!(
        fp1_receipt["combined_ntriples_sha256"],
        sha256_hex_bytes(fp1_combined.as_bytes())
    );

    // 3. Running `--fixpoint` a second time (stdout mode) is bit-identical.
    let (code, fp2_stdout, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "infer",
            "--shapes",
            "reach.ttl",
            "--data",
            "chain.ttl",
            "--receipt",
            "fp2_receipt.json",
        ],
    );
    assert_eq!(code, 0, "stderr={err}");
    assert_eq!(
        fp2_stdout, fp1_derived,
        "stdout N-Triples must be bit-identical"
    );
    let fp2_receipt: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("fp2_receipt.json"))
            .expect("read fp2_receipt.json"),
    )
    .expect("valid receipt json");
    assert_eq!(
        fp2_receipt, fp1_receipt,
        "receipt must be bit-identical across runs"
    );
}

#[test]
fn shacl_validate_af_infer_and_expression_constraints() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shapes = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:GateShape a sh:NodeShape ;
    sh:targetClass ex:Artifact ;
    sh:rule [
        a sh:TripleRule ;
        sh:condition [
            sh:property [ sh:path ex:verified ; sh:hasValue true ] ;
        ] ;
        sh:subject sh:this ;
        sh:predicate derived:ready ;
        sh:object true ;
    ] ;
    sh:property [
        sh:path derived:ready ;
        sh:hasValue true ;
    ] ;
    sh:expression [
        sh:exists [ sh:path derived:ready ] ;
    ] .
"#;
    let ok_data = r#"
@prefix ex: <http://example.org/> .
ex:a1 a ex:Artifact ; ex:verified true .
"#;
    let bad_data = r#"
@prefix ex: <http://example.org/> .
ex:a2 a ex:Artifact ; ex:verified false .
"#;
    std::fs::write(dir.path().join("af_val.ttl"), shapes).expect("write af_val.ttl");
    std::fs::write(dir.path().join("ok.ttl"), ok_data).expect("write ok.ttl");
    std::fs::write(dir.path().join("bad.ttl"), bad_data).expect("write bad.ttl");

    // 1. Without `--af-infer`, ok.ttl fails (missing derived:ready) -> exit 1.
    let (code, _out, _err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "af_val.ttl",
            "--data",
            "ok.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 1, "without --af-infer, derived:ready is absent");

    // 2. With `--af-infer`, ok.ttl derives derived:ready true and conforms -> exit 0.
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "af_val.ttl",
            "--data",
            "ok.ttl",
            "--af-infer",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={out}");
    let doc: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(doc["conforms"], true);

    // 3. With `--af-infer --af-single-pass`, ok.ttl also conforms -> exit 0.
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "af_val.ttl",
            "--data",
            "ok.ttl",
            "--af-infer",
            "--af-single-pass",
            "--format",
            "text",
        ],
    );
    assert_eq!(code, 0, "stderr={err}");

    // 4. With `--af-infer`, bad.ttl violates both derived:ready and sh:expression -> exit 1.
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "af_val.ttl",
            "--data",
            "bad.ttl",
            "--af-infer",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 1, "stderr={err}\nstdout={out}");
    assert!(
        out.contains("ExpressionConstraintComponent"),
        "expected sh:ExpressionConstraintComponent in report: {out}"
    );

    // 5. Expression-only shape (zero sh:property constraints) drives `conforms: false` + exit 1.
    let expr_only_shapes = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:ExprOnlyShape a sh:NodeShape ;
    sh:targetClass ex:Artifact ;
    sh:expression [
        sh:exists [ sh:path ex:nonexistent ] ;
    ] .
"#;
    std::fs::write(dir.path().join("expr_only.ttl"), expr_only_shapes)
        .expect("write expr_only.ttl");
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "expr_only.ttl",
            "--data",
            "ok.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 1,
        "expression-only violation must exit 1; stderr={err}\nstdout={out}"
    );
    let expr_doc: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(expr_doc["conforms"], false);
    assert!(
        out.contains("ExpressionConstraintComponent"),
        "expected ExpressionConstraintComponent in {out}"
    );
}

#[test]
fn shacl_af_planted_defects_refused_with_exit_3() {
    let dir = tempfile::tempdir().expect("tempdir");
    let data = "@prefix ex: <http://example.org/> .\nex:x a ex:Item ; ex:edge ex:y .\nex:y a ex:Item ; ex:edge ex:z .\nex:z a ex:Item .\n";
    std::fs::write(dir.path().join("data.ttl"), data).expect("write data.ttl");

    // 1. Unstratifiable negative cycle via sh:condition + sh:not -> exit 3 on check, infer, validate.
    let neg_cycle = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:NegCycleShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:rule [
        a sh:TripleRule ;
        sh:condition [
            sh:not [
                sh:property [ sh:path derived:flag ; sh:minCount 1 ] ;
            ] ;
        ] ;
        sh:subject sh:this ;
        sh:predicate derived:flag ;
        sh:object true ;
    ] .
"#;
    std::fs::write(dir.path().join("neg_cycle.ttl"), neg_cycle).expect("write neg_cycle.ttl");
    for args in [
        &["shacl", "check", "--shapes", "neg_cycle.ttl"][..],
        &[
            "shacl",
            "infer",
            "--shapes",
            "neg_cycle.ttl",
            "--data",
            "data.ttl",
        ][..],
        &[
            "shacl",
            "validate",
            "--shapes",
            "neg_cycle.ttl",
            "--data",
            "data.ttl",
            "--af-infer",
        ][..],
    ] {
        let (code, _out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 3,
            "negative cycle must exit 3 for {args:?}; stderr={err}"
        );
    }

    // 2. Anti-laundering authority violation (rule writing authoritative predicate) -> exit 3.
    let auth_launder = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix ont: <https://ont.paiml.dev/v1alpha1/> .

ex:LaunderShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:predicate ont:provedClaim ;
        sh:object true ;
    ] .
"#;
    std::fs::write(dir.path().join("launder.ttl"), auth_launder).expect("write launder.ttl");
    for args in [
        &["shacl", "check", "--shapes", "launder.ttl"][..],
        &[
            "shacl",
            "infer",
            "--shapes",
            "launder.ttl",
            "--data",
            "data.ttl",
        ][..],
    ] {
        let (code, _out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 3,
            "authority violation must exit 3 for {args:?}; stderr={err}"
        );
    }

    // 3. Recursive sh:Function cycle -> `pv shacl check` exits 3.
    let fn_cycle = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:DummyShape a sh:NodeShape ;
    sh:targetClass ex:Item .

ex:fnA a sh:Function ;
    sh:bodyExpression [ ex:fnB ( sh:this ) ] .

ex:fnB a sh:Function ;
    sh:bodyExpression [ ex:fnA ( sh:this ) ] .
"#;
    std::fs::write(dir.path().join("fn_cycle.ttl"), fn_cycle).expect("write fn_cycle.ttl");
    let (code, _out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "fn_cycle.ttl"]);
    assert_eq!(
        code, 3,
        "recursive sh:Function cycle must exit 3; stderr={err}"
    );

    // 4. Budget exhaustion (`--max-steps 1`) -> `pv shacl infer` exits 3.
    let simple_rule = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:BudgetShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:predicate derived:reach ;
        sh:object [ sh:path ex:edge ] ;
    ] .
"#;
    std::fs::write(dir.path().join("budget.ttl"), simple_rule).expect("write budget.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "infer",
            "--shapes",
            "budget.ttl",
            "--data",
            "data.ttl",
            "--max-steps",
            "1",
        ],
    );
    assert_eq!(code, 3, "budget exhaustion must exit 3; stderr={err}");

    // 5. `sh:entailment` and unknown `sh:bogusPred` remain refused (exit 3).
    let entail = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S a sh:NodeShape ; sh:targetClass ex:Item ; sh:entailment ex:Rdfs .
"#;
    std::fs::write(dir.path().join("entail.ttl"), entail).expect("write entail.ttl");
    let (code, _out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "entail.ttl"]);
    assert_eq!(
        code, 3,
        "sh:entailment must remain refused (exit 3); stderr={err}"
    );

    let bogus = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
ex:S a sh:NodeShape ; sh:targetClass ex:Item ; sh:bogusPred 1 .
"#;
    std::fs::write(dir.path().join("bogus.ttl"), bogus).expect("write bogus.ttl");
    let (code, _out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "bogus.ttl"]);
    assert_eq!(
        code, 3,
        "unknown sh:bogusPred must remain refused (exit 3); stderr={err}"
    );

    // 6. Mixed Malformed(2) SPARQL + Refused(3) AF negative cycle: Refused(3) must dominate.
    let mixed_err = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:MixedShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:sparql [
        sh:select "SELECT $this WHERE { INVALID SYNTAX" ;
    ] ;
    sh:rule [
        a sh:TripleRule ;
        sh:condition [
            sh:not [
                sh:property [ sh:path derived:flag ; sh:minCount 1 ] ;
            ] ;
        ] ;
        sh:subject sh:this ;
        sh:predicate derived:flag ;
        sh:object true ;
    ] .
"#;
    std::fs::write(dir.path().join("mixed_err.ttl"), mixed_err).expect("write mixed_err.ttl");
    for args in [
        &[
            "shacl",
            "infer",
            "--shapes",
            "mixed_err.ttl",
            "--data",
            "data.ttl",
        ][..],
        &[
            "shacl",
            "validate",
            "--shapes",
            "mixed_err.ttl",
            "--data",
            "data.ttl",
            "--af-infer",
        ][..],
    ] {
        let (code, _out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 3,
            "Refused(3) AF cycle must dominate Malformed(2) SPARQL for {args:?}; stderr={err}"
        );
    }

    // 7. Mixed Malformed(2) SPARQL extraction (non-xsd:string sh:select) + Refused(3) AF cycle:
    //    `pv shacl check` must exit 3 (`Refused(3)` strictly dominates `Malformed(2)`).
    let mixed_extract = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:BadComp a sh:ConstraintComponent ;
    sh:parameter [ sh:path ex:p ] ;
    sh:validator [ sh:select 42 ] .

ex:MixedExtractShape a sh:NodeShape ;
    sh:targetClass ex:Item ;
    sh:rule [
        a sh:TripleRule ;
        sh:condition [
            sh:not [
                sh:property [ sh:path derived:flag ; sh:minCount 1 ] ;
            ] ;
        ] ;
        sh:subject sh:this ;
        sh:predicate derived:flag ;
        sh:object true ;
    ] .
"#;
    std::fs::write(dir.path().join("mixed_extract.ttl"), mixed_extract)
        .expect("write mixed_extract.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &["shacl", "check", "--shapes", "mixed_extract.ttl"],
    );
    assert_eq!(
        code, 3,
        "Refused(3) AF cycle must dominate Malformed(2) SPARQL extraction in pv shacl check; stderr={err}"
    );

    // 8. `--max-steps 0` (Refused 3) is never masked by a Malformed(2) shapes file.
    std::fs::write(dir.path().join("malformed.ttl"), "<<<not valid turtle>>>")
        .expect("write malformed.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "infer",
            "--shapes",
            "malformed.ttl",
            "--data",
            "data.ttl",
            "--max-steps",
            "0",
        ],
    );
    assert_eq!(
        code, 3,
        "--max-steps 0 (Refused 3) must dominate Malformed(2) file; stderr={err}"
    );
}

#[test]
fn shacl_af_custom_targets_sibling_commands_deactivated_and_multiplicity() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Pillar 1 custom `sh:target` + `sh:property` violation MUST exit 1 across validate,
    //    shape-validate, and shacl stats (never silent exit 0).
    let custom_target_shapes = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:CustomTargetShape a sh:NodeShape ;
    sh:target [
        a sh:SPARQLTarget ;
        sh:select "SELECT ?this WHERE { ?this <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <http://example.org/Widget> }" ;
    ] ;
    sh:property [
        sh:path ex:requiredProp ;
        sh:minCount 1 ;
    ] .
"#;
    let bad_widget = "@prefix ex: <http://example.org/> .\nex:w1 a ex:Widget .\n";
    std::fs::write(dir.path().join("ct.ttl"), custom_target_shapes).expect("write ct.ttl");
    std::fs::write(dir.path().join("widget.ttl"), bad_widget).expect("write widget.ttl");

    for args in [
        &[
            "shacl",
            "validate",
            "--shapes",
            "ct.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ][..],
        &[
            "shape-validate",
            "widget.ttl",
            "--shapes",
            "ct.ttl",
            "--format",
            "json",
        ][..],
        &["shacl", "stats", "--shapes", "ct.ttl", "widget.ttl"][..],
    ] {
        let (code, out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 1,
            "Pillar 1 sh:target + sh:property violation must exit 1 for {args:?}; stderr={err}\nstdout={out}"
        );
    }

    // 2. Sibling CLI commands fail closed on `sh:expression` violations (exit 1) and AF cycles (exit 3).
    let expr_only = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:ExprOnly a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:expression [ sh:exists [ sh:path ex:missing ] ] .
"#;
    std::fs::write(dir.path().join("expr_only.ttl"), expr_only).expect("write expr_only.ttl");
    for args in [
        &[
            "shape-validate",
            "widget.ttl",
            "--shapes",
            "expr_only.ttl",
            "--format",
            "json",
        ][..],
        &["shacl", "stats", "--shapes", "expr_only.ttl", "widget.ttl"][..],
    ] {
        let (code, out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 1,
            "sibling command must enforce sh:expression (exit 1) for {args:?}; stderr={err}\nstdout={out}"
        );
    }

    let neg_cycle = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:NegCycle a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:rule [
        a sh:TripleRule ;
        sh:condition [
            sh:not [ sh:property [ sh:path derived:flag ; sh:minCount 1 ] ] ;
        ] ;
        sh:subject sh:this ;
        sh:predicate derived:flag ;
        sh:object true ;
    ] .
"#;
    std::fs::write(dir.path().join("neg.ttl"), neg_cycle).expect("write neg.ttl");
    for args in [
        &["shape-validate", "widget.ttl", "--shapes", "neg.ttl"][..],
        &["shacl", "stats", "--shapes", "neg.ttl", "widget.ttl"][..],
        &["shacl", "explain", "--shapes", "neg.ttl"][..],
    ] {
        let (code, _out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 3,
            "sibling command must refuse AF negative cycle (exit 3) for {args:?}; stderr={err}"
        );
    }

    // 3. `sh:deactivated true` on a shape carrying `sh:expression` MUST NOT emit a violation.
    let deact_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:DeactExpr a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:deactivated true ;
    sh:expression [ sh:exists [ sh:path ex:missing ] ] .
"#;
    std::fs::write(dir.path().join("deact.ttl"), deact_expr).expect("write deact.ttl");
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "deact.ttl",
            "--data",
            "widget.ttl",
            "--w3c",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 0,
        "deactivated sh:expression shape must conform (exit 0); stderr={err}\nstdout={out}"
    );
    let deact_doc: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    assert_eq!(deact_doc["conforms"], true);

    // 4. W3C result multiplicity (sh:lessThan duplicate violations) is preserved alongside sh:expression.
    let mult_shapes = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:MultShape a sh:NodeShape ;
    sh:targetClass ex:Pair ;
    sh:property [
        sh:path ex:a ;
        sh:lessThan ex:b ;
    ] ;
    sh:expression [ sh:exists [ sh:path ex:a ] ] .
"#;
    let mult_data = r#"
@prefix ex: <http://example.org/> .
ex:p1 a ex:Pair ; ex:a 5 ; ex:b 3 , 2 .
"#;
    std::fs::write(dir.path().join("mult.ttl"), mult_shapes).expect("write mult.ttl");
    std::fs::write(dir.path().join("mult_data.ttl"), mult_data).expect("write mult_data.ttl");
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "mult.ttl",
            "--data",
            "mult_data.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(code, 1, "stderr={err}\nstdout={out}");
    let mult_doc: serde_json::Value = serde_json::from_str(&out).expect("valid json");
    let results = mult_doc["results"].as_array().expect("results array");
    assert_eq!(
        results.len(),
        2,
        "both sh:lessThan violations (5 !< 3 and 5 !< 2) must be preserved without dedup: {out}"
    );

    // 5. Nested `sh:node` -> `sh:expression`, `sh:property` + `sh:expression`, and `sh:not` -> `sh:expression`.
    let nested_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:ParentNodeExpr a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:node ex:ChildExpr .

ex:ChildExpr a sh:NodeShape ;
    sh:expression [ sh:exists [ sh:path ex:missing ] ] .
"#;
    std::fs::write(dir.path().join("nested_expr.ttl"), nested_expr).expect("write nested_expr.ttl");
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "nested_expr.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 1,
        "nested sh:node -> sh:expression must fail (exit 1); stderr={err}\nstdout={out}"
    );

    let prop_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:PropExprParent a sh:NodeShape ;
    sh:targetClass ex:Pair ;
    sh:property [
        sh:path ex:a ;
        sh:expression [ sh:exists [ sh:path ex:missing ] ] ;
    ] .
"#;
    std::fs::write(dir.path().join("prop_expr.ttl"), prop_expr).expect("write prop_expr.ttl");
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "prop_expr.ttl",
            "--data",
            "mult_data.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 1,
        "sh:property + sh:expression must fail (exit 1); stderr={err}\nstdout={out}"
    );

    let not_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:NotExprShape a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:not [
        sh:expression [ sh:exists [ sh:path ex:missing ] ] ;
    ] .
"#;
    std::fs::write(dir.path().join("not_expr.ttl"), not_expr).expect("write not_expr.ttl");
    let (code, out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "not_expr.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 0,
        "sh:not over failing sh:expression must conform (exit 0); stderr={err}\nstdout={out}"
    );

    // 6. `sh:SPARQLTargetType` custom target MUST fail closed with exit 3.
    let target_type = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:TargetTypeShape a sh:NodeShape ;
    sh:target [ a ex:MyTargetType ; ex:cls ex:Widget ] ;
    sh:property [ sh:path ex:requiredProp ; sh:minCount 1 ] .
"#;
    std::fs::write(dir.path().join("tt.ttl"), target_type).expect("write tt.ttl");
    for args in [
        &["shacl", "check", "--shapes", "tt.ttl"][..],
        &[
            "shacl",
            "validate",
            "--shapes",
            "tt.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ][..],
        &[
            "shacl",
            "infer",
            "--shapes",
            "tt.ttl",
            "--data",
            "widget.ttl",
        ][..],
    ] {
        let (code, _out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 3,
            "sh:SPARQLTargetType must fail closed (exit 3) for {args:?}; stderr={err}"
        );
    }

    // 7. Orphaned / misplaced AF predicate (e.g. `sh:exists` directly on a NodeShape) MUST exit 3.
    let orphan_af = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:OrphanAf a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:exists [ sh:path ex:requiredProp ] .
"#;
    std::fs::write(dir.path().join("orphan.ttl"), orphan_af).expect("write orphan.ttl");
    for args in [
        &["shacl", "check", "--shapes", "orphan.ttl"][..],
        &[
            "shacl",
            "validate",
            "--shapes",
            "orphan.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ][..],
        &[
            "shacl",
            "infer",
            "--shapes",
            "orphan.ttl",
            "--data",
            "widget.ttl",
        ][..],
    ] {
        let (code, _out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 3,
            "orphaned AF predicate must fail closed (exit 3) for {args:?}; stderr={err}"
        );
    }

    // 8. `pv shacl explain` and `pv shacl stats` surface Pillar 1 custom `sh:target` focus counts.
    let (code, explain_out, err) = run_pv_in(
        dir.path(),
        &["shacl", "explain", "--shapes", "ct.ttl", "widget.ttl"],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={explain_out}");
    assert!(
        explain_out.contains("focus_nodes=1"),
        "pv shacl explain must report custom sh:target focus count: {explain_out}"
    );
    let (code, stats_out, _err) = run_pv_in(
        dir.path(),
        &["shacl", "stats", "--shapes", "ct.ttl", "widget.ttl"],
    );
    assert_eq!(code, 1, "expected violation on widget.ttl: {stats_out}");
    let stats_doc: serde_json::Value = serde_json::from_str(&stats_out).expect("valid stats json");
    assert_eq!(
        stats_doc["focus_nodes_by_shape"]["<http://example.org/CustomTargetShape>"].as_u64(),
        Some(1),
        "pv shacl stats must populate focus_nodes_by_shape for custom sh:target: {stats_out}"
    );

    // 9. Co-occurring AF predicates on a single NodeExpr node MUST be refused with exit 3.
    let cooccur_af = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:CooccurShape a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:expression [
        sh:exists [ sh:path ex:present ] ;
        sh:limit 0 ;
    ] .
"#;
    std::fs::write(dir.path().join("cooccur.ttl"), cooccur_af).expect("write cooccur.ttl");
    for args in [
        &["shacl", "check", "--shapes", "cooccur.ttl"][..],
        &[
            "shacl",
            "validate",
            "--shapes",
            "cooccur.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ][..],
    ] {
        let (code, _out, err) = run_pv_in(dir.path(), args);
        assert_eq!(
            code, 3,
            "co-occurring AF predicates on NodeExpr must exit 3 for {args:?}; stderr={err}"
        );
    }

    // 10. `sh:condition [ sh:expression [ ... ] ]` MUST be statically refused (exit 3) in `pv shacl check`.
    let cond_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:CondExprShape a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:rule [
        a sh:TripleRule ;
        sh:condition [ sh:expression [ sh:exists [ sh:path ex:present ] ] ] ;
        sh:subject sh:this ;
        sh:predicate derived:ok ;
        sh:object true ;
    ] .
"#;
    std::fs::write(dir.path().join("cond_expr.ttl"), cond_expr).expect("write cond_expr.ttl");
    let (code, _out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "cond_expr.ttl"]);
    assert_eq!(
        code, 3,
        "sh:expression on sh:condition shape must be refused statically (exit 3); stderr={err}"
    );

    // 11. 0-focus custom-target-only shape appears in `pv shacl stats` JSON with count 0.
    let empty_data = "@prefix ex: <http://example.org/> .\nex:other a ex:Other .\n";
    std::fs::write(dir.path().join("other.ttl"), empty_data).expect("write other.ttl");
    let (code, zero_stats, err) = run_pv_in(
        dir.path(),
        &["shacl", "stats", "--shapes", "ct.ttl", "other.ttl"],
    );
    assert_eq!(code, 0, "stderr={err}\nstdout={zero_stats}");
    let zero_doc: serde_json::Value =
        serde_json::from_str(&zero_stats).expect("valid zero stats json");
    assert_eq!(
        zero_doc["focus_nodes_by_shape"]["<http://example.org/CustomTargetShape>"].as_u64(),
        Some(0),
        "0-focus custom sh:target shape must appear in focus_nodes_by_shape with 0: {zero_stats}"
    );

    // 12. Malformed(2) AF rule alongside a valid `sh:expression` shape exits 2 (not falsely escalated to 3).
    let mal_af_and_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:ValidExpr a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:expression [ sh:exists [ sh:path ex:missing ] ] .

ex:BadRule a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:object true ;
    ] .
"#;
    std::fs::write(dir.path().join("mal_af_expr.ttl"), mal_af_and_expr)
        .expect("write mal_af_expr.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "mal_af_expr.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 2,
        "Malformed(2) AF rule must exit 2 (not falsely escalated to 3); stderr={err}"
    );

    // 13. Disjoint AF node roles: sh:expression nested directly on a NodeExpr blank node -> exit 3.
    let nested_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:S a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:expression [
        sh:exists [ sh:path ex:present ] ;
        sh:expression [ sh:exists [ sh:path ex:missing ] ] ;
    ] .
"#;
    std::fs::write(dir.path().join("nested_expr.ttl"), nested_expr).expect("write nested_expr.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &["shacl", "check", "--shapes", "nested_expr.ttl"],
    );
    assert_eq!(
        code, 3,
        "sh:expression on NodeExpr blank node must be refused by pv shacl check (exit 3); stderr={err}"
    );
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &[
            "shacl",
            "validate",
            "--shapes",
            "nested_expr.ttl",
            "--data",
            "widget.ttl",
            "--format",
            "json",
        ],
    );
    assert_eq!(
        code, 3,
        "sh:expression on NodeExpr blank node must be refused by pv shacl validate (exit 3); stderr={err}"
    );

    // 14. Disjoint AF node roles: sh:expression misplaced on a sh:TripleRule blank node -> exit 3.
    let rule_with_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .
@prefix derived: <https://paiml.com/ont/derived/> .

ex:S a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:predicate derived:ok ;
        sh:object true ;
        sh:expression [ sh:exists [ sh:path ex:missing ] ] ;
    ] .
"#;
    std::fs::write(dir.path().join("rule_expr.ttl"), rule_with_expr).expect("write rule_expr.ttl");
    let (code, _out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "rule_expr.ttl"]);
    assert_eq!(
        code, 3,
        "sh:expression on sh:TripleRule must be refused (exit 3); stderr={err}"
    );

    // 15. Disjoint AF node roles: sh:resultAnnotation on an invalid owner (TripleRule / bare IRI) -> exit 3.
    let bad_ann_owner = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:S a sh:NodeShape ;
    sh:targetClass ex:Widget .

ex:NotAShape sh:resultAnnotation [
    sh:annotationProperty ex:note ;
    sh:annotationValue "bad" ;
] .
"#;
    std::fs::write(dir.path().join("bad_ann_owner.ttl"), bad_ann_owner)
        .expect("write bad_ann_owner.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &["shacl", "check", "--shapes", "bad_ann_owner.ttl"],
    );
    assert_eq!(
        code, 3,
        "sh:resultAnnotation on non-shape/non-constraint owner must be refused (exit 3); stderr={err}"
    );

    // 16. Exit-lattice dominance: Malformed(2) TripleRule + orphan AF predicate -> exit 3.
    let mal_plus_orphan = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:BadRule a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:object true ;
    ] .

ex:Orphan sh:exists [ sh:path ex:p ] .
"#;
    std::fs::write(dir.path().join("mal_orphan.ttl"), mal_plus_orphan)
        .expect("write mal_orphan.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &["shacl", "check", "--shapes", "mal_orphan.ttl"],
    );
    assert_eq!(
        code, 3,
        "orphan AF predicate must dominate Malformed(2) rule (exit 3); stderr={err}"
    );

    // 17. Exit-lattice dominance: Malformed(2) TripleRule + Refused(3) stratification violation -> exit 3.
    let mal_plus_strat = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:BadRule a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:object true ;
    ] .

ex:RefusedTarget a sh:NodeShape ;
    sh:target [
        a ex:CustomTargetType ;
        ex:arg "x" ;
    ] .
"#;
    std::fs::write(dir.path().join("mal_strat.ttl"), mal_plus_strat).expect("write mal_strat.ttl");
    let (code, _out, err) = run_pv_in(dir.path(), &["shacl", "check", "--shapes", "mal_strat.ttl"]);
    assert_eq!(
        code, 3,
        "Refused(3) stratification must dominate Malformed(2) rule (exit 3); stderr={err}"
    );

    // 18. Same-subject cross-role collision (malformed TripleRule + sh:exists) -> exit 3.
    let same_subj_rule_expr = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:S a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:rule [
        a sh:TripleRule ;
        sh:subject sh:this ;
        sh:object true ;
        sh:exists [ sh:path ex:p ] ;
    ] .
"#;
    std::fs::write(
        dir.path().join("same_subj_rule_expr.ttl"),
        same_subj_rule_expr,
    )
    .expect("write same_subj_rule_expr.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &["shacl", "check", "--shapes", "same_subj_rule_expr.ttl"],
    );
    assert_eq!(
        code, 3,
        "Rule+NodeExpr collision on malformed TripleRule must exit 3; stderr={err}"
    );

    // 19. Same-subject co-occurring AF operators (sh:filterShape missing sh:nodes + sh:exists) -> exit 3.
    let cooccurring_ops = r#"
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/> .

ex:S a sh:NodeShape ;
    sh:targetClass ex:Widget ;
    sh:expression [
        sh:filterShape ex:S ;
        sh:exists [ sh:path ex:p ] ;
    ] .
"#;
    std::fs::write(dir.path().join("cooccurring_ops.ttl"), cooccurring_ops)
        .expect("write cooccurring_ops.ttl");
    let (code, _out, err) = run_pv_in(
        dir.path(),
        &["shacl", "check", "--shapes", "cooccurring_ops.ttl"],
    );
    assert_eq!(
        code, 3,
        "co-occurring sh:filterShape + sh:exists on same node must exit 3; stderr={err}"
    );
}
