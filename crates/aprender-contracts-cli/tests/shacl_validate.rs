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
