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

/// The exit codes of `pv rdf nq FILE`, and of `pv shacl validate` with FILE as data and with FILE as shapes.
fn both_commands(dir: &std::path::Path, file: &str) -> [Option<i32>; 3] {
    let validate = ["shacl", "validate", "--shapes", "s.ttl", "--data", "d.nt"];
    [
        vec!["rdf", "nq", file],
        [&validate[..], &["--data", file]].concat(),
        [&validate[..], &["--shapes", file]].concat(),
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
            std::fs::write(dir.path().join("x.ttl"), format!("{mark}{text}\n")).expect("written");
            let codes = both_commands(dir.path(), "x.ttl");
            assert_eq!(codes, [Some(1), Some(2), Some(2)], "{text}");
        }
    }
    std::fs::write(
        dir.path().join("x.ttl"),
        "<x:s> <x:p> <o>, 1, true, \"a\" .",
    )
    .expect("written");
    assert_eq!(both_commands(dir.path(), "x.ttl"), [Some(0); 3]);
    // the one difference: `sh:datatype` judges a text that is not valid for its datatype
    let number = format!("<x:s> <x:p> \"a\"^^<{XSD}integer> .");
    std::fs::write(dir.path().join("x.ttl"), number).expect("written");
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
        std::fs::write(at(name), "<x:s> <x:p> <o> .").expect("written");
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
