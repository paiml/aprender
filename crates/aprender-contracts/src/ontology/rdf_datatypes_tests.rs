use super::*;

const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

fn xsd(name: &str, value: &str) -> Result<(), String> {
    literal(value, &format!("{XSD}{name}"))
}

#[test]
fn literals_in_and_out_of_their_lexical_space() {
    let cases: &[(&str, &[&str], &[&str])] = &[
        ("string", &["", " x "], &[]),
        (
            "anyURI",
            &[
                "",
                "https://example.org/a",
                "urn:ex:1",
                " https://example.org/a ",
            ],
            &["https://example.org/a b", "a\tb", "a\x00b"],
        ),
        (
            "boolean",
            &["true", "false", "1", "0", " true"],
            &["TRUE", "yes", ""],
        ),
        (
            "integer",
            &[
                "0",
                "-0",
                "+1",
                "007",
                " 1 ",
                "999999999999999999999999999999999999999999",
            ],
            &["1.0", "", "abc", "1e3", "+", "1 2"],
        ),
        ("long", &["9223372036854775807"], &["9223372036854775808"]),
        (
            "int",
            &["2147483647", "-2147483648"],
            &["2147483648", "-2147483649"],
        ),
        ("short", &["32767"], &["32768"]),
        ("byte", &["127", "-128"], &["128", "-129"]),
        ("nonNegativeInteger", &["0", "-0"], &["-1"]),
        ("positiveInteger", &["1"], &["0"]),
        (
            "negativeInteger",
            &["-1"],
            &["0", "99999999999999999999999999999999999999999"],
        ),
        ("nonPositiveInteger", &["0"], &["1"]),
        (
            "unsignedLong",
            &["18446744073709551615"],
            &["18446744073709551616"],
        ),
        ("unsignedInt", &["4294967295", "-0", "+1"], &["4294967296"]),
        ("unsignedShort", &["65535"], &["65536"]),
        ("unsignedByte", &["255"], &["256"]),
        (
            "decimal",
            &["1", "1.", ".1", "-.1", "+1.5"],
            &["1e3", ".", "", "INF", "1.a"],
        ),
        (
            "double",
            &[
                "1", "1.", ".1", "1e3", "1E-3", "INF", "-INF", "+INF", "NaN", " 1",
            ],
            &["nan", "inf", "1e", ".", "1e+"],
        ),
        ("float", &["1.5", "INF"], &["x"]),
        (
            "dateTime",
            &[
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00",
                "2026-01-01T00:00:00.123+14:00",
                "2026-01-01T00:00:00.12345678900Z",
                "2028-02-29T00:00:00Z",
                "2000-02-29T00:00:00Z",
                "2026-01-01T24:00:00Z",
                "-2026-01-01T00:00:00Z",
                "12026-01-01T00:00:00Z",
                "0000-01-01T00:00:00Z",
                "999999999-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z ",
            ],
            &[
                "2026-01-01T00:00:00+14:01",
                "2026-02-29T00:00:00Z",
                "1900-02-29T00:00:00Z",
                "2026-04-31T00:00:00Z",
                "2026-01-01T24:00:01Z",
                "2026-01-01T23:59:60Z",
                "2026-13-01T00:00:00Z",
                "2026-00-01T00:00:00Z",
                "2026-01-00T00:00:00Z",
                "02026-01-01T00:00:00Z",
                "1000000000-01-01T00:00:00Z",
                "2026-1-01T00:00:00Z",
                "2026-01-01",
                "2026-01-01T00:00Z",
                "2026-01-01t00:00:00Z",
                "2026-01-01T00:00:00.Z",
                "2026-01-01T00:00:00.9999999999Z",
                "2026-01-01T00:00:00z",
                "2026-01-01T0é:00:00Z",
            ],
        ),
        (
            "date",
            &["2026-01-01", "2026-01-01Z"],
            &["2026-02-30", "2026-01-01T00:00:00"],
        ),
    ];
    for (name, good, bad) in cases {
        for value in *good {
            assert_eq!(xsd(name, value), Ok(()), "{name} {value:?}");
        }
        for value in *bad {
            assert!(xsd(name, value).is_err(), "{name} {value:?}");
        }
    }
}

#[test]
fn what_is_not_known_is_refused() {
    for name in [
        "gYear",
        "dateTimeStamp",
        "duration",
        "hexBinary",
        "token",
        "noSuchType",
    ] {
        let why = xsd(name, "x").expect_err(name);
        assert!(why.contains("not supported"), "{why}");
    }
    assert_eq!(literal("<span>Hello</span>", &format!("{RDF}HTML")), Ok(()));
    assert!(literal("x", &format!("{RDF}XMLLiteral")).is_err());
    assert!(literal("x", "http://example.org/dt").is_err());
    assert!(literal("x", "http://w3id.org/awslabs/neptune/SPARQL-CDTs/List").is_err());
}
