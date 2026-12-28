use super::*;

#[test]
fn iris_that_follow_their_scheme() {
    for good in [
        "urn:example-data:ab/cd-e",
        "urn:abc:x#f",
        "urn:abc:x?+r",
        "urn:abc:x?=q",
        "urn:abc:/a",
        "urn:ab-:é",
        "URN:uuid:12345678-1234-1234-1234-12345678901A",
        "uuid:12345678-1234-1234-1234-123456789012",
        "http://h",
        "HTTP://H/p?q/#f/?",
        "http://h:80/",
        "http://h:/p",
        "http://1.2.3.4/",
        "http://[::1]:8/",
        "http://h_x/a:b@c!$&'()*+,;=",
        "http://example.org/%41",
        "http://1.2.3.0/",
        "http://1.2.3.04a/",
        "file:///x",
        "file://host/y",
        "x:",
        "x://",
        "x://u@h/",
        "tag:example.org,2026:x",
        "mailto:a@b.org",
        "about:blank",
    ] {
        assert_eq!(iri(good), Ok(()), "{good}");
    }
}

#[test]
fn iris_that_break_a_rule() {
    for bad in [
        "urn:",
        "urn:x",
        "urn:a:x",
        "urn:-ab:x",
        "urn:urn:x",
        "urn:abc:",
        "urn:abc:x?q",
        "urn:abc:x?",
        "urn:uuid:123",
        "uuid:123",
        "http:",
        "http:x",
        "http:/x",
        "http://",
        "http:///p",
        "https:x",
        "ftp://",
        "http://u@h/",
        "http://-h/",
        "http://a.b-/",
        "http://999.1.1.1/",
        "http://h:8a/",
        "x://h:a/",
        "http://[::1/",
        "http://[zz]/",
        "http://h/a[1]",
        "http://h/#[",
        "http://h/%4",
        "http://h/%zz",
        "http://h/a#b#c",
        "mailto://h",
        "news:a",
        "nntp://h/a",
        "x://[::A]/",
        "x://-a/p",
        "x://a.b-/p",
        "http://exämple.org/",
        "http://a%41/",
        "http://xn--é/",
        "http://1.2.3.04/",
        "x://01.2.3.4/",
        "x://1.2.3.256/",
        "file://h",
        "file://h?q",
        "file://#f",
        "file:/x",
        "file://h:80/a",
        "file://u@h/a",
        "file:x",
        "file://",
        "rel",
        "http://h/\u{e000}",
        "http://h/\u{2028}",
        "http://h/\u{ffff}",
        "http://h/\u{149}",
    ] {
        assert!(iri(bad).is_err(), "{bad}");
    }
}

fn xsd(name: &str, value: &str) -> Result<(), String> {
    literal(value, &format!("{XSD}{name}"))
}

#[test]
fn literals_in_and_out_of_their_lexical_space() {
    let cases: &[(&str, &[&str], &[&str])] = &[
        ("string", &["", " x "], &[]),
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
            "dateTimeStamp",
            &["2026-01-01T00:00:00Z"],
            &["2026-01-01T00:00:00"],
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
        "duration",
        "hexBinary",
        "token",
        "anyURI",
        "noSuchType",
    ] {
        let why = xsd(name, "x").expect_err(name);
        assert!(why.contains("not supported"), "{why}");
    }
    assert!(literal("x", &format!("{RDF}XMLLiteral")).is_err());
    assert_eq!(literal("x", "http://example.org/dt"), Ok(()));
}
