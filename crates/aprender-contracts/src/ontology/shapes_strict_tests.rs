use super::*;

fn lit(value: &str, local: &str) -> Term {
    Term::typed(value, format!("{XSD_NS}{local}"))
}

#[test]
fn a_date_time_is_a_real_day_and_a_real_clock_time() {
    for good in [
        "2026-02-28T23:59:59Z",
        "2024-02-29T00:00:00",
        "2000-02-29T24:00:00",
        "2026-01-01T10:00:00.125+14:00",
        "-0044-03-15T12:00:00-05:30",
        "12026-01-01T00:00:00",
        "0000-01-01T00:00:00Z",
    ] {
        let dt = format!("{XSD_NS}dateTime");
        assert!(well_formed_as(true, good, &dt), "{good}");
    }
    for bad in [
        "2026-02-29T00:00:00",
        "1900-02-29T00:00:00",
        "2026-04-31T00:00:00",
        "2026-13-01T00:00:00",
        "2026-00-01T00:00:00",
        "2026-01-00T00:00:00",
        "2026-06-31T00:00:00",
        "2026-09-31T00:00:00",
        "2026-11-31T00:00:00",
        "2026-01-01-01T00:00:00",
        "2026-01-01T10:00:00:00",
        "2026-01-01T10:00:00.5a",
        "2026-01-01T10:00:00+05:60",
        "2026-01-01T24:00:00.5",
        "2026-01-01T24:01:00",
        "2026-01-01T24:00:01",
        "2026-01-01T99:00:00",
        "2026-01-01T10:60:00",
        "2026-01-01T10:00:60",
        "2026-01-01T10:00",
        "2026-01-01T10:00:00.",
        "2026-01-01T10:00:00+14:01",
        "2026-01-01T10:00:00 ",
        "-12-01-01T00:00:00",
        "02026-01-01T00:00:00",
        "2026-1-01T00:00:00",
        "2026-01-01",
        "é026-01-01T00:00:00",
        "2026-01-01T00:00:0é+1:000",
    ] {
        let dt = format!("{XSD_NS}dateTime");
        assert!(!well_formed_as(true, bad, &dt), "{bad}");
    }
    let date = format!("{XSD_NS}date");
    assert!(well_formed_as(true, "2026-12-31Z", &date));
    assert!(well_formed_as(true, "2026-12-31", &date));
    assert!(!well_formed_as(true, "2026-12-31garbage", &date));
    assert!(!well_formed_as(true, "2026-12-31T00:00:00", &date));
    assert!(
        well_formed_as(false, "2026-12-31garbage", &date),
        "the YAML dialect's reading is unchanged"
    );
}

#[test]
fn dates_are_ordered_by_instant_across_time_zones() {
    let cmp = |a: &str, b: &str| compare_as(true, &lit(a, "dateTime"), &lit(b, "dateTime"));
    assert_eq!(
        cmp("2026-01-01T10:00:00+02:00", "2026-01-01T09:00:00Z"),
        Some(Ordering::Less)
    );
    assert_eq!(
        cmp("2026-01-01T10:00:00Z", "2026-01-01T10:00:00.000Z"),
        Some(Ordering::Equal)
    );
    assert_eq!(
        cmp("2026-01-01T10:00:00.5Z", "2026-01-01T10:00:00.05Z"),
        Some(Ordering::Greater)
    );
    assert_eq!(cmp("2026-01-01T10:00:00Z", "2026-01-01T11:00:00"), None);
    assert_eq!(cmp("2026-01-01T10:00:00Z", "2026-01-02T00:00:00"), None);
    assert_eq!(
        cmp("2026-01-01T10:00:00Z", "2026-01-02T00:00:01"),
        Some(Ordering::Less)
    );
    assert_eq!(
        cmp("2026-01-01T10:00:00Z", "2026-01-03T10:00:00"),
        Some(Ordering::Less)
    );
    assert_eq!(cmp("2026-01-01T10:00:00Z", "soon"), None);
    let day = |a: &str, b: &str| compare_as(true, &lit(a, "date"), &lit(b, "date"));
    assert_eq!(day("2026-03-01", "2026-02-28"), Some(Ordering::Greater));
    assert_eq!(
        compare_as(true, &lit("1", "integer"), &lit("2", "integer")),
        Some(Ordering::Less)
    );
}

#[test]
fn floats_are_ordered_in_their_own_value_space_and_strings_by_utf16_unit() {
    use Ordering::{Equal, Greater, Less};
    for (a, at, b, bt, want) in [
        ("0.99999999", "float", "1.0", "decimal", Equal),
        ("1.00000001", "float", "1.0", "float", Equal),
        ("16777217", "float", "16777216", "integer", Equal),
        ("16777217", "integer", "16777216", "float", Equal),
        ("0.99999999", "float", "1.0", "double", Equal),
        ("0.1", "float", "0.1", "double", Greater),
        ("INF", "float", "+INF", "double", Equal),
        ("1", "float", "2", "float", Less),
        ("\u{FFFD}", "string", "\u{10000}", "string", Greater),
        ("\u{E000}", "string", "\u{1F600}", "string", Greater),
        ("a", "string", "ab", "string", Less),
    ] {
        let got = compare_as(true, &lit(a, at), &lit(b, bt));
        assert_eq!(got, Some(want), "{a} {at} {b} {bt}");
    }
    assert_eq!(
        compare_as(true, &lit("x", "float"), &lit("1", "float")),
        None
    );
    let loose = compare_as(false, &lit("0.99999999", "float"), &lit("1.0", "decimal"));
    assert_eq!(loose, Some(Less), "the YAML dialect's reading is unchanged");
}

#[test]
fn a_strict_entry_is_the_term_as_written() {
    let text = InEntry {
        lexical: "http://example.org/a".into(),
        datatype: format!("{XSD_NS}string"),
        lang: None,
    };
    assert_eq!(text.strict_term(), lit("http://example.org/a", "string"));
    let iri = InEntry {
        lexical: "urn:x".into(),
        datatype: IRI_ENTRY.into(),
        lang: None,
    };
    assert_eq!(iri.strict_term(), Term::iri("urn:x"));
    let fr = InEntry {
        lexical: "chat".into(),
        datatype: crate::ontology::rdf::RDF_LANG_STRING.into(),
        lang: Some("fr".into()),
    };
    assert_eq!(fr.strict_term(), Term::lang_string("chat", "fr"));
    assert_eq!(fr.term(), Term::lang_string("chat", "fr"));
    assert!(fr.matches_literal("chat", crate::ontology::rdf::RDF_LANG_STRING, Some("fr")));
    assert!(!fr.matches_literal("chat", crate::ontology::rdf::RDF_LANG_STRING, Some("en")));
    assert!(!fr.matches_literal("chat", crate::ontology::rdf::RDF_LANG_STRING, None));
}

#[test]
fn strict_lengths_count_utf16_units_and_dollar_allows_one_final_line_end() {
    assert_eq!(
        (
            length_as(true, "\u{1F600}é"),
            length_as(false, "\u{1F600}é")
        ),
        (3, 2)
    );
    let re = regex::Regex::new("^a$").expect("compiles");
    for end in ["\n", "\r", "\r\n", "\u{85}", "\u{2028}", "\u{2029}"] {
        let value = format!("a{end}");
        assert!(found_as(true, &re, &value), "{end:?}");
        assert!(!found_as(false, &re, &value), "{end:?}");
    }
    for value in ["a\n\n", "a\n\r", "\na", "ab"] {
        assert!(!found_as(true, &re, value), "{value:?}");
    }
}
