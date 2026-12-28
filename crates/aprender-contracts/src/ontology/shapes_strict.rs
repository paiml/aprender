//! aprender#8039 — the value readings of a shape that came from RDF ([`Logic::strict`]): terms as written, and
//! `xsd:date` / `xsd:dateTime` as XSD defines them (real calendar days, time zones).
//!
//! [`Logic::strict`]: crate::ontology::shapes_logic::Logic::strict

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::ontology::rdf::{Graph, Term};
use crate::ontology::shacl_terms::SH_NS;
use crate::ontology::shapes::{compare_terms, well_formed, InEntry, XSD_NS};

/// The `datatype` of an [`InEntry`] that names an IRI: no literal carries an empty datatype.
pub const IRI_ENTRY: &str = "";

impl InEntry {
    /// The term as written in a shapes graph: no prefix expansion, no string read as an IRI.
    #[must_use]
    pub fn strict_term(&self) -> Term {
        if self.datatype == IRI_ENTRY {
            Term::Iri(self.lexical.clone())
        } else {
            Term::Literal {
                value: self.lexical.clone(),
                datatype: self.datatype.clone(),
            }
        }
    }
}

/// A point in time: seconds from 1970, the fraction's digits, and whether a time zone was written.
type Instant = (i64, String, bool);

/// `n` ASCII digits.
fn digits(s: &str, n: usize) -> Option<i64> {
    (s.len() == n && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// The text before a time zone, and the zone's offset in seconds.
fn zone(s: &str) -> Option<(&str, Option<i64>)> {
    if let Some(body) = s.strip_suffix('Z') {
        return Some((body, Some(0)));
    }
    let at = s.len().saturating_sub(6);
    // `+hh:mm` or `-hh:mm`; the `-mm-dd` end of a date has no colon
    let is_zone = |t: &&str| t.starts_with(['+', '-']) && t.as_bytes().get(3) == Some(&b':');
    let Some(tail) = s.get(at..).filter(is_zone) else {
        return Some((s, None));
    };
    let (h, m) = tail.get(1..)?.split_once(':')?;
    let (h, m) = (digits(h, 2)?, digits(m, 2)?);
    let offset = (h * 3600 + m * 60) * if tail.starts_with('-') { -1 } else { 1 };
    (m < 60 && (h < 14 || (h == 14 && m == 0))).then(|| (&s[..at], Some(offset)))
}

/// Days from 1970-01-01 to a date of the proleptic Gregorian calendar; `None` for a day the month lacks.
fn days(date: &str) -> Option<i64> {
    let (sign, date) = date.strip_prefix('-').map_or((1, date), |d| (-1, d));
    let mut parts = date.split('-');
    let (y, m, d) = (parts.next()?, parts.next()?, parts.next()?);
    let long = (4..=9).contains(&y.len()) && (y.len() == 4 || !y.starts_with('0'));
    // XSD 1.1 has a year 0000
    let year = sign * digits(y, y.len()).filter(|_| long)?;
    let (month, day) = (digits(m, 2)?, digits(d, 2)?);
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let last = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if parts.next().is_some() || day < 1 || day > last {
        return None;
    }
    let y = if month <= 2 { year - 1 } else { year };
    let (era, yoe) = (y.div_euclid(400), y.rem_euclid(400));
    let doy = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    Some(era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468)
}

/// An `xsd:dateTime` (`with_time`) or `xsd:date` lexical form; `None` when it is not one.
fn instant(value: &str, with_time: bool) -> Option<Instant> {
    let (body, offset) = zone(value)?;
    let (date, time) = if with_time {
        body.split_once('T')?
    } else {
        (body, "00:00:00")
    };
    let (clock, fraction) = match time.split_once('.') {
        Some((c, f)) if !f.is_empty() && f.bytes().all(|b| b.is_ascii_digit()) => {
            (c, f.trim_end_matches('0'))
        }
        Some(_) => return None,
        None => (time, ""),
    };
    let mut parts = clock.split(':');
    let h = digits(parts.next()?, 2)?;
    let m = digits(parts.next()?, 2)?;
    let s = digits(parts.next()?, 2)?;
    let end_of_day = h == 24 && m == 0 && s == 0 && fraction.is_empty();
    if parts.next().is_some() || !(h < 24 || end_of_day) || m > 59 || s > 59 {
        return None;
    }
    let seconds = days(date)? * 86_400 + h * 3600 + m * 60 + s - offset.unwrap_or(0);
    Some((seconds, fraction.to_string(), offset.is_some()))
}

/// [`well_formed`], with dates checked against the calendar when `strict`.
pub(crate) fn well_formed_as(strict: bool, value: &str, datatype: &str) -> bool {
    match datatype.strip_prefix(XSD_NS) {
        Some("date") if strict => instant(value, false).is_some(),
        Some("dateTime") if strict => instant(value, true).is_some(),
        _ => well_formed(value, datatype),
    }
}

/// Two numbers of which one is an `xsd:float`: ordered as floats, or as doubles when the other is a double
/// (XPath type promotion), where [`compare_terms`] reads the float's digits as a double.
fn compare_floats(a: &Term, b: &Term) -> Option<Ordering> {
    compare_terms(a, b)?;
    let ((av, ad), (bv, bd)) = (a.as_literal()?, b.as_literal()?);
    let is = |d: &str, name: &str| d.strip_prefix(XSD_NS) == Some(name);
    let double = is(ad, "double") || is(bd, "double");
    let read = |v: &str, d: &str| {
        if double && !is(d, "float") {
            v.parse::<f64>().ok()
        } else {
            v.parse::<f32>().ok().map(f64::from)
        }
    };
    read(av, ad)?.partial_cmp(&read(bv, bd)?)
}

/// [`compare_terms`], with dates compared as instants, floats in their own value space and strings by UTF-16 unit
/// as Java does when `strict`. A zoned and an unzoned value within 14 hours of each other are not ordered (XSD
/// §3.2.7.4).
pub(crate) fn compare_as(strict: bool, a: &Term, b: &Term) -> Option<Ordering> {
    let (Some((av, ad)), Some((bv, bd))) = (a.as_literal(), b.as_literal()) else {
        return None;
    };
    let with_time = match ad.strip_prefix(XSD_NS) {
        Some("dateTime") if strict && ad == bd => true,
        Some("date") if strict && ad == bd => false,
        Some("string") if strict && ad == bd => {
            return Some(av.encode_utf16().cmp(bv.encode_utf16()))
        }
        _ if strict
            && [ad, bd]
                .iter()
                .any(|d| d.strip_prefix(XSD_NS) == Some("float")) =>
        {
            return compare_floats(a, b)
        }
        _ => return compare_terms(a, b),
    };
    let (x, y) = (instant(av, with_time)?, instant(bv, with_time)?);
    if x.2 == y.2 || (x.0 - y.0).abs() > 14 * 3600 {
        return Some((x.0, x.1).cmp(&(y.0, y.1)));
    }
    None
}

/// The first value that leaves `sh:lessThan` or `sh:lessThanOrEquals` of `shapes` without a verdict on `data`.
/// A pair this engine does not order is a result, which `sh:not` turns into a pass, and Jena orders some of them.
/// Refused is a value of the compared predicates of a type outside numbers, string, boolean, date and dateTime, and
/// dates and dateTimes of which some name a time zone and others none, or that are no real day or time, and dates of
/// two time zones, which Jena takes as equal where the days overlap. Refused is
/// an IRI or a blank node too: Jena takes one beside itself as equal. A path that is no IRI compares every value.
#[must_use]
pub fn unjudged_pair(shapes: &Graph, data: &Graph) -> Option<String> {
    let pair = |p: &str| matches!(p.strip_prefix(SH_NS), Some("lessThan" | "lessThanOrEquals"));
    let path = format!("{SH_NS}path");
    let mut compared = BTreeSet::new();
    let mut every = false;
    for t in shapes.iter().filter(|t| pair(&t.predicate)) {
        let paths = shapes.objects_of(&t.subject, &path);
        for end in paths.into_iter().chain([&t.object]) {
            match end.as_iri() {
                Some(iri) => {
                    compared.insert(iri);
                }
                None => every = true,
            }
        }
    }
    let mut zoned = BTreeSet::new();
    let mut date_zones = BTreeSet::new();
    let values = data
        .iter()
        .filter(|t| every || compared.contains(t.predicate.as_str()));
    values
        .map(|t| &t.object)
        .find(|o| {
            let Some((value, datatype)) = o.as_literal() else {
                return true;
            };
            if matches!(datatype.strip_prefix(XSD_NS), Some("date" | "dateTime")) {
                let offset = zone(value).and_then(|(_, offset)| offset);
                zoned.insert(offset.is_some());
                if datatype.ends_with("#date") {
                    date_zones.insert(offset);
                }
            }
            zoned.len() > 1
                || date_zones.len() > 1
                || !well_formed_as(true, value, datatype)
                || compare_terms(o, o).is_none()
        })
        .map(ToString::to_string)
}

/// What `sh:minLength` and `sh:maxLength` count: characters, and when `strict` UTF-16 units as Java does.
pub(crate) fn length_as(strict: bool, value: &str) -> usize {
    if strict {
        value.encode_utf16().count()
    } else {
        value.chars().count()
    }
}

/// `sh:pattern` on a value. When `strict`, `$` is Java's: the end, or just before one final line end.
pub(crate) fn found_as(strict: bool, pattern: &regex::Regex, value: &str) -> bool {
    pattern.is_match(value)
        || strict
            && value
                .strip_suffix("\r\n")
                .or_else(|| value.strip_suffix(['\n', '\r', '\u{85}', '\u{2028}', '\u{2029}']))
                .is_some_and(|line| pattern.is_match(line))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(value: &str, local: &str) -> Term {
        Term::Literal {
            value: value.into(),
            datatype: format!("{XSD_NS}{local}"),
        }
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
    fn a_pair_of_values_that_is_not_ordered_alike_is_named() {
        let graph = |text: &str| {
            let text = format!(
                "@prefix sh: <{SH_NS}> .\n@prefix xsd: <{XSD_NS}> .\n@prefix ex: <urn:x:> .\n{text}"
            );
            let mut blanks = crate::ontology::rdf::BlankAllocator::new();
            crate::ontology::turtle_parse::parse(&text, "t", None, &mut blanks).expect("turtle")
        };
        let less = graph("ex:S sh:path ex:p ; sh:lessThan ex:q .");
        let or_equal = graph("ex:S sh:path ex:p ; sh:lessThanOrEquals ex:q .");
        let any_path = graph("ex:S sh:path ( ex:a ex:p ) ; sh:lessThan ex:q .");
        for (data, named) in [
            ("ex:i ex:p \"09:00:00\"^^xsd:time .", true),
            ("ex:i ex:q \"2026\"^^xsd:gYear .", true),
            (
                "ex:i ex:p \"2026-01-01Z\"^^xsd:date ; ex:q \"2026-01-02\"^^xsd:date .",
                true,
            ),
            (
                "ex:i ex:p \"2026-01-01\"^^xsd:date . ex:j ex:p \"2026-01-01T00:00:00Z\"^^xsd:dateTime .",
                true,
            ),
            ("ex:i ex:p 1 ; ex:q 2.5 , \"a\" , true .", false),
            ("ex:i ex:p ex:o ; ex:q ex:o .", true),
            ("ex:i ex:p 1 ; ex:q _:x .", true),
            ("ex:i ex:p \"2026-13-01\"^^xsd:date .", true),
            ("ex:i ex:q \"soon\"^^xsd:date .", true),
            ("ex:i ex:q \"2026-01-01T99:00:00\"^^xsd:dateTime .", true),
            (
                "ex:i ex:p \"2026-01-01Z\"^^xsd:date ; ex:q \"2026-01-02+01:00\"^^xsd:date .",
                true,
            ),
            (
                "ex:i ex:p \"2026-01-01+01:00\"^^xsd:date ; ex:q \"2026-01-02+01:00\"^^xsd:date .",
                false,
            ),
            (
                "ex:i ex:p \"2026-01-01T00:00:00Z\"^^xsd:dateTime ; ex:q \"2026-01-01T00:00:00+01:00\"^^xsd:dateTime .",
                false,
            ),
            ("ex:i ex:other \"09:00:00\"^^xsd:time .", false),
        ] {
            for shapes in [&less, &or_equal] {
                assert_eq!(unjudged_pair(shapes, &graph(data)).is_some(), named, "{data}");
            }
        }
        let time = graph("ex:i ex:other \"09:00:00\"^^xsd:time .");
        assert!(unjudged_pair(&any_path, &time).is_some());
        let no_pair = graph("ex:S sh:path ex:p ; sh:equals ex:q .");
        let time = graph("ex:i ex:p \"09:00:00\"^^xsd:time .");
        assert_eq!(unjudged_pair(&no_pair, &time), None);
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
        };
        assert_eq!(text.strict_term(), lit("http://example.org/a", "string"));
        let iri = InEntry {
            lexical: "urn:x".into(),
            datatype: IRI_ENTRY.into(),
        };
        assert_eq!(iri.strict_term(), Term::iri("urn:x"));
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
}
