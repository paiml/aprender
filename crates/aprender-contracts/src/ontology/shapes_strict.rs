//! aprender#8039 — the value readings of a shape that came from RDF ([`Logic::strict`]): terms as written, and
//! `xsd:date` / `xsd:dateTime` as XSD defines them (real calendar days, time zones).
//!
//! [`Logic::strict`]: crate::ontology::shapes_logic::Logic::strict

use std::cmp::Ordering;

use crate::ontology::rdf::Term;
use crate::ontology::shapes::{compare_terms, well_formed, InEntry, XSD_NS};

/// The `datatype` of an [`InEntry`] that names an IRI: no literal carries an empty datatype.
pub const IRI_ENTRY: &str = "";

impl InEntry {
    /// The term as written in a shapes graph: no prefix expansion, no string read as an IRI.
    #[must_use]
    pub fn strict_term(&self) -> Term {
        if self.datatype == IRI_ENTRY {
            Term::Iri(self.lexical.clone())
        } else if let Some(tag) = &self.lang {
            Term::lang_string(self.lexical.clone(), tag.clone())
        } else {
            Term::typed(self.lexical.clone(), self.datatype.clone())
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
pub(crate) fn zone(s: &str) -> Option<(&str, Option<i64>)> {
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

/// Total-order sort key `(has_tz, seconds, fractional_digits)` for `xsd:date` / `xsd:dateTime`.
pub(crate) fn temporal_sort_key(with_time: bool, value: &str) -> Option<(bool, i64, String)> {
    let (secs, frac, has_tz) = instant(value, with_time)?;
    Some((has_tz, secs, frac))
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
#[path = "shapes_strict_tests.rs"]
mod tests;
