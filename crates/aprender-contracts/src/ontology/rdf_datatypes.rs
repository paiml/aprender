//! aprender#8039 — the datatypes a literal may have, and which texts are valid for each. What is not in
//! [`DATATYPES`] is refused, never waved through; there is no other list.

const XSD: &str = "http://www.w3.org/2001/XMLSchema#";
const RDF_HTML: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#HTML";

/// The datatypes that are read, all of XSD (plus `rdf:HTML`): those whose texts are checked here and by
/// `sh:datatype`. There is no other list. Apache Jena checks the texts of some datatypes outside XSD too (`cdt:List`).
pub(crate) const DATATYPES: &[&str] = &[
    "string",
    "anyURI",
    "boolean",
    "decimal",
    "integer",
    "long",
    "int",
    "short",
    "byte",
    "nonNegativeInteger",
    "nonPositiveInteger",
    "positiveInteger",
    "negativeInteger",
    "unsignedLong",
    "unsignedInt",
    "unsignedShort",
    "unsignedByte",
    "double",
    "float",
    "date",
    "dateTime",
];

/// The XSD (or `rdf:HTML`) local name of a datatype that is read.
pub(crate) fn supported(datatype: &str) -> Result<&str, String> {
    if datatype == RDF_HTML {
        return Ok("HTML");
    }
    datatype
        .strip_prefix(XSD)
        .filter(|name| DATATYPES.contains(name))
        .ok_or_else(|| format!("datatype <{datatype}> is not supported"))
}

/// A literal must be in the lexical space of its datatype, which must be one of [`DATATYPES`] (or `rdf:HTML`).
pub(crate) fn literal(value: &str, datatype: &str) -> Result<(), String> {
    let name = supported(datatype)?;
    // Every type but the string has the `collapse` whitespace facet.
    let v = value.trim_matches([' ', '\t', '\r', '\n']);
    let ok = match name {
        "string" | "HTML" => true,
        "anyURI" => !v.chars().any(|c| c.is_whitespace() || c.is_ascii_control()),
        "boolean" => matches!(v, "true" | "false" | "1" | "0"),
        "decimal" => decimal(v),
        "double" | "float" => double(v),
        "dateTime" => date_time(v).is_some(),
        "date" => date(v).is_some_and(|rest| zone(rest).is_some()),
        _ => integer(name, v).ok_or_else(|| format!("datatype xsd:{name} is not supported"))?,
    };
    ok.then_some(())
        .ok_or_else(|| format!("lexical form '{value}' is not valid for xsd:{name}"))
}

pub(crate) fn digits(v: &str) -> bool {
    !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit())
}

/// More digits of a second than Apache Jena reads for certain: it fails to load what is over 2147483647.
pub(crate) fn long_fraction(digits: &str) -> bool {
    digits.trim_end_matches('0').len() > 9
}

/// `None` when `name` is no integer datatype.
fn integer(name: &str, v: &str) -> Option<bool> {
    let (min, max): (Option<i128>, Option<i128>) = match name {
        "integer" => (None, None),
        "long" => (Some(i64::MIN.into()), Some(i64::MAX.into())),
        "int" => (Some(i32::MIN.into()), Some(i32::MAX.into())),
        "short" => (Some(i16::MIN.into()), Some(i16::MAX.into())),
        "byte" => (Some(i8::MIN.into()), Some(i8::MAX.into())),
        "nonNegativeInteger" => (Some(0), None),
        "positiveInteger" => (Some(1), None),
        "nonPositiveInteger" => (None, Some(0)),
        "negativeInteger" => (None, Some(-1)),
        "unsignedLong" => (Some(0), Some(u64::MAX.into())),
        "unsignedInt" => (Some(0), Some(u32::MAX.into())),
        "unsignedShort" => (Some(0), Some(u16::MAX.into())),
        "unsignedByte" => (Some(0), Some(u8::MAX.into())),
        _ => return None,
    };
    let body = v.strip_prefix(['+', '-']).unwrap_or(v);
    if !digits(body) {
        return Some(false);
    }
    let zero = body.bytes().all(|b| b == b'0');
    let negative = v.starts_with('-') && !zero;
    // Too long for i128 is still an integer, beyond every finite bound.
    let n = v
        .parse::<i128>()
        .unwrap_or(if negative { i128::MIN } else { i128::MAX });
    Some(min.is_none_or(|m| n >= m) && max.is_none_or(|m| n <= m))
}

fn decimal(v: &str) -> bool {
    let body = v.strip_prefix(['+', '-']).unwrap_or(v);
    let (whole, fraction) = body.split_once('.').unwrap_or((body, ""));
    (digits(whole) || (whole.is_empty() && digits(fraction)))
        && (fraction.is_empty() || digits(fraction))
}

fn double(v: &str) -> bool {
    if matches!(v, "INF" | "+INF" | "-INF" | "NaN") {
        return true;
    }
    let (mantissa, exponent) = v
        .split_once(['e', 'E'])
        .map_or((v, None), |(m, e)| (m, Some(e)));
    decimal(mantissa) && exponent.is_none_or(|e| digits(e.strip_prefix(['+', '-']).unwrap_or(e)))
}

/// Exactly two digits, at most `max`, and what follows them.
fn two(v: &str, max: u32) -> Option<(u32, &str)> {
    let (head, rest) = v.split_at_checked(2)?;
    let n: u32 = digits(head).then(|| head.parse().ok())??;
    (n <= max).then_some((n, rest))
}

/// `-?yyyy-mm-dd` with a real day, and what follows it.
fn date(v: &str) -> Option<&str> {
    let v = v.strip_prefix('-').unwrap_or(v);
    let (year, rest) = v.split_once('-')?;
    // Nine digits at most: a longer year is past what other engines hold.
    if !digits(year) || !(4..=9).contains(&year.len()) || (year.len() > 4 && year.starts_with('0'))
    {
        return None;
    }
    let year: u64 = year.parse().ok()?;
    let (month, rest) = two(rest, 12)?;
    let (day, rest) = two(rest.strip_prefix('-')?, 31)?;
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days = match month {
        2 => 28 + u32::from(leap),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    (month >= 1 && (1..=days).contains(&day)).then_some(rest)
}

/// Nothing, `Z` or `±hh:mm` up to 14:00; the flag says a zone was written.
fn zone(v: &str) -> Option<bool> {
    if v.is_empty() || v == "Z" {
        return Some(!v.is_empty());
    }
    let (hours, rest) = two(v.strip_prefix(['+', '-'])?, 14)?;
    let (minutes, rest) = two(rest.strip_prefix(':')?, 59)?;
    (rest.is_empty() && (hours < 14 || minutes == 0)).then_some(true)
}

/// The flag says a zone was written.
fn date_time(v: &str) -> Option<bool> {
    let (hour, rest) = two(date(v)?.strip_prefix('T')?, 24)?;
    let (minute, rest) = two(rest.strip_prefix(':')?, 59)?;
    let (second, mut rest) = two(rest.strip_prefix(':')?, 59)?;
    let mut fraction = "";
    if let Some(after) = rest.strip_prefix('.') {
        let end = after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len());
        (fraction, rest) = after.split_at(end);
        if fraction.is_empty() {
            return None;
        }
    }
    if long_fraction(fraction) {
        return None;
    }
    let midnight = minute == 0 && second == 0 && fraction.bytes().all(|b| b == b'0');
    if hour == 24 && !midnight {
        return None;
    }
    zone(rest)
}

#[cfg(test)]
#[path = "rdf_datatypes_tests.rs"]
mod tests;
