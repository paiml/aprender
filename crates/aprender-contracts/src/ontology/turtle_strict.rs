//! PVSHACL-001 (#8039) — what [`crate::ontology::turtle_parse::parse_strict`] refuses beyond the Turtle grammar:
//! an IRI that breaks the rules of its scheme, and a literal whose text is not in its datatype's value space.
//! A datatype or a construct this module does not know is refused, never waved through.

use std::net::Ipv6Addr;

const XSD: &str = "http://www.w3.org/2001/XMLSchema#";
const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

/// RFC 3987 and the scheme rules of `http`, `https`, `ftp`, `file`, `urn` and `uuid`.
pub(crate) fn iri(iri: &str) -> Result<(), String> {
    let bad = |why: &str| Err(format!("bad IRI <{iri}>: {why}"));
    if iri.chars().any(unusable) {
        return bad("a private-use, non-character, deprecated or space character");
    }
    if iri.matches('#').count() > 1 {
        return bad("two `#`");
    }
    if !iri
        .split('%')
        .skip(1)
        .all(|s| s.len() >= 2 && s.bytes().take(2).all(|b| b.is_ascii_hexdigit()))
    {
        return bad("`%` without two hex digits");
    }
    let Some((scheme, rest)) = iri.split_once(':') else {
        return bad("no scheme");
    };
    let scheme = scheme.to_ascii_lowercase();
    let after = rest.strip_prefix("//");
    let end = after.map_or(0, |a| a.find(['/', '?', '#']).unwrap_or(a.len()));
    let (authority, tail) = after.map_or(("", rest), |a| a.split_at(end));
    if tail.contains(['[', ']']) {
        return bad("`[` or `]` outside an IP literal");
    }
    let (user, host) = match parts(authority) {
        Ok(parts) => parts,
        Err(why) => return bad(why),
    };
    if let Err(why) = host_shape(host) {
        return bad(why);
    }
    match scheme_rule(&scheme, rest, (user, host), authority, tail) {
        Ok(()) => Ok(()),
        Err(why) => bad(why),
    }
}

/// What holds for a host of any scheme.
fn host_shape(host: &str) -> Result<(), &'static str> {
    if !octets_ok(host) {
        return Err("not an IPv4 address");
    }
    if host
        .split('.')
        .any(|l| l.starts_with('-') || l.ends_with('-'))
    {
        return Err("a `-` at the end of a host label");
    }
    Ok(())
}

/// The rules of one `scheme`; `rest` is all after its `:`, that is `//`, `authority` and `tail`, or only `tail`.
fn scheme_rule(
    scheme: &str,
    rest: &str,
    (user, host): (Option<&str>, &str),
    authority: &str,
    tail: &str,
) -> Result<(), &'static str> {
    let slashes = rest.starts_with("//");
    let web = matches!(scheme, "http" | "https" | "ftp");
    match scheme {
        _ if web && host.is_empty() => Err("no host"),
        "http" | "https" if user.is_some() => Err("user information"),
        _ if web && !host_ok(host) => Err("bad host name"),
        "file" if !slashes || !tail.starts_with('/') || authority != host => {
            Err("not `file://`, a host or nothing, and a path")
        }
        "mailto" if slashes => Err("an authority"),
        "news" | "nntp" => Err("the scheme is not supported"),
        "urn" => urn(rest),
        "uuid" if !uuid(rest) => Err("not a UUID"),
        _ => Ok(()),
    }
}

/// The user information and the host of an authority; the port is only checked. An IPv6 address counts as `::`.
fn parts(authority: &str) -> Result<(Option<&str>, &str), &'static str> {
    let (user, host_port) = authority
        .rsplit_once('@')
        .map_or((None, authority), |(u, h)| (Some(u), h));
    let (host, port) = match host_port.strip_prefix('[') {
        Some(literal) => match literal.split_once(']') {
            Some((ip, port)) if ip == ip.to_ascii_lowercase() && ip.parse::<Ipv6Addr>().is_ok() => {
                ("::", port)
            }
            _ => return Err("not an IPv6 address in small letters in `[ ]`"),
        },
        None => host_port.split_at(host_port.find(':').unwrap_or(host_port.len())),
    };
    let port_ok = port.is_empty()
        || port
            .strip_prefix(':')
            .is_some_and(|p| p.bytes().all(|b| b.is_ascii_digit()));
    if !port_ok || host.contains(['[', ']']) || user.is_some_and(|u| u.contains(['[', ']', '@'])) {
        return Err("bad authority");
    }
    Ok((user, host))
}

fn unusable(c: char) -> bool {
    let n = u32::from(c);
    c.is_whitespace()
        || c.is_control()
        || matches!(n, 0xE000..=0xF8FF | 0xF0000..=0x10_FFFF | 0xFDD0..=0xFDEF | 0xE0000..=0xE0FFF)
        || n & 0xFFFE == 0xFFFE
        || matches!(
            n,
            0x149 | 0x673 | 0xF77 | 0xF79 | 0x17A3 | 0x17A4 | 0x206A..=0x206F | 0x2329 | 0x232A
        )
}

/// Four numbers are an IPv4 address: none over 255, none with a zero in front.
fn octets_ok(host: &str) -> bool {
    let labels: Vec<&str> = host.split('.').collect();
    let numeric = labels.len() == 4 && labels.iter().all(|l| digits(l));
    let ok = |l: &&str| l.parse::<u8>().is_ok() && (l.len() == 1 || !l.starts_with('0'));
    !numeric || labels.iter().all(ok)
}

/// A name outside ASCII, or with `%`, would need the tables of IDNA to be judged: refused.
fn host_ok(host: &str) -> bool {
    host.is_ascii() && !host.contains('%')
}

/// RFC 8141: `urn:NID:NSS`, a query only as `?+` or `?=`.
fn urn(rest: &str) -> Result<(), &'static str> {
    let (nid, nss) = rest.split_once(':').ok_or("not `urn:NID:NSS`")?;
    let nid_ok = (2..=32).contains(&nid.len())
        && !nid.starts_with('-')
        && !nid.eq_ignore_ascii_case("urn")
        && nid.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
    let nss = nss.split('#').next().unwrap_or_default();
    let (name, query) = nss
        .split_once('?')
        .map_or((nss, None), |(n, q)| (n, Some(q)));
    if !nid_ok || name.is_empty() || query.is_some_and(|q| !q.starts_with(['+', '='])) {
        return Err("not `urn:NID:NSS`");
    }
    if nid.eq_ignore_ascii_case("uuid") && !uuid(name) {
        return Err("not a UUID");
    }
    Ok(())
}

fn uuid(text: &str) -> bool {
    text.len() == 36
        && text.bytes().enumerate().all(|(i, b)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        })
}

/// A literal of an XSD datatype must be in its lexical space; an `rdf:` datatype and an XSD datatype not listed
/// here are refused. Datatypes of other vocabularies are not judged.
pub(crate) fn literal(value: &str, datatype: &str) -> Result<(), String> {
    if datatype.starts_with(RDF) {
        return Err(format!("datatype <{datatype}> is not supported"));
    }
    let Some(name) = datatype.strip_prefix(XSD) else {
        return Ok(());
    };
    // Every type but the string has the `collapse` whitespace facet.
    let v = value.trim_matches([' ', '\t', '\r', '\n']);
    let ok = match name {
        "string" => true,
        "boolean" => matches!(v, "true" | "false" | "1" | "0"),
        "decimal" => decimal(v),
        "double" | "float" => double(v),
        "dateTime" => date_time(v).is_some(),
        "dateTimeStamp" => date_time(v) == Some(true),
        "date" => date(v).is_some_and(|rest| zone(rest).is_some()),
        _ => integer(name, v).ok_or_else(|| format!("datatype xsd:{name} is not supported"))?,
    };
    ok.then_some(())
        .ok_or_else(|| format!("lexical form '{value}' is not valid for xsd:{name}"))
}

fn digits(v: &str) -> bool {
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
#[path = "turtle_strict_tests.rs"]
mod tests;
