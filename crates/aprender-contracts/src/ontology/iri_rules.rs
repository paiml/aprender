//! aprender#8039 — the IRIs that are read: what breaks RFC 3987 or the rules of its scheme is refused, and so is
//! what Apache Jena reads otherwise.

use std::net::Ipv6Addr;

use crate::ontology::rdf_datatypes::digits;

/// What [`parts`] gives as the host for an IPv6 address in `[ ]`.
const IP_LITERAL: &str = "::";

/// An IRI as it is written, before its dot segments are removed: what they remove is checked too.
pub(crate) fn written(reference: &str) -> Result<(), String> {
    let first = reference.split(['/', '?', '#']).next().unwrap_or_default();
    if first.contains(':') {
        return iri(reference);
    }
    match characters(reference) {
        Ok(()) if !reference.contains(['[', ']']) => Ok(()),
        Ok(()) => Err(format!(
            "bad IRI <{reference}>: `[` or `]` in a relative IRI"
        )),
        Err(why) => Err(format!("bad IRI <{reference}>: {why}")),
    }
}

/// What holds for the characters of every IRI, absolute or not.
fn characters(iri: &str) -> Result<(), &'static str> {
    if iri.chars().any(unusable) {
        return Err("a private-use, non-character, deprecated or space character");
    }
    if iri.matches('#').count() > 1 {
        return Err("two `#`");
    }
    let hex = |s: &str| s.len() >= 2 && s.bytes().take(2).all(|b| b.is_ascii_hexdigit());
    if !iri.split('%').skip(1).all(hex) {
        return Err("`%` without two hex digits");
    }
    Ok(())
}

/// RFC 3987 and the rules of a scheme. Jena has rules of its own for `http`, `https`, `file`, `urn` and `mailto`,
/// which are here, and for `ftp`, `news` and `nntp`, which are refused; for no other.
pub(crate) fn iri(iri: &str) -> Result<(), String> {
    let bad = |why: &str| Err(format!("bad IRI <{iri}>: {why}"));
    if let Err(why) = characters(iri) {
        return bad(why);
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

/// A host of any scheme: none, an IP address, or labels of letters, digits and inner `-` (RFC 1123). RFC 3986 has
/// more, of which Jena reads a part by the rules of IDNA: `h_x` and `my-h_x`, but not `a-b_`. All of that is refused.
fn host_shape(host: &str) -> Result<(), &'static str> {
    if host.is_empty() || host == IP_LITERAL {
        return Ok(());
    }
    let label = |l: &str| {
        (1..=63).contains(&l.len())
            && !l.starts_with('-')
            && !l.ends_with('-')
            && l.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
    };
    if host.len() > 253 || !host.split('.').all(label) {
        return Err("a host that is not labels of letters, digits and inner `-`");
    }
    if !octets_ok(host) {
        return Err("not an IPv4 address");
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
    match scheme {
        "http" | "https" if host.is_empty() => Err("no host"),
        "http" | "https" if user.is_some() => Err("user information"),
        "file" if !slashes || !tail.starts_with('/') || authority != host => {
            Err("not `file://`, a host or nothing, and a path")
        }
        "mailto" if slashes => Err("an authority"),
        "ftp" | "news" | "nntp" => Err("the scheme is not supported"),
        "urn" => urn(rest),
        "uuid" if !uuid(rest) => Err("not a UUID"),
        _ => Ok(()),
    }
}

/// The user information and the host of an authority; the port is only checked. An IPv6 address counts as
/// [`IP_LITERAL`].
fn parts(authority: &str) -> Result<(Option<&str>, &str), &'static str> {
    let (user, host_port) = authority
        .rsplit_once('@')
        .map_or((None, authority), |(u, h)| (Some(u), h));
    let (host, port) = match host_port.strip_prefix('[') {
        Some(literal) => match literal.split_once(']') {
            Some((ip, port)) if ip == ip.to_ascii_lowercase() && ip.parse::<Ipv6Addr>().is_ok() => {
                (IP_LITERAL, port)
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

#[cfg(test)]
#[path = "iri_rules_tests.rs"]
mod tests;
