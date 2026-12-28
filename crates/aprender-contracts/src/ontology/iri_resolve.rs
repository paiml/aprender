//! PVSHACL-001 (#8039) — relative IRI references resolved against a base, RFC 3986 §5.2 (the "basic algorithm"
//! Turtle 1.1 §6.3 asks for). No normalization beyond it, and an absolute reference is returned as written.

/// The parts of a reference after its scheme (RFC 3986 §3).
struct Parts<'a> {
    authority: Option<&'a str>,
    path: &'a str,
    query: Option<&'a str>,
    fragment: Option<&'a str>,
}

fn split(rest: &str) -> Parts<'_> {
    let (rest, fragment) = rest
        .split_once('#')
        .map_or((rest, None), |(r, f)| (r, Some(f)));
    let (rest, query) = rest
        .split_once('?')
        .map_or((rest, None), |(r, q)| (r, Some(q)));
    let (authority, path) = match rest.strip_prefix("//") {
        Some(a) => {
            let end = a.find('/').unwrap_or(a.len());
            (Some(&a[..end]), &a[end..])
        }
        None => (None, rest),
    };
    Parts {
        authority,
        path,
        query,
        fragment,
    }
}

/// `scheme:rest` when `iri` starts with an RFC 3986 scheme, i.e. when it is absolute.
fn scheme(iri: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = iri.split_once(':')?;
    let ok = scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
    ok.then_some((scheme, rest))
}

/// Resolve `reference` against `base`. An absolute reference needs no base; with one, the dot segments of its
/// rooted path are removed, as §5.2.2 does.
///
/// # Errors
/// A relative reference without a base, one with a `:` in its first segment, a base that is itself relative, or a
/// dot segment in a path that does not start with `/`.
pub fn resolve(base: Option<&str>, reference: &str) -> Result<String, String> {
    if let Some((scheme, rest)) = scheme(reference) {
        return absolute(base, reference, scheme, rest);
    }
    let base = base.ok_or_else(|| format!("relative IRI <{reference}> and no base IRI"))?;
    let (scheme, rest) =
        scheme(base).ok_or_else(|| format!("base IRI <{base}> is not absolute"))?;
    let (b, r) = (split(rest), split(reference));
    if r.authority.is_none() && r.path.split('/').next().is_some_and(|s| s.contains(':')) {
        return Err(format!(
            "not an IRI: `:` in the first segment of <{reference}>"
        ));
    }
    let (authority, path, query) = if r.authority.is_some() {
        (r.authority, remove_dot_segments(r.path), r.query)
    } else if r.path.is_empty() {
        (b.authority, b.path.to_string(), r.query.or(b.query))
    } else if r.path.starts_with('/') {
        (b.authority, remove_dot_segments(r.path), r.query)
    } else {
        let merged = merge(&b, r.path);
        no_rootless_dots(&merged, &merged, reference)?;
        (b.authority, remove_dot_segments(&merged), r.query)
    };
    Ok(compose(scheme, authority, &path, query, r.fragment))
}

/// A reference that has a scheme.
fn absolute(
    base: Option<&str>,
    reference: &str,
    scheme: &str,
    rest: &str,
) -> Result<String, String> {
    // Jena writes this one scheme in small letters, and no other
    if scheme != "file" && scheme.eq_ignore_ascii_case("file") {
        return Err(format!("`file:` is not in small letters in <{reference}>"));
    }
    let parts = split(rest);
    if base.is_some() && parts.path.starts_with('/') {
        let path = remove_dot_segments(parts.path);
        return Ok(compose(
            scheme,
            parts.authority,
            &path,
            parts.query,
            parts.fragment,
        ));
    }
    // `x:../a` stays as written, in Jena too: only what follows the first `/` counts.
    if let Some((_, later)) = parts.path.split_once('/') {
        no_rootless_dots(parts.path, later, reference)?;
    }
    Ok(reference.to_string())
}

/// An error when `path` does not start with `/` and `part` of it has a dot segment. Jena drops those by rules of its
/// own (`x:a/..` is `x:/`, but `..` against `x:a/b` is `x:`): refused, not guessed.
fn no_rootless_dots(path: &str, part: &str, reference: &str) -> Result<(), String> {
    if path.starts_with('/') || !part.split('/').any(|s| matches!(s, "." | "..")) {
        return Ok(());
    }
    Err(format!(
        "dot segment in the rootless path of <{reference}> is not supported"
    ))
}

/// RFC 3986 §5.3.
fn compose(
    scheme: &str,
    authority: Option<&str>,
    path: &str,
    query: Option<&str>,
    fragment: Option<&str>,
) -> String {
    let mut out = format!("{scheme}:");
    for (mark, part) in [("//", authority), ("", Some(path))] {
        if let Some(part) = part {
            out.push_str(mark);
            out.push_str(part);
        }
    }
    for (mark, part) in [('?', query), ('#', fragment)] {
        if let Some(part) = part {
            out.push(mark);
            out.push_str(part);
        }
    }
    out
}

/// RFC 3986 §5.2.3.
fn merge(base: &Parts<'_>, path: &str) -> String {
    if base.authority.is_some() && base.path.is_empty() {
        return format!("/{path}");
    }
    let keep = base.path.rfind('/').map_or(0, |i| i + 1);
    format!("{}{path}", &base.path[..keep])
}

/// RFC 3986 §5.2.4.
fn remove_dot_segments(path: &str) -> String {
    let mut input = path;
    let mut out = String::with_capacity(path.len());
    while !input.is_empty() {
        if let Some(rest) = input
            .strip_prefix("../")
            .or_else(|| input.strip_prefix("./"))
        {
            input = rest;
        } else if input.starts_with("/./") {
            input = &input[2..];
        } else if input == "/." {
            input = "/";
        } else if input.starts_with("/../") || input == "/.." {
            input = if input == "/.." { "/" } else { &input[3..] };
            out.truncate(out.rfind('/').unwrap_or(0));
        } else if input == "." || input == ".." {
            input = "";
        } else {
            let skip = usize::from(input.starts_with('/'));
            let end = input[skip..].find('/').map_or(input.len(), |i| i + skip);
            out.push_str(&input[..end]);
            input = &input[end..];
        }
    }
    out
}

#[cfg(test)]
#[path = "iri_resolve_tests.rs"]
mod tests;
