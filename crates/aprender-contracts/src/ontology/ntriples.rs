//! aprender#7561 — read an N-Triples data graph, for `pv shape-validate`. Strict, because a line read wrongly
//! can turn a refusal into a pass: absolute IRIs and literals (typed or language-tagged) only, and anything
//! else names its line. Blank nodes are refused, as the writer emits none ([`crate::ontology::rdf`]).

use crate::ontology::rdf::{Graph, Term, RDF_LANG_STRING, XSD_STRING};

/// Parse an N-Triples document. The error is `line <n>: <what>`.
pub fn parse(text: &str) -> Result<Graph, String> {
    let mut graph = Graph::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (subject, predicate, object) =
            triple(line).map_err(|what| format!("line {}: {what}", i + 1))?;
        graph.insert(subject, predicate, object);
    }
    Ok(graph)
}

fn triple(line: &str) -> Result<(String, String, Term), String> {
    let (subject, rest) = iri(line)?;
    let (predicate, rest) = iri(rest)?;
    let (object, rest) = object(rest)?;
    let after = rest
        .trim_start()
        .strip_prefix('.')
        .ok_or("no closing `.`")?;
    let after = after.trim_start();
    if !(after.is_empty() || after.starts_with('#')) {
        return Err(format!("text after the closing `.`: `{after}`"));
    }
    Ok((subject, predicate, object))
}

/// An absolute `<iri>` and what follows it.
fn iri(s: &str) -> Result<(String, &str), String> {
    let s = s.trim_start();
    let (body, rest) = s
        .strip_prefix('<')
        .and_then(|x| x.split_once('>'))
        .ok_or_else(|| format!("expected an <IRI> at `{s}`"))?;
    let forbidden = |c: char| c <= ' ' || "<\"{}|^`\\".contains(c);
    if !body.contains(':') || body.contains(forbidden) {
        return Err(format!("not an absolute IRI: <{body}>"));
    }
    Ok((body.to_string(), rest))
}

fn object(s: &str) -> Result<(Term, &str), String> {
    let s = s.trim_start();
    let Some(body) = s.strip_prefix('"') else {
        return iri(s).map(|(i, rest)| (Term::iri(i), rest));
    };
    let (value, rest) = quoted(body)?;
    if let Some(after_at) = rest.strip_prefix('@') {
        let (tag, rest) = lang_tag(after_at)?;
        return Ok((Term::lang_string(value, tag), rest));
    }
    let (datatype, rest) = match rest.strip_prefix("^^") {
        Some(typed) => {
            let (dt, rest) = iri(typed)?;
            if dt == RDF_LANG_STRING {
                return Err("rdf:langString without a language tag".into());
            }
            (dt, rest)
        }
        None => (XSD_STRING.to_string(), rest),
    };
    Ok((Term::typed(value, datatype), rest))
}

/// An N-Triples 1.1 language tag after `@`: `[a-zA-Z]+ ('-' [a-zA-Z0-9]+)*`.
pub(super) fn lang_tag(s: &str) -> Result<(&str, &str), String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        i += 1;
    }
    if i == 0 {
        return Err("invalid language tag".into());
    }
    while i < bytes.len() && bytes[i] == b'-' {
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        if i == start {
            return Err("invalid language tag".into());
        }
    }
    if s[i..]
        .chars()
        .next()
        .is_some_and(|c| c.is_alphanumeric() || c == '_')
    {
        return Err("invalid language tag".into());
    }
    Ok((&s[..i], &s[i..]))
}

/// The unescaped literal after its opening quote, and what follows the closing one.
fn quoted(s: &str) -> Result<(String, &str), String> {
    let mut value = String::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Ok((value, &s[i + 1..])),
            '\\' => value.push(escape(&mut chars)?),
            _ => value.push(c),
        }
    }
    Err("unterminated literal".into())
}

fn escape(chars: &mut std::str::CharIndices<'_>) -> Result<char, String> {
    let (_, c) = chars.next().ok_or("unterminated escape")?;
    let digits = match c {
        't' => return Ok('\t'),
        'b' => return Ok('\u{8}'),
        'n' => return Ok('\n'),
        'r' => return Ok('\r'),
        'f' => return Ok('\u{c}'),
        '"' | '\'' | '\\' => return Ok(c),
        'u' => 4,
        'U' => 8,
        _ => return Err(format!("unknown escape `\\{c}`")),
    };
    let hex: String = chars.by_ref().take(digits).map(|(_, c)| c).collect();
    Some(hex.as_str())
        .filter(|h| h.len() == digits && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .and_then(|h| u32::from_str_radix(h, 16).ok())
        .and_then(char::from_u32)
        .ok_or_else(|| format!("bad escape `\\{c}{hex}`"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::rdf::escape_literal;

    const S: &str = "<urn:s> <urn:p> ";

    fn only(line: &str) -> Term {
        let graph = parse(line).expect("parsed");
        let object = graph.iter().next().expect("one triple").object.clone();
        object
    }

    #[test]
    fn what_the_writer_emits_reads_back_unchanged() {
        let mut graph = Graph::new();
        graph.insert("urn:s", "urn:p", Term::string("a \"b\"\n\r\t\\ é . > <"));
        graph.insert("urn:s", "urn:q", Term::integer(7));
        graph.insert("urn:s", "urn:r", Term::iri("urn:o"));
        graph.insert("urn:s", "urn:l1", Term::lang_string("chat", "fr"));
        graph.insert("urn:s", "urn:l2", Term::lang_string("color", "en-US"));
        let read = parse(&graph.to_ntriples()).expect("parsed");
        assert_eq!(read.to_ntriples(), graph.to_ntriples());
        assert!(escape_literal("\n").starts_with('\\'));
    }

    #[test]
    fn language_tagged_literals_parse_and_preserve_tag() {
        let fr = only(&format!("{S}\"chat\"@fr ."));
        assert_eq!(fr.lang(), Some("fr"));
        assert_eq!(fr.as_literal(), Some(("chat", RDF_LANG_STRING)));
        assert_eq!(fr.to_string(), "\"chat\"@fr");

        let us = only(&format!("{S}\"hello\"@en-US."));
        assert_eq!(us.lang(), Some("en-US"));
        assert_eq!(us.as_literal(), Some(("hello", RDF_LANG_STRING)));

        let g = parse(&format!("{S}\"a\"@en .\n{S}\"a\"@fr .\n")).expect("parsed");
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn comments_blank_lines_and_every_escape_are_read() {
        let graph = parse("# note\n\n<urn:s> <urn:p> <urn:o> . # trailing\n").expect("parsed");
        assert_eq!(graph.len(), 1);
        let escaped = only(&format!(
            "{S}\"\\t\\b\\n\\r\\f\\\"\\'\\\\\\u00e9\\U0001F600\"."
        ));
        assert_eq!(
            escaped.as_literal(),
            Some(("\t\u{8}\n\r\u{c}\"'\\é😀", XSD_STRING))
        );
    }

    #[test]
    fn anything_else_is_refused_with_its_line_number() {
        for (object, want) in [
            ("_:b .", "expected an <IRI>"),
            ("7 .", "expected an <IRI>"),
            ("<relative> .", "not an absolute IRI"),
            ("<urn:a b> .", "not an absolute IRI"),
            ("<urn:o>", "no closing"),
            ("<urn:o> . <urn:x>", "text after"),
            ("\"open .", "unterminated literal"),
            ("\"x\\", "unterminated escape"),
            ("\"\\q\" .", "unknown escape"),
            ("\"\\u+0e9\" .", "bad escape"),
            ("\"\\uD800\" .", "bad escape"),
            ("\"\\u12", "bad escape"),
            ("\"x\"@ .", "invalid language tag"),
            ("\"x\"@123 .", "invalid language tag"),
            ("\"x\"@en- .", "invalid language tag"),
            ("\"x\"@en_US .", "invalid language tag"),
            (
                "\"x\"^^<http://www.w3.org/1999/02/22-rdf-syntax-ns#langString> .",
                "without a language tag",
            ),
            ("\"x\"^^xsd:int .", "expected an <IRI>"),
        ] {
            let error = parse(&format!("# first\n{S}{object}\n")).expect_err(object);
            assert!(error.starts_with("line 2: "), "{object}: {error}");
            assert!(error.contains(want), "{object}: {error}");
        }
        assert!(parse("_:s <urn:p> <urn:o> .").is_err());
        assert!(parse("<urn:s> _:p <urn:o> .").is_err());
    }
}
