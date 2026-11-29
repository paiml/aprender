//! aprender#7561 — read an N-Triples data graph, for `pv shape-validate`. Strict, because a line read wrongly
//! can turn a refusal into a pass: absolute IRIs and literals only, and anything else names its line. Blank nodes
//! are refused, as the writer never emits one ([`crate::ontology::rdf`]).

use crate::ontology::rdf::{Graph, Term, XSD_STRING};
use crate::ontology::shapes::RDF_NS;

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
    let (datatype, rest) = if let Some(typed) = rest.strip_prefix("^^") {
        iri(typed)?
    } else if let Some(tag) = rest.strip_prefix('@') {
        let end = tag
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
            .unwrap_or(tag.len());
        if end == 0 {
            return Err("empty language tag".into());
        }
        (format!("{RDF_NS}langString"), &tag[end..])
    } else {
        (XSD_STRING.to_string(), rest)
    };
    Ok((Term::Literal { value, datatype }, rest))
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
        let read = parse(&graph.to_ntriples()).expect("parsed");
        assert_eq!(read.to_ntriples(), graph.to_ntriples());
        assert!(escape_literal("\n").starts_with('\\'));
    }

    #[test]
    fn comments_blank_lines_tags_and_every_escape_are_read() {
        let graph = parse("# note\n\n<urn:s> <urn:p> <urn:o> . # trailing\n").expect("parsed");
        assert_eq!(graph.len(), 1);
        let tagged = only(&format!("{S}\"chat\"@fr-CA ."));
        assert_eq!(
            tagged.as_literal(),
            Some(("chat", format!("{RDF_NS}langString").as_str()))
        );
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
            ("\"x\"@ .", "empty language tag"),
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
