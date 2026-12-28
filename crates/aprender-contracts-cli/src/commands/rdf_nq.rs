//! `pv rdf nq FILE...` (PVSHACL-001, #8039): Turtle in, N-Quads out, one line `S P O G .` per triple of each file,
//! G the file's own `<file://…>` IRI, which is also its base IRI. Literals are in N-Triples form with their
//! datatype (`xsd:string` bare); blank node labels are distinct per file; a file's lines are a set, in one order.
//!
//! A file is read with `parse_strict`: a bad IRI or an ill-typed literal refuses it, as a parse error does.
//!
//! Exit 0 every file written, 1 a file that cannot be read or parsed (named on stderr, with line and column), 2
//! the output could not be written. Only 0 means the output is complete.

use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

use provable_contracts::ontology::rdf::{escape_literal, BlankAllocator, Graph, Term, XSD_STRING};
use provable_contracts::ontology::turtle_parse::parse_strict;

pub fn run(files: &[PathBuf]) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::with_capacity(1 << 16, io::stdout().lock());
    let mut blanks = BlankAllocator::new();
    let mut lines = String::new();
    for file in files {
        let (graph, iri) = match load(file, &mut blanks) {
            Ok(loaded) => loaded,
            Err(message) => {
                eprintln!("error: {message}");
                // What was written so far stays; the exit code says it is not all.
                let _ = out.flush();
                std::process::exit(1);
            }
        };
        lines.clear();
        quads(&graph, &iri, &mut lines);
        written(out.write_all(lines.as_bytes()));
    }
    written(out.flush());
    Ok(())
}

/// A failed or short write must never look like success.
fn written(result: io::Result<()>) {
    if let Err(error) = result {
        eprintln!("error: cannot write the output: {error}");
        std::process::exit(2);
    }
}

fn load(file: &Path, blanks: &mut BlankAllocator) -> Result<(Graph, String), String> {
    let name = file.display().to_string();
    let named = |e: io::Error| format!("{name}: {e}");
    if file.extension() != Some("ttl".as_ref()) {
        return Err(format!("{name}: not a .ttl file"));
    }
    let place = place(file).map_err(named)?;
    let iri = file_iri(&place)
        .ok_or_else(|| format!("{name}: the path is not UTF-8, or has a control character"))?;
    let text = std::fs::read_to_string(&place).map_err(named)?;
    let graph = parse_strict(&text, &name, Some(&iri), blanks).map_err(|e| e.to_string())?;
    Ok((graph, iri))
}

/// The path to read and to name: absolute, and `..` takes back the name before it, also where that is a link, as
/// Apache Jena does. Otherwise one file could be read under the name of another.
pub(crate) fn place(path: &Path) -> io::Result<PathBuf> {
    let mut place = PathBuf::new();
    for part in std::path::absolute(path)?.components() {
        if part == Component::ParentDir {
            place.pop();
        } else {
            place.push(part);
        }
    }
    Ok(place)
}

/// `file://` + a path from [`place`]; a character that Apache Jena encodes in a file name is `%XX`.
/// `None` for a path that is not UTF-8 or has a control character.
pub(crate) fn file_iri(path: &Path) -> Option<String> {
    let mut iri = String::from("file://");
    for c in path.to_str()?.chars() {
        if c.is_control() {
            return None;
        }
        if c == ' ' || "<>\"{}|^`\\%#?[]!$&'()*+,;=@".contains(c) {
            let _ = write!(iri, "%{:02X}", u32::from(c));
        } else {
            iri.push(c);
        }
    }
    Some(iri)
}

fn quads(graph: &Graph, iri: &str, out: &mut String) {
    for t in graph.iter() {
        term(&t.subject, out);
        let _ = write!(out, " <{}> ", t.predicate);
        term(&t.object, out);
        let _ = writeln!(out, " <{iri}> .");
    }
}

/// One term in N-Triples form, so a quad is one line; a form feed is written `\f`.
fn term(term: &Term, out: &mut String) {
    let Term::Literal { value, datatype } = term else {
        let _ = write!(out, "{term}");
        return;
    };
    let _ = write!(out, "\"{}\"", escape_literal(value).replace('\u{c}', "\\f"));
    if datatype != XSD_STRING {
        let _ = write!(out, "^^<{datatype}>");
    }
}
