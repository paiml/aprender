//! The one reader of RDF files (aprender#8039): `pv rdf nq` and `pv shacl validate` read every file with it, so
//! that what one of them refuses the other refuses too. A file is Turtle (`.ttl`) or N-Triples (`.nt`).
//!
//! What Apache Jena reads otherwise, or its two commands read each in their own way, is an error with a reason:
//! the forms of a path in [`place`], and in the text what [`turtle_parse::read`] refuses.

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io;
use std::path::{Component, Path, PathBuf};

use provable_contracts::ontology::rdf::{BlankAllocator, Graph};
use provable_contracts::ontology::turtle_parse::{self, Source, Texts};

/// The graph of the file at `path`, and the file's own `file://` IRI, which is the base of a Turtle file.
/// `texts` is the one thing in which the commands differ: a literal that is not valid for its datatype.
///
/// # Errors
/// `FILE: reason`, or `FILE:LINE:COL: reason` for something in the text.
pub fn read(
    path: &Path,
    texts: Texts,
    blanks: &mut BlankAllocator,
) -> Result<(Graph, String), String> {
    read_with_case(path, texts, blanks, false)
}

/// Like [`read`], but accepts `.ttl`/`.nt` extensions case-insensitively (e.g. `.TTL`, `.NT`).
pub fn read_any_case(
    path: &Path,
    texts: Texts,
    blanks: &mut BlankAllocator,
) -> Result<(Graph, String), String> {
    read_with_case(path, texts, blanks, true)
}

fn read_with_case(
    path: &Path,
    texts: Texts,
    blanks: &mut BlankAllocator,
    case_insensitive_ext: bool,
) -> Result<(Graph, String), String> {
    let name = path.display().to_string();
    let named = |why: String| format!("{name}: {why}");
    let place = place(path).map_err(named)?;
    let iri = file_iri(&place)
        .ok_or_else(|| named("the path is not UTF-8, or has a control character".into()))?;
    let ext = path.extension().and_then(OsStr::to_str).map(|s| {
        if case_insensitive_ext {
            s.to_ascii_lowercase()
        } else {
            s.to_owned()
        }
    });
    let source = match ext.as_deref() {
        Some("ttl") => Source::Turtle(Some(&iri)),
        Some("nt") => Source::NTriples,
        _ => return Err(named("neither a .ttl nor a .nt file".into())),
    };
    let text = std::fs::read_to_string(&place).map_err(|e| named(e.to_string()))?;
    let graph =
        turtle_parse::read(&text, &name, source, texts, blanks).map_err(|e| e.to_string())?;
    Ok((graph, iri))
}

/// The path to read and to name: absolute and without `..`.
///
/// Refused are a `/` at the end; a relative path that starts like an IRI (`b:c.ttl`); `#` and `%`, which only one
/// of Jena's commands takes for characters of a name; and a `..` behind a link, which is one folder to the system
/// and another by its text.
fn place(path: &Path) -> Result<PathBuf, String> {
    let text = path.to_string_lossy();
    if text.ends_with('/') {
        return Err("a `/` at the end".into());
    }
    if text.split('/').next().is_some_and(|s| s.contains(':')) {
        return Err("a name with `:` needs `./` before it".into());
    }
    let mut place = PathBuf::new();
    for part in std::path::absolute(path)
        .map_err(|e| e.to_string())?
        .components()
    {
        if part == Component::ParentDir {
            place.pop();
        } else {
            place.push(part);
        }
    }
    if place.to_string_lossy().contains(['#', '%']) {
        return Err("`#` or `%` in the path".into());
    }
    let real = |p: &Path| -> io::Result<PathBuf> { std::fs::canonicalize(p) };
    if real(path).map_err(|e| e.to_string())? != real(&place).map_err(|e| e.to_string())? {
        return Err("`..` behind a link".into());
    }
    Ok(place)
}

/// `file://` + a path from [`place`]; a character that Apache Jena encodes in a file name is `%XX`.
/// `None` for a path that is not UTF-8 or has a control character.
fn file_iri(path: &Path) -> Option<String> {
    let mut iri = String::from("file://");
    for c in path.to_str()?.chars() {
        if c.is_control() {
            return None;
        }
        if c == ' ' || "<>\"{}|^`\\?[]!$&'()*+,;=@".contains(c) {
            let _ = write!(iri, "%{:02X}", u32::from(c));
        } else {
            iri.push(c);
        }
    }
    Some(iri)
}
