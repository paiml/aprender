//! `pv shacl validate --shapes S --data D` (aprender#8039): judge RDF data by SHACL shapes read from RDF. Both
//! are Turtle (`.ttl`) or N-Triples (`.nt`); several of each are read as one graph.
//!
//! Exit codes: 0 conforms; 1 does not (one line per result on stdout: severity, focus node, path, component,
//! message, shape, separated by tabs; a result of any severity counts); 2 not judged, a file that can not be read
//! or parsed, or data with a literal that is not judged; 3 nothing judged (no focus node in the whole run, or a shape
//! that is refused). Only 0 is a pass.

use std::io::Write;
use std::path::{Path, PathBuf};

use provable_contracts::ontology::rdf::{BlankAllocator, Graph};
use provable_contracts::ontology::shacl_rdf::{shapes_from_graph, unjudged_literal};
use provable_contracts::ontology::shapes::{validate, Report};
use provable_contracts::ontology::shapes_strict::unjudged_pair;
use provable_contracts::ontology::turtle_parse;

use super::rdf_nq::{file_iri, place};

/// Why there is no verdict: the exit code and what to say.
type Refused = (i32, String);

pub fn run(shapes: &[PathBuf], data: &[PathBuf]) -> Result<(), Box<dyn std::error::Error>> {
    let code = match judge(shapes, data).and_then(|report| print(&report)) {
        Ok(code) => code,
        Err((code, message)) => {
            eprintln!("error: {message}");
            code
        }
    };
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

fn judge(shapes: &[PathBuf], data: &[PathBuf]) -> Result<Report, Refused> {
    let mut blanks = BlankAllocator::new();
    let shapes_graph = load(shapes, &mut blanks)?;
    let data_graph = load(data, &mut blanks)?;
    if let Some(literal) = unjudged_literal(&data_graph) {
        let why =
            "white space round a value that is no string, NaN, a negative zero, a long year, over 9 digits of a second, or a datatype that is not read";
        return Err((
            2,
            format!("the data literal {literal} is not judged: {why}"),
        ));
    }
    let shapes = shapes_from_graph(&shapes_graph).map_err(|e| (3, e.to_string()))?;
    if let Some(literal) = unjudged_pair(&shapes_graph, &data_graph) {
        let why = "sh:lessThan orders numbers, strings, booleans, and dates and dateTimes that all name a time zone or all name none";
        return Err((
            2,
            format!("the data literal {literal} is not judged: {why}"),
        ));
    }
    let report = validate(&data_graph, &shapes);
    if report.focus_nodes_n == 0 {
        return Err((3, "nothing judged; no shape has a focus node".into()));
    }
    Ok(report)
}

/// The union of the files; blank nodes stay apart from file to file.
fn load(paths: &[PathBuf], blanks: &mut BlankAllocator) -> Result<Graph, Refused> {
    let mut union = Graph::new();
    for path in paths {
        let graph = read(path, blanks).map_err(|message| (2, message))?;
        if union.is_empty() {
            union = graph;
        } else {
            union.extend(&graph);
        }
    }
    Ok(union)
}

fn read(path: &Path, blanks: &mut BlankAllocator) -> Result<Graph, String> {
    let file = path.display().to_string();
    let named = |e: std::io::Error| format!("{file}: {e}");
    // N-Triples has no base, so a relative IRI in it is an error; Turtle resolves against the file as given
    // (a link is not followed), the same IRI `pv rdf nq` names the graph by
    let place = place(path).map_err(named)?;
    let base =
        match path.extension().and_then(std::ffi::OsStr::to_str) {
            Some("nt") => None,
            Some("ttl") => Some(file_iri(&place).ok_or_else(|| {
                format!("{file}: the path is not UTF-8, or has a control character")
            })?),
            _ => return Err(format!("{file}: neither a .ttl nor a .nt file")),
        };
    let text = std::fs::read_to_string(&place).map_err(named)?;
    turtle_parse::parse(&text, &file, base.as_deref(), blanks).map_err(|e| e.to_string())
}

/// One field of a result line: no tab or line break survives in it.
fn field(text: &str) -> String {
    text.replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

/// The results on stdout; 0 or 1. A report that can not be written is not a verdict.
fn print(report: &Report) -> Result<i32, Refused> {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let written = report
        .results
        .iter()
        .try_for_each(|r| {
            writeln!(
                out,
                "{:?}\t{}\t{}\t{}\t{}\t{}",
                r.severity,
                field(&r.focus),
                field(r.path.as_deref().unwrap_or("-")),
                r.component,
                field(&r.message),
                field(&r.shape)
            )
        })
        .and_then(|()| out.flush());
    written.map_err(|e| (2, format!("stdout: {e}")))?;
    Ok(i32::from(!report.results.is_empty()))
}
