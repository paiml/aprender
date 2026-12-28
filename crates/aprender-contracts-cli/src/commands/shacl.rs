//! `pv shacl validate --shapes S --data D` (aprender#8039): judge RDF data by SHACL shapes read from RDF. Both
//! are Turtle (`.ttl`) or N-Triples (`.nt`); several of each are read as one graph.
//!
//! Exit codes: 0 conforms; 1 does not (one line per result on stdout: severity, focus node, path, component,
//! message, shape, separated by tabs; a result of any severity counts); 2 not judged, a file that can not be read
//! or parsed, or data with a literal that is not judged; 3 nothing judged (no focus node in the whole run, or a shape
//! that is refused). Only 0 is a pass.

use std::io::Write;
use std::path::PathBuf;

use provable_contracts::ontology::rdf::{BlankAllocator, Graph};
use provable_contracts::ontology::shacl_rdf::shapes_from_graph;
use provable_contracts::ontology::shacl_unjudged::{unjudged_literal, unjudged_pair};
use provable_contracts::ontology::shapes::{validate, Report};
use provable_contracts::ontology::turtle_parse::Texts;

use super::rdf_file;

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
        // a text that is not valid for its datatype is read: `sh:datatype` judges it
        let (graph, _) = rdf_file::read(path, Texts::Any, blanks).map_err(|why| (2, why))?;
        if union.is_empty() {
            union = graph;
        } else {
            union.extend(&graph);
        }
    }
    Ok(union)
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
