//! Expanded N-Triples RDF emitter (`https://paiml.com/sim#`) with zero blank nodes.

use crate::manifest::SimManifest;
use std::fmt::Write as _;

/// Canonical simulation ontology IRI namespace.
pub const SIM_NS: &str = "https://paiml.com/sim#";

const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const XSD_STRING: &str = "http://www.w3.org/2001/XMLSchema#string";
const XSD_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";

/// Emit deterministic N-Triples for a `SimManifest` with expanded `https://paiml.com/sim#`
/// IRIs and zero blank nodes, suitable for `pv shape-validate`.
#[must_use]
pub fn emit_rdf_nt(manifest: &SimManifest) -> String {
    let mut out = String::new();
    let root = format!("{SIM_NS}spec/{}", manifest.id);

    emit_iri(&mut out, &root, RDF_TYPE, &format!("{SIM_NS}SimManifest"));
    emit_str(
        &mut out,
        &root,
        &format!("{SIM_NS}sim_version"),
        &manifest.sim_version,
    );
    emit_str(
        &mut out,
        &root,
        &format!("{SIM_NS}kind"),
        manifest.kind.as_str(),
    );
    emit_str(&mut out, &root, &format!("{SIM_NS}id"), &manifest.id);
    emit_str(&mut out, &root, &format!("{SIM_NS}title"), &manifest.title);
    emit_int(
        &mut out,
        &root,
        &format!("{SIM_NS}seed"),
        manifest.seed as i128,
    );

    let integ = format!("{root}/integrator");
    emit_iri(&mut out, &root, &format!("{SIM_NS}integrator"), &integ);
    emit_iri(&mut out, &integ, RDF_TYPE, &format!("{SIM_NS}Integrator"));
    emit_str(
        &mut out,
        &integ,
        &format!("{SIM_NS}method"),
        manifest.integrator.method.as_str(),
    );
    emit_int(
        &mut out,
        &integ,
        &format!("{SIM_NS}dt_ns"),
        i128::from(manifest.integrator.dt_ns),
    );
    emit_int(
        &mut out,
        &integ,
        &format!("{SIM_NS}max_substeps"),
        i128::from(manifest.integrator.max_substeps),
    );

    for (name, param) in &manifest.parameters {
        let p_iri = format!("{root}/param/{name}");
        emit_iri(&mut out, &root, &format!("{SIM_NS}parameter"), &p_iri);
        emit_iri(&mut out, &p_iri, RDF_TYPE, &format!("{SIM_NS}Parameter"));
        emit_str(&mut out, &p_iri, &format!("{SIM_NS}id"), name);
        emit_str(&mut out, &p_iri, &format!("{SIM_NS}unit"), &param.unit);
    }

    for contract in &manifest.contracts {
        let c_iri = format!("{root}/contract/{}", contract.id);
        emit_iri(&mut out, &root, &format!("{SIM_NS}contract"), &c_iri);
        emit_iri(&mut out, &c_iri, RDF_TYPE, &format!("{SIM_NS}Contract"));
        emit_str(&mut out, &c_iri, &format!("{SIM_NS}id"), &contract.id);
        emit_str(
            &mut out,
            &c_iri,
            &format!("{SIM_NS}kind"),
            contract.kind.as_str(),
        );
        emit_str(&mut out, &c_iri, &format!("{SIM_NS}expr"), &contract.expr);
    }

    out
}

fn emit_iri(out: &mut String, s: &str, p: &str, o: &str) {
    let _ = writeln!(out, "<{s}> <{p}> <{o}> .");
}

fn emit_str(out: &mut String, s: &str, p: &str, val: &str) {
    let escaped = escape_nt(val);
    let _ = writeln!(out, "<{s}> <{p}> \"{escaped}\"^^<{XSD_STRING}> .");
}

fn emit_int(out: &mut String, s: &str, p: &str, val: i128) {
    let _ = writeln!(out, "<{s}> <{p}> \"{val}\"^^<{XSD_INTEGER}> .");
}

fn escape_nt(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}
