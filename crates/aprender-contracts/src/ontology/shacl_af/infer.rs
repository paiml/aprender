//! PVSHACL-002 Phase 3 PR-2 — Stratified SHACL-AF inference engine (`--single-pass` & `--fixpoint`)
//! with canonical BLAKE3 DAG blank-node derivation and deterministic SHA-256 `InferReceipt`.
//!
//! Zero `HashMap`/`HashSet`, zero `unsafe`, zero `.unwrap()`/`.expect()` in production code.

use crate::ontology::index::TripleIndex;
use crate::ontology::rdf::{escape_literal, Term, Triple, RDF_TYPE};
use crate::ontology::shacl_af::ast::{
    canonical_dag_bnode, AfDocument, AfError, AfRefusalKind, RuleBody,
};
use crate::ontology::shacl_af::eval::{
    eval_node_expr, node_conforms_to_shape, resolve_all_focus_nodes, AfEvalBudget, AfEvalEnv,
    EffectiveIndex,
};
use crate::ontology::shacl_af::stratify::{StratifiedAfProgram, StratifiedRule, StratumKind};
use crate::ontology::shacl_parse_rdf::RdfShapeGraph;
use crate::ontology::sparql::eval::{eval_select_budgeted, BindingRow};
use crate::ontology::sparql::parse::{parse_sparql_with_prefixes, ParsedQuery};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// Inference execution mode (PVSHACL-002 F15).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferMode {
    /// W3C SHACL-AF §4.2 single-pass inference (1:1 comparable to Apache Jena 5.6.0 `shacl infer`).
    SinglePass,
    /// SHACL 1.2 stratified fixpoint (single-pass for DAG strata, semi-naive fixpoint for recursive SCCs).
    Fixpoint,
}

impl InferMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SinglePass => "single-pass",
            Self::Fixpoint => "fixpoint",
        }
    }
}

/// Deterministic cross-arch inference receipt (PVSHACL-002 F9).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferReceipt {
    pub mode: String,
    pub strata_executed: usize,
    pub iterations_per_stratum: Vec<usize>,
    pub rules_fired: usize,
    pub derived_triples_count: usize,
    pub steps_used: usize,
    pub derived_ntriples_sha256: String,
    pub combined_ntriples_sha256: String,
}

/// Output of [`run_af_inference`]: canonical derived triples, canonical N-Triples, and receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InferOutput {
    pub derived_triples: BTreeSet<Triple>,
    pub derived_ntriples: String,
    pub combined_ntriples: String,
    pub receipt: InferReceipt,
}

fn format_term_nt(t: &Term, bnode_labels: &BTreeMap<u32, String>) -> String {
    match t {
        Term::Iri(iri) => format!("<{iri}>"),
        Term::Blank(id) => match bnode_labels.get(id) {
            Some(lbl) => format!("_:{lbl}"),
            None => format!("_:b{id}"),
        },
        Term::Literal {
            value,
            datatype,
            lang,
        } => {
            let esc = escape_literal(value);
            match lang {
                Some(l) => format!("\"{esc}\"@{l}"),
                None => format!("\"{esc}\"^^<{datatype}>"),
            }
        }
    }
}

fn serialize_ntriples<'a>(
    triples: impl IntoIterator<Item = &'a Triple>,
    bnode_labels: &BTreeMap<u32, String>,
) -> String {
    let mut lines: Vec<String> = triples
        .into_iter()
        .map(|t| {
            format!(
                "{} <{}> {} .\n",
                format_term_nt(&t.subject, bnode_labels),
                t.predicate,
                format_term_nt(&t.object, bnode_labels)
            )
        })
        .collect();
    lines.sort();
    lines.dedup();
    lines.concat()
}

fn sha256_hex(s: &str) -> String {
    let digest = Sha256::digest(s.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn merge_inline_prefixes(src: &str, base: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut map = base.clone();
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 6 && trimmed[..6].eq_ignore_ascii_case("PREFIX") {
            if let Some((pfx, iri_part)) = trimmed[6..].trim().split_once(':') {
                if let (Some(lt), Some(gt)) = (iri_part.find('<'), iri_part.find('>')) {
                    if lt < gt {
                        map.insert(pfx.trim().to_owned(), iri_part[lt + 1..gt].to_owned());
                    }
                }
            }
        }
    }
    map
}

fn extract_braced_block(src: &str, keyword: &str) -> Option<String> {
    let upper = src.to_ascii_uppercase();
    let kw_pos = upper.find(keyword)?;
    let abs_open = kw_pos + keyword.len() + src[kw_pos + keyword.len()..].find('{')?;
    let mut depth = 0usize;
    for (rel, ch) in src[abs_open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(src[abs_open + 1..abs_open + rel].to_owned());
                }
            }
            _ => {}
        }
    }
    None
}

fn split_template_stmts(template: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_iri = false;
    let mut in_str = false;
    for (idx, ch) in template.char_indices() {
        if in_str {
            if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if in_iri {
            if ch == '>' {
                in_iri = false;
            }
            continue;
        }
        match ch {
            '<' => in_iri = true,
            '"' => in_str = true,
            '.' | '\n' => {
                out.push(&template[start..idx]);
                start = idx + ch.len_utf8();
            }
            _ => {}
        }
    }
    if start < template.len() {
        out.push(&template[start..]);
    }
    out
}

fn instantiate_template_term(
    tok: &str,
    row: &BindingRow,
    prefixes: &BTreeMap<String, String>,
    rule_iri: &str,
    stratum: usize,
    bnode_labels: &mut BTreeMap<u32, String>,
) -> Option<Term> {
    let t = tok.trim_end_matches(['.', ';', ',']);
    if t == "a" {
        return Some(Term::iri(RDF_TYPE));
    }
    if let Some(var) = t.strip_prefix('?').or_else(|| t.strip_prefix('$')) {
        return row.get(var).cloned();
    }
    if let Some(slot) = t.strip_prefix("_:") {
        let bn = canonical_dag_bnode(rule_iri, stratum, row, slot);
        bnode_labels.insert(bn.id, bn.label.clone());
        return Some(bn.to_term());
    }
    if let Some(inner) = t.strip_prefix('<').and_then(|s| s.strip_suffix('>')) {
        return Some(Term::iri(inner));
    }
    if let Some((pfx, local)) = t.split_once(':') {
        return prefixes
            .get(pfx)
            .map(|ns| Term::iri(format!("{ns}{local}")));
    }
    None
}

fn conditions_satisfied(
    env: &AfEvalEnv<'_>,
    conditions: &[Term],
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<bool, AfError> {
    for cond in conditions {
        if !node_conforms_to_shape(env, cond, focus, budget)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn fire_triple_rule(
    env: &AfEvalEnv<'_>,
    subject: &crate::ontology::shacl_af::ast::NodeExpr,
    predicate: &crate::ontology::shacl_af::ast::NodeExpr,
    object: &crate::ontology::shacl_af::ast::NodeExpr,
    focus: &Term,
    budget: &mut AfEvalBudget,
) -> Result<Vec<Triple>, AfError> {
    let ss = eval_node_expr(env, subject, focus, budget)?;
    let ps = eval_node_expr(env, predicate, focus, budget)?;
    let os = eval_node_expr(env, object, focus, budget)?;
    let mut out = Vec::new();
    for s in &ss {
        if matches!(s, Term::Literal { .. }) {
            continue;
        }
        for p in &ps {
            let Some(p_iri) = p.as_iri() else {
                continue;
            };
            for o in &os {
                out.push(Triple {
                    subject: s.clone(),
                    predicate: p_iri.to_owned(),
                    object: o.clone(),
                });
            }
        }
    }
    Ok(out)
}

fn instantiate_construct_stmt(
    raw_stmt: &str,
    row: &BindingRow,
    prefixes: &BTreeMap<String, String>,
    rule_iri: &str,
    stratum: usize,
    bnode_labels: &mut BTreeMap<u32, String>,
) -> Option<Triple> {
    let tokens: Vec<&str> = raw_stmt.split_whitespace().collect();
    if tokens.len() < 3 {
        return None;
    }
    let s = instantiate_template_term(tokens[0], row, prefixes, rule_iri, stratum, bnode_labels)?;
    let p = instantiate_template_term(tokens[1], row, prefixes, rule_iri, stratum, bnode_labels)?;
    let o = instantiate_template_term(tokens[2], row, prefixes, rule_iri, stratum, bnode_labels)?;
    if matches!(s, Term::Literal { .. }) {
        return None;
    }
    let p_iri = p.as_iri()?;
    Some(Triple {
        subject: s,
        predicate: p_iri.to_owned(),
        object: o,
    })
}

fn skip_quoted(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, quote: char) {
    while let Some(nc) = chars.next() {
        if nc == '\\' {
            let _ = chars.next();
        } else if nc == quote {
            break;
        }
    }
}

fn skip_iri(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    for nc in chars.by_ref() {
        if nc == '>' {
            break;
        }
    }
}

fn read_var_name(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> String {
    let mut name = String::new();
    while let Some(&nc) = chars.peek() {
        if nc.is_ascii_alphanumeric() || nc == '_' {
            name.push(nc);
            let _ = chars.next();
        } else {
            break;
        }
    }
    name
}

fn scan_vars_into(src: &str, vars: &mut BTreeSet<String>) {
    let mut chars = src.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' | '\'' => skip_quoted(&mut chars, c),
            '<' => skip_iri(&mut chars),
            '?' | '$' => {
                let name = read_var_name(&mut chars);
                if !name.is_empty() {
                    vars.insert(name);
                }
            }
            _ => {}
        }
    }
}

fn collect_projected_vars(template: &str, where_body: &str) -> String {
    let mut vars = BTreeSet::new();
    scan_vars_into(template, &mut vars);
    scan_vars_into(where_body, &mut vars);
    if vars.is_empty() {
        vars.insert("this".to_owned());
    }
    vars.into_iter()
        .map(|v| format!("?{v}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn fire_sparql_rule(
    env: &AfEvalEnv<'_>,
    sr: &StratifiedRule,
    construct: &str,
    prefixes: &BTreeMap<String, String>,
    focus: &Term,
    budget: &mut AfEvalBudget,
    bnode_labels: &mut BTreeMap<u32, String>,
) -> Result<Vec<Triple>, AfError> {
    let all_prefixes = merge_inline_prefixes(construct, prefixes);
    let template = extract_braced_block(construct, "CONSTRUCT").ok_or_else(|| {
        AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("rule {} missing CONSTRUCT template", sr.rule.id),
        )
    })?;
    let where_body = extract_braced_block(construct, "WHERE").ok_or_else(|| {
        AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("rule {} missing WHERE body", sr.rule.id),
        )
    })?;
    let vars = collect_projected_vars(&template, &where_body);
    let select_src = format!("SELECT {vars} WHERE {{ {where_body} }}");
    let parsed = parse_sparql_with_prefixes(&select_src, &all_prefixes).map_err(|e| {
        AfError::new(
            AfRefusalKind::ForbiddenSparqlConstruct,
            format!("rule {} WHERE parse failed: {e}", sr.rule.id),
        )
    })?;
    let ParsedQuery::Select(q) = parsed else {
        return Ok(Vec::new());
    };
    let idx = env.eff.to_triple_index();
    let mut pre = BindingRow::new();
    pre.insert("this".to_owned(), focus.clone());
    let mut rem = budget.remaining_steps();
    let rows = eval_select_budgeted(&idx, &q, &pre, &mut rem).map_err(|e| {
        AfError::new(
            AfRefusalKind::BudgetExhausted,
            format!("rule {} WHERE eval failed: {e}", sr.rule.id),
        )
    })?;
    budget.steps_used = budget.max_steps.saturating_sub(rem);

    let rule_iri = sr.rule.id.to_string();
    let mut out = Vec::new();
    for row in &rows {
        for raw_stmt in split_template_stmts(&template) {
            if let Some(t) = instantiate_construct_stmt(
                raw_stmt,
                row,
                &all_prefixes,
                &rule_iri,
                sr.stratum,
                bnode_labels,
            ) {
                out.push(t);
            }
        }
    }
    Ok(out)
}

fn fire_single_rule(
    eff: &EffectiveIndex<'_>,
    shapes_idx: &TripleIndex,
    shapes: &RdfShapeGraph,
    doc: &AfDocument,
    sr: &StratifiedRule,
    budget: &mut AfEvalBudget,
    bnode_labels: &mut BTreeMap<u32, String>,
) -> Result<(Vec<Triple>, usize), AfError> {
    let env = AfEvalEnv {
        eff,
        shapes_idx,
        shapes,
        doc,
    };
    let mut produced = Vec::new();
    let mut fired = 0usize;
    let focus_nodes = resolve_all_focus_nodes(&env, &sr.rule.owning_shape, budget)?;
    for focus in &focus_nodes {
        if !conditions_satisfied(&env, &sr.rule.conditions, focus, budget)? {
            continue;
        }
        let triples = match &sr.rule.body {
            RuleBody::TripleRule {
                subject,
                predicate,
                object,
            } => fire_triple_rule(&env, subject, predicate, object, focus, budget)?,
            RuleBody::SparqlRule {
                construct,
                prefixes,
            } => fire_sparql_rule(&env, sr, construct, prefixes, focus, budget, bnode_labels)?,
        };
        if !triples.is_empty() {
            fired += 1;
            produced.extend(triples);
        }
    }
    Ok((produced, fired))
}

fn execute_one_stratum_pass(
    eff: &EffectiveIndex<'_>,
    shapes_idx: &TripleIndex,
    shapes: &RdfShapeGraph,
    doc: &AfDocument,
    rules: &[&StratifiedRule],
    budget: &mut AfEvalBudget,
    bnode_labels: &mut BTreeMap<u32, String>,
) -> Result<(Vec<Triple>, usize), AfError> {
    let mut produced = Vec::new();
    let mut fired = 0usize;
    for sr in rules {
        let (triples, rule_fired) =
            fire_single_rule(eff, shapes_idx, shapes, doc, sr, budget, bnode_labels)?;
        fired += rule_fired;
        produced.extend(triples);
    }
    Ok((produced, fired))
}

fn execute_dag_stratum_pass(
    eff: &mut EffectiveIndex<'_>,
    shapes_idx: &TripleIndex,
    shapes: &RdfShapeGraph,
    doc: &AfDocument,
    rules: &[&StratifiedRule],
    budget: &mut AfEvalBudget,
    bnode_labels: &mut BTreeMap<u32, String>,
) -> Result<(usize, usize), AfError> {
    let mut new_count = 0usize;
    let mut fired = 0usize;
    for sr in rules {
        let (triples, rule_fired) =
            fire_single_rule(eff, shapes_idx, shapes, doc, sr, budget, bnode_labels)?;
        fired += rule_fired;
        new_count += apply_stratum_batch(eff, triples, budget)?;
    }
    Ok((new_count, fired))
}

fn apply_stratum_batch(
    eff: &mut EffectiveIndex<'_>,
    batch: Vec<Triple>,
    budget: &AfEvalBudget,
) -> Result<usize, AfError> {
    let mut new_count = 0usize;
    for t in batch {
        if eff.insert_derived(t) {
            new_count += 1;
            budget.check_derived_limit(eff.derived().len())?;
        }
    }
    Ok(new_count)
}

#[allow(clippy::too_many_arguments)]
fn run_stratum_loop(
    stratum_idx: usize,
    kind: StratumKind,
    mode: InferMode,
    eff: &mut EffectiveIndex<'_>,
    shapes_idx: &TripleIndex,
    shapes: &RdfShapeGraph,
    doc: &AfDocument,
    rules: &[&StratifiedRule],
    budget: &mut AfEvalBudget,
    bnode_labels: &mut BTreeMap<u32, String>,
) -> Result<(usize, usize), AfError> {
    let is_fixpoint = mode == InferMode::Fixpoint;
    let max_iters = if is_fixpoint {
        budget.max_iterations_per_stratum
    } else {
        1
    };
    let mut iters = 0usize;
    let mut total_fired = 0usize;
    loop {
        iters += 1;
        let (new_count, fired) = if kind == StratumKind::Dag {
            execute_dag_stratum_pass(eff, shapes_idx, shapes, doc, rules, budget, bnode_labels)?
        } else {
            let (batch, f) = execute_one_stratum_pass(
                eff,
                shapes_idx,
                shapes,
                doc,
                rules,
                budget,
                bnode_labels,
            )?;
            (apply_stratum_batch(eff, batch, budget)?, f)
        };
        total_fired += fired;
        if new_count == 0 {
            return Ok((iters, total_fired));
        }
        if iters >= max_iters {
            if is_fixpoint {
                return Err(AfError::new(
                    AfRefusalKind::BudgetExhausted,
                    format!("stratum {stratum_idx} did not converge within {max_iters} iterations"),
                ));
            }
            return Ok((iters, total_fired));
        }
    }
}

/// Execute a statically stratified [`StratifiedAfProgram`] against `base_idx` under `mode` and `budget`.
///
/// # Errors
/// Returns [`AfError`] with [`AfRefusalKind::BudgetExhausted`] (exit `3`) on any budget limit breach.
pub fn run_af_inference(
    base_idx: &TripleIndex,
    shapes_idx: &TripleIndex,
    shapes: &RdfShapeGraph,
    program: &StratifiedAfProgram,
    doc: &AfDocument,
    mode: InferMode,
    budget: &mut AfEvalBudget,
) -> Result<InferOutput, AfError> {
    let mut eff = EffectiveIndex::new(base_idx);
    let mut bnode_labels: BTreeMap<u32, String> = BTreeMap::new();
    let mut iterations_per_stratum = Vec::with_capacity(program.strata_count);
    let mut rules_fired = 0usize;

    for s in 0..program.strata_count {
        let stratum_rules: Vec<&StratifiedRule> =
            program.rules.iter().filter(|r| r.stratum == s).collect();
        let kind = program
            .stratum_kinds
            .get(s)
            .copied()
            .unwrap_or(StratumKind::Dag);
        let (iters, fired) = run_stratum_loop(
            s,
            kind,
            mode,
            &mut eff,
            shapes_idx,
            shapes,
            doc,
            &stratum_rules,
            budget,
            &mut bnode_labels,
        )?;
        iterations_per_stratum.push(iters);
        rules_fired += fired;
    }

    let derived_triples = eff.derived().clone();
    let derived_ntriples = serialize_ntriples(derived_triples.iter(), &bnode_labels);
    let combined_ntriples = serialize_ntriples(
        base_idx.triples().iter().chain(derived_triples.iter()),
        &bnode_labels,
    );
    let receipt = InferReceipt {
        mode: mode.as_str().to_owned(),
        strata_executed: program.strata_count,
        iterations_per_stratum,
        rules_fired,
        derived_triples_count: derived_triples.len(),
        steps_used: budget.steps_used,
        derived_ntriples_sha256: sha256_hex(&derived_ntriples),
        combined_ntriples_sha256: sha256_hex(&combined_ntriples),
    };
    Ok(InferOutput {
        derived_triples,
        derived_ntriples,
        combined_ntriples,
        receipt,
    })
}
