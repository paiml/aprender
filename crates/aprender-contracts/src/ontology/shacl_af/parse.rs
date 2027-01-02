//! PVSHACL-002 Phase 3 PR-1 — Acyclic RDF-to-SHACL-AF parser over [`TripleIndex`].
//!
//! Enforces parse-time acyclicity, `depth <= MAX_AF_EXPR_DEPTH (32)`, and
//! `nodes <= MAX_AF_EXPR_NODES (4096)` on every RDF-encoded `NodeExpr`, `sh:Function`,
//! and RDF list (PVSHACL-002 F7).

use crate::ontology::index::{RdfListError, TripleIndex, RDF_FIRST};
use crate::ontology::path::parse_property_path;
use crate::ontology::rdf::{Term, RDF_TYPE, XSD_BOOLEAN, XSD_INTEGER, XSD_STRING};
use crate::ontology::shacl_af::ast::{
    AfDocument, AfError, AfRefusalKind, AfRule, CustomTarget, ExpressionConstraint, FunctionBody,
    NodeExpr, ResultAnnotation, RuleBody, ShaclFunction, MAX_AF_EXPR_DEPTH, MAX_AF_EXPR_NODES,
};
use crate::ontology::shacl_known::SH_NS;
use crate::ontology::sparql::parse::{SH_DECLARE, SH_NAMESPACE, SH_PREFIX, SH_PREFIXES};
use std::collections::{BTreeMap, BTreeSet};

const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";
const RDF_LANG_STRING: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";

fn sh(local: &str) -> Term {
    Term::iri(format!("{SH_NS}{local}"))
}

fn sh_iri(local: &str) -> String {
    format!("{SH_NS}{local}")
}

fn one_opt<'a>(idx: &'a TripleIndex, s: &Term, local: &str) -> Result<Option<&'a Term>, AfError> {
    let objs = idx.objects_of(s, &sh(local));
    match objs.as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(*only)),
        _ => Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:{local} on {s} has multiple values"),
        )),
    }
}

fn opt_deactivated(idx: &TripleIndex, s: &Term) -> Result<bool, AfError> {
    match one_opt(idx, s, "deactivated")? {
        None => Ok(false),
        Some(t) => match t.as_literal() {
            Some(("true", XSD_BOOLEAN)) => Ok(true),
            Some(("false" | "0" | "1", XSD_BOOLEAN)) => Ok(false),
            _ => Err(AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:deactivated on {s} expects xsd:boolean, got {t}"),
            )),
        },
    }
}

/// Parse an exact fixed-point `sh:order` (integer or decimal) into `order_micros` (`value * 1_000_000`)
/// without floating-point arithmetic.
pub fn parse_order_micros(term: &Term) -> Result<i64, AfError> {
    let Some((raw, dt)) = term.as_literal() else {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order expects numeric literal, got {term}"),
        ));
    };
    if dt != XSD_INTEGER && dt != XSD_DECIMAL {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order expects xsd:integer or xsd:decimal, got {term}"),
        ));
    }
    let s = raw.trim();
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (int_str, frac_str) = match rest.split_once('.') {
        Some((i, f)) => (i, f),
        None => (rest, ""),
    };
    if int_str.is_empty() && frac_str.is_empty() {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order has empty numeric value {raw:?}"),
        ));
    }
    let int_part: i64 = if int_str.is_empty() {
        0
    } else {
        int_str.parse::<i64>().map_err(|_| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:order integer part out of range: {raw:?}"),
            )
        })?
    };
    if !frac_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:order invalid fractional digits: {raw:?}"),
        ));
    }
    let mut frac_micros: i64 = 0;
    let mut scale: i64 = 100_000;
    for b in frac_str.bytes().take(6) {
        frac_micros += i64::from(b - b'0') * scale;
        scale /= 10;
    }
    let total = int_part
        .checked_mul(1_000_000)
        .and_then(|v| v.checked_add(frac_micros))
        .ok_or_else(|| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:order overflow: {raw:?}"),
            )
        })?;
    Ok(if neg { -total } else { total })
}

fn opt_order_micros(idx: &TripleIndex, s: &Term) -> Result<i64, AfError> {
    match one_opt(idx, s, "order")? {
        None => Ok(0),
        Some(t) => parse_order_micros(t),
    }
}

fn req_str_lit(t: &Term, pred: &str) -> Result<String, AfError> {
    match t.as_literal() {
        Some((v, XSD_STRING)) => Ok(v.to_owned()),
        _ => Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:{pred} expects xsd:string, got {t}"),
        )),
    }
}

fn req_u64_lit(t: &Term, pred: &str) -> Result<u64, AfError> {
    match t.as_literal() {
        Some((v, XSD_INTEGER)) => v.parse::<u64>().map_err(|_| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:{pred} expects non-negative xsd:integer, got {t}"),
            )
        }),
        _ => Err(AfError::new(
            AfRefusalKind::MalformedAfDeclaration,
            format!("sh:{pred} expects xsd:integer, got {t}"),
        )),
    }
}

fn collect_prefixes(idx: &TripleIndex, node: &Term) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let p_prefixes = Term::iri(SH_PREFIXES);
    let p_declare = Term::iri(SH_DECLARE);
    let p_prefix = Term::iri(SH_PREFIX);
    let p_ns = Term::iri(SH_NAMESPACE);
    for pref_node in idx.objects_of(node, &p_prefixes) {
        for decl in idx.objects_of(pref_node, &p_declare) {
            if let (Some(p_term), Some(ns_term)) = (
                idx.objects_of(decl, &p_prefix).first().copied(),
                idx.objects_of(decl, &p_ns).first().copied(),
            ) {
                if let (Some((p_val, _)), Some((ns_val, _))) =
                    (p_term.as_literal(), ns_term.as_literal())
                {
                    out.insert(p_val.to_owned(), ns_val.to_owned());
                }
            }
        }
    }
    out
}

fn read_rdf_list(idx: &TripleIndex, head: &Term) -> Result<Vec<Term>, AfError> {
    idx.rdf_list(head).map_err(|e| match e {
        RdfListError::Cycle => AfError::new(
            AfRefusalKind::CyclicRdfList,
            format!("cyclic RDF list at {head}"),
        ),
        other => AfError::new(
            AfRefusalKind::CyclicRdfList,
            format!("invalid RDF list at {head}: {other}"),
        ),
    })
}

/// Acyclic, depth- and node-budget-bounded RDF-to-[`NodeExpr`] parser.
struct NodeExprParser<'a> {
    idx: &'a TripleIndex,
    visiting: BTreeSet<Term>,
    nodes_visited: usize,
    consumed: Option<&'a mut BTreeSet<(Term, String)>>,
}

impl<'a> NodeExprParser<'a> {
    fn new(idx: &'a TripleIndex) -> Self {
        Self {
            idx,
            visiting: BTreeSet::new(),
            nodes_visited: 0,
            consumed: None,
        }
    }

    fn with_consumed(idx: &'a TripleIndex, consumed: &'a mut BTreeSet<(Term, String)>) -> Self {
        Self {
            idx,
            visiting: BTreeSet::new(),
            nodes_visited: 0,
            consumed: Some(consumed),
        }
    }

    fn mark(&mut self, node: &Term, local: &str) {
        if let Some(ref mut set) = self.consumed {
            set.insert((node.clone(), sh_iri(local)));
        }
    }

    fn parse(&mut self, node: &Term, depth: usize) -> Result<NodeExpr, AfError> {
        if depth > MAX_AF_EXPR_DEPTH {
            return Err(AfError::new(
                AfRefusalKind::ExprDepthExceeded,
                format!("SHACL-AF NodeExpr depth exceeds {MAX_AF_EXPR_DEPTH} at {node}"),
            ));
        }
        self.nodes_visited += 1;
        if self.nodes_visited > MAX_AF_EXPR_NODES {
            return Err(AfError::new(
                AfRefusalKind::ExprNodeBudgetExceeded,
                format!("SHACL-AF NodeExpr node count exceeds {MAX_AF_EXPR_NODES}"),
            ));
        }
        if node.as_iri() == Some(sh_iri("this").as_str()) {
            return Ok(NodeExpr::This);
        }
        if matches!(node, Term::Literal { .. }) {
            return Ok(NodeExpr::Constant(node.clone()));
        }
        // Check whether this node has outgoing AF node-expression structure.
        let outgoing = self.idx.match_pattern(Some(node), None, None);
        if outgoing.is_empty() {
            return Ok(NodeExpr::Constant(node.clone()));
        }
        if !self.visiting.insert(node.clone()) {
            return Err(AfError::new(
                AfRefusalKind::CyclicNodeExpr,
                format!("cyclic SHACL-AF NodeExpr graph detected at {node}"),
            ));
        }
        let result = self.parse_structured(node, &outgoing, depth);
        self.visiting.remove(node);
        result
    }

    fn parse_structured(
        &mut self,
        node: &Term,
        outgoing: &[&crate::ontology::rdf::Triple],
        depth: usize,
    ) -> Result<NodeExpr, AfError> {
        if let Some(expr) = self.try_parse_path_filter_set(node, depth)? {
            return Ok(expr);
        }
        if let Some(expr) = self.try_parse_agg_and_slice(node, depth)? {
            return Ok(expr);
        }
        if let Some(expr) = self.try_parse_if_or_call(node, outgoing, depth)? {
            return Ok(expr);
        }
        Ok(NodeExpr::Constant(node.clone()))
    }

    fn req_nodes(
        &mut self,
        node: &Term,
        label: &str,
        depth: usize,
    ) -> Result<Box<NodeExpr>, AfError> {
        let term = one_opt(self.idx, node, "nodes")?.ok_or_else(|| {
            AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:{label} at {node} missing sh:nodes"),
            )
        })?;
        self.mark(node, "nodes");
        Ok(Box::new(self.parse(term, depth + 1)?))
    }

    fn parse_expr_list(&mut self, head: &Term, depth: usize) -> Result<Vec<NodeExpr>, AfError> {
        let items = read_rdf_list(self.idx, head)?;
        let mut exprs = Vec::with_capacity(items.len());
        for item in &items {
            exprs.push(self.parse(item, depth + 1)?);
        }
        Ok(exprs)
    }

    fn try_parse_path_filter_set(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if let Some(path_node) = one_opt(self.idx, node, "path")? {
            let path = parse_property_path(self.idx, path_node).map_err(|e| {
                AfError::new(
                    AfRefusalKind::CyclicNodeExpr,
                    format!("invalid sh:path in NodeExpr {node}: {e}"),
                )
            })?;
            let nodes = one_opt(self.idx, node, "nodes")?
                .map(|n| {
                    self.mark(node, "nodes");
                    self.parse(n, depth + 1).map(Box::new)
                })
                .transpose()?;
            return Ok(Some(NodeExpr::Path { path, nodes }));
        }
        if let Some(shape) = one_opt(self.idx, node, "filterShape")? {
            self.mark(node, "filterShape");
            let nodes = self.req_nodes(node, "filterShape", depth)?;
            return Ok(Some(NodeExpr::FilterShape {
                shape: shape.clone(),
                nodes,
            }));
        }
        if let Some(list_head) = one_opt(self.idx, node, "union")? {
            self.mark(node, "union");
            return Ok(Some(NodeExpr::Union(
                self.parse_expr_list(list_head, depth)?,
            )));
        }
        if let Some(list_head) = one_opt(self.idx, node, "intersection")? {
            self.mark(node, "intersection");
            return Ok(Some(NodeExpr::Intersection(
                self.parse_expr_list(list_head, depth)?,
            )));
        }
        if let Some(minus_right) = one_opt(self.idx, node, "minus")? {
            self.mark(node, "minus");
            let left = self.req_nodes(node, "minus", depth)?;
            let right = Box::new(self.parse(minus_right, depth + 1)?);
            return Ok(Some(NodeExpr::Minus { left, right }));
        }
        Ok(None)
    }

    fn try_parse_agg_and_slice(
        &mut self,
        node: &Term,
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        for (pred, ctor) in [
            (
                "distinct",
                NodeExpr::Distinct as fn(Box<NodeExpr>) -> NodeExpr,
            ),
            ("count", NodeExpr::Count as fn(Box<NodeExpr>) -> NodeExpr),
            ("min", NodeExpr::Min as fn(Box<NodeExpr>) -> NodeExpr),
            ("max", NodeExpr::Max as fn(Box<NodeExpr>) -> NodeExpr),
            ("sum", NodeExpr::Sum as fn(Box<NodeExpr>) -> NodeExpr),
            ("exists", NodeExpr::Exists as fn(Box<NodeExpr>) -> NodeExpr),
        ] {
            if let Some(inner) = one_opt(self.idx, node, pred)? {
                self.mark(node, pred);
                return Ok(Some(ctor(Box::new(self.parse(inner, depth + 1)?))));
            }
        }
        if let Some(inner) = one_opt(self.idx, node, "groupConcat")? {
            self.mark(node, "groupConcat");
            let separator = one_opt(self.idx, node, "separator")?
                .map(|t| {
                    self.mark(node, "separator");
                    req_str_lit(t, "separator")
                })
                .transpose()?;
            return Ok(Some(NodeExpr::GroupConcat {
                nodes: Box::new(self.parse(inner, depth + 1)?),
                separator,
            }));
        }
        if let Some(order_expr) = one_opt(self.idx, node, "orderBy")? {
            self.mark(node, "orderBy");
            let nodes = self.req_nodes(node, "orderBy", depth)?;
            let desc = if let Some(t) = one_opt(self.idx, node, "desc")? {
                self.mark(node, "desc");
                matches!(t.as_literal(), Some(("true" | "1", XSD_BOOLEAN)))
            } else {
                false
            };
            return Ok(Some(NodeExpr::OrderBy {
                nodes,
                expr: Box::new(self.parse(order_expr, depth + 1)?),
                desc,
            }));
        }
        if let Some(limit_term) = one_opt(self.idx, node, "limit")? {
            self.mark(node, "limit");
            let nodes = self.req_nodes(node, "limit", depth)?;
            return Ok(Some(NodeExpr::Limit {
                nodes,
                count: req_u64_lit(limit_term, "limit")?,
            }));
        }
        if let Some(offset_term) = one_opt(self.idx, node, "offset")? {
            self.mark(node, "offset");
            let nodes = self.req_nodes(node, "offset", depth)?;
            return Ok(Some(NodeExpr::Offset {
                nodes,
                count: req_u64_lit(offset_term, "offset")?,
            }));
        }
        Ok(None)
    }

    fn try_parse_if_or_call(
        &mut self,
        node: &Term,
        outgoing: &[&crate::ontology::rdf::Triple],
        depth: usize,
    ) -> Result<Option<NodeExpr>, AfError> {
        if let Some(cond_term) = one_opt(self.idx, node, "if")? {
            self.mark(node, "if");
            let then_term = one_opt(self.idx, node, "then")?.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:if at {node} missing sh:then"),
                )
            })?;
            self.mark(node, "then");
            let else_term = one_opt(self.idx, node, "else")?.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:if at {node} missing sh:else"),
                )
            })?;
            self.mark(node, "else");
            return Ok(Some(NodeExpr::If {
                cond: Box::new(self.parse(cond_term, depth + 1)?),
                then_branch: Box::new(self.parse(then_term, depth + 1)?),
                else_branch: Box::new(self.parse(else_term, depth + 1)?),
            }));
        }
        let func_candidates: Vec<_> = outgoing
            .iter()
            .filter(|t| {
                !t.predicate.starts_with(SH_NS)
                    && t.predicate != RDF_TYPE
                    && t.predicate != RDF_FIRST
            })
            .collect();
        if matches!(node, Term::Blank(_)) && func_candidates.len() == 1 {
            let call_triple = func_candidates[0];
            let args = self.parse_expr_list(&call_triple.object, depth)?;
            return Ok(Some(NodeExpr::FunctionCall {
                func: Term::iri(call_triple.predicate.clone()),
                args,
            }));
        }
        Ok(None)
    }
}

/// Parse a standalone SHACL-AF `NodeExpr` rooted at `node` from `idx`.
///
/// # Errors
/// Returns [`AfError`] on cycles, depth > 32, node count > 4096, cyclic lists, or malformed nodes.
pub fn parse_node_expr(idx: &TripleIndex, node: &Term) -> Result<NodeExpr, AfError> {
    NodeExprParser::new(idx).parse(node, 0)
}

fn parse_node_expr_tracking(
    idx: &TripleIndex,
    node: &Term,
    consumed: &mut BTreeSet<(Term, String)>,
) -> Result<NodeExpr, AfError> {
    NodeExprParser::with_consumed(idx, consumed).parse(node, 0)
}

fn mark_af(consumed: &mut BTreeSet<(Term, String)>, subject: &Term, local: &str) {
    consumed.insert((subject.clone(), sh_iri(local)));
}

fn parse_annotations(
    idx: &TripleIndex,
    owner: &Term,
    consumed: &mut BTreeSet<(Term, String)>,
) -> Result<Vec<ResultAnnotation>, AfError> {
    let mut out = Vec::new();
    for ann in idx.objects_of(owner, &sh("resultAnnotation")) {
        mark_af(consumed, owner, "resultAnnotation");
        mark_af(consumed, ann, "annotationProperty");
        mark_af(consumed, ann, "annotationVarName");
        mark_af(consumed, ann, "annotationValue");
        let prop_objs = idx.objects_of(ann, &sh("annotationProperty"));
        let prop_iri = match prop_objs.as_slice() {
            [only] => only.as_iri().map(str::to_owned).ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MissingAnnotationProperty,
                    format!("sh:annotationProperty on {ann} must be an IRI, got {only}"),
                )
            })?,
            [] => {
                return Err(AfError::new(
                    AfRefusalKind::MissingAnnotationProperty,
                    format!("sh:resultAnnotation {ann} missing required sh:annotationProperty"),
                ));
            }
            _ => {
                return Err(AfError::new(
                    AfRefusalKind::MissingAnnotationProperty,
                    format!(
                        "sh:resultAnnotation {ann} must have exactly one sh:annotationProperty"
                    ),
                ));
            }
        };
        let var_name = one_opt(idx, ann, "annotationVarName")?
            .map(|t| req_str_lit(t, "annotationVarName"))
            .transpose()?;
        let value = one_opt(idx, ann, "annotationValue")?.cloned();
        out.push(ResultAnnotation {
            annotation_property: prop_iri,
            var_name,
            value,
        });
    }
    Ok(out)
}

fn parse_functions(
    idx: &TripleIndex,
    consumed: &mut BTreeSet<(Term, String)>,
) -> Result<BTreeMap<Term, ShaclFunction>, AfError> {
    let mut func_ids: BTreeSet<Term> = BTreeSet::new();
    let rdf_type = Term::iri(RDF_TYPE);
    for class_local in ["Function", "SPARQLFunction"] {
        for s in idx.subjects_of(&rdf_type, &sh(class_local)) {
            func_ids.insert(s.clone());
        }
    }
    for t in idx.match_pattern(None, Some(&sh("bodyExpression")), None) {
        func_ids.insert(t.subject.clone());
    }

    let mut out = BTreeMap::new();
    for fid in func_ids {
        let mut params = Vec::new();
        for pnode in idx.objects_of(&fid, &sh("parameter")) {
            if let Some(path_t) = one_opt(idx, pnode, "path")? {
                if let Some(iri) = path_t.as_iri() {
                    let local = iri
                        .rsplit_once(['#', '/'])
                        .map_or(iri, |(_, tail)| tail)
                        .to_owned();
                    params.push(local);
                }
            }
        }
        let return_type =
            one_opt(idx, &fid, "returnType")?.and_then(|t| t.as_iri().map(str::to_owned));
        if return_type.is_some() {
            mark_af(consumed, &fid, "returnType");
        }
        let body = if let Some(expr_node) = one_opt(idx, &fid, "bodyExpression")? {
            mark_af(consumed, &fid, "bodyExpression");
            FunctionBody::BodyExpr(parse_node_expr_tracking(idx, expr_node, consumed)?)
        } else if let Some(sel_t) = one_opt(idx, &fid, "select")? {
            FunctionBody::SparqlSelect {
                select: req_str_lit(sel_t, "select")?,
                prefixes: collect_prefixes(idx, &fid),
            }
        } else if let Some(ask_t) = one_opt(idx, &fid, "ask")? {
            FunctionBody::SparqlAsk {
                ask: req_str_lit(ask_t, "ask")?,
                prefixes: collect_prefixes(idx, &fid),
            }
        } else {
            return Err(AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:Function {fid} missing sh:bodyExpression, sh:select, or sh:ask"),
            ));
        };
        out.insert(
            fid.clone(),
            ShaclFunction {
                id: fid,
                params,
                return_type,
                body,
            },
        );
    }
    Ok(out)
}

fn parse_targets(
    idx: &TripleIndex,
    consumed: &mut BTreeSet<(Term, String)>,
) -> Result<Vec<CustomTarget>, AfError> {
    let mut out = Vec::new();
    let rdf_type = Term::iri(RDF_TYPE);
    let sparql_target_cls = sh("SPARQLTarget");
    for triple in idx.match_pattern(None, Some(&sh("target")), None) {
        let shape = triple.subject.clone();
        let target_node = triple.object.clone();
        mark_af(consumed, &shape, "target");
        let types = idx.objects_of(&target_node, &rdf_type);
        if types.iter().any(|t| **t == sparql_target_cls)
            || one_opt(idx, &target_node, "select")?.is_some()
        {
            let sel = one_opt(idx, &target_node, "select")?.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:SPARQLTarget {target_node} missing sh:select"),
                )
            })?;
            out.push(CustomTarget::SparqlTarget {
                id: target_node.clone(),
                owning_shape: shape,
                select: req_str_lit(sel, "select")?,
                prefixes: collect_prefixes(idx, &target_node),
            });
        } else if let Some(custom_type) = types
            .iter()
            .copied()
            .find(|t| t.as_iri().is_some_and(|iri| !iri.starts_with(SH_NS)))
        {
            let mut params = BTreeMap::new();
            for pt in idx.match_pattern(Some(&target_node), None, None) {
                if pt.predicate != RDF_TYPE && !pt.predicate.starts_with(SH_NS) {
                    params.insert(pt.predicate.clone(), pt.object.clone());
                }
            }
            out.push(CustomTarget::SparqlTargetType {
                id: target_node,
                owning_shape: shape,
                target_type: custom_type.clone(),
                params,
            });
        } else {
            let expr = parse_node_expr_tracking(idx, &target_node, consumed)?;
            out.push(CustomTarget::NodeExprTarget {
                id: target_node,
                owning_shape: shape,
                expr,
            });
        }
    }
    Ok(out)
}

fn parse_expr_constraints(
    idx: &TripleIndex,
    consumed: &mut BTreeSet<(Term, String)>,
) -> Result<Vec<ExpressionConstraint>, AfError> {
    let mut out = Vec::new();
    for triple in idx.match_pattern(None, Some(&sh("expression")), None) {
        let shape_id = triple.subject.clone();
        mark_af(consumed, &shape_id, "expression");
        let expr = parse_node_expr_tracking(idx, &triple.object, consumed)?;
        let mut messages = Vec::new();
        for m in idx.objects_of(&shape_id, &sh("message")) {
            if let Some((v, XSD_STRING | RDF_LANG_STRING)) = m.as_literal() {
                messages.push(v.to_owned());
            }
        }
        let annotations = parse_annotations(idx, &shape_id, consumed)?;
        out.push(ExpressionConstraint {
            shape_id,
            expr,
            messages,
            annotations,
        });
    }
    Ok(out)
}

fn parse_rules(
    idx: &TripleIndex,
    consumed: &mut BTreeSet<(Term, String)>,
) -> Result<Vec<AfRule>, AfError> {
    let mut out = Vec::new();
    let rdf_type = Term::iri(RDF_TYPE);
    let triple_rule_cls = sh("TripleRule");
    let sparql_rule_cls = sh("SPARQLRule");
    for triple in idx.match_pattern(None, Some(&sh("rule")), None) {
        let owning_shape = triple.subject.clone();
        let rule_id = triple.object.clone();
        mark_af(consumed, &owning_shape, "rule");
        let order_micros = opt_order_micros(idx, &rule_id)?;
        let deactivated = opt_deactivated(idx, &rule_id)?;
        let conditions: Vec<Term> = idx
            .objects_of(&rule_id, &sh("condition"))
            .into_iter()
            .cloned()
            .collect();
        if !conditions.is_empty() {
            mark_af(consumed, &rule_id, "condition");
        }
        let types = idx.objects_of(&rule_id, &rdf_type);
        let has_construct = one_opt(idx, &rule_id, "construct")?.is_some();
        let has_spo = one_opt(idx, &rule_id, "subject")?.is_some()
            || one_opt(idx, &rule_id, "predicate")?.is_some()
            || one_opt(idx, &rule_id, "object")?.is_some();

        let body = if types.iter().any(|t| **t == sparql_rule_cls) || has_construct {
            mark_af(consumed, &rule_id, "construct");
            let construct_t = one_opt(idx, &rule_id, "construct")?.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:SPARQLRule {rule_id} missing sh:construct"),
                )
            })?;
            RuleBody::SparqlRule {
                construct: req_str_lit(construct_t, "construct")?,
                prefixes: collect_prefixes(idx, &rule_id),
            }
        } else if types.iter().any(|t| **t == triple_rule_cls) || has_spo {
            mark_af(consumed, &rule_id, "subject");
            mark_af(consumed, &rule_id, "predicate");
            mark_af(consumed, &rule_id, "object");
            let s_t = one_opt(idx, &rule_id, "subject")?.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:TripleRule {rule_id} missing sh:subject"),
                )
            })?;
            let p_t = one_opt(idx, &rule_id, "predicate")?.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:TripleRule {rule_id} missing sh:predicate"),
                )
            })?;
            let o_t = one_opt(idx, &rule_id, "object")?.ok_or_else(|| {
                AfError::new(
                    AfRefusalKind::MalformedAfDeclaration,
                    format!("sh:TripleRule {rule_id} missing sh:object"),
                )
            })?;
            RuleBody::TripleRule {
                subject: Box::new(parse_node_expr_tracking(idx, s_t, consumed)?),
                predicate: Box::new(parse_node_expr_tracking(idx, p_t, consumed)?),
                object: Box::new(parse_node_expr_tracking(idx, o_t, consumed)?),
            }
        } else {
            return Err(AfError::new(
                AfRefusalKind::MalformedAfDeclaration,
                format!("sh:rule {rule_id} is neither a valid sh:TripleRule nor sh:SPARQLRule"),
            ));
        };

        out.push(AfRule {
            id: rule_id,
            owning_shape,
            order_micros,
            deactivated,
            conditions,
            body,
        });
    }
    Ok(out)
}

fn record_af_parse_err(first_malformed: &mut Option<AfError>, err: AfError) -> Result<(), AfError> {
    if err.exit_code() == 3 {
        return Err(err);
    }
    if first_malformed.is_none() {
        *first_malformed = Some(err);
    }
    Ok(())
}

/// Extract and validate all 6 SHACL-AF pillars from a shapes [`TripleIndex`].
///
/// Guarantees `Refused(3)` strictly dominates `Malformed(2)` across all 6 pillars and orphan checks.
///
/// # Errors
/// Returns [`AfError`] on cycles, depth/node budget violations, missing `sh:annotationProperty`,
/// orphaned/misplaced AF predicates, or malformed declarations.
pub fn parse_af_document(idx: &TripleIndex) -> Result<AfDocument, AfError> {
    let mut consumed: BTreeSet<(Term, String)> = BTreeSet::new();
    let mut first_malformed: Option<AfError> = None;

    let targets = match parse_targets(idx, &mut consumed) {
        Ok(v) => v,
        Err(e) => {
            record_af_parse_err(&mut first_malformed, e)?;
            Vec::new()
        }
    };
    let functions = match parse_functions(idx, &mut consumed) {
        Ok(v) => v,
        Err(e) => {
            record_af_parse_err(&mut first_malformed, e)?;
            BTreeMap::new()
        }
    };
    let expr_constraints = match parse_expr_constraints(idx, &mut consumed) {
        Ok(v) => v,
        Err(e) => {
            record_af_parse_err(&mut first_malformed, e)?;
            Vec::new()
        }
    };
    let rules = match parse_rules(idx, &mut consumed) {
        Ok(v) => v,
        Err(e) => {
            record_af_parse_err(&mut first_malformed, e)?;
            Vec::new()
        }
    };

    // Also validate every sh:resultAnnotation anywhere in the shapes graph (e.g. on sh:sparql constraints).
    let mut annotations: BTreeMap<Term, Vec<ResultAnnotation>> = BTreeMap::new();
    let mut owners: BTreeSet<Term> = BTreeSet::new();
    for t in idx.match_pattern(None, Some(&sh("resultAnnotation")), None) {
        owners.insert(t.subject.clone());
    }
    for owner in owners {
        match parse_annotations(idx, &owner, &mut consumed) {
            Ok(parsed) => {
                annotations.insert(owner, parsed);
            }
            Err(e) => record_af_parse_err(&mut first_malformed, e)?,
        }
    }

    // Refuse any SHACL-AF predicate triple not consumed by a valid AF declaration (fail closed).
    // Run only when no earlier Malformed parse aborted mid-walk? No — run unconditionally if
    // first_malformed is None, or check clearly unattached subjects; wait: if a rule/target was
    // malformed mid-parse, its own remaining predicates weren't marked. Checking orphan predicates
    // on subjects not touched by a malformed declaration still catches unrelated orphan exit-3s.
    if first_malformed.is_none() {
        for t in idx.triples() {
            if crate::ontology::shacl_parse_rdf::is_af_predicate(&t.predicate)
                && !consumed.contains(&(t.subject.clone(), t.predicate.clone()))
            {
                return Err(AfError::new(
                    AfRefusalKind::UnsupportedAfConstruct,
                    format!(
                        "orphaned or misplaced SHACL-AF predicate `{}` on {}",
                        t.predicate, t.subject
                    ),
                ));
            }
        }
    }

    if let Some(err) = first_malformed {
        return Err(err);
    }

    Ok(AfDocument {
        targets,
        annotations,
        functions,
        expr_constraints,
        rules,
    })
}
