//! Declaration checks run before step one (Part II, Section 5).
//!
//! Shapes see declarations only. Every violation names its rule, the step it was found on
//! and a reason; the report lists them in file order, so two runs over one file print the
//! same report. Rows 8–10 of Section 5 (tuning, simulation, rendering steps) belong to the
//! Phase 2 primitive families and are not checked here.

use crate::hash::is_sha256_hex;
use crate::manifest::{parse_ref, type_problem, ParamSpec, ParamType, PrimitiveManifest, Registry};
use crate::schema::{CompareClass, Notebook, Output, State, Step, StepKind};
use crate::ExitCode;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// A shape rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rule {
    /// Ids: well-formed, unique, `inputs` reserved; `version: 1`.
    Identity,
    /// Section 5 row 3: a step is exactly one of the four kinds, with only its own fields.
    Kind,
    /// Section 5 row 1: a step reads an undeclared input, itself or a later step.
    Order,
    /// Section 5 row 4: a step reads an output no earlier step produces.
    Dangling,
    /// Section 5 row 2: unregistered primitive, undeclared, missing or mistyped parameter,
    /// or an output the manifest does not declare.
    Primitive,
    /// Section 5 row 5 (`nb:FinalizedPinnedShape`): hashes well-formed; when finalized, every
    /// hash present and `requires.apr` exact.
    Pinned,
    /// Section 5 row 6: a cited contract id does not exist.
    Contract,
    /// Section 5 row 7: an `external` step. Refused until Phase 3 (exit `12`).
    External,
    /// Section 5 row 11 (`nb:ChainHeadShape`): a finalized notebook has a well-formed chain head.
    ChainHead,
    /// Section 5 row 12: a `float`/`metric` output without a bound, or a `compare:` that
    /// differs from the manifest.
    Compare,
}

impl Rule {
    /// The rule's id, printed in reports.
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            Self::Identity => "NB-ID-001",
            Self::Kind => "NB-KIND-001",
            Self::Order => "NB-ORDER-001",
            Self::Dangling => "NB-REF-001",
            Self::Primitive => "NB-PRIM-001",
            Self::Pinned => "NB-PIN-001",
            Self::Contract => "NB-CONTRACT-001",
            Self::External => "NB-EXT-001",
            Self::ChainHead => "NB-CHAINHEAD-001",
            Self::Compare => "NB-COMPARE-001",
        }
    }
}

/// One violation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    /// The rule broken.
    pub rule: Rule,
    /// The step it was found on, if any.
    pub step: Option<String>,
    /// Why.
    pub message: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.step {
            Some(s) => write!(f, "{} step {s}: {}", self.rule.id(), self.message),
            None => write!(f, "{}: {}", self.rule.id(), self.message),
        }
    }
}

/// The result of a shape check.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShapeReport {
    /// Violations in file order.
    pub violations: Vec<Violation>,
}

impl ShapeReport {
    /// True when nothing was violated.
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.violations.is_empty()
    }

    /// `0` when clean; `12` when the only violations are `external` steps (not implemented
    /// in this phase); `4` otherwise.
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        if self.is_ok() {
            ExitCode::Pass
        } else if self.violations.iter().all(|v| v.rule == Rule::External) {
            ExitCode::NotImplemented
        } else {
            ExitCode::InputUnusable
        }
    }

    /// True when some violation breaks `rule`.
    #[must_use]
    pub fn has(&self, rule: Rule) -> bool {
        self.violations.iter().any(|v| v.rule == rule)
    }

    fn push(&mut self, rule: Rule, step: Option<&str>, message: impl Into<String>) {
        self.violations.push(Violation {
            rule,
            step: step.map(str::to_string),
            message: message.into(),
        });
    }
}

/// What the shapes check against.
#[derive(Debug, Clone, Copy)]
pub struct CheckContext<'a> {
    /// Registered primitives.
    pub registry: &'a Registry,
    /// Known contract ids; `None` skips row 6 (no contract index supplied).
    pub contract_ids: Option<&'a BTreeSet<String>>,
}

/// Run every shape over `nb`.
#[must_use]
pub fn check(nb: &Notebook, ctx: CheckContext<'_>) -> ShapeReport {
    let mut report = ShapeReport::default();
    check_identity(nb, &mut report);
    check_pinning(nb, &mut report);
    check_chain_head(nb, &mut report);
    let positions = step_positions(nb);
    let inputs: BTreeSet<&str> = nb.inputs.iter().map(|i| i.id.as_str()).collect();
    let mut produced: BTreeMap<&str, BTreeSet<String>> = BTreeMap::new();
    for (index, step) in nb.steps.iter().enumerate() {
        let scope = Scope {
            index,
            inputs: &inputs,
            positions: &positions,
            produced: &produced,
        };
        let outs = check_step(step, &scope, ctx, &mut report);
        produced.entry(step.id.as_str()).or_insert(outs);
    }
    report
}

/// True when `s` is a well-formed id: ASCII alphanumeric first, then alphanumerics, `-`, `_`.
#[must_use]
pub fn is_id(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_alphanumeric())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// True for one exact version, `=MAJOR.MINOR.PATCH`.
#[must_use]
pub fn is_exact_version(s: &str) -> bool {
    let Some(v) = s.strip_prefix('=') else {
        return false;
    };
    let parts: Vec<&str> = v.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

fn check_identity(nb: &Notebook, r: &mut ShapeReport) {
    if !is_id(&nb.notebook) {
        r.push(
            Rule::Identity,
            None,
            format!("notebook name {:?} is not an id", nb.notebook),
        );
    }
    if nb.version != 1 {
        r.push(
            Rule::Identity,
            None,
            format!("version {} is not defined; only 1 is", nb.version),
        );
    }
    let mut seen = BTreeSet::new();
    for input in &nb.inputs {
        if !is_id(&input.id) {
            r.push(
                Rule::Identity,
                None,
                format!("input id {:?} is not an id", input.id),
            );
        }
        if !seen.insert(input.id.as_str()) {
            r.push(
                Rule::Identity,
                None,
                format!("input {} is declared twice", input.id),
            );
        }
    }
    let mut steps = BTreeSet::new();
    for step in &nb.steps {
        let id = Some(step.id.as_str());
        if !is_id(&step.id) {
            r.push(Rule::Identity, id, "step id is not an id");
        }
        if step.id == "inputs" {
            r.push(Rule::Identity, id, "`inputs` is reserved");
        }
        if !steps.insert(step.id.as_str()) {
            r.push(Rule::Identity, id, "step id is used twice");
        }
    }
}

fn check_hash(
    r: &mut ShapeReport,
    step: Option<&str>,
    what: &str,
    hash: Option<&String>,
    finalized: bool,
) {
    match hash {
        Some(h) if !is_sha256_hex(h) => {
            r.push(
                Rule::Pinned,
                step,
                format!("{what}: sha256 is not 64 lowercase hex"),
            );
        }
        None if finalized => r.push(
            Rule::Pinned,
            step,
            format!("{what}: no sha256 in a finalized notebook"),
        ),
        _ => {}
    }
}

fn check_pinning(nb: &Notebook, r: &mut ShapeReport) {
    let finalized = nb.state == State::Finalized;
    for input in &nb.inputs {
        check_hash(
            r,
            None,
            &format!("input {}", input.id),
            input.sha256.as_ref(),
            finalized,
        );
    }
    for step in &nb.steps {
        let id = Some(step.id.as_str());
        for out in &step.outputs {
            check_hash(
                r,
                id,
                &format!("output {}", out.id),
                out.sha256.as_ref(),
                finalized,
            );
        }
        for out in &step.imported_outputs {
            check_hash(
                r,
                id,
                &format!("imported output {}", out.id),
                Some(&out.sha256),
                false,
            );
        }
    }
    if !finalized {
        return;
    }
    match nb.requires.apr.as_deref() {
        Some(v) if is_exact_version(v) => {}
        Some(v) => r.push(
            Rule::Pinned,
            None,
            format!("requires.apr {v:?} is a range; finalized needs =X.Y.Z"),
        ),
        None => r.push(Rule::Pinned, None, "finalized notebook has no requires.apr"),
    }
}

fn check_chain_head(nb: &Notebook, r: &mut ShapeReport) {
    let head = nb.record.as_ref().and_then(|rec| rec.chain_head.as_ref());
    match head {
        Some(h) if !is_sha256_hex(h) => r.push(
            Rule::ChainHead,
            None,
            "record.chain_head is not 64 lowercase hex",
        ),
        None if nb.state == State::Finalized => {
            r.push(
                Rule::ChainHead,
                None,
                "finalized notebook has no record.chain_head",
            );
        }
        _ => {}
    }
}

fn step_positions(nb: &Notebook) -> BTreeMap<&str, usize> {
    let mut map = BTreeMap::new();
    for (i, s) in nb.steps.iter().enumerate() {
        map.entry(s.id.as_str()).or_insert(i);
    }
    map
}

struct Scope<'s, 'n> {
    index: usize,
    inputs: &'s BTreeSet<&'n str>,
    positions: &'s BTreeMap<&'n str, usize>,
    produced: &'s BTreeMap<&'n str, BTreeSet<String>>,
}

/// Check one step; return the output ids it produces for later steps.
fn check_step(
    step: &Step,
    scope: &Scope<'_, '_>,
    ctx: CheckContext<'_>,
    r: &mut ShapeReport,
) -> BTreeSet<String> {
    let id = Some(step.id.as_str());
    check_contracts(step, ctx, r);
    let Some(kind) = step.kind() else {
        let names: Vec<&str> = step.kinds().iter().map(|k| k.as_str()).collect();
        r.push(
            Rule::Kind,
            id,
            format!("a step is exactly one of prose, primitive, external, inert; found {names:?}"),
        );
        return declared_outputs(step);
    };
    match kind {
        StepKind::Prose | StepKind::Inert => {
            check_non_compute_fields(step, kind, r);
            BTreeSet::new()
        }
        StepKind::External => check_external(step, scope, r),
        StepKind::Primitive => check_primitive(step, scope, ctx, r),
    }
}

fn check_external(step: &Step, scope: &Scope<'_, '_>, r: &mut ShapeReport) -> BTreeSet<String> {
    let id = Some(step.id.as_str());
    r.push(
        Rule::External,
        id,
        "external steps are refused until Phase 3",
    );
    if !step.imported_outputs.is_empty() {
        r.push(Rule::Kind, id, "an external step has no `imported_outputs`");
    }
    step.params
        .values()
        .for_each(|v| check_external_refs(step, v, scope, r));
    check_unique_outputs(step, r);
    step.outputs
        .iter()
        .for_each(|o| check_compare(step, o, None, r));
    declared_outputs(step)
}

fn check_external_refs(
    step: &Step,
    val: &serde_json::Value,
    scope: &Scope<'_, '_>,
    r: &mut ShapeReport,
) {
    match val {
        serde_json::Value::String(s)
            if parse_ref(s)
                .is_some_and(|(t, _)| t == "inputs" || scope.positions.contains_key(t)) =>
        {
            resolve_ref(step, s, scope, r);
        }
        serde_json::Value::Array(xs) => xs
            .iter()
            .for_each(|v| check_external_refs(step, v, scope, r)),
        serde_json::Value::Object(m) => m
            .values()
            .for_each(|v| check_external_refs(step, v, scope, r)),
        _ => {}
    }
}

fn declared_outputs(step: &Step) -> BTreeSet<String> {
    step.outputs.iter().map(|o| o.id.clone()).collect()
}

fn check_contracts(step: &Step, ctx: CheckContext<'_>, r: &mut ShapeReport) {
    let Some(known) = ctx.contract_ids else {
        return;
    };
    for c in &step.contracts {
        if !known.contains(c) {
            r.push(
                Rule::Contract,
                Some(&step.id),
                format!("contract {c} does not exist"),
            );
        }
    }
}

fn check_non_compute_fields(step: &Step, kind: StepKind, r: &mut ShapeReport) {
    let id = Some(step.id.as_str());
    let stray = [
        (!step.params.is_empty(), "with"),
        (!step.outputs.is_empty(), "outputs"),
        (!step.contracts.is_empty(), "contracts"),
        (
            kind != StepKind::Inert && !step.imported_outputs.is_empty(),
            "imported_outputs",
        ),
    ];
    for (present, field) in stray {
        if present {
            r.push(
                Rule::Kind,
                id,
                format!("a {} step has no `{field}`", kind.as_str()),
            );
        }
    }
}

fn check_primitive(
    step: &Step,
    scope: &Scope<'_, '_>,
    ctx: CheckContext<'_>,
    r: &mut ShapeReport,
) -> BTreeSet<String> {
    let id = Some(step.id.as_str());
    if !step.imported_outputs.is_empty() {
        r.push(Rule::Kind, id, "a primitive step has no `imported_outputs`");
    }
    let name = step.primitive.as_deref().unwrap_or_default();
    let Some(manifest) = ctx.registry.get(name) else {
        r.push(
            Rule::Primitive,
            id,
            format!("primitive {name} is not registered"),
        );
        return declared_outputs(step);
    };
    check_params(step, manifest, scope, r);
    check_outputs(step, manifest, r);
    manifest.outputs.keys().cloned().collect()
}

fn check_params(step: &Step, m: &PrimitiveManifest, scope: &Scope<'_, '_>, r: &mut ShapeReport) {
    let id = Some(step.id.as_str());
    for (name, value) in &step.params {
        match m.params.get(name) {
            None => r.push(
                Rule::Primitive,
                id,
                format!("{} declares no parameter {name}", m.primitive),
            ),
            Some(spec) => check_param(step, name, spec, value, scope, r),
        }
    }
    let missing = m
        .params
        .iter()
        .filter(|(name, spec)| spec.is_required() && !step.params.contains_key(*name));
    for (name, _) in missing {
        r.push(
            Rule::Primitive,
            id,
            format!("required parameter {name} is missing"),
        );
    }
}

fn check_param(
    step: &Step,
    name: &str,
    spec: &ParamSpec,
    value: &serde_json::Value,
    scope: &Scope<'_, '_>,
    r: &mut ShapeReport,
) {
    if let Some(why) = type_problem(spec, value) {
        r.push(
            Rule::Primitive,
            Some(&step.id),
            format!("parameter {name}: {why}"),
        );
        return;
    }
    for reference in refs_in(spec, value) {
        resolve_ref(step, reference, scope, r);
    }
}

/// The references a well-typed value holds: itself for `ref`, its elements for a list of
/// `ref`, none otherwise.
fn refs_in<'v>(spec: &ParamSpec, value: &'v serde_json::Value) -> Vec<&'v str> {
    match (spec.ty, spec.items, value) {
        (ParamType::Ref, _, v) => v.as_str().into_iter().collect(),
        (ParamType::List, Some(ParamType::Ref), serde_json::Value::Array(items)) => {
            items.iter().filter_map(serde_json::Value::as_str).collect()
        }
        _ => Vec::new(),
    }
}

fn resolve_ref(step: &Step, reference: &str, scope: &Scope<'_, '_>, r: &mut ShapeReport) {
    let id = Some(step.id.as_str());
    let Some((target, output)) = parse_ref(reference) else {
        return; // grammar already checked by the type check
    };
    if target == "inputs" {
        if !scope.inputs.contains(output) {
            r.push(
                Rule::Order,
                id,
                format!("reads {reference}: input {output} is not declared"),
            );
        }
        return;
    }
    if target == step.id {
        r.push(
            Rule::Order,
            id,
            format!("reads {reference}: a step cannot read itself"),
        );
        return;
    }
    match scope.positions.get(target) {
        Some(&pos) if pos > scope.index => {
            r.push(
                Rule::Order,
                id,
                format!("reads {reference}: step {target} runs later"),
            );
        }
        Some(_) => {
            let made = scope
                .produced
                .get(target)
                .is_some_and(|outs| outs.contains(output));
            if !made {
                r.push(
                    Rule::Dangling,
                    id,
                    format!("reads {reference}: step {target} produces no {output}"),
                );
            }
        }
        None => r.push(
            Rule::Dangling,
            id,
            format!("reads {reference}: no step {target}"),
        ),
    }
}

fn check_unique_outputs(step: &Step, r: &mut ShapeReport) {
    let mut seen = BTreeSet::new();
    for out in &step.outputs {
        if !seen.insert(out.id.as_str()) {
            r.push(
                Rule::Identity,
                Some(step.id.as_str()),
                format!("output {} is declared twice", out.id),
            );
        }
    }
}

fn check_outputs(step: &Step, m: &PrimitiveManifest, r: &mut ShapeReport) {
    check_unique_outputs(step, r);
    for out in &step.outputs {
        match m.outputs.get(&out.id) {
            None => r.push(
                Rule::Primitive,
                Some(step.id.as_str()),
                format!("{} declares no output {}", m.primitive, out.id),
            ),
            Some(spec) => check_compare(step, out, Some(spec), r),
        }
    }
}

fn check_compare(
    step: &Step,
    out: &Output,
    spec: Option<&crate::manifest::OutputSpec>,
    r: &mut ShapeReport,
) {
    let id = Some(step.id.as_str());
    let class = spec.map(|s| s.compare).or(out.compare);
    if let (Some(s), Some(given)) = (spec, out.compare) {
        if given != s.compare {
            r.push(
                Rule::Compare,
                id,
                format!(
                    "output {}: compare {given:?} differs from the manifest's {:?}",
                    out.id, s.compare
                ),
            );
        }
    }
    let has_default = spec.is_some_and(|s| s.default_bound.is_some());
    let metric_bound = out
        .metric
        .as_ref()
        .and_then(|m| m.get("bound").or_else(|| m.get("value")));
    let problem = match class {
        Some(CompareClass::Bytes) if out.bound.is_some() || out.metric.is_some() => {
            Some("a bytes output takes no bound")
        }
        Some(CompareClass::Float) if out.metric.is_some() => {
            Some("a float output takes `bound`, not `metric`")
        }
        Some(CompareClass::Float) if out.bound.is_none() && !has_default => {
            Some("a float output needs a bound")
        }
        Some(CompareClass::Metric) if out.bound.is_some() => {
            Some("a metric output takes `metric`, not `bound`")
        }
        Some(CompareClass::Metric) if !has_default && metric_bound.is_none() => {
            Some("a metric output needs a metric bound")
        }
        None if out.bound.is_some() && out.metric.is_some() => {
            Some("an output cannot declare both `bound` and `metric`")
        }
        _ => None,
    };
    if let Some(p) = problem {
        r.push(Rule::Compare, id, format!("output {}: {p}", out.id));
    }
    let bad_bound = out
        .bound
        .as_ref()
        .is_some_and(|b| !b.value.is_finite() || b.value < 0.0)
        || metric_bound.is_some_and(|v| v.as_f64().is_none_or(|x| !x.is_finite() || x < 0.0));
    if bad_bound {
        r.push(
            Rule::Compare,
            id,
            format!("output {}: bound must be finite and non-negative", out.id),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::tests::registry;
    use crate::schema::tests::EXAMPLE;

    const H1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const H2: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    fn run(text: &str) -> ShapeReport {
        let nb = Notebook::from_yaml_str(text).expect("parse");
        let reg = registry();
        check(
            &nb,
            CheckContext {
                registry: &reg,
                contract_ids: None,
            },
        )
    }

    fn rules(report: &ShapeReport) -> Vec<Rule> {
        report.violations.iter().map(|v| v.rule).collect()
    }

    fn nb_with_steps(steps: &str) -> String {
        format!(
            "notebook: t\nversion: 1\nstate: draft\ninputs:\n  - {{ id: cohort, path: c.vcf, sha256: \"{H1}\" }}\nsteps:\n{steps}"
        )
    }

    #[test]
    fn spec_example_passes() {
        let report = run(EXAMPLE);
        assert!(report.is_ok(), "{:?}", report.violations);
        assert_eq!(report.exit_code(), ExitCode::Pass);
    }

    #[test]
    fn report_is_deterministic() {
        let text = nb_with_steps(
            "  - { id: a, primitive: sparse.pca, with: { matrix: b.x } }\n  - { id: a }\n",
        );
        assert_eq!(run(&text), run(&text));
    }

    /// NB-ORDER-001 falsification table: forward, self and undeclared-input references.
    #[test]
    fn order_table() {
        let dosage = "  - { id: dosage, primitive: bio.featurize.dosage, with: { variants: inputs.cohort, haploid_policy: refuse }, outputs: [{ id: matrix }] }\n";
        let pca = |m: &str| {
            format!("  - {{ id: pca, primitive: sparse.pca, with: {{ matrix: {m}, components: 2, seed: 1 }} }}\n")
        };
        let cases = [
            (format!("{dosage}{}", pca("dosage.matrix")), None),
            (
                format!("{}{dosage}", pca("dosage.matrix")),
                Some(Rule::Order),
            ),
            (pca("pca.pcs"), Some(Rule::Order)),
            (pca("inputs.missing"), Some(Rule::Order)),
            (
                format!("{dosage}{}", pca("dosage.nothing")),
                Some(Rule::Dangling),
            ),
            (pca("ghost.matrix"), Some(Rule::Dangling)),
        ];
        for (steps, want) in cases {
            let report = run(&nb_with_steps(&steps));
            match want {
                None => assert!(report.is_ok(), "{steps}: {:?}", report.violations),
                Some(rule) => {
                    assert_eq!(rules(&report), vec![rule], "{steps}");
                    assert_eq!(report.exit_code(), ExitCode::InputUnusable);
                }
            }
        }
    }

    /// NB-KIND-001 falsification: two kinds, none, and stray fields.
    #[test]
    fn kind_table() {
        let cases = [
            "  - { id: s, prose: t, primitive: bio.validate }\n",
            "  - { id: s }\n",
            "  - { id: s, prose: t, outputs: [{ id: o }] }\n",
            "  - { id: s, prose: t, contracts: [X] }\n",
            "  - { id: s, prose: t, with: { a: 1 } }\n",
            "  - { id: s, prose: t, imported_outputs: [{ id: o, media_type: m, sha256: \"1111111111111111111111111111111111111111111111111111111111111111\" }] }\n",
            "  - { id: s, inert: { language: python, source: x }, with: { a: 1 } }\n",
            "  - { id: s, primitive: bio.validate, with: { file: inputs.cohort }, imported_outputs: [{ id: o, media_type: m, sha256: \"1111111111111111111111111111111111111111111111111111111111111111\" }] }\n",
        ];
        for steps in cases {
            let report = run(&nb_with_steps(steps));
            assert_eq!(rules(&report), vec![Rule::Kind], "{steps}");
        }
    }

    #[test]
    fn prose_and_inert_steps_pass() {
        let steps = "  - { id: p, prose: text }\n  - { id: c, inert: { language: python, source: \"x = 1\" } }\n";
        assert!(run(&nb_with_steps(steps)).is_ok());
    }

    #[test]
    fn primitive_table() {
        let cases = [
            "  - { id: s, primitive: bio.unknown }\n",
            "  - { id: s, primitive: bio.validate }\n",
            "  - { id: s, primitive: bio.validate, with: { file: inputs.cohort, extra: 1 } }\n",
            "  - { id: s, primitive: bio.validate, with: { file: cohort } }\n",
            "  - { id: s, primitive: bio.featurize.dosage, with: { variants: inputs.cohort, haploid_policy: drop } }\n",
            "  - { id: s, primitive: bio.validate, with: { file: inputs.cohort }, outputs: [{ id: nope }] }\n",
        ];
        for steps in cases {
            let report = run(&nb_with_steps(steps));
            assert_eq!(rules(&report), vec![Rule::Primitive], "{steps}");
        }
    }

    #[test]
    fn mistyped_numbers_are_refused() {
        let base = "  - { id: d, primitive: bio.featurize.dosage, with: { variants: inputs.cohort, haploid_policy: refuse }, outputs: [{ id: matrix }] }\n";
        for params in [
            "components: -1, seed: 1",
            "components: 2, seed: 1.5",
            "components: \"2\", seed: 1",
        ] {
            let steps = format!("{base}  - {{ id: p, primitive: sparse.pca, with: {{ matrix: d.matrix, {params} }} }}\n");
            assert_eq!(
                rules(&run(&nb_with_steps(&steps))),
                vec![Rule::Primitive],
                "{params}"
            );
        }
    }

    #[test]
    fn unregistered_primitive_outputs_still_resolve() {
        // A later step reading a declared output of an unregistered primitive reports only
        // the unregistered primitive, not a second, cascading violation.
        let steps = "  - { id: a, primitive: x.y, outputs: [{ id: o }] }\n  - { id: b, primitive: sparse.pca, with: { matrix: a.o, components: 1, seed: 1 } }\n";
        assert_eq!(rules(&run(&nb_with_steps(steps))), vec![Rule::Primitive]);
    }

    #[test]
    fn identity_table() {
        let cases = [
            "notebook: \"bad name\"\nversion: 1\nstate: draft\nsteps: []\n",
            "notebook: t\nversion: 2\nstate: draft\nsteps: []\n",
            "notebook: t\nversion: 1\nstate: draft\ninputs: [{id: a, path: p}, {id: a, path: q}]\nsteps: []\n",
            "notebook: t\nversion: 1\nstate: draft\ninputs: [{id: a.b, path: p}]\nsteps: []\n",
            "notebook: t\nversion: 1\nstate: draft\nsteps: [{id: p, prose: a}, {id: p, prose: b}]\n",
            "notebook: t\nversion: 1\nstate: draft\nsteps: [{id: inputs, prose: a}]\n",
            "notebook: t\nversion: 1\nstate: draft\nsteps: [{id: \"-x\", prose: a}]\n",
        ];
        for text in cases {
            assert_eq!(rules(&run(text)), vec![Rule::Identity], "{text}");
        }
    }

    #[test]
    fn duplicate_output_ids_are_refused() {
        let steps = "  - { id: d, primitive: bio.featurize.dosage, with: { variants: inputs.cohort, haploid_policy: refuse }, outputs: [{ id: matrix }, { id: matrix }] }\n";
        assert_eq!(rules(&run(&nb_with_steps(steps))), vec![Rule::Identity]);
    }

    fn finalized(steps: &str, apr: &str, head: Option<&str>) -> String {
        let record = head.map_or(String::new(), |h| {
            format!("record:\n  chain_head: \"{h}\"\n")
        });
        format!(
            "notebook: t\nversion: 1\nstate: finalized\nrequires: {{ apr: \"{apr}\" }}\ninputs:\n  - {{ id: cohort, path: c.vcf, sha256: \"{H1}\" }}\nsteps:\n{steps}{record}"
        )
    }

    #[test]
    fn finalized_pinning_table() {
        let pinned = format!("  - {{ id: d, primitive: bio.featurize.dosage, with: {{ variants: inputs.cohort, haploid_policy: refuse }}, outputs: [{{ id: matrix, sha256: \"{H2}\" }}] }}\n");
        let unpinned = "  - { id: d, primitive: bio.featurize.dosage, with: { variants: inputs.cohort, haploid_policy: refuse }, outputs: [{ id: matrix }] }\n";
        let cases: [(String, Vec<Rule>); 7] = [
            (finalized(&pinned, "=0.77.0", Some(H1)), vec![]),
            (finalized(unpinned, "=0.77.0", Some(H1)), vec![Rule::Pinned]),
            (finalized(&pinned, ">=0.77.0", Some(H1)), vec![Rule::Pinned]),
            (finalized(&pinned, "=0.77", Some(H1)), vec![Rule::Pinned]),
            (finalized(&pinned, "=0.77.0", None), vec![Rule::ChainHead]),
            (
                finalized(&pinned, "=0.77.0", Some("abc")),
                vec![Rule::ChainHead],
            ),
            (
                finalized(&pinned, "=0.77.0", Some(&"AB".repeat(32))),
                vec![Rule::ChainHead],
            ),
        ];
        for (text, want) in cases {
            assert_eq!(rules(&run(&text)), want, "{text}");
        }
    }

    #[test]
    fn finalized_without_requires_and_unpinned_input_are_refused() {
        let text = "notebook: t\nversion: 1\nstate: finalized\ninputs: [{id: a, path: p}]\nsteps: [{id: p, prose: x}]\nrecord: { chain_head: \"1111111111111111111111111111111111111111111111111111111111111111\" }\n";
        assert_eq!(rules(&run(text)), vec![Rule::Pinned, Rule::Pinned]);
    }

    #[test]
    fn malformed_hash_is_refused_even_in_a_draft() {
        let text = "notebook: t\nversion: 1\nstate: draft\ninputs: [{id: a, path: p, sha256: \"xyz\"}]\nsteps: []\n";
        assert_eq!(rules(&run(text)), vec![Rule::Pinned]);
    }

    #[test]
    fn compare_table() {
        let base = "  - { id: d, primitive: bio.featurize.dosage, with: { variants: inputs.cohort, haploid_policy: refuse }, outputs: [{ id: matrix }] }\n";
        let pca = |out: &str| {
            format!("{base}  - {{ id: p, primitive: sparse.pca, with: {{ matrix: d.matrix, components: 2, seed: 1 }}, outputs: [{out}] }}\n")
        };
        let cases = [
            (pca("{ id: pcs }"), vec![]),
            (pca("{ id: pcs, compare: float }"), vec![]),
            (pca("{ id: pcs, compare: bytes }"), vec![Rule::Compare]),
            (pca("{ id: pcs, metric: { name: acc, value: 0.1 } }"), vec![Rule::Compare]),
            (pca("{ id: pcs, bound: { name: subspace, value: -1.0 } }"), vec![Rule::Compare]),
            (
                "  - { id: d, primitive: bio.featurize.dosage, with: { variants: inputs.cohort, haploid_policy: refuse }, outputs: [{ id: matrix, bound: { name: n, value: 1.0 } }] }\n".to_string(),
                vec![Rule::Compare],
            ),
        ];
        for (steps, want) in cases {
            assert_eq!(rules(&run(&nb_with_steps(&steps))), want, "{steps}");
        }
    }

    #[test]
    fn float_without_any_bound_is_refused() {
        let mut reg = registry();
        let m = crate::manifest::PrimitiveManifest::from_yaml_str(
            "primitive: stats.mean\nbinds: x\nprovider: owned\noutputs: { m: { kind: scalar, compare: float } }\nwasm_replay: tolerance\n",
        )
        .expect("manifest");
        reg.register(m).expect("register");
        let without = Notebook::from_yaml_str(&nb_with_steps(
            "  - { id: s, primitive: stats.mean, outputs: [{ id: m }] }\n",
        ))
        .expect("parse");
        let with = Notebook::from_yaml_str(&nb_with_steps("  - { id: s, primitive: stats.mean, outputs: [{ id: m, bound: { name: abs, value: 0.5 } }] }\n")).expect("parse");
        let ctx = CheckContext {
            registry: &reg,
            contract_ids: None,
        };
        assert_eq!(rules(&check(&without, ctx)), vec![Rule::Compare]);
        assert!(check(&with, ctx).is_ok());
    }

    #[test]
    fn contracts_are_checked_only_against_a_supplied_index() {
        let nb = Notebook::from_yaml_str(EXAMPLE).expect("parse");
        let reg = registry();
        let known: BTreeSet<String> = ["BIO-STRICT-001", "BIO-CSR-001"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let report = check(
            &nb,
            CheckContext {
                registry: &reg,
                contract_ids: Some(&known),
            },
        );
        assert_eq!(rules(&report), vec![Rule::Contract]);
        assert!(report.violations[0].message.contains("BIO-DET-001"));
    }

    #[test]
    fn external_alone_exits_12_but_with_a_shape_violation_exits_4() {
        let ext = "  - { id: e, external: { tool: blender-render } }\n";
        let report = run(&nb_with_steps(ext));
        assert_eq!(rules(&report), vec![Rule::External]);
        assert_eq!(report.exit_code(), ExitCode::NotImplemented);
        let both = format!("{ext}  - {{ id: e2 }}\n");
        assert_eq!(
            run(&nb_with_steps(&both)).exit_code(),
            ExitCode::InputUnusable
        );
    }

    #[test]
    fn violation_display_names_rule_and_step() {
        let report = run(&nb_with_steps("  - { id: s }\n"));
        let line = report.violations[0].to_string();
        assert!(line.starts_with("NB-KIND-001 step s: "), "{line}");
        let report = run("notebook: t\nversion: 9\nstate: draft\nsteps: []\n");
        assert!(report.violations[0].to_string().starts_with("NB-ID-001: "));
        assert!(report.has(Rule::Identity));
        assert!(!report.has(Rule::Order));
    }

    #[test]
    fn rule_ids_are_unique() {
        let all = [
            Rule::Identity,
            Rule::Kind,
            Rule::Order,
            Rule::Dangling,
            Rule::Primitive,
            Rule::Pinned,
            Rule::Contract,
            Rule::External,
            Rule::ChainHead,
            Rule::Compare,
        ];
        let ids: BTreeSet<&str> = all.iter().map(|r| r.id()).collect();
        assert_eq!(ids.len(), all.len());
    }

    #[test]
    fn exact_version_and_id_tables() {
        for (v, ok) in [
            ("=0.77.0", true),
            ("=10.0.12", true),
            ("0.77.0", false),
            ("=0.77", false),
            ("=0.77.x", false),
            ("=0..1", false),
            (">=0.77.0", false),
        ] {
            assert_eq!(is_exact_version(v), ok, "{v}");
        }
        for (s, ok) in [
            ("a", true),
            ("note-qc", true),
            ("A_1", true),
            ("", false),
            ("-a", false),
            ("a.b", false),
            ("a b", false),
        ] {
            assert_eq!(is_id(s), ok, "{s}");
        }
    }
    #[test]
    fn list_of_refs_is_resolved_element_wise() {
        let mut reg = registry();
        let m = crate::manifest::PrimitiveManifest::from_yaml_str(
            "primitive: io.concat\nbinds: x\nprovider: owned\nparams: { parts: { type: list, items: ref } }\noutputs: { all: { kind: blob, compare: bytes } }\nwasm_replay: exact\n",
        )
        .expect("manifest");
        reg.register(m).expect("register");
        let ctx = CheckContext {
            registry: &reg,
            contract_ids: None,
        };
        let cases = [
            ("[inputs.cohort, a.all]", vec![]),
            ("[inputs.cohort, b.all]", vec![Rule::Order]),
            ("[inputs.nope, a.none]", vec![Rule::Order, Rule::Dangling]),
            ("[inputs.cohort, 3]", vec![Rule::Primitive]),
        ];
        for (parts, want) in cases {
            let steps = format!(
                "  - {{ id: a, primitive: io.concat, with: {{ parts: [inputs.cohort] }} }}\n  - {{ id: b, primitive: io.concat, with: {{ parts: {parts} }} }}\n"
            );
            let nb = Notebook::from_yaml_str(&nb_with_steps(&steps)).expect("parse");
            assert_eq!(rules(&check(&nb, ctx)), want, "{parts}");
        }
    }

    #[test]
    fn p2_external_steps_still_check_outputs_and_refs() {
        for (steps, want) in [
            ("  - { id: e, external: t, outputs: [{ id: i }, { id: i }] }\n", Rule::Identity),
            ("  - { id: e, external: t, outputs: [{ id: i, bound: { name: e, value: -1.0 } }] }\n", Rule::Compare),
            ("  - { id: e, external: t, outputs: [{ id: i, compare: bytes, bound: { name: e, value: 0.1 } }] }\n", Rule::Compare),
            ("  - { id: e, external: t, with: { src: inputs.missing } }\n", Rule::Order),
            ("  - { id: e, external: t, with: { src: l.o } }\n  - { id: l, external: t2, outputs: [{ id: o }] }\n", Rule::Order),
        ] {
            let r = run(&nb_with_steps(steps));
            assert!(r.has(Rule::External) && r.has(want) && r.exit_code() == ExitCode::InputUnusable);
        }
    }
}
