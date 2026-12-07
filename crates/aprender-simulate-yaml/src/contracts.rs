//! Dual-mode contract evaluation, DAG-acyclic `repair()`, and `#p=` URL parameter codec.

use crate::error::SimYamlError;
use crate::expression::{canonicalize_f64, CompiledExpr, Value};
use crate::manifest::{ContractKind, SimManifest};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Maximum projection passes allowed in `repair_parameters`.
pub const MAX_REPAIR_PASSES: usize = 8;

/// Evaluation mode for contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractMode {
    /// Fail closed on any falsified contract (CLI / CI).
    Strict,
    /// Record falsified contracts without panicking or aborting (interactive Studio / WASM).
    Studio,
}

/// Evaluation status of a single contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "UPPERCASE")]
pub enum ContractStatus {
    /// Contract held.
    Ok {
        /// Contract identifier.
        id: String,
    },
    /// Contract was falsified.
    Falsified {
        /// Contract identifier.
        id: String,
        /// Contract expression.
        expr: String,
        /// Evaluated left-hand side.
        lhs: f64,
        /// Evaluated right-hand side.
        rhs: f64,
        /// Violation residual magnitude.
        residual: f64,
    },
}

impl ContractStatus {
    /// Returns `true` if the contract passed.
    #[must_use]
    pub const fn is_ok(&self) -> bool {
        matches!(self, Self::Ok { .. })
    }
}

/// Aggregated report over all evaluated contracts.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContractReport {
    /// Per-contract status entries.
    pub statuses: Vec<ContractStatus>,
}

impl ContractReport {
    /// Returns `true` iff every evaluated contract is `Ok`.
    #[must_use]
    pub fn all_ok(&self) -> bool {
        self.statuses.iter().all(ContractStatus::is_ok)
    }

    /// Return the first falsified contract, if any.
    #[must_use]
    pub fn first_falsified(&self) -> Option<&ContractStatus> {
        self.statuses.iter().find(|s| !s.is_ok())
    }
}

/// Outcome of `repair_parameters`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepairOutcome {
    /// Number of projection passes executed.
    pub passes: usize,
    /// Map of `param_id -> (before, after)` for parameters that changed.
    pub modified: BTreeMap<String, (f64, f64)>,
}

/// Evaluate all `parameter_invariant` contracts against `manifest.parameters`.
pub fn evaluate_parameter_contracts(
    manifest: &SimManifest,
    mode: ContractMode,
) -> Result<ContractReport, SimYamlError> {
    let mut statuses = Vec::new();
    let lookup = |sym: &str| -> Result<Value, SimYamlError> {
        manifest
            .parameters
            .get(sym)
            .map(|p| Value::Num(p.value))
            .ok_or_else(|| SimYamlError::UnknownSymbol {
                symbol: sym.to_string(),
                expr: "parameter_invariant".to_string(),
            })
    };

    for c in &manifest.contracts {
        if c.kind != ContractKind::ParameterInvariant {
            continue;
        }
        let compiled = CompiledExpr::parse(&c.expr)?;
        let (passed, lhs, rhs, residual) = compiled.eval_contract_detail(&lookup)?;
        if passed {
            statuses.push(ContractStatus::Ok { id: c.id.clone() });
        } else {
            if mode == ContractMode::Strict {
                return Err(SimYamlError::ContractFalsified {
                    id: c.id.clone(),
                    expr: c.expr.clone(),
                    lhs,
                    rhs,
                    residual,
                });
            }
            statuses.push(ContractStatus::Falsified {
                id: c.id.clone(),
                expr: c.expr.clone(),
                lhs,
                rhs,
                residual,
            });
        }
    }
    Ok(ContractReport { statuses })
}

/// Verify that the repair dependency graph is a DAG and return the topological
/// ordering of contract indices that carry a `repair` rule.
pub fn validate_repair_dag(manifest: &SimManifest) -> Result<Vec<usize>, SimYamlError> {
    let (param_to_rule, rule_indices) = collect_repair_rules(manifest)?;
    let (mut indegree, edges) = build_repair_graph(manifest, &param_to_rule, &rule_indices)?;
    let order = kahn_topo_sort(&mut indegree, &edges, rule_indices.len());
    if order.len() != rule_indices.len() {
        let stuck = first_cyclic_param(manifest, &indegree);
        return Err(SimYamlError::CyclicRepairGraph(stuck));
    }
    Ok(order)
}

fn collect_repair_rules(
    manifest: &SimManifest,
) -> Result<(BTreeMap<String, usize>, Vec<usize>), SimYamlError> {
    let mut param_to_rule = BTreeMap::new();
    let mut rule_indices = Vec::new();
    for (idx, c) in manifest.contracts.iter().enumerate() {
        if let Some(repair) = &c.repair {
            if param_to_rule.insert(repair.param.clone(), idx).is_some() {
                return Err(SimYamlError::InvalidField {
                    field: format!("contracts.{}.repair.param", c.id),
                    reason: format!("duplicate repair rule for parameter `{}`", repair.param),
                });
            }
            rule_indices.push(idx);
        }
    }
    Ok((param_to_rule, rule_indices))
}

type RepairGraph = (BTreeMap<usize, usize>, BTreeMap<usize, Vec<usize>>);

fn build_repair_graph(
    manifest: &SimManifest,
    param_to_rule: &BTreeMap<String, usize>,
    rule_indices: &[usize],
) -> Result<RepairGraph, SimYamlError> {
    let mut indegree: BTreeMap<usize, usize> = rule_indices.iter().map(|&i| (i, 0)).collect();
    let mut edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &idx in rule_indices {
        let Some(repair) = &manifest.contracts[idx].repair else {
            continue;
        };
        let deps = rule_dependencies(repair, param_to_rule)?;
        for dep_idx in deps {
            edges.entry(dep_idx).or_default().push(idx);
            *indegree.entry(idx).or_insert(0) += 1;
        }
    }
    Ok((indegree, edges))
}

fn rule_dependencies(
    repair: &crate::manifest::RepairRule,
    param_to_rule: &BTreeMap<String, usize>,
) -> Result<BTreeSet<usize>, SimYamlError> {
    let expr = CompiledExpr::parse(&repair.clamp_expr)?;
    let mut deps = BTreeSet::new();
    for sym in expr.symbols() {
        if sym != &repair.param {
            if let Some(&dep_idx) = param_to_rule.get(sym) {
                deps.insert(dep_idx);
            }
        }
    }
    Ok(deps)
}

fn kahn_topo_sort(
    indegree: &mut BTreeMap<usize, usize>,
    edges: &BTreeMap<usize, Vec<usize>>,
    cap: usize,
) -> Vec<usize> {
    let mut queue: VecDeque<usize> = indegree
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(&idx, _)| idx)
        .collect();
    let mut order = Vec::with_capacity(cap);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        decrement_neighbors(u, indegree, edges, &mut queue);
    }
    order
}

fn decrement_neighbors(
    u: usize,
    indegree: &mut BTreeMap<usize, usize>,
    edges: &BTreeMap<usize, Vec<usize>>,
    queue: &mut VecDeque<usize>,
) {
    let Some(neighbors) = edges.get(&u) else {
        return;
    };
    for &v in neighbors {
        if let Some(deg) = indegree.get_mut(&v) {
            *deg -= 1;
            if *deg == 0 {
                queue.push_back(v);
            }
        }
    }
}

fn first_cyclic_param(manifest: &SimManifest, indegree: &BTreeMap<usize, usize>) -> String {
    indegree
        .iter()
        .find(|(_, &deg)| deg > 0)
        .and_then(|(&idx, _)| manifest.contracts[idx].repair.as_ref())
        .map_or_else(|| "unknown".to_string(), |r| r.param.clone())
}

/// Sound DAG-acyclic fixed-point parameter repair solver.
///
/// 1. Validates DAG acyclicity and obtains topological rule order.
/// 2. Runs up to `MAX_REPAIR_PASSES` (8) passes:
///    - Box-clamps every parameter to `[min, max]` BEFORE the pass.
///    - Evaluates each repair rule in topological order and immediately
///      box-clamps the modified parameter to `[min, max]` AFTER updating it.
/// 3. Verifies exact fixed-point convergence (`max_delta == 0.0`) AND that
///    every `parameter_invariant` contract evaluates to `Ok`.
pub fn repair_parameters(manifest: &mut SimManifest) -> Result<RepairOutcome, SimYamlError> {
    let order = validate_repair_dag(manifest)?;
    let initial: BTreeMap<String, f64> = manifest
        .parameters
        .iter()
        .map(|(k, v)| (k.clone(), v.value))
        .collect();
    let compiled_rules = compile_repair_rules(manifest, &order)?;
    let passes = run_repair_passes(manifest, &compiled_rules)?;
    verify_repaired_contracts(manifest)?;
    let modified = collect_modified_params(manifest, &initial);
    Ok(RepairOutcome { passes, modified })
}

fn compile_repair_rules(
    manifest: &SimManifest,
    order: &[usize],
) -> Result<Vec<(String, CompiledExpr)>, SimYamlError> {
    let mut rules = Vec::with_capacity(order.len());
    for &idx in order {
        if let Some(repair) = &manifest.contracts[idx].repair {
            rules.push((
                repair.param.clone(),
                CompiledExpr::parse(&repair.clamp_expr)?,
            ));
        }
    }
    Ok(rules)
}

fn run_repair_passes(
    manifest: &mut SimManifest,
    rules: &[(String, CompiledExpr)],
) -> Result<usize, SimYamlError> {
    for pass in 1..=MAX_REPAIR_PASSES {
        let mut max_delta = clamp_all_params(manifest)?;
        for (param_name, expr) in rules {
            let delta = apply_single_repair(manifest, param_name, expr)?;
            if delta > max_delta {
                max_delta = delta;
            }
        }
        if max_delta == 0.0 {
            return Ok(pass);
        }
    }
    Err(SimYamlError::Unrepairable(format!(
        "repair did not reach a fixed point within {MAX_REPAIR_PASSES} passes"
    )))
}

fn apply_single_repair(
    manifest: &mut SimManifest,
    param_name: &str,
    expr: &CompiledExpr,
) -> Result<f64, SimYamlError> {
    let new_val = eval_param_expr(manifest, expr)?;
    let Some(spec) = manifest.parameters.get_mut(param_name) else {
        return Ok(0.0);
    };
    let clamped = box_clamp(new_val, spec.min, spec.max, param_name)?;
    let delta = libm::fabs(clamped - spec.value);
    spec.value = clamped;
    Ok(delta)
}

fn verify_repaired_contracts(manifest: &SimManifest) -> Result<(), SimYamlError> {
    let report = evaluate_parameter_contracts(manifest, ContractMode::Studio)?;
    if let Some(ContractStatus::Falsified { id, expr, .. }) = report.first_falsified() {
        return Err(SimYamlError::Unrepairable(format!(
            "parameter_invariant `{id}` (`{expr}`) still falsified after repair"
        )));
    }
    Ok(())
}

fn collect_modified_params(
    manifest: &SimManifest,
    initial: &BTreeMap<String, f64>,
) -> BTreeMap<String, (f64, f64)> {
    let mut modified = BTreeMap::new();
    for (k, spec) in &manifest.parameters {
        if let Some(&before) = initial.get(k) {
            if (spec.value - before) != 0.0 {
                modified.insert(k.clone(), (before, spec.value));
            }
        }
    }
    modified
}

fn clamp_all_params(manifest: &mut SimManifest) -> Result<f64, SimYamlError> {
    let mut max_delta = 0.0;
    for (name, spec) in &mut manifest.parameters {
        let clamped = box_clamp(spec.value, spec.min, spec.max, name)?;
        let delta = libm::fabs(clamped - spec.value);
        if delta > max_delta {
            max_delta = delta;
        }
        spec.value = clamped;
    }
    Ok(max_delta)
}

fn box_clamp(val: f64, min: f64, max: f64, ctx: &str) -> Result<f64, SimYamlError> {
    let v = canonicalize_f64(val, ctx)?;
    let c = if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    };
    canonicalize_f64(c, ctx)
}

fn eval_param_expr(manifest: &SimManifest, expr: &CompiledExpr) -> Result<f64, SimYamlError> {
    let lookup = |sym: &str| -> Result<Value, SimYamlError> {
        manifest
            .parameters
            .get(sym)
            .map(|p| Value::Num(p.value))
            .ok_or_else(|| SimYamlError::UnknownSymbol {
                symbol: sym.to_string(),
                expr: expr.source().to_string(),
            })
    };
    expr.eval_f64(&lookup)
}

/// Encode non-default parameter values into a `#p=k1=v1&k2=v2` URL hash fragment.
#[must_use]
pub fn encode_url_params(manifest: &SimManifest, defaults: &BTreeMap<String, f64>) -> String {
    let mut parts = Vec::new();
    for (name, spec) in &manifest.parameters {
        let is_default = defaults.get(name).is_some_and(|&d| (spec.value - d) == 0.0);
        if !is_default {
            parts.push(format!("{name}={}", spec.value));
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!("#p={}", parts.join("&"))
    }
}

/// Parse and strictly validate a `#p=k1=v1&k2=v2` URL override fragment, applying it to `manifest`.
///
/// Rejects unknown parameter names, malformed pairs, non-finite values, or out-of-bounds values.
pub fn apply_url_params(manifest: &mut SimManifest, fragment: &str) -> Result<usize, SimYamlError> {
    let trimmed = fragment.trim();
    if trimmed.is_empty() || trimmed == "#" || trimmed == "#p=" {
        return Ok(0);
    }
    let body = trimmed
        .strip_prefix("#p=")
        .or_else(|| trimmed.strip_prefix("p="))
        .ok_or_else(|| SimYamlError::InvalidUrlOverride(trimmed.to_string()))?;
    if body.is_empty() {
        return Ok(0);
    }

    let mut parsed = Vec::new();
    for pair in body.split('&') {
        let (key, raw_val) = pair
            .split_once('=')
            .ok_or_else(|| SimYamlError::InvalidUrlOverride(pair.to_string()))?;
        let spec = manifest.parameters.get(key).ok_or_else(|| {
            SimYamlError::InvalidUrlOverride(format!("unknown parameter `{key}`"))
        })?;
        let val: f64 = raw_val
            .parse()
            .map_err(|_| SimYamlError::InvalidUrlOverride(format!("invalid float `{raw_val}`")))?;
        let val = canonicalize_f64(val, key)?;
        if val < spec.min || val > spec.max {
            return Err(SimYamlError::InvalidUrlOverride(format!(
                "parameter `{key}={val}` outside [{}, {}]",
                spec.min, spec.max
            )));
        }
        parsed.push((key.to_string(), val));
    }

    let count = parsed.len();
    for (key, val) in parsed {
        if let Some(spec) = manifest.parameters.get_mut(&key) {
            spec.value = val;
        }
    }
    Ok(count)
}
