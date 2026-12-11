//! Plan, run and verify (Slice 2; Part II, Sections 7–8; Part IV, Section 3).
//!
//! - [`Engine::plan`] runs the shapes, binds every `primitive` step to a registered
//!   [`Primitive`] handler and orders the steps as a DAG of their references. Shapes already
//!   refuse forward and self references, so the order is file order; the planner still
//!   checks it independently and refuses a cycle.
//! - [`Engine::run`] stages the pinned inputs into the [`BlobStore`], calls each handler on
//!   the bytes its references name, stores every output by hash and appends one record
//!   entry per step (a declaration-only entry for `prose` and `inert` steps).
//! - [`Engine::verify`] checks the chain, then binds every entry to the notebook as it is
//!   now (declaration, manifest, comparison rule, input and output links) before anything
//!   runs, then re-runs each compute step on the recorded bytes of its inputs and compares
//!   every output under its rule, printing the rule it used.
//!
//! The engine writes nothing unhashed into `observed`, so two runs of one notebook in one
//! execution class give byte-identical logs.

use crate::blob::{BlobError, BlobStore};
use crate::hash::{is_sha256_hex, sha256_hex};
use crate::manifest::{parse_ref, ManifestError, ParamType, PrimitiveManifest};
use crate::record::{
    declaration_fields, step_decl_sha256, verify_chain, ChainError, ChainWriter, RecordError,
    RecordLine,
};
use crate::schema::{Bound, CompareClass, Notebook, Step, StepKind};
use crate::shapes::{check, CheckContext, ShapeReport};
use crate::ExitCode;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use thiserror::Error;

/// Bytes keyed by reference (`inputs.<id>` or `<step>.<output>`).
pub type RefBytes = BTreeMap<String, Vec<u8>>;

/// The `execution_class` object of a compute entry (Part IV, Section 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionClass {
    /// Rust target triple of the `apr` build.
    pub target_triple: String,
    /// The kernel path the run selected (`scalar`, `avx2-fma`, `neon`, …).
    pub cpu_features: String,
    /// `first-party` or `platform:<library>:<version>`.
    pub math: String,
    /// `cpu` or `gpu:<vendor>:<model>:<driver>:<backend>`.
    pub device: String,
    /// SHA-256 of the running `apr` binary.
    pub apr_build: String,
    /// Plugin steps only: the WebAssembly engine and its version.
    pub engine: Option<String>,
}

impl ExecutionClass {
    /// The object written into the record.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        for (key, value) in [
            ("target_triple", &self.target_triple),
            ("cpu_features", &self.cpu_features),
            ("math", &self.math),
            ("device", &self.device),
            ("apr_build", &self.apr_build),
        ] {
            m.insert(key.into(), Value::String(value.clone()));
        }
        if let Some(engine) = &self.engine {
            m.insert("engine".into(), Value::String(engine.clone()));
        }
        Value::Object(m)
    }
}

/// What the running `apr` writes into every compute entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunEnv {
    /// `apr_version`.
    pub apr_version: String,
    /// `apr_build_sha256`.
    pub apr_build_sha256: String,
    /// `execution_class`.
    pub execution_class: ExecutionClass,
    /// `contract_index_sha256`: the contract index compiled into the running `apr`.
    pub contract_index_sha256: String,
}

impl RunEnv {
    fn check(&self) -> Result<(), EngineError> {
        if self.apr_version.is_empty() {
            return Err(EngineError::Env("apr_version is empty"));
        }
        if !is_sha256_hex(&self.apr_build_sha256) {
            return Err(EngineError::Env("apr_build_sha256 is not 64 lowercase hex"));
        }
        if !is_sha256_hex(&self.contract_index_sha256) {
            return Err(EngineError::Env(
                "contract_index_sha256 is not 64 lowercase hex",
            ));
        }
        Ok(())
    }
}

/// A primitive's own failure, carrying the exit code it maps to.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{message}")]
pub struct PrimitiveError {
    /// The `apr` exit code.
    pub code: ExitCode,
    /// What went wrong.
    pub message: String,
}

impl PrimitiveError {
    /// A failure with `code`.
    #[must_use]
    pub fn new(code: ExitCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// What a handler returns: every manifest output, and a verdict for every runtime check.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrimitiveResult {
    /// Output id to bytes.
    pub outputs: BTreeMap<String, Vec<u8>>,
    /// Runtime-check contract id to pass (`true`) or fail.
    pub checks: BTreeMap<String, bool>,
}

impl PrimitiveResult {
    /// Add an output.
    #[must_use]
    pub fn output(mut self, id: impl Into<String>, bytes: impl Into<Vec<u8>>) -> Self {
        self.outputs.insert(id.into(), bytes.into());
        self
    }

    /// Add a runtime-check verdict.
    #[must_use]
    pub fn check(mut self, contract: impl Into<String>, pass: bool) -> Self {
        self.checks.insert(contract.into(), pass);
        self
    }
}

/// One call of a primitive: the step as declared, its manifest and the bytes of every
/// reference it reads.
#[derive(Debug, Clone, Copy)]
pub struct PrimitiveCall<'a> {
    /// The step.
    pub step: &'a Step,
    /// The primitive's manifest.
    pub manifest: &'a PrimitiveManifest,
    refs: &'a RefBytes,
}

impl PrimitiveCall<'_> {
    /// A parameter as declared.
    #[must_use]
    pub fn param(&self, name: &str) -> Option<&Value> {
        self.step.params.get(name)
    }

    /// The bytes behind a reference the step reads.
    #[must_use]
    pub fn ref_bytes(&self, reference: &str) -> Option<&[u8]> {
        self.refs.get(reference).map(Vec::as_slice)
    }

    /// The bytes behind the `ref` parameter `name`.
    #[must_use]
    pub fn input(&self, name: &str) -> Option<&[u8]> {
        self.param(name)
            .and_then(Value::as_str)
            .and_then(|r| self.ref_bytes(r))
    }

    /// Every reference the step reads, with its bytes.
    #[must_use]
    pub fn refs(&self) -> &RefBytes {
        self.refs
    }
}

/// A registered primitive's code.
pub trait Primitive: Send + Sync {
    /// Compute the outputs. Must be a function of the call alone.
    ///
    /// # Errors
    ///
    /// Returns [`PrimitiveError`] when the primitive refuses its inputs.
    fn run(&self, call: &PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError>;

    /// The named distance (`max_abs`, `subspace`, …) between a recorded and a recomputed
    /// output, for the bound rule. `None` means the distance cannot be measured.
    fn distance(
        &self,
        _output: &str,
        _bound: &Bound,
        _recorded: &[u8],
        _recomputed: &[u8],
    ) -> Option<f64> {
        None
    }
}

impl<F> Primitive for F
where
    F: Fn(&PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError> + Send + Sync,
{
    fn run(&self, call: &PrimitiveCall<'_>) -> Result<PrimitiveResult, PrimitiveError> {
        self(call)
    }
}

/// Primitive name to handler. Registration is by row, as for manifests.
#[derive(Default)]
pub struct Handlers {
    by_name: BTreeMap<String, Box<dyn Primitive>>,
}

impl fmt::Debug for Handlers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Handlers")
            .field("by_name", &self.by_name.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Handlers {
    /// No handlers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind `handler` to the primitive `name`.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::DuplicateHandler`] when `name` is already bound.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        handler: impl Primitive + 'static,
    ) -> Result<(), EngineError> {
        let name = name.into();
        if self.by_name.contains_key(&name) {
            return Err(EngineError::DuplicateHandler(name));
        }
        self.by_name.insert(name, Box::new(handler));
        Ok(())
    }

    /// The handler bound to `name`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&dyn Primitive> {
        self.by_name.get(name).map(Box::as_ref)
    }

    /// Number of bound primitives.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    /// True when nothing is bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }
}

/// A contract's verdict in the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// A runtime check held on the real inputs and outputs.
    Pass,
    /// A runtime check failed.
    Fail,
    /// Proved when `apr` was built; not repeated by the run.
    Build,
}

impl Verdict {
    /// The record spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Build => "build",
        }
    }
}

/// Why the engine stopped.
#[derive(Debug, Error)]
pub enum EngineError {
    /// A shape failed before step one.
    #[error("shape check failed: {}", first_violation(.0))]
    Shapes(ShapeReport),
    /// A step names a primitive the registry does not hold.
    #[error("step {step}: primitive {primitive} is not registered")]
    Unregistered {
        /// Step id.
        step: String,
        /// Primitive name.
        primitive: String,
    },
    /// A registered primitive has no code bound to it.
    #[error("step {step}: no handler is bound to primitive {primitive}")]
    NoHandler {
        /// Step id.
        step: String,
        /// Primitive name.
        primitive: String,
    },
    /// Two handlers for one primitive.
    #[error("primitive {0} has a handler already")]
    DuplicateHandler(String),
    /// The step graph cannot be ordered.
    #[error("step {step}: {reason}")]
    Order {
        /// Step id.
        step: String,
        /// Why.
        reason: String,
    },
    /// A declared input has no bytes.
    #[error("input {0} is missing")]
    InputMissing(String),
    /// Bytes were given for an input the notebook does not declare.
    #[error("input {0} is not declared by the notebook")]
    UnknownInput(String),
    /// An input's bytes are not the pinned bytes.
    #[error("input {id}: bytes hash to {actual}, pinned {expected}")]
    InputHash {
        /// Input id.
        id: String,
        /// The pinned or recorded hash.
        expected: String,
        /// The hash of the given bytes.
        actual: String,
    },
    /// The run environment is malformed.
    #[error("run environment: {0}")]
    Env(&'static str),
    /// The primitive refused.
    #[error("step {step}: {source}")]
    Primitive {
        /// Step id.
        step: String,
        /// The primitive's error.
        source: PrimitiveError,
    },
    /// A handler broke its manifest (missing or undeclared output or check).
    #[error("step {step}: handler broke its manifest: {reason}")]
    Handler {
        /// Step id.
        step: String,
        /// What it did.
        reason: String,
    },
    /// The record does not describe this notebook.
    #[error("record does not match the notebook{}: {reason}", at_step(.step.as_deref()))]
    Tamper {
        /// The step, when the mismatch is on one.
        step: Option<String>,
        /// What differs.
        reason: String,
    },
    /// The chain is broken.
    #[error(transparent)]
    Chain(#[from] ChainError),
    /// An entry cannot be written.
    #[error(transparent)]
    Record(#[from] RecordError),
    /// The blob store refused.
    #[error(transparent)]
    Blob(#[from] BlobError),
    /// A manifest has no canonical form.
    #[error(transparent)]
    Manifest(#[from] ManifestError),
}

fn first_violation(report: &ShapeReport) -> String {
    report
        .violations
        .first()
        .map_or_else(String::new, ToString::to_string)
}

fn at_step(step: Option<&str>) -> String {
    step.map_or_else(String::new, |s| format!(" at step {s}"))
}

impl EngineError {
    /// The `apr` exit code (Part II, Section 8).
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        match self {
            Self::Shapes(report) => report.exit_code(),
            Self::NoHandler { .. } => ExitCode::NotImplemented,
            Self::InputMissing(_) => ExitCode::InputMissing,
            Self::Primitive { source, .. } => source.code,
            Self::Blob(e) => e.exit_code(),
            Self::InputHash { .. }
            | Self::Handler { .. }
            | Self::Tamper { .. }
            | Self::Chain(_) => ExitCode::GateRejected,
            Self::Unregistered { .. }
            | Self::DuplicateHandler(_)
            | Self::Order { .. }
            | Self::UnknownInput(_)
            | Self::Env(_)
            | Self::Record(_)
            | Self::Manifest(_) => ExitCode::InputUnusable,
        }
    }
}

/// One step of a plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedStep {
    /// Position in the file.
    pub index: usize,
    /// Step id.
    pub id: String,
    /// Step kind.
    pub kind: StepKind,
    /// Every reference the step reads.
    pub refs: BTreeSet<String>,
    /// File positions of the steps it reads.
    pub deps: BTreeSet<usize>,
}

/// The execution order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// Steps in the order they run and are recorded.
    pub steps: Vec<PlannedStep>,
}

/// The result of [`Engine::run`].
#[derive(Debug, Clone)]
pub struct RunRecord {
    log: ChainWriter,
    red_contracts: Vec<(String, String)>,
}

impl RunRecord {
    /// The chain head.
    #[must_use]
    pub fn head(&self) -> &str {
        self.log.head()
    }

    /// The record lines, in file order.
    #[must_use]
    pub fn lines(&self) -> &[RecordLine] {
        self.log.lines()
    }

    /// The JSON-lines log.
    ///
    /// # Errors
    ///
    /// See [`ChainWriter::to_jsonl`].
    pub fn to_jsonl(&self) -> Result<String, RecordError> {
        self.log.to_jsonl()
    }

    /// `(step, contract)` pairs whose runtime check failed.
    #[must_use]
    pub fn red_contracts(&self) -> &[(String, String)] {
        &self.red_contracts
    }

    /// `0`, or `5` on a red contract.
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        if self.red_contracts.is_empty() {
            ExitCode::Pass
        } else {
            ExitCode::GateRejected
        }
    }

    /// The recorded hash of `<step>.<output>`.
    #[must_use]
    pub fn output_hash(&self, step: &str, output: &str) -> Option<&str> {
        self.lines()
            .iter()
            .find(|l| entry_str(&l.entry, "step_id") == Some(step))
            .and_then(|l| entry_map(&l.entry, "output_hashes"))
            .and_then(|m| m.get(output))
            .and_then(Value::as_str)
    }

    /// `nb` with every declared output's `sha256` and `record.chain_head` filled from this
    /// run.
    #[must_use]
    pub fn pin(&self, nb: &Notebook) -> Notebook {
        let mut pinned = nb.clone();
        for step in &mut pinned.steps {
            for out in &mut step.outputs {
                out.sha256 = self.output_hash(&step.id, &out.id).map(str::to_string);
            }
        }
        let mut record = pinned.record.take().unwrap_or_default();
        record.chain_head = Some(self.head().to_string());
        pinned.record = Some(record);
        pinned
    }
}

/// The rule `verify` applied to one output.
#[derive(Debug, Clone, PartialEq)]
pub enum AppliedRule {
    /// The SHA-256 must match.
    Bytes,
    /// The named distance must be within the bound.
    Bound {
        /// Distance name.
        name: String,
        /// The bound.
        value: f64,
        /// The measured distance, when measured.
        measured: Option<f64>,
    },
}

impl fmt::Display for AppliedRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes => f.write_str("bytes"),
            Self::Bound {
                name,
                value,
                measured: Some(m),
            } => write!(f, "bound({name}, {value}, measured {m})"),
            Self::Bound { name, value, .. } => write!(f, "bound({name}, {value}, not measured)"),
        }
    }
}

/// How one output fared.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputStatus {
    /// Byte-identical to the record.
    Match,
    /// Different bytes, within the bound.
    Within,
    /// Outside its rule.
    Outside,
    /// Not measured; the reason.
    NotMeasured(String),
}

/// One receipt line.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputReceipt {
    /// Step id.
    pub step: String,
    /// Output id.
    pub output: String,
    /// The rule used.
    pub rule: AppliedRule,
    /// The outcome.
    pub status: OutputStatus,
}

impl fmt::Display for OutputReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = match &self.status {
            OutputStatus::Match => "match".to_string(),
            OutputStatus::Within => "within".to_string(),
            OutputStatus::Outside => "OUTSIDE".to_string(),
            OutputStatus::NotMeasured(why) => format!("not measured: {why}"),
        };
        write!(f, "{}.{}: {} {status}", self.step, self.output, self.rule)
    }
}

/// The result of [`Engine::verify`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VerifyReport {
    /// The verified chain head.
    pub head: String,
    /// One receipt per output, in file order.
    pub receipts: Vec<OutputReceipt>,
    /// `(step, contract)` pairs whose runtime check failed on re-run.
    pub red_contracts: Vec<(String, String)>,
}

impl VerifyReport {
    /// `5` if an output is outside its rule or a contract is red; else `3` if an output was
    /// not measured; else `0`.
    #[must_use]
    pub fn exit_code(&self) -> ExitCode {
        let has = |f: fn(&OutputStatus) -> bool| self.receipts.iter().any(|r| f(&r.status));
        if has(|s| *s == OutputStatus::Outside) || !self.red_contracts.is_empty() {
            ExitCode::GateRejected
        } else if has(|s| matches!(s, OutputStatus::NotMeasured(_))) {
            ExitCode::InputMissing
        } else {
            ExitCode::Pass
        }
    }
}

/// The plan/run/verify engine.
#[derive(Debug, Clone, Copy)]
pub struct Engine<'a> {
    /// Registry and contract index for the shapes.
    pub shapes: CheckContext<'a>,
    /// Primitive code.
    pub handlers: &'a Handlers,
    /// Where outputs and inputs are stored by hash.
    pub store: &'a BlobStore,
    /// The running `apr`.
    pub env: &'a RunEnv,
}

struct StepRun {
    fields: Map<String, Value>,
    produced: BTreeMap<String, Vec<u8>>,
    red: Vec<String>,
}

impl Engine<'_> {
    /// Check shapes, bind handlers and order the steps.
    ///
    /// # Errors
    ///
    /// [`EngineError::Shapes`] on a violation (exit `4`, or `12` for `external` steps);
    /// [`EngineError::NoHandler`] when a primitive has no code (exit `12`);
    /// [`EngineError::Order`] when the graph has a cycle.
    pub fn plan(&self, nb: &Notebook) -> Result<Plan, EngineError> {
        let report = check(nb, self.shapes);
        if !report.is_ok() {
            return Err(EngineError::Shapes(report));
        }
        let positions: BTreeMap<&str, usize> = nb
            .steps
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id.as_str(), i))
            .collect();
        let nodes = nb
            .steps
            .iter()
            .enumerate()
            .map(|(i, s)| self.plan_step(i, s, &positions))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Plan {
            steps: topo_order(nodes)?,
        })
    }

    fn plan_step(
        &self,
        index: usize,
        step: &Step,
        positions: &BTreeMap<&str, usize>,
    ) -> Result<PlannedStep, EngineError> {
        let kind = step.kind().ok_or_else(|| EngineError::Order {
            step: step.id.clone(),
            reason: "a step is exactly one kind".into(),
        })?;
        let mut planned = PlannedStep {
            index,
            id: step.id.clone(),
            kind,
            refs: BTreeSet::new(),
            deps: BTreeSet::new(),
        };
        if kind != StepKind::Primitive {
            return Ok(planned);
        }
        let manifest = self.manifest(step)?;
        self.handler(step)?;
        planned.refs = step_refs(step, manifest);
        for reference in &planned.refs {
            let Some((scope, _)) = parse_ref(reference) else {
                continue;
            };
            if scope == "inputs" {
                continue;
            }
            let dep = positions
                .get(scope)
                .copied()
                .ok_or_else(|| EngineError::Order {
                    step: step.id.clone(),
                    reason: format!("reads {reference}: no step {scope}"),
                })?;
            planned.deps.insert(dep);
        }
        Ok(planned)
    }

    fn manifest(&self, step: &Step) -> Result<&PrimitiveManifest, EngineError> {
        let name = step.primitive.as_deref().unwrap_or_default();
        self.shapes
            .registry
            .get(name)
            .ok_or_else(|| EngineError::Unregistered {
                step: step.id.clone(),
                primitive: name.to_string(),
            })
    }

    fn handler(&self, step: &Step) -> Result<&dyn Primitive, EngineError> {
        let name = step.primitive.as_deref().unwrap_or_default();
        self.handlers
            .get(name)
            .ok_or_else(|| EngineError::NoHandler {
                step: step.id.clone(),
                primitive: name.to_string(),
            })
    }

    /// Run every step in plan order and write the record. `inputs` maps input id to bytes;
    /// an input left out is read from the blob store by its pinned hash (`--offline`).
    ///
    /// # Errors
    ///
    /// Every [`Engine::plan`] error, plus a missing or mis-hashed input, a primitive's own
    /// error, a handler that breaks its manifest, and blob-store and record errors. A red
    /// runtime contract is not an error: it is recorded and reported by
    /// [`RunRecord::exit_code`].
    pub fn run(&self, nb: &Notebook, inputs: &RefBytes) -> Result<RunRecord, EngineError> {
        self.env.check()?;
        let plan = self.plan(nb)?;
        let mut avail = self.stage_inputs(nb, inputs, &BTreeMap::new())?;
        let mut log = ChainWriter::new(&nb.notebook);
        let mut red_contracts = Vec::new();
        for planned in &plan.steps {
            let step = &nb.steps[planned.index];
            let fields = if planned.kind == StepKind::Primitive {
                let done = self.run_step(step, planned, &avail)?;
                red_contracts.extend(done.red.into_iter().map(|c| (step.id.clone(), c)));
                for (id, bytes) in done.produced {
                    avail.insert(format!("{}.{id}", step.id), bytes);
                }
                done.fields
            } else {
                declaration_fields(step)?
            };
            log.append(fields, Map::new())?;
        }
        Ok(RunRecord { log, red_contracts })
    }

    /// Resolve every declared input, check it against its pinned and recorded hashes and
    /// store it.
    fn stage_inputs(
        &self,
        nb: &Notebook,
        provided: &RefBytes,
        recorded: &BTreeMap<String, String>,
    ) -> Result<RefBytes, EngineError> {
        if let Some(unknown) = provided
            .keys()
            .find(|k| !nb.inputs.iter().any(|i| &i.id == *k))
        {
            return Err(EngineError::UnknownInput(unknown.clone()));
        }
        let mut avail = RefBytes::new();
        for input in &nb.inputs {
            let key = format!("inputs.{}", input.id);
            let pins = [
                input.sha256.as_deref(),
                recorded.get(&key).map(String::as_str),
            ];
            let bytes = match provided.get(&input.id) {
                Some(b) => b.clone(),
                None => self.input_from_store(&input.id, pins)?,
            };
            let actual = sha256_hex(&bytes);
            if let Some(expected) = pins.into_iter().flatten().find(|h| *h != actual) {
                return Err(EngineError::InputHash {
                    id: input.id.clone(),
                    expected: expected.to_string(),
                    actual,
                });
            }
            self.store.put(&bytes)?;
            avail.insert(key, bytes);
        }
        Ok(avail)
    }

    fn input_from_store(&self, id: &str, pins: [Option<&str>; 2]) -> Result<Vec<u8>, EngineError> {
        let Some(hash) = pins.into_iter().flatten().next() else {
            return Err(EngineError::InputMissing(id.to_string()));
        };
        match self.store.get(hash) {
            Err(BlobError::Missing(_)) => Err(EngineError::InputMissing(id.to_string())),
            other => Ok(other?),
        }
    }

    fn run_step(
        &self,
        step: &Step,
        planned: &PlannedStep,
        avail: &RefBytes,
    ) -> Result<StepRun, EngineError> {
        let manifest = self.manifest(step)?;
        let refs = gather_refs(planned, avail).map_err(EngineError::InputMissing)?;
        let result = self.call(step, manifest, &refs)?;
        let produced = manifest_outputs(step, manifest, result.outputs)?;
        let verdicts = contract_verdicts(step, manifest, &result.checks)?;
        let mut output_hashes = Map::new();
        for (id, bytes) in &produced {
            output_hashes.insert(id.clone(), Value::String(self.store.put(bytes)?));
        }
        let input_hashes = refs
            .iter()
            .map(|(r, b)| (r.clone(), Value::String(sha256_hex(b))))
            .collect();
        let fields = compute_fields(
            step,
            manifest,
            self.env,
            input_hashes,
            output_hashes,
            &verdicts,
        )?;
        Ok(StepRun {
            fields,
            produced,
            red: red_of(&verdicts),
        })
    }

    fn call(
        &self,
        step: &Step,
        manifest: &PrimitiveManifest,
        refs: &RefBytes,
    ) -> Result<PrimitiveResult, EngineError> {
        let call = PrimitiveCall {
            step,
            manifest,
            refs,
        };
        self.handler(step)?
            .run(&call)
            .map_err(|source| EngineError::Primitive {
                step: step.id.clone(),
                source,
            })
    }

    /// Check the chain, bind it to the notebook, then re-run every compute step on the
    /// recorded bytes of its inputs and compare each output under its rule.
    ///
    /// # Errors
    ///
    /// Every [`Engine::plan`] error; [`EngineError::Chain`] and [`EngineError::Tamper`]
    /// (exit `5`) before anything runs; a mis-hashed input; a primitive's own error. An
    /// output outside its rule or not measured is not an error: see
    /// [`VerifyReport::exit_code`].
    pub fn verify(
        &self,
        nb: &Notebook,
        lines: &[RecordLine],
        inputs: &RefBytes,
    ) -> Result<VerifyReport, EngineError> {
        self.env.check()?;
        let plan = self.plan(nb)?;
        let declared_head = nb.record.as_ref().and_then(|r| r.chain_head.as_deref());
        let head = verify_chain(&nb.notebook, lines, declared_head)?;
        let recorded_inputs = self.bind(nb, &plan, lines)?;
        let mut avail = self.stage_inputs(nb, inputs, &recorded_inputs)?;
        let mut report = VerifyReport {
            head,
            ..VerifyReport::default()
        };
        for (planned, line) in plan.steps.iter().zip(lines) {
            if planned.kind == StepKind::Primitive {
                let step = &nb.steps[planned.index];
                self.verify_step(step, planned, &line.entry, &mut avail, &mut report)?;
            }
        }
        Ok(report)
    }

    /// Bind every entry to the notebook as it is now. Returns the recorded hash of every
    /// `inputs.<id>` reference.
    fn bind(
        &self,
        nb: &Notebook,
        plan: &Plan,
        lines: &[RecordLine],
    ) -> Result<BTreeMap<String, String>, EngineError> {
        if lines.len() != plan.steps.len() {
            return Err(EngineError::Tamper {
                step: None,
                reason: format!(
                    "the record has {} entries, the notebook {} steps",
                    lines.len(),
                    plan.steps.len()
                ),
            });
        }
        let mut links = Links::default();
        for (planned, line) in plan.steps.iter().zip(lines) {
            let step = &nb.steps[planned.index];
            self.bind_entry(step, planned, &line.entry, &mut links)?;
        }
        Ok(links.inputs)
    }

    fn bind_entry(
        &self,
        step: &Step,
        planned: &PlannedStep,
        entry: &Map<String, Value>,
        links: &mut Links,
    ) -> Result<(), EngineError> {
        if entry_str(entry, "step_id") != Some(step.id.as_str()) {
            return Err(tamper(step, "step_id names another step"));
        }
        if entry_str(entry, "step_kind") != Some(planned.kind.as_str()) {
            return Err(tamper(step, "step_kind differs"));
        }
        let manifest = match planned.kind {
            StepKind::Primitive => Some(self.manifest(step)?),
            _ => None,
        };
        let decl = step_decl_sha256(step, manifest).map_err(RecordError::from)?;
        if entry_str(entry, "step_decl_sha256") != Some(decl.as_str()) {
            return Err(tamper(
                step,
                "the step declaration changed since it was recorded",
            ));
        }
        match manifest {
            Some(m) => bind_compute(step, m, planned, entry, links),
            None => Ok(()),
        }
    }

    fn verify_step(
        &self,
        step: &Step,
        planned: &PlannedStep,
        entry: &Map<String, Value>,
        avail: &mut RefBytes,
        report: &mut VerifyReport,
    ) -> Result<(), EngineError> {
        let manifest = self.manifest(step)?;
        let refs = match gather_refs(planned, avail) {
            Ok(refs) => refs,
            Err(missing) => {
                let why = format!("input {missing} was not measured");
                for id in manifest.outputs.keys() {
                    let rule = self.select_rule(step, manifest, entry, id);
                    report.receipts.push(receipt(
                        step,
                        id,
                        rule,
                        OutputStatus::NotMeasured(why.clone()),
                    ));
                }
                return Ok(());
            }
        };
        let result = self.call(step, manifest, &refs)?;
        let produced = manifest_outputs(step, manifest, result.outputs)?;
        let verdicts = contract_verdicts(step, manifest, &result.checks)?;
        report
            .red_contracts
            .extend(red_of(&verdicts).into_iter().map(|c| (step.id.clone(), c)));
        for (id, bytes) in produced {
            let recorded = recorded_output(entry, &id).unwrap_or_default().to_string();
            let (rcpt, carry) =
                self.compare_output(step, manifest, entry, &id, &recorded, bytes)?;
            report.receipts.push(rcpt);
            if let Some(bytes) = carry {
                avail.insert(format!("{}.{id}", step.id), bytes);
            }
        }
        Ok(())
    }

    /// The rule for `<step>.<output>`, chosen mechanically from the record.
    fn select_rule(
        &self,
        step: &Step,
        manifest: &PrimitiveManifest,
        entry: &Map<String, Value>,
        output: &str,
    ) -> AppliedRule {
        let class = manifest.outputs.get(output).map(|o| o.compare);
        let same_class = entry.get("execution_class") == Some(&self.env.execution_class.to_value());
        let bytes =
            class == Some(CompareClass::Bytes) || (same_class && manifest.bytes_within_class);
        if bytes {
            return AppliedRule::Bytes;
        }
        match output_bound(step, manifest, output) {
            Some(b) => AppliedRule::Bound {
                name: b.name,
                value: b.value,
                measured: None,
            },
            None => AppliedRule::Bytes,
        }
    }

    /// Compare one recomputed output. Returns the receipt and the bytes later steps read:
    /// the recomputed bytes when they match, else the recorded blob (if stored).
    fn compare_output(
        &self,
        step: &Step,
        manifest: &PrimitiveManifest,
        entry: &Map<String, Value>,
        id: &str,
        recorded: &str,
        bytes: Vec<u8>,
    ) -> Result<(OutputReceipt, Option<Vec<u8>>), EngineError> {
        let rule = self.select_rule(step, manifest, entry, id);
        if sha256_hex(&bytes) == recorded {
            let rule = with_measured(rule, 0.0);
            return Ok((receipt(step, id, rule, OutputStatus::Match), Some(bytes)));
        }
        let stored = match self.store.get(recorded) {
            Ok(b) => Some(b),
            Err(BlobError::Missing(_)) => None,
            Err(e) => return Err(e.into()),
        };
        let (rule, status) = match (rule, &stored) {
            (AppliedRule::Bytes, _) => (AppliedRule::Bytes, OutputStatus::Outside),
            (rule, None) => (
                rule,
                OutputStatus::NotMeasured(format!("blob sha256-{recorded} is absent")),
            ),
            (rule, Some(old)) => self.measure(step, id, rule, old, &bytes),
        };
        Ok((receipt(step, id, rule, status), stored))
    }

    fn measure(
        &self,
        step: &Step,
        id: &str,
        rule: AppliedRule,
        recorded: &[u8],
        recomputed: &[u8],
    ) -> (AppliedRule, OutputStatus) {
        let AppliedRule::Bound { name, value, .. } = rule else {
            return (rule, OutputStatus::Outside);
        };
        let bound = Bound {
            name: name.clone(),
            value,
        };
        let measured = self
            .handler(step)
            .ok()
            .and_then(|h| h.distance(id, &bound, recorded, recomputed));
        let status = match measured {
            None => OutputStatus::NotMeasured(format!("{name} distance is not implemented")),
            Some(d) if d.is_finite() && d <= value => OutputStatus::Within,
            Some(_) => OutputStatus::Outside,
        };
        (
            AppliedRule::Bound {
                name,
                value,
                measured,
            },
            status,
        )
    }
}

/// Recorded links collected while binding: `inputs.<id>` hashes and step output hashes.
#[derive(Default)]
struct Links {
    inputs: BTreeMap<String, String>,
    outputs: BTreeMap<String, String>,
}

fn tamper(step: &Step, reason: impl Into<String>) -> EngineError {
    EngineError::Tamper {
        step: Some(step.id.clone()),
        reason: reason.into(),
    }
}

fn entry_str<'e>(entry: &'e Map<String, Value>, key: &str) -> Option<&'e str> {
    entry.get(key).and_then(Value::as_str)
}

fn entry_map<'e>(entry: &'e Map<String, Value>, key: &str) -> Option<&'e Map<String, Value>> {
    entry.get(key).and_then(Value::as_object)
}

fn recorded_output<'e>(entry: &'e Map<String, Value>, id: &str) -> Option<&'e str> {
    entry_map(entry, "output_hashes")?.get(id)?.as_str()
}

/// Map of 64-hex strings, or `None` when any value is not one.
fn hash_map(entry: &Map<String, Value>, key: &str) -> Option<BTreeMap<String, String>> {
    entry_map(entry, key)?
        .iter()
        .map(|(k, v)| match v.as_str() {
            Some(h) if is_sha256_hex(h) => Some((k.clone(), h.to_string())),
            _ => None,
        })
        .collect()
}

fn bind_compute(
    step: &Step,
    manifest: &PrimitiveManifest,
    planned: &PlannedStep,
    entry: &Map<String, Value>,
    links: &mut Links,
) -> Result<(), EngineError> {
    if entry_str(entry, "manifest_sha256") != Some(manifest.sha256()?.as_str()) {
        return Err(tamper(
            step,
            "the primitive manifest changed since it was recorded",
        ));
    }
    if entry.get("compare_rule") != Some(&Value::Object(compare_rule(manifest))) {
        return Err(tamper(step, "compare_rule differs from the manifest"));
    }
    if !entry.get("execution_class").is_some_and(Value::is_object) {
        return Err(tamper(step, "execution_class is missing"));
    }
    bind_outputs(step, manifest, entry, links)?;
    bind_inputs(step, planned, entry, links)
}

fn bind_outputs(
    step: &Step,
    manifest: &PrimitiveManifest,
    entry: &Map<String, Value>,
    links: &mut Links,
) -> Result<(), EngineError> {
    let outputs = hash_map(entry, "output_hashes")
        .ok_or_else(|| tamper(step, "output_hashes is missing or malformed"))?;
    if !outputs.keys().eq(manifest.outputs.keys()) {
        return Err(tamper(
            step,
            "output_hashes does not list the manifest's outputs",
        ));
    }
    for out in &step.outputs {
        let pinned = out.sha256.as_deref();
        if pinned.is_some() && pinned != outputs.get(&out.id).map(String::as_str) {
            return Err(tamper(
                step,
                format!("output {} is pinned to another hash", out.id),
            ));
        }
    }
    for (id, hash) in outputs {
        links.outputs.insert(format!("{}.{id}", step.id), hash);
    }
    Ok(())
}

fn bind_inputs(
    step: &Step,
    planned: &PlannedStep,
    entry: &Map<String, Value>,
    links: &mut Links,
) -> Result<(), EngineError> {
    let inputs = hash_map(entry, "input_hashes")
        .ok_or_else(|| tamper(step, "input_hashes is missing or malformed"))?;
    if !inputs.keys().eq(planned.refs.iter()) {
        return Err(tamper(
            step,
            "input_hashes does not list the step's references",
        ));
    }
    for (reference, hash) in inputs {
        let known = if reference.starts_with("inputs.") {
            links
                .inputs
                .entry(reference.clone())
                .or_insert_with(|| hash.clone())
        } else {
            links.outputs.get(&reference).ok_or_else(|| {
                tamper(
                    step,
                    format!("reads {reference}, which no earlier entry records"),
                )
            })?
        };
        if *known != hash {
            return Err(tamper(
                step,
                format!("{reference} is recorded with two hashes"),
            ));
        }
    }
    Ok(())
}

/// Every reference the step reads, from its `ref` and `list` of `ref` parameters.
fn step_refs(step: &Step, manifest: &PrimitiveManifest) -> BTreeSet<String> {
    let mut refs = BTreeSet::new();
    for (name, value) in &step.params {
        let Some(spec) = manifest.params.get(name) else {
            continue;
        };
        let is_ref = spec.ty == ParamType::Ref
            || (spec.ty == ParamType::List && spec.items == Some(ParamType::Ref));
        if !is_ref {
            continue;
        }
        match value {
            Value::String(s) => {
                refs.insert(s.clone());
            }
            Value::Array(items) => {
                refs.extend(items.iter().filter_map(Value::as_str).map(str::to_string));
            }
            _ => {}
        }
    }
    refs
}

/// Kahn's algorithm, smallest file position first, so a graph whose edges all point back
/// in the file runs in file order.
fn topo_order(nodes: Vec<PlannedStep>) -> Result<Vec<PlannedStep>, EngineError> {
    let n = nodes.len();
    let mut indegree: Vec<usize> = nodes.iter().map(|p| p.deps.len()).collect();
    let mut ready: BTreeSet<usize> = (0..n).filter(|&i| indegree[i] == 0).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(i) = ready.pop_first() {
        order.push(i);
        for (j, node) in nodes.iter().enumerate() {
            if node.deps.contains(&i) {
                indegree[j] -= 1;
                if indegree[j] == 0 {
                    ready.insert(j);
                }
            }
        }
    }
    if let Some(stuck) = (0..n).find(|i| !order.contains(i)) {
        return Err(EngineError::Order {
            step: nodes[stuck].id.clone(),
            reason: "the step graph has a cycle".into(),
        });
    }
    let mut slots: Vec<Option<PlannedStep>> = nodes.into_iter().map(Some).collect();
    Ok(order.into_iter().filter_map(|i| slots[i].take()).collect())
}

/// The bytes of every reference the step reads; `Err` names the first one absent.
fn gather_refs(planned: &PlannedStep, avail: &RefBytes) -> Result<RefBytes, String> {
    planned
        .refs
        .iter()
        .map(|r| match avail.get(r) {
            Some(b) => Ok((r.clone(), b.clone())),
            None => Err(r.clone()),
        })
        .collect()
}

fn handler_err(step: &Step, reason: String) -> EngineError {
    EngineError::Handler {
        step: step.id.clone(),
        reason,
    }
}

/// Exactly the manifest's outputs, or an error naming the first extra or missing one.
fn manifest_outputs(
    step: &Step,
    manifest: &PrimitiveManifest,
    mut outputs: BTreeMap<String, Vec<u8>>,
) -> Result<BTreeMap<String, Vec<u8>>, EngineError> {
    if let Some(extra) = outputs.keys().find(|k| !manifest.outputs.contains_key(*k)) {
        return Err(handler_err(
            step,
            format!("returned undeclared output {extra}"),
        ));
    }
    let mut kept = BTreeMap::new();
    for id in manifest.outputs.keys() {
        let bytes = outputs
            .remove(id)
            .ok_or_else(|| handler_err(step, format!("did not return output {id}")))?;
        kept.insert(id.clone(), bytes);
    }
    Ok(kept)
}

/// A verdict for every contract the step or its manifest cites: `pass`/`fail` for a
/// runtime check, `build` otherwise.
fn contract_verdicts(
    step: &Step,
    manifest: &PrimitiveManifest,
    checks: &BTreeMap<String, bool>,
) -> Result<BTreeMap<String, Verdict>, EngineError> {
    let runtime: BTreeSet<&str> = manifest.runtime_checks.iter().map(String::as_str).collect();
    if let Some(extra) = checks.keys().find(|k| !runtime.contains(k.as_str())) {
        return Err(handler_err(
            step,
            format!("reported undeclared check {extra}"),
        ));
    }
    let mut ids: BTreeSet<&str> = manifest
        .contracts
        .iter()
        .chain(&step.contracts)
        .map(String::as_str)
        .collect();
    ids.extend(&runtime);
    let mut verdicts = BTreeMap::new();
    for id in ids {
        let verdict = if runtime.contains(id) {
            match checks.get(id) {
                Some(true) => Verdict::Pass,
                Some(false) => Verdict::Fail,
                None => return Err(handler_err(step, format!("did not report check {id}"))),
            }
        } else {
            Verdict::Build
        };
        verdicts.insert(id.to_string(), verdict);
    }
    Ok(verdicts)
}

fn red_of(verdicts: &BTreeMap<String, Verdict>) -> Vec<String> {
    verdicts
        .iter()
        .filter(|(_, v)| **v == Verdict::Fail)
        .map(|(c, _)| c.clone())
        .collect()
}

fn compare_str(class: CompareClass) -> &'static str {
    match class {
        CompareClass::Bytes => "bytes",
        CompareClass::Float => "float",
        CompareClass::Metric => "metric",
    }
}

fn compare_rule(manifest: &PrimitiveManifest) -> Map<String, Value> {
    manifest
        .outputs
        .iter()
        .map(|(id, o)| (id.clone(), Value::String(compare_str(o.compare).into())))
        .collect()
}

fn metric_bound(metric: &Value) -> Option<Bound> {
    let obj = metric.as_object()?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let value = obj
        .get("bound")
        .or_else(|| obj.get("value"))
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)?;
    Some(Bound {
        name: name.to_string(),
        value,
    })
}

/// The step's bound (or metric bound) for `output`, else the manifest's default.
fn output_bound(step: &Step, manifest: &PrimitiveManifest, output: &str) -> Option<Bound> {
    let spec = manifest.outputs.get(output)?;
    let step_out = step.outputs.iter().find(|o| o.id == output);
    let explicit = match (spec.compare, step_out) {
        (CompareClass::Bytes, _) | (_, None) => None,
        (CompareClass::Float, Some(o)) => o.bound.clone(),
        (CompareClass::Metric, Some(o)) => o.metric.as_ref().and_then(metric_bound),
    };
    explicit.or_else(|| spec.default_bound.clone())
}

fn with_measured(rule: AppliedRule, measured: f64) -> AppliedRule {
    match rule {
        AppliedRule::Bound { name, value, .. } => AppliedRule::Bound {
            name,
            value,
            measured: Some(measured),
        },
        AppliedRule::Bytes => AppliedRule::Bytes,
    }
}

fn receipt(step: &Step, output: &str, rule: AppliedRule, status: OutputStatus) -> OutputReceipt {
    OutputReceipt {
        step: step.id.clone(),
        output: output.to_string(),
        rule,
        status,
    }
}

fn compute_fields(
    step: &Step,
    manifest: &PrimitiveManifest,
    env: &RunEnv,
    input_hashes: Map<String, Value>,
    output_hashes: Map<String, Value>,
    verdicts: &BTreeMap<String, Verdict>,
) -> Result<Map<String, Value>, EngineError> {
    let decl = step_decl_sha256(step, Some(manifest)).map_err(RecordError::from)?;
    let verdicts: Map<String, Value> = verdicts
        .iter()
        .map(|(c, v)| (c.clone(), Value::String(v.as_str().into())))
        .collect();
    let mut f = Map::new();
    let s = |v: &str| Value::String(v.to_string());
    f.insert("step_id".into(), s(&step.id));
    f.insert("step_kind".into(), s(StepKind::Primitive.as_str()));
    f.insert("step_decl_sha256".into(), Value::String(decl));
    f.insert("manifest_sha256".into(), Value::String(manifest.sha256()?));
    f.insert("apr_version".into(), s(&env.apr_version));
    f.insert("apr_build_sha256".into(), s(&env.apr_build_sha256));
    f.insert("execution_class".into(), env.execution_class.to_value());
    f.insert("input_hashes".into(), Value::Object(input_hashes));
    f.insert("output_hashes".into(), Value::Object(output_hashes));
    f.insert("compare_rule".into(), Value::Object(compare_rule(manifest)));
    f.insert("contract_verdicts".into(), Value::Object(verdicts));
    f.insert(
        "contract_index_sha256".into(),
        s(&env.contract_index_sha256),
    );
    Ok(f)
}

#[cfg(test)]
mod tests;
