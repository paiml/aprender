//! Unified model-invocation context and sealed [`InvocationToken`] (`UMD-01`).
use std::path::{Path, PathBuf};

use clap::Args;

use crate::commands::model_header;
use crate::error::{CliError, Result};
use crate::ModelRef;

pub const DISCRETE_VRAM_RESERVE_NUM: u64 = 15;
pub const UMA_RESERVE_NUM: u64 = 25;

#[derive(Debug, Clone, Args)]
pub struct CommonModelParams {
    #[arg(value_name = "MODEL")]
    pub model: ModelRef,
    #[arg(long = "gpu-layers", visible_alias = "ngl")]
    pub gpu_layers: Option<String>,
    #[arg(long)]
    pub backend: Option<String>,
    #[arg(long = "ctx-size")]
    pub ctx_size: Option<usize>,
    #[arg(long)]
    pub mtp: Option<usize>,
    #[arg(long)]
    pub endpoint: Option<String>,
    #[arg(long)]
    pub offline: bool,
}

#[derive(Debug)]
pub struct InvocationToken(());

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedModelSpec {
    Local(PathBuf, Vec<PathBuf>),
    HfUri(String, Option<String>, Option<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedModelKind {
    Causal,
    Embedding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerbModelKind {
    Causal,
    Embedding,
    Rerank,
    Inspect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget(pub &'static str, pub u64, pub bool);

#[derive(Debug, Clone)]
pub struct InvocationContext {
    pub spec: ResolvedModelSpec,
    pub architecture: String,
    pub model_kind: DetectedModelKind,
    pub banner: String,
}

fn split_part<'a>(s: &'a str, sep: char, tag: &str) -> Result<(&'a str, Option<String>)> {
    match s.split_once(sep) {
        Some((l, r)) if !r.is_empty() => Ok((l, Some(r.into()))),
        Some(_) => Err(CliError::InvalidInput(format!("empty {tag}: {s}"))),
        None => Ok((s, None)),
    }
}

pub fn resolve_model_spec(raw: &str, offline: bool) -> Result<ResolvedModelSpec> {
    let spec = match raw.trim() {
        "qwen4:35b-a3b" => "hf://unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        other => other,
    };
    if spec.is_empty() {
        return Err(CliError::InvalidInput("empty model specifier".into()));
    }
    if let Some(rest) = spec.strip_prefix("hf://") {
        let (rq, rev) = split_part(rest, '@', "rev")?;
        let (repo, quant) = split_part(rq, ':', "quant")?;
        if !repo.contains('/') || repo.starts_with('/') || repo.ends_with('/') {
            return Err(CliError::InvalidInput(format!("invalid hf:// repo: {raw}")));
        }
        if offline {
            return Err(CliError::NetworkError(format!("offline refuses {spec}")));
        }
        return Ok(ResolvedModelSpec::HfUri(repo.into(), quant, rev));
    }
    let path = PathBuf::from(spec);
    if !path.exists() {
        return Err(CliError::FileNotFound(path));
    }
    let shards = discover_split_shards(&path)?;
    Ok(ResolvedModelSpec::Local(path, shards))
}

pub fn discover_split_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let f = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some((x, o)) = f.strip_suffix(".gguf").and_then(|s| s.rsplit_once("-of-")) else {
        return Ok(vec![path.into()]);
    };
    let Some((base, i)) = x.rsplit_once('-') else {
        return Ok(vec![path.into()]);
    };
    let (idx, tot) = (i.parse::<u32>().unwrap_or(0), o.parse::<u32>().unwrap_or(0));
    if i.len() != 5 || o.len() != 5 || idx == 0 || tot == 0 {
        return Ok(vec![path.into()]);
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(tot as usize);
    for k in 1..=tot {
        let name = format!("{base}-{k:05}-of-{tot:05}.gguf");
        let shard = dir.join(&name);
        if !shard.exists() {
            return Err(CliError::MissingCompanionFile(format!("missing: {name}")));
        }
        out.push(shard);
    }
    Ok(out)
}

pub fn check_model_kind(arch: &str, verb: VerbModelKind) -> Result<DetectedModelKind> {
    use DetectedModelKind::{Causal, Embedding};
    use VerbModelKind as V;
    let l = arch.to_ascii_lowercase();
    let emb = l.contains("bert") || l.contains("embed") || l.contains("jina") || l.contains("bge");
    let k = if emb { Embedding } else { Causal };
    match (verb, k) {
        (V::Inspect, _) | (V::Causal, Causal) | (V::Embedding | V::Rerank, Embedding) => Ok(k),
        _ => Err(CliError::ValidationFailed(format!("NOT_SUPPORTED: {arch}"))),
    }
}

pub fn compute_placement(
    a: &str,
    r: u64,
    b: MemoryBudget,
    gpu: bool,
) -> Result<(u64, u64, String)> {
    let pct = [DISCRETE_VRAM_RESERVE_NUM, UMA_RESERVE_NUM][usize::from(b.2)];
    let usable = ((b.1 as u128) * u128::from(100 - pct) / 100) as u64;
    let (rm, um, bk) = (r >> 20, usable >> 20, b.0);
    let banner = format!("[apr] backend={bk} arch={a} req_mib={rm} usable_mib={um} res={pct}%");
    if gpu && (usable == 0 || r > usable) {
        eprintln!("{banner}");
        return Err(CliError::BackendUnavailable(format!(
            "{rm} MiB > {um} MiB ({pct}% reserve)"
        )));
    }
    Ok((usable, pct, banner))
}

impl InvocationContext {
    pub fn open_with_budget(
        p: &CommonModelParams,
        v: VerbModelKind,
        b: MemoryBudget,
    ) -> Result<(Self, InvocationToken)> {
        let spec = resolve_model_spec(p.model.as_ref(), p.offline)?;
        let (architecture, bytes, model_kind) = match &spec {
            ResolvedModelSpec::Local(path, shards) => {
                let a = model_header::gguf_arch_and_tensors(path).map_or("unknown".into(), |x| x.0);
                let sz = shards
                    .iter()
                    .map(|s| Ok(std::fs::metadata(s)?.len()))
                    .sum::<Result<_>>()?;
                (a.clone(), sz, check_model_kind(&a, v)?)
            }
            ResolvedModelSpec::HfUri(_, _, _) => {
                let emb = matches!(v, VerbModelKind::Embedding | VerbModelKind::Rerank);
                let k = [DetectedModelKind::Causal, DetectedModelKind::Embedding][usize::from(emb)];
                ("remote".into(), 0, k)
            }
        };
        let gpu = p.backend.as_deref().is_some_and(|x| x != "cpu")
            || p.gpu_layers.as_deref().is_some_and(|x| x != "0");
        let (_, _, banner) = compute_placement(&architecture, bytes, b, gpu)?;
        eprintln!("{banner}");
        let ctx = Self {
            spec,
            architecture,
            model_kind,
            banner,
        };
        Ok((ctx, InvocationToken(())))
    }

    pub fn open(p: &CommonModelParams, v: VerbModelKind) -> Result<(Self, InvocationToken)> {
        Self::open_with_budget(p, v, MemoryBudget("cpu", u64::MAX, false))
    }
}

#[cfg(test)]
#[path = "invocation_context_tests.rs"]
mod tests;
