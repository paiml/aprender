//! Local model-invocation gate and sealed [`InvocationToken`] (`UMD-01a`).
use std::path::{Path, PathBuf};

use crate::commands::model_header;
use crate::error::{CliError, Result};

pub const DISCRETE_VRAM_RESERVE_NUM: u64 = 15;
pub const UMA_RESERVE_NUM: u64 = 25;

#[derive(Debug)]
pub struct InvocationToken(());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget(pub &'static str, pub u64, pub bool);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvocationContext {
    pub path: PathBuf,
    pub shards: Vec<PathBuf>,
    pub architecture: String,
    pub banner: String,
}

/// Discover `*-NNNNN-of-MMMMM.gguf` sibling shards; fail closed naming the missing shard.
pub fn discover_split_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let f = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let (stem, ext) = match f.rsplit_once('.') {
        Some((s, e)) if e.eq_ignore_ascii_case("gguf") => (s, e),
        _ => return Ok(vec![path.into()]),
    };
    let Some((x, o)) = stem.rsplit_once("-of-") else {
        return Ok(vec![path.into()]);
    };
    let Some((base, i)) = x.rsplit_once('-') else {
        return Ok(vec![path.into()]);
    };
    let (idx, tot) = (i.parse::<u32>().unwrap_or(0), o.parse::<u32>().unwrap_or(0));
    if i.len() != 5 || o.len() != 5 || idx == 0 || tot == 0 || idx > tot {
        return Ok(vec![path.into()]);
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(tot as usize);
    for k in 1..=tot {
        let name = format!("{base}-{k:05}-of-{tot:05}.{ext}");
        let shard = dir.join(&name);
        if !shard.exists() {
            return Err(CliError::MissingCompanionFile(format!("missing: {name}")));
        }
        out.push(shard);
    }
    Ok(out)
}

/// Compute MoE-aware VRAM/UMA placement (`u128` math, 15% discrete / 25% UMA, exit 14).
pub fn compute_placement(
    arch: &str,
    req: u64,
    b: MemoryBudget,
    gpu: bool,
) -> Result<(u64, u64, String)> {
    let pct = [DISCRETE_VRAM_RESERVE_NUM, UMA_RESERVE_NUM][usize::from(b.2)];
    let usable = ((b.1 as u128) * u128::from(100 - pct) / 100) as u64;
    let (rm, um, bk) = (req >> 20, usable >> 20, b.0);
    let banner = format!("[apr] backend={bk} arch={arch} req_mib={rm} usable_mib={um} res={pct}%");
    if gpu && (usable == 0 || req > usable) {
        eprintln!("{banner}");
        return Err(CliError::BackendUnavailable(format!(
            "{rm} MiB > {um} MiB ({pct}% reserve)"
        )));
    }
    Ok((usable, pct, banner))
}

/// Parse `APR_VRAM_BUDGET_MIB`; fail closed (exit 14) on any unparseable value.
pub fn parse_vram_budget_mib(raw: &str) -> Result<(MemoryBudget, bool)> {
    let mib = raw.parse::<u64>().map_err(|_| {
        CliError::BackendUnavailable(format!("invalid APR_VRAM_BUDGET_MIB={raw:?}"))
    })?;
    Ok((
        MemoryBudget("gpu", mib.saturating_mul(1 << 20), false),
        true,
    ))
}

/// Resolve live memory budget from `APR_VRAM_BUDGET_MIB` (GPU gate when set, CPU when unset).
pub fn live_budget_from_env() -> Result<(MemoryBudget, bool)> {
    match std::env::var("APR_VRAM_BUDGET_MIB") {
        Ok(raw) => parse_vram_budget_mib(&raw),
        Err(std::env::VarError::NotPresent) => Ok((MemoryBudget("cpu", u64::MAX, false), false)),
        Err(std::env::VarError::NotUnicode(_)) => Err(CliError::BackendUnavailable(
            "non-UTF8 APR_VRAM_BUDGET_MIB".into(),
        )),
    }
}

/// Validate a local model path, probe GGUF header without `MAP_POPULATE`, check memory budget,
/// and mint a sealed [`InvocationToken`].
pub fn open_local_invocation(
    path: &Path,
    b: MemoryBudget,
    gpu: bool,
) -> Result<(InvocationContext, InvocationToken)> {
    if !path.exists() {
        return Err(CliError::FileNotFound(path.to_path_buf()));
    }
    let shards = discover_split_shards(path)?;
    let is_gguf = model_header::read_prefix(path, 4).ok().as_deref() == Some(b"GGUF".as_slice());
    let arch = if is_gguf {
        model_header::gguf_arch_and_tensors(path)
            .ok_or_else(|| CliError::InvalidModelFile {
                format: "GGUF",
                message: format!("{}: corrupt GGUF header", path.display()),
            })?
            .0
    } else {
        "unknown".into()
    };
    let bytes: u64 = shards
        .iter()
        .map(|s| Ok(std::fs::metadata(s)?.len()))
        .sum::<Result<_>>()?;
    let (_, _, banner) = compute_placement(&arch, bytes, b, gpu)?;
    let ctx = InvocationContext {
        path: path.to_path_buf(),
        shards,
        architecture: arch,
        banner,
    };
    Ok((ctx, InvocationToken(())))
}

/// Gate `--no-weights` invocations: local paths go through [`open_local_invocation`]; bare repo IDs
/// that do not exist on disk still pass [`compute_placement`] before minting [`InvocationToken`].
pub fn open_no_weights_invocation(
    path: &Path,
    b: MemoryBudget,
    gpu: bool,
) -> Result<InvocationToken> {
    if path.exists() {
        return open_local_invocation(path, b, gpu).map(|(_, tok)| tok);
    }
    compute_placement("unknown", 0, b, gpu)?;
    Ok(InvocationToken(()))
}

#[cfg(test)]
#[path = "invocation_context_tests.rs"]
mod tests;
