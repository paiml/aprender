//! Local model-invocation gate and [`InvocationToken`] sealed against safe code (`UMD-01a`).
#![forbid(unsafe_code)]
use crate::commands::model_header;
use crate::error::{CliError, Result};
use std::path::{Path, PathBuf};

pub const DISCRETE_VRAM_RESERVE_NUM: u64 = 15;
pub const UMA_RESERVE_NUM: u64 = 25;
#[derive(Debug)]
pub struct InvocationToken(&'static ());
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget(pub &'static str, pub u64, pub bool);
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvocationContext {
    pub path: PathBuf,
    pub shards: Vec<PathBuf>,
    pub architecture: String,
    pub banner: String,
}
type OpenOut = (InvocationContext, InvocationToken);

/// Discover `*-NNNNN-of-MMMMM.gguf` sibling shards; fail closed naming the missing shard.
pub fn discover_split_shards(path: &Path) -> Result<Vec<PathBuf>> {
    let f = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    let Some((((base, i), o), ext)) = f
        .rsplit_once('.')
        .filter(|(_, e)| e.eq_ignore_ascii_case("gguf"))
        .and_then(|(s, e)| s.rsplit_once("-of-").map(|(x, o)| (x, o, e)))
        .and_then(|(x, o, e)| x.rsplit_once('-').map(|(b, i)| (((b, i), o), e)))
    else {
        return Ok(vec![path.into()]);
    };
    let ok_d = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    let (idx, tot) = (i.parse::<u32>().unwrap_or(0), o.parse::<u32>().unwrap_or(0));
    if !ok_d(i) || !ok_d(o) || idx == 0 || tot == 0 || idx > tot {
        return Ok(vec![path.into()]);
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(tot as usize);
    for k in 1..=tot {
        let name = format!("{base}-{k:05}-of-{tot:05}.{ext}");
        let shard = if k == idx {
            path.to_path_buf()
        } else {
            dir.join(&name)
        };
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
    let b = MemoryBudget("gpu", mib.saturating_mul(1 << 20), false);
    Ok((b, true))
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
fn is_bare_hf_repo(p: &Path) -> bool {
    let ok =
        |s: &str| !s.is_empty() && !s.starts_with('.') && !s.contains("..") && !s.contains('/');
    p.to_str()
        .and_then(|s| {
            (!s.chars()
                .any(|c| c == ':' || c == '\0' || c.is_whitespace()))
            .then(|| s.split_once('/'))?
        })
        .is_some_and(|(o, r)| ok(o) && ok(r) && !r.to_ascii_lowercase().ends_with(".gguf"))
}
fn open_invocation(p: &Path, b: MemoryBudget, gpu: bool, remote: bool) -> Result<OpenOut> {
    let (shards, arch, bytes) = if p.exists() {
        let shards = discover_split_shards(p)?;
        let is_gguf = model_header::read_prefix(p, 4).ok().as_deref() == Some(b"GGUF".as_slice());
        let arch = if !is_gguf {
            "unknown".into()
        } else {
            let err = || CliError::InvalidModelFile {
                format: "GGUF",
                message: format!("{}: corrupt GGUF header", p.display()),
            };
            model_header::gguf_arch_and_tensors(p).ok_or_else(err)?.0
        };
        let bytes = shards
            .iter()
            .map(|s| Ok(std::fs::metadata(s)?.len()))
            .sum::<Result<u64>>()?;
        (shards, arch, bytes)
    } else if remote && is_bare_hf_repo(p) {
        (vec![], "unknown".into(), 0)
    } else {
        return Err(CliError::FileNotFound(p.to_path_buf()));
    };
    let (_, _, banner) = compute_placement(&arch, bytes, b, gpu)?;
    let ctx = InvocationContext {
        path: p.into(),
        shards,
        architecture: arch,
        banner,
    };
    Ok((ctx, InvocationToken(&())))
}
/// Validate a local model path, probe GGUF header, check memory budget, and mint [`InvocationToken`].
pub fn open_local_invocation(p: &Path, b: MemoryBudget, gpu: bool) -> Result<OpenOut> {
    open_invocation(p, b, gpu, false)
}
/// Gate `--no-weights`: local paths and bare HF `org/repo` IDs go through the single mint site.
pub fn open_no_weights_invocation(p: &Path, b: MemoryBudget, gpu: bool) -> Result<InvocationToken> {
    open_invocation(p, b, gpu, true).map(|(_, tok)| tok)
}
#[cfg(test)]
#[path = "invocation_context_tests.rs"]
mod tests;
