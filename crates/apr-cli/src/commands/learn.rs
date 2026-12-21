//! `apr learn` CLI command (APR-LEARN-001).
use crate::{error::CliError, Cli, Commands, ModelOpsCommands};
use aprender::online::learn_policy::*;
use batuta_common::cli_roles::{FreeText, OutputPath};
use sha2::{Digest, Sha256};
use std::io::Write;
const Q: [&str; 5] = ["q4k", "q5k", "q6k", "iq4nl", "q8_0"];
#[derive(clap::Args, Debug)]
pub struct LearnArgs {
    #[arg(long, value_name = "FILE")]
    pub policy: Option<OutputPath>,
    #[arg(long, value_name = "SHA256")]
    pub verify_sha256: Option<FreeText>,
    #[arg(long, default_value_t = 4096)]
    pub m: u32,
    #[arg(long, default_value_t = 4096)]
    pub k: u32,
    #[arg(long, default_value_t = 1)]
    pub n: u32,
    #[arg(long, default_value = "q4k", value_parser = Q)]
    pub quant: String,
    #[arg(long, default_value_t = 1)]
    pub batch: u32,
    #[arg(long, default_value_t = 89)]
    pub sm_tier: u32,
    #[arg(long)]
    pub reward: Option<f32>,
}
fn fail(e: impl std::fmt::Display) -> CliError {
    CliError::ValidationFailed(e.to_string())
}
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
pub(crate) fn dispatch_to(cli: &Cli, out: &mut impl Write) -> Option<Result<(), CliError>> {
    let Commands::ModelOps(ModelOpsCommands::Learn(a)) = cli.command.as_ref() else {
        return None;
    };
    Some(run_to(a, cli.json, out))
}
fn load_or_new(a: &LearnArgs) -> Result<(MacroKernelPolicy, Option<Vec<u8>>), CliError> {
    if let Some(path) = a.policy.as_deref().filter(|p| p.exists()) {
        let raw = std::fs::read(path).map_err(fail)?;
        if let Some(exp) = a.verify_sha256.as_deref() {
            if exp.len() != 64 || !exp.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(fail("verify-sha256 must be 64 hex chars"));
            }
            if !sha256_hex(&raw).eq_ignore_ascii_case(exp) {
                return Err(fail("policy sha256 mismatch"));
            }
        }
        Ok((
            MacroKernelPolicy::load_apr_bytes(&raw).map_err(fail)?,
            Some(raw),
        ))
    } else if a.verify_sha256.is_some() {
        Err(fail("--verify-sha256 requires an existing --policy file"))
    } else {
        Ok((MacroKernelPolicy::new(1.0).map_err(fail)?, None))
    }
}
pub(crate) fn run_to(a: &LearnArgs, json: bool, out: &mut impl Write) -> Result<(), CliError> {
    let quant = QuantFormat::parse(&a.quant).map_err(fail)?;
    let (m, k, n, b, sm, q) = (a.m, a.k, a.n, a.batch, a.sm_tier, &a.quant);
    let ctx = KernelContext([m, k, n], quant, b, sm);
    let (mut pol, loaded_raw) = load_or_new(a)?;
    let (arm, act) = match a.reward {
        Some(r) => {
            let (i, act, _) = pol.step_env(&mut (ctx, r)).map_err(fail)?;
            (i, act)
        }
        None => pol.select(&ctx),
    };
    let bytes = match loaded_raw {
        Some(raw) if a.reward.is_none() => raw,
        _ => {
            let b = pol.save_apr_bytes().map_err(fail)?;
            if let Some(path) = a.policy.as_deref() {
                std::fs::write(path, &b).map_err(fail)?;
            }
            b
        }
    };
    let sha = sha256_hex(&bytes);
    let (w, t, p, d) = (
        act.num_warps,
        act.tile_size,
        act.prefetch_dist,
        act.dispatch_path,
    );
    let (u, sc) = (
        pol.updates.iter().copied().fold(0u64, u64::saturating_add),
        pol.score(&ctx, arm),
    );
    if json {
        writeln!(out, "{{\"arm\":{arm},\"num_warps\":{w},\"tile_size\":{t},\"prefetch_dist\":{p},\"dispatch_path\":{d},\"updates\":{u},\"score\":{sc:.4},\"m\":{m},\"k\":{k},\"n\":{n},\"quant\":\"{q}\",\"batch\":{b},\"sm_tier\":{sm},\"sha256\":\"{sha}\"}}")
    } else {
        writeln!(out, "arm={arm} warps={w} tile={t} prefetch={p} path={d} updates={u} score={sc:.4} shape={m}x{k}x{n} quant={q} batch={b} sm={sm} sha256={sha}")
    }
    .map_err(fail)
}
#[cfg(test)]
#[path = "learn_tests.rs"]
mod tests;
