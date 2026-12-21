//! `apr learn` CLI command (APR-LEARN-001).
use crate::{error::CliError, Cli, Commands, ModelOpsCommands};
use aprender::online::learn_policy::*;
use std::io::Write;
const Q: [&str; 5] = ["q4k", "q5k", "q6k", "iq4nl", "q8_0"];
#[derive(clap::Args, Debug)]
pub struct LearnArgs {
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
pub(crate) fn dispatch_to(cli: &Cli, out: &mut impl Write) -> Option<Result<(), CliError>> {
    let Commands::ModelOps(ModelOpsCommands::Learn(a)) = cli.command.as_ref() else {
        return None;
    };
    Some(run_to(a, cli.json, out))
}
pub(crate) fn run_to(a: &LearnArgs, json: bool, out: &mut impl Write) -> Result<(), CliError> {
    let quant = QuantFormat::parse(&a.quant).map_err(fail)?;
    let (m, k, n, b, sm, q) = (a.m, a.k, a.n, a.batch, a.sm_tier, &a.quant);
    let ctx = KernelContext([m, k, n], quant, b, sm);
    let mut pol = MacroKernelPolicy::new(1.0).map_err(fail)?;
    let (arm, act) = match a.reward {
        Some(r) => {
            let (i, act, _) = pol.step_env(&mut (ctx, r)).map_err(fail)?;
            (i, act)
        }
        None => pol.select(&ctx),
    };
    let (w, t, p, d) = (
        act.num_warps,
        act.tile_size,
        act.prefetch_dist,
        act.dispatch_path,
    );
    let (u, sc) = (pol.updates.iter().sum::<u64>(), pol.score(&ctx, arm));
    if json {
        writeln!(out, "{{\"arm\":{arm},\"num_warps\":{w},\"tile_size\":{t},\"prefetch_dist\":{p},\"dispatch_path\":{d},\"updates\":{u},\"score\":{sc:.4},\"m\":{m},\"k\":{k},\"n\":{n},\"quant\":\"{q}\",\"batch\":{b},\"sm_tier\":{sm}}}")
    } else {
        writeln!(out, "arm={arm} warps={w} tile={t} prefetch={p} path={d} updates={u} score={sc:.4} shape={m}x{k}x{n} quant={q} batch={b} sm={sm}")
    }.map_err(fail)
}
#[cfg(test)]
#[path = "learn_tests.rs"]
mod tests;
