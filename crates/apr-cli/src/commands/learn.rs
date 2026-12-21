//! `apr learn` CLI command (APR-LEARN-001).
use crate::error::CliError;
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
pub(crate) fn run_to(args: &LearnArgs, json: bool, out: &mut impl Write) -> Result<(), CliError> {
    let quant = QuantFormat::parse(&args.quant).map_err(fail)?;
    let ctx = KernelContext {
        shape: [args.m, args.k, args.n],
        quant,
        batch: args.batch,
        sm_tier: args.sm_tier,
    };
    let mut pol = MacroKernelPolicy::new(1.0).map_err(fail)?;
    let (arm, a) = match args.reward {
        Some(r) => {
            let (i, a, _) = pol.step_env(&mut (ctx, r)).map_err(fail)?;
            (i, a)
        }
        None => pol.select(&ctx),
    };
    let (w, t, p, d) = (a.num_warps, a.tile_size, a.prefetch_dist, a.dispatch_path);
    let u: u64 = pol.updates.iter().sum();
    let s = if json {
        format!("{{\"arm\":{arm},\"num_warps\":{w},\"tile_size\":{t},\"prefetch_dist\":{p},\"dispatch_path\":{d},\"updates\":{u}}}\n")
    } else {
        format!("arm={arm} warps={w} tile={t} prefetch={p} path={d} updates={u}\n")
    };
    out.write_all(s.as_bytes()).map_err(fail)
}
#[cfg(test)]
#[path = "learn_tests.rs"]
mod tests;
