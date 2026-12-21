//! `apr learn` CLI command (APR-LEARN-001).
use crate::{error::CliError, Cli, Commands, ModelOpsCommands};
use aprender::online::learn_policy::*;
use aprender::online::rlvr_timing::{score_timing, TimingSamples, TimingVerdict, ROUNDS};
use aprender::online::rlvr_verifier::{check_parity, check_safety, checked_shape_lens};
use batuta_common::cli_roles::{FreeText, OutputPath};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::time::Instant;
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
    #[arg(long)]
    pub num_warps: Option<u8>,
    #[arg(long)]
    pub tile_size: Option<u16>,
    #[arg(long)]
    pub verify_parity: bool,
    #[arg(long)]
    pub verify_timing: bool,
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
pub(crate) fn verify_probe_against_oracle(cand: &[f32]) -> Result<f32, CliError> {
    let a_in: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.75).collect();
    let b_in: Vec<f32> = (0..32).map(|i| i as f32 * 0.3 - 4.5).collect();
    let oracle: Vec<f32> = (0..2)
        .flat_map(|r| {
            let (ai, bi) = (&a_in, &b_in);
            (0..2).map(move |c| {
                (0..16)
                    .map(|t| f64::from(ai[r * 16 + t]) * f64::from(bi[t * 2 + c]))
                    .sum::<f64>() as f32
            })
        })
        .collect();
    check_parity((2, 16, 2), cand, &oracle)
        .map_err(|v| fail(format!("parity check failed: {v:?}")))?;
    Ok(cand.iter().copied().sum())
}
pub(crate) fn collect_paired_samples(
    mut measure: impl FnMut(bool) -> Result<f64, CliError>,
) -> Result<TimingSamples, CliError> {
    let mut anc = [measure(false)?, measure(false)?, measure(false)?];
    anc.sort_by(f64::total_cmp);
    let cand_first = [
        true, false, false, true, true, false, false, true, true, false, false, true,
    ];
    let (mut candidate_us, mut baseline_us) = ([0.0; ROUNDS], [0.0; ROUNDS]);
    for (r, &cf) in cand_first.iter().enumerate() {
        let (x, y) = (measure(cf)?, measure(!cf)?);
        (candidate_us[r], baseline_us[r]) = if cf { (x, y) } else { (y, x) };
    }
    Ok(TimingSamples {
        candidate_us,
        baseline_us,
        cand_first,
        anchor_us: anc[1],
    })
}
fn measure_probe_timing() -> Result<TimingSamples, CliError> {
    let a = aprender::primitives::Matrix::from_vec(16, 32, vec![0.25; 512]).map_err(fail)?;
    let b = aprender::primitives::Matrix::from_vec(32, 16, vec![-0.5; 512]).map_err(fail)?;
    let run = |reps: u32| -> Result<f64, CliError> {
        let t0 = Instant::now();
        (0..reps)
            .try_for_each(|_| a.matmul(&b).map(|m| drop(std::hint::black_box(m))))
            .map_err(fail)?;
        Ok(t0.elapsed().as_secs_f64() * 1e6)
    };
    let mut reps = 1u32;
    while reps < 64 && run(reps)? < 500.0 {
        reps *= 2;
    }
    collect_paired_samples(|_| run(reps))
}
pub(crate) fn run_to(a: &LearnArgs, json: bool, out: &mut impl Write) -> Result<(), CliError> {
    run_to_with_hooks(a, json, out, None, None)
}
pub(crate) fn run_to_with_hooks(
    a: &LearnArgs,
    json: bool,
    out: &mut impl Write,
    cand_override: Option<&[f32]>,
    timing_override: Option<TimingSamples>,
) -> Result<(), CliError> {
    if a.reward.is_some() && a.verify_timing {
        return Err(fail("--reward and --verify-timing are mutually exclusive"));
    }
    let quant = QuantFormat::parse(&a.quant).map_err(fail)?;
    let (m, k, n, b, sm, q) = (a.m, a.k, a.n, a.batch, a.sm_tier, &a.quant);
    checked_shape_lens((m, k, n)).ok_or_else(|| fail("invalid shape dimensions"))?;
    let ctx = KernelContext([m, k, n], quant, b, sm);
    let (mut pol, loaded_raw) = load_or_new(a)?;
    let (arm, mut act) = match a.reward {
        Some(r) => {
            let (i, act, _) = pol.step_env(&mut (ctx, r)).map_err(fail)?;
            (i, act)
        }
        None => pol.select(&ctx),
    };
    if let Some(w) = a.num_warps {
        act.num_warps = w;
    }
    if let Some(t) = a.tile_size {
        act.tile_size = t;
    }
    check_safety(act).map_err(|e| fail(format!("unsafe kernel action: {e:?}")))?;
    let parity_sum = if a.verify_parity {
        let owned;
        let cand_slice = match cand_override {
            Some(c) => c,
            None => {
                let a_in: Vec<f32> = (0..32).map(|i| i as f32 * 0.25 - 3.75).collect();
                let b_in: Vec<f32> = (0..32).map(|i| i as f32 * 0.3 - 4.5).collect();
                owned = aprender::primitives::Matrix::from_vec(2, 16, a_in)
                    .and_then(|ma| ma.matmul(&aprender::primitives::Matrix::from_vec(16, 2, b_in)?))
                    .map_err(fail)?;
                owned.as_slice()
            }
        };
        Some(verify_probe_against_oracle(cand_slice)?)
    } else {
        None
    };
    let mut observed = a.reward.is_some();
    let timing_tag = if a.verify_timing {
        let samples = timing_override.map_or_else(measure_probe_timing, Ok)?;
        let verdict = score_timing(&samples);
        if let Some(r) = verdict.bandit_reward() {
            pol.observe(&ctx, arm, r as f32).map_err(fail)?;
            observed = true;
        }
        Some(match verdict {
            TimingVerdict::Verified { .. } => "verified",
            TimingVerdict::NoSpeedup => "no_speedup",
            TimingVerdict::Inconclusive(_) => "inconclusive",
        })
    } else {
        None
    };
    let bytes = match loaded_raw {
        Some(raw) if !observed => raw,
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
        let pj = parity_sum.map_or(String::new(), |s| format!(",\"parity_sum\":{s:.2}"));
        let tj = timing_tag.map_or(String::new(), |v| format!(",\"timing_verdict\":\"{v}\""));
        writeln!(out, "{{\"arm\":{arm},\"num_warps\":{w},\"tile_size\":{t},\"prefetch_dist\":{p},\"dispatch_path\":{d},\"updates\":{u},\"score\":{sc:.4},\"m\":{m},\"k\":{k},\"n\":{n},\"quant\":\"{q}\",\"batch\":{b},\"sm_tier\":{sm},\"sha256\":\"{sha}\"{pj}{tj}}}")
    } else {
        let pv = parity_sum.map_or(String::new(), |s| format!(" parity_sum={s:.2}"));
        let tv = timing_tag.map_or(String::new(), |v| format!(" timing_verdict={v}"));
        writeln!(out, "arm={arm} warps={w} tile={t} prefetch={p} path={d} updates={u} score={sc:.4} shape={m}x{k}x{n} quant={q} batch={b} sm={sm} sha256={sha}{pv}{tv}")
    }
    .map_err(fail)
}
#[cfg(test)]
#[path = "learn_tests.rs"]
mod tests;
