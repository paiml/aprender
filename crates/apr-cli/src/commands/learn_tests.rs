use super::*;
use crate::{Cli, Commands, ModelOpsCommands};
use clap::Parser;
use std::io;

struct FailWriter;
impl Write for FailWriter {
    fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("write failed"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn make_args(
    m: u32,
    k: u32,
    n: u32,
    quant: &str,
    batch: u32,
    sm_tier: u32,
    reward: Option<f32>,
) -> LearnArgs {
    LearnArgs {
        m,
        k,
        n,
        quant: quant.to_string(),
        batch,
        sm_tier,
        reward,
    }
}

#[test]
fn run_to_reflects_all_context_fields_and_reward_in_text_and_json() {
    let mut text = Vec::new();
    run_to(
        &make_args(4096, 2048, 4, "q4k", 2, 89, None),
        false,
        &mut text,
    )
    .expect("text");
    assert_eq!(
        String::from_utf8(text).expect("utf8"),
        "arm=0 warps=4 tile=64 prefetch=1 path=0 updates=0 score=0.0000 shape=4096x2048x4 quant=q4k batch=2 sm=89\n"
    );

    let mut j1 = Vec::new();
    run_to(
        &make_args(1024, 512, 2, "q5k", 3, 121, Some(1.5)),
        true,
        &mut j1,
    )
    .expect("j1");
    let s1 = String::from_utf8(j1).expect("utf8");
    let mut ref_pol = MacroKernelPolicy::new(1.0).expect("new");
    let ref_ctx = KernelContext([1024, 512, 2], QuantFormat::Q5K, 3, 121);
    ref_pol.observe(&ref_ctx, 0, 1.5).expect("obs");
    let exp_sc = format!("{:.4}", ref_pol.score(&ref_ctx, 0));
    assert_eq!(exp_sc.split('.').nth(1).expect("dp").len(), 4);
    assert_eq!(
        s1,
        format!(
            "{{\"arm\":0,\"num_warps\":4,\"tile_size\":64,\"prefetch_dist\":1,\"dispatch_path\":0,\"updates\":1,\"score\":{exp_sc},\"m\":1024,\"k\":512,\"n\":2,\"quant\":\"q5k\",\"batch\":3,\"sm_tier\":121}}\n"
        )
    );

    // Different reward produces strictly different score (kills reward -> 0.0).
    let mut j2 = Vec::new();
    run_to(
        &make_args(1024, 512, 2, "q5k", 3, 121, Some(0.5)),
        true,
        &mut j2,
    )
    .expect("j2");
    assert_ne!(s1, String::from_utf8(j2).expect("utf8"));
}

#[test]
fn run_to_fails_closed_on_bad_quant_reward_or_io_error() {
    let e_q = run_to(
        &make_args(4096, 4096, 1, "bogus", 1, 89, None),
        false,
        &mut Vec::new(),
    )
    .expect_err("bad quant");
    assert!(e_q.to_string().contains("unknown quant"));
    let e_r = run_to(
        &make_args(4096, 4096, 1, "q4k", 1, 89, Some(-0.1)),
        false,
        &mut Vec::new(),
    )
    .expect_err("neg reward");
    assert!(e_r.to_string().contains("invalid arm or reward"));
    assert!(run_to(
        &make_args(4096, 4096, 1, "q4k", 1, 89, Some(f32::NAN)),
        false,
        &mut Vec::new()
    )
    .is_err());
    // Kills swallowing write_all error.
    assert!(run_to(
        &make_args(4096, 4096, 1, "q4k", 1, 89, None),
        false,
        &mut FailWriter
    )
    .is_err());
}

#[test]
fn cli_parses_defaults_all_quants_and_dispatches_json_vs_text() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            // Kills LearnArgs default mutations.
            let def = Cli::try_parse_from(["apr", "learn"]).expect("default learn");
            match def.command.as_ref() {
                Commands::ModelOps(ModelOpsCommands::Learn(a)) => {
                    assert_eq!((a.m, a.k, a.n, a.batch, a.sm_tier), (4096, 4096, 1, 1, 89));
                    assert_eq!(a.quant, "q4k");
                    assert_eq!(a.reward, None);
                }
                other => panic!("expected Learn, got {other:?}"),
            }

            // Kills value_parser Q mutations across all 5 quants and rejects uppercase/bad.
            for q in ["q4k", "q5k", "q6k", "iq4nl", "q8_0"] {
                assert!(Cli::try_parse_from(["apr", "learn", "--quant", q]).is_ok());
            }
            assert!(Cli::try_parse_from(["apr", "learn", "--quant", "Q4K"]).is_err());
            assert!(Cli::try_parse_from(["apr", "learn", "--quant", "q8"]).is_err());

            // Kills dispatch.rs Learn arm deletion and cli.json -> false.
            let mut buf_txt = Vec::new();
            crate::commands::learn::dispatch_to(&def, &mut buf_txt)
                .expect("dispatched")
                .expect("ok");
            assert!(String::from_utf8(buf_txt)
                .expect("utf8")
                .starts_with("arm=0 "));

            let jcli =
                Cli::try_parse_from(["apr", "--json", "learn", "--reward", "1.0"]).expect("json");
            let mut buf_json = Vec::new();
            crate::commands::learn::dispatch_to(&jcli, &mut buf_json)
                .expect("dispatched")
                .expect("ok");
            assert!(String::from_utf8(buf_json)
                .expect("utf8")
                .starts_with(r#"{"arm":0,"#));

            // Kills dispatch.rs top-level Learn route deletion.
            crate::execute_command(&def).expect("top-level dispatch routes apr learn");

            // Non-Learn command returns None from dispatch_learn_to.
            let other = Cli::try_parse_from(["apr", "surface"]).expect("surface");
            assert!(crate::commands::learn::dispatch_to(&other, &mut Vec::new()).is_none());
        })
        .expect("spawn")
        .join()
        .expect("join");
}
