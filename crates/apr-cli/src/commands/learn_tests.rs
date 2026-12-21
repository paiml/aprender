use super::*;
use crate::{Cli, Commands, ModelOpsCommands};
use clap::Parser;

fn make_args(quant: &str, reward: Option<f32>) -> LearnArgs {
    LearnArgs {
        m: 4096,
        k: 4096,
        n: 1,
        quant: quant.to_string(),
        batch: 1,
        sm_tier: 89,
        reward,
    }
}

#[test]
fn run_to_formats_text_json_and_updates_on_reward() {
    let mut text = Vec::new();
    run_to(&make_args("q4k", None), false, &mut text).expect("text");
    assert_eq!(
        String::from_utf8(text).expect("utf8"),
        "arm=0 warps=4 tile=64 prefetch=1 path=0 updates=0\n"
    );

    let mut json = Vec::new();
    run_to(&make_args("q5k", Some(1.5)), true, &mut json).expect("json");
    assert_eq!(
        String::from_utf8(json).expect("utf8"),
        "{\"arm\":0,\"num_warps\":4,\"tile_size\":64,\"prefetch_dist\":1,\"dispatch_path\":0,\"updates\":1}\n"
    );
}

#[test]
fn run_to_fails_closed_on_bad_quant_or_reward() {
    assert!(run_to(&make_args("bogus", None), false, &mut Vec::new()).is_err());
    assert!(run_to(&make_args("q4k", Some(-0.1)), false, &mut Vec::new()).is_err());
    assert!(run_to(&make_args("q4k", Some(f32::NAN)), false, &mut Vec::new()).is_err());
}

#[test]
fn cli_parses_apr_learn_subcommand() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let cli = Cli::try_parse_from([
                "apr",
                "learn",
                "--quant",
                "q5k",
                "--m",
                "1024",
                "--k",
                "2048",
                "--n",
                "4",
                "--batch",
                "2",
                "--sm-tier",
                "121",
                "--reward",
                "0.75",
            ])
            .expect("parse apr learn");
            match cli.command.as_ref() {
                Commands::ModelOps(ModelOpsCommands::Learn(args)) => {
                    assert_eq!(
                        (args.m, args.k, args.n, args.batch, args.sm_tier),
                        (1024, 2048, 4, 2, 121)
                    );
                    assert_eq!(args.quant, "q5k");
                    assert_eq!(args.reward, Some(0.75));
                }
                other => panic!("expected Learn, got {other:?}"),
            }
        })
        .expect("spawn")
        .join()
        .expect("join");
}
