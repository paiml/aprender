use crate::{Cli, Commands};
use clap::Parser;
use std::process::ExitCode;

fn run_with_large_stack(f: fn()) {
    // Parsing the full `Cli` needs more stack than a debug test thread has.
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(f)
        .expect("spawn test thread")
        .join()
        .expect("test panicked");
}

#[test]
fn apr_contract_alias_parses_identically_to_apr_pv() {
    run_with_large_stack(|| {
        for sub_args in [
            vec!["validate", "contracts/apr-cli-commands-v1.yaml"],
            vec!["status", "contracts/apr-cli-commands-v1.yaml"],
            vec!["audit", "contracts/apr-cli-commands-v1.yaml"],
            vec!["lint", "contracts/"],
        ] {
            let mut contract_argv = vec!["apr", "contract"];
            contract_argv.extend_from_slice(&sub_args);
            let mut pv_argv = vec!["apr", "pv"];
            pv_argv.extend_from_slice(&sub_args);

            let c_cli = Cli::try_parse_from(&contract_argv).expect("apr contract must parse");
            let p_cli = Cli::try_parse_from(&pv_argv).expect("apr pv must parse");
            assert!(
                matches!(*c_cli.command, Commands::Pv(_)),
                "apr contract must route to single Commands::Pv mount"
            );
            assert_eq!(
                format!("{:?}", *c_cli.command),
                format!("{:?}", *p_cli.command),
                "apr contract and apr pv must parse identically for {sub_args:?}"
            );
        }
    });
}

#[test]
fn apr_contract_dispatch_exit_code_matches_standalone_pv() {
    run_with_large_stack(|| {
        let Some(contract) = provable_contracts::workspace_path_or_skip!(
            "apr_contract_dispatch_exit_code_matches_standalone_pv",
            "contracts/apr-cli-commands-v1.yaml",
        ) else {
            return;
        };
        let path_str = contract.to_str().expect("utf-8 contract path");

        let pv_ok = aprender_contracts_cli::run_cli_from(["pv", "validate", path_str]);
        let cli = Cli::try_parse_from(["apr", "contract", "validate", path_str])
            .expect("parse apr contract validate");
        let apr_ok = match *cli.command {
            Commands::Pv(cmd) => {
                let code = aprender_contracts_cli::dispatch_exit_code(cmd);
                ExitCode::from(u8::try_from(code).unwrap_or(1))
            }
            other => panic!("expected Commands::Pv, got {other:?}"),
        };
        assert_eq!(pv_ok, ExitCode::SUCCESS);
        assert_eq!(apr_ok, pv_ok);

        // Non-existent contract file must return identical non-zero exit code (not exit 5).
        let missing = "/nonexistent/path/to/missing_contract_v1.yaml";
        let pv_err = aprender_contracts_cli::run_cli_code(["pv", "validate", missing]);
        let cli_err = Cli::try_parse_from(["apr", "contract", "validate", missing])
            .expect("parse apr contract validate missing");
        let apr_err = match *cli_err.command {
            Commands::Pv(cmd) => aprender_contracts_cli::dispatch_exit_code(cmd),
            other => panic!("expected Commands::Pv, got {other:?}"),
        };
        assert_ne!(pv_err, 0);
        assert_ne!(
            apr_err, 5,
            "must not wrap in CliError::ValidationFailed (5)"
        );
        assert_eq!(apr_err, pv_err);
    });
}
