use super::*;

#[test]
fn parse_cluster_peers_pins_valid_and_every_error_literal() {
    let peers = parse_cluster_peers(" lambda-labs:9000 , gx10:9001 , 10.42.0.18:9002 ")
        .expect("3 valid peers");
    assert_eq!(
        peers,
        vec![
            ClusterPeer {
                host: "lambda-labs".into(),
                port: 9000,
            },
            ClusterPeer {
                host: "gx10".into(),
                port: 9001,
            },
            ClusterPeer {
                host: "10.42.0.18".into(),
                port: 9002,
            },
        ]
    );
    // Same host with different ports is allowed (kills port-omission mutant in seen key).
    let diff_port = parse_cluster_peers("node:9000,node:9001").expect("distinct ports allowed");
    assert_eq!(diff_port.len(), 2);

    // Boundary ports 1 and 65535 (and Rust u16::parse leading '+' form) parse cleanly (F2/F3).
    assert_eq!(
        parse_cluster_peers("a:1,b:65535").expect("boundary ports 1 and 65535"),
        vec![
            ClusterPeer {
                host: "a".into(),
                port: 1,
            },
            ClusterPeer {
                host: "b".into(),
                port: 65535,
            },
        ]
    );
    assert_eq!(
        parse_cluster_peers("a:+9000,b:09001")
            .expect("leading + and leading 0 ports parsed by u16::parse"),
        vec![
            ClusterPeer {
                host: "a".into(),
                port: 9000,
            },
            ClusterPeer {
                host: "b".into(),
                port: 9001,
            },
        ]
    );

    // Missing colon and leading/trailing/consecutive/whitespace-only empty comma segments -> exit 4 (F1/N-8).
    for (raw, bad) in [
        ("a,b:9001", "a"),
        (",a:9000,b:9001", ""),
        ("a:9000,b:9001,", ""),
        ("a:9000,,b:9001", ""),
        ("a:9000, ,b:9001", ""),
        ("a:9000,\t,b:9001", ""),
    ] {
        let no_colon = parse_cluster_peers(raw).expect_err("missing colon / empty segment");
        assert_eq!(no_colon.exit_code_value(), 4, "{raw:?}");
        assert_eq!(
            no_colon.to_string(),
            format!("Invalid input: --cluster peer {bad:?} must be `host:port`")
        );
    }

    // Invalid host: empty, extra colon, bracketed IPv6, whitespace (space/tab/newline/CR/VT/FF/NBSP,
    // including trailing host-side space/tab), and bad-host+bad-port ordering -> exit 4 exact text (B2/B4/N2/S1/S2).
    for (raw, bad) in [
        (":9000,b:9001", ":9000"),
        ("a:b:9000,c:9001", "a:b:9000"),
        ("[::1]:9000,b:9001", "[::1]:9000"),
        ("a b:9000,c:9001", "a b:9000"),
        ("a\tb:9000,c:9001", "a\tb:9000"),
        ("a\nb:9000,c:9001", "a\nb:9000"),
        ("a\rb:9000,c:9001", "a\rb:9000"),
        ("a\x0bb:9000,c:9001", "a\x0bb:9000"),
        ("a\x0cb:9000,c:9001", "a\x0cb:9000"),
        ("a\u{00a0}b:9000,c:9001", "a\u{00a0}b:9000"),
        ("a\u{0085}b:9000,c:9001", "a\u{0085}b:9000"),
        ("a\u{2003}b:9000,c:9001", "a\u{2003}b:9000"),
        ("a\u{3000}b:9000,c:9001", "a\u{3000}b:9000"),
        ("a :9000,b:9001", "a :9000"),
        ("a\t:9000,b:9001", "a\t:9000"),
        ("a b:abc,c:9001", "a b:abc"),
    ] {
        let e = parse_cluster_peers(raw).expect_err("invalid host must fail");
        assert_eq!(e.exit_code_value(), 4, "{raw:?}");
        assert_eq!(
            e.to_string(),
            format!("Invalid input: --cluster peer {bad:?} has invalid host")
        );
    }

    // Invalid port (non-numeric, exact u16::MAX+1=65536, >u16::MAX, negative, empty, leading space) -> exit 4 (B1/S11).
    for (raw, bad) in [
        ("a:abc,b:9001", "a:abc"),
        ("a:65536,b:9001", "a:65536"),
        ("a:70000,b:9001", "a:70000"),
        ("a:-1,b:9001", "a:-1"),
        ("a:,b:9001", "a:"),
        ("a: 9000,b:9001", "a: 9000"),
        ("a:9000, b:abc,c:9001", "b:abc"),
    ] {
        let e = parse_cluster_peers(raw).expect_err("invalid port must fail");
        assert_eq!(e.exit_code_value(), 4, "{raw:?}");
        assert_eq!(
            e.to_string(),
            format!("Invalid input: --cluster peer {bad:?} has invalid port")
        );
    }

    // Port 0 (including leading-zero "00" and signed "+0" / "+00") -> exit 4 exact text (S8/N-7).
    for (raw, bad) in [
        ("a:0,b:9001", "a:0"),
        ("a:00,b:9001", "a:00"),
        ("a:+0,b:9001", "a:+0"),
        ("a:+00,b:9001", "a:+00"),
    ] {
        let port0 = parse_cluster_peers(raw).expect_err("port 0 must fail");
        assert_eq!(port0.exit_code_value(), 4, "{raw:?}");
        assert_eq!(
            port0.to_string(),
            format!("Invalid input: --cluster peer {bad:?} port must be > 0")
        );
    }

    // Case-insensitive duplicate peer (adjacent, non-adjacent, and normalized port "09000") -> exit 4 (S3/S7).
    for (raw, dup_host) in [
        ("NodeA:9000,nodea:9000", "nodea"),
        ("a:9000,A:9000", "A"),
        ("a:9000,b:9001,A:9000", "A"),
        ("a:9000,a:09000", "a"),
    ] {
        let dup = parse_cluster_peers(raw).expect_err("case-insensitive dup");
        assert_eq!(dup.exit_code_value(), 4, "{raw:?}");
        assert_eq!(
            dup.to_string(),
            format!("Invalid input: --cluster contains duplicate peer {dup_host}:9000")
        );
    }

    // Fewer than 2 peers -> exit 4 exact text.
    let one = parse_cluster_peers("a:9000").expect_err("single peer must fail");
    assert_eq!(one.exit_code_value(), 4);
    assert_eq!(
        one.to_string(),
        "Invalid input: --cluster requires at least 2 `host:port` peers"
    );
}

#[test]
fn enforce_cluster_for_serve_pins_none_conflict_valid_and_malformed() {
    let mut cfg = crate::commands::serve::ServerConfig::default();
    assert!(enforce_cluster_for_serve(&cfg).is_ok());
    // S-B: cluster=None with tensor_parallel=Some(...) MUST return Ok(()) (kills checking tp before cluster.is_none()).
    for tp_only in ["1", "auto", "0", ""] {
        cfg.tensor_parallel = Some(tp_only.into());
        assert!(
            enforce_cluster_for_serve(&cfg).is_ok(),
            "cluster=None with tp={tp_only:?} must return Ok(())"
        );
    }
    cfg.tensor_parallel = None;

    // Valid 2-peer cluster (including boundary ports 1/65535 and tab/newline/NBSP trim) -> exit 14 (F2/B4).
    for raw in [
        "lambda-labs:9000,gx10:9001",
        "a:1,b:9001",
        "a:65535,b:9001",
        "a:9000\t,b:9001",
        "\na:9000\n,\u{00a0}b:9001\u{00a0}",
        "a:9000\u{2003},b:9001\x0b",
        "a:9000\r,\u{0085}b:9001\u{3000}",
        "a1:2,a:12",
        "a:9000,b:9000",
    ] {
        cfg.cluster = Some(raw.into());
        let two_err =
            enforce_cluster_for_serve(&cfg).expect_err("cluster must fail closed exit 14");
        assert_eq!(two_err.exit_code_value(), 14, "{raw:?}");
        assert_eq!(
            two_err.to_string(),
            "Backend unavailable: --cluster resolved 2 peers, but single-host apr serve cannot execute distributed stages"
        );
    }

    // Valid 3-peer cluster -> exact peer count 3 (kills hardcoded 2).
    cfg.cluster = Some("a:9000,b:9001,c:9002".into());
    let three_err = enforce_cluster_for_serve(&cfg).expect_err("3-peer cluster must exit 14");
    assert_eq!(three_err.exit_code_value(), 14);
    assert_eq!(
        three_err.to_string(),
        "Backend unavailable: --cluster resolved 3 peers, but single-host apr serve cannot execute distributed stages"
    );

    // Empty and whitespace-only --cluster ("", "   ", "\t\n") -> fail closed exit 4, never Ok(()) (B3/S9).
    for empty_raw in ["", "   ", "\t\n"] {
        cfg.cluster = Some(empty_raw.into());
        let empty_err =
            enforce_cluster_for_serve(&cfg).expect_err("empty/ws --cluster must exit 4");
        assert_eq!(empty_err.exit_code_value(), 4, "{empty_raw:?}");
        assert_eq!(
            empty_err.to_string(),
            "Invalid input: --cluster peer \"\" must be `host:port`"
        );
    }

    // Malformed cluster -> exit 4 with exact text.
    cfg.cluster = Some("only-one:9000".into());
    let bad_err = enforce_cluster_for_serve(&cfg).expect_err("malformed cluster must exit 4");
    assert_eq!(bad_err.exit_code_value(), 4);
    assert_eq!(
        bad_err.to_string(),
        "Invalid input: --cluster requires at least 2 `host:port` peers"
    );

    // Combining --tp (any Some variant: 1, 2, 0, auto, AUTO, "", " ", banana) and --cluster -> exit 4 exact text (N-10/R10).
    for (tp_val, cl_val) in [
        ("1", "only-one:9000"),
        ("1", "a:9000,b:9001"),
        ("2", "a:9000,b:9001"),
        ("0", "a:9000,b:9001"),
        ("auto", "a:9000,b:9001"),
        ("AUTO", "a:9000,b:9001"),
        ("", "a:9000,b:9001"),
        (" ", "a:9000,b:9001"),
        ("banana", "a:9000,b:9001"),
    ] {
        cfg.tensor_parallel = Some(tp_val.into());
        cfg.cluster = Some(cl_val.into());
        let combo_err = enforce_cluster_for_serve(&cfg).expect_err("--tp + --cluster must exit 4");
        assert_eq!(
            combo_err.exit_code_value(),
            4,
            "tp={tp_val:?} cl={cl_val:?}"
        );
        assert_eq!(
            combo_err.to_string(),
            "Invalid input: cannot combine --tp and --cluster in the same serve topology"
        );
    }
}

#[test]
fn subproc_dispatch_serve_subcommand_cluster_hermetic() {
    use clap::Parser;
    if std::env::var_os("APR_TEST_SUBPROC_CLUSTER_SERVE").is_none() {
        let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args([
                "--exact",
                "commands::serve::cluster_config::tests::subproc_dispatch_serve_subcommand_cluster_hermetic",
                "--nocapture",
            ])
            .env("APR_TEST_SUBPROC_CLUSTER_SERVE", "1")
            .env("APR_REGISTRY_FIXTURE", "/nonexistent-fuj15d.json")
            .env("RUST_MIN_STACK", "16777216")
            .env_remove("APR_RESERVE_BYTES")
            .output()
            .expect("spawn hermetic cluster subprocess");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "child failed: stdout={stdout} stderr={stderr}"
        );
        assert!(
            stdout.contains("running 1 test") && stdout.contains("1 passed"),
            "child did not run test: stdout={stdout}"
        );
        return;
    }

    let model = std::env::temp_dir().join(format!("apr-fuj15d-model-{}.gguf", std::process::id()));
    std::fs::write(&model, b"GGUF").expect("write stub gguf");
    let model_str = model.to_string_lossy().into_owned();

    // 1. CLI -> dispatch_serve_subcommand -> serve::run with --cluster a:9000,b:9001 -> exit 14
    // (passes even with APR_REGISTRY_FIXTURE=/nonexistent because --cluster does not touch registry).
    let cli_cl = crate::Cli::try_parse_from([
        "apr",
        "serve",
        "run",
        &model_str,
        "--cluster",
        "a:9000,b:9001",
    ])
    .expect("parse --cluster");
    let crate::Commands::Serve { command } = &*cli_cl.command else {
        panic!("expected Serve command");
    };
    let cl_err = crate::dispatch_serve_subcommand(command, false, false)
        .expect_err("--cluster on single-host serve must exit 14");
    assert_eq!(cl_err.exit_code_value(), 14);
    assert_eq!(
        cl_err.to_string(),
        "Backend unavailable: --cluster resolved 2 peers, but single-host apr serve cannot execute distributed stages"
    );

    // 2. CLI -> dispatch_serve_subcommand -> serve::run with malformed --cluster a:0,b:9001 -> exit 4.
    let cli_bad =
        crate::Cli::try_parse_from(["apr", "serve", "run", &model_str, "--cluster", "a:0,b:9001"])
            .expect("parse malformed --cluster");
    let crate::Commands::Serve { command: cmd_bad } = &*cli_bad.command else {
        panic!("expected Serve command");
    };
    let bad_err =
        crate::dispatch_serve_subcommand(cmd_bad, false, false).expect_err("port 0 must exit 4");
    assert_eq!(bad_err.exit_code_value(), 4);
    assert_eq!(
        bad_err.to_string(),
        "Invalid input: --cluster peer \"a:0\" port must be > 0"
    );

    // 3. Direct serve::run with --cluster (no --tp) -> exit 14 (works identically on inference & non-inference builds).
    let mut cfg = crate::commands::serve::ServerConfig::default();
    cfg.cluster = Some("a:9000,b:9001".into());
    let run_err = crate::commands::serve::run(&model, &cfg)
        .expect_err("serve::run with --cluster must exit 14");
    assert_eq!(run_err.exit_code_value(), 14);
    assert_eq!(
        run_err.to_string(),
        "Backend unavailable: --cluster resolved 2 peers, but single-host apr serve cannot execute distributed stages"
    );
    let _ = std::fs::remove_file(&model);

    // 4. Verify Debug impl on ServeCommands & ServerConfig includes cluster field.
    assert!(format!("{command:?}").contains("cluster: Some"));
    assert!(format!("{cfg:?}").contains("cluster: Some(\"a:9000,b:9001\")"));
}
