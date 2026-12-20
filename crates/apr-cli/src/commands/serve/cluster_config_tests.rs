//! FUJ-15 (#8079): Tests for `--tp auto|N` (dual W5700X) and `--cluster` (`lambda-labs` + `gx10`).

use super::*;
use crate::commands::serve::ServerConfig;
use crate::error::CliError;

#[test]
fn tp_auto_and_explicit_resolve_dual_w5700x_and_fail_closed_on_shortage() {
    // Default (no --tp, no --cluster) -> SingleDevice.
    assert_eq!(
        resolve_serve_topology(None, None, 2, 40).expect("default"),
        ServeTopologyPlan::SingleDevice
    );

    // `intel` dual AMD W5700X (`available_gpus = 2`) with `--tp auto` -> world_size=2.
    assert_eq!(
        resolve_serve_topology(Some("auto"), None, 2, 40).expect("tp auto"),
        ServeTopologyPlan::LocalTensorParallel { world_size: 2 }
    );

    // Single GPU host with `--tp auto` -> SingleDevice.
    assert_eq!(
        resolve_serve_topology(Some("auto"), None, 1, 40).expect("tp auto 1 gpu"),
        ServeTopologyPlan::SingleDevice
    );

    // 4-GPU host with `--tp auto`, `"  AUTO  "`, `--tp 2`, `--tp 3`, and 0-GPU auto (kills hardcoded world_size=2 & trim).
    assert_eq!(
        resolve_serve_topology(Some("auto"), None, 4, 40).expect("tp auto 4"),
        ServeTopologyPlan::LocalTensorParallel { world_size: 4 }
    );
    assert_eq!(
        resolve_serve_topology(Some("  AUTO  "), None, 4, 40).expect("trimmed AUTO"),
        ServeTopologyPlan::LocalTensorParallel { world_size: 4 }
    );
    assert_eq!(
        resolve_serve_topology(Some("2"), None, 4, 40).expect("tp 2 of 4"),
        ServeTopologyPlan::LocalTensorParallel { world_size: 2 }
    );
    assert_eq!(
        resolve_serve_topology(Some("3"), None, 4, 40).expect("tp 3 of 4"),
        ServeTopologyPlan::LocalTensorParallel { world_size: 3 }
    );
    assert_eq!(
        resolve_serve_topology(Some("auto"), None, 0, 40).expect("tp auto 0 gpus"),
        ServeTopologyPlan::SingleDevice
    );

    // Explicit `--tp 1` -> SingleDevice; `--tp 2` -> LocalTensorParallel(2).
    assert_eq!(
        resolve_serve_topology(Some("1"), None, 2, 40).expect("tp 1"),
        ServeTopologyPlan::SingleDevice
    );
    assert_eq!(
        resolve_serve_topology(Some("2"), None, 2, 40).expect("tp 2"),
        ServeTopologyPlan::LocalTensorParallel { world_size: 2 }
    );

    // Explicit `--tp 4` on 2-GPU host -> BackendUnavailable (exit 14).
    let err = resolve_serve_topology(Some("4"), None, 2, 40).expect_err("4 > 2");
    assert!(
        matches!(err, CliError::BackendUnavailable(_)),
        "got {err:?}"
    );
    assert_eq!(err.exit_code_value(), 14);

    // `--tp 0` and non-numeric `--tp foo` -> InvalidInput (exit 4).
    assert_eq!(
        resolve_serve_topology(Some("0"), None, 2, 40)
            .expect_err("tp 0")
            .exit_code_value(),
        4
    );
    assert_eq!(
        resolve_serve_topology(Some("foo"), None, 2, 40)
            .expect_err("tp foo")
            .exit_code_value(),
        4
    );
}

#[test]
fn distributed_cluster_splits_layers_and_rejects_malformed_or_duplicate_peers() {
    // `lambda-labs` + `gx10` 10G LAN 2-node cluster across 41 layers -> [0..21), [21..41).
    let plan = resolve_serve_topology(None, Some("lambda-labs:9000,gx10:9001"), 1, 41)
        .expect("2-node cluster");
    assert_eq!(
        plan,
        ServeTopologyPlan::DistributedCluster {
            peers: vec![
                ClusterPeer {
                    host: "lambda-labs".into(),
                    port: 9000
                },
                ClusterPeer {
                    host: "gx10".into(),
                    port: 9001
                },
            ],
            stages: vec![(0, 21), (21, 41)],
        }
    );

    // 3-node x 41-layer uneven split (rem=2 -> 14, 14, 13; kills `idx < rem -> idx < 1`) + whitespace trim.
    let split3 = resolve_serve_topology(None, Some(" n0:9000 , n1:9001 , n2:9002 "), 1, 41)
        .expect("3-node cluster");
    assert_eq!(
        split3,
        ServeTopologyPlan::DistributedCluster {
            peers: vec![
                ClusterPeer {
                    host: "n0".into(),
                    port: 9000
                },
                ClusterPeer {
                    host: "n1".into(),
                    port: 9001
                },
                ClusterPeer {
                    host: "n2".into(),
                    port: 9002
                },
            ],
            stages: vec![(0, 14), (14, 28), (28, 41)],
        }
    );

    // Case-insensitive duplicate peer, trailing comma, empty cluster all fail closed with clear messages.
    let dup_ci = resolve_serve_topology(None, Some("A:9000,a:9000"), 1, 40)
        .expect_err("case-insensitive duplicate");
    assert_eq!(dup_ci.exit_code_value(), 4);
    assert!(
        dup_ci.to_string().contains("duplicate peer"),
        "got {dup_ci}"
    );
    let trail =
        resolve_serve_topology(None, Some("a:9000,b:9001,"), 1, 40).expect_err("trailing comma");
    assert_eq!(trail.exit_code_value(), 4);
    assert!(
        trail.to_string().contains("must be `host:port`"),
        "got {trail}"
    );
    let empty_cl = resolve_serve_topology(None, Some(""), 1, 40).expect_err("empty cluster");
    assert_eq!(empty_cl.exit_code_value(), 4);
    assert!(
        empty_cl.to_string().contains("must be `host:port`"),
        "got {empty_cl}"
    );

    // Combining --tp and --cluster fails closed.
    assert!(resolve_serve_topology(Some("auto"), Some("a:9000,b:9001"), 2, 40).is_err());

    // Duplicate peers, < 2 peers, port 0, missing port, empty host, whitespace host, 0 layers all fail closed.
    assert!(resolve_serve_topology(None, Some("a:9000,a:9000"), 1, 40).is_err());
    assert!(resolve_serve_topology(None, Some("a:9000"), 1, 40).is_err());
    assert!(resolve_serve_topology(None, Some("a:0,b:9001"), 1, 40).is_err());
    assert!(resolve_serve_topology(None, Some("a,b:9001"), 1, 40).is_err());
    assert_eq!(
        resolve_serve_topology(None, Some(":9000,b:9001"), 1, 40)
            .expect_err("empty host")
            .exit_code_value(),
        4
    );
    let colon_err = resolve_serve_topology(None, Some("a:9000:1,b:9001"), 1, 40)
        .expect_err("extra colon in host");
    assert_eq!(colon_err.exit_code_value(), 4);
    assert!(
        colon_err.to_string().contains("invalid host"),
        "got {colon_err}"
    );
    let bad_port =
        resolve_serve_topology(None, Some("a:bad,b:9001"), 1, 40).expect_err("non-numeric port");
    assert_eq!(bad_port.exit_code_value(), 4);
    assert!(
        bad_port.to_string().contains("invalid port"),
        "got {bad_port}"
    );
    assert!(resolve_serve_topology(None, Some("bad host:9000,b:9001"), 1, 40).is_err());
    assert!(resolve_serve_topology(None, Some("a:9000,b:9001"), 1, 0).is_err());
    assert_eq!(
        resolve_serve_topology(Some("1"), None, 2, 0)
            .expect_err("0 layers with --tp 1")
            .exit_code_value(),
        4
    );

    // Exact peers == total_layers accepted (kills `>=` mutant on `peers.len() > total_layers`).
    let eq_layers =
        resolve_serve_topology(None, Some("a:9000,b:9001"), 1, 2).expect("2 peers == 2 layers");
    assert_eq!(
        eq_layers,
        ServeTopologyPlan::DistributedCluster {
            peers: vec![
                ClusterPeer {
                    host: "a".into(),
                    port: 9000
                },
                ClusterPeer {
                    host: "b".into(),
                    port: 9001
                },
            ],
            stages: vec![(0, 1), (1, 2)],
        }
    );

    // More peers than layers -> BackendUnavailable (exit 14).
    let too_many = resolve_serve_topology(None, Some("a:9000,b:9001,c:9002"), 1, 2)
        .expect_err("3 peers > 2 layers");
    assert_eq!(too_many.exit_code_value(), 14);

    // ServerConfig exposes tensor_parallel and cluster fields cleanly.
    let mut cfg = ServerConfig::default();
    assert_eq!(cfg.tensor_parallel, None);
    assert_eq!(cfg.cluster, None);
    cfg.tensor_parallel = Some("auto".into());
    assert_eq!(
        resolve_serve_topology(
            cfg.tensor_parallel.as_deref(),
            cfg.cluster.as_deref(),
            2,
            40
        )
        .expect("from ServerConfig"),
        ServeTopologyPlan::LocalTensorParallel { world_size: 2 }
    );

    // CLI-level 2-peer `--cluster` parse through real `ServeCommands` clap parser into `resolve_serve_topology`.
    use clap::Parser;
    #[derive(Parser)]
    struct TestServeCli {
        #[command(subcommand)]
        command: crate::ServeCommands,
    }
    let parsed = TestServeCli::try_parse_from([
        "serve",
        "run",
        "llama.gguf",
        "--cluster",
        "lambda-labs:9000,gx10:9001",
    ])
    .expect("CLI must accept --cluster on `apr serve run`");
    match parsed.command {
        crate::ServeCommands::Run {
            file,
            port,
            host,
            no_cors,
            no_metrics,
            no_gpu,
            gpu,
            batch,
            trace,
            trace_level,
            profile,
            context_length,
            no_fp8_cache,
            ollama_compat,
            api_key,
            tp,
            cluster,
            ..
        } => {
            assert_eq!(cluster.as_deref(), Some("lambda-labs:9000,gx10:9001"));
            assert_eq!(tp.as_deref(), None);
            let model_path = file.as_ref().expect("model path").as_path();
            // Full CLI -> dispatch_serve -> ServerConfig -> serve::run path must fail closed (exit 14) on GGUF.
            let gguf_err = crate::dispatch_serve(
                model_path,
                None,
                port,
                &host,
                no_cors,
                no_metrics,
                no_gpu,
                gpu,
                &None,
                batch,
                trace,
                &trace_level,
                profile,
                false,
                &None,
                &None,
                context_length,
                no_fp8_cache,
                ollama_compat,
                api_key.as_deref(),
                tp.as_deref(),
                cluster.as_deref(),
            )
            .expect_err("GGUF serve with --cluster must fail closed on single-host serve");
            assert_eq!(gguf_err.exit_code_value(), 14);
            // APR serve path with --cluster must also fail closed with exit 14.
            let apr_err = crate::dispatch_serve(
                std::path::Path::new("model.apr"),
                None,
                port,
                &host,
                no_cors,
                no_metrics,
                no_gpu,
                gpu,
                &None,
                batch,
                trace,
                &trace_level,
                profile,
                false,
                &None,
                &None,
                context_length,
                no_fp8_cache,
                ollama_compat,
                api_key.as_deref(),
                tp.as_deref(),
                cluster.as_deref(),
            )
            .expect_err("APR serve with --cluster must fail closed on single-host serve");
            assert_eq!(apr_err.exit_code_value(), 14);
        }
        other => panic!("unexpected parsed command: {other:?}"),
    }

    // Valid --tp 2 on 2-GPU host must NOT silently serve single-device: fail closed exit 14.
    let mut tp2_cfg = crate::commands::serve::ServerConfig::default();
    tp2_cfg.tensor_parallel = Some("2".into());
    let tp2_err = enforce_single_host_topology(&tp2_cfg, 2, Some(40))
        .expect_err("multi-GPU --tp 2 must fail closed on single-device serve");
    assert_eq!(tp2_err.exit_code_value(), 14);
    assert!(tp2_err.to_string().contains("single-device"));

    // --tp 1 resolves to SingleDevice and is permitted EVEN on CPU-only host (gpus == 0).
    let mut tp1_cfg = crate::commands::serve::ServerConfig::default();
    tp1_cfg.tensor_parallel = Some("1".into());
    assert_eq!(
        enforce_single_host_topology(&tp1_cfg, 0, Some(40))
            .expect("--tp 1 must pass on CPU-only host"),
        ServeTopologyPlan::SingleDevice
    );
    assert_eq!(
        enforce_single_host_topology(&tp1_cfg, 2, Some(40)).expect("--tp 1 is single-device"),
        ServeTopologyPlan::SingleDevice
    );

    // Malformed registry error with --tp auto MUST fail closed (exit 14), NEVER unwrap_or(0) to SingleDevice.
    let mut tp_auto_cfg = crate::commands::serve::ServerConfig::default();
    tp_auto_cfg.tensor_parallel = Some("auto".into());
    let reg_err = enforce_from_registry_result(&tp_auto_cfg, Err("malformed fixture".into()), None)
        .expect_err("registry error with --tp auto must fail closed with exit 14");
    assert_eq!(reg_err.exit_code_value(), 14);

    // 2-GPU registry with --tp auto drives distinct_devices() == 2 -> fails closed (exit 14) on single-device serve.
    let two_gpu_json = r#"{"schema":"apr.backend-registry.v1","discovered_at_unix":1776000000,"source":"fixture","reserve_bytes":0,"reserve_basis":"test","selected":{"kind":"cuda","device_index":0,"reason":"test"},"entries":[
            {"kind":"cuda","api":"cuda-driver","device_index":0,"device_uid":"dev-0","device_name":"GPU0","vendor":"nvidia","vendor_id":4318,"device_type":"discrete-gpu","mem_total":16000000000,"mem_free":16000000000,"mem_kind":{"kind":"discrete"},"compute_class":"sm_89","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null},
            {"kind":"cuda","api":"cuda-driver","device_index":1,"device_uid":"dev-1","device_name":"GPU1","vendor":"nvidia","vendor_id":4318,"device_type":"discrete-gpu","mem_total":16000000000,"mem_free":16000000000,"mem_kind":{"kind":"discrete"},"compute_class":"sm_89","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null}
        ]}"#;
    let reg_2gpu = trueno::registry::BackendRegistry::from_fixture_json(two_gpu_json, "2gpu.json")
        .expect("2gpu fixture");
    let auto_2gpu = enforce_from_registry_result(&tp_auto_cfg, Ok(&reg_2gpu), None)
        .expect_err("2-GPU --tp auto must fail closed (exit 14) on single-device serve");
    assert_eq!(auto_2gpu.exit_code_value(), 14);

    // 1 ready CUDA + 1 ready CPU -> --tp auto resolves to Ok(SingleDevice) (kills kind != Cpu mutant).
    let reg_1gpu_cpu = trueno::registry::BackendRegistry::from_fixture_json(
        r#"{"schema":"apr.backend-registry.v1","discovered_at_unix":1776000000,"source":"fixture","reserve_bytes":0,"reserve_basis":"test","selected":{"kind":"cuda","device_index":0,"reason":"test"},"entries":[
            {"kind":"cuda","api":"cuda-driver","device_index":0,"device_uid":"dev-0","device_name":"GPU0","vendor":"nvidia","vendor_id":4318,"device_type":"discrete-gpu","mem_total":16000000000,"mem_free":16000000000,"mem_kind":{"kind":"discrete"},"compute_class":"sm_89","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null},
            {"kind":"cpu","api":"cpu","device_index":null,"device_uid":null,"device_name":"Host CPU","vendor":"host","vendor_id":null,"device_type":"cpu","mem_total":null,"mem_free":null,"mem_kind":{"kind":"discrete"},"compute_class":"avx512","caps":[],"source":{"kind":"compiled-in"},"status":{"state":"ready"},"transport":null}
        ]}"#,
        "1gpu-cpu.json",
    )
    .expect("1gpu+cpu fixture");
    assert_eq!(
        enforce_from_registry_result(&tp_auto_cfg, Ok(&reg_1gpu_cpu), None)
            .expect("1 ready GPU + 1 ready CPU must resolve SingleDevice"),
        ServeTopologyPlan::SingleDevice
    );

    // 1 ready CUDA + 1 UNAVAILABLE CPU -> --tp auto still returns Ok(SingleDevice) (kills `e.kind != Cpu &&` removal mutant).
    let mut reg_1gpu_unavail_cpu = reg_1gpu_cpu.clone();
    reg_1gpu_unavail_cpu.entries[1].status =
        trueno::registry::Status::Unavailable(trueno::registry::Reason::NoDevice);
    assert_eq!(
        enforce_from_registry_result(&tp_auto_cfg, Ok(&reg_1gpu_unavail_cpu), None)
            .expect("1 ready GPU + 1 unavailable CPU must exclude CPU and resolve SingleDevice"),
        ServeTopologyPlan::SingleDevice
    );

    // 1 ready CUDA + 1 unavailable CUDA -> --tp auto / AUTO / " auto " MUST fail closed (exit 14).
    let mut reg_degraded = reg_2gpu.clone();
    reg_degraded.entries[1].status =
        trueno::registry::Status::Unavailable(trueno::registry::Reason::NoDevice);
    for auto_spelling in ["auto", "AUTO", " auto "] {
        let mut cfg_auto = crate::commands::serve::ServerConfig::default();
        cfg_auto.tensor_parallel = Some(auto_spelling.into());
        let deg_err = enforce_from_registry_result(&cfg_auto, Ok(&reg_degraded), None)
            .expect_err("unavailable GPU under --tp auto must fail closed (exit 14)");
        assert_eq!(deg_err.exit_code_value(), 14, "{auto_spelling:?}");
        assert!(deg_err.to_string().contains("--tp auto refused"));
    }
    // Non-auto spellings on degraded registry (1 ready + 1 unavailable): --tp 1 succeeds Ok(SingleDevice)
    // and --tp 2 fails on GPU count ("only 1 GPU(s) available"), killing `is_some_and -> is_some()` mutant.
    assert_eq!(
        enforce_from_registry_result(&tp1_cfg, Ok(&reg_degraded), None)
            .expect("--tp 1 must succeed on degraded registry"),
        ServeTopologyPlan::SingleDevice
    );
    let deg_tp2 = enforce_from_registry_result(&tp2_cfg, Ok(&reg_degraded), None)
        .expect_err("--tp 2 on 1-ready degraded registry must fail on GPU count");
    assert_eq!(deg_tp2.exit_code_value(), 14);
    assert!(deg_tp2.to_string().contains("only 1 GPU(s) available"));

    // cluster-only (tp=None, cluster=Some(...)) with real 40-layer count reports [(0, 20), (20, 40)] (not 64),
    // and with 1 layer refuses peers > layers (kills hardcoded 64 and `&& -> ||` mutants).
    let mut cluster_only_cfg = crate::commands::serve::ServerConfig::default();
    cluster_only_cfg.cluster = Some("a:9000,b:9001".into());
    let cl_err = enforce_from_registry_result(&cluster_only_cfg, Ok(&reg_1gpu_cpu), Some(40))
        .expect_err("cluster-only topology must fail closed exit 14 on single-host serve");
    assert_eq!(cl_err.exit_code_value(), 14);
    assert!(cl_err.to_string().contains("[(0, 20), (20, 40)]"));
    let cl_1layer = enforce_from_registry_result(&cluster_only_cfg, Ok(&reg_1gpu_cpu), Some(1))
        .expect_err("2 peers for 1 layer must exit 14");
    assert_eq!(cl_1layer.exit_code_value(), 14);
    assert!(cl_1layer.to_string().contains("for only 1 layers"));

    // F1: --tp auto + --cluster on degraded registry MUST still fail closed exit 14 with --tp auto refused
    // (kills inserting a cluster short-circuit after the registry unwrap).
    let mut tp_auto_cluster_cfg = crate::commands::serve::ServerConfig::default();
    tp_auto_cluster_cfg.tensor_parallel = Some("auto".into());
    tp_auto_cluster_cfg.cluster = Some("a:9000,b:9001".into());
    let auto_cl_deg = enforce_from_registry_result(&tp_auto_cluster_cfg, Ok(&reg_degraded), None)
        .expect_err("--tp auto + --cluster on degraded registry must exit 14");
    assert_eq!(auto_cl_deg.exit_code_value(), 14);
    assert_eq!(
        auto_cl_deg.to_string(),
        "Backend unavailable: --tp auto refused: GPU Cuda (GPU1) is unavailable (Unavailable(NoDevice))"
    );

    // F2: Registry error fails closed with exit 14 and exact message BEFORE parsing peers or --tp
    // (kills parsing peers or --tp before unwrapping the registry).
    let mut malformed_cluster_cfg = crate::commands::serve::ServerConfig::default();
    malformed_cluster_cfg.cluster = Some("a".into());
    let mut tp2_cluster_cfg = crate::commands::serve::ServerConfig::default();
    tp2_cluster_cfg.tensor_parallel = Some("2".into());
    tp2_cluster_cfg.cluster = Some("a:9000,b:9001".into());
    let mut tp0_cfg = crate::commands::serve::ServerConfig::default();
    tp0_cfg.tensor_parallel = Some("0".into());
    let mut tp_bogus_cfg = crate::commands::serve::ServerConfig::default();
    tp_bogus_cfg.tensor_parallel = Some("bogus".into());
    for cfg in [
        &cluster_only_cfg,
        &malformed_cluster_cfg,
        &tp2_cluster_cfg,
        &tp_auto_cluster_cfg,
        &tp0_cfg,
        &tp_bogus_cfg,
        &tp1_cfg,
    ] {
        let e = enforce_from_registry_result(cfg, Err("registry down".into()), None)
            .expect_err("registry error must fail closed exit 14");
        assert_eq!(e.exit_code_value(), 14);
        assert_eq!(
            e.to_string(),
            "Backend unavailable: backend registry unavailable: registry down"
        );
    }
    // Pin exact exit code and message for invalid --tp when registry is healthy.
    let bogus_tp_err = enforce_from_registry_result(&tp_bogus_cfg, Ok(&reg_2gpu), None)
        .expect_err("invalid --tp must fail with exit 4");
    assert_eq!(bogus_tp_err.exit_code_value(), 4);
    assert_eq!(
        bogus_tp_err.to_string(),
        "Invalid input: --tp expects `auto` or integer >= 1; got \"bogus\""
    );

    // Test (None, Some(_), Some(_)) conflict arm in enforce_single_host_topology (kills arm -> Ok(SingleDevice)).
    let mut both_cfg = crate::commands::serve::ServerConfig::default();
    both_cfg.tensor_parallel = Some("2".into());
    both_cfg.cluster = Some("a:9000,b:9001".into());
    let both_none_err = enforce_single_host_topology(&both_cfg, 2, None)
        .expect_err("tp+cluster with layers=None must fail closed exit 4");
    assert_eq!(both_none_err.exit_code_value(), 4);
    assert!(both_none_err
        .to_string()
        .contains("cannot combine --tp and --cluster in the same serve topology"));

    // Default config (no --tp, no --cluster) MUST short-circuit to Ok(SingleDevice) across all 3 entry points
    // (kills early-return condition -> false mutants at :48, :63, :73).
    let default_cfg = crate::commands::serve::ServerConfig::default();
    assert_eq!(
        enforce_single_host_topology(&default_cfg, 2, Some(0))
            .expect("default config must short-circuit before 0-layer check"),
        ServeTopologyPlan::SingleDevice
    );
    assert_eq!(
        enforce_from_registry_result(&default_cfg, Err("registry down".into()), None)
            .expect("default config must short-circuit before registry error"),
        ServeTopologyPlan::SingleDevice
    );
    assert_eq!(
        enforce_for_serve(&default_cfg)
            .expect("default config must short-circuit in enforce_for_serve"),
        ServeTopologyPlan::SingleDevice
    );

    // Hermetic self-subprocess for dispatch_serve_subcommand (40-layer GGUF --cluster & --tp 0):
    // uses a valid temp APR_REGISTRY_FIXTURE and clears APR_RESERVE_BYTES so it passes even when
    // the parent environment has APR_REGISTRY_FIXTURE=/nonexistent.
    let pid = std::process::id();
    let fix_path = std::env::temp_dir().join(format!("apr-fuj15b-reg-{pid}.json"));
    std::fs::write(&fix_path, two_gpu_json).expect("write temp registry fixture");
    let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args([
            "--exact",
            "commands::serve::cluster_config::tests::subproc_dispatch_serve_subcommand_hermetic",
            "--nocapture",
        ])
        .env("APR_TEST_SUBPROC_SERVE", "1")
        .env("APR_REGISTRY_FIXTURE", &fix_path)
        .env_remove("APR_RESERVE_BYTES")
        .output()
        .expect("spawn hermetic serve subprocess");
    let _ = std::fs::remove_file(&fix_path);
    assert!(
        out.status.success(),
        "hermetic serve subprocess failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn subproc_dispatch_serve_subcommand_hermetic() {
    if std::env::var_os("APR_TEST_SUBPROC_SERVE").is_none() {
        return;
    }
    use clap::Parser;
    #[derive(Parser)]
    struct TestServeCli {
        #[command(subcommand)]
        command: crate::ServeCommands,
    }
    let pid = std::process::id();
    let tmp_gguf = std::env::temp_dir().join(format!("apr-fuj15b-model-{pid}.gguf"));
    let mut gguf_bytes = Vec::new();
    gguf_bytes.extend_from_slice(b"GGUF");
    gguf_bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
    gguf_bytes.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
    gguf_bytes.extend_from_slice(&2u64.to_le_bytes()); // 2 metadata KVs
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    push_str(&mut gguf_bytes, "general.architecture");
    gguf_bytes.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    push_str(&mut gguf_bytes, "llama");
    push_str(&mut gguf_bytes, "llama.block_count");
    gguf_bytes.extend_from_slice(&4u32.to_le_bytes()); // GGUF_TYPE_UINT32
    gguf_bytes.extend_from_slice(&40u32.to_le_bytes());
    gguf_bytes.resize(gguf_bytes.len().next_multiple_of(32), 0);
    std::fs::write(&tmp_gguf, &gguf_bytes).expect("write 40-layer GGUF fixture");
    let tmp_str = tmp_gguf.to_string_lossy().into_owned();

    let parsed_cl =
        TestServeCli::try_parse_from(["serve", "run", &tmp_str, "--cluster", "a:9000,b:9001"])
            .expect("parse --cluster");
    let sub_cl_err = crate::dispatch_serve_subcommand(&parsed_cl.command, false, false)
        .expect_err("dispatch_serve_subcommand --cluster must fail closed exit 14");
    assert_eq!(sub_cl_err.exit_code_value(), 14);
    assert!(
        sub_cl_err.to_string().contains("[(0, 20), (20, 40)]"),
        "expected real 40-layer split [(0, 20), (20, 40)], got: {sub_cl_err}"
    );

    let parsed_tp0 = TestServeCli::try_parse_from(["serve", "run", &tmp_str, "--tp", "0"])
        .expect("parse --tp 0");
    let sub_tp_err = crate::dispatch_serve_subcommand(&parsed_tp0.command, false, false)
        .expect_err("dispatch_serve_subcommand --tp 0 must fail closed exit 4");
    assert_eq!(sub_tp_err.exit_code_value(), 4);
    assert!(sub_tp_err.to_string().contains("--tp must be >= 1"));
    let _ = std::fs::remove_file(&tmp_gguf);
}
