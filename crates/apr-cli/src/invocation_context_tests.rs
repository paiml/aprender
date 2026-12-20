use super::*;
use std::fs;

fn minimal_gguf_bytes(arch: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.architecture";
    buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(arch.len() as u64).to_le_bytes());
    buf.extend_from_slice(arch.as_bytes());
    buf
}

#[test]
fn discover_split_shards_missing_present_and_non_split_edge_cases() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("qwen4exp-00001-of-00002.gguf");
    fs::write(&shard1, minimal_gguf_bytes("qwen4exp")).expect("write shard1");

    let err = discover_split_shards(&shard1).unwrap_err();
    assert_eq!(err.exit_code_value(), 3);
    assert!(
        err.to_string().contains("00002-of-00002.gguf"),
        "got: {err}"
    );

    let shard2 = dir.path().join("qwen4exp-00002-of-00002.gguf");
    fs::write(&shard2, vec![0u8; 2 * 1024 * 1024]).expect("write shard2");
    let shards = discover_split_shards(&shard1).expect("both shards present");
    assert_eq!(shards, vec![shard1.clone(), shard2]);

    for non_split in [
        "weights.bin",
        "plain.gguf",
        "00001-of-00002.gguf",
        "m-00000-of-00002.gguf",
        "m-00001-of-00000.gguf",
        "m-00005-of-00002.gguf",
        "m-0001-of-00002.gguf",
        "m-00001-of-0002.gguf",
        "m-abcde-of-00002.gguf",
        "m-00001-of-abcde.gguf",
    ] {
        let p = dir.path().join(non_split);
        assert_eq!(discover_split_shards(&p).expect(non_split), vec![p]);
    }
}

#[test]
fn compute_placement_pins_literals_u128_no_saturation_uma_and_zero_vram() {
    let mib = 1024u64 * 1024;
    let budget = MemoryBudget("cuda", 200 * mib, false);

    let (u, pct, banner) = compute_placement("qwen4exp", 100 * mib, budget, true).expect("fits");
    assert_eq!(u, 170 * mib);
    assert_eq!(pct, 15);
    assert_eq!(
        banner,
        "[apr] backend=cuda arch=qwen4exp req_mib=100 usable_mib=170 res=15%"
    );

    // Error arg order: 180 MiB > 170 MiB (not swapped)
    let err = compute_placement("qwen4exp", 180 * mib, budget, true).unwrap_err();
    assert_eq!(err.exit_code_value(), 14);
    assert!(err.to_string().contains("180 MiB > 170 MiB (15% reserve)"));

    // Exact boundary + UMA 25% reserve
    let two_gib = 2u64 * 1024 * mib;
    let uma = MemoryBudget("cuda", two_gib, true);
    let usable_uma = two_gib * 75 / 100;
    assert!(compute_placement("qwen4exp", usable_uma, uma, true).is_ok());
    let uma_err = compute_placement("qwen4exp", usable_uma + 1, uma, true).unwrap_err();
    assert_eq!(uma_err.exit_code_value(), 14);
    assert!(uma_err.to_string().contains("25% reserve"));

    // Zero-VRAM GPU budget fails closed even when req == 0
    let zero_err =
        compute_placement("qwen4exp", 0, MemoryBudget("cuda", 0, false), true).unwrap_err();
    assert_eq!(zero_err.exit_code_value(), 14);

    // Non-GPU allows over-budget
    assert!(compute_placement("qwen4exp", 180 * mib, budget, false).is_ok());

    // u128 math: u64::MAX literal (no saturation) and 8 GiB literal
    let (_, _, max_b) =
        compute_placement("unknown", 0, MemoryBudget("cpu", u64::MAX, false), false).expect("ok");
    assert_eq!(
        max_b,
        "[apr] backend=cpu arch=unknown req_mib=0 usable_mib=14953358137753 res=15%"
    );
    let (_, _, mid_b) = compute_placement(
        "unknown",
        0,
        MemoryBudget("cuda", 8 * 1024 * mib, false),
        true,
    )
    .expect("ok");
    assert_eq!(
        mid_b,
        "[apr] backend=cuda arch=unknown req_mib=0 usable_mib=6963 res=15%"
    );
}

#[test]
fn open_local_invocation_and_live_inspect_caller_enforce_split_shards_and_seal() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Missing file -> FileNotFound (exit 3)
    assert_eq!(
        open_local_invocation(
            &dir.path().join("nope.gguf"),
            MemoryBudget("cpu", u64::MAX, false),
            false
        )
        .unwrap_err()
        .exit_code_value(),
        3
    );

    // Non-GGUF local file -> "unknown" arch fallback
    let raw = dir.path().join("raw.bin");
    fs::write(&raw, b"not-gguf").expect("write raw");
    let (raw_ctx, _t0) =
        open_local_invocation(&raw, MemoryBudget("cpu", u64::MAX, false), false).expect("ok");
    assert_eq!(raw_ctx.architecture, "unknown");
    assert_eq!(
        raw_ctx.banner,
        "[apr] backend=cpu arch=unknown req_mib=0 usable_mib=14953358137753 res=15%"
    );

    // Live production caller: `apr inspect <shard1>` via execute_command MUST refuse missing shard 2
    let shard1 = dir.path().join("qwen4exp-00001-of-00002.gguf");
    fs::write(&shard1, minimal_gguf_bytes("qwen4exp")).expect("write shard1");
    let shard1_s = shard1.to_str().unwrap().to_string();
    let shard1_nw = shard1.to_string_lossy().into_owned();
    let insp_err = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser as _;
            let cli = crate::Cli::try_parse_from(["apr", "inspect", &shard1_s, "--json"])
                .expect("parse inspect");
            crate::execute_command(&cli).unwrap_err()
        })
        .expect("spawn")
        .join()
        .expect("join");
    assert_eq!(insp_err.exit_code_value(), 3);
    assert!(
        insp_err.to_string().contains("00002-of-00002.gguf"),
        "live `apr inspect` must fail closed naming missing shard 2, got: {insp_err}"
    );

    // Live `--no-weights` dispatch must ALSO pass through open_local_invocation (exit 3)
    let nw_err = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser as _;
            let cli = crate::Cli::try_parse_from([
                "apr",
                "inspect",
                &shard1_nw,
                "--no-weights",
                "--json",
            ])
            .expect("parse inspect --no-weights");
            crate::execute_command(&cli).unwrap_err()
        })
        .expect("spawn")
        .join()
        .expect("join");
    assert_eq!(nw_err.exit_code_value(), 3);
    assert!(
        nw_err.to_string().contains("00002-of-00002.gguf"),
        "live `apr inspect --no-weights` must fail closed on missing shard 2, got: {nw_err}"
    );

    // Once shard 2 (2 MiB) exists, multi-shard byte sum = 2 MiB
    let shard2 = dir.path().join("qwen4exp-00002-of-00002.gguf");
    fs::write(&shard2, vec![0u8; 2 * 1024 * 1024]).expect("write shard2");
    let (ctx, _tok) =
        open_local_invocation(&shard1, MemoryBudget("cuda", 4 * 1024 * 1024, false), true)
            .expect("4 MiB fits 2 MiB shards");
    assert_eq!(ctx.architecture, "qwen4exp");
    assert_eq!(ctx.shards.len(), 2);
    assert!(ctx.banner.contains("req_mib=2 "), "got: {}", ctx.banner);
    assert_eq!(
        open_local_invocation(&shard1, MemoryBudget("cuda", 2 * 1024 * 1024, false), true)
            .unwrap_err()
            .exit_code_value(),
        14
    );

    // Token seal pin: exact #[derive(Debug)] + private unit field
    let src = include_str!("invocation_context.rs");
    assert!(src.contains("#[derive(Debug)]\npub struct InvocationToken(());"));
    assert!(!src.contains("pub struct InvocationToken(pub"));
}

#[test]
fn live_dispatch_exit_14_probe() {
    if std::env::var("APR_VRAM_BUDGET_MIB").is_err() {
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let single = dir.path().join("qwen4exp.gguf");
    fs::write(&single, minimal_gguf_bytes("qwen4exp")).expect("write gguf");
    let single_s = single.to_string_lossy().into_owned();
    let err = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser as _;
            let cli = crate::Cli::try_parse_from(["apr", "inspect", &single_s, "--json"])
                .expect("parse inspect");
            crate::execute_command(&cli).unwrap_err()
        })
        .expect("spawn")
        .join()
        .expect("join");
    assert_eq!(err.exit_code_value(), 14, "expected exit 14, got: {err}");
}

#[test]
fn live_dispatch_exit_14_via_env_subprocess() {
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args([
            "--exact",
            "invocation_context::tests::live_dispatch_exit_14_probe",
            "--nocapture",
        ])
        .env("APR_VRAM_BUDGET_MIB", "0")
        .output()
        .expect("spawn probe subprocess");
    assert!(
        out.status.success(),
        "exit-14 live dispatch probe failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}
