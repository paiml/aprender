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
        "m-+0001-of-00002.gguf",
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

    // Case-insensitive .GGUF split shard fails closed; non-.gguf split name passes through
    let upper1 = dir.path().join("m-00001-of-00002.GGUF");
    fs::write(&upper1, minimal_gguf_bytes("qwen4exp")).expect("write upper1");
    let upper_err = discover_split_shards(&upper1).unwrap_err();
    assert_eq!(upper_err.exit_code_value(), 3);
    assert!(upper_err.to_string().contains("00002-of-00002.GGUF"));

    let st1 = dir.path().join("m-00001-of-00002.safetensors");
    fs::write(&st1, b"st").expect("write st1");
    assert_eq!(discover_split_shards(&st1).expect("non-gguf ok"), vec![st1]);

    // open_no_weights_invocation still rejects missing local paths (no nonexistent-path bypass)
    assert_eq!(
        open_no_weights_invocation(
            &dir.path().join("missing.gguf"),
            MemoryBudget("cpu", u64::MAX, false),
            false,
        )
        .unwrap_err()
        .exit_code_value(),
        3
    );
    // remote && is_bare_hf_repo(p): open_local_invocation refuses bare org/repo (exit 3),
    // while open_no_weights_invocation accepts bare org/repo and refuses abs/rel/.gguf forms.
    assert_eq!(
        open_local_invocation(
            Path::new("org/nonexistent"),
            MemoryBudget("cpu", u64::MAX, false),
            false,
        )
        .unwrap_err()
        .exit_code_value(),
        3
    );
    for ok_remote in ["org/nonexistent", "org/modelgguf"] {
        assert!(
            open_no_weights_invocation(
                Path::new(ok_remote),
                MemoryBudget("cpu", u64::MAX, false),
                false,
            )
            .is_ok(),
            "ok_remote={ok_remote}"
        );
    }
    for bad_remote in [
        "/abs/nonexistent",
        "/nonexistent-umd01a",
        "./rel/nonexistent",
        "./model",
        "org/model.GGUF",
        "org/model.gguf",
        "org/name/extra",
        "org/name/",
        "org/",
        "org/.",
        "org/.x",
        "org/..",
        "org/a..b",
        "hf://org/name",
        "C:/x",
        " org/name",
        "org\t/name",
        "org/ name",
        "org/na\0me",
        "a/../b",
        "plainname",
    ] {
        assert_eq!(
            open_no_weights_invocation(
                Path::new(bad_remote),
                MemoryBudget("cpu", u64::MAX, false),
                false,
            )
            .unwrap_err()
            .exit_code_value(),
            3,
            "bad_remote={bad_remote}"
        );
    }

    // Corrupt GGUF header must fail closed with InvalidModelFile (exit 4) instead of "unknown"
    let corrupt = dir.path().join("corrupt.gguf");
    fs::write(&corrupt, b"GGUF\x03\x00\x00\x00truncated").expect("write corrupt");
    let corrupt_err =
        open_local_invocation(&corrupt, MemoryBudget("cpu", u64::MAX, false), false).unwrap_err();
    assert_eq!(corrupt_err.exit_code_value(), 4, "got: {corrupt_err}");
    assert!(
        corrupt_err.to_string().contains("Invalid GGUF file")
            && corrupt_err.to_string().contains("corrupt GGUF header"),
        "got: {corrupt_err}"
    );

    // Once shard 2 (2 MiB) exists, multi-shard byte sum = 2 MiB; last-shard discover returns both
    let shard2 = dir.path().join("qwen4exp-00002-of-00002.gguf");
    fs::write(&shard2, vec![0u8; 2 * 1024 * 1024]).expect("write shard2");
    let from_last =
        discover_split_shards(&shard2).expect("last shard idx == tot must discover all");
    assert_eq!(from_last, vec![shard1.clone(), shard2.clone()]);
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

    // Type-level seal verification (via rustc autoderef specialization, zero source-text regex):
    // Proves InvocationToken implements neither Default, Clone, nor Copy, with positive controls
    // on `u32` proving each check returns `true` for types that DO implement the trait.
    struct Probe<T>(std::marker::PhantomData<fn() -> T>);
    trait IsDefault {
        fn has_default(&self) -> bool {
            true
        }
    }
    impl<T: Default> IsDefault for &Probe<T> {}
    trait NotDefault {
        fn has_default(&self) -> bool {
            false
        }
    }
    impl<T> NotDefault for Probe<T> {}

    trait IsClone {
        fn has_clone(&self) -> bool {
            true
        }
    }
    impl<T: Clone> IsClone for &Probe<T> {}
    trait NotClone {
        fn has_clone(&self) -> bool {
            false
        }
    }
    impl<T> NotClone for Probe<T> {}

    trait IsCopy {
        fn has_copy(&self) -> bool {
            true
        }
    }
    impl<T: Copy> IsCopy for &Probe<T> {}
    trait NotCopy {
        fn has_copy(&self) -> bool {
            false
        }
    }
    impl<T> NotCopy for Probe<T> {}

    let u32_probe = Probe::<u32>(std::marker::PhantomData);
    let tok_probe = Probe::<InvocationToken>(std::marker::PhantomData);
    assert!((&&u32_probe).has_default() && !(&&tok_probe).has_default());
    assert!((&&u32_probe).has_clone() && !(&&tok_probe).has_clone());
    assert!((&&u32_probe).has_copy() && !(&&tok_probe).has_copy());

    // B1: token is bound to its validated path — a token minted for `tiny.gguf` is rejected when
    // passed to `inspect::run` or `inspect_families::run_no_weights` for `m-00001-of-00002.gguf`.
    let tiny = dir.path().join("tiny.gguf");
    fs::write(&tiny, minimal_gguf_bytes("qwen4exp")).expect("write tiny");
    let (_, tiny_tok) =
        open_local_invocation(&tiny, MemoryBudget("cpu", u64::MAX, false), false).expect("tiny");
    let mismatch_inspect =
        crate::commands::inspect::run(&shard1, false, false, false, true, false, &tiny_tok)
            .unwrap_err();
    assert!(
        matches!(mismatch_inspect, CliError::ValidationFailed(_)),
        "got: {mismatch_inspect}"
    );
    assert!(
        mismatch_inspect
            .to_string()
            .contains("InvocationToken bound to"),
        "got: {mismatch_inspect}"
    );
    let mismatch_nw =
        crate::commands::inspect_families::run_no_weights(&shard1, true, &tiny_tok).unwrap_err();
    assert!(
        matches!(mismatch_nw, CliError::ValidationFailed(_)),
        "got: {mismatch_nw}"
    );

    // Invalid APR_VRAM_BUDGET_MIB forms (incl. empty and u64 overflow) must fail closed (exit 14)
    for bad in ["", "8G", " 8192", "8192MiB", "-1", "18446744073709551616"] {
        let err = parse_vram_budget_mib(bad).unwrap_err();
        assert_eq!(err.exit_code_value(), 14, "bad={bad} got: {err}");
        assert!(
            err.to_string().contains("APR_VRAM_BUDGET_MIB"),
            "bad={bad} got: {err}"
        );
    }
    let (b8, gpu8) = parse_vram_budget_mib("8192").expect("8192 MiB valid");
    assert!(gpu8 && b8 == MemoryBudget("gpu", 8192 << 20, false));
    // Saturating MiB->bytes multiply (kills wrapping_mul mutant on 2^44 + 1 MiB)
    let (bsat, gpusat) = parse_vram_budget_mib("17592186044417").expect("saturates to u64::MAX");
    assert!(gpusat && bsat == MemoryBudget("gpu", u64::MAX, false));

    // Non-UTF8 split shard filename must NOT fail open (exit 3 naming missing shard 2)
    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let non_utf8_name = OsString::from_vec(b"m\xff-00001-of-00002.gguf".to_vec());
        let non_utf8_shard = dir.path().join(non_utf8_name);
        fs::write(&non_utf8_shard, minimal_gguf_bytes("qwen4exp")).expect("write non-utf8 shard1");
        let err = open_no_weights_invocation(
            &non_utf8_shard,
            MemoryBudget("cpu", u64::MAX, false),
            false,
        )
        .unwrap_err();
        assert_eq!(err.exit_code_value(), 3, "got: {err}");
        assert!(
            err.to_string().contains("00002-of-00002.gguf"),
            "non-UTF8 split shard must name missing shard 2, got: {err}"
        );
    }
}

#[test]
fn live_dispatch_exit_14_probe() {
    if std::env::var_os("APR_VRAM_BUDGET_MIB").is_none() {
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
    let out = std::process::Command::new(&exe)
        .args([
            "--exact",
            "invocation_context::tests::live_dispatch_exit_14_probe",
            "--nocapture",
        ])
        .env("APR_VRAM_BUDGET_MIB", "0")
        .output()
        .expect("spawn probe subprocess");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "exit-14 live dispatch probe failed (must run 1 passed): stdout={stdout} stderr={}",
        String::from_utf8_lossy(&out.stderr),
    );

    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let bad_utf8 = OsString::from_vec(vec![0xff]);
        let out_utf8 = std::process::Command::new(exe)
            .args([
                "--exact",
                "invocation_context::tests::live_dispatch_exit_14_probe",
                "--nocapture",
            ])
            .env("APR_VRAM_BUDGET_MIB", bad_utf8)
            .output()
            .expect("spawn non-utf8 probe");
        let stdout_utf8 = String::from_utf8_lossy(&out_utf8.stdout);
        assert!(
            out_utf8.status.success() && stdout_utf8.contains("1 passed"),
            "non-UTF8 APR_VRAM_BUDGET_MIB must exit 14: stdout={stdout_utf8} stderr={}",
            String::from_utf8_lossy(&out_utf8.stderr),
        );
    }
}

#[test]
fn live_budget_unset_env_defaults_to_cpu_probe() {
    if std::env::var_os("APR_UMD01A_UNSET_PROBE").is_none() {
        return;
    }
    assert!(std::env::var_os("APR_VRAM_BUDGET_MIB").is_none());
    let (budget, gpu) =
        live_budget_from_env().expect("unset APR_VRAM_BUDGET_MIB must default to cpu");
    assert!(!gpu, "unset APR_VRAM_BUDGET_MIB must not enable gpu gate");
    assert_eq!(budget, MemoryBudget("cpu", u64::MAX, false));

    let dir = tempfile::tempdir().expect("tempdir");
    let single = dir.path().join("qwen4exp.gguf");
    fs::write(&single, minimal_gguf_bytes("qwen4exp")).expect("write gguf");
    let (ctx, _tok) = open_local_invocation(&single, budget, gpu).expect("cpu default open");
    assert!(
        ctx.banner.contains("[apr] backend=cpu "),
        "unset env must emit backend=cpu banner, got: {}",
        ctx.banner
    );
    let single_s = single.to_string_lossy().into_owned();
    let res = std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            use clap::Parser as _;
            let cli = crate::Cli::try_parse_from(["apr", "inspect", &single_s, "--json"])
                .expect("parse inspect");
            crate::execute_command(&cli)
        })
        .expect("spawn")
        .join()
        .expect("join");
    assert!(res.is_ok(), "unset env inspect must succeed: {res:?}");
}

#[test]
fn live_budget_unset_env_defaults_to_cpu_subprocess() {
    let exe = std::env::current_exe().expect("current_exe");
    let out = std::process::Command::new(exe)
        .args([
            "--exact",
            "invocation_context::tests::live_budget_unset_env_defaults_to_cpu_probe",
            "--nocapture",
        ])
        .env_remove("APR_VRAM_BUDGET_MIB")
        .env("APR_UMD01A_UNSET_PROBE", "1")
        .output()
        .expect("spawn unset env probe");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "unset APR_VRAM_BUDGET_MIB probe failed: stdout={stdout} stderr={}",
        String::from_utf8_lossy(&out.stderr),
    );
}
