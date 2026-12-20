use super::*;

#[test]
fn plan_pins_exact_grid_block_and_five_pointer_order() {
    let plan = plan_batched_fused_residual_rmsnorm(
        ResidualInPtr(0x1100),
        AddInPtr(0x2200),
        ResidualOutPtr(0x3300),
        NormedOutPtr(0x4400),
        GammaPtr(0x5500),
        3584,
        3584,
        3,
    )
    .expect("valid plan");

    assert_eq!(plan.grid, (1, 3, 1));
    assert_eq!(plan.block, (256, 1, 1));
    assert_eq!(plan.arg_data, [0x1100, 0x2200, 0x3300, 0x4400, 0x5500]);

    // Pin `as_kernel_arg_ptrs` exact slot-by-slot pointer order (kills any arg_ptrs[i]<->[j] swap).
    let mut args = plan.arg_data;
    let ptrs = as_kernel_arg_ptrs(&mut args);
    // SAFETY: each pointer in `ptrs` points into a distinct element of `args` which is live here.
    let deref: [u64; 5] = ptrs.map(|p| unsafe { *p.cast::<u64>() });
    assert_eq!(deref, [0x1100, 0x2200, 0x3300, 0x4400, 0x5500]);
}

#[test]
fn plan_fails_closed_on_zero_dims_short_gamma_or_any_null_pointer() {
    let bad_dims = [
        plan_batched_fused_residual_rmsnorm(
            ResidualInPtr(1),
            AddInPtr(2),
            ResidualOutPtr(3),
            NormedOutPtr(4),
            GammaPtr(5),
            64,
            0,
            1,
        ),
        plan_batched_fused_residual_rmsnorm(
            ResidualInPtr(1),
            AddInPtr(2),
            ResidualOutPtr(3),
            NormedOutPtr(4),
            GammaPtr(5),
            64,
            64,
            0,
        ),
    ];
    for res in bad_dims {
        assert_eq!(
            res.expect_err("zero dim must fail closed"),
            "batched_fused_residual_rmsnorm requires hidden_size > 0 and batch_size > 0"
        );
    }

    let short_gamma = plan_batched_fused_residual_rmsnorm(
        ResidualInPtr(1),
        AddInPtr(2),
        ResidualOutPtr(3),
        NormedOutPtr(4),
        GammaPtr(5),
        63,
        64,
        1,
    )
    .expect_err("gamma_len < hidden_size must fail closed");
    assert_eq!(
        short_gamma,
        "batched_fused_residual_rmsnorm requires gamma_len >= hidden_size"
    );

    let null_cases = [
        (0, 2, 3, 4, 5),
        (1, 0, 3, 4, 5),
        (1, 2, 0, 4, 5),
        (1, 2, 3, 0, 5),
        (1, 2, 3, 4, 0),
    ];
    for (r, a, ro, no, g) in null_cases {
        let err = plan_batched_fused_residual_rmsnorm(
            ResidualInPtr(r),
            AddInPtr(a),
            ResidualOutPtr(ro),
            NormedOutPtr(no),
            GammaPtr(g),
            64,
            64,
            1,
        )
        .expect_err("null pointer must fail closed");
        assert_eq!(
            err,
            "batched_fused_residual_rmsnorm requires non-null device pointers"
        );
    }
}

#[test]
fn maybe_record_launch_runs_only_when_recording_and_propagates_errors() {
    let mut called = 0usize;
    maybe_record_launch(false, || -> Result<(), &'static str> {
        called += 1;
        Err("must not run")
    })
    .expect("disabled recording skips closure");
    assert_eq!(called, 0);

    maybe_record_launch(true, || -> Result<(), &'static str> {
        called += 1;
        Ok(())
    })
    .expect("enabled recording runs closure");
    assert_eq!(called, 1);

    let err = maybe_record_launch(true, || Err("cuModuleGetFunction failed"))
        .expect_err("recording error must propagate");
    assert_eq!(err, "cuModuleGetFunction failed");
}

#[test]
fn layer_norm_gpu_call_site_uses_typed_plan_and_records_graph_launch() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layer_norm_gpu.rs"))
        .expect("read layer_norm_gpu.rs");
    let fn_start = src
        .find("pub fn batched_fused_residual_rmsnorm_into(")
        .expect("batched_fused_residual_rmsnorm_into present");
    let fn_tail = &src[fn_start..];
    let plan_start = fn_tail
        .find("let plan = crate::fused_residual_rmsnorm_plan::plan_batched_fused_residual_rmsnorm(")
        .expect("plan call present");
    let end_rel = fn_tail[plan_start..]
        .find("\n    }\n")
        .expect("fn closing brace");
    let actual: Vec<&str> = fn_tail[plan_start..plan_start + end_rel]
        .lines()
        .map(|l| l.split("//").next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .collect();

    // Verbatim pin of the entire planner + grid_2d + as_kernel_arg_ptrs + launch + graph-record
    // block: swapping hidden_size/batch_size, grid.0/grid.1, block.0/block.1, or any arg fails CI.
    let expected = vec![
        "let plan = crate::fused_residual_rmsnorm_plan::plan_batched_fused_residual_rmsnorm(",
        "crate::fused_residual_rmsnorm_plan::ResidualInPtr(residual.as_ptr()),",
        "crate::fused_residual_rmsnorm_plan::AddInPtr(input.as_ptr()),",
        "crate::fused_residual_rmsnorm_plan::ResidualOutPtr(residual_out.as_ptr()),",
        "crate::fused_residual_rmsnorm_plan::NormedOutPtr(normed_out.as_ptr()),",
        "crate::fused_residual_rmsnorm_plan::GammaPtr(gamma_ptr),",
        "gamma_len,",
        "hidden_size,",
        "batch_size,",
        ")",
        ".map_err(|e| GpuError::InvalidLaunchConfig(e.to_string()))?;",
        "let config = LaunchConfig::grid_2d(plan.grid.0, plan.grid.1, plan.block.0, plan.block.1);",
        "let mut args = plan.arg_data;",
        "let mut arg_ptrs = crate::fused_residual_rmsnorm_plan::as_kernel_arg_ptrs(&mut args);",
        "unsafe {",
        "self.stream",
        ".launch_kernel(module, kernel_name, &config, &mut arg_ptrs)?;",
        "}",
        "crate::fused_residual_rmsnorm_plan::maybe_record_launch(self.graph_recording, || {",
        "let module = self.modules.get_mut(&cache_key).expect(\"module exists\");",
        "let func = module.get_function(kernel_name)?;",
        "self.record_kernel_launch(func, &config, &plan.arg_data);",
        "Ok::<(), GpuError>(())",
        "})?;",
        "Ok(())",
    ];
    assert_eq!(actual, expected);
}

#[test]
fn use_fused_residual_rmsnorm_decode_enforces_ampere_to_hopper_and_env_gates() {
    assert!(!use_fused_residual_rmsnorm_decode(Some(70), false, false));
    assert!(!use_fused_residual_rmsnorm_decode(Some(75), false, false));
    assert!(!use_fused_residual_rmsnorm_decode(Some(79), false, false));
    assert!(use_fused_residual_rmsnorm_decode(Some(80), false, false));
    assert!(use_fused_residual_rmsnorm_decode(Some(86), false, false));
    assert!(use_fused_residual_rmsnorm_decode(Some(89), false, false));
    assert!(use_fused_residual_rmsnorm_decode(Some(90), false, false));
    assert!(use_fused_residual_rmsnorm_decode(Some(99), false, false));
    assert!(!use_fused_residual_rmsnorm_decode(Some(100), false, false));
    assert!(!use_fused_residual_rmsnorm_decode(Some(120), false, false));
    assert!(!use_fused_residual_rmsnorm_decode(None, false, false));
    assert!(!use_fused_residual_rmsnorm_decode(Some(89), true, false));
    assert!(!use_fused_residual_rmsnorm_decode(Some(89), false, true));

    let os = std::ffi::OsStr::new;
    assert!(should_fuse_res1_ffn_norm_from_env(Some(89), None, None));
    assert!(should_fuse_res1_ffn_norm_from_env(
        Some(89),
        Some(os("0")),
        Some(os(" 0 "))
    ));
    // Any set value other than trimmed "0" (including empty/whitespace) fails closed.
    for bypass in ["", "   ", "1", " 1 ", "true", "yes", "on"] {
        assert!(
            !should_fuse_res1_ffn_norm_from_env(Some(89), Some(os(bypass)), None),
            "CORRECTNESS_MODE={bypass:?} must fail closed"
        );
        assert!(
            !should_fuse_res1_ffn_norm_from_env(Some(89), None, Some(os(bypass))),
            "CPU_RMSNORM={bypass:?} must fail closed"
        );
    }
    assert!(!should_fuse_res1_ffn_norm_from_env(
        Some(89),
        Some(os("1")),
        Some(os("1"))
    ));
    assert!(!should_fuse_res1_ffn_norm_from_env(Some(100), None, None));

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let bad = std::ffi::OsStr::from_bytes(&[0xff, 0xfe]);
        assert!(
            !should_fuse_res1_ffn_norm_from_env(Some(89), Some(bad), None),
            "non-UTF-8 CORRECTNESS_MODE must fail closed"
        );
        assert!(
            !should_fuse_res1_ffn_norm_from_env(Some(89), None, Some(bad)),
            "non-UTF-8 CPU_RMSNORM must fail closed"
        );
    }
}

#[test]
fn maybe_preload_batched_fused_residual_rmsnorm_gates_key_and_handles_errors_nonfatally() {
    let os = std::ffi::OsStr::new;
    let mut seen: Vec<String> = Vec::new();
    let mut logged: Vec<(String, &'static str)> = Vec::new();

    // Pure decision function returns None when ineligible (Blackwell, unknown CC, or env bypass).
    assert_eq!(
        plan_batched_fused_residual_rmsnorm_preload(Some(100), None, None, 1536, 1e-6),
        None
    );
    assert_eq!(
        plan_batched_fused_residual_rmsnorm_preload(None, None, None, 1536, 1e-6),
        None
    );
    assert_eq!(
        plan_batched_fused_residual_rmsnorm_preload(Some(89), Some(os("true")), None, 1536, 1e-6),
        None
    );
    assert_eq!(
        plan_batched_fused_residual_rmsnorm_preload(Some(89), None, Some(os("1")), 1536, 1e-6),
        None
    );
    assert_eq!(
        plan_batched_fused_residual_rmsnorm_preload(Some(89), Some(os("0")), None, 4096, 1e-6),
        Some("batched_fused_residual_rmsnorm_4096_b358637bd".to_string())
    );

    let mut queried: Vec<String> = Vec::new();
    let fake_env = |correctness: Option<&'static str>, cpu_norm: Option<&'static str>| {
        move |name: &str| -> Option<std::ffi::OsString> {
            match name {
                "CORRECTNESS_MODE" => correctness.map(std::ffi::OsString::from),
                "CPU_RMSNORM" => cpu_norm.map(std::ffi::OsString::from),
                other => panic!("unexpected env var lookup: {other}"),
            }
        }
    };

    // Fake env reader proves CORRECTNESS_MODE and CPU_RMSNORM are both queried and fail closed.
    assert!(!preload_batched_fused_residual_rmsnorm_with_env(
        Some(89),
        1536,
        1e-6,
        |name| {
            queried.push(name.to_string());
            fake_env(Some("true"), None)(name)
        },
        |k| -> Result<(), &'static str> {
            seen.push(k.to_string());
            Ok(())
        },
        |k, e| logged.push((k.to_string(), e)),
    ));
    assert_eq!(queried, vec!["CORRECTNESS_MODE", "CPU_RMSNORM"]);
    assert!(seen.is_empty());

    assert!(!preload_batched_fused_residual_rmsnorm_with_env(
        Some(89),
        1536,
        1e-6,
        fake_env(None, Some("1")),
        |k| -> Result<(), &'static str> {
            seen.push(k.to_string());
            Ok(())
        },
        |k, e| logged.push((k.to_string(), e)),
    ));
    assert!(seen.is_empty());

    assert!(!preload_batched_fused_residual_rmsnorm_with_env(
        Some(100),
        1536,
        1e-6,
        fake_env(None, None),
        |k| -> Result<(), &'static str> {
            seen.push(k.to_string());
            Ok(())
        },
        |k, e| logged.push((k.to_string(), e)),
    ));
    assert!(seen.is_empty());
    assert!(logged.is_empty());

    for (dim, eps) in [
        (1536, 1e-6_f32),
        (4096, 1e-6_f32),
        (1536, 0.0_f32),
        (1536, f32::from_bits(0x0000_000f)),
    ] {
        assert!(preload_batched_fused_residual_rmsnorm_with_env(
            Some(89),
            dim,
            eps,
            fake_env(None, None),
            |k| -> Result<(), &'static str> {
                seen.push(k.to_string());
                Ok(())
            },
            |k, e| logged.push((k.to_string(), e)),
        ));
    }
    // Pin both hidden_dim variation (1536 vs 4096) and zero-padded {:08x} formatting.
    assert_eq!(
        seen,
        vec![
            "batched_fused_residual_rmsnorm_1536_b358637bd",
            "batched_fused_residual_rmsnorm_4096_b358637bd",
            "batched_fused_residual_rmsnorm_1536_b00000000",
            "batched_fused_residual_rmsnorm_1536_b0000000f",
        ]
    );
    assert!(logged.is_empty());

    assert!(!preload_batched_fused_residual_rmsnorm_with_env(
        Some(89),
        4096,
        1e-6,
        fake_env(None, None),
        |_| Err("ptx jit err"),
        |k, e| logged.push((k.to_string(), e)),
    ));
    assert_eq!(
        logged,
        vec![(
            "batched_fused_residual_rmsnorm_4096_b358637bd".to_string(),
            "ptx jit err"
        )]
    );
}

#[test]
fn preload_and_consumer_call_sites_delegate_to_shared_helpers() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let clean = |s: &str| -> Vec<String> {
        s.lines()
            .map(|l| l.split("//").next().unwrap_or("").trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    };

    let preload_src =
        std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/modules_utilities.rs"))
            .expect("read modules_utilities.rs");
    let pre_start = preload_src
        .find("let _preloaded =")
        .expect("preload call present");
    let pre_end = preload_src[pre_start..]
        .find("\n    }\n")
        .expect("preload fn end");
    assert_eq!(
        clean(&preload_src[pre_start..pre_start + pre_end]),
        vec![
            "let _preloaded =",
            "crate::fused_residual_rmsnorm_plan::preload_batched_fused_residual_rmsnorm_with_env(",
            "self.gpu_profile.detected_cc,",
            "hidden_dim,",
            "epsilon,",
            "|k| std::env::var_os(k),",
            "|fused_key| {",
            "let kernel_type = KernelType::BatchedFusedResidualRmsNorm {",
            "hidden_size: hidden_dim,",
            "batch_size: 1,",
            "epsilon,",
            "};",
            "self.ensure_kernel_module(fused_key, &kernel_type)",
            "},",
            "|fused_key, err| {",
            "tracing::warn!(",
            "key = fused_key,",
            "error = %err,",
            "\"non-fatal BatchedFusedResidualRmsNorm preload failure\"",
            ");",
            "},",
            ");",
            "Ok(())",
        ]
    );

    // Pin that layer_norm_gpu.rs consumer shares batched_fused_residual_rmsnorm_cache_key.
    let ln_src = std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layer_norm_gpu.rs"))
        .expect("read layer_norm_gpu.rs");
    assert!(ln_src.contains(
        "crate::fused_residual_rmsnorm_plan::batched_fused_residual_rmsnorm_cache_key(\n            hidden_size,\n            epsilon,\n        )"
    ));
}
