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
fn use_fused_residual_rmsnorm_decode_enforces_blackwell_and_diagnostic_gates() {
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

    // Env-var parsing seam used by gemv_dispatch.rs::should_fuse_res1_ffn_norm.
    assert!(should_fuse_res1_ffn_norm_from_env(Some(89), None, None));
    assert!(should_fuse_res1_ffn_norm_from_env(
        Some(89),
        Some("0"),
        Some("0")
    ));
    assert!(!should_fuse_res1_ffn_norm_from_env(
        Some(89),
        Some("1"),
        None
    ));
    assert!(!should_fuse_res1_ffn_norm_from_env(
        Some(89),
        None,
        Some("1")
    ));
    assert!(!should_fuse_res1_ffn_norm_from_env(
        Some(89),
        Some("1"),
        Some("1")
    ));
    assert!(!should_fuse_res1_ffn_norm_from_env(Some(100), None, None));
}

#[test]
fn decode_fusion_call_sites_preserve_dump_order_skip_duplicate_norm_and_preload() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let clean = |s: &str| -> Vec<String> {
        s.lines()
            .map(|l| l.split("//").next().unwrap_or("").trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    };

    // 1. gemv_dispatch.rs: computes fuse_res1_ffn_norm once and passes to both phases.
    let dispatch_src =
        std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/gemv_dispatch.rs"))
            .expect("read gemv_dispatch.rs");
    let d_start = dispatch_src
        .find("let fuse_res1_ffn_norm = self.should_fuse_res1_ffn_norm();")
        .expect("fuse_res1_ffn_norm binding present");
    let d_end = dispatch_src[d_start..]
        .find("std::mem::forget(hidden_buf1);")
        .expect("mem::forget present");
    assert_eq!(
        clean(&dispatch_src[d_start..d_start + d_end]),
        vec![
            "let fuse_res1_ffn_norm = self.should_fuse_res1_ffn_norm();",
            "self.workspace_attention_residual_phase(",
            "input, &hidden_buf1, &q_buf, &k_buf, &v_buf,",
            "&attn_out_buf, &input_staging,",
            "layer_idx, layer_weights, hidden_dim, q_dim,",
            "epsilon, fuse_res1_ffn_norm, skip_debug, profiling,",
            ")?;",
            "self.workspace_ffn_phase(",
            "&hidden_buf1, &hidden_buf2, &input_staging,",
            "&ffn_gate_buf, &ffn_up_buf, &ffn_act_buf,",
            "layer_idx, layer_weights, hidden_dim, intermediate_dim,",
            "skip_debug, profiling,",
            ")?;",
        ]
    );

    // 2. phase_attention.rs: wires CudaRes1FfnNorm into execute_res1_ffn_norm_stage with exact args.
    let attn_src =
        std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/phase_attention.rs"))
            .expect("read phase_attention.rs");
    let attn_start = attn_src
        .find("fn fused_res1_rmsnorm(&mut self)")
        .expect("fused_res1_rmsnorm present");
    let attn_end = attn_src[attn_start..]
        .find("\n    }\n")
        .expect("phase_attention fn end");
    assert_eq!(
        clean(&attn_src[attn_start..attn_start + attn_end]),
        vec![
            "fn fused_res1_rmsnorm(&mut self) -> Result<(), GpuError> {",
            "self.exec.batched_fused_residual_rmsnorm_into(",
            "self.input, self.hidden_buf1, self.input_staging, self.hidden_buf1,",
            "self.layer_weights.ffn_norm_ptr, self.layer_weights.ffn_norm_len, self.hidden_dim, 1, self.epsilon,",
            ")",
            "}",
            "fn separate_res1(&mut self) -> Result<(), GpuError> { self.exec.residual_add_into(self.input, self.hidden_buf1, self.input_staging, self.hidden_dim) }",
            "fn separate_ffn_norm(&mut self) -> Result<(), GpuError> {",
            "self.exec.rmsnorm_ptr_into(self.input_staging, self.layer_weights.ffn_norm_ptr, self.layer_weights.ffn_norm_len, self.hidden_buf1, self.hidden_dim, self.epsilon)",
            "}",
            "}",
            "let mut ops = CudaRes1FfnNorm {",
            "exec: self, input, hidden_buf1, attn_out_buf, input_staging,",
            "layer_idx, layer_weights, hidden_dim, q_dim, epsilon,",
            "};",
            "crate::fused_residual_rmsnorm_plan::execute_res1_ffn_norm_stage(",
            "&mut ops, fuse_res1_ffn_norm, profiling, !skip_debug && layer_idx < 4,",
            ")",
        ]
    );

    // 3. indexed_ffn.rs: no longer duplicates rmsnorm_ptr_into or FfnNorm dump.
    let ffn_src =
        std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/indexed_ffn.rs"))
            .expect("read indexed_ffn.rs");
    let ffn_code = clean(&ffn_src).join("\n");
    assert!(
        !ffn_code.contains("rmsnorm_ptr_into"),
        "indexed_ffn.rs must not duplicate rmsnorm_ptr_into now that execute_res1_ffn_norm_stage owns Phase 6"
    );
    assert!(
        !ffn_code.contains("SaveTensorStage::FfnNorm"),
        "indexed_ffn.rs must not duplicate SaveTensorStage::FfnNorm dump"
    );

    // 3b. gemv_dispatch.rs::should_fuse_res1_ffn_norm delegates to should_fuse_res1_ffn_norm_from_env.
    let gate_start = dispatch_src
        .find("pub(crate) fn should_fuse_res1_ffn_norm(&self) -> bool {")
        .expect("should_fuse_res1_ffn_norm present");
    let gate_end = dispatch_src[gate_start..]
        .find("\n    }\n")
        .expect("should_fuse_res1_ffn_norm end");
    assert_eq!(
        clean(&dispatch_src[gate_start..gate_start + gate_end]),
        vec![
            "pub(crate) fn should_fuse_res1_ffn_norm(&self) -> bool {",
            "static CORRECTNESS: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();",
            "static CPU_NORM: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();",
            "let correctness = CORRECTNESS.get_or_init(|| std::env::var(\"CORRECTNESS_MODE\").ok());",
            "let cpu_norm = CPU_NORM.get_or_init(|| std::env::var(\"CPU_RMSNORM\").ok());",
            "crate::fused_residual_rmsnorm_plan::should_fuse_res1_ffn_norm_from_env(",
            "self.gpu_profile.detected_cc,",
            "correctness.as_deref(),",
            "cpu_norm.as_deref(),",
            ")",
        ]
    );

    // 4. modules_utilities.rs: preloads matching cache key before CUDA graph capture.
    let preload_src =
        std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/modules_utilities.rs"))
            .expect("read modules_utilities.rs");
    let pre_start = preload_src
        .find("if self.should_fuse_res1_ffn_norm() {")
        .expect("preload gate present");
    let pre_end = preload_src[pre_start..]
        .find("\n    }\n")
        .expect("preload fn end");
    assert_eq!(
        clean(&preload_src[pre_start..pre_start + pre_end]),
        vec![
            "if self.should_fuse_res1_ffn_norm() {",
            "let fused_key = format!(",
            "\"batched_fused_residual_rmsnorm_{}_{}\",",
            "hidden_dim,",
            "Self::f32_bits_tag(epsilon)",
            ");",
            "let kernel_type = KernelType::BatchedFusedResidualRmsNorm {",
            "hidden_size: hidden_dim,",
            "batch_size: 1,",
            "epsilon,",
            "};",
            "self.ensure_kernel_module(&fused_key, &kernel_type)?;",
            "}",
            "Ok(())",
        ]
    );
}

#[test]
fn execute_res1_ffn_norm_stage_cpu_fake_executor_matches_fused_and_separate_end_to_end() {
    struct CpuFakeWorkspace {
        input: Vec<f32>,
        hidden_buf1: Vec<f32>,
        input_staging: Vec<f32>,
        gamma: Vec<f32>,
        eps: f32,
        attn_out_dump: Option<Vec<f32>>,
        res1_dump: Option<Vec<f32>>,
        ffn_norm_dump: Option<Vec<f32>>,
        events: Vec<&'static str>,
        fail_on: Option<&'static str>,
    }

    impl Res1FfnNormOps for CpuFakeWorkspace {
        type BrickTimer = u32;
        type NamedTimer = u32;
        type Error = &'static str;

        fn dump_attention_and_attn_out(&mut self) {
            self.events.push("dump_attn_out");
            self.attn_out_dump = Some(self.hidden_buf1.clone());
        }
        fn dump_post_attn_residual(&mut self) {
            self.events.push("dump_res1");
            self.res1_dump = Some(self.input_staging.clone());
        }
        fn dump_ffn_norm(&mut self) {
            self.events.push("dump_ffn_norm");
            self.ffn_norm_dump = Some(self.hidden_buf1.clone());
        }
        fn debug_check_residual1(&mut self) -> Result<(), Self::Error> {
            self.events.push("debug_res1");
            if self.fail_on == Some("debug_res1") {
                return Err("debug_err");
            }
            Ok(())
        }
        fn start_rmsnorm_brick(&mut self) -> Option<u32> {
            self.events.push("start_rmsnorm");
            Some(1)
        }
        fn stop_rmsnorm_brick(&mut self, t: Option<u32>) {
            assert_eq!(t, Some(1));
            self.events.push("stop_rmsnorm");
        }
        fn start_residual1_timer(&mut self) -> Option<u32> {
            self.events.push("start_res1");
            Some(2)
        }
        fn stop_residual1_timer(&mut self, t: Option<u32>) {
            assert_eq!(t, Some(2));
            self.events.push("stop_res1");
        }
        fn fused_res1_rmsnorm(&mut self) -> Result<(), Self::Error> {
            self.events.push("fused_res1_rmsnorm");
            if self.fail_on == Some("fused") {
                return Err("fused_err");
            }
            // Mirrors BatchedFusedResidualRmsNormKernel in-place semantics (hidden_buf1 overwritten).
            let n = self.input.len();
            let mut sq = 0.0_f32;
            for i in 0..n {
                let s = self.input[i] + self.hidden_buf1[i];
                self.input_staging[i] = s;
                sq += s * s;
            }
            let inv = 1.0_f32 / (sq / (n as f32) + self.eps).sqrt();
            for i in 0..n {
                self.hidden_buf1[i] = self.input_staging[i] * inv * self.gamma[i];
            }
            Ok(())
        }
        fn separate_res1(&mut self) -> Result<(), Self::Error> {
            self.events.push("separate_res1");
            if self.fail_on == Some("sep_res1") {
                return Err("sep_res1_err");
            }
            for i in 0..self.input.len() {
                self.input_staging[i] = self.input[i] + self.hidden_buf1[i];
            }
            Ok(())
        }
        fn separate_ffn_norm(&mut self) -> Result<(), Self::Error> {
            self.events.push("separate_ffn_norm");
            if self.fail_on == Some("sep_norm") {
                return Err("sep_norm_err");
            }
            let n = self.input_staging.len();
            let mean_sq = self.input_staging.iter().map(|v| v * v).sum::<f32>() / (n as f32);
            let inv = 1.0_f32 / (mean_sq + self.eps).sqrt();
            for i in 0..n {
                self.hidden_buf1[i] = self.input_staging[i] * inv * self.gamma[i];
            }
            Ok(())
        }
    }

    let n = 1536usize;
    let input: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 1.7).collect();
    let attn_out: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.029).cos() * 0.9).collect();
    let gamma: Vec<f32> = (0..n).map(|i| 0.5 + ((i % 37) as f32) * 0.04).collect();
    let make_ws = |fail_on| CpuFakeWorkspace {
        input: input.clone(),
        hidden_buf1: attn_out.clone(),
        input_staging: vec![0.0; n],
        gamma: gamma.clone(),
        eps: 1e-6,
        attn_out_dump: None,
        res1_dump: None,
        ffn_norm_dump: None,
        events: Vec::new(),
        fail_on,
    };

    let mut fused_ws = make_ws(None);
    let mut sep_ws = make_ws(None);
    execute_res1_ffn_norm_stage(&mut fused_ws, true, true, true).expect("fused stage");
    execute_res1_ffn_norm_stage(&mut sep_ws, false, true, true).expect("separate stage");

    // Pre-overwrite AttnOut dump, PostAttnResidual, and FfnNorm all match across fused vs separate.
    assert_eq!(fused_ws.attn_out_dump.as_deref(), Some(attn_out.as_slice()));
    assert_eq!(sep_ws.attn_out_dump.as_deref(), Some(attn_out.as_slice()));
    assert_eq!(
        fused_ws.res1_dump.as_deref(),
        Some(fused_ws.input_staging.as_slice())
    );
    assert_eq!(
        fused_ws.ffn_norm_dump.as_deref(),
        Some(fused_ws.hidden_buf1.as_slice())
    );
    for i in 0..n {
        assert!((fused_ws.input_staging[i] - sep_ws.input_staging[i]).abs() < 1e-6);
        assert!((fused_ws.hidden_buf1[i] - sep_ws.hidden_buf1[i]).abs() < 1e-6);
    }
    assert_eq!(
        fused_ws.events,
        vec![
            "dump_attn_out",
            "start_rmsnorm",
            "fused_res1_rmsnorm",
            "stop_rmsnorm",
            "debug_res1",
            "dump_res1",
            "dump_ffn_norm"
        ]
    );
    assert_eq!(
        sep_ws.events,
        vec![
            "dump_attn_out",
            "start_res1",
            "separate_res1",
            "stop_res1",
            "debug_res1",
            "dump_res1",
            "start_rmsnorm",
            "separate_ffn_norm",
            "stop_rmsnorm",
            "dump_ffn_norm"
        ]
    );

    // Non-profiling + skip_debug omits timers and debug checks.
    let mut quiet_fused = make_ws(None);
    execute_res1_ffn_norm_stage(&mut quiet_fused, true, false, false).expect("quiet fused");
    assert_eq!(
        quiet_fused.events,
        vec![
            "dump_attn_out",
            "fused_res1_rmsnorm",
            "dump_res1",
            "dump_ffn_norm"
        ]
    );

    // Error propagation aborts before stop_* or downstream ops.
    let mut err_fused = make_ws(Some("fused"));
    assert_eq!(
        execute_res1_ffn_norm_stage(&mut err_fused, true, true, true),
        Err("fused_err")
    );
    assert_eq!(
        err_fused.events,
        vec!["dump_attn_out", "start_rmsnorm", "fused_res1_rmsnorm"]
    );

    let mut err_sep = make_ws(Some("sep_norm"));
    assert_eq!(
        execute_res1_ffn_norm_stage(&mut err_sep, false, true, false),
        Err("sep_norm_err")
    );
    assert_eq!(
        err_sep.events,
        vec![
            "dump_attn_out",
            "start_res1",
            "separate_res1",
            "stop_res1",
            "dump_res1",
            "start_rmsnorm",
            "separate_ffn_norm"
        ]
    );
}

#[test]
fn batched_fused_residual_rmsnorm_kernel_builder_separates_pass1_and_pass2_with_bar_sync() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(
        manifest_dir.join("../aprender-gpu/src/kernels/elementwise/residual.rs"),
    )
    .expect("read aprender-gpu residual.rs");
    let k_start = src
        .find("impl Kernel for BatchedFusedResidualRmsNormKernel")
        .expect("BatchedFusedResidualRmsNormKernel impl present");
    let k_body = &src[k_start..];
    let sum_end = k_body
        .find("ctx.label(\"sum_loop_end\");")
        .expect("sum_loop_end");
    let norm_start = k_body.find("ctx.label(\"norm_loop\");").expect("norm_loop");
    let norm_end = k_body[norm_start..]
        .find("ctx.label(\"exit\");")
        .map(|o| norm_start + o)
        .expect("exit label");
    let pass1 = &k_body[..sum_end];
    let between = &k_body[sum_end..norm_start];
    let pass2 = &k_body[norm_start..norm_end];

    // Pass 1 writes only residual_out (never normed_out).
    assert!(pass1.contains("ctx.st_global_f32(res_out_addr, sum_val);"));
    assert!(!pass1.contains("norm_out_addr"));
    // Two block-wide barriers separate Pass 1 from Pass 2.
    assert_eq!(between.matches("ctx.bar_sync(0);").count(), 2);
    // Pass 2 reads only residual_out + gamma and never re-reads residual/input addresses or pointers.
    assert!(pass2.contains("let res_out_read_addr = ctx.add_u64(res_out_ptr, elem_offset2);"));
    for forbidden in ["residual_ptr", "input_ptr", "res_addr", "inp_addr"] {
        assert!(
            !pass2.contains(forbidden),
            "Pass 2 must not reference {forbidden}"
        );
    }
}

#[test]
fn plan_accepts_inplace_normed_out_aliasing_add_in_for_workspace_decode() {
    let plan = plan_batched_fused_residual_rmsnorm(
        ResidualInPtr(0x1000),
        AddInPtr(0x2000),
        ResidualOutPtr(0x3000),
        NormedOutPtr(0x2000),
        GammaPtr(0x4000),
        1536,
        1536,
        1,
    )
    .expect("in-place normed_out == add_in with disjoint residual_out must plan cleanly");
    assert_eq!(plan.grid, (1, 1, 1));
    assert_eq!(plan.block, (256, 1, 1));
    assert_eq!(plan.arg_data, [0x1000, 0x2000, 0x3000, 0x2000, 0x4000]);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA GPU; run with --features cuda -- --ignored"]
fn cuda_inplace_batched_fused_residual_rmsnorm_matches_separate_ops() {
    use crate::cuda::CudaExecutor;
    use trueno_gpu::driver::GpuBuffer;

    let mut exec = CudaExecutor::new(0).expect("CUDA GPU required for --ignored test");
    let hidden_dim = 1536u32;
    let n = hidden_dim as usize;
    let eps = 1e-6_f32;
    let input_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 1.7).collect();
    let attn_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.029).cos() * 0.9).collect();
    let gamma_h: Vec<f32> = (0..n).map(|i| 0.5 + ((i % 37) as f32) * 0.04).collect();

    let input = GpuBuffer::from_host(exec.context(), &input_h).expect("upload input");
    let hidden_fused = GpuBuffer::from_host(exec.context(), &attn_h).expect("upload fused buf1");
    let hidden_sep = GpuBuffer::from_host(exec.context(), &attn_h).expect("upload sep buf1");
    let staging_fused = GpuBuffer::<f32>::new(exec.context(), n).expect("alloc staging_fused");
    let staging_sep = GpuBuffer::<f32>::new(exec.context(), n).expect("alloc staging_sep");
    let normed_sep = GpuBuffer::<f32>::new(exec.context(), n).expect("alloc normed_sep");
    let gamma = GpuBuffer::from_host(exec.context(), &gamma_h).expect("upload gamma");

    // Fused in-place call (matches phase_attention.rs: normed_out aliases hidden_fused).
    exec.batched_fused_residual_rmsnorm_into(
        &input,
        &hidden_fused,
        &staging_fused,
        &hidden_fused,
        gamma.as_ptr(),
        n,
        hidden_dim,
        1,
        eps,
    )
    .expect("batched_fused_residual_rmsnorm_into");

    // Separate reference path (matches phase_attention.rs else + indexed_ffn.rs).
    exec.residual_add_into(&input, &hidden_sep, &staging_sep, hidden_dim)
        .expect("residual_add_into");
    exec.rmsnorm_ptr_into(
        &staging_sep,
        gamma.as_ptr(),
        n,
        &normed_sep,
        hidden_dim,
        eps,
    )
    .expect("rmsnorm_ptr_into");
    exec.synchronize().expect("sync");

    let mut got_res = vec![0.0_f32; n];
    let mut exp_res = vec![0.0_f32; n];
    let mut got_norm = vec![0.0_f32; n];
    let mut exp_norm = vec![0.0_f32; n];
    staging_fused
        .copy_to_host(&mut got_res)
        .expect("download fused res");
    staging_sep
        .copy_to_host(&mut exp_res)
        .expect("download sep res");
    hidden_fused
        .copy_to_host(&mut got_norm)
        .expect("download fused norm");
    normed_sep
        .copy_to_host(&mut exp_norm)
        .expect("download sep norm");

    let max_res_err = got_res
        .iter()
        .zip(&exp_res)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let max_norm_err = got_norm
        .iter()
        .zip(&exp_norm)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_res_err < 1e-5, "residual_out max_err={max_res_err}");
    assert!(max_norm_err < 1e-5, "normed_out max_err={max_norm_err}");
}
