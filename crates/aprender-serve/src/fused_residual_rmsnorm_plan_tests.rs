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
            "epsilon, fuse_res1_ffn_norm, skip_debug, profiling,",
            ")?;",
        ]
    );

    // 2. phase_attention.rs: AttnOut dump precedes fused kernel; exact 9-arg call; FfnNorm follows.
    let attn_src =
        std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/phase_attention.rs"))
            .expect("read phase_attention.rs");
    let attn_start = attn_src
        .find(
            "self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::Attention",
        )
        .expect("Attention dump present");
    let attn_end = attn_src[attn_start..]
        .find("\n    }\n")
        .expect("phase_attention fn end");
    assert_eq!(
        clean(&attn_src[attn_start..attn_start + attn_end]),
        vec![
            "self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::Attention, layer_idx as u32, attn_out_buf, q_dim as usize);",
            "self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::AttnOut, layer_idx as u32, hidden_buf1, hidden_dim as usize);",
            "crate::fused_residual_rmsnorm_plan::run_residual_ffn_norm_phase(",
            "self,",
            "fuse_res1_ffn_norm,",
            "profiling,",
            "CudaExecutor::start_brick_id,",
            "CudaExecutor::stop_brick_id,",
            "CudaExecutor::start_brick_timer,",
            "CudaExecutor::stop_brick_timer,",
            "|e| {",
            "e.batched_fused_residual_rmsnorm_into(",
            "input, hidden_buf1, input_staging, hidden_buf1,",
            "layer_weights.ffn_norm_ptr, layer_weights.ffn_norm_len, hidden_dim, 1, epsilon,",
            ")",
            "},",
            "|e| e.residual_add_into(input, hidden_buf1, input_staging, hidden_dim),",
            ")?;",
            "if !skip_debug && layer_idx < 4 {",
            "self.debug_check_buf(input_staging, \"Residual1\", layer_idx)?;",
            "}",
            "self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::PostAttnResidual, layer_idx as u32, input_staging, hidden_dim as usize);",
            "if fuse_res1_ffn_norm {",
            "self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::FfnNorm, layer_idx as u32, hidden_buf1, hidden_dim as usize);",
            "}",
            "Ok(())",
        ]
    );

    // 3. indexed_ffn.rs: skips duplicate rmsnorm_ptr_into when res1_ffn_norm_fused is true.
    let ffn_src =
        std::fs::read_to_string(manifest_dir.join("src/cuda/executor/layers/indexed_ffn.rs"))
            .expect("read indexed_ffn.rs");
    let ffn_start = ffn_src
        .find("if !res1_ffn_norm_fused {")
        .expect("res1_ffn_norm_fused guard present");
    let ffn_end = ffn_src[ffn_start..]
        .find("self.q8_activation_valid = false;")
        .expect("q8 invalidation present");
    assert_eq!(
        clean(&ffn_src[ffn_start..ffn_start + ffn_end]),
        vec![
            "if !res1_ffn_norm_fused {",
            "let timer_rmsnorm2 = if profiling {",
            "self.start_brick_id(trueno::BrickId::RmsNorm)",
            "} else {",
            "None",
            "};",
            "self.rmsnorm_ptr_into(",
            "input_staging,",
            "layer_weights.ffn_norm_ptr,",
            "layer_weights.ffn_norm_len,",
            "hidden_buf1,",
            "hidden_dim,",
            "epsilon,",
            ")?;",
            "if profiling {",
            "self.stop_brick_id(timer_rmsnorm2, 1);",
            "}",
            "self.dump_stage(crate::inference_trace::save_tensor_stage::SaveTensorStage::FfnNorm, layer_idx as u32, hidden_buf1, hidden_dim as usize);",
            "}",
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
fn run_residual_ffn_norm_phase_dispatches_branch_attributes_profiler_and_propagates_errors() {
    #[derive(Default)]
    struct MockCtx {
        events: Vec<String>,
    }

    let mut run_case =
        |fused: bool, profiling: bool, fail: bool| -> (Result<(), &'static str>, Vec<String>) {
            let mut ctx = MockCtx::default();
            let res = run_residual_ffn_norm_phase(
                &mut ctx,
                fused,
                profiling,
                |c, id| {
                    c.events.push(format!("start_brick:{id:?}"));
                    Some(41u32)
                },
                |c, tok, elems| {
                    c.events.push(format!("stop_brick:{tok:?}:{elems}"));
                },
                |c, name| {
                    c.events.push(format!("start_named:{name}"));
                    Some(42u32)
                },
                |c, tok, elems| {
                    c.events.push(format!("stop_named:{tok:?}:{elems}"));
                },
                |c| {
                    c.events.push("fused_op".to_string());
                    if fail {
                        Err("fused_err")
                    } else {
                        Ok(())
                    }
                },
                |c| {
                    c.events.push("separate_res1".to_string());
                    if fail {
                        Err("sep_err")
                    } else {
                        Ok(())
                    }
                },
            );
            (res, ctx.events)
        };

    // Fused + profiling: attributes under BrickId::RmsNorm, skips separate path.
    let (res, events) = run_case(true, true, false);
    assert_eq!(res, Ok(()));
    assert_eq!(
        events,
        vec!["start_brick:RmsNorm", "fused_op", "stop_brick:Some(41):1"]
    );

    // Fused without profiling: zero profiler calls.
    let (res, events) = run_case(true, false, false);
    assert_eq!(res, Ok(()));
    assert_eq!(events, vec!["fused_op"]);

    // Separate + profiling: attributes under "Residual1", skips fused path.
    let (res, events) = run_case(false, true, false);
    assert_eq!(res, Ok(()));
    assert_eq!(
        events,
        vec![
            "start_named:Residual1",
            "separate_res1",
            "stop_named:Some(42):1"
        ]
    );

    // Separate without profiling: zero profiler calls.
    let (res, events) = run_case(false, false, false);
    assert_eq!(res, Ok(()));
    assert_eq!(events, vec!["separate_res1"]);

    // Error propagation skips stop_* on both branches.
    let (res, events) = run_case(true, true, true);
    assert_eq!(res, Err("fused_err"));
    assert_eq!(events, vec!["start_brick:RmsNorm", "fused_op"]);

    let (res, events) = run_case(false, true, true);
    assert_eq!(res, Err("sep_err"));
    assert_eq!(events, vec!["start_named:Residual1", "separate_res1"]);
}

#[test]
fn inplace_fused_residual_rmsnorm_matches_separate_residual_and_rmsnorm() {
    let n = 1536usize;
    let eps = 1e-6_f32;
    let input: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 1.7).collect();
    let attn_out: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.029).cos() * 0.9).collect();
    let gamma: Vec<f32> = (0..n).map(|i| 0.5 + ((i % 37) as f32) * 0.04).collect();

    // Separate reference: residual_add -> input_staging, then rmsnorm(input_staging, gamma) -> normed.
    let sep_res: Vec<f32> = input.iter().zip(&attn_out).map(|(a, b)| a + b).collect();
    let sep_mean_sq = sep_res.iter().map(|v| v * v).sum::<f32>() / (n as f32);
    let sep_inv = 1.0_f32 / (sep_mean_sq + eps).sqrt();
    let sep_norm: Vec<f32> = sep_res
        .iter()
        .zip(&gamma)
        .map(|(r, g)| r * sep_inv * g)
        .collect();

    // In-place fused two-pass model (normed_out aliases add_in):
    // Pass 1 reads input + buf1, writes only disjoint res_out and accumulates sq_sum.
    let mut fused_buf1 = attn_out;
    let mut fused_res = vec![0.0_f32; n];
    let mut sq_sum = 0.0_f32;
    for i in 0..n {
        let sum = input[i] + fused_buf1[i];
        fused_res[i] = sum;
        sq_sum += sum * sum;
    }
    // Barrier -> Pass 2 reads only fused_res + gamma, overwrites fused_buf1 in place.
    let inv = 1.0_f32 / (sq_sum / (n as f32) + eps).sqrt();
    for i in 0..n {
        fused_buf1[i] = fused_res[i] * inv * gamma[i];
    }

    for i in 0..n {
        assert!(
            (fused_res[i] - sep_res[i]).abs() < 1e-6,
            "res mismatch at {i}"
        );
        assert!(
            (fused_buf1[i] - sep_norm[i]).abs() < 1e-6,
            "norm mismatch at {i}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_inplace_batched_fused_residual_rmsnorm_matches_separate_ops() {
    use crate::cuda::CudaExecutor;
    use trueno_gpu::driver::GpuBuffer;

    let Ok(mut exec) = CudaExecutor::new(0) else {
        return;
    };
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
