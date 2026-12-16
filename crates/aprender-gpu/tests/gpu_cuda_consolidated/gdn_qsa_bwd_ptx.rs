#![cfg(feature = "cuda")]
use trueno_gpu::kernels::gdn::{PartialRopeBwdKernel, QsaSelectedSoftmaxBwdKernel};
use trueno_gpu::kernels::Kernel;

#[test]
fn partial_rope_bwd_emits_valid_ptx_across_configs() {
    let configs = [(16, 256, 128), (8, 128, 64), (32, 256, 64)];
    let mut names = Vec::new();
    for (num_heads, head_dim, rotary_dim) in configs {
        let kernel = PartialRopeBwdKernel::new(num_heads, head_dim, rotary_dim);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty());
        assert!(ptx.contains(".entry "), "missing .entry in:\n{ptx}");
        assert!(
            ptx.contains(kernel.name()),
            "missing kernel name in:\n{ptx}"
        );
        for param in ["dy_ptr", "dx_ptr", "position", "theta_scale"] {
            assert!(ptx.contains(param), "missing param {param} in:\n{ptx}");
        }
        names.push(kernel.name().to_string());
    }
    names.sort();
    names.dedup();
    assert_eq!(names.len(), configs.len(), "kernel names must be distinct");
}

#[test]
fn qsa_selected_softmax_bwd_emits_valid_ptx_across_configs() {
    let configs = [16, 32, 64];
    let mut names = Vec::new();
    for top_k in configs {
        let kernel = QsaSelectedSoftmaxBwdKernel::new(top_k);
        let ptx = kernel.emit_ptx();
        assert!(!ptx.is_empty());
        assert!(ptx.contains(".entry "), "missing .entry in:\n{ptx}");
        assert!(
            ptx.contains(kernel.name()),
            "missing kernel name in:\n{ptx}"
        );
        for param in ["probs", "d_attn", "sel_idx", "d_scores", "num_rows"] {
            assert!(ptx.contains(param), "missing param {param} in:\n{ptx}");
        }
        names.push(kernel.name().to_string());
    }
    names.sort();
    names.dedup();
    assert_eq!(names.len(), configs.len(), "kernel names must be distinct");
}

#[test]
#[should_panic(expected = "rotary_dim must be even")]
fn partial_rope_bwd_rejects_odd_rotary_dim() {
    let _ = PartialRopeBwdKernel::new(2, 8, 3);
}

fn assert_close_rel(actual: &[f32], expected: &[f32], rel_tol: f32, abs_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let tol = abs_tol.max(rel_tol * e.abs());
        assert!(
            diff <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={diff}, tol={tol}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
fn partial_rope_bwd_cuda_matches_reference() {
    use std::ffi::c_void;
    use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};

    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let num_heads = 2u32;
    let head_dim = 8u32;
    let rotary_dim = 4u32;
    let half = rotary_dim / 2;
    let position = 3u32;
    let theta_scale = 0.25f32;

    let dy: Vec<f32> = (0..(num_heads * head_dim))
        .map(|i| 0.3 * (i as f32 + 1.0))
        .collect();
    let mut expected = vec![0.0f32; dy.len()];
    for h in 0..num_heads as usize {
        let base = h * head_dim as usize;
        for j in 0..half as usize {
            let mut theta = position as f32;
            for _ in 0..j {
                theta *= theta_scale;
            }
            let (sin, cos) = theta.sin_cos();
            let dy_even = dy[base + j];
            let dy_odd = dy[base + j + half as usize];
            expected[base + j] = dy_even * cos + dy_odd * sin;
            expected[base + j + half as usize] = -dy_even * sin + dy_odd * cos;
        }
        for d in rotary_dim as usize..head_dim as usize {
            expected[base + d] = dy[base + d];
        }
    }

    let kernel = PartialRopeBwdKernel::new(num_heads, head_dim, rotary_dim);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("compile PTX");
    let stream = CudaStream::new(&ctx).expect("stream");
    let dy_buf = GpuBuffer::from_host(&ctx, &dy).expect("dy_buf");
    let dx_buf = GpuBuffer::<f32>::new(&ctx, dy.len()).expect("dx_buf");

    let mut dy_ptr = dy_buf.as_ptr();
    let mut dx_ptr = dx_buf.as_ptr();
    let mut pos_arg = position;
    let mut scale_arg = theta_scale;
    let mut args: [*mut c_void; 4] = [
        (&mut dy_ptr as *mut u64).cast(),
        (&mut dx_ptr as *mut u64).cast(),
        (&mut pos_arg as *mut u32).cast(),
        (&mut scale_arg as *mut f32).cast(),
    ];
    let cfg = LaunchConfig {
        grid: (num_heads, 1, 1),
        block: (head_dim, 1, 1),
        shared_mem: 0,
    };
    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
            .expect("launch");
    }
    stream.synchronize().expect("sync");

    let mut actual = vec![0.0f32; dy.len()];
    dx_buf.copy_to_host(&mut actual).expect("copy_to_host");
    assert_close_rel(&actual, &expected, 1e-4, 1e-5, "partial_rope_bwd");
}

#[cfg(feature = "cuda")]
#[test]
fn qsa_selected_softmax_bwd_cuda_matches_reference() {
    use std::ffi::c_void;
    use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};

    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let top_k = 4u32;
    let num_rows = 2u32;
    let probs = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.2, 0.2, 0.1];
    let d_attn = vec![1.0f32, -0.5, 0.25, 0.75, -0.2, 0.4, 0.8, -0.6];
    // Permuted sel_idx pins indirect scatter (identity 0..8 would hide ignoring sel_idx)
    let sel_idx: Vec<u32> = vec![3, 0, 2, 1, 7, 4, 6, 5];

    let mut expected = vec![0.0f32; (num_rows * top_k) as usize];
    for r in 0..num_rows as usize {
        let base = r * top_k as usize;
        let dot: f32 = (0..top_k as usize)
            .map(|k| probs[base + k] * d_attn[base + k])
            .sum();
        for k in 0..top_k as usize {
            expected[sel_idx[base + k] as usize] = probs[base + k] * (d_attn[base + k] - dot);
        }
    }

    let kernel = QsaSelectedSoftmaxBwdKernel::new(top_k);
    let mut module = CudaModule::from_ptx(&ctx, &kernel.emit_ptx()).expect("compile PTX");
    let stream = CudaStream::new(&ctx).expect("stream");
    let probs_buf = GpuBuffer::from_host(&ctx, &probs).expect("probs_buf");
    let d_attn_buf = GpuBuffer::from_host(&ctx, &d_attn).expect("d_attn_buf");
    let sel_idx_buf = GpuBuffer::from_host(&ctx, &sel_idx).expect("sel_idx_buf");
    let d_scores_buf = GpuBuffer::<f32>::new(&ctx, expected.len()).expect("d_scores_buf");

    let mut probs_ptr = probs_buf.as_ptr();
    let mut d_attn_ptr = d_attn_buf.as_ptr();
    let mut sel_idx_ptr = sel_idx_buf.as_ptr();
    let mut d_scores_ptr = d_scores_buf.as_ptr();
    let mut rows_arg = num_rows;
    let mut args: [*mut c_void; 5] = [
        (&mut probs_ptr as *mut u64).cast(),
        (&mut d_attn_ptr as *mut u64).cast(),
        (&mut sel_idx_ptr as *mut u64).cast(),
        (&mut d_scores_ptr as *mut u64).cast(),
        (&mut rows_arg as *mut u32).cast(),
    ];
    let cfg = LaunchConfig {
        grid: (num_rows, 1, 1),
        block: (top_k, 1, 1),
        shared_mem: 0,
    };
    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &cfg, &mut args)
            .expect("launch");
    }
    stream.synchronize().expect("sync");

    let mut actual = vec![0.0f32; expected.len()];
    d_scores_buf
        .copy_to_host(&mut actual)
        .expect("copy_to_host");
    assert_close_rel(&actual, &expected, 1e-4, 1e-5, "qsa_selected_softmax_bwd");
}
