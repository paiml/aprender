#![cfg(feature = "cuda")]

use trueno_gpu::kernels::gdn::DeltaRuleScanSaveStatesKernel;
use trueno_gpu::kernels::Kernel;

#[test]
fn delta_scan_states_emits_valid_ptx_with_states_out_and_loop() {
    let kernel = DeltaRuleScanSaveStatesKernel::new(4, 2, 16);
    let ptx = kernel.emit_ptx();

    assert!(!ptx.is_empty(), "PTX must be non-empty");
    assert!(
        ptx.contains(".entry gdn_delta_rule_scan_states_s4_d16"),
        "PTX missing .entry for kernel name: {ptx}"
    );
    assert!(
        ptx.contains(".param .u64 states_out"),
        "PTX missing states_out parameter: {ptx}"
    );
    assert!(
        ptx.contains("gdn_scan_states_loop:"),
        "PTX missing loop label: {ptx}"
    );
    // 16 per-token state stores + 1 output store + 16 final state stores = 33
    assert_eq!(
        ptx.matches("st.global.f32").count(),
        33,
        "expected per-token state_out stores + output + final state stores"
    );
    assert_eq!(kernel.grid(), (2, 1, 1));
    assert_eq!(kernel.block(), (16, 1, 1));
    assert_eq!(kernel.shared_bytes(), 16 * 2 * 4);
}

#[test]
fn delta_scan_states_distinct_names_across_configs() {
    let k1 = DeltaRuleScanSaveStatesKernel::new(4, 2, 16);
    let k2 = DeltaRuleScanSaveStatesKernel::new(8, 2, 16);
    let k3 = DeltaRuleScanSaveStatesKernel::new(4, 2, 32);

    assert_ne!(k1.name(), k2.name());
    assert_ne!(k1.name(), k3.name());
    assert_ne!(k2.name(), k3.name());

    assert!(k1.emit_ptx().contains(&format!(".entry {}", k1.name())));
    assert!(k2.emit_ptx().contains(&format!(".entry {}", k2.name())));
    assert!(k3.emit_ptx().contains(&format!(".entry {}", k3.name())));
}

#[test]
#[should_panic(expected = "n_heads and head_dim must be non-zero")]
fn delta_scan_states_panics_on_zero_heads() {
    let _ = DeltaRuleScanSaveStatesKernel::new(4, 0, 16);
}

#[test]
#[should_panic(expected = "n_heads and head_dim must be non-zero")]
fn delta_scan_states_panics_on_zero_head_dim() {
    let _ = DeltaRuleScanSaveStatesKernel::new(4, 2, 0);
}

fn assert_close_rel(actual: &[f32], expected: &[f32], rel_tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let denom = e.abs().max(1e-6);
        let rel_err = (a - e).abs() / denom;
        assert!(
            rel_err <= rel_tol,
            "{label}[{idx}]: actual={a}, expected={e}, rel_err={rel_err} > {rel_tol}"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn cpu_delta_scan_save_states(
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    gate: &[f32],
    state: &mut [f32],
) -> (Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut states_out = vec![0.0f32; seq_len * n_heads * head_dim * head_dim];
    let mut output = vec![0.0f32; seq_len * n_heads * head_dim];

    for t in 0..seq_len {
        for h in 0..n_heads {
            let decay = gate[t * n_heads + h].exp();
            let b = beta[t * n_heads + h];
            let qk_base = (t * n_heads + h) * head_dim;
            let st_base = h * head_dim * head_dim;
            let snap_base = (t * n_heads + h) * head_dim * head_dim;

            for j in 0..head_dim {
                let mut sum = 0.0f32;
                for i in 0..head_dim {
                    let idx = st_base + j * head_dim + i;
                    state[idx] *= decay;
                    sum += state[idx] * k[qk_base + i];
                }
                let delta = (v[qk_base + j] - sum) * b;
                let mut out_sum = 0.0f32;
                for i in 0..head_dim {
                    let idx = st_base + j * head_dim + i;
                    state[idx] += k[qk_base + i] * delta;
                    states_out[snap_base + j * head_dim + i] = state[idx];
                    out_sum += state[idx] * q[qk_base + i];
                }
                output[qk_base + j] = out_sum * scale;
            }
        }
    }

    (output, states_out)
}

#[test]
fn delta_scan_states_gpu_matches_cpu_reference_with_gate_decay() {
    use std::ffi::c_void;
    use trueno_gpu::driver::{CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig};

    let Ok(ctx) = CudaContext::new(0) else {
        return;
    };
    let stream = CudaStream::new(&ctx).expect("CUDA stream");

    let seq_len = 3usize;
    let n_heads = 2usize;
    let head_dim = 4usize;

    let q: Vec<f32> = (0..seq_len * n_heads * head_dim)
        .map(|i| 0.1 * ((i % 7) as f32 - 3.0))
        .collect();
    let k: Vec<f32> = (0..seq_len * n_heads * head_dim)
        .map(|i| 0.15 * ((i % 5) as f32 - 2.0))
        .collect();
    let v: Vec<f32> = (0..seq_len * n_heads * head_dim)
        .map(|i| 0.2 * ((i % 6) as f32 - 2.5))
        .collect();
    let beta: Vec<f32> = (0..seq_len * n_heads)
        .map(|i| 0.25 + 0.1 * (i as f32))
        .collect();
    let gate: Vec<f32> = (0..seq_len * n_heads)
        .map(|i| -0.3 - 0.2 * (i as f32))
        .collect();
    let init_state: Vec<f32> = (0..n_heads * head_dim * head_dim)
        .map(|i| 0.05 * ((i % 9) as f32 - 4.0))
        .collect();

    let mut cpu_state = init_state.clone();
    let (expected_out, expected_states) = cpu_delta_scan_save_states(
        seq_len,
        n_heads,
        head_dim,
        &q,
        &k,
        &v,
        &beta,
        &gate,
        &mut cpu_state,
    );

    let kernel =
        DeltaRuleScanSaveStatesKernel::new(seq_len as u32, n_heads as u32, head_dim as u32);
    let ptx = kernel.emit_ptx();
    let mut module = CudaModule::from_ptx(&ctx, &ptx).expect("load PTX module");

    let q_buf = GpuBuffer::from_host(&ctx, &q).expect("q_buf");
    let k_buf = GpuBuffer::from_host(&ctx, &k).expect("k_buf");
    let v_buf = GpuBuffer::from_host(&ctx, &v).expect("v_buf");
    let beta_buf = GpuBuffer::from_host(&ctx, &beta).expect("beta_buf");
    let gate_buf = GpuBuffer::from_host(&ctx, &gate).expect("gate_buf");
    let state_buf = GpuBuffer::from_host(&ctx, &init_state).expect("state_buf");
    let states_out_buf =
        GpuBuffer::<f32>::new(&ctx, expected_states.len()).expect("states_out_buf");
    let output_buf = GpuBuffer::<f32>::new(&ctx, expected_out.len()).expect("output_buf");

    let config = LaunchConfig {
        grid: kernel.grid(),
        block: kernel.block(),
        shared_mem: kernel.shared_bytes() as u32,
    };

    let mut q_ptr = q_buf.as_ptr();
    let mut k_ptr = k_buf.as_ptr();
    let mut v_ptr = v_buf.as_ptr();
    let mut beta_ptr = beta_buf.as_ptr();
    let mut gate_ptr = gate_buf.as_ptr();
    let mut state_ptr = state_buf.as_ptr();
    let mut states_out_ptr = states_out_buf.as_ptr();
    let mut output_ptr = output_buf.as_ptr();

    let mut args: [*mut c_void; 8] = [
        (&raw mut q_ptr).cast(),
        (&raw mut k_ptr).cast(),
        (&raw mut v_ptr).cast(),
        (&raw mut beta_ptr).cast(),
        (&raw mut gate_ptr).cast(),
        (&raw mut state_ptr).cast(),
        (&raw mut states_out_ptr).cast(),
        (&raw mut output_ptr).cast(),
    ];

    unsafe {
        stream
            .launch_kernel(&mut module, kernel.name(), &config, &mut args)
            .expect("launch kernel");
    }
    stream.synchronize().expect("synchronize");

    let mut actual_out = vec![0.0f32; expected_out.len()];
    output_buf
        .copy_to_host(&mut actual_out)
        .expect("copy output");
    let mut actual_states = vec![0.0f32; expected_states.len()];
    states_out_buf
        .copy_to_host(&mut actual_states)
        .expect("copy states_out");

    assert_close_rel(&actual_out, &expected_out, 1e-3, "out");
    assert_close_rel(&actual_states, &expected_states, 1e-3, "states_out");
}
