use super::*;

#[test]
fn is_cuda_unavailable_and_classify_use_real_gpu_error() {
    let no_dev = GpuError::CudaNotAvailable("no CUDA device found (CUDA_ERROR_NO_DEVICE)".into());
    let init_err = GpuError::DeviceInit("cuInit failed (code 3)".into());
    assert!(is_cuda_unavailable(&no_dev));
    assert!(!is_cuda_unavailable(&init_err));
    assert!(!is_cuda_unavailable(&GpuError::InvalidLaunchConfig(
        "bad".into()
    )));

    assert_eq!(
        classify_cuda_init(Err(no_dev), is_cuda_unavailable, || Ok::<(), GpuError>(()))
            .expect("CudaNotAvailable must fall back to Ok(None)"),
        None
    );
    let err = classify_cuda_init(
        Err(init_err),
        is_cuda_unavailable,
        || Ok::<(), GpuError>(()),
    )
    .expect_err("DeviceInit must propagate Err");
    assert!(err.contains("cuInit failed (code 3)"), "{err}");
}

#[test]
fn try_gate_val_cuda_rejects_invalid_buffer_lengths_without_gpu() {
    let err = try_gate_val_cuda(&[0.0; 3], &[0.0; 4], &[0.0; 2], 2, 2, 1)
        .expect_err("short key must propagate Err before CUDA init");
    assert!(err.contains("key_len=3"), "{err}");
}

#[test]
#[ignore = "requires CUDA GPU"]
fn ple_cuda_state_rejects_invalid_dims_short_key_and_matches_cpu_ref() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required for ignored GPU test");
    assert!(PleCudaState::new(&ctx, 0, 64).is_err());
    let stream = CudaStream::new(&ctx).expect("stream");
    let (c, h, seq) = (2u32, 64u32, 2u32);
    let mut state = PleCudaState::new(&ctx, c, h).expect("PleCudaState::new");

    let ch_len = (seq * c * h) as usize;
    let val_len = (seq * h) as usize;
    let key: Vec<f32> = (0..ch_len).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let qry: Vec<f32> = (0..ch_len).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let val: Vec<f32> = (0..val_len).map(|i| (i as f32) * 0.05 - 1.0).collect();

    let d_key = GpuBuffer::from_host(&ctx, &key).expect("d_key");
    let d_key_short = GpuBuffer::from_host(&ctx, &key[..ch_len - 1]).expect("d_key_short");
    let d_qry = GpuBuffer::from_host(&ctx, &qry).expect("d_qry");
    let d_val = GpuBuffer::from_host(&ctx, &val).expect("d_val");
    let mut d_gv = GpuBuffer::from_host(&ctx, &vec![0.0f32; ch_len]).expect("d_gv");

    // Short key buffer with valid seq kills removal of check_ple_gate_val_lens in run_gate_val
    let short_err = state
        .run_gate_val(&stream, &d_key_short, &d_qry, &d_val, &mut d_gv, seq)
        .expect_err("short key buffer must fail check_ple_gate_val_lens");
    assert!(short_err.to_string().contains("key_len="), "{short_err}");

    state
        .run_gate_val(&stream, &d_key, &d_qry, &d_val, &mut d_gv, seq)
        .expect("run_gate_val");

    let mut got = vec![0.0f32; ch_len];
    d_gv.copy_to_host(&mut got).expect("copy_to_host");

    // Also exercise the live cached try_gate_val_cuda entrypoint and verify exact match
    let got_cached = try_gate_val_cuda(&key, &qry, &val, c as usize, h as usize, seq as usize)
        .expect("try_gate_val_cuda Ok")
        .expect("CUDA GPU present");
    assert_eq!(got, got_cached);

    // Invalid buffer length propagates Err (never silently swallowed)
    assert!(try_gate_val_cuda(
        &key[..ch_len - 1],
        &qry,
        &val,
        c as usize,
        h as usize,
        seq as usize
    )
    .is_err());

    let inv_sqrt_h = 1.0f32 / (h as f32).sqrt();
    for t in 0..seq as usize {
        for s in 0..c as usize {
            let base = (t * c as usize + s) * h as usize;
            let dot: f32 = (0..h as usize).map(|j| key[base + j] * qry[base + j]).sum();
            let r = dot * inv_sqrt_h;
            let arg = if r == 0.0 {
                0.0
            } else {
                r.signum() * r.abs().max(1e-6).sqrt()
            };
            let gate = 1.0 / (1.0 + (-arg).exp());
            for d in 0..h as usize {
                let want = gate * val[t * h as usize + d];
                assert!(
                    (got[base + d] - want).abs() < 1e-4,
                    "t={t} s={s} d={d}: got={} want={want}",
                    got[base + d]
                );
            }
        }
    }
}
