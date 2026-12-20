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
    assert_eq!(
        try_gate_val_cuda(&[], &[], &[], 2, 2, 65_536)
            .expect("seq=65536 must fall back cleanly to CPU via Ok(None)"),
        None
    );
    let err_at_cap = try_gate_val_cuda(&[], &[], &[], 2, 2, 65_535)
        .expect_err("seq=65535 must enter validation, not CPU fallback");
    assert!(err_at_cap.contains("key_len=0"), "{err_at_cap}");
    let err = try_gate_val_cuda(&[0.0; 3], &[0.0; 4], &[0.0; 2], 2, 2, 1)
        .expect_err("short key must propagate Err before CUDA init");
    assert!(err.contains("key_len=3"), "{err}");
}

#[test]
fn try_dilated_conv1d_cuda_rejects_invalid_buffer_lengths_and_falls_back_above_grid_y() {
    let mk = |ext, conv_w, hid, gv, seq| PleConv1dHostInputs {
        ext,
        conv_w,
        hid,
        gv,
        ch: 4,
        k: 4,
        dil: 2,
        seq,
    };
    // seq > 65535 exceeds CUDA gridDim.y and must fall back cleanly to CPU via Ok(None)
    assert_eq!(
        try_dilated_conv1d_cuda(&mk(&[], &[], &[], &[], 65_536))
            .expect("seq=65536 must fall back cleanly to CPU via Ok(None)"),
        None
    );
    // Exact boundary seq=65535 must NOT fall back to Ok(None); kills `seq > 65_535 -> >=` mutant
    let err_at_cap = try_dilated_conv1d_cuda(&mk(&[], &[], &[], &[], 65_535))
        .expect_err("seq=65535 must enter validation, not CPU fallback");
    assert!(err_at_cap.contains("ext_len=0"), "{err_at_cap}");
    // ch=4, k=4, dil=2, seq=1 -> hist=6, ext_rows=7 -> ext=28, cw=16, hid=4, gv=4
    let err = try_dilated_conv1d_cuda(&mk(&[0.0; 27], &[0.0; 16], &[0.0; 4], &[0.0; 4], 1))
        .expect_err("short ext must propagate Err before CUDA init");
    assert!(err.contains("ext_len=27"), "{err}");
    let err_cw = try_dilated_conv1d_cuda(&mk(&[0.0; 28], &[0.0; 15], &[0.0; 4], &[0.0; 4], 1))
        .expect_err("short cw must propagate Err before CUDA init");
    assert!(err_cw.contains("conv_w_len=15"), "{err_cw}");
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

#[test]
#[ignore = "requires CUDA GPU"]
fn ple_conv1d_cuda_state_rejects_invalid_dims_short_ext_and_matches_cpu_ref() {
    let ctx = CudaContext::new(0).expect("CUDA GPU required for ignored GPU test");
    assert!(PleConv1dCudaState::new(
        &ctx,
        PleConv1dDims {
            ch: 0,
            k: 4,
            dil: 2
        }
    )
    .is_err());
    let stream = CudaStream::new(&ctx).expect("stream");
    let (ch, k, dil, seq) = (4096usize, 4usize, 2usize, 3usize);
    let mut state = PleConv1dCudaState::new(
        &ctx,
        PleConv1dDims {
            ch: ch as u32,
            k: k as u32,
            dil: dil as u32,
        },
    )
    .expect("new conv1d");

    let hist = (k - 1) * dil;
    let ext: Vec<f32> = (0..(hist + seq) * ch)
        .map(|i| (((i * 23 + 9) % 31) as f32 - 15.0) * 0.04)
        .collect();
    let cw: Vec<f32> = (0..ch * k)
        .map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) * 0.05)
        .collect();
    let hid: Vec<f32> = (0..seq * ch)
        .map(|i| (((i * 5 + 13) % 21) as f32 - 10.0) * 0.05)
        .collect();
    let gv: Vec<f32> = (0..seq * ch)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.03)
        .collect();

    let d_ext = GpuBuffer::from_host(&ctx, &ext).expect("d_ext");
    let d_ext_short = GpuBuffer::from_host(&ctx, &ext[..ext.len() - 1]).expect("d_ext_short");
    let d_cw = GpuBuffer::from_host(&ctx, &cw).expect("d_cw");
    let d_hid = GpuBuffer::from_host(&ctx, &hid).expect("d_hid");
    let d_gv = GpuBuffer::from_host(&ctx, &gv).expect("d_gv");
    let mut d_out = GpuBuffer::from_host(&ctx, &vec![0.0f32; seq * ch]).expect("d_out");

    let short_err = state
        .run_dilated_conv1d(
            &stream,
            &d_ext_short,
            &d_cw,
            &d_hid,
            &d_gv,
            &mut d_out,
            seq as u32,
        )
        .expect_err("short ext must fail check_ple_conv1d_lens");
    assert!(short_err.to_string().contains("ext_len="), "{short_err}");

    state
        .run_dilated_conv1d(
            &stream, &d_ext, &d_cw, &d_hid, &d_gv, &mut d_out, seq as u32,
        )
        .expect("run_dilated_conv1d");
    let mut got = vec![0.0f32; seq * ch];
    d_out.copy_to_host(&mut got).expect("copy_to_host");

    let inp = PleConv1dHostInputs {
        ext: &ext,
        conv_w: &cw,
        hid: &hid,
        gv: &gv,
        ch,
        k,
        dil,
        seq,
    };
    let got_cached = try_dilated_conv1d_cuda(&inp)
        .expect("try_dilated_conv1d_cuda Ok")
        .expect("CUDA GPU present");
    assert_eq!(got, got_cached);

    for t in 0..seq {
        for ci in 0..ch {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += cw[ci * k + j] * ext[(t + j * dil) * ch + ci];
            }
            let silu = acc / (1.0 + (-acc).exp());
            let want = hid[t * ch + ci] + gv[t * ch + ci] + silu;
            assert!(
                (got[t * ch + ci] - want).abs() < 1e-4,
                "t={t} ci={ci}: got={} want={want}",
                got[t * ch + ci]
            );
        }
    }
}
