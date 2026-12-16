//! G9 S10 (#8892): unit tests for CUDA matmul honesty counters, non-tautological launch
//! expectation gates, and QSA Q/gate splitting without silent truncation.

use entrenar::autograd::{
    cuda_matmul_calls_count, is_cuda_matmul_disabled, reset_cuda_matmul_calls,
};

#[test]
fn cuda_matmul_counter_resets_cleanly_and_reports_disabled_without_cuda_feature() {
    reset_cuda_matmul_calls();
    assert_eq!(cuda_matmul_calls_count(), 0);
    #[cfg(not(all(feature = "realizar", feature = "cuda")))]
    assert!(
        is_cuda_matmul_disabled(),
        "without realizar+cuda features, is_cuda_matmul_disabled must return true"
    );
    #[cfg(all(feature = "realizar", feature = "cuda"))]
    let _ = is_cuda_matmul_disabled();
}

#[cfg(feature = "realizar")]
#[test]
fn receipt_gate_rejects_observed_launch_count_below_independent_expected_count() {
    use entrenar::transformer::qwen4_receipt::{
        evaluate_receipt_gates, DeviceVsCpuMetrics, Qwen4BlockReceipt,
    };
    use std::collections::BTreeMap;
    let mut observed = BTreeMap::new();
    observed.insert("gemm".to_string(), 2);
    let mut expected = BTreeMap::new();
    expected.insert("gemm".to_string(), 45);
    let r = Qwen4BlockReceipt {
        git_sha: "abc1234".into(),
        host: "gx10".into(),
        arch: "aarch64".into(),
        device: "cuda".into(),
        g9_acceptance: false,
        layers: vec![0],
        seq: 4,
        cuda_matmul_calls: 2,
        cpu_matmul_calls: 0,
        cuda_matmul_disabled: false,
        jit_compiles_after_prewarm: 0,
        launch_total: 2,
        launches_by_kernel: observed,
        launches_expected: expected,
        bitwise_identical_to_cpu: false,
        loss: 0.06,
        grad_norm_total: 0.42,
        nonzero_grad_params: 12,
        device_vs_cpu: DeviceVsCpuMetrics { fwd_max_abs: 0.0, grad_cos_min: 1.0 },
    };
    assert_eq!(evaluate_receipt_gates(&r), Err((3, "launches_by_kernel != launches_expected")));
}

#[cfg(feature = "realizar")]
#[test]
fn split_q_and_gate_uses_per_head_interleave_and_refuses_bad_shape() {
    use entrenar::transformer::qwen4_real_qsa_load::split_q_and_gate;

    // 2 heads, head_dim=1, hidden=2 -> head_elems = 2, ungated = 4, gated = 8
    let (wq, gate) = split_q_and_gate(vec![1.0, 2.0, 3.0, 4.0], 2, 1, 2, "blk.3.attn_q.weight")
        .expect("ungated");
    assert_eq!(wq.data().as_slice().expect("slice"), &[1.0, 2.0, 3.0, 4.0]);
    assert!(gate.is_none());

    // Per-head interleaved: [head0_Q(10,11), head0_gate(20,21), head1_Q(30,31), head1_gate(40,41)]
    let packed = vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0];
    let (wq2, gate2) = split_q_and_gate(packed, 2, 1, 2, "blk.3.attn_q.weight").expect("gated");
    assert_eq!(
        wq2.data().as_slice().expect("slice"),
        &[10.0, 11.0, 30.0, 31.0],
        "Q must take first half of each head chunk (per-head interleaved)"
    );
    let g = gate2.expect("q_gate must be preserved");
    assert_eq!(
        g.data().as_slice().expect("slice"),
        &[20.0, 21.0, 40.0, 41.0],
        "q_gate must take second half of each head chunk (per-head interleaved)"
    );

    // Wrong length refused by name
    let err =
        split_q_and_gate(vec![0.0; 7], 2, 1, 2, "blk.3.attn_q.weight").expect_err("bad shape");
    assert!(err.to_string().contains("blk.3.attn_q.weight"), "got: {err}");
}

#[cfg(feature = "realizar")]
#[test]
fn qsa_forward_train_with_gate_changes_output_and_backprops_nonzero_gate_grad() {
    use entrenar::autograd::{backward, Tensor};
    use entrenar::transformer::qwen4_moe::Qwen4FrozenMoe;
    use entrenar::transformer::qwen4_real_load::QuantTensor;
    use entrenar::transformer::qwen4_real_qsa_block::Qwen4RealQsaBlock;

    let dv =
        |n: usize, s: f32| -> Vec<f32> { (0..n).map(|k| s * ((k % 7) as f32 - 3.0)).collect() };
    let dt = |n: usize, s: f32| Tensor::from_vec(dv(n, s), true);
    let dq = |name: &str, dims: Vec<u64>, s: f32| QuantTensor {
        name: name.into(),
        qtype: 0,
        bytes: dv(dims.iter().product::<u64>() as usize, s)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        dims,
    };
    let (h, inter, ne, seq) = (8, 8, 4, 2);
    let moe = Qwen4FrozenMoe {
        hidden: h,
        expert_inter: inter,
        shared_inter: inter,
        num_experts: ne,
        top_k: 2,
        router: dq("r", vec![ne as u64, h as u64], 0.05),
        gate_exps: dq("g", vec![ne as u64, inter as u64, h as u64], 0.05),
        up_exps: dq("u", vec![ne as u64, inter as u64, h as u64], 0.05),
        down_exps: dq("d", vec![ne as u64, h as u64, inter as u64], 0.05),
        shexp_gate: dt(inter * h, 0.05),
        shexp_up: dt(inter * h, 0.05),
        shexp_down: dt(h * inter, 0.05),
        ffn_gate_inp_shexp: dt(h, 0.05),
    };
    let blk = Qwen4RealQsaBlock {
        hidden: h,
        num_heads: 2,
        num_kv_heads: 2,
        head_dim: 4,
        value_dim: 4,
        rotary_dim: 4,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        attn_norm: dt(h, 0.1),
        w_q: dt(8 * h, 0.05),
        w_k: dt(8 * h, 0.05),
        w_v: dt(8 * h, 0.05),
        w_o: dt(h * 8, 0.05),
        ffn_norm: dt(h, 0.1),
        moe,
    };
    let x = dt(seq * h, 0.2);
    let q_gate = dt(8 * h, 0.1);
    let y_ungated = blk.forward_train(&x, seq, &[0, 1]).expect("ungated");
    let mut y_gated = blk.forward_train_with_gate(&x, seq, &[0, 1], Some(&q_gate)).expect("gated");
    assert_ne!(
        y_ungated.data().as_slice().expect("s"),
        y_gated.data().as_slice().expect("s"),
        "gated QSA must differ from ungated QSA"
    );
    let grad_out = ndarray::Array1::from_vec(vec![1.0_f32; y_gated.len()]);
    backward(&mut y_gated, Some(grad_out));
    let gate_grad = q_gate.grad().expect("q_gate must receive gradient");
    let norm_sq: f32 = gate_grad.iter().map(|v| v * v).sum();
    assert!(norm_sq > 0.0, "q_gate gradient must be nonzero, got {norm_sq}");

    // Per-head Q/K RMSNorm must alter output, backprop nonzero grads, and refuse bad lengths.
    let q_norm = Tensor::from_vec(vec![1.5, 0.5, 2.0, 0.25], true);
    let k_norm = Tensor::from_vec(vec![0.75, 1.25, 0.5, 1.75], true);
    let q_gate2 = dt(8 * h, 0.1);
    let mut y_full = blk
        .forward_train_full(&x, seq, &[0, 1], Some(&q_gate2), Some(&q_norm), Some(&k_norm))
        .expect("full qsa");
    assert_ne!(
        y_full.data().as_slice().expect("s"),
        y_gated.data().as_slice().expect("s"),
        "per-head Q/K RMSNorm must affect QSA output"
    );
    let grad_out2 = ndarray::Array1::from_vec(vec![1.0_f32; y_full.len()]);
    backward(&mut y_full, Some(grad_out2));
    let qn_sq: f32 = q_norm.grad().expect("q_norm grad").iter().map(|v| v * v).sum();
    let kn_sq: f32 = k_norm.grad().expect("k_norm grad").iter().map(|v| v * v).sum();
    assert!(qn_sq > 0.0 && qn_sq.is_finite(), "q_norm grad must be finite nonzero: {qn_sq}");
    assert!(kn_sq > 0.0 && kn_sq.is_finite(), "k_norm grad must be finite nonzero: {kn_sq}");

    let bad_norm = Tensor::from_vec(vec![1.0; 3], true);
    assert!(blk.forward_train_full(&x, seq, &[0, 1], None, Some(&bad_norm), None).is_err());
    assert!(blk.forward_train_full(&x, seq, &[0, 1], None, None, Some(&bad_norm)).is_err());
}

#[cfg(feature = "realizar")]
#[test]
fn read_dequant_f32_decodes_q8_0_and_refuses_missing_and_unsupported_dtype() {
    use aprender::format::gguf::{export_tensors_to_gguf, GgmlType, GgufTensor, GgufValue};
    use entrenar::transformer::qwen4_real_load::read_dequant_f32;
    use realizar::gguf::qwen4_split_reader::Qwen4SplitReader;
    use std::fs::File;

    let mut q8_bytes = vec![0x00u8, 0x38]; // f16 scale = 0.5
    let mut expect = Vec::with_capacity(32);
    for i in 0..32i32 {
        let q = (i - 16) as i8;
        q8_bytes.push(q as u8);
        expect.push(f32::from(q) * 0.5);
    }
    let tensors = vec![
        GgufTensor {
            name: "blk.3.q8_good.weight".to_string(),
            shape: vec![32],
            dtype: GgmlType::Q8_0,
            data: q8_bytes,
        },
        GgufTensor {
            name: "blk.3.f16_bad.weight".to_string(),
            shape: vec![4],
            dtype: GgmlType::F16,
            data: vec![0u8; 8],
        },
    ];
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("s-00001.gguf");
    let meta = vec![
        ("split.no".to_string(), GgufValue::Uint32(0)),
        ("split.count".to_string(), GgufValue::Uint32(1)),
        ("split.tensors.count".to_string(), GgufValue::Uint32(tensors.len() as u32)),
    ];
    let mut file = File::create(&path).expect("create");
    export_tensors_to_gguf(&mut file, &tensors, &meta).expect("export");
    let reader = Qwen4SplitReader::open(&[path]).expect("open");

    let got = read_dequant_f32(&reader, "blk.3.q8_good.weight").expect("q8_0 dequant");
    assert_eq!(got, expect);

    let err_missing = read_dequant_f32(&reader, "blk.3.missing.weight").expect_err("missing");
    assert!(err_missing.to_string().contains("blk.3.missing.weight"), "got: {err_missing}");

    let err_dtype = read_dequant_f32(&reader, "blk.3.f16_bad.weight").expect_err("bad dtype");
    assert!(err_dtype.to_string().contains("blk.3.f16_bad.weight"), "got: {err_dtype}");
}
