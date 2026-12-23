//! `Qwen4FrozenMoe`: the gradient of the input includes the routed experts and the
//! router, against a central difference (for F32, BF16, Q8_0, and Q4_K weights).

use super::qwen4_moe::Qwen4FrozenMoe;
use super::qwen4_real_load::QuantTensor;
use crate::autograd::{add_scaled, backward};
use crate::Tensor;
use ndarray::Array1;
use realizar::qwen4_parity::{route_top_k, TieBreakOrder};
use std::collections::BTreeSet;

const H: usize = 4;
const INNER: usize = 3;
const EXPERTS: usize = 4;
const SEQ: usize = 3;
const EPS: f32 = 1e-3;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const BF16: u32 = 30;

fn pseudo(n: usize, seed: f32, amplitude: f32) -> Vec<f32> {
    (0..n).map(|i| (i as f32 * 0.91 + seed).sin() * amplitude).collect()
}

fn quant(name: &str, dims: &[usize], vals: &[f32]) -> QuantTensor {
    let bytes = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dims = dims.iter().map(|&d| d as u64).collect();
    QuantTensor { name: name.into(), qtype: 0, dims, bytes }
}

fn quant_bf16(name: &str, dims: &[usize], vals: &[f32]) -> QuantTensor {
    let bytes = vals
        .iter()
        .flat_map(|v| {
            let b = v.to_bits().to_le_bytes();
            [b[2], b[3]]
        })
        .collect();
    let dims = dims.iter().map(|&d| d as u64).collect();
    QuantTensor { name: name.into(), qtype: BF16, dims, bytes }
}

fn moe() -> Qwen4FrozenMoe {
    let n = EXPERTS * INNER * H;
    let shared = |seed| Tensor::from_vec(pseudo(2 * H, seed, 0.3), true);
    Qwen4FrozenMoe {
        hidden: H,
        expert_inter: INNER,
        shared_inter: 2,
        num_experts: EXPERTS,
        top_k: 2,
        router: quant("router", &[EXPERTS, H], &pseudo(EXPERTS * H, 0.4, 1.0)),
        gate_exps: quant("gate_exps", &[EXPERTS, INNER, H], &pseudo(n, 1.0, 1.0)),
        up_exps: quant("up_exps", &[EXPERTS, INNER, H], &pseudo(n, 2.0, 1.0)),
        down_exps: quant("down_exps", &[EXPERTS, H, INNER], &pseudo(n, 3.0, 1.5)),
        shexp_gate: shared(4.0),
        shexp_up: shared(5.0),
        shexp_down: shared(6.0),
        ffn_gate_inp_shexp: Tensor::from_vec(pseudo(H, 7.0, 0.3), true),
    }
}

fn input() -> Vec<f32> {
    pseudo(SEQ * H, 8.0, 1.0)
}

fn weights() -> Vec<f32> {
    pseudo(SEQ * H, 9.0, 1.0)
}

fn loss_with(moe: &Qwen4FrozenMoe, x: Vec<f32>, w: &[f32]) -> f32 {
    let y = moe.forward(&Tensor::from_vec(x, false)).expect("forward");
    y.data().iter().zip(w).map(|(a, b)| a * b).sum()
}

fn loss(moe: &Qwen4FrozenMoe, x: Vec<f32>) -> f32 {
    loss_with(moe, x, &weights())
}

fn assert_matches_indices(
    label: &str,
    analytic: &[f32],
    indices: &[usize],
    base_x: &[f32],
    scale: f32,
    w: &[f32],
    moe: &Qwen4FrozenMoe,
) {
    let numeric: Vec<f32> = indices
        .iter()
        .map(|&i| {
            let at = |d: f32| {
                let mut moved: Vec<f32> = base_x.iter().map(|v| scale * v).collect();
                moved[i] += scale * d;
                loss_with(moe, moved, w)
            };
            (at(EPS) - at(-EPS)) / (2.0 * EPS)
        })
        .collect();
    let largest = numeric.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(largest > 1e-2, "{label}: the check is empty, central difference {largest}");
    for (&i, &n) in indices.iter().zip(&numeric) {
        let a = analytic[i];
        assert!(a.is_finite(), "{label}[{i}]: non-finite analytic {a}");
        assert!((a - n).abs() <= 1e-2 * largest, "{label}[{i}]: analytic {a}, central {n}");
    }
}

fn assert_matches(analytic: &[f32], scale: f32, moe: &Qwen4FrozenMoe) {
    let idx: Vec<usize> = (0..SEQ * H).collect();
    assert_matches_indices("x", analytic, &idx, &input(), scale, &weights(), moe);
}

fn routed_expert_set(moe: &Qwen4FrozenMoe, x: &[f32]) -> BTreeSet<usize> {
    let router = moe.router.qmat().expect("router");
    let mut seen = BTreeSet::new();
    for tok in x.chunks_exact(moe.hidden) {
        let logits = router.matvec(tok).expect("logits");
        let top = route_top_k(&logits, moe.top_k, true, TieBreakOrder::LowestIndex).expect("route");
        for (id, _) in top {
            seen.insert(id);
        }
    }
    seen
}

#[test]
fn the_input_gradient_includes_the_experts_and_the_router() {
    let moe = moe();
    let x = Tensor::from_vec(input(), true);
    let mut y = moe.forward(&x).expect("forward");
    backward(&mut y, Some(Array1::from(weights())));
    assert_matches(&x.grad().expect("x grad").to_vec(), 1.0, &moe);
}

#[test]
fn a_computed_input_passes_the_gradient_on() {
    let moe = moe();
    let leaf = Tensor::from_vec(input(), true);
    let mut y = moe.forward(&add_scaled(&leaf, &leaf, 1.0)).expect("forward");
    backward(&mut y, Some(Array1::from(weights())));
    assert_matches(&leaf.grad().expect("leaf grad").to_vec(), 2.0, &moe);
}

#[test]
fn shared_expert_parameters_and_multiple_routed_experts_match_central_differences() {
    let mut moe = moe();
    let x_data = input();
    assert_eq!(routed_expert_set(&moe, &x_data).len(), EXPERTS, "all 4 experts should be routed");

    let x = Tensor::from_vec(x_data.clone(), true);
    let mut y = moe.forward(&x).expect("forward");
    backward(&mut y, Some(Array1::from(weights())));

    let names = ["shexp_gate", "shexp_up", "shexp_down", "ffn_gate_inp_shexp"];
    for (p, name) in names.iter().enumerate() {
        let analytic = moe.trainable_mut()[p].grad().expect("param grad").to_vec();
        let numeric: Vec<f32> = (0..analytic.len())
            .map(|i| {
                let old = moe.trainable_mut()[p].data()[i];
                moe.trainable_mut()[p].data_mut()[i] = old + EPS;
                let hi = loss(&moe, x_data.clone());
                moe.trainable_mut()[p].data_mut()[i] = old - EPS;
                let lo = loss(&moe, x_data.clone());
                moe.trainable_mut()[p].data_mut()[i] = old;
                (hi - lo) / (2.0 * EPS)
            })
            .collect();
        let largest = numeric.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(largest > 1e-3, "{name}: check is empty, central difference {largest}");
        for (i, (&a, &n)) in analytic.iter().zip(&numeric).enumerate() {
            assert!((a - n).abs() <= 1e-2 * largest, "{name}[{i}]: analytic {a}, central {n}");
        }
    }
}

#[test]
fn quantized_bf16_experts_and_router_match_central_differences() {
    let n = EXPERTS * INNER * H;
    let shared = |seed| Tensor::from_vec(pseudo(2 * H, seed, 0.3), true);
    let moe = Qwen4FrozenMoe {
        hidden: H,
        expert_inter: INNER,
        shared_inter: 2,
        num_experts: EXPERTS,
        top_k: 2,
        router: quant_bf16("router", &[EXPERTS, H], &pseudo(EXPERTS * H, 0.4, 1.0)),
        gate_exps: quant_bf16("gate_exps", &[EXPERTS, INNER, H], &pseudo(n, 1.0, 1.0)),
        up_exps: quant_bf16("up_exps", &[EXPERTS, INNER, H], &pseudo(n, 2.0, 1.0)),
        down_exps: quant_bf16("down_exps", &[EXPERTS, H, INNER], &pseudo(n, 3.0, 1.5)),
        shexp_gate: shared(4.0),
        shexp_up: shared(5.0),
        shexp_down: shared(6.0),
        ffn_gate_inp_shexp: Tensor::from_vec(pseudo(H, 7.0, 0.3), true),
    };
    assert_eq!(routed_expert_set(&moe, &input()).len(), EXPERTS);
    let x = Tensor::from_vec(input(), true);
    let mut y = moe.forward(&x).expect("bf16 forward");
    backward(&mut y, Some(Array1::from(weights())));
    assert_matches(&x.grad().expect("bf16 x grad").to_vec(), 1.0, &moe);
}

fn q8_0_tensor(name: &str, dims: &[usize], seed: usize, scales: &[[u8; 2]]) -> QuantTensor {
    let elems: usize = dims.iter().product();
    let mut bytes = Vec::with_capacity((elems / 32) * 34);
    for b in 0..elems / 32 {
        bytes.extend(scales[(b + b / 32) % scales.len()]);
        for i in 0..32 {
            let q = ((b * 5 + i * 7 + seed) % 23) as i8 - 11;
            bytes.push(q as u8);
        }
    }
    QuantTensor {
        name: name.into(),
        qtype: Q8_0,
        dims: dims.iter().map(|&d| d as u64).collect(),
        bytes,
    }
}

/// Q8_0 router `[4, 32]` that routes `x[0] = +1` to `{0, 1}` and `x[0] = -1` to `{2, 3}`
/// with a margin > 2.0 so +/-EPS never flips top-k.
fn q8_0_router() -> QuantTensor {
    let lead: [i8; 4] = [32, 24, -32, -24];
    let mut bytes = Vec::with_capacity(4 * 34);
    for (r, &l) in lead.iter().enumerate() {
        bytes.extend([0x00, 0x2C]); // f16 1/16 = 0.0625 -> lead weights +/-2.0, +/-1.5
        bytes.push(l as u8);
        for i in 1..32 {
            let q = ((r * 7 + i * 3) % 5) as i8 - 2;
            bytes.push(q as u8);
        }
    }
    QuantTensor { name: "router".into(), qtype: Q8_0, dims: vec![4, 32], bytes }
}

fn two_token_input(h: usize) -> Vec<f32> {
    let mut x = pseudo(2 * h, 8.0, 0.3);
    x[0] = 1.0;
    x[h] = -1.0;
    x
}

#[test]
fn quantized_q8_0_experts_and_router_match_central_differences() {
    const QH: usize = 32;
    let shared = |seed| Tensor::from_vec(pseudo(2 * QH, seed, 0.05), true);
    let moe = Qwen4FrozenMoe {
        hidden: QH,
        expert_inter: QH,
        shared_inter: 2,
        num_experts: 4,
        top_k: 2,
        router: q8_0_router(),
        // f16 scales: 0x2800 = 1/32, 0x2400 = 1/64, 0x2C00 = 1/16
        gate_exps: q8_0_tensor("gate_exps", &[4, QH, QH], 1, &[[0x00, 0x28], [0x00, 0x24]]),
        up_exps: q8_0_tensor("up_exps", &[4, QH, QH], 7, &[[0x00, 0x28], [0x00, 0x24]]),
        down_exps: q8_0_tensor("down_exps", &[4, QH, QH], 13, &[[0x00, 0x2C], [0x00, 0x28]]),
        shexp_gate: shared(4.0),
        shexp_up: shared(5.0),
        shexp_down: shared(6.0),
        ffn_gate_inp_shexp: Tensor::from_vec(pseudo(QH, 7.0, 0.05), true),
    };
    let x_data = two_token_input(QH);
    let w = pseudo(2 * QH, 9.0, 1.0);
    assert_eq!(routed_expert_set(&moe, &x_data).len(), 4, "all 4 Q8_0 experts must be routed");

    let x = Tensor::from_vec(x_data.clone(), true);
    let mut y = moe.forward(&x).expect("q8_0 forward");
    backward(&mut y, Some(Array1::from(w.clone())));
    let idx: Vec<usize> = (0..2 * QH).collect();
    let gx = x.grad().expect("q8_0 x grad").to_vec();
    assert_matches_indices("q8_0 x", &gx, &idx, &x_data, 1.0, &w, &moe);

    let leaf = Tensor::from_vec(x_data.clone(), true);
    let mut y = moe.forward(&add_scaled(&leaf, &leaf, 1.0)).expect("q8_0 computed forward");
    backward(&mut y, Some(Array1::from(w.clone())));
    let gl = leaf.grad().expect("q8_0 leaf grad").to_vec();
    assert_matches_indices("q8_0 leaf", &gl, &idx, &x_data, 2.0, &w, &moe);
}

fn q4_k_tensor(
    name: &str,
    dims: &[usize],
    seed: usize,
    d_bits: [u8; 2],
    m_bits: [u8; 2],
) -> QuantTensor {
    let elems: usize = dims.iter().product();
    let mut bytes = Vec::with_capacity((elems / 256) * 144);
    for b in 0..elems / 256 {
        let e = b / 256;
        let s = seed + b;
        let scales: [u8; 8] = std::array::from_fn(|k| (16 + ((s + e * 7 + k * 9 + 1) % 31)) as u8);
        let mins: [u8; 8] =
            std::array::from_fn(|k| (16 + ((s * 3 + e * 11 + k * 11 + 2) % 31)) as u8);
        bytes.extend(d_bits);
        bytes.extend(m_bits);
        for six in [&scales, &mins] {
            bytes.extend((0..4).map(|k| six[k] | ((six[k + 4] >> 4) << 6)));
        }
        bytes.extend((4..8).map(|k| (scales[k] & 15) | ((mins[k] & 15) << 4)));
        let q: [u8; 256] = std::array::from_fn(|i| ((s + e * 3 + i * 5 + i / 32) % 16) as u8);
        for g in q.chunks(64) {
            bytes.extend((0..32).map(|i| g[i] | (g[i + 32] << 4)));
        }
    }
    QuantTensor {
        name: name.into(),
        qtype: Q4_K,
        dims: dims.iter().map(|&d| d as u64).collect(),
        bytes,
    }
}

#[test]
fn quantized_q4_k_experts_match_central_differences() {
    const KH: usize = 256;
    let mut router_vals = pseudo(4 * KH, 0.4, 0.01);
    for (r, v) in [2.0f32, 1.5, -2.0, -1.5].into_iter().enumerate() {
        router_vals[r * KH] = v;
    }
    let shared = |seed| Tensor::from_vec(pseudo(2 * KH, seed, 0.02), true);
    let moe = Qwen4FrozenMoe {
        hidden: KH,
        expert_inter: KH,
        shared_inter: 2,
        num_experts: 4,
        top_k: 2,
        router: quant("router", &[4, KH], &router_vals),
        // d = 2^-12 (0x0C00), dmin = 2^-9 (0x1800); down uses 4x larger scales for O(1) grad.
        gate_exps: q4_k_tensor("gate_exps", &[4, KH, KH], 1, [0x00, 0x0C], [0x00, 0x18]),
        up_exps: q4_k_tensor("up_exps", &[4, KH, KH], 17, [0x00, 0x0C], [0x00, 0x18]),
        down_exps: q4_k_tensor("down_exps", &[4, KH, KH], 31, [0x00, 0x14], [0x00, 0x20]),
        shexp_gate: shared(4.0),
        shexp_up: shared(5.0),
        shexp_down: shared(6.0),
        ffn_gate_inp_shexp: Tensor::from_vec(pseudo(KH, 7.0, 0.02), true),
    };
    let x_data = two_token_input(KH);
    let w = pseudo(2 * KH, 9.0, 1.0);
    assert_eq!(routed_expert_set(&moe, &x_data).len(), 4, "all 4 Q4_K experts must be routed");

    let x = Tensor::from_vec(x_data.clone(), true);
    let mut y = moe.forward(&x).expect("q4_k forward");
    backward(&mut y, Some(Array1::from(w.clone())));
    // Sample 12 coordinates per token across all 8 Q4_K sub-blocks, including indices 0 and 256.
    let idx: Vec<usize> = (0..12).flat_map(|k| [k * 23, KH + k * 23]).collect();
    assert_matches_indices(
        "q4_k x",
        &x.grad().expect("q4_k x grad").to_vec(),
        &idx,
        &x_data,
        1.0,
        &w,
        &moe,
    );
}
