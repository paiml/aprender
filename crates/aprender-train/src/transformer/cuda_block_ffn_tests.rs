use super::parity_probe::{attention, matmul_nt, rel_l2, rms_norm, rope};
use super::*;
use trueno_gpu::kernels::{dequantize_nf4, quantize_nf4, NF4_BLOCK_SIZE};

#[test]
fn falsify_8634_nf4_ffn_lora_forward_parity() {
    let tr = crate::autograd::cuda_training::CudaTrainer::new().expect("CUDA GPU required");
    let (h, nh, nkv, inter, seq, r, sc_f) = (64, 4, 2, 128, 3, 3, 2.0f32);
    let (kvh, hd) = (nkv * (h / nh), h / nh);
    let mut cfg = TransformerConfig::qwen2_0_5b();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads, cfg.intermediate_size) =
        (h, nh, nkv, inter);
    let gen = |n: usize, off: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((((i + off) * 19 + 5) % 17) as f32 - 8.0) * s).collect()
    };
    let (w, z, nw, qknw) =
        (gen(inter * h, 2, 0.03), vec![0.0; inter * h], gen(h, 1, 0.05), gen(hd, 4, 0.05));
    let (wq, wk, wv, wo) = (&w[..h * h], &w[..kvh * h], &w[..kvh * h], &w[..h * h]);
    let (wg, wu, wd) = (gen(inter * h, 3, 0.03), gen(inter * h, 7, 0.03), gen(h * inter, 11, 0.03));
    let mut blk = CudaNf4TransformerBlock::new(
        &cfg,
        0,
        Arc::clone(tr.context()),
        &nw,
        &nw,
        wq,
        wk,
        wv,
        wo,
        &wg,
        &wu,
        &wd,
        4,
        Some((&z[..h * r], &z[..r * h])),
        Some((&z[..h * r], &z[..r * kvh])),
        sc_f,
        r,
        Some(&qknw),
        Some(&qknw),
        None,
        None,
        None,
    )
    .expect("nf4 block");
    let (x, ag, bg, au, bu, ad, bd) = (
        gen(seq * h, 9, 0.1),
        gen(h * r, 1, 0.05),
        gen(r * inter, 2, 0.05),
        gen(h * r, 3, 0.05),
        gen(r * inter, 4, 0.05),
        gen(inter * r, 5, 0.05),
        gen(r * h, 6, 0.05),
    );
    let mut sc = CudaBlockScratch::new(&cfg, 4, tr.context(), r).expect("sc");
    let (xg, mut og) = (tr.upload(&x).expect("x"), tr.zeros(seq * h).expect("o"));
    let dq = |s: &[f32]| dequantize_nf4(&quantize_nf4(s, s.len() / NF4_BLOCK_SIZE, NF4_BLOCK_SIZE));
    let (dwq, dwk, dwv, dwo, dwg, dwu, dwd) =
        (dq(wq), dq(wk), dq(wv), dq(wo), dq(&wg), dq(&wu), dq(&wd));
    let n1 = rms_norm(&x, &nw, seq, h, cfg.rms_norm_eps);
    let mut q = rms_norm(&matmul_nt(&n1, &dwq, seq, h, h), &qknw, seq * nh, hd, cfg.rms_norm_eps);
    let mut k =
        rms_norm(&matmul_nt(&n1, &dwk, seq, h, kvh), &qknw, seq * nkv, hd, cfg.rms_norm_eps);
    rope(&mut q, seq, nh, hd, cfg.rope_theta);
    rope(&mut k, seq, nkv, hd, cfg.rope_theta);
    let v = matmul_nt(&n1, &dwv, seq, h, kvh);
    let oo = matmul_nt(&attention(&q, &k, &v, seq, nh, nkv, hd), &dwo, seq, h, h);
    let res1: Vec<f32> = x.iter().zip(&oo).map(|(a, b)| a + b).collect();
    let n2 = rms_norm(&res1, &nw, seq, h, cfg.rms_norm_eps);
    let (gb, ub) = (matmul_nt(&n2, &dwg, seq, h, inter), matmul_nt(&n2, &dwu, seq, h, inter));
    let lo = |d: &mut [f32], inp: &[f32], p: Option<(&[f32], &[f32])>, id: usize, od: usize| {
        if let Some((la, lb)) = p {
            for (i, u) in d.iter_mut().enumerate() {
                for (j, col) in (0..r).flat_map(|j| (0..id).map(move |col| (j, col))) {
                    *u += sc_f * inp[(i / od) * id + col] * la[col * r + j] * lb[j * od + i % od];
                }
            }
        }
    };
    let mut run = |gl, ul, dl| -> Vec<f32> {
        blk.set_lora_ffn(gl, ul, dl).expect("set_lora_ffn");
        sc.zero_forward_buffers(tr.stream());
        blk.forward(&xg, &mut og, seq, tr.stream(), &mut sc).expect("fwd");
        tr.stream().synchronize().expect("sync");
        let (mut gate, mut up) = (gb.clone(), ub.clone());
        lo(&mut gate, &n2, gl, h, inter);
        lo(&mut up, &n2, ul, h, inter);
        let swiglu: Vec<f32> =
            gate.iter().zip(&up).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
        let mut down = matmul_nt(&swiglu, &dwd, seq, inter, h);
        lo(&mut down, &swiglu, dl, inter, h);
        let gpu = tr.download(&og).expect("dl");
        let cpu: Vec<f32> = res1.iter().zip(&down).map(|(a, b)| a + b).collect();
        assert!(rel_l2(&gpu, &cpu) < 1e-3, "rel_l2={} >= 1e-3", rel_l2(&gpu, &cpu));
        gpu
    };
    let (gp, up, dp) =
        (Some((&ag[..], &bg[..])), Some((&au[..], &bu[..])), Some((&ad[..], &bd[..])));
    let (g0, gg, gu, gd, gall) = (
        run(None, None, None),
        run(gp, None, None),
        run(None, up, None),
        run(None, None, dp),
        run(gp, up, dp),
    );
    let md = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(md(&gg, &g0) > 1e-3 && md(&gu, &g0) > 1e-3 && md(&gd, &g0) > 1e-3);
    assert!(md(&gall, &gg) > 1e-3 && md(&gall, &gu) > 1e-3 && md(&gall, &gd) > 1e-3);
    let dl_w = blk.download_lora_ffn_weights().expect("dl ffn");
    let bs = |v: &[f32]| v.iter().map(|&x| x * sc_f).collect::<Vec<f32>>();
    assert!(dl_w[0] == ag && dl_w[2] == au && dl_w[4] == ad);
    assert!(
        md(&dl_w[1], &bs(&bg)) < 1e-5
            && md(&dl_w[3], &bs(&bu)) < 1e-5
            && md(&dl_w[5], &bs(&bd)) < 1e-5
    );
}

fn cpu_d_x_with_lora(
    gy: &[f32],
    dw: &[f32],
    la: &[f32],
    lb: &[f32],
    (seq, id, od, r): (usize, usize, usize, usize),
    sc: f32,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; seq * id];
    for (i, p) in (0..seq).flat_map(|i| (0..id).map(move |p| (i, p))) {
        let base: f32 = (0..od).map(|c| gy[i * od + c] * dw[c * id + p]).sum();
        let lora: f32 = (0..r)
            .map(|j| {
                (0..od).map(|c| sc * gy[i * od + c] * lb[j * od + c]).sum::<f32>() * la[p * r + j]
            })
            .sum();
        dx[i * id + p] = base + lora;
    }
    dx
}

fn cpu_lora_grad(
    inp: &[f32],
    gy: &[f32],
    (la, lb): (&[f32], &[f32]),
    (seq, id, od, r): (usize, usize, usize, usize),
    sc: f32,
) -> (Vec<f32>, Vec<f32>) {
    let (mut ga, mut gb) = (vec![0.0f32; id * r], vec![0.0f32; r * od]);
    for (i, j) in (0..seq).flat_map(|i| (0..r).map(move |j| (i, j))) {
        let it: f32 = (0..id).map(|p| sc * inp[i * id + p] * la[p * r + j]).sum();
        let gi: f32 = (0..od).map(|c| sc * gy[i * od + c] * lb[j * od + c]).sum();
        for c in 0..od {
            gb[j * od + c] += it * gy[i * od + c];
        }
        for p in 0..id {
            ga[p * r + j] += inp[i * id + p] * gi;
        }
    }
    (ga, gb)
}

fn cpu_ffn_loss_f64(
    (n2, gb, ub, dwd, dy): (&[f32], &[f32], &[f32], &[f32], &[f32]),
    w: &[Vec<f64>; 6],
    (seq, h, inter, r): (usize, usize, usize, usize),
    sc: f32,
) -> f64 {
    let add_lo = |d: &mut [f64], la: &[f64], lb: &[f64]| {
        for (i, u) in d.iter_mut().enumerate() {
            for (j, col) in (0..r).flat_map(|j| (0..h).map(move |col| (j, col))) {
                *u += f64::from(sc)
                    * f64::from(n2[(i / inter) * h + col])
                    * la[col * r + j]
                    * lb[j * inter + i % inter];
            }
        }
    };
    let (mut gg, mut uu): (Vec<f64>, Vec<f64>) =
        (gb.iter().map(|&v| f64::from(v)).collect(), ub.iter().map(|&v| f64::from(v)).collect());
    add_lo(&mut gg, &w[0], &w[1]);
    add_lo(&mut uu, &w[2], &w[3]);
    let sw: Vec<f64> = gg.iter().zip(&uu).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
    let mut dn = vec![0.0f64; seq * h];
    for (i, c) in (0..seq).flat_map(|i| (0..h).map(move |c| (i, c))) {
        let mut acc =
            (0..inter).map(|k| sw[i * inter + k] * f64::from(dwd[c * inter + k])).sum::<f64>();
        for (j, k) in (0..r).flat_map(|j| (0..inter).map(move |k| (j, k))) {
            acc += f64::from(sc) * sw[i * inter + k] * w[4][k * r + j] * w[5][j * h + c];
        }
        dn[i * h + c] = acc;
    }
    dn.iter().zip(dy).map(|(&a, &b)| a * f64::from(b)).sum::<f64>()
}

#[allow(clippy::too_many_arguments)]
fn verify_ffn_fd(
    ctx: (&[f32], &[f32], &[f32], &[f32], &[f32]),
    loras: [&[f32]; 6],
    gpu: [&[f32]; 6],
    cpu: [&[f32]; 6],
    dims: (usize, usize, usize, usize),
    sc: f32,
) {
    let eps = 1e-5f64;
    let base: [Vec<f64>; 6] = loras.map(|v| v.iter().map(|&x| f64::from(x)).collect());
    for which in 0..6 {
        for idx in [0, 7, gpu[which].len() / 2] {
            let mut w = base.clone();
            w[which][idx] += eps;
            let lp = cpu_ffn_loss_f64(ctx, &w, dims, sc);
            w[which][idx] -= 2.0 * eps;
            let lm = cpu_ffn_loss_f64(ctx, &w, dims, sc);
            let fd = ((lp - lm) / (2.0 * eps)) as f32;
            let tol = fd.abs().max(1.0);
            assert!((cpu[which][idx] - fd).abs() <= 1e-3 * tol, "CPU/FD {which}:{idx}");
            assert!((gpu[which][idx] - fd).abs() <= 2e-2 * tol, "GPU/FD {which}:{idx}");
        }
    }
}

#[test]
fn falsify_8634_nf4_ffn_lora_backward_parity() {
    let tr = crate::autograd::cuda_training::CudaTrainer::new().expect("CUDA GPU required");
    let (h, nh, nkv, inter, seq, r, sc_f) = (64, 4, 2, 128, 3, 3, 2.0f32);
    let (kvh, hd) = (nkv * (h / nh), h / nh);
    let mut cfg = TransformerConfig::qwen2_0_5b();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads, cfg.intermediate_size) =
        (h, nh, nkv, inter);
    let gen = |n: usize, off: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((((i + off) * 19 + 5) % 17) as f32 - 8.0) * s).collect()
    };
    let (w, z, nw, qknw) =
        (gen(inter * h, 2, 0.03), vec![0.0; inter * h], gen(h, 1, 0.05), gen(hd, 4, 0.05));
    let (wq, wk, wv, wo) = (&w[..h * h], &w[..kvh * h], &w[..kvh * h], &w[..h * h]);
    let (wg, wu, wd) = (gen(inter * h, 3, 0.03), gen(inter * h, 7, 0.03), gen(h * inter, 11, 0.03));
    #[rustfmt::skip]
    let mut blk = CudaNf4TransformerBlock::new(
        &cfg, 0, Arc::clone(tr.context()), &nw, &nw, wq, wk, wv, wo, &wg, &wu, &wd,
        4, Some((&z[..h * r], &z[..r * h])), Some((&z[..h * r], &z[..r * kvh])),
        sc_f, r, Some(&qknw), Some(&qknw), None, None, None,
    )
    .expect("nf4 block");
    let (x, dy) = (gen(seq * h, 9, 0.1), gen(seq * h, 29, 0.15));
    let (ag, bg, au, bu, ad, bd) = (
        gen(h * r, 1, 0.05),
        gen(r * inter, 2, 0.05),
        gen(h * r, 3, 0.05),
        gen(r * inter, 4, 0.05),
        gen(inter * r, 5, 0.05),
        gen(r * h, 6, 0.05),
    );
    assert!(blk.set_lora_ffn(Some((&z[..1], &bg)), None, None).is_err());

    let (xg, dyg) = (tr.upload(&x).expect("x"), tr.upload(&dy).expect("dy"));
    let (mut dxg, mut og) = (tr.zeros(seq * h).expect("dx"), tr.zeros(seq * h).expect("o"));
    let mut sc = CudaBlockScratch::new(&cfg, 4, tr.context(), r).expect("sc");
    let mut ws = CudaLoraGradWorkspace::new(tr.context(), &cfg, r).expect("ws");

    sc.zero_forward_buffers(tr.stream());
    blk.backward(&xg, &dyg, &mut dxg, &mut og, seq, tr.stream(), &mut sc, &mut ws).expect("b0");
    tr.stream().synchronize().expect("s0");
    let dx0 = tr.download(&dxg).expect("dx0");

    blk.set_lora_ffn(Some((&ag, &bg)), Some((&au, &bu)), Some((&ad, &bd))).expect("set_lora_ffn");
    sc.zero_forward_buffers(tr.stream());
    blk.backward(&xg, &dyg, &mut dxg, &mut og, seq, tr.stream(), &mut sc, &mut ws).expect("b1");
    tr.stream().synchronize().expect("s1");
    let [gag, gbg, gau, gbu, gad, gbd, gpan, dx1] = [
        &ws.grad_lora_a_gate,
        &ws.grad_lora_b_gate,
        &ws.grad_lora_a_up,
        &ws.grad_lora_b_up,
        &ws.grad_lora_a_down,
        &ws.grad_lora_b_down,
        &ws.grad_post_attn_norm,
        &dxg,
    ]
    .map(|b| tr.download(b).expect("dl"));
    assert!(rel_l2(&dx1, &dx0) > 1e-2, "FFN LoRA must affect grad_input");

    let dq = |s: &[f32]| dequantize_nf4(&quantize_nf4(s, s.len() / NF4_BLOCK_SIZE, NF4_BLOCK_SIZE));
    let (dwq, dwk, dwv, dwo, dwg, dwu, dwd) =
        (dq(wq), dq(wk), dq(wv), dq(wo), dq(&wg), dq(&wu), dq(&wd));
    let n1 = rms_norm(&x, &nw, seq, h, cfg.rms_norm_eps);
    let mut q = rms_norm(&matmul_nt(&n1, &dwq, seq, h, h), &qknw, seq * nh, hd, cfg.rms_norm_eps);
    let mut k =
        rms_norm(&matmul_nt(&n1, &dwk, seq, h, kvh), &qknw, seq * nkv, hd, cfg.rms_norm_eps);
    rope(&mut q, seq, nh, hd, cfg.rope_theta);
    rope(&mut k, seq, nkv, hd, cfg.rope_theta);
    let v = matmul_nt(&n1, &dwv, seq, h, kvh);
    let oo = matmul_nt(&attention(&q, &k, &v, seq, nh, nkv, hd), &dwo, seq, h, h);
    let res1: Vec<f32> = x.iter().zip(&oo).map(|(a, b)| a + b).collect();
    let n2 = rms_norm(&res1, &nw, seq, h, cfg.rms_norm_eps);
    let (gb, ub) = (matmul_nt(&n2, &dwg, seq, h, inter), matmul_nt(&n2, &dwu, seq, h, inter));
    let (mut gate, mut up) = (gb.clone(), ub.clone());
    for (d, (la, lb)) in [(&mut gate, (&ag, &bg)), (&mut up, (&au, &bu))] {
        for (i, u) in d.iter_mut().enumerate() {
            for (j, col) in (0..r).flat_map(|j| (0..h).map(move |col| (j, col))) {
                *u +=
                    sc_f * n2[(i / inter) * h + col] * la[col * r + j] * lb[j * inter + i % inter];
            }
        }
    }
    let swiglu: Vec<f32> =
        gate.iter().zip(&up).map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u).collect();
    let d_swiglu = cpu_d_x_with_lora(&dy, &dwd, &ad, &bd, (seq, inter, h, r), sc_f);
    let (d_gate, d_up): (Vec<f32>, Vec<f32>) = gate
        .iter()
        .zip(&up)
        .zip(&d_swiglu)
        .map(|((&g, &u), &ds)| {
            let sig = 1.0 / (1.0 + (-g).exp());
            (ds * u * sig * (1.0 + g * (1.0 - sig)), ds * g * sig)
        })
        .unzip();
    let ((cag, cbg), (cau, cbu), (cad, cbd)) = (
        cpu_lora_grad(&n2, &d_gate, (&ag, &bg), (seq, h, inter, r), sc_f),
        cpu_lora_grad(&n2, &d_up, (&au, &bu), (seq, h, inter, r), sc_f),
        cpu_lora_grad(&swiglu, &dy, (&ad, &bd), (seq, inter, h, r), sc_f),
    );
    let gpu = [&gag[..], &gbg[..], &gau[..], &gbu[..], &gad[..], &gbd[..]];
    let cpu = [&cag[..], &cbg[..], &cau[..], &cbu[..], &cad[..], &cbd[..]];
    for (i, (got, want)) in gpu.iter().zip(&cpu).enumerate() {
        let l2: f64 = got.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let e = rel_l2(got, want);
        assert!(
            got.iter().all(|v| v.is_finite()) && l2 > 1e-4 && e < 1e-2,
            "tensor {i} rel_l2={e}"
        );
    }
    let dg = cpu_d_x_with_lora(&d_gate, &dwg, &ag, &bg, (seq, h, inter, r), sc_f);
    let du = cpu_d_x_with_lora(&d_up, &dwu, &au, &bu, (seq, h, inter, r), sc_f);
    let d_norm2: Vec<f32> = dg.iter().zip(&du).map(|(a, b)| a + b).collect();
    let mut c_gpan = vec![0.0f32; h];
    for i in 0..seq {
        let rms = (res1[i * h..(i + 1) * h].iter().map(|&v| v * v).sum::<f32>() / h as f32
            + cfg.rms_norm_eps)
            .sqrt();
        for p in 0..h {
            c_gpan[p] += (res1[i * h + p] / rms) * d_norm2[i * h + p];
        }
    }
    assert!(rel_l2(&gpan, &c_gpan) < 1e-2, "gpan rel_l2={}", rel_l2(&gpan, &c_gpan));
    verify_ffn_fd(
        (&n2, &gb, &ub, &dwd, &dy),
        [&ag, &bg, &au, &bu, &ad, &bd],
        gpu,
        cpu,
        (seq, h, inter, r),
        sc_f,
    );
}

#[test]
fn falsify_8634_nf4_ffn_lora_optim_clip_upload_parity() {
    let tr = crate::autograd::cuda_training::CudaTrainer::new().expect("CUDA GPU required");
    let (h, nh, nkv, inter, seq, r, sc_f) = (64, 4, 2, 128, 3, 3, 2.0f32);
    let (kvh, hd) = (nkv * (h / nh), h / nh);
    let mut cfg = TransformerConfig::qwen2_0_5b();
    (cfg.hidden_size, cfg.num_attention_heads, cfg.num_kv_heads, cfg.intermediate_size) =
        (h, nh, nkv, inter);
    let gen = |n: usize, off: usize, s: f32| -> Vec<f32> {
        (0..n).map(|i| ((((i + off) * 19 + 5) % 17) as f32 - 8.0) * s).collect()
    };
    let (w, z, nw, qknw) =
        (gen(inter * h, 2, 0.03), vec![0.0; inter * h], gen(h, 1, 0.05), gen(hd, 4, 0.05));
    let (wq, wk, wv, wo) = (&w[..h * h], &w[..kvh * h], &w[..kvh * h], &w[..h * h]);
    let (wg, wu, wd) = (gen(inter * h, 3, 0.03), gen(inter * h, 7, 0.03), gen(h * inter, 11, 0.03));
    #[rustfmt::skip]
    let mut blk = CudaNf4TransformerBlock::new(
        &cfg, 0, Arc::clone(tr.context()), &nw, &nw, wq, wk, wv, wo, &wg, &wu, &wd,
        4, Some((&z[..h * r], &z[..r * h])), Some((&z[..h * r], &z[..r * kvh])),
        sc_f, r, Some(&qknw), Some(&qknw), None, None, None,
    )
    .expect("nf4 block");

    let (ak, bk, ao, bo) =
        (gen(h * r, 10, 0.05), gen(r * kvh, 11, 0.05), gen(h * r, 12, 0.05), gen(r * h, 13, 0.05));
    let (ag, bg, au, bu, ad, bd) = (
        gen(h * r, 1, 0.05),
        gen(r * inter, 2, 0.05),
        gen(h * r, 3, 0.05),
        gen(r * inter, 4, 0.05),
        gen(inter * r, 5, 0.05),
        gen(r * h, 6, 0.05),
    );
    blk.set_lora_ko(Some((&ak, &bk)), Some((&ao, &bo))).expect("set_lora_ko");
    blk.set_lora_ffn(Some((&ag, &bg)), Some((&au, &bu)), Some((&ad, &bd))).expect("set_lora_ffn");

    let mut sc = CudaBlockScratch::new(&cfg, 4, tr.context(), r).expect("sc");
    let mut ws = CudaLoraGradWorkspace::new(tr.context(), &cfg, r).expect("ws");
    let mut opt = blk.init_lora_optimizer_state().expect("init_lora_optimizer_state");
    let l2 = |v: &[f32]| v.iter().map(|&u| f64::from(u) * f64::from(u)).sum::<f64>().sqrt();

    // 1. clip_gradients must include FFN/K/O LoRA gradients (not only Q/V).
    let mut ag_grad = vec![0.0f32; ws.grad_lora_a_gate.len()];
    ag_grad[..100].fill(10.0); // L2 norm = 100.0
    ws.grad_lora_a_gate.copy_from_host(&ag_grad).expect("copy gate grad");
    for buf in [
        &mut ws.grad_lora_a_q,
        &mut ws.grad_lora_b_q,
        &mut ws.grad_lora_a_v,
        &mut ws.grad_lora_b_v,
        &mut ws.grad_lora_a_k,
        &mut ws.grad_lora_b_k,
        &mut ws.grad_lora_a_o,
        &mut ws.grad_lora_b_o,
        &mut ws.grad_lora_b_gate,
        &mut ws.grad_lora_a_up,
        &mut ws.grad_lora_b_up,
        &mut ws.grad_lora_a_down,
        &mut ws.grad_lora_b_down,
    ] {
        buf.copy_from_host(&z[..buf.len()]).expect("zero other grad");
    }
    ws.clip_gradients(1.0, tr.stream());
    tr.stream().synchronize().expect("sync clip");
    let gate_norm = l2(&tr.download(&ws.grad_lora_a_gate).expect("dl gate grad"));
    assert!((gate_norm - 1.0).abs() < 0.02, "FFN gate grad unclipped: norm={gate_norm}");

    // 2. Multi-step FFN + K/O AdamW optimizer steps must update weights and lower loss.
    let x = gen(seq * h, 9, 0.1);
    let target = gen(seq * h, 21, 0.15);
    let xg = tr.upload(&x).expect("x");
    let (mut dxg, mut og) = (tr.zeros(seq * h).expect("dx"), tr.zeros(seq * h).expect("o"));
    let init_ko = blk.download_lora_ko_weights().expect("init ko");
    let init_ffn = blk.download_lora_ffn_weights().expect("init ffn");
    let mut losses = Vec::new();
    for step in 1..=5u32 {
        sc.zero_forward_buffers(tr.stream());
        blk.forward(&xg, &mut og, seq, tr.stream(), &mut sc).expect("fwd");
        tr.stream().synchronize().expect("sync fwd");
        let out = tr.download(&og).expect("dl out");
        let dy: Vec<f32> = out.iter().zip(&target).map(|(o, t)| o - t).collect();
        let loss: f64 = dy.iter().map(|&d| 0.5 * f64::from(d) * f64::from(d)).sum();
        losses.push(loss);
        let dyg = tr.upload(&dy).expect("dy");
        sc.zero_forward_buffers(tr.stream());
        blk.backward(&xg, &dyg, &mut dxg, &mut og, seq, tr.stream(), &mut sc, &mut ws)
            .expect("bwd");
        ws.clip_gradients(1.0, tr.stream());
        blk.lora_optimizer_step(&mut opt, step, 5e-2, 0.9, 0.999, 1e-8, 0.0, tr.stream(), &ws)
            .expect("optim");
    }
    tr.stream().synchronize().expect("sync optim");
    let after_ko = blk.download_lora_ko_weights().expect("after ko");
    let after_ffn = blk.download_lora_ffn_weights().expect("after ffn");
    for (i, (a, b)) in [
        (&init_ko.0, &after_ko.0),
        (&init_ko.1, &after_ko.1),
        (&init_ko.2, &after_ko.2),
        (&init_ko.3, &after_ko.3),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(rel_l2(a, b) > 1e-3, "K/O LoRA tensor {i} stayed unchanged");
    }
    for (i, (a, b)) in init_ffn.iter().zip(&after_ffn).enumerate() {
        assert!(rel_l2(a, b) > 1e-3, "FFN LoRA tensor {i} stayed unchanged");
    }
    assert!(
        losses[4] < losses[0] * 0.5,
        "MSE loss did not drop enough across 5 FFN/KO LoRA steps: {losses:?}"
    );

    // 3. Scaled-B upload/download checkpoint round-trip parity (scale=2.0).
    let (up_ko, up_ffn) = (
        (gen(h * r, 31, 0.04), gen(r * kvh, 32, 0.04), gen(h * r, 33, 0.04), gen(r * h, 34, 0.04)),
        [
            gen(h * r, 41, 0.04),
            gen(r * inter, 42, 0.04),
            gen(h * r, 43, 0.04),
            gen(r * inter, 44, 0.04),
            gen(inter * r, 45, 0.04),
            gen(r * h, 46, 0.04),
        ],
    );
    blk.upload_lora_ko_weights([&up_ko.0, &up_ko.1, &up_ko.2, &up_ko.3]).expect("upload ko");
    blk.upload_lora_ffn_weights([
        &up_ffn[0], &up_ffn[1], &up_ffn[2], &up_ffn[3], &up_ffn[4], &up_ffn[5],
    ])
    .expect("upload ffn");
    let dl_ko = blk.download_lora_ko_weights().expect("dl ko");
    let dl_ffn = blk.download_lora_ffn_weights().expect("dl ffn");
    let md = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(
        dl_ko.0 == up_ko.0
            && md(&dl_ko.1, &up_ko.1) < 1e-5
            && dl_ko.2 == up_ko.2
            && md(&dl_ko.3, &up_ko.3) < 1e-5
    );
    for (i, (got, want)) in dl_ffn.iter().zip(&up_ffn).enumerate() {
        assert!(md(got, want) < 1e-5, "ffn roundtrip {i} max_diff={}", md(got, want));
    }

    // 4. Fused GPU gradient clip + zero_lora_gradients cover FFN/K/O buffers.
    ws.zero_lora_gradients(tr.stream());
    tr.stream().synchronize().expect("sync zero");
    assert!(l2(&tr.download(&ws.grad_lora_a_gate).expect("dl z")) == 0.0);
    ws.grad_lora_a_gate.copy_from_host(&ag_grad).expect("copy gate grad");
    let fused =
        crate::finetune::fused_lora_clip::init_lora_fused_clip(&ws, tr.context()).expect("fused");
    crate::finetune::fused_lora_clip::clip_lora_gradients_fused(&mut ws, 1.0, &fused, tr.stream());
    tr.stream().synchronize().expect("sync fused");
    let fused_norm = l2(&tr.download(&ws.grad_lora_a_gate).expect("dl fused"));
    assert!((fused_norm - 1.0).abs() < 0.02, "fused FFN gate grad norm={fused_norm}");
}
