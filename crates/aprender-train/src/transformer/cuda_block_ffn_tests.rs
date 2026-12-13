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
