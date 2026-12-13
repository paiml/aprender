//! Issue #8635 D4: merged `.apr` writer + `aprender-serve` logit parity.
#![cfg(all(feature = "inference", feature = "training"))]

use std::{collections::BTreeMap, fs, path::Path, process::Command};

use aprender::format::v2::{AprV2Metadata, AprV2Writer};
use entrenar::{lora::LoRALayer, Tensor};
use realizar::apr_transformer::AprTransformer;
use safetensors::tensor::{Dtype, TensorView};
use serde_json::json;
use tempfile::tempdir;

const H: usize = 16;
type M = BTreeMap<String, Vec<f32>>;

fn gen(n: usize, sd: usize, sc: f32, b: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * sd + 5) as f32 * 0.23).sin() * sc + b)
        .collect()
}

fn setup_base(path: &Path) -> M {
    let sp: [(&str, &[usize], usize, f32, f32); 12] = [
        ("model.embed_tokens", &[32, H], 3, 0.4, 0.0),
        ("0.input_layernorm", &[H], 5, 0.2, 1.0),
        ("0.self_attn.q_proj", &[H, H], 7, 0.3, 0.0),
        ("0.self_attn.k_proj", &[8, H], 11, 0.3, 0.0),
        ("0.self_attn.v_proj", &[8, H], 13, 0.3, 0.0),
        ("0.self_attn.o_proj", &[H, H], 17, 0.3, 0.0),
        ("0.post_attention_layernorm", &[H], 19, 0.2, 1.0),
        ("0.mlp.gate_proj", &[32, H], 23, 0.25, 0.0),
        ("0.mlp.up_proj", &[32, H], 29, 0.25, 0.0),
        ("0.mlp.down_proj", &[H, 32], 31, 0.25, 0.0),
        ("model.norm", &[H], 37, 0.2, 1.0),
        ("lm_head", &[32, H], 41, 0.35, 0.0),
    ];
    let mut md = AprV2Metadata::new("d4-tiny-qwen2");
    (md.architecture, md.hidden_size, md.vocab_size) = (Some("qwen2".into()), Some(H), Some(32));
    (md.num_layers, md.num_heads, md.num_kv_heads) = (Some(1), Some(4), Some(2));
    (md.intermediate_size, md.max_position_embeddings) = (Some(32), Some(64));
    (md.rope_theta, md.rms_norm_eps) = (Some(10_000.0), Some(1e-6));
    let vocab: Vec<String> = (0..32).map(|i| format!("t{i}")).collect();
    let c = &mut md.custom;
    c.insert("tokenizer.vocabulary".into(), json!(vocab));
    c.insert("tokenizer.merges".into(), json!(["t0 t1"]));
    c.insert("tokenizer.bos_token_id".into(), json!(0));
    c.insert("tokenizer.eos_token_id".into(), json!(1));
    let (mut w, mut map) = (AprV2Writer::new(md), BTreeMap::new());
    for (n, s, sd, sc, b) in sp {
        let pfx = ["", "model.layers."][usize::from(n.starts_with('0'))];
        let k = format!("{pfx}{n}.weight");
        let d = gen(s.iter().product(), sd, sc, b);
        w.add_f32_tensor(&k, s.to_vec(), &d);
        map.insert(k, d);
    }
    fs::write(path, w.write().expect("ser")).expect("write");
    map
}

fn write_peft(dir: &Path) -> Vec<Vec<f32>> {
    let p = "base_model.model.model.layers.0.self_attn";
    let cfg = r#"{"peft_type":"LORA","r":4,"lora_alpha":16.0}"#;
    let sp = [
        ("q_proj.lora_A", [4, H], 43),
        ("q_proj.lora_B", [H, 4], 47),
        ("v_proj.lora_A", [4, H], 53),
        ("v_proj.lora_B", [8, 4], 59),
    ];
    let (mut mats, mut raw) = (Vec::new(), Vec::new());
    for &(_, s, sd) in &sp {
        let m = gen(s[0] * s[1], sd, 0.7, 0.0);
        raw.push(m.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        mats.push(m);
    }
    let mut views = Vec::new();
    for (i, &(k, s, _)) in sp.iter().enumerate() {
        let tv = TensorView::new(Dtype::F32, s.into(), &raw[i]).expect("tv");
        views.push((format!("{p}.{k}.weight"), tv));
    }
    let st = dir.join("adapter_model.safetensors");
    safetensors::serialize_to_file(views, &None, &st).expect("st");
    fs::write(dir.join("adapter_config.json"), cfg).expect("cfg");
    mats
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn rms(x: &[f32], w: &[f32]) -> Vec<f32> {
    let inv = 1.0 / (dot(x, x) / x.len() as f32 + 1e-6).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
}
fn mv(x: &[f32], w: &[f32], o: usize, i: usize) -> Vec<f32> {
    (0..o).map(|r| dot(&w[r * i..(r + 1) * i], x)).collect()
}
fn add_into(dst: &mut [f32], src: &[f32]) {
    dst.iter_mut().zip(src).for_each(|(d, s)| *d += s);
}
fn lfwd(l: &LoRALayer, x: &[f32]) -> Vec<f32> {
    let t = Tensor::from_vec(x.to_vec(), false);
    l.forward(&t).data().to_vec()
}
fn max_d(a: &[f32], b: &[f32]) -> f32 {
    (0..a.len()).fold(0.0_f32, |m, k| m.max((a[k] - b[k]).abs()))
}
fn top1(x: &[f32]) -> usize {
    (0..x.len()).fold(0, |b, k| if x[k] > x[b] { k } else { b })
}
fn rope_qk(q: &mut [f32], k: &mut [f32], pos: usize) {
    for (x, heads) in [(q, 4), (k, 2)] {
        for h in 0..heads {
            for i in 0..2 {
                let (s, c) = (pos as f32 / 10_000.0_f32.powf(i as f32 * 0.5)).sin_cos();
                let (i1, i2) = (h * 4 + i, h * 4 + 2 + i);
                (x[i1], x[i2]) = (x[i1] * c - x[i2] * s, x[i1] * s + x[i2] * c);
            }
        }
    }
}
fn lora(base: &[f32], d_out: usize, a: &[f32], b: &[f32], live: bool) -> LoRALayer {
    let mut l = LoRALayer::new(Tensor::from_vec(base.to_vec(), false), d_out, H, 4, 16.0);
    if live {
        let a_s = l.lora_a_mut().data_mut().as_slice_mut().expect("a");
        a_s.copy_from_slice(a);
        let b_s = l.lora_b_mut().data_mut().as_slice_mut().expect("b");
        b_s.copy_from_slice(b);
    }
    l
}
fn ref_logits(m: &M, ad: &[Vec<f32>], toks: &[u32], live: bool) -> Vec<f32> {
    let p = |s: &str| m[&format!("model.layers.0.{s}.weight")].as_slice();
    let q_l = lora(p("self_attn.q_proj"), H, &ad[0], &ad[1], live);
    let v_l = lora(p("self_attn.v_proj"), 8, &ad[2], &ad[3], live);
    let emb = &m["model.embed_tokens.weight"];
    let (mut hid, mut qkv) = (Vec::new(), Vec::new());
    for (pos, &t) in toks.iter().enumerate() {
        let h = emb[t as usize * H..][..H].to_vec();
        let n = rms(&h, p("input_layernorm"));
        let (mut q, mut k) = (lfwd(&q_l, &n), mv(&n, p("self_attn.k_proj"), 8, H));
        rope_qk(&mut q, &mut k, pos);
        hid.push(h);
        qkv.push((q, k, lfwd(&v_l, &n)));
    }
    for i in 0..toks.len() {
        let mut attn = vec![0.0_f32; H];
        for h in 0..4 {
            let (kvh, qh) = (h / 2, &qkv[i].0[h * 4..][..4]);
            let sc: Vec<f32> = (0..=i)
                .map(|j| dot(qh, &qkv[j].1[kvh * 4..][..4]) * 0.5)
                .collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (j, w) in exps.into_iter().enumerate() {
                for d in 0..4 {
                    attn[h * 4 + d] += (w / sum) * qkv[j].2[kvh * 4 + d];
                }
            }
        }
        add_into(&mut hid[i], &mv(&attn, p("self_attn.o_proj"), H, H));
        let fi = rms(&hid[i], p("post_attention_layernorm"));
        let g = mv(&fi, p("mlp.gate_proj"), 32, H);
        let u = mv(&fi, p("mlp.up_proj"), 32, H);
        let inner: Vec<_> = (0..32)
            .map(|k| g[k] / (1.0 + (-g[k]).exp()) * u[k])
            .collect();
        add_into(&mut hid[i], &mv(&inner, p("mlp.down_proj"), H, 32));
    }
    let last = rms(hid.last().expect("h"), &m["model.norm.weight"]);
    mv(&last, &m["lm_head.weight"], 32, H)
}

#[test]
fn d4_merged_apr_served_by_aprender_serve_matches_unmerged_lora_logits() {
    let dir = tempdir().expect("tempdir");
    let dp = dir.path();
    let (bp, ap, mp) = (dp.join("b.apr"), dp.join("best"), dp.join("m.apr"));
    fs::create_dir_all(&ap).expect("mkdir best");
    let map = setup_base(&bp);
    let ad = write_peft(&ap);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_apr"));
    cmd.arg("finetune").arg(&bp).arg("--merge");
    cmd.arg("--adapter").arg(&ap).arg("-o").arg(&mp);
    assert!(cmd.status().expect("run").success(), "merge failed");
    let btx = AprTransformer::from_apr_file(&bp).expect("base");
    let mtx = AprTransformer::from_apr_file(&mp).expect("merged");
    for toks in [&[1_u32, 3, 7][..], &[2, 5, 9, 11][..], &[0, 4, 8][..]] {
        let (bl, ml) = (btx.forward(toks).expect("b"), mtx.forward(toks).expect("m"));
        let ul = ref_logits(&map, &ad, toks, true);
        let zl = ref_logits(&map, &ad, toks, false);
        assert!(max_d(&ml, &bl) > 1e-2 && max_d(&ml, &zl) > 1e-2);
        assert_eq!(top1(&ml), top1(&ul), "top-1 mismatch");
        assert!(max_d(&ml, &ul) <= 1e-5, "diverged: {}", max_d(&ml, &ul));
    }
    fs::write(&bp, b"APR2corrupted").expect("write bad");
    assert!(AprTransformer::from_apr_file(&bp).is_err());
}
