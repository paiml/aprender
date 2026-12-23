//! Rows: feed forward, blocks and whole models.

use super::*;

pub(super) fn rows(rows: &mut Vec<Row>) {
    let d = data;
    // ---- feed forward, blocks, models
    let ffn_in = || {
        vec![
            ("w_gate", d(24, 1.0)),
            ("w_up", d(24, 2.0)),
            ("w_down", d(24, 3.0)),
            ("x", d(12, 4.0)),
        ]
    };
    let ffn = |t: &[Tensor]| {
        let mut m = Transformer::new(&cfg(false, 0.0, ModelArchitecture::Decoder));
        let f = &mut m.layers[0].ffn;
        f.w_gate = t[0].clone();
        f.w_up = t[1].clone();
        f.w_down = t[2].clone();
        m
    };
    rows.push(row(
        "FeedForward::forward",
        &["transformer/feedforward.rs::FeedForward::forward"],
        ffn_in(),
        move |t| ffn(t).layers[0].ffn.forward(&t[3], 3),
    ));
    let mut inp = ffn_in();
    inp.extend([("a", d(8, 5.0)), ("b", d(12, 6.0))]);
    rows.push(row(
        "FeedForward::forward_with_lora_adapters",
        &["transformer/feedforward.rs::FeedForward::forward_with_lora_adapters"],
        inp,
        move |t| {
            let l = lora((&t[4], &t[5]), 6, 4);
            ffn(t).layers[0].ffn.forward_with_lora_adapters(&t[3], 3, [Some(&l), None, None])
        },
    ));
    rows.push(row(
        "EncoderFeedForward::forward",
        &["transformer/feedforward.rs::EncoderFeedForward::forward"],
        vec![
            ("w_up", d(24, 1.0)),
            ("b_up", d(6, 2.0)),
            ("w_down", d(24, 3.0)),
            ("b_down", d(4, 4.0)),
            ("x", d(12, 5.0)),
        ],
        |t| {
            let mut f = EncoderFeedForward::new(&cfg(false, 0.0, ModelArchitecture::Encoder));
            f.w_up = t[0].clone();
            f.b_up = t[1].clone();
            f.w_down = t[2].clone();
            f.b_down = t[3].clone();
            f.forward(&t[4], 3)
        },
    ));
    rows.push(row(
        "TransformerBlock::forward",
        &["transformer/block.rs::TransformerBlock::forward"],
        vec![
            ("x", d(12, 5.0)),
            ("input_norm", d(4, 1.0)),
            ("post_norm", d(4, 2.0)),
            ("w_q", d(16, 3.0)),
            ("w_gate", d(24, 4.0)),
        ],
        |t| {
            let mut m = Transformer::new(&cfg(false, 100.0, ModelArchitecture::Decoder));
            let b = &mut m.layers[0];
            b.input_norm.weight = t[1].clone();
            b.post_attn_norm.weight = t[2].clone();
            b.self_attn.w_q = t[3].clone();
            b.ffn.w_gate = t[4].clone();
            for w in [
                &mut b.self_attn.w_k,
                &mut b.self_attn.w_v,
                &mut b.self_attn.w_o,
                &mut b.ffn.w_up,
                &mut b.ffn.w_down,
            ] {
                *w = Tensor::from_vec(data(w.len(), 0.4), false);
            }
            b.forward(&t[0], 3)
        },
    ));
    rows.push(row(
        "EncoderBlock::forward",
        &["transformer/encoder_block.rs::EncoderBlock::forward"],
        vec![("x", d(12, 5.0)), ("w_q", d(16, 3.0)), ("w_up", d(24, 4.0))],
        |t| {
            let c = cfg(false, 0.0, ModelArchitecture::Encoder);
            let mut b = EncoderBlock::new(&c, 0);
            for (w, s) in [
                (&mut b.self_attn.w_k, 1.1),
                (&mut b.self_attn.w_v, 1.2),
                (&mut b.self_attn.w_o, 1.3),
                (&mut b.ffn.w_down, 1.4),
            ] {
                *w = Tensor::from_vec(data(w.len(), s), false);
            }
            b.self_attn.w_q = t[1].clone();
            b.ffn.w_up = t[2].clone();
            b.forward(&t[0], 3)
        },
    ));

    for (name, covers, which) in [
        (
            "Transformer::forward",
            &["transformer/model.rs::Transformer::forward"] as &'static [&str],
            0,
        ),
        ("Transformer::forward_hidden", &["transformer/model.rs::Transformer::forward_hidden"], 1),
        ("Transformer::forward_last", &["transformer/model.rs::Transformer::forward_last"], 2),
        ("Transformer::forward(use_bias)", &["transformer/model.rs::Transformer::forward"], 3),
    ] {
        let c = cfg(which == 3, 100.0, ModelArchitecture::Decoder);
        let base = Transformer::new(&c);
        let names: Vec<String> = base.named_parameters().iter().map(|(n, _)| n.clone()).collect();
        let inputs: Vec<(String, Vec<f32>)> = base
            .named_parameters()
            .iter()
            .enumerate()
            .map(|(i, (n, p))| (n.clone(), data(p.len(), 0.9 * i as f32 + 0.2)))
            .collect();
        let f: Op = Box::new(move |t| {
            let mut m = Transformer::new(&c);
            for (n, v) in names.iter().zip(t) {
                assert!(m.set_named_parameter(n, v.clone()), "{n}");
            }
            let ids = [1, 3, 1];
            match which {
                1 => m.forward_hidden(&ids),
                2 => m.forward_last(&ids),
                _ => m.forward(&ids),
            }
        });
        rows.push(Row { name: name.into(), covers, inputs, f });
    }
    for (name, covers, head) in [
        (
            "Transformer::forward_hidden_with_lora",
            &["transformer/model.rs::Transformer::forward_hidden_with_lora"] as &'static [&str],
            false,
        ),
        (
            "Transformer::forward_with_lora",
            &["transformer/model.rs::Transformer::forward_with_lora"],
            true,
        ),
    ] {
        rows.push(row(
            name,
            covers,
            vec![("a_q", d(8, 1.0)), ("b_q", d(8, 2.0)), ("a_v", d(8, 3.0)), ("b_v", d(4, 4.0))],
            move |t| {
                let mut m = Transformer::new(&cfg(false, 100.0, ModelArchitecture::Decoder));
                let names: Vec<(String, usize)> =
                    m.named_parameters().iter().map(|(n, p)| (n.clone(), p.len())).collect();
                for (i, (n, len)) in names.iter().enumerate() {
                    m.set_named_parameter(
                        n,
                        Tensor::from_vec(data(*len, 0.9 * i as f32 + 0.2), false),
                    );
                }
                let l = [lora((&t[0], &t[1]), Q_DIM, 4), lora((&t[2], &t[3]), KV_DIM, 4)];
                if head {
                    m.forward_with_lora(&[1, 3, 1], &l)
                } else {
                    m.forward_hidden_with_lora(&[1, 3, 1], &l)
                }
            },
        ));
    }
    let enc_in = || {
        vec![
            ("embed_tokens", d(20, 1.0)),
            ("position", d(32, 2.0)),
            ("emb_norm.weight", d(4, 3.0)),
            ("layers.0.w_q", d(16, 4.0)),
            ("layers.0.w_up", d(24, 5.0)),
            ("layers.0.ffn_norm.weight", d(4, 6.0)),
        ]
    };
    fn encoder(t: &[Tensor]) -> EncoderModel {
        let mut m = EncoderModel::new(&cfg(false, 0.0, ModelArchitecture::Encoder));
        m.token_type_embeddings = None;
        m.embed_tokens.weight = t[0].clone();
        m.position_embeddings.weight = t[1].clone();
        m.embeddings_layernorm.weight = t[2].clone();
        let b = &mut m.layers[0];
        for (w, s) in [
            (&mut b.self_attn.w_k, 1.1),
            (&mut b.self_attn.w_v, 1.2),
            (&mut b.self_attn.w_o, 1.3),
            (&mut b.ffn.w_down, 1.4),
        ] {
            *w = Tensor::from_vec(data(w.len(), s), false);
        }
        b.self_attn.w_q = t[3].clone();
        b.ffn.w_up = t[4].clone();
        b.ffn_layernorm.weight = t[5].clone();
        m
    }
    rows.push(row(
        "EncoderModel::forward",
        &["transformer/encoder.rs::EncoderModel::forward"],
        enc_in(),
        |t| encoder(t).forward(&[1, 3, 1]),
    ));
    rows.push(row(
        "EncoderModel::cls_embedding",
        &["transformer/encoder.rs::EncoderModel::cls_embedding"],
        enc_in(),
        |t| encoder(t).cls_embedding(&[1, 3, 1]),
    ));
    rows.push(row(
        "PleLayer::forward",
        &["transformer/ple.rs::PleLayer::forward"],
        vec![("hidden", d(12, 1.0)), ("key_proj", d(16, 2.0)), ("value_proj", d(8, 3.0))],
        |t| {
            // h=2, c=2, embed=4, seq=3
            let table = FrozenNgramTable::new(data(12, 7.0), 6, 2, 2).expect("table");
            let mut p = PleLayer::new(table, 2, 2).expect("ple");
            p.key_proj = t[1].clone();
            p.value_proj = t[2].clone();
            p.forward(&t[0], &[0, 1, 2, 3, 4, 5], 3).expect("fwd")
        },
    ));
}
