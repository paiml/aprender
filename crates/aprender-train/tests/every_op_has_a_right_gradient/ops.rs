//! Rows: the autograd operations, the norms and the embeddings.

use super::*;

pub(super) fn rows(rows: &mut Vec<Row>) {
    let d = data;
    rows.extend([
        // ---- autograd::ops
        row(
            "add",
            &["autograd/ops/basic.rs::add"],
            vec![("a", d(6, 1.0)), ("b", d(6, 2.0))],
            |t| add(&t[0], &t[1]),
        ),
        row(
            "mul",
            &["autograd/ops/basic.rs::mul"],
            vec![("a", d(6, 1.0)), ("b", d(6, 2.0))],
            |t| mul(&t[0], &t[1]),
        ),
        row("scale", &["autograd/ops/basic.rs::scale"], vec![("a", d(6, 1.0))], |t| {
            scale(&t[0], -1.7)
        }),
        row(
            "add_scaled",
            &["autograd/ops/basic.rs::add_scaled"],
            vec![("a", d(6, 1.0)), ("b", d(6, 2.0))],
            |t| add_scaled(&t[0], &t[1], 0.4),
        ),
        row("sum", &["autograd/ops/basic.rs::sum"], vec![("a", d(6, 1.0))], |t| sum(&t[0])),
        row("relu", &["autograd/ops/activations.rs::relu"], vec![("a", d(6, 1.0))], |t| {
            relu(&t[0])
        }),
        row("gelu", &["autograd/ops/activations.rs::gelu"], vec![("a", d(6, 1.0))], |t| {
            gelu(&t[0])
        }),
        row("swish", &["autograd/ops/activations.rs::swish"], vec![("a", d(6, 1.0))], |t| {
            swish(&t[0])
        }),
        row("softmax", &["autograd/ops/activations.rs::softmax"], vec![("a", d(6, 1.0))], |t| {
            softmax(&t[0])
        }),
        row(
            "transpose_tracked",
            &["autograd/ops/matmul.rs::transpose_tracked"],
            vec![("a", d(6, 1.0))],
            |t| transpose_tracked(&t[0], 2, 3),
        ),
        row(
            "matmul",
            &["autograd/ops/matmul.rs::matmul"],
            vec![("a", d(6, 1.0)), ("b", d(12, 2.0))],
            |t| matmul(&t[0], &t[1], 2, 3, 4),
        ),
        row(
            "matmul_nt",
            &["autograd/ops/matmul.rs::matmul_nt"],
            vec![("a", d(6, 1.0)), ("b", d(12, 2.0))],
            |t| matmul_nt(&t[0], &t[1], 2, 3, 4),
        ),
        row(
            "attention",
            &["autograd/ops/attention.rs::attention"],
            vec![("q", d(6, 1.0)), ("k", d(6, 2.0)), ("v", d(9, 3.0))],
            |t| attention(&t[0], &t[1], &t[2], 3, 2, 3, 3),
        ),
        row(
            "attention_causal",
            &["autograd/ops/attention.rs::attention_causal"],
            vec![("q", d(6, 1.0)), ("k", d(6, 2.0)), ("v", d(9, 3.0))],
            |t| attention_causal(&t[0], &t[1], &t[2], 3, 2, 3, 3),
        ),
        row(
            "layer_norm",
            &["autograd/ops/normalize.rs::layer_norm"],
            vec![("x", d(8, 1.0)), ("gamma", d(8, 2.0)), ("beta", d(8, 3.0))],
            |t| layer_norm(&t[0], &t[1], &t[2], 1e-5),
        ),
        row("checkpoint", &["autograd/checkpoint.rs::checkpoint"], vec![("x", d(6, 1.0))], |t| {
            checkpoint(|x| swish(x), &t[0])
        }),
        row(
            "checkpoint_if",
            &["autograd/checkpoint.rs::checkpoint_if"],
            vec![("x", d(6, 1.0))],
            |t| checkpoint_if(|x| swish(x), &t[0], true),
        ),
    ]);

    // ---- transformer norms and embeddings
    rows.push(row(
        "RMSNorm::forward",
        &["transformer/norm.rs::RMSNorm::forward"],
        vec![("x", d(4, 1.0)), ("weight", d(4, 2.0))],
        |t| {
            let mut m = Transformer::new(&cfg(false, 0.0, ModelArchitecture::Decoder));
            m.norm.weight = t[1].clone();
            m.norm.forward(&t[0])
        },
    ));
    rows.push(row(
        "RMSNorm::forward_batched",
        &["transformer/norm.rs::RMSNorm::forward_batched"],
        vec![("x", d(8, 1.0)), ("weight", d(4, 2.0))],
        |t| {
            let mut m = Transformer::new(&cfg(false, 0.0, ModelArchitecture::Decoder));
            m.norm.weight = t[1].clone();
            m.norm.forward_batched(&t[0], 2, 4)
        },
    ));
    rows.push(row(
        "LayerNorm::forward_batched",
        &["transformer/norm.rs::LayerNorm::forward_batched"],
        vec![("x", d(8, 1.0)), ("weight", d(4, 2.0)), ("bias", d(4, 3.0))],
        |t| {
            let mut n = LayerNorm::new(4, 1e-5);
            n.weight = t[1].clone();
            n.bias = t[2].clone();
            n.forward_batched(&t[0], 2, 4)
        },
    ));
    rows.push(row(
        "Embedding::forward",
        &["transformer/embedding.rs::Embedding::forward"],
        vec![("weight", d(20, 1.0))],
        |t| {
            let mut m = Transformer::new(&cfg(false, 0.0, ModelArchitecture::Decoder));
            m.embed_tokens.weight = t[0].clone();
            m.embed_tokens.forward(&[1, 3, 1])
        },
    ));
    rows.push(row(
        "LearnedPositionEmbedding::forward",
        &["transformer/embedding.rs::LearnedPositionEmbedding::forward"],
        vec![("weight", d(16, 1.0))],
        |t| {
            let mut p = LearnedPositionEmbedding::new(4, 4);
            p.weight = t[0].clone();
            p.forward(3)
        },
    ));
}
