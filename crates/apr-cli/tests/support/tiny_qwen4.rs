//! A tiny `qwen4exp` GGUF with made-up weights (#8079): 2 layers, the same bytes every time.
//! The one writer for the runner unit tests and for the tests that run the `apr` binary.

/// What a test may change in the file.
pub struct TinyQwen4<'a> {
    pub vocab: &'a [&'a str],
    pub eos_id: Option<u32>,
    /// Name the byte-level BPE, so that real text encodes; the vocabulary is [`byte_vocab`].
    pub byte_bpe: bool,
    pub chat_template: Option<&'a str>,
}

/// Five marks (ids 0 to 4), then the 256 bytes as GPT-2 spells them: one token per byte.
pub fn byte_vocab() -> Vec<String> {
    let marks = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ];
    let mut vocab: Vec<String> = marks.iter().map(|s| (*s).to_string()).collect();
    let mut moved = 0u32;
    for byte in 0u32..256 {
        let kept = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        let code = if kept {
            byte
        } else {
            moved += 1;
            255 + moved
        };
        vocab.extend(char::from_u32(code).map(String::from));
    }
    vocab
}

/// Name, dimensions as GGUF writes them, and the bytes of one tensor.
pub type Tensor = (String, Vec<u64>, Vec<u8>);

/// What every tiny file holds, whatever its marks: the tensors and the u32 metadata.
/// A test that splits the file in shards writes these itself.
pub fn parts(vocab: usize) -> (Vec<Tensor>, Vec<(&'static str, u32)>) {
    fn f32_bytes(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<u8> {
        (0..len)
            .flat_map(|i| {
                ((((i * 11 + seed * 5 + 1) % 13) as f32 - 6.0) * scale + bias).to_le_bytes()
            })
            .collect()
    }

    let (h, hc, lr) = (8usize, 2usize, 4usize);
    let (nh, nkv, hd, idh, inh) = (2usize, 1usize, 4usize, 4usize, 2usize);
    let (nk, nv, dk, dv, ck) = (1usize, 2usize, 4usize, 4usize, 3usize);
    let (n_exp, ff) = (2usize, 4usize);
    let ch = hc * h;
    let gdn_qkv = 2 * nk * dk + nv * dv;
    let gdn_qkvz = gdn_qkv + nv * dv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut add = |name: &str, row_major: &[usize], seed: usize, scale: f32, bias: f32| {
        let count: usize = row_major.iter().product();
        let ggml_dims: Vec<u64> = row_major.iter().rev().map(|&d| d as u64).collect();
        tensors.push((
            name.to_string(),
            ggml_dims,
            f32_bytes(count, seed, scale, bias),
        ));
    };

    add("token_embd.weight", &[vocab, h], 1, 0.05, 0.0);
    add("output_hc_norm.weight", &[ch], 2, 0.01, 1.0);
    add("output_hc_down.weight", &[lr, ch], 3, 0.05, 0.0);
    add("output_hc_up.weight", &[ch, lr], 4, 0.05, 0.0);
    add("output.weight", &[vocab, h], 5, 0.05, 0.0);

    for il in 0..2usize {
        let base = (il + 1) * 100;
        for kind in ["hc_attn", "hc_ffn"] {
            add(
                &format!("blk.{il}.{kind}_norm.weight"),
                &[ch],
                base + 1,
                0.01,
                1.0,
            );
            add(
                &format!("blk.{il}.{kind}_down_inject.weight"),
                &[lr + hc, ch],
                base + 2,
                0.04,
                0.0,
            );
            add(
                &format!("blk.{il}.{kind}_up.weight"),
                &[ch, lr],
                base + 3,
                0.04,
                0.0,
            );
        }
        if il == 0 {
            add(
                "blk.0.attn_qkv_gate.weight",
                &[gdn_qkvz, h],
                base + 10,
                0.04,
                0.0,
            );
            add(
                "blk.0.ssm_beta_alpha.weight",
                &[2 * nv, h],
                base + 11,
                0.04,
                0.0,
            );
            add("blk.0.ssm_dt.bias", &[nv], base + 12, 0.01, 0.1);
            add("blk.0.ssm_a", &[nv], base + 13, 0.01, -0.5);
            add(
                "blk.0.ssm_conv1d.weight",
                &[gdn_qkv, ck],
                base + 14,
                0.04,
                0.0,
            );
            add("blk.0.ssm_norm.weight", &[dv], base + 15, 0.01, 1.0);
            add("blk.0.ssm_out.weight", &[h, nv * dv], base + 16, 0.04, 0.0);
        } else {
            add(
                "blk.1.attn_q.weight",
                &[2 * nh * hd, h],
                base + 20,
                0.04,
                0.0,
            );
            add("blk.1.attn_k.weight", &[nkv * hd, h], base + 21, 0.04, 0.0);
            add("blk.1.attn_v.weight", &[nkv * hd, h], base + 22, 0.04, 0.0);
            add(
                "blk.1.attn_output.weight",
                &[h, nh * hd],
                base + 23,
                0.04,
                0.0,
            );
            add(
                "blk.1.indexer.q_proj.weight",
                &[inh * idh, h],
                base + 24,
                0.04,
                0.0,
            );
            add(
                "blk.1.indexer.k_proj.weight",
                &[idh, h],
                base + 25,
                0.04,
                0.0,
            );
            add("blk.1.attn_q_norm.weight", &[hd], base + 26, 0.01, 1.0);
            add("blk.1.attn_k_norm.weight", &[hd], base + 27, 0.01, 1.0);
            add("blk.1.indexer.q_norm.weight", &[idh], base + 28, 0.01, 1.0);
            add("blk.1.indexer.k_norm.weight", &[idh], base + 29, 0.01, 1.0);
        }
        add(
            &format!("blk.{il}.ffn_gate_inp.weight"),
            &[n_exp, h],
            base + 30,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            &[n_exp, ff, h],
            base + 31,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_exps.weight"),
            &[n_exp, ff, h],
            base + 32,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_exps.weight"),
            &[n_exp, h, ff],
            base + 33,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            &[ff, h],
            base + 34,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_up_shexp.weight"),
            &[ff, h],
            base + 35,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_down_shexp.weight"),
            &[h, ff],
            base + 36,
            0.04,
            0.0,
        );
        add(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[1, h],
            base + 37,
            0.04,
            0.0,
        );
    }

    let u32_kvs: &[(&str, u32)] = &[
        ("qwen4exp.block_count", 2),
        ("qwen4exp.embedding_length", h as u32),
        ("qwen4exp.attention.head_count", nh as u32),
        ("qwen4exp.attention.head_count_kv", nkv as u32),
        ("qwen4exp.attention.key_length", hd as u32),
        ("qwen4exp.attention.value_length", hd as u32),
        ("qwen4exp.rope.dimension_count", 4),
        ("qwen4exp.expert_count", n_exp as u32),
        ("qwen4exp.expert_used_count", 1),
        ("qwen4exp.expert_feed_forward_length", ff as u32),
        ("qwen4exp.expert_shared_feed_forward_length", ff as u32),
        ("qwen4exp.ssm.conv_kernel", ck as u32),
        ("qwen4exp.ssm.inner_size", (nv * dv) as u32),
        ("qwen4exp.ssm.state_size", dk as u32),
        ("qwen4exp.ssm.time_step_rank", nv as u32),
        ("qwen4exp.ssm.group_count", nk as u32),
        ("qwen4exp.hyper_connection.count", hc as u32),
        ("qwen4exp.hyper_connection.low_rank", lr as u32),
        ("qwen4exp.attention.indexer.head_count", inh as u32),
        ("qwen4exp.attention.indexer.key_length", idh as u32),
        ("qwen4exp.attention.indexer.top_k", 4),
        ("qwen4exp.full_attention_interval", 2),
    ];
    (tensors, u32_kvs.to_vec())
}

impl TinyQwen4<'_> {
    pub fn bytes(&self) -> Vec<u8> {
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend((s.len() as u64).to_le_bytes());
            buf.extend(s.as_bytes());
        }
        fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
            push_str(buf, k);
            buf.extend(8u32.to_le_bytes());
            push_str(buf, v);
        }
        fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
            push_str(buf, k);
            buf.extend(4u32.to_le_bytes());
            buf.extend(v.to_le_bytes());
        }
        fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
            push_str(buf, k);
            buf.extend(6u32.to_le_bytes());
            buf.extend(v.to_le_bytes());
        }
        fn push_kv_u32_arr(buf: &mut Vec<u8>, k: &str, vals: &[u32]) {
            push_str(buf, k);
            buf.extend(9u32.to_le_bytes());
            buf.extend(4u32.to_le_bytes());
            buf.extend((vals.len() as u64).to_le_bytes());
            for &v in vals {
                buf.extend(v.to_le_bytes());
            }
        }
        fn push_kv_str_arr(buf: &mut Vec<u8>, k: &str, vals: &[&str]) {
            push_str(buf, k);
            buf.extend(9u32.to_le_bytes()); // ARRAY
            buf.extend(8u32.to_le_bytes()); // STRING
            buf.extend((vals.len() as u64).to_le_bytes());
            for s in vals {
                push_str(buf, s);
            }
        }

        let (tensors, u32_kvs) = parts(self.vocab.len());
        // Metadata entries: the eight every file has, then what this one asks for.
        let kv_count = 8
            + u32_kvs.len()
            + usize::from(self.eos_id.is_some())
            + usize::from(self.chat_template.is_some())
            + 4 * usize::from(self.byte_bpe);

        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((kv_count as u64).to_le_bytes());
        push_kv_str(&mut b, "general.architecture", "qwen4exp");
        push_kv_u32(&mut b, "split.no", 0);
        push_kv_u32(&mut b, "split.count", 1);
        push_kv_u32(&mut b, "split.tensors.count", tensors.len() as u32);
        push_kv_f32(&mut b, "qwen4exp.rope.freq_base", 1_000_000.0);
        push_kv_f32(&mut b, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        push_kv_u32_arr(&mut b, "qwen4exp.attention.compress_ratios", &[0, 2]);
        push_kv_str_arr(&mut b, "tokenizer.ggml.tokens", self.vocab);
        if self.byte_bpe {
            push_kv_str(&mut b, "tokenizer.ggml.model", "gpt2");
            push_kv_str(&mut b, "tokenizer.ggml.pre", "qwen35");
            push_kv_str_arr(&mut b, "tokenizer.ggml.merges", &["Q Q"]);
            // Token types: the three control marks, the two think marks, then normal bytes.
            push_str(&mut b, "tokenizer.ggml.token_type");
            b.extend(9u32.to_le_bytes()); // ARRAY
            b.extend(5u32.to_le_bytes()); // INT32
            b.extend((self.vocab.len() as u64).to_le_bytes());
            for tok in self.vocab {
                let kind: i32 = match *tok {
                    "<|endoftext|>" | "<|im_start|>" | "<|im_end|>" => 3,
                    "<think>" | "</think>" | "<pad0>" | "<pad2>" => 4,
                    _ => 1,
                };
                b.extend(kind.to_le_bytes());
            }
        }
        if let Some(e) = self.eos_id {
            push_kv_u32(&mut b, "tokenizer.ggml.eos_token_id", e);
        }
        if let Some(t) = self.chat_template {
            push_kv_str(&mut b, "tokenizer.chat_template", t);
        }
        for &(k, v) in &u32_kvs {
            push_kv_u32(&mut b, k, v);
        }
        let (mut off, mut offs) = (0usize, Vec::with_capacity(tensors.len()));
        for (name, dims, data) in &tensors {
            off = off.div_ceil(32) * 32;
            offs.push(off);
            push_str(&mut b, name);
            b.extend((dims.len() as u32).to_le_bytes());
            for &d in dims {
                b.extend(d.to_le_bytes());
            }
            b.extend(0u32.to_le_bytes()); // GGUF_TYPE_F32
            b.extend((off as u64).to_le_bytes());
            off += data.len();
        }
        let data_start = b.len().div_ceil(32) * 32;
        for ((_, _, data), o) in tensors.iter().zip(offs) {
            b.resize(data_start + o, 0);
            b.extend(data);
        }
        b
    }
}

/// How an answer of a byte-level model file can end.
pub enum Ends {
    /// The published template's short prompt is answered "Z" and then `<|endoftext|>`, an end
    /// mark that is not the file's declared end token (`<|im_end|>`): three strings no prompt
    /// uses are traded.
    AtZ,
    /// The file has no end mark and declares none, so only the budget ends an answer.
    Never,
}

/// Write a byte-level model file, `q4.gguf`, in `dir`.
pub fn write_model(
    dir: &std::path::Path,
    chat_template: Option<&str>,
    ends: Ends,
) -> std::path::PathBuf {
    let mut vocab = byte_vocab();
    match ends {
        Ends::AtZ => {
            vocab.swap(0, 95);
            vocab.swap(95, 11);
        }
        Ends::Never => {
            vocab[0] = "<pad0>".to_string();
            vocab[2] = "<pad2>".to_string();
        }
    }
    let vocab: Vec<&str> = vocab.iter().map(String::as_str).collect();
    let file = TinyQwen4 {
        vocab: &vocab,
        eos_id: matches!(ends, Ends::AtZ).then_some(2),
        byte_bpe: true,
        chat_template,
    };
    let path = dir.join("q4.gguf");
    std::fs::write(&path, file.bytes()).expect("write the model");
    path
}

/// One token per mark and one per other byte: what such a file makes of a golden rendering.
pub fn tokens_of(golden: &str) -> usize {
    let mut rest = golden.to_string();
    let mut marks = 0;
    for mark in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
        marks += rest.matches(mark).count();
        rest = rest.replace(mark, "");
    }
    marks + rest.len()
}
