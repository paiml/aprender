impl OwnedQuantizedModel {
    /// Forward pass with per-operation BrickProfiler instrumentation
    ///
    /// Identical to `forward()` but wraps each operation with
    /// `profiler.start()`/`profiler.stop()` using BrickId-aligned names.
    /// Zero overhead on production path (use `forward()` instead).
    ///
    /// Returns (logits, ProfileReport) with real per-operation timing.
    pub fn forward_profiled(
        &self,
        token_ids: &[u32],
        profiler: &mut BrickProfiler,
    ) -> Result<Vec<f32>> {
        let hidden_dim = self.config.hidden_dim;
        let _ = self.config.intermediate_dim;

        // 1. Token embedding
        profiler.start("Embedding");
        let mut hidden = self.embed(token_ids);
        self.add_position_embeddings(&mut hidden, token_ids.len());
        profiler.stop("Embedding");

        // 2. Transformer layers with per-operation instrumentation
        let seq_len = token_ids.len();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            profiler.set_current_layer(layer_idx);

            let attn_output = self.profiled_attention(&hidden, layer, seq_len, profiler)?;
            Self::add_residual(&mut hidden, &attn_output, profiler);

            let ffn_output = self.profiled_ffn(&hidden, layer, profiler)?;
            Self::add_residual(&mut hidden, &ffn_output, profiler);
        }

        // 3. Final layer norm
        profiler.start("RmsNorm");
        let normed = self.profiled_norm(
            &hidden,
            &self.output_norm_weight,
            self.output_norm_bias.as_deref(),
        );
        profiler.stop("RmsNorm");

        // 4. LM head projection (only last token)
        profiler.start("LmHead");
        let last_hidden_start = (seq_len - 1) * hidden_dim;
        let last_hidden = &normed[last_hidden_start..last_hidden_start + hidden_dim];
        let mut logits = self.fused_matmul(last_hidden, &self.lm_head_weight)?;
        if let Some(ref bias) = self.lm_head_bias {
            ops::add_bias(&mut logits, bias);
        }
        profiler.stop("LmHead");

        Ok(logits)
    }

    fn add_residual(hidden: &mut [f32], delta: &[f32], profiler: &mut BrickProfiler) {
        profiler.start("ResidualAdd");
        for i in 0..hidden.len() {
            hidden[i] += delta[i];
        }
        profiler.stop("ResidualAdd");
    }

    fn profiled_norm(&self, x: &[f32], weight: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        if self.config.constraints.uses_rmsnorm() {
            ops::rms_norm(x, weight, self.config.eps)
        } else {
            ops::layer_norm(x, weight, bias, self.config.eps)
        }
    }

    fn profiled_matmul(
        &self,
        name: &str,
        input: &[f32],
        weight: &crate::gguf::OwnedQuantizedTensor,
        bias: Option<&[f32]>,
        profiler: &mut BrickProfiler,
    ) -> Result<Vec<f32>> {
        profiler.start(name);
        let mut out = self.fused_matmul(input, weight)?;
        if let Some(b) = bias {
            ops::add_bias(&mut out, b);
        }
        profiler.stop(name);
        Ok(out)
    }

    // GH-278: Add learned position embeddings for absolute encoding (GPT-2, BERT, whisper)
    fn add_position_embeddings(&self, hidden: &mut [f32], seq_len: usize) {
        if !self.config.constraints.uses_absolute_positions() {
            return;
        }
        let Some(ref pos_emb) = self.position_embedding else {
            return;
        };
        let hidden_dim = self.config.hidden_dim;
        for s in 0..seq_len {
            let pos_start = s * hidden_dim;
            let pos_end = pos_start + hidden_dim;
            if pos_end > pos_emb.len() {
                continue;
            }
            for i in 0..hidden_dim {
                hidden[pos_start + i] += pos_emb[pos_start + i];
            }
        }
    }

    fn profiled_attention(
        &self,
        hidden: &[f32],
        layer: &crate::gguf::OwnedQuantizedLayer,
        seq_len: usize,
        profiler: &mut BrickProfiler,
    ) -> Result<Vec<f32>> {
        // 2a. Attention norm
        profiler.start("RmsNorm");
        let normed = self.profiled_norm(
            hidden,
            &layer.attn_norm_weight,
            layer.attn_norm_bias.as_deref(),
        );
        profiler.stop("RmsNorm");

        // 2b. QKV projection
        profiler.start("QkvProjection");
        let qkv_dim = layer.qkv_weight.out_dim();
        let q_dim = layer.qkv_weight.q_dim_for_config(
            self.config.num_heads,
            self.config.num_kv_heads,
            self.config.hidden_dim,
            self.config.head_dim(),
        );
        let k_dim = layer.qkv_weight.k_dim_for_config(
            self.config.num_heads,
            self.config.num_kv_heads,
            self.config.hidden_dim,
            self.config.head_dim(),
        );
        let v_dim = layer.qkv_weight.v_dim_for_config(
            self.config.num_heads,
            self.config.num_kv_heads,
            self.config.hidden_dim,
            self.config.head_dim(),
        );
        let mut qkv = self.qkv_matmul(&normed, &layer.qkv_weight)?;
        if let Some(ref bias) = layer.qkv_bias {
            ops::add_bias(&mut qkv, bias);
        }
        profiler.stop("QkvProjection");

        // 2c. RoPE
        profiler.start("RopeEmbedding");
        let mut q_all = Vec::with_capacity(seq_len * q_dim);
        let mut k_all = Vec::with_capacity(seq_len * k_dim);
        let mut v_all = Vec::with_capacity(seq_len * v_dim);

        for s in 0..seq_len {
            let qkv_start = s * qkv_dim;
            let mut q = qkv[qkv_start..qkv_start + q_dim].to_vec();
            let mut k = qkv[qkv_start + q_dim..qkv_start + q_dim + k_dim].to_vec();
            let v = &qkv[qkv_start + q_dim + k_dim..qkv_start + q_dim + k_dim + v_dim];

            // GH-278: Skip RoPE for models with learned position embeddings (GPT-2)
            if self.config.constraints.uses_rope() {
                self.apply_rope(&mut q, s, self.config.num_heads);
                self.apply_rope(&mut k, s, self.config.num_kv_heads);
            }

            q_all.extend_from_slice(&q);
            k_all.extend_from_slice(&k);
            v_all.extend_from_slice(v);
        }
        profiler.stop("RopeEmbedding");

        // 2d. Attention score + softmax + output
        profiler.start("AttentionScore");
        let attn_out = self.causal_attention(&q_all, &k_all, &v_all, seq_len);
        profiler.stop("AttentionScore");

        // 2e. Output projection
        self.profiled_matmul(
            "OutputProjection",
            &attn_out,
            &layer.attn_output_weight,
            layer.attn_output_bias.as_deref(),
            profiler,
        )
    }

    fn profiled_ffn(
        &self,
        hidden: &[f32],
        layer: &crate::gguf::OwnedQuantizedLayer,
        profiler: &mut BrickProfiler,
    ) -> Result<Vec<f32>> {
        // 2f. FFN norm
        profiler.start("RmsNorm");
        let ffn_input = if let Some(ref ffn_norm) = layer.ffn_norm_weight {
            self.profiled_norm(hidden, ffn_norm, layer.ffn_norm_bias.as_deref())
        } else {
            hidden.to_vec()
        };
        profiler.stop("RmsNorm");

        // 2g. FFN (contract-driven activation selection, GH-278)
        let ffn_activated = match (
            self.config.constraints.has_gate_ffn(),
            &layer.ffn_gate_weight,
        ) {
            (true, Some(gate_weight)) => {
                // Separate gate/up weights (LLaMA, Qwen2, Mistral)
                let ffn_up = self.profiled_matmul(
                    "UpProjection",
                    &ffn_input,
                    &layer.ffn_up_weight,
                    layer.ffn_up_bias.as_deref(),
                    profiler,
                )?;
                let mut ffn_gate = self.profiled_matmul(
                    "GateProjection",
                    &ffn_input,
                    gate_weight,
                    layer.ffn_gate_bias.as_deref(),
                    profiler,
                )?;

                profiler.start("Activation");
                ops::silu(&mut ffn_gate);
                for i in 0..ffn_gate.len() {
                    ffn_gate[i] *= ffn_up[i];
                }
                profiler.stop("Activation");
                ffn_gate
            }
            (true, None) => {
                // GH-306: Fused gate_up weight (Phi-3.5) — single matmul, split in half
                profiler.start("FusedGateUpProjection");
                let fused = self.fused_matmul(&ffn_input, &layer.ffn_up_weight)?;
                let half = fused.len() / 2;
                let mut ffn_gate = fused[..half].to_vec();
                let mut ffn_up = fused[half..].to_vec();
                if let Some(ref bias) = layer.ffn_up_bias {
                    let bias_half = bias.len() / 2;
                    ops::add_bias(&mut ffn_gate, &bias[..bias_half]);
                    ops::add_bias(&mut ffn_up, &bias[bias_half..]);
                }
                profiler.stop("FusedGateUpProjection");

                profiler.start("Activation");
                ops::silu(&mut ffn_gate);
                for i in 0..ffn_gate.len() {
                    ffn_gate[i] *= ffn_up[i];
                }
                profiler.stop("Activation");
                ffn_gate
            }
            (false, _) => {
                // GELU path
                let mut ffn_hidden = self.profiled_matmul(
                    "UpProjection",
                    &ffn_input,
                    &layer.ffn_up_weight,
                    layer.ffn_up_bias.as_deref(),
                    profiler,
                )?;

                profiler.start("Activation");
                ops::gelu(&mut ffn_hidden);
                profiler.stop("Activation");
                ffn_hidden
            }
        };

        // 2h. Down projection
        self.profiled_matmul(
            "DownProjection",
            &ffn_activated,
            &layer.ffn_down_weight,
            layer.ffn_down_bias.as_deref(),
            profiler,
        )
    }
}
