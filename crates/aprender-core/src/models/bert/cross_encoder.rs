//! `CrossEncoder` — BERT-based relevance scorer for query/passage pairs.
//!
//! Wraps `BertEmbeddings` + `BertEncoder` with a classifier head:
//! ```text
//!   score = sigmoid(classifier(encoder(embed(tokens))[CLS]))
//! ```
//!
//! Trained models (e.g. `BAAI/bge-reranker-base`, `cross-encoder/ms-marco-MiniLM-L-6-v2`)
//! output a scalar relevance score in `[0, 1]` per (query, passage) pair.

use crate::autograd::Tensor;
use crate::models::bert::config::BertConfig;
use crate::models::bert::embeddings::BertEmbeddings;
use crate::models::bert::encoder::BertEncoder;
use crate::nn::{Linear, Module};

/// BERT cross-encoder scorer.
pub struct CrossEncoder {
    embeddings: BertEmbeddings,
    encoder: BertEncoder,
    /// Optional pooler dense layer (HuggingFace BERT classifier path goes
    /// through `bert.pooler.dense` → tanh before classification).
    pooler: Option<Linear>,
    /// Classifier head: `hidden_dim` → `num_labels` (typically 1 for
    /// regression-style relevance scoring).
    classifier: Linear,
    hidden_dim: usize,
    /// Cached `num_labels` so the loader can validate the classifier-head
    /// shape without coupling to `Linear::out_features` (GH-326).
    num_labels: usize,
}

impl CrossEncoder {
    /// Construct a cross-encoder with random (Xavier) linear layers and zero
    /// embedding tables.
    ///
    /// `num_labels` is typically 1 (regression head) for reranking;
    /// pass 2 for binary classification heads.
    ///
    /// Like the encoder layers, the pooler and classifier track no gradient and
    /// cache their weight. Install weights with `set_weight` and `set_bias`;
    /// writing into them in place changes nothing until `refresh_caches`.
    #[must_use]
    pub fn new(config: &BertConfig, num_labels: usize, with_pooler: bool) -> Self {
        let h = config.hidden_dim;
        Self {
            embeddings: BertEmbeddings::new(config),
            encoder: BertEncoder::new(config),
            pooler: if with_pooler {
                Some(Linear::zeroed(h, h))
            } else {
                None
            },
            classifier: Linear::zeroed(h, num_labels),
            hidden_dim: h,
            num_labels,
        }
    }

    /// Construct a cross-encoder whose linear layers hold no weights yet, for
    /// `load_from_reader`, which sets all of them. `forward` panics until then.
    #[must_use]
    pub fn placeholder(config: &BertConfig, num_labels: usize, with_pooler: bool) -> Self {
        let h = config.hidden_dim;
        Self {
            embeddings: BertEmbeddings::new(config),
            encoder: BertEncoder::placeholder(config),
            pooler: with_pooler.then(|| Linear::placeholder(h, h)),
            classifier: Linear::placeholder(h, num_labels),
            hidden_dim: h,
            num_labels,
        }
    }

    /// Number of output labels (1 for relevance regression, 2+ for classification).
    #[must_use]
    pub fn num_labels(&self) -> usize {
        self.num_labels
    }

    /// Mutable access to the embeddings table (GH-326 weight loading).
    pub fn embeddings_mut(&mut self) -> &mut BertEmbeddings {
        &mut self.embeddings
    }

    /// Mutable access to the encoder stack (GH-326 weight loading).
    pub fn encoder_mut(&mut self) -> &mut BertEncoder {
        &mut self.encoder
    }

    /// Mutable access to the pooler if present (GH-326 weight loading).
    pub fn pooler_mut(&mut self) -> Option<&mut Linear> {
        self.pooler.as_mut()
    }

    /// Mutable access to the classifier head (GH-326 weight loading).
    pub fn classifier_mut(&mut self) -> &mut Linear {
        &mut self.classifier
    }

    /// Load all weights from a pre-trained `.apr` reader (GH-326 Phase 1).
    ///
    /// Reads embeddings + encoder layers + optional pooler + classifier
    /// head. The tensor names follow the HuggingFace BERT convention
    /// preserved through `Architecture::Bert.bert_map_name` (identity).
    ///
    /// # Errors
    ///
    /// Returns [`BertLoadError`] on the first missing tensor or shape
    /// mismatch. Future PRs may add a strict/non-strict mode to allow
    /// missing pooler weights for encoder-only checkpoints.
    pub fn load_from_reader(
        &mut self,
        reader: &crate::format::v2::AprV2Reader,
        config: &BertConfig,
    ) -> Result<(), crate::models::bert::load::BertLoadError> {
        crate::models::bert::load::load_cross_encoder_from_reader(self, reader, config)
    }

    /// Score a single (input_ids, token_type_ids) pair.
    ///
    /// Returns the raw logit `[num_labels]` (apply sigmoid for relevance probability,
    /// or softmax for multi-class probabilities — left to the caller per
    /// the trained model's convention).
    ///
    /// # Panics
    ///
    /// Same panic conditions as [`BertEmbeddings::forward`].
    #[must_use]
    pub fn forward(&self, input_ids: &[u32], token_type_ids: &[u32]) -> Tensor {
        let embeddings = self.embeddings.forward(input_ids, token_type_ids);
        let hidden = self.encoder.forward(&embeddings, None);

        // CLS pooling — take the first token's hidden state.
        let hidden_data = hidden.data();
        let cls = hidden_data[..self.hidden_dim].to_vec();
        let cls_tensor = Tensor::from_vec(cls, &[1, self.hidden_dim]);

        // Optional pooler (tanh squashed dense layer, BERT classification head pattern).
        let pooled = if let Some(pooler) = &self.pooler {
            let dense = pooler.forward(&cls_tensor);
            tanh(&dense)
        } else {
            cls_tensor
        };

        self.classifier.forward(&pooled)
    }

    /// Score a single query/passage pair after tokenization.
    ///
    /// The caller is responsible for tokenizing
    /// `[CLS] query [SEP] passage [SEP]` and providing the matching
    /// `token_type_ids` (0 for query, 1 for passage).
    ///
    /// Applies sigmoid to the raw logit for relevance interpretation.
    #[must_use]
    pub fn score(&self, input_ids: &[u32], token_type_ids: &[u32]) -> f32 {
        let logit_tensor = self.forward(input_ids, token_type_ids);
        let logit = logit_tensor.data()[0];
        sigmoid(logit)
    }
}

/// Sigmoid activation for relevance probability conversion.
#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Per-element tanh applied to a tensor (used by the BERT pooler).
fn tanh(x: &Tensor) -> Tensor {
    let data: Vec<f32> = x.data().iter().map(|v| v.tanh()).collect();
    Tensor::from_vec(data, x.shape())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_encoder_returns_scalar_logit() {
        let config = BertConfig::minilm_l6();
        let model = CrossEncoder::new(&config, 1, true);
        let input_ids = vec![101u32, 2024, 102, 3456, 102];
        let token_type_ids = vec![0u32, 0, 0, 1, 1];
        let out = model.forward(&input_ids, &token_type_ids);
        assert_eq!(out.shape(), &[1, 1]);
    }

    #[test]
    fn cross_encoder_score_returns_finite() {
        let config = BertConfig::minilm_l6();
        let model = CrossEncoder::new(&config, 1, true);
        let input_ids = vec![101u32, 2024, 102, 3456, 102];
        let token_type_ids = vec![0u32, 0, 0, 1, 1];
        let score = model.score(&input_ids, &token_type_ids);
        // With zero weights the logit is 0 → sigmoid(0) = 0.5
        assert!(score.is_finite());
        assert!((0.0..=1.0).contains(&score));
        assert!((score - 0.5).abs() < 1e-6, "zero weights scored {score}");
    }

    /// Fresh models are all zero, so this one installs nonzero weights the way
    /// the checkpoint loader does and runs the whole stack on real values.
    #[test]
    fn cross_encoder_score_is_finite_with_nonzero_weights() {
        fn fill(linear: &mut Linear, seed: u64) {
            let init = Linear::with_seed(linear.in_features(), linear.out_features(), Some(seed));
            let bias = init.bias().expect("with_seed sets a bias");
            linear.set_weight(Tensor::new(init.weight().data(), init.weight().shape()));
            linear.set_bias(Tensor::new(bias.data(), bias.shape()));
        }

        let config = BertConfig {
            hidden_dim: 32,
            num_layers: 2,
            num_heads: 4,
            intermediate_dim: 64,
            vocab_size: 64,
            max_position_embeddings: 16,
            ..BertConfig::minilm_l6()
        };
        let mut model = CrossEncoder::new(&config, 1, true);
        for idx in 0..config.num_layers {
            let seed = 10 * idx as u64;
            let layer = model.encoder_mut().layer_mut(idx);
            fill(layer.attention_mut().q_proj_mut(), seed);
            fill(layer.attention_mut().k_proj_mut(), seed + 1);
            fill(layer.attention_mut().v_proj_mut(), seed + 2);
            fill(layer.attention_mut().out_proj_mut(), seed + 3);
            fill(layer.intermediate_mut(), seed + 4);
            fill(layer.output_dense_mut(), seed + 5);
        }
        fill(model.pooler_mut().expect("built with a pooler"), 100);
        fill(model.classifier_mut(), 101);

        let score = model.score(&[1, 2, 3, 4], &[0, 0, 1, 1]);
        assert!(score.is_finite());
        assert!((0.0..=1.0).contains(&score));
        assert!((score - 0.5).abs() > 1e-6, "weights had no effect: {score}");
    }

    #[test]
    fn cross_encoder_without_pooler() {
        let config = BertConfig::minilm_l6();
        let model = CrossEncoder::new(&config, 1, false);
        let input_ids = vec![101u32, 2024, 102];
        let token_type_ids = vec![0u32, 0, 0];
        let out = model.forward(&input_ids, &token_type_ids);
        assert_eq!(out.shape(), &[1, 1]);
    }

    #[test]
    fn cross_encoder_num_labels_dimension() {
        // Some cross-encoders use 2-label classification heads.
        let config = BertConfig::minilm_l6();
        let model = CrossEncoder::new(&config, 2, false);
        let input_ids = vec![101u32, 2024, 102];
        let token_type_ids = vec![0u32, 0, 0];
        let out = model.forward(&input_ids, &token_type_ids);
        assert_eq!(out.shape(), &[1, 2]);
    }
}
