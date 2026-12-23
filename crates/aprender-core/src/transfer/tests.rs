//! Tests for transfer module.

pub(crate) use super::super::*;

pub(crate) use crate::nn::Linear;

// Simple test encoder for testing
pub(super) struct SimpleEncoder {
    linear: Linear,
    training: bool,
}

impl SimpleEncoder {
    fn new(input_dim: usize, output_dim: usize) -> Self {
        Self {
            linear: Linear::new(input_dim, output_dim),
            training: true,
        }
    }
}

impl Module for SimpleEncoder {
    fn forward(&self, input: &Tensor) -> Tensor {
        self.linear.forward(input)
    }

    fn parameters(&self) -> Vec<&Tensor> {
        self.linear.parameters()
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        self.linear.parameters_mut()
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn training(&self) -> bool {
        self.training
    }
}

#[test]
fn test_transferable_encoder_basic() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);

    let x = Tensor::ones(&[2, 10]);
    let y = transfer.forward(&x);

    assert_eq!(y.shape(), &[2, 5]);
}

#[test]
fn test_transferable_encoder_freeze_unfreeze() {
    let encoder = SimpleEncoder::new(10, 5);
    let mut transfer = TransferableEncoder::new(encoder);

    // Initially not frozen
    assert!(!transfer.is_frozen());
    assert!(!transfer.parameters().is_empty());

    // Freeze
    transfer.freeze_base();
    assert!(transfer.is_frozen());
    assert!(transfer.parameters().is_empty());

    // Unfreeze
    transfer.unfreeze_base();
    assert!(!transfer.is_frozen());
    assert!(!transfer.parameters().is_empty());
}

#[test]
fn test_transferable_encoder_get_features() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);

    let x = Tensor::ones(&[2, 10]);
    let features = transfer.get_features(&x);

    assert_eq!(features.shape(), &[2, 5]);
}

#[test]
fn test_multi_task_head_basic() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    multi_task.add_task("task1", 3);
    multi_task.add_task("task2", 7);

    let x = Tensor::ones(&[2, 10]);

    let out1 = multi_task.forward_full("task1", &x);
    let out2 = multi_task.forward_full("task2", &x);

    assert_eq!(out1.shape(), &[2, 3]);
    assert_eq!(out2.shape(), &[2, 7]);
}

#[test]
fn test_multi_task_head_shared_features() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    multi_task.add_task("task1", 3);

    let x = Tensor::ones(&[2, 10]);
    let features = multi_task.forward_shared(&x);
    let output = multi_task.forward_task("task1", &features);

    assert_eq!(features.shape(), &[2, 5]);
    assert_eq!(output.shape(), &[2, 3]);
}

#[test]
fn test_multi_task_head_freeze_encoder() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    multi_task.add_task("task1", 3);

    // Before freeze: encoder params included
    let params_before = multi_task.parameters().len();

    // Freeze encoder
    multi_task.freeze_encoder();

    // After freeze: only head params
    let params_after = multi_task.parameters().len();

    assert!(params_after < params_before);
}

#[test]
fn test_multi_task_head_task_names() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    multi_task.add_task("classification", 10);
    multi_task.add_task("regression", 1);

    let names = multi_task.task_names();
    assert_eq!(names.len(), 2);
    assert!(names.contains(&&"classification".to_string()));
    assert!(names.contains(&&"regression".to_string()));
}

#[test]
fn test_domain_adapter_basic() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let adapter = DomainAdapter::new(transfer, 5, 1.0);

    let x = Tensor::ones(&[2, 10]);
    let features = adapter.encode(&x);
    let domain_pred = adapter.discriminate(&features);

    assert_eq!(features.shape(), &[2, 5]);
    assert_eq!(domain_pred.shape(), &[2, 1]);
}

#[test]
fn test_domain_adapter_reversal_scale() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut adapter = DomainAdapter::new(transfer, 5, 1.0);

    assert!((adapter.reversal_scale() - 1.0).abs() < 1e-6);

    adapter.set_reversal_scale(0.5);
    assert!((adapter.reversal_scale() - 0.5).abs() < 1e-6);
}

#[test]
fn test_lora_config() {
    let config = LoRAConfig::new(8, 16.0);

    assert_eq!(config.rank, 8);
    assert!((config.alpha - 16.0).abs() < 1e-6);
    assert!((config.scaling() - 2.0).abs() < 1e-6); // 16/8 = 2
}

#[test]
fn test_lora_config_with_modules() {
    let config = LoRAConfig::new(4, 4.0)
        .with_target_modules(vec!["attn".to_string(), "mlp".to_string()])
        .with_dropout(0.1);

    assert_eq!(config.target_modules.len(), 2);
    assert!((config.dropout - 0.1).abs() < 1e-6);
}

#[test]
fn test_lora_adapter_creation() {
    let config = LoRAConfig::new(4, 4.0);
    let adapter = LoRAAdapter::new(10, 20, config);

    assert_eq!(adapter.lora_a.shape(), &[4, 10]); // rank x input_dim
    assert_eq!(adapter.lora_b.shape(), &[20, 4]); // output_dim x rank
}

#[test]
fn test_lora_adapter_delta_weight() {
    let config = LoRAConfig::new(4, 4.0);
    let adapter = LoRAAdapter::new(10, 20, config);

    let delta = adapter.delta_weight();

    // Delta should be output_dim x input_dim
    assert_eq!(delta.shape(), &[20, 10]);
}

#[test]
fn test_lora_adapter_initial_zero_delta() {
    // B is initialized to zeros, so BA should be ~zero initially
    let config = LoRAConfig::new(4, 4.0);
    let adapter = LoRAAdapter::new(10, 20, config);

    let delta = adapter.delta_weight();

    // All values should be zero (B starts as zeros)
    for &v in delta.data() {
        assert!(v.abs() < 1e-6, "Delta should be zero initially");
    }
}

#[test]
fn test_transfer_encoder_train_eval() {
    let encoder = SimpleEncoder::new(10, 5);
    let mut transfer = TransferableEncoder::new(encoder);

    assert!(transfer.training());

    transfer.eval();
    assert!(!transfer.training());

    transfer.train();
    assert!(transfer.training());
}

// Knowledge Distillation Tests
#[test]
fn test_knowledge_distillation_creation() {
    let kd = KnowledgeDistillation::new(4.0, 0.7);
    assert!((kd.temperature() - 4.0).abs() < 1e-6);
    assert!((kd.alpha() - 0.7).abs() < 1e-6);
}

#[test]
fn test_distillation_loss_same_logits() {
    let kd = KnowledgeDistillation::new(2.0, 0.5);
    let logits = vec![2.0, 1.0, 0.0];
    let loss = kd.distillation_loss(&logits, &logits);
    assert!(loss.abs() < 0.01, "Same logits should have ~zero loss");
}

#[test]
fn test_distillation_loss_different_logits() {
    let kd = KnowledgeDistillation::new(2.0, 0.5);
    let student = vec![2.0, 0.0, 0.0];
    let teacher = vec![0.0, 2.0, 0.0];
    let loss = kd.distillation_loss(&student, &teacher);
    assert!(loss > 0.0, "Different logits should have positive loss");
}

#[test]
fn test_combined_loss() {
    let kd = KnowledgeDistillation::new(2.0, 0.6);
    let student = vec![1.0, 1.0, 1.0];
    let teacher = vec![1.0, 1.0, 1.0];
    let task_loss = 0.5;

    let combined = kd.combined_loss(&student, &teacher, task_loss);
    // With same logits, distill loss ~0, so combined ~= (1-0.6) * 0.5 = 0.2
    assert!((combined - 0.2).abs() < 0.1);
}

// Feature Distillation Tests
#[test]
fn test_feature_distillation_mse() {
    let fd = FeatureDistillation::new(FeatureLossType::MSE);
    let student = vec![1.0, 2.0, 3.0];
    let teacher = vec![1.0, 2.0, 3.0];
    let loss = fd.compute_loss(&student, &teacher);
    assert!(loss.abs() < 1e-6);
}

#[test]
fn test_feature_distillation_mae() {
    let fd = FeatureDistillation::new(FeatureLossType::MAE);
    let student = vec![1.0, 2.0, 3.0];
    let teacher = vec![2.0, 3.0, 4.0];
    let loss = fd.compute_loss(&student, &teacher);
    assert!((loss - 1.0).abs() < 1e-6); // Average diff is 1
}

#[test]
fn test_feature_distillation_cosine() {
    let fd = FeatureDistillation::new(FeatureLossType::Cosine);
    let student = vec![1.0, 0.0, 0.0];
    let teacher = vec![1.0, 0.0, 0.0];
    let loss = fd.compute_loss(&student, &teacher);
    assert!(loss.abs() < 1e-6); // Same direction = 0 loss
}

// Attention Transfer Tests
#[test]
fn test_attention_transfer_creation() {
    let at = AttentionTransfer::new(2);
    let activations = vec![1.0, 2.0, 3.0, 4.0]; // 2 channels, 2 spatial
    let attention = at.compute_attention_map(&activations, 2, 2);
    assert_eq!(attention.len(), 2);
}

#[test]
fn test_attention_transfer_loss() {
    let at = AttentionTransfer::new(2);
    let student = vec![1.0, 2.0, 3.0, 4.0];
    let teacher = vec![1.0, 2.0, 3.0, 4.0];
    let loss = at.compute_loss(&student, &teacher, 2, 2);
    assert!(loss < 1e-6);
}

// Self-Distillation Tests
#[test]
fn test_self_distillation_creation() {
    let sd = SelfDistillation::new(3.0)
        .add_layer_pair(3, 1)
        .add_layer_pair(4, 2);
    assert_eq!(sd.layer_pairs().len(), 2);
}

#[test]
fn test_self_distillation_layer_loss() {
    let sd = SelfDistillation::new(2.0);
    let student = vec![1.0, 0.0, 0.0];
    let teacher = vec![1.0, 0.0, 0.0];
    let loss = sd.layer_loss(&student, &teacher);
    assert!(loss.abs() < 0.01);
}

// Meta-Learning Tests
#[test]
fn test_prototypical_network_creation() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let pn2 = PrototypicalNetwork::default();
    assert_eq!(pn.distance, pn2.distance);
}

#[test]
fn test_prototypical_compute_prototypes() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let support = vec![
        (vec![1.0, 0.0], 0),
        (vec![1.0, 0.0], 0),
        (vec![0.0, 1.0], 1),
    ];
    let protos = pn.compute_prototypes(&support);
    assert_eq!(protos.len(), 2);
}

#[test]
fn test_prototypical_classify() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let protos = vec![(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])];
    let query = vec![0.9, 0.1];
    let class = pn.classify(&query, &protos);
    assert_eq!(class, 0);
}

#[test]
fn test_prototypical_predict_proba() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let protos = vec![(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])];
    let query = vec![1.0, 0.0];
    let probs = pn.predict_proba(&query, &protos);
    assert_eq!(probs.len(), 2);
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    assert!((sum - 1.0).abs() < 1e-5);
}

#[test]
fn test_matching_network_predict() {
    let mn = MatchingNetwork::new(1.0);
    let support = vec![
        (vec![1.0, 0.0], 0),
        (vec![0.9, 0.1], 0),
        (vec![0.0, 1.0], 1),
    ];
    let query = vec![0.95, 0.05];
    let class = mn.predict(&query, &support);
    assert_eq!(class, 0);
}

// Online Distillation Tests
#[test]
fn test_online_distillation_creation() {
    let od = OnlineDistillation::new(3, 2.0, 0.5);
    assert_eq!(od.num_networks(), 3);
    assert!((od.temperature() - 2.0).abs() < 1e-6);
    assert!((od.mutual_weight() - 0.5).abs() < 1e-6);
}

#[test]
fn test_online_distillation_same_logits() {
    let od = OnlineDistillation::new(2, 2.0, 1.0);
    let all_logits = vec![vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]];
    let loss = od.mutual_loss(0, &all_logits);
    assert!(loss.abs() < 0.01, "Same logits should have ~zero loss");
}

#[test]
fn test_online_distillation_different_logits() {
    let od = OnlineDistillation::new(2, 2.0, 1.0);
    let all_logits = vec![vec![2.0, 0.0, 0.0], vec![0.0, 2.0, 0.0]];
    let loss = od.mutual_loss(0, &all_logits);
    assert!(loss > 0.0, "Different logits should have positive loss");
}

#[test]
fn test_online_distillation_combined_loss() {
    let od = OnlineDistillation::new(2, 2.0, 0.5);
    let all_logits = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
    let task_loss = 0.4;
    let combined = od.combined_loss(0, &all_logits, task_loss);
    // Same logits = ~zero mutual loss, so combined ~= task_loss
    assert!((combined - 0.4).abs() < 0.1);
}

#[path = "tests_distillation.rs"]
mod tests_distillation;

use crate::autograd::{clear_graph, get_grad, no_grad};

type TestAdapter = DomainAdapter<TransferableEncoder<SimpleEncoder>>;
const FEAT_DATA: [f32; 6] = [1.0, -0.5, 2.0, -1.5, 0.5, 1.0];
const LOSS_W: [f32; 2] = [1.5, -0.5];
const FD_EPS: f32 = 1.0 / 256.0;
const GRAD_TOL: f32 = 1e-4;

fn set_linear(params: &mut [&mut Tensor], w: &[f32], b: &[f32]) {
    for (p, vals) in params.iter_mut().zip([w, b]) {
        let mut t = Tensor::new(vals, p.shape());
        t.requires_grad_(true);
        **p = t;
    }
}

fn make_test_adapter(scale: f32) -> TestAdapter {
    let enc = TransferableEncoder::new(SimpleEncoder::new(2, 3));
    let mut a = DomainAdapter::new(enc, 3, scale);
    let (ew, eb) = ([0.5, 1.0, -1.0, 0.5, 1.5, -0.5], [0.25, -0.5, 0.75]);
    set_linear(&mut a.encoder_mut().parameters_mut(), &ew, &eb);
    let (dw, db) = ([0.5, -1.0, 1.5], [0.25]);
    set_linear(&mut a.discriminator.parameters_mut(), &dw, &db);
    a
}

fn assert_scaled(actual: &[f32], base: &[f32], factor: f32, label: &str) {
    assert_eq!(actual.len(), base.len(), "{label}: len mismatch");
    for (i, (&got, &b)) in actual.iter().zip(base).enumerate() {
        let want = b * factor;
        assert!((got - want).abs() < GRAD_TOL, "{label}[{i}]: {got}!={want}");
    }
}

fn assert_grad(tensor: &Tensor, fd: &[f32], factor: f32, label: &str) {
    let grad = get_grad(tensor.id()).expect(label);
    assert_scaled(grad.data(), fd, factor, label);
}

fn assert_disc_grads(adapter: &TestAdapter, disc_weight_fd: &[f32], disc_bias_fd: &[f32]) {
    let p = adapter.discriminator.parameters();
    assert_grad(p[0], disc_weight_fd, 1.0, "disc weight");
    assert_grad(p[1], disc_bias_fd, 1.0, "disc bias");
}

fn central_fd<F: FnMut(&[f32]) -> f32>(base: &[f32], mut eval: F) -> Vec<f32> {
    no_grad(|| {
        let mut buf = base.to_vec();
        let mut fd = Vec::with_capacity(base.len());
        for (i, &orig) in base.iter().enumerate() {
            buf[i] = orig + FD_EPS;
            let plus = eval(&buf);
            buf[i] = orig - FD_EPS;
            let minus = eval(&buf);
            buf[i] = orig;
            fd.push((plus - minus) / (2.0 * FD_EPS));
        }
        fd
    })
}

fn fd_disc(adapter: &mut TestAdapter, idx: usize, feat: &Tensor, w: &Tensor) -> Vec<f32> {
    let orig = adapter.discriminator.parameters()[idx].clone();
    let (shape, base) = (orig.shape().to_vec(), orig.data().to_vec());
    let fd = central_fd(&base, |v| {
        *adapter.discriminator.parameters_mut()[idx] = Tensor::new(v, &shape).requires_grad();
        adapter.discriminate(feat).mul(w).sum().item()
    });
    *adapter.discriminator.parameters_mut()[idx] = orig;
    fd
}

fn fd_enc(adapter: &mut TestAdapter, idx: usize, input: &Tensor, w: &Tensor) -> Vec<f32> {
    let orig = adapter.encoder().parameters()[idx].clone();
    let (shape, base) = (orig.shape().to_vec(), orig.data().to_vec());
    let fd = central_fd(&base, |v| {
        *adapter.encoder_mut().parameters_mut()[idx] = Tensor::new(v, &shape).requires_grad();
        adapter
            .discriminate(&adapter.encode(input))
            .mul(w)
            .sum()
            .item()
    });
    *adapter.encoder_mut().parameters_mut()[idx] = orig;
    fd
}

#[test]
fn falsify_domain_adapter_discriminate_reverses_feature_grads() {
    let w = Tensor::new(&LOSS_W, &[2, 1]);
    let mut adapter = make_test_adapter(0.5);
    let mut feat = Tensor::new(&FEAT_DATA, &[2, 3]);
    feat.requires_grad_(true);
    let feat_fd = central_fd(&FEAT_DATA, |v| {
        adapter
            .discriminate(&Tensor::new(v, &[2, 3]))
            .mul(&w)
            .sum()
            .item()
    });
    let disc_weight_fd = fd_disc(&mut adapter, 0, &feat, &w);
    let disc_bias_fd = fd_disc(&mut adapter, 1, &feat, &w);
    let feat_exp = [0.75, -1.5, 2.25, -0.25, 0.5, -0.75];
    assert_scaled(&feat_fd, &feat_exp, 1.0, "feat fd");
    assert_scaled(&disc_weight_fd, &[2.25, -1.0, 2.5], 1.0, "disc W fd");
    assert_scaled(&disc_bias_fd, &[1.0], 1.0, "disc bias fd");

    for scale in [0.5_f32, 10.0, 0.0] {
        adapter.set_reversal_scale(scale);
        clear_graph();
        let pred = adapter.discriminate(&feat);
        assert_scaled(pred.data(), &[4.25, 0.5], 1.0, "discriminate forward");
        pred.mul(&w).sum().backward();
        assert_grad(&feat, &feat_fd, -scale, "feat grad");
        assert_disc_grads(&adapter, &disc_weight_fd, &disc_bias_fd);
    }
}

#[test]
fn falsify_domain_adapter_encoder_grads_reversed_and_scaled() {
    let input = Tensor::new(&[1.0, -0.5, 0.5, 1.5], &[2, 2]);
    let w = Tensor::new(&LOSS_W, &[2, 1]);
    let mut adapter = make_test_adapter(0.5);
    let enc_weight_fd = fd_enc(&mut adapter, 0, &input, &w);
    let enc_bias_fd = fd_enc(&mut adapter, 1, &input, &w);
    let fixed = no_grad(|| adapter.encode(&input));
    let disc_weight_fd = fd_disc(&mut adapter, 0, &fixed, &w);
    let disc_bias_fd = fd_disc(&mut adapter, 1, &fixed, &w);
    let enc_weight_exp = [0.625, -0.75, -1.25, 1.5, 1.875, -2.25];
    assert_scaled(&enc_weight_fd, &enc_weight_exp, 1.0, "enc weight fd");
    assert_scaled(&enc_bias_fd, &[0.5, -1.0, 1.5], 1.0, "enc bias fd");
    assert_scaled(&disc_weight_fd, &[-0.625, -2.5, 3.375], 1.0, "disc W fd");
    assert_scaled(&disc_bias_fd, &[1.0], 1.0, "disc bias fd");

    for scale in [0.5_f32, 10.0, 0.0] {
        adapter.set_reversal_scale(scale);
        clear_graph();
        let pred = adapter.discriminate(&adapter.encode(&input));
        assert_scaled(pred.data(), &[5.875, 2.625], 1.0, "e2e forward");
        pred.mul(&w).sum().backward();
        let ep = adapter.encoder().parameters();
        assert_grad(ep[0], &enc_weight_fd, -scale, "enc weight");
        assert_grad(ep[1], &enc_bias_fd, -scale, "enc bias");
        assert_disc_grads(&adapter, &disc_weight_fd, &disc_bias_fd);
    }
}
