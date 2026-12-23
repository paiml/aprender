use super::*;

#[test]
fn test_online_distillation_all_losses() {
    let od = OnlineDistillation::new(3, 2.0, 1.0);
    let all_logits = vec![vec![1.0, 0.0], vec![0.5, 0.5], vec![0.0, 1.0]];
    let task_losses = vec![0.1, 0.2, 0.3];
    let losses = od.all_losses(&all_logits, &task_losses);
    assert_eq!(losses.len(), 3);
    // Each loss should be >= task_loss due to mutual component
    assert!(losses[0] >= 0.1);
    assert!(losses[1] >= 0.2);
    assert!(losses[2] >= 0.3);
}

#[test]
fn test_online_distillation_three_networks() {
    let od = OnlineDistillation::new(3, 1.0, 1.0);
    let all_logits = vec![
        vec![1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    // Network 0 and 1 are similar, so loss for 0 should be smaller
    // than loss for 2 (which is different from both)
    let loss_0 = od.mutual_loss(0, &all_logits);
    let loss_2 = od.mutual_loss(2, &all_logits);
    // Network 2 differs from both, should have higher loss
    assert!(loss_2 > loss_0 * 0.5);
}

// Progressive Distillation Tests
#[test]
fn test_progressive_distillation_creation() {
    let pd = ProgressiveDistillation::new(64, 4, 1.0);
    assert_eq!(pd.current_steps(), 64);
    assert_eq!(pd.target_steps(), 4);
}

#[test]
fn test_progressive_distillation_should_halve() {
    let pd = ProgressiveDistillation::new(64, 4, 1.0);
    assert!(pd.should_halve()); // 64 > 4*2

    let pd2 = ProgressiveDistillation::new(8, 4, 1.0);
    assert!(!pd2.should_halve()); // 8 is not > 4*2
}

#[test]
fn test_progressive_distillation_halve_steps() {
    let mut pd = ProgressiveDistillation::new(64, 4, 1.0);
    pd.halve_steps();
    assert_eq!(pd.current_steps(), 32);
    pd.halve_steps();
    assert_eq!(pd.current_steps(), 16);
    pd.halve_steps();
    assert_eq!(pd.current_steps(), 8);
    pd.halve_steps();
    assert_eq!(pd.current_steps(), 4);
    pd.halve_steps(); // Should not go below target
    assert_eq!(pd.current_steps(), 4);
}

#[test]
fn test_progressive_distillation_compute_loss() {
    let pd = ProgressiveDistillation::new(16, 4, 1.0);
    let teacher = vec![1.0, 2.0, 3.0];
    let student = vec![1.0, 2.0, 3.0];
    let loss = pd.compute_loss(&teacher, &student);
    assert!(loss.abs() < 1e-6); // Same outputs = zero loss
}

#[test]
fn test_progressive_distillation_loss_with_diff() {
    let pd = ProgressiveDistillation::new(16, 4, 1.0);
    let teacher = vec![1.0, 2.0, 3.0];
    let student = vec![2.0, 3.0, 4.0];
    let loss = pd.compute_loss(&teacher, &student);
    // MSE = ((1)^2 + (1)^2 + (1)^2) / 3 = 1.0
    assert!((loss - 1.0).abs() < 1e-6);
}

#[test]
fn test_progressive_distillation_weight() {
    let pd = ProgressiveDistillation::new(16, 4, 0.5);
    let teacher = vec![0.0, 0.0];
    let student = vec![1.0, 1.0];
    let loss = pd.compute_loss(&teacher, &student);
    // MSE = 1.0, weighted = 0.5
    assert!((loss - 0.5).abs() < 1e-6);
}

// Additional coverage tests

#[test]
fn test_transferable_encoder_accessor() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);

    // Test encoder() accessor
    let _enc_ref = transfer.encoder();
}

#[test]
fn test_transferable_encoder_mut_accessor() {
    let encoder = SimpleEncoder::new(10, 5);
    let mut transfer = TransferableEncoder::new(encoder);

    // Test encoder_mut() accessor
    let _enc_mut = transfer.encoder_mut();
}

#[test]
fn test_transferable_encoder_parameters_mut_frozen() {
    let encoder = SimpleEncoder::new(10, 5);
    let mut transfer = TransferableEncoder::new(encoder);

    // When unfrozen, parameters_mut should return non-empty
    assert!(!transfer.parameters_mut().is_empty());

    // When frozen, parameters_mut should return empty
    transfer.freeze_base();
    assert!(transfer.parameters_mut().is_empty());
}

#[test]
fn test_multi_task_head_remove_task() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    multi_task.add_task("task1", 3);
    multi_task.add_task("task2", 7);

    assert_eq!(multi_task.task_names().len(), 2);

    // Remove existing task
    let removed = multi_task.remove_task("task1");
    assert!(removed.is_some());
    assert_eq!(multi_task.task_names().len(), 1);

    // Remove non-existing task
    let not_removed = multi_task.remove_task("task1");
    assert!(not_removed.is_none());
}

#[test]
fn test_multi_task_head_encoder_accessor() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let multi_task = MultiTaskHead::new(transfer, 5);

    // Test encoder() accessor
    assert!(!multi_task.encoder().is_frozen());
}

#[test]
fn test_multi_task_head_encoder_mut_accessor() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    // Test encoder_mut() accessor - freeze via it
    multi_task.encoder_mut().freeze_base();
    assert!(multi_task.encoder().is_frozen());
}

#[test]
fn test_multi_task_head_unfreeze_encoder() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    multi_task.freeze_encoder();
    assert!(multi_task.encoder().is_frozen());

    multi_task.unfreeze_encoder();
    assert!(!multi_task.encoder().is_frozen());
}

#[test]
fn test_multi_task_head_parameters_mut() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut multi_task = MultiTaskHead::new(transfer, 5);

    multi_task.add_task("task1", 3);

    // parameters_mut should return non-empty
    let params = multi_task.parameters_mut();
    assert!(!params.is_empty());
}

#[test]
fn test_domain_adapter_encoder_accessor() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let adapter = DomainAdapter::new(transfer, 5, 1.0);

    // Test encoder() accessor
    assert!(!adapter.encoder().is_frozen());
}

#[test]
fn test_domain_adapter_encoder_mut_accessor() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut adapter = DomainAdapter::new(transfer, 5, 1.0);

    // Test encoder_mut() accessor - freeze via it
    adapter.encoder_mut().freeze_base();
    assert!(adapter.encoder().is_frozen());
}

#[test]
fn test_domain_adapter_module_forward() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let adapter = DomainAdapter::new(transfer, 5, 1.0);

    let x = Tensor::ones(&[2, 10]);
    // Module::forward calls encode
    let features = adapter.forward(&x);
    assert_eq!(features.shape(), &[2, 5]);
}

#[test]
fn test_domain_adapter_parameters() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let adapter = DomainAdapter::new(transfer, 5, 1.0);

    // parameters should include encoder + discriminator params
    let params = adapter.parameters();
    assert!(!params.is_empty());
}

#[test]
fn test_domain_adapter_parameters_mut() {
    let encoder = SimpleEncoder::new(10, 5);
    let transfer = TransferableEncoder::new(encoder);
    let mut adapter = DomainAdapter::new(transfer, 5, 1.0);

    // parameters_mut should include encoder + discriminator params
    let params = adapter.parameters_mut();
    assert!(!params.is_empty());
}

#[test]
fn test_lora_config_default() {
    let config = LoRAConfig::default();
    assert_eq!(config.rank, 8);
    assert!((config.alpha - 8.0).abs() < 1e-6);
    assert!((config.scaling() - 1.0).abs() < 1e-6);
}

#[test]
fn test_lora_adapter_apply() {
    let config = LoRAConfig::new(4, 4.0);
    let adapter = LoRAAdapter::new(10, 20, config);

    // Create a base weight tensor
    let base_weight = Tensor::ones(&[20, 10]);

    // Apply LoRA adaptation
    let adapted = adapter.apply(&base_weight);

    // Output shape should match base weight
    assert_eq!(adapted.shape(), &[20, 10]);

    // Since B is initialized to zeros, adapted should equal base_weight
    for (&adapted_val, &base_val) in adapted.data().iter().zip(base_weight.data().iter()) {
        assert!((adapted_val - base_val).abs() < 1e-6);
    }
}

#[test]
fn test_prototypical_network_cosine_distance() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Cosine);
    let protos = vec![(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])];
    let query = vec![0.9, 0.1];
    let class = pn.classify(&query, &protos);
    assert_eq!(class, 0); // Closer to [1.0, 0.0]
}

#[test]
fn test_prototypical_network_cosine_predict_proba() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Cosine);
    let protos = vec![(0, vec![1.0, 0.0]), (1, vec![0.0, 1.0])];
    let query = vec![1.0, 0.0];
    let probs = pn.predict_proba(&query, &protos);
    assert_eq!(probs.len(), 2);

    // Probabilities should sum to 1
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    assert!((sum - 1.0).abs() < 1e-5);

    // Class 0 should have higher probability than class 1
    let class_0_prob = probs
        .iter()
        .find(|(c, _)| *c == 0)
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    let class_1_prob = probs
        .iter()
        .find(|(c, _)| *c == 1)
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    assert!(class_0_prob > class_1_prob);
}

#[test]
fn test_attention_transfer_with_edge_cases() {
    let at = AttentionTransfer::new(2);

    // Test with zero activations (edge case for normalization)
    let zeros = vec![0.0, 0.0, 0.0, 0.0];
    let attention = at.compute_attention_map(&zeros, 2, 2);
    assert_eq!(attention.len(), 2);
    // All zeros -> norm is 0, should handle gracefully
}

#[test]
fn test_attention_transfer_loss_different() {
    let at = AttentionTransfer::new(2);
    let student = vec![1.0, 0.0, 0.0, 0.0];
    let teacher = vec![0.0, 1.0, 0.0, 0.0];
    let loss = at.compute_loss(&student, &teacher, 2, 2);
    assert!(loss > 0.0); // Different patterns should have positive loss
}

#[test]
fn test_feature_distillation_cosine_orthogonal() {
    let fd = FeatureDistillation::new(FeatureLossType::Cosine);
    let student = vec![1.0, 0.0, 0.0];
    let teacher = vec![0.0, 1.0, 0.0];
    let loss = fd.compute_loss(&student, &teacher);
    // Orthogonal vectors have cosine = 0, so loss = 1 - 0 = 1
    assert!((loss - 1.0).abs() < 1e-6);
}

#[test]
fn test_feature_distillation_cosine_opposite() {
    let fd = FeatureDistillation::new(FeatureLossType::Cosine);
    let student = vec![1.0, 0.0, 0.0];
    let teacher = vec![-1.0, 0.0, 0.0];
    let loss = fd.compute_loss(&student, &teacher);
    // Opposite vectors have cosine = -1, so loss = 1 - (-1) = 2
    assert!((loss - 2.0).abs() < 1e-6);
}

#[test]
fn test_self_distillation_temperature() {
    let sd = SelfDistillation::new(4.0);
    let student = vec![2.0, 1.0, 0.0];
    let teacher = vec![1.0, 2.0, 0.0];
    let loss = sd.layer_loss(&student, &teacher);
    // Different distributions should have positive loss
    assert!(loss > 0.0);
}

#[test]
fn test_matching_network_single_class() {
    let mn = MatchingNetwork::new(1.0);
    let support = vec![
        (vec![1.0, 0.0], 0),
        (vec![1.0, 0.1], 0),
        (vec![0.9, 0.0], 0),
    ];
    let query = vec![1.0, 0.0];
    let class = mn.predict(&query, &support);
    assert_eq!(class, 0);
}

#[test]
fn test_matching_network_temperature_effect() {
    let mn_low = MatchingNetwork::new(0.1); // Low temp = sharper
    let mn_high = MatchingNetwork::new(10.0); // High temp = softer

    let support = vec![(vec![1.0, 0.0], 0), (vec![0.0, 1.0], 1)];
    let query = vec![0.6, 0.4]; // Slightly closer to class 0

    // Both should predict class 0, but low temp is more confident
    assert_eq!(mn_low.predict(&query, &support), 0);
    assert_eq!(mn_high.predict(&query, &support), 0);
}

#[test]
#[should_panic(expected = "Temperature must be positive, got 0")]
fn test_matching_network_zero_temperature_is_refused() {
    let _ = MatchingNetwork::new(0.0);
}

#[test]
#[should_panic(expected = "support must hold at least 1 example, got 0")]
fn test_matching_network_empty_support_is_refused() {
    let _ = MatchingNetwork::new(0.1).predict(&[1.0, 0.0], &[]);
}

#[test]
#[should_panic(expected = "peer logits must have length 1, got 2")]
fn test_mutual_loss_length_mismatch_is_refused() {
    let od = OnlineDistillation::new(2, 1.0, 1.0);
    let _ = od.mutual_loss(0, &[vec![0.0], vec![0.0, 0.0]]);
}

#[test]
#[should_panic(expected = "query and prototype must have the same length, got 1 and 2")]
fn test_prototype_length_mismatch_is_refused() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let _ = pn.classify(&[1.0], &[(0, vec![1.0, 100.0])]);
}

#[test]
#[should_panic(expected = "prototypes must hold at least 1 class, got 0")]
fn test_classify_without_prototypes_is_refused() {
    let _ = PrototypicalNetwork::new(DistanceMetric::Euclidean).classify(&[1.0], &[]);
}

#[test]
#[should_panic(expected = "embeddings of class 0 must have length 2, got 1")]
fn test_compute_prototypes_length_mismatch_is_refused() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let _ = pn.compute_prototypes(&[(vec![2.0, 4.0], 0), (vec![2.0], 0)]);
}

#[test]
fn test_prototypes_of_nothing_are_empty() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    assert!(pn.compute_prototypes(&[]).is_empty());
    assert!(pn.predict_proba(&[1.0], &[]).is_empty());
}

#[test]
#[should_panic(expected = "LoRA rank must be at least 1, got 0")]
fn test_lora_rank_zero_is_refused() {
    let _ = LoRAConfig::new(0, 8.0);
}

#[test]
fn test_lora_rank_one_scaling() {
    assert_eq!(LoRAConfig::new(1, 8.0).scaling(), 8.0);
}

#[test]
#[should_panic(expected = "Temperature must be positive, got 0")]
fn test_self_distillation_zero_temperature_is_refused() {
    let _ = SelfDistillation::new(0.0);
}

#[test]
#[should_panic(expected = "outputs must have the same length, got 1 and 2")]
fn test_self_distillation_length_mismatch_is_refused() {
    let _ = SelfDistillation::new(1.0).layer_loss(&[0.0], &[0.0, 0.0]);
}

#[test]
#[should_panic(expected = "logits must have the same length, got 1 and 2")]
fn test_distillation_loss_length_mismatch_is_refused() {
    let _ = KnowledgeDistillation::new(1.0, 0.5).distillation_loss(&[0.0], &[0.0, 0.0]);
}

#[test]
#[should_panic(expected = "spatial must be at least 1, got 0")]
fn test_attention_transfer_zero_spatial_is_refused() {
    let _ = AttentionTransfer::new(2).compute_loss(&[], &[], 1, 0);
}

#[test]
#[should_panic(expected = "activations must hold 2 values, got 4")]
fn test_attention_transfer_wrong_length_is_refused() {
    let at = AttentionTransfer::new(2);
    let _ = at.compute_loss(&[1.0, 0.0], &[1.0, 0.0, 0.0, 10.0], 1, 2);
}

#[test]
#[should_panic(expected = "features must hold at least 1 value, got 0")]
fn test_feature_distillation_empty_features_are_refused() {
    let _ = FeatureDistillation::new(FeatureLossType::MSE).compute_loss(&[], &[]);
}

#[test]
#[should_panic(expected = "outputs must hold at least 1 value, got 0")]
fn test_progressive_distillation_empty_outputs_are_refused() {
    let _ = ProgressiveDistillation::new(8, 4, 1.0).compute_loss(&[], &[]);
}

#[test]
fn test_distillation_of_one_value() {
    let feature = FeatureDistillation::new(FeatureLossType::MAE);
    assert_eq!(feature.compute_loss(&[2.0], &[1.0]), 1.0);
    let progressive = ProgressiveDistillation::new(8, 4, 1.0);
    assert_eq!(progressive.compute_loss(&[2.0], &[1.0]), 1.0);
}

#[test]
#[should_panic(expected = "embeddings of class 1 must have length 2, got 1")]
fn proto_input_compute_prototypes_cross_class_length_mismatch_is_refused() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let _ = pn.compute_prototypes(&[(vec![2.0, 4.0], 0), (vec![2.0], 1)]);
}

#[test]
fn proto_input_classify_infinite_distance_returns_first_prototype_class() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let protos = vec![(7, vec![1e30]), (9, vec![-1e30])];
    assert_eq!(pn.classify(&[0.0], &protos), 7);
}

#[test]
#[should_panic(expected = "query must not contain NaN, got NaN at 0")]
fn proto_input_classify_nan_query_is_refused() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let _ = pn.classify(&[f32::NAN], &[(7, vec![1.0])]);
}

#[test]
#[should_panic(expected = "prototype of class 9 must not contain NaN, got NaN at 1")]
fn proto_input_classify_nan_prototype_is_refused() {
    let pn = PrototypicalNetwork::new(DistanceMetric::Euclidean);
    let protos = vec![(7, vec![1.0, 2.0]), (9, vec![1.0, f32::NAN])];
    let _ = pn.classify(&[1.0, 2.0], &protos);
}

#[test]
#[should_panic(expected = "Temperature must be positive and finite with finite reciprocal")]
fn proto_input_matching_network_infinite_temperature_is_refused() {
    let _ = MatchingNetwork::new(f32::INFINITY);
}

#[test]
#[should_panic(expected = "Temperature must be positive and finite with finite reciprocal")]
fn proto_input_matching_network_tiny_temperature_is_refused() {
    let _ = MatchingNetwork::new(1e-40);
}

#[test]
#[should_panic(expected = "(overflow) values, got 0")]
fn lora_overflow_attention_map_dims_is_refused() {
    let at = AttentionTransfer::new(2);
    let _ = at.compute_attention_map(&[], usize::MAX, 2);
}

#[test]
#[should_panic(expected = "(overflow) values, got 1")]
fn lora_overflow_attention_map_wrap_to_zero_is_refused() {
    let at = AttentionTransfer::new(2);
    let _ = at.compute_attention_map(&[0.0], (usize::MAX / 2) + 1, 2);
}

#[test]
#[should_panic(expected = "Temperature must be positive and finite with finite reciprocal")]
fn lora_overflow_self_distillation_infinite_temp_is_refused() {
    let _ = SelfDistillation::new(f32::INFINITY);
}

#[test]
#[should_panic(expected = "Temperature must be positive and finite with finite reciprocal")]
fn lora_overflow_self_distillation_tiny_temp_is_refused() {
    let _ = SelfDistillation::new(1e-40);
}

#[test]
fn proto_input_large_finite_vectors_do_not_overflow() {
    let cos = PrototypicalNetwork::new(DistanceMetric::Cosine);
    let protos = vec![(7, vec![0.0, 1e20]), (9, vec![1e20, 0.0])];
    assert_eq!(cos.classify(&[1e20, 0.0], &protos), 9);
    let probs = cos.predict_proba(&[1e20, 0.0], &protos);
    assert!(probs[0].1.is_finite() && probs[1].1.is_finite());
    assert!(probs[1].1 > probs[0].1);
    let euc = PrototypicalNetwork::default();
    let euc_probs = euc.predict_proba(&[0.0], &[(7, vec![1e30]), (9, vec![-1e30])]);
    assert_eq!(euc_probs, vec![(7, 0.5), (9, 0.5)]);
}

#[test]
#[should_panic(expected = "distance to class 9 is NaN")]
fn proto_input_classify_nan_distance_from_infinity_is_refused() {
    let pn = PrototypicalNetwork::default();
    let _ = pn.classify(
        &[f32::INFINITY],
        &[(7, vec![0.0]), (9, vec![f32::INFINITY])],
    );
}

#[test]
#[should_panic(expected = "query must not contain NaN, got NaN at 0")]
fn proto_input_predict_proba_nan_query_is_refused() {
    let _ = PrototypicalNetwork::default().predict_proba(&[f32::NAN], &[(7, vec![1.0])]);
}

#[test]
#[should_panic(expected = "prototype of class 9 must not contain NaN, got NaN at 0")]
fn proto_input_predict_proba_nan_prototype_is_refused() {
    let _ = PrototypicalNetwork::default().predict_proba(&[1.0], &[(9, vec![f32::NAN])]);
}

#[test]
#[should_panic(expected = "all 2 distances are inf")]
fn proto_input_predict_proba_all_infinite_distances_is_refused() {
    let protos = vec![(7, vec![0.0]), (9, vec![1.0])];
    let _ = PrototypicalNetwork::default().predict_proba(&[f32::INFINITY], &protos);
}
