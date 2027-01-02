//! Unit and falsification tests for the KKT surgical bit allocator.

use crate::error::AprenderError;

use super::*;

fn make_tensor(
    name: &str,
    layer: Option<usize>,
    role: TensorRole,
    attn_kind: LayerAttentionKind,
    out_dim: usize,
    in_dim: usize,
    sensitivity: f64,
) -> TensorDescriptor {
    TensorDescriptor {
        name: name.to_string(),
        layer,
        role,
        attn_kind,
        out_dim,
        in_dim,
        sensitivity,
    }
}

fn sample_model_tensors() -> Vec<TensorDescriptor> {
    vec![
        make_tensor(
            "blk.0.attn_q.weight",
            Some(0),
            TensorRole::AttnQ,
            LayerAttentionKind::Swa,
            512,
            512,
            2.5,
        ),
        make_tensor(
            "blk.0.attn_k.weight",
            Some(0),
            TensorRole::AttnK,
            LayerAttentionKind::Swa,
            256,
            512,
            4.0,
        ),
        make_tensor(
            "blk.0.attn_v.weight",
            Some(0),
            TensorRole::AttnV,
            LayerAttentionKind::Swa,
            256,
            512,
            4.0,
        ),
        make_tensor(
            "blk.3.attn_q.weight",
            Some(3),
            TensorRole::AttnQ,
            LayerAttentionKind::GlobalNoPE,
            512,
            512,
            3.5,
        ),
        make_tensor(
            "blk.3.attn_output.weight",
            Some(3),
            TensorRole::AttnOutput,
            LayerAttentionKind::GlobalNoPE,
            512,
            512,
            3.0,
        ),
        make_tensor(
            "blk.0.ffn_up.weight",
            Some(0),
            TensorRole::FfnUp,
            LayerAttentionKind::Swa,
            1024,
            512,
            1.0,
        ),
        make_tensor(
            "blk.0.ffn_down.weight",
            Some(0),
            TensorRole::FfnDown,
            LayerAttentionKind::Swa,
            512,
            1024,
            0.8,
        ),
        make_tensor(
            "output.weight",
            None,
            TensorRole::OutputWeight,
            LayerAttentionKind::RoPE,
            1024,
            512,
            5.0,
        ),
    ]
}

#[test]
fn falsify_nq_001_zero_nope_dmin_guard() {
    let tensors = sample_model_tensors();
    let mut cfg = AllocatorConfig::sota_31(None);
    cfg.allow_attn_q_donors = true;

    let plan_unbounded = allocate_surgical_plan(&tensors, &cfg).unwrap();
    let tight_budget = plan_unbounded.total_bytes.saturating_sub(50_000);
    cfg.budget_bytes = Some(tight_budget);

    if let Ok(plan) = allocate_surgical_plan(&tensors, &cfg) {
        for (tensor, (_, scheme)) in tensors.iter().zip(plan.assignments.iter()) {
            if tensor.attn_kind == LayerAttentionKind::GlobalNoPE && tensor.role.is_core_attention()
            {
                assert!(
                    scheme.is_nope_safe(),
                    "GlobalNoPE tensor {} got disallowed scheme {:?}",
                    tensor.name,
                    scheme
                );
                assert!(
                    !matches!(
                        scheme,
                        QuantScheme::Iq4Xs | QuantScheme::Iq3Xxs | QuantScheme::Iq2Xxs
                    ),
                    "Law #17 violated for {}",
                    tensor.name
                );
            }
        }
    }

    cfg.budget_bytes = Some(100_000);
    let err = allocate_surgical_plan(&tensors, &cfg).unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
}

#[test]
fn falsify_nq_002_qkk_256_divisibility_refusal() {
    let tensors = vec![
        make_tensor(
            "blk.0.ffn_down.weight",
            Some(0),
            TensorRole::FfnDown,
            LayerAttentionKind::RoPE,
            512,
            384,
            1.0,
        ),
        make_tensor(
            "output.weight",
            None,
            TensorRole::OutputWeight,
            LayerAttentionKind::RoPE,
            512,
            512,
            5.0,
        ),
    ];

    let cfg = AllocatorConfig::omega_45(None);
    let err = allocate_surgical_plan(&tensors, &cfg).unwrap_err();
    assert!(matches!(err, AprenderError::FormatError { .. }));
    assert!(err.to_string().contains("QK_K=256"));
}

#[test]
fn test_law2_q8_non256_not_downgraded_to_superblock() {
    // AttnK starts at Q8_0 under Omega45 (block_size=32) with in_dim=128 (not divisible by 256).
    // Tight budget must NOT downgrade AttnK to Q6K (block_size=256); it must fail closed instead.
    let tensors = vec![
        make_tensor(
            "blk.0.attn_k.weight",
            Some(0),
            TensorRole::AttnK,
            LayerAttentionKind::RoPE,
            256,
            128,
            1.0,
        ),
        make_tensor(
            "output.weight",
            None,
            TensorRole::OutputWeight,
            LayerAttentionKind::RoPE,
            256,
            512,
            5.0,
        ),
    ];
    let base = allocate_surgical_plan(&tensors, &AllocatorConfig::omega_45(None)).unwrap();
    let impossible = base.total_bytes - 1024;
    let err =
        allocate_surgical_plan(&tensors, &AllocatorConfig::omega_45(Some(impossible))).unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
}

#[test]
fn test_checked_byte_overflow_fails_closed() {
    let tensors = vec![make_tensor(
        "output.weight",
        None,
        TensorRole::OutputWeight,
        LayerAttentionKind::RoPE,
        512,
        512,
        5.0,
    )];
    let mut cfg = AllocatorConfig::omega_45(None);
    cfg.header_overhead_bytes = usize::MAX;
    let err = allocate_surgical_plan(&tensors, &cfg).unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
}

#[test]
fn test_law6_output_weight_required_and_floored() {
    let tensors_no_output: Vec<TensorDescriptor> = sample_model_tensors()
        .into_iter()
        .filter(|t| t.role != TensorRole::OutputWeight)
        .collect();

    let cfg = AllocatorConfig::omega_45(None);
    let err = allocate_surgical_plan(&tensors_no_output, &cfg).unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
    assert!(err.to_string().contains("Law #6"));

    let tensors = sample_model_tensors();
    let plan = allocate_surgical_plan(&tensors, &AllocatorConfig::sota_31(None)).unwrap();
    assert!(plan.output_weight_collected);
    let (_, out_scheme) = plan
        .assignments
        .iter()
        .find(|(name, _)| name == "output.weight")
        .unwrap();
    assert!(out_scheme.bits_per_weight() >= QuantScheme::Q6K.bits_per_weight());
}

#[test]
fn test_law21_attn_q_donor_protection() {
    let tensors = sample_model_tensors();
    let base_plan = allocate_surgical_plan(&tensors, &AllocatorConfig::omega_45(None)).unwrap();
    let budget = base_plan.total_bytes - 60_000;
    let cfg = AllocatorConfig::omega_45(Some(budget));
    let plan = allocate_surgical_plan(&tensors, &cfg).unwrap();
    assert!(plan.total_bytes <= budget);

    for (name, scheme) in &plan.assignments {
        if name == "blk.0.attn_q.weight" {
            assert!(scheme.bits_per_weight() >= QuantScheme::Q4K.bits_per_weight());
        }
        if name == "blk.3.attn_q.weight" {
            assert!(scheme.bits_per_weight() >= QuantScheme::Q6K.bits_per_weight());
        }
    }
}

#[test]
fn test_law23_opkl_refusal_on_zero_donor() {
    let mut cfg = AllocatorConfig::omega_45(None);
    cfg.opkl_steps = 96;
    cfg.allow_attn_q_donors = false;
    let err = cfg.validate().unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
    assert!(err.to_string().contains("Law #23"));

    cfg.allow_attn_q_donors = true;
    assert!(cfg.validate().is_ok());
}

#[test]
fn test_law26_softcap_fisher_refusal_at_2bit() {
    let mut cfg = AllocatorConfig::sota_31(None);
    cfg.enable_softcap_fisher = true;
    let err = cfg.validate().unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
    assert!(err.to_string().contains("Law #26"));

    let tensors = vec![
        make_tensor(
            "blk.0.ffn_up.weight",
            Some(0),
            TensorRole::FfnUp,
            LayerAttentionKind::RoPE,
            4096,
            512,
            1.0,
        ),
        make_tensor(
            "output.weight",
            None,
            TensorRole::OutputWeight,
            LayerAttentionKind::RoPE,
            256,
            512,
            5.0,
        ),
    ];
    let tight_budget = QuantScheme::Iq2Xxs.estimated_bytes(4096 * 512)
        + QuantScheme::Q6K.estimated_bytes(256 * 512);
    let custom_cfg = AllocatorConfig {
        profile: SurgicalProfile::Custom,
        budget_bytes: Some(tight_budget),
        header_overhead_bytes: 0,
        allow_attn_q_donors: false,
        opkl_steps: 0,
        enable_softcap_fisher: true,
    };
    let err = allocate_surgical_plan(&tensors, &custom_cfg).unwrap_err();
    assert!(matches!(err, AprenderError::ValidationError { .. }));
    assert!(err.to_string().contains("Law #26"));
}

#[test]
fn test_kkt_budget_upgrade_and_downgrade_enforcement() {
    let tensors = sample_model_tensors();
    let sota_base = allocate_surgical_plan(&tensors, &AllocatorConfig::sota_31(None)).unwrap();

    let generous_budget = sota_base.total_bytes + 400_000;
    let upgraded =
        allocate_surgical_plan(&tensors, &AllocatorConfig::sota_31(Some(generous_budget))).unwrap();
    assert!(upgraded.total_bytes <= generous_budget);
    assert!(upgraded.total_bytes > sota_base.total_bytes);
    assert!(upgraded.effective_bpw > sota_base.effective_bpw);
}

#[test]
fn test_quant_scheme_properties() {
    assert_eq!(QuantScheme::Q8_0.block_size(), 32);
    assert_eq!(QuantScheme::Q4K.block_size(), 256);
    assert!(QuantScheme::Q4K.has_dmin());
    assert!(QuantScheme::Q5K.has_dmin());
    assert!(!QuantScheme::Iq4Xs.has_dmin());
    assert!(!QuantScheme::Iq3Xxs.has_dmin());
    assert!(!QuantScheme::Iq2Xxs.has_dmin());
    assert!((QuantScheme::Q4K.bits_per_weight() - 4.5).abs() < 1e-12);
    assert_eq!(QuantScheme::Q4K.estimated_bytes(256), 144);
    assert_eq!(QuantScheme::Q8_0.estimated_bytes(32), 34);
    assert_eq!(QuantScheme::Q8_0.checked_matrix_bytes(2, 40).unwrap(), 136);
}
