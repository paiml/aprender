use entrenar::autograd::{require_cuda_bridge, GdnDeviceConfig};
use entrenar::Error;

const EXPECTED_STAGES: [&str; 7] = [
    "hc_residual",
    "causal_conv1d",
    "gdn_gates",
    "l2_norm",
    "delta_rule_scan",
    "gated_rmsnorm",
    "qwen4_moe_router",
];

#[test]
fn forward_plan_qwen4_35b_a3b_has_all_seven_stages_with_exact_dims() {
    let cfg =
        GdnDeviceConfig { seq_len: 17, n_heads: 32, head_dim: 128, conv_kernel: 4, hc_streams: 5 };
    let plan = cfg.forward_plan().expect("valid config should produce a plan");
    assert_eq!(plan.stages.len(), 7);

    let names: Vec<&str> = plan.stages.iter().map(|(name, _, _)| *name).collect();
    assert_eq!(names, EXPECTED_STAGES);

    // Exact grid/block assertions with asymmetric seq_len=17, hc_streams=5, n_heads=32, head_dim=128
    // so swapping any dimension (e.g. seq vs streams) fails immediately.
    let expected = [
        ("hc_residual", (17, 5, 1), (128, 1, 1)),
        ("causal_conv1d", (32, 17, 1), (128, 1, 1)),
        ("gdn_gates", (17, 32, 1), (128, 1, 1)),
        ("l2_norm", (17, 32, 1), (128, 1, 1)),
        ("delta_rule_scan", (32, 1, 1), (128, 1, 1)),
        ("gated_rmsnorm", (17, 32, 1), (128, 1, 1)),
        ("qwen4_moe_router", (17, 1, 1), (128, 1, 1)),
    ];
    assert_eq!(plan.stages, expected);

    // Non-divisible hidden=300, block_x=256 pins div_ceil (grid.x == 2, not floor 1)
    let ceil_cfg =
        GdnDeviceConfig { seq_len: 3, n_heads: 1, head_dim: 300, conv_kernel: 4, hc_streams: 2 };
    let ceil_plan = ceil_cfg.forward_plan().expect("valid non-divisible config");
    assert_eq!(ceil_plan.stages[1], ("causal_conv1d", (2, 3, 1), (256, 1, 1)));

    // seq_len > 65535 exceeds CUDA gridDim.y hardware limit
    let huge_seq = GdnDeviceConfig { seq_len: 70_000, ..cfg };
    assert!(matches!(huge_seq.validate(), Err(Error::InvalidParameter(_))));
}

#[test]
fn validate_refuses_zero_dims_and_oversized_conv_kernel() {
    let base =
        GdnDeviceConfig { seq_len: 32, n_heads: 32, head_dim: 128, conv_kernel: 4, hc_streams: 4 };
    assert!(base.validate().is_ok());

    let zero_cases = [
        GdnDeviceConfig { seq_len: 0, ..base },
        GdnDeviceConfig { n_heads: 0, ..base },
        GdnDeviceConfig { head_dim: 0, ..base },
        GdnDeviceConfig { conv_kernel: 0, ..base },
        GdnDeviceConfig { hc_streams: 0, ..base },
    ];
    for cfg in zero_cases {
        assert!(matches!(cfg.validate(), Err(Error::InvalidParameter(_))));
        assert!(cfg.forward_plan().is_err());
    }

    let oversized = GdnDeviceConfig { conv_kernel: 17, ..base };
    assert!(matches!(oversized.validate(), Err(Error::InvalidParameter(_))));
    assert!(oversized.forward_plan().is_err());

    let grid_y_cases = [
        GdnDeviceConfig { seq_len: 70_000, ..base },
        GdnDeviceConfig { n_heads: 70_000, ..base },
        GdnDeviceConfig { hc_streams: 70_000, ..base },
    ];
    for cfg in grid_y_cases {
        assert!(matches!(cfg.validate(), Err(Error::InvalidParameter(_))));
        assert!(cfg.forward_plan().is_err());
    }
}

#[test]
fn require_cuda_bridge_respects_device_strict_on_cpu_builds() {
    assert!(require_cuda_bridge(false).is_ok());
    #[cfg(not(all(feature = "realizar", feature = "cuda")))]
    {
        let err = require_cuda_bridge(true).unwrap_err();
        assert!(matches!(err, Error::InvalidParameter(_)));
    }
}
