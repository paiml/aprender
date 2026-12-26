pub(crate) use super::*;

#[test]
fn test_linear_forward_shape() {
    let layer = Linear::new(10, 5);
    let x = Tensor::ones(&[32, 10]);
    let output = layer.forward(&x);

    assert_eq!(output.shape(), &[32, 5]);
}

#[test]
fn test_linear_parameters() {
    let layer = Linear::new(10, 5);
    let params = layer.parameters();

    assert_eq!(params.len(), 2); // weight + bias
    assert_eq!(params[0].shape(), &[5, 10]); // weight
    assert_eq!(params[1].shape(), &[5]); // bias
}

#[test]
fn test_linear_without_bias() {
    let layer = Linear::without_bias(10, 5);
    let params = layer.parameters();

    assert_eq!(params.len(), 1); // weight only
    assert!(!layer.has_bias());
}

#[test]
fn test_linear_num_parameters() {
    let layer = Linear::new(10, 5);
    // weight: 10*5 = 50, bias: 5, total: 55
    assert_eq!(layer.num_parameters(), 55);
}

#[test]
fn test_linear_reproducible() {
    let layer1 = Linear::with_seed(10, 5, Some(42));
    let layer2 = Linear::with_seed(10, 5, Some(42));

    assert_eq!(layer1.weight.data(), layer2.weight.data());
}

#[test]
fn test_linear_identity_like() {
    // Create a layer with known weights to verify computation
    let mut layer = Linear::with_seed(3, 3, Some(42));

    // Set weight to identity, bias to zero (use set_weight to update cached transpose)
    let identity = Tensor::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[3, 3]);
    let zero_bias = Tensor::zeros(&[3]);

    layer.set_weight(identity.requires_grad());
    layer.set_bias(zero_bias.requires_grad());

    let x = Tensor::new(&[1.0, 2.0, 3.0], &[1, 3]);
    let output = layer.forward(&x);

    // With identity weight and zero bias, output should equal input
    assert_eq!(output.shape(), &[1, 3]);

    let out_data = output.data();
    assert!((out_data[0] - 1.0).abs() < 1e-5);
    assert!((out_data[1] - 2.0).abs() < 1e-5);
    assert!((out_data[2] - 3.0).abs() < 1e-5);
}

#[test]
fn test_linear_with_bias() {
    let mut layer = Linear::with_seed(2, 2, Some(42));

    // Set known weights (use set_weight to update cached transpose)
    layer.set_weight(Tensor::new(&[1.0, 0.0, 0.0, 1.0], &[2, 2]).requires_grad());
    layer.set_bias(Tensor::new(&[10.0, 20.0], &[2]).requires_grad());

    let x = Tensor::new(&[1.0, 2.0], &[1, 2]);
    let output = layer.forward(&x);

    // y = x @ W^T + b = [1, 2] @ [[1,0],[0,1]] + [10, 20] = [1, 2] + [10, 20] = [11, 22]
    let out_data = output.data();
    assert!((out_data[0] - 11.0).abs() < 1e-5);
    assert!((out_data[1] - 22.0).abs() < 1e-5);
}

// =========================================================================
// Property tests: weight_t cache invariant
// =========================================================================

#[test]
fn test_placeholder_is_not_ready() {
    // PROPERTY: Linear::placeholder() always creates a layer that is_ready() == false
    let layer = Linear::placeholder(64, 128);
    assert!(!layer.is_ready(), "Placeholder must not be ready");
}

#[test]
fn test_new_is_ready() {
    // PROPERTY: Linear::new() always creates a layer that is_ready() == true
    let layer = Linear::new(64, 128);
    assert!(layer.is_ready(), "Linear::new() must be ready");
}

#[test]
fn test_set_weight_makes_ready() {
    // PROPERTY: For any placeholder, set_weight() makes is_ready() == true
    let mut layer = Linear::placeholder(32, 64);
    assert!(!layer.is_ready(), "Precondition");

    let weight = Tensor::ones(&[64, 32]);
    layer.set_weight(weight);

    assert!(layer.is_ready(), "set_weight must make layer ready");
}

#[test]
fn test_zeroed_equals_loading_zero_tensors() {
    // PROPERTY: zeroed() is the state a checkpoint of zeros leaves behind, so a
    // loader that calls set_weight/set_bias afterwards cannot tell them apart.
    let (inp, out) = (5, 3);
    let zeroed = Linear::zeroed(inp, out);
    let mut loaded = Linear::with_seed(inp, out, Some(1));
    loaded.set_weight(Tensor::zeros(&[out, inp]));
    loaded.set_bias(Tensor::zeros(&[out]));

    let cached = |l: &Linear| l.weight_t.clone().expect("weight_t is cached");
    let bias = |l: &Linear| l.bias.clone().expect("layer has a bias");
    for (a, b) in [
        (zeroed.weight.clone(), loaded.weight.clone()),
        (cached(&zeroed), cached(&loaded)),
        (bias(&zeroed), bias(&loaded)),
    ] {
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.data(), b.data());
        assert!(!a.requires_grad_enabled());
    }

    let x = Tensor::ones(&[2, inp]);
    assert_eq!(zeroed.forward(&x).data(), loaded.forward(&x).data());

    // Real weights installed afterwards take effect as on any other layer.
    let mut layer = Linear::zeroed(inp, out);
    layer.set_weight(Tensor::ones(&[out, inp]));
    layer.set_bias(Tensor::ones(&[out]));
    assert_eq!(layer.forward(&x).data(), &[6.0; 6]);
}

#[test]
fn test_loaded_layer_does_not_depend_on_its_start() {
    // PROPERTY: after set_weight/set_bias a zeroed layer equals, bit for bit, a
    // random-start layer loaded the same way.
    let (inp, out) = (5, 3);
    let mut w: Vec<f32> = (0..inp * out).map(|i| (i as f32 * 0.7).sin()).collect();
    w[4] = -0.0;
    let mut from_zero = Linear::zeroed(inp, out);
    let mut from_random = Linear::with_seed(inp, out, Some(1));
    for layer in [&mut from_zero, &mut from_random] {
        layer.set_weight(Tensor::new(&w, &[out, inp]));
        layer.set_bias(Tensor::new(&[0.5, -0.0, -1.5], &[out]));
    }

    let bits = |t: &Tensor| t.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let cached = |l: &Linear| l.weight_t.clone().expect("weight_t is cached");
    let bias = |l: &Linear| l.bias.clone().expect("layer has a bias");
    let x = Tensor::new(&w[..2 * inp], &[2, inp]);
    for (a, b) in [
        (from_zero.weight.clone(), from_random.weight.clone()),
        (cached(&from_zero), cached(&from_random)),
        (bias(&from_zero), bias(&from_random)),
        (from_zero.forward(&x), from_random.forward(&x)),
    ] {
        assert_eq!(a.shape(), b.shape());
        assert_eq!(bits(&a), bits(&b));
        assert_eq!(a.requires_grad_enabled(), b.requires_grad_enabled());
    }
}

#[test]
fn test_is_ready_implies_forward_succeeds() {
    // PROPERTY: If is_ready() == true, forward() does not panic
    let layer = Linear::new(8, 4);
    assert!(layer.is_ready());

    let x = Tensor::ones(&[2, 8]);
    let output = layer.forward(&x); // Should not panic
    assert_eq!(output.shape(), &[2, 4]);
}

#[test]
#[should_panic(expected = "weight_t")]
fn test_not_ready_forward_panics() {
    // PROPERTY: If is_ready() == false, forward() panics
    let layer = Linear::placeholder(8, 4);
    assert!(!layer.is_ready());

    let x = Tensor::ones(&[2, 8]);
    let _ = layer.forward(&x); // Should panic
}

// =========================================================================
// Coverage: Debug impl
// =========================================================================

#[test]
fn test_linear_debug_with_bias() {
    let layer = Linear::new(10, 5);
    let debug_str = format!("{:?}", layer);
    assert!(debug_str.contains("Linear"));
    assert!(debug_str.contains("in_features"));
    assert!(debug_str.contains("out_features"));
    assert!(debug_str.contains("bias"));
    assert!(debug_str.contains("10"));
    assert!(debug_str.contains("5"));
    assert!(debug_str.contains("true"));
}

#[test]
fn test_linear_debug_without_bias() {
    let layer = Linear::without_bias(8, 4);
    let debug_str = format!("{:?}", layer);
    assert!(debug_str.contains("false"));
}

// =========================================================================
// Coverage: N-dimensional forward (ndim > 2 branch)
// =========================================================================

#[test]
fn test_linear_forward_3d_input() {
    // Tests the ndim > 2 branch in forward()
    let layer = Linear::with_seed(4, 3, Some(42));
    // 3D input: [batch=2, seq_len=3, features=4]
    let x = Tensor::ones(&[2, 3, 4]);
    let output = layer.forward(&x);
    // Output should be [2, 3, 3]
    assert_eq!(output.shape(), &[2, 3, 3]);
}

#[test]
fn test_linear_forward_4d_input() {
    // Tests the ndim > 2 branch with 4D input
    let layer = Linear::with_seed(2, 3, Some(42));
    let x = Tensor::ones(&[2, 2, 2, 2]);
    let output = layer.forward(&x);
    assert_eq!(output.shape(), &[2, 2, 2, 3]);
}

// =========================================================================
// Coverage: refresh_caches
// =========================================================================

#[test]
fn test_linear_refresh_caches() {
    let mut layer = Linear::new(4, 3);
    // Modify weight via parameters_mut, then refresh
    layer.refresh_caches();
    assert!(layer.is_ready());
    // Verify forward still works after refresh
    let x = Tensor::ones(&[1, 4]);
    let output = layer.forward(&x);
    assert_eq!(output.shape(), &[1, 3]);
}

// =========================================================================
// Coverage: parameters_mut for both bias/no-bias paths
// =========================================================================

#[test]
fn test_linear_parameters_mut_with_bias() {
    let mut layer = Linear::new(4, 3);
    let params = layer.parameters_mut();
    assert_eq!(params.len(), 2);
}

#[test]
fn test_linear_parameters_mut_without_bias() {
    let mut layer = Linear::without_bias(4, 3);
    let params = layer.parameters_mut();
    assert_eq!(params.len(), 1);
}

// =========================================================================
// Coverage: without_bias forward (no bias branch in forward)
// =========================================================================

#[test]
fn test_linear_forward_without_bias_computation() {
    let mut layer = Linear::without_bias_with_seed(2, 2, Some(42));
    // Set known weights to verify no bias is added
    layer.set_weight(Tensor::new(&[1.0, 0.0, 0.0, 1.0], &[2, 2]).requires_grad());
    let x = Tensor::new(&[3.0, 7.0], &[1, 2]);
    let output = layer.forward(&x);
    let out_data = output.data();
    // Without bias: y = x @ W^T = [3, 7] @ I = [3, 7]
    assert!((out_data[0] - 3.0).abs() < 1e-5);
    assert!((out_data[1] - 7.0).abs() < 1e-5);
}

// =========================================================================
// Coverage: accessor methods on placeholder
// =========================================================================

#[test]
fn test_placeholder_accessors() {
    let layer = Linear::placeholder(16, 8);
    assert_eq!(layer.in_features(), 16);
    assert_eq!(layer.out_features(), 8);
    assert!(!layer.has_bias());
    assert!(layer.bias().is_none());
    assert_eq!(layer.weight().shape(), &[1]); // placeholder uses 1-element tensor
}

// =========================================================================
// FALSIFY-LP: linear-projection-v1.yaml contract (aprender Linear)
//
// Five-Whys (PMAT-354):
//   Why 1: aprender had 15+ Linear unit tests but zero FALSIFY-LP-* tests
//   Why 2: unit tests verify shapes/params, not mathematical invariants
//   Why 3: no mapping from linear-projection-v1.yaml to aprender test names
//   Why 4: aprender predates the provable-contracts YAML convention
//   Why 5: Linear was "obviously correct" (y = xW^T + b)
//
// References:
//   - provable-contracts/contracts/linear-projection-v1.yaml
//   - Bishop (2006) "Pattern Recognition and Machine Learning"
// =========================================================================

/// FALSIFY-LP-001: Output shape — y.shape = (batch, d_out)
#[test]
fn falsify_lp_001_output_shape() {
    for &(batch, d_in, d_out) in &[(1, 4, 8), (16, 32, 16), (64, 128, 64), (1, 1, 1)] {
        let layer = Linear::new(d_in, d_out);
        let x = Tensor::ones(&[batch, d_in]);
        let y = layer.forward(&x);
        assert_eq!(
            y.shape(),
            &[batch, d_out],
            "FALSIFIED LP-001: output shape {:?}, expected [{batch}, {d_out}]",
            y.shape()
        );
    }
}

/// FALSIFY-LP-002: Homogeneity without bias — f(alpha*x) = alpha*f(x)
#[test]
fn falsify_lp_002_homogeneity_no_bias() {
    let layer = Linear::without_bias(4, 3);
    let x = Tensor::new(&[1.0, -2.0, 3.0, -0.5, 0.5, 1.5, -1.0, 2.0], &[2, 4]);
    let y_base = layer.forward(&x);

    for &alpha in &[2.0_f32, 0.5, -1.0, -3.0, 0.1] {
        let scaled_data: Vec<f32> = x.data().iter().map(|&v| v * alpha).collect();
        let x_scaled = Tensor::new(&scaled_data, x.shape());
        let y_scaled = layer.forward(&x_scaled);

        for (i, (&ys, &yb)) in y_scaled.data().iter().zip(y_base.data().iter()).enumerate() {
            let expected = alpha * yb;
            let diff = (ys - expected).abs();
            let tol = 1e-3 * expected.abs().max(1.0);
            assert!(
                diff < tol,
                "FALSIFIED LP-002: f({alpha}*x)[{i}] = {ys}, expected {expected}, diff = {diff}"
            );
        }
    }
}

/// FALSIFY-LP-004: Zero input produces bias — f(0, W, b) = b
#[test]
fn falsify_lp_004_zero_input_produces_bias() {
    let layer = Linear::new(4, 3);
    let x = Tensor::zeros(&[2, 4]);
    let y = layer.forward(&x);

    let bias = layer.bias().expect("layer has bias");
    let bias_data = bias.data();

    // Each row of output should equal the bias vector
    for row in 0..2 {
        for col in 0..3 {
            let out_val = y.data()[row * 3 + col];
            let bias_val = bias_data[col];
            let diff = (out_val - bias_val).abs();
            assert!(
                diff < 1e-5,
                "FALSIFIED LP-004: f(0)[{row}][{col}] = {out_val}, expected bias = {bias_val}"
            );
        }
    }
}

/// FALSIFY-LP-002b: Zero preservation without bias — f(0, W) = 0
#[test]
fn falsify_lp_002b_zero_preservation_no_bias() {
    let layer = Linear::without_bias(4, 3);
    let x = Tensor::zeros(&[2, 4]);
    let y = layer.forward(&x);

    for (i, &val) in y.data().iter().enumerate() {
        assert!(
            val.abs() < 1e-6,
            "FALSIFIED LP-002: f_no_bias(0)[{i}] = {val}, expected 0"
        );
    }
}

// =========================================================================
// PMAT-878: PyTorch-parity bias initialization
//
// torch.nn.Linear.reset_parameters initializes the bias from
//   U(-bound, +bound),  bound = 1/sqrt(fan_in),  fan_in = in_features
// NOT from zeros. This falsifier is RED on the old `zeros()` init (every
// bias component is exactly 0.0) and GREEN once the uniform init lands.
//
// Reference: torch.nn.Linear.reset_parameters
//   contracts/linear-bias-init-v1.yaml
// =========================================================================

/// FALSIFY-LP-BIAS-878: seeded bias is NOT all-zero and lies in [-1/sqrt(fan_in), +1/sqrt(fan_in)]
#[test]
fn falsify_lp_bias_878_uniform_init() {
    let in_features = 64usize;
    let out_features = 32usize;
    let bound = 1.0 / (in_features as f32).sqrt();

    let layer = Linear::with_seed(in_features, out_features, Some(42));
    let bias = layer.bias().expect("seeded Linear has bias");
    let data = bias.data();

    assert_eq!(
        data.len(),
        out_features,
        "FALSIFIED LP-BIAS-878: bias len {} != out_features {out_features}",
        data.len()
    );

    // NOT all-zero (RED on the old `zeros()` init).
    let any_nonzero = data.iter().any(|&v| v.abs() > 0.0);
    assert!(
        any_nonzero,
        "FALSIFIED LP-BIAS-878: bias is all-zero (expected U(-{bound}, {bound}) per torch.nn.Linear)"
    );

    // Every component within the PyTorch bound.
    for (i, &v) in data.iter().enumerate() {
        assert!(
            v >= -bound && v <= bound,
            "FALSIFIED LP-BIAS-878: bias[{i}] = {v} outside [-{bound}, {bound}]"
        );
    }
}

/// FALSIFY-LP-BIAS-878-repro: seeded bias is reproducible across constructions
#[test]
fn falsify_lp_bias_878_reproducible() {
    let a = Linear::with_seed(16, 8, Some(7));
    let b = Linear::with_seed(16, 8, Some(7));
    assert_eq!(
        a.bias().expect("bias a").data(),
        b.bias().expect("bias b").data(),
        "FALSIFIED LP-BIAS-878-repro: same seed produced different bias"
    );
}

/// FALSIFY-LP-BIAS-878-zero: a component is 0 exactly for the middle one of the 2^23 draws, here
/// followed draw by draw, so the bias is not set to zero and a zero is one draw in 2^23.
#[test]
fn falsify_lp_bias_878_zero_only_for_the_middle_draw() {
    use rand::{Rng, SeedableRng};
    // The first draw of this seed is the middle one: a layer with one output has the bias 0.
    let unlucky = 23_806_674_u64;
    let mut zeros_seen = 0;
    for seed in (0..2000).chain([unlucky]) {
        for (in_features, out_features) in [(1, 1), (3, 2), (64, 5)] {
            let layer = Linear::with_seed(in_features, out_features, Some(seed));
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed + 1);
            for (i, &value) in layer.bias().expect("bias").data().iter().enumerate() {
                let draw = rng.random::<u32>() >> 9;
                assert_eq!(
                    value == 0.0,
                    draw == 1 << 22,
                    "FALSIFIED LP-BIAS-878-zero: seed {seed}, bias[{i}] = {value}, draw {draw}"
                );
                zeros_seen += usize::from(value == 0.0);
            }
        }
    }
    assert_eq!(zeros_seen, 3, "the unlucky seed gives one zero per layer");
}
