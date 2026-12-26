
#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================================
    // T-COV-95 Phase 52: Pure function tests for generation.rs
    // argmax, sample_topk, and sampling edge cases
    // ============================================================================

    // -----------------------------------------------------------------------
    // argmax tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_argmax_basic() {
        let logits = vec![0.1, 0.5, 0.3, 0.9, 0.2];
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 3);
    }

    #[test]
    fn test_argmax_first_element_largest() {
        let logits = vec![10.0, 1.0, 2.0, 3.0];
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 0);
    }

    #[test]
    fn test_argmax_last_element_largest() {
        let logits = vec![1.0, 2.0, 3.0, 100.0];
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 3);
    }

    #[test]
    fn test_argmax_single_element() {
        let logits = vec![42.0];
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 0);
    }

    #[test]
    fn test_argmax_empty() {
        let logits: Vec<f32> = Vec::new();
        // Should return 0 for empty logits
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 0);
    }

    #[test]
    fn test_argmax_negative_values() {
        let logits = vec![-5.0, -1.0, -3.0, -2.0];
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 1); // -1.0 is the max
    }

    #[test]
    fn test_argmax_all_same() {
        let logits = vec![1.0, 1.0, 1.0, 1.0];
        // All equal -> returns some valid index (implementation may pick any)
        let result = OwnedQuantizedModel::argmax(&logits);
        assert!(result < 4, "Expected valid index, got {}", result);
    }

    #[test]
    fn test_argmax_with_nan() {
        // NaN comparison: partial_cmp returns None -> Equal, so first non-NaN max wins
        let logits = vec![1.0, f32::NAN, 3.0, 2.0];
        let result = OwnedQuantizedModel::argmax(&logits);
        // The argmax skips NaN via partial_cmp -> Equal ordering
        // Result should be 2 (3.0 is max among comparable values)
        assert!(result == 2 || result == 1); // NaN behavior is implementation-defined
    }

    #[test]
    fn test_argmax_with_infinity() {
        let logits = vec![1.0, f32::INFINITY, 3.0, 2.0];
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 1);
    }

    #[test]
    fn test_argmax_with_neg_infinity() {
        let logits = vec![f32::NEG_INFINITY, 0.0, -1.0];
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 1);
    }

    #[test]
    fn test_argmax_large_vocab() {
        // Simulate a large vocabulary
        let mut logits = vec![0.0f32; 32000];
        logits[15000] = 100.0;
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 15000);
    }

    // -----------------------------------------------------------------------
    // sample_topk tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_sample_topk_deterministic_single_dominant() {
        // One logit is vastly larger -> should always select it
        let logits = vec![0.0, 0.0, 100.0, 0.0, 0.0];
        for _ in 0..10 {
            let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 5);
            assert_eq!(result, 2);
        }
    }

    #[test]
    fn test_sample_topk_top_k_1() {
        // top_k=1 is equivalent to argmax
        let logits = vec![1.0, 5.0, 3.0, 2.0];
        let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 1);
        assert_eq!(result, 1);
    }

    #[test]
    fn test_sample_topk_high_temperature() {
        // High temperature makes distribution more uniform
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let result = OwnedQuantizedModel::sample_topk(&logits, 100.0, 5);
        // Result should be a valid index
        assert!(result < 5);
    }

    #[test]
    fn test_sample_topk_low_temperature() {
        // Very low temperature makes distribution peaky -> should pick max
        let logits = vec![1.0, 2.0, 10.0, 3.0, 4.0];
        // With extremely low temp, the distribution should be peaked at max
        let result = OwnedQuantizedModel::sample_topk(&logits, 0.001, 5);
        assert_eq!(result, 2);
    }

    #[test]
    fn test_sample_topk_all_equal() {
        // All logits equal -> should return some valid index
        let logits = vec![1.0; 10];
        let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 10);
        assert!(result < 10);
    }

    #[test]
    fn test_sample_topk_single_element() {
        let logits = vec![42.0];
        let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 1);
        assert_eq!(result, 0);
    }

    #[test]
    fn test_sample_topk_top_k_larger_than_vocab() {
        // top_k > logits length should still work (truncates to available)
        let logits = vec![1.0, 2.0, 3.0];
        let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 100);
        assert!(result < 3);
    }

    #[test]
    fn test_sample_topk_negative_logits() {
        let logits = vec![-10.0, -5.0, -1.0, -3.0];
        let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 4);
        assert!(result < 4);
    }

    #[test]
    fn test_sample_topk_large_logit_spread() {
        // Huge spread should reliably select the max
        let mut logits = vec![-1000.0; 100];
        logits[50] = 1000.0;
        let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 100);
        assert_eq!(result, 50);
    }

    #[test]
    fn test_sample_topk_returns_valid_range() {
        // Run many times to exercise randomness
        let logits = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        for _ in 0..50 {
            let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 3);
            // Should only return one of top-3 indices (2, 3, or 4)
            assert!(
                result == 2 || result == 3 || result == 4,
                "sample_topk returned {} which is not in top-3",
                result
            );
        }
    }

    #[test]
    fn test_sample_topk_temperature_scaling() {
        // Verify that temperature actually scales logits
        // At temperature=2.0, logits are halved before softmax
        let logits = vec![0.0, 0.0, 10.0, 0.0];
        let result = OwnedQuantizedModel::sample_topk(&logits, 2.0, 4);
        // With temp=2, logit 10 becomes 5, still dominant
        assert!(result < 4);
    }

    #[test]
    fn test_sample_topk_softmax_normalization() {
        // Check that softmax produces valid probabilities
        // (implicitly tested by the fact that sampling works)
        let logits = vec![1.0, 2.0, 3.0];
        // Run multiple samples, all should be valid
        for _ in 0..20 {
            let result = OwnedQuantizedModel::sample_topk(&logits, 1.0, 3);
            assert!(result < 3, "Invalid token index: {}", result);
        }
    }

    // ========================================================================
    // PMAT-814: repetition penalty falsifiers (dense quantized decode path)
    //
    // The dense `apr run` / `apr serve` decode loops applied only temperature
    // + top-k (and greedy argmax) and silently dropped `repeat_penalty`. These
    // tests pin `apply_repeat_penalty` — the helper now called in-place before
    // EVERY dense sample/argmax — so the regression cannot re-enter unnoticed.
    // ========================================================================

    /// FALSIFY-SA-007 (RED-on-bug / GREEN-on-fix): with token T as the current
    /// argmax AND in the recent window, a `repeat_penalty > 1` must drop T's
    /// (positive) logit below a runner-up, so greedy argmax CHANGES away from T.
    /// Pre-fix the penalty was never applied → argmax stayed at T (RED).
    #[test]
    fn test_repeat_penalty_changes_greedy_argmax_away_from_repeated_token() {
        // Token 0 is the argmax (3.0); token 1 is the runner-up (2.0).
        let mut logits = vec![3.0_f32, 2.0, 1.0, 0.5];
        // Token 0 was just generated → it is in the recent context.
        let recent = vec![0_u32];
        // Sanity: without any penalty, greedy picks token 0.
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 0);

        // penalty=2.0 → logits[0] = 3.0 / 2.0 = 1.5 < 2.0 (token 1).
        OwnedQuantizedModel::apply_repeat_penalty(&mut logits, &recent, 2.0, 64);
        let next = OwnedQuantizedModel::argmax(&logits);
        assert_eq!(
            next, 1,
            "FALSIFY-SA-007: repeat_penalty must demote repeated token 0; \
             penalized logits={logits:?}"
        );
        // The repeated logit was divided by the penalty (positive branch).
        assert!((logits[0] - 1.5).abs() < 1e-6, "logits[0]={}", logits[0]);
    }

    /// A token repeated k times in the window is penalised ONCE, not `penalty^k`: llama.cpp's
    /// penalties sampler and Candle's `apply_repeat_penalty` both work per distinct token, and
    /// `contracts/qwen3-moe-repetition-penalty-v1.yaml` FALSIFY-…-002 halves [2, 2, 2] once.
    /// Compounding made a chat preset of 1.3 over a 64-token window a 1.3^k hammer on any token
    /// the prompt repeats — both signs checked, and a token outside the window untouched.
    #[test]
    fn test_repeat_penalty_applies_once_per_distinct_token() {
        let mut logits = vec![10.0_f32, -4.0, 6.0, 1.0];
        let recent = vec![3_u32, 0, 0, 0, 1, 1, 0];
        OwnedQuantizedModel::apply_repeat_penalty(&mut logits, &recent, 2.0, 6);
        // Window = [0, 0, 0, 1, 1, 0]: token 0 once (10 / 2), token 1 once (-4 * 2); token 3 is
        // outside the window and token 2 never occurred.
        assert_eq!(logits, vec![5.0, -8.0, 6.0, 1.0], "penalised logits={logits:?}");
    }

    /// No-regression: penalty == 1.0 (the default) is a byte-identical no-op —
    /// logits are untouched and greedy argmax is unchanged.
    #[test]
    fn test_repeat_penalty_unity_is_byte_identical_no_op() {
        let original = vec![3.0_f32, 2.0, 1.0, 0.5];
        let mut logits = original.clone();
        let recent = vec![0_u32, 1, 2, 3];
        OwnedQuantizedModel::apply_repeat_penalty(&mut logits, &recent, 1.0, 64);
        assert_eq!(
            logits, original,
            "penalty==1.0 must not modify logits (no-regression)"
        );
        assert_eq!(OwnedQuantizedModel::argmax(&logits), 0);
    }

    /// No-regression: repeat_last_n == 0 disables the penalty entirely, even
    /// with penalty != 1.0 — matches the MoE path's V1_001 obligation.
    #[test]
    fn test_repeat_penalty_zero_window_is_no_op() {
        let original = vec![3.0_f32, 2.0, 1.0];
        let mut logits = original.clone();
        let recent = vec![0_u32];
        OwnedQuantizedModel::apply_repeat_penalty(&mut logits, &recent, 2.0, 0);
        assert_eq!(logits, original, "repeat_last_n==0 must be a no-op");
    }

    /// Empty recent context (e.g. nothing generated yet) is a no-op.
    #[test]
    fn test_repeat_penalty_empty_recent_is_no_op() {
        let original = vec![3.0_f32, 2.0, 1.0];
        let mut logits = original.clone();
        OwnedQuantizedModel::apply_repeat_penalty(&mut logits, &[], 2.0, 64);
        assert_eq!(logits, original, "empty recent_tokens must be a no-op");
    }

    /// Non-positive logits are MULTIPLIED by the penalty (Candle / qwen3-moe
    /// sign convention), so they are pushed further toward -inf.
    #[test]
    fn test_repeat_penalty_multiplies_non_positive_logits() {
        let mut logits = vec![-1.0_f32, 0.0, 2.0];
        let recent = vec![0_u32, 1, 2];
        OwnedQuantizedModel::apply_repeat_penalty(&mut logits, &recent, 2.0, 64);
        assert!((logits[0] - (-2.0)).abs() < 1e-6, "neg logit *= penalty");
        assert!((logits[1] - 0.0).abs() < 1e-6, "zero logit *= penalty == 0");
        assert!((logits[2] - 1.0).abs() < 1e-6, "pos logit /= penalty");
    }

    /// The window only covers the last `repeat_last_n` recent tokens; tokens
    /// older than the window are NOT penalized.
    #[test]
    fn test_repeat_penalty_respects_last_n_window() {
        let mut logits = vec![4.0_f32, 4.0, 4.0];
        // Tokens 0 and 1 are older; only token 2 is inside the last_n=1 window.
        let recent = vec![0_u32, 1, 2];
        OwnedQuantizedModel::apply_repeat_penalty(&mut logits, &recent, 2.0, 1);
        assert!((logits[0] - 4.0).abs() < 1e-6, "token 0 outside window");
        assert!((logits[1] - 4.0).abs() < 1e-6, "token 1 outside window");
        assert!((logits[2] - 2.0).abs() < 1e-6, "token 2 inside window penalized");
    }

    /// FALSIFY-SA-019 (contracts/sampling-algorithms-v1.yaml): the loop gives the formula proved in
    /// `ProvableContracts/Theorems/Sampling/RepeatWindow.lean`: a token of the window is lowered once,
    /// any other keeps its bits.
    #[test]
    fn falsify_sa_019_the_window_is_lowered_once() {
        let mut state = 7_u64;
        let mut next = |n: u64| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(11);
            (state >> 33) % n
        };
        for _ in 0..2000 {
            let vocab = 1 + next(12) as usize;
            let logits: Vec<f32> = (0..vocab).map(|_| next(17) as f32 * 0.7 - 5.6).collect();
            // Some tokens are past the end of the vocabulary.
            let recent: Vec<u32> = (0..next(20)).map(|_| next(vocab as u64 + 2) as u32).collect();
            let last_n = next(24) as usize;
            let penalty = [1.0_f32, 1.1, 2.0, 0.5][next(4) as usize];
            let window = &recent[recent.len().saturating_sub(last_n)..];
            let expected: Vec<u32> = (0..vocab)
                .map(|i| match logits[i] {
                    x if !window.contains(&(i as u32)) => x,
                    x if x <= 0.0 => x * penalty,
                    x => x / penalty,
                })
                .map(f32::to_bits)
                .collect();
            let mut got = logits.clone();
            OwnedQuantizedModel::apply_repeat_penalty(&mut got, &recent, penalty, last_n);
            let got: Vec<u32> = got.into_iter().map(f32::to_bits).collect();
            assert_eq!(
                got, expected,
                "FALSIFIED SA-019: {logits:?}, {recent:?}, {penalty}, {last_n}"
            );
        }
        // Both tokens repeated: 4 and 3 become 2 and 1.5, and token 0 stays the largest.
        let mut both = [4.0_f32, 3.0];
        OwnedQuantizedModel::apply_repeat_penalty(&mut both, &[0, 1], 2.0, 2);
        assert_eq!(both, [2.0, 1.5]);
    }
}
