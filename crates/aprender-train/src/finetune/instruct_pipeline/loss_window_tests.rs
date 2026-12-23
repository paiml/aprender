//! Exact scored-token counts for `response_tokens_scored` (#6532).

use super::response_tokens_scored;

#[test]
fn response_tokens_scored_exact_counts() {
    // Full response fits inside max_seq_len.
    assert_eq!(response_tokens_scored(10, 5, 64), 5);
    assert_eq!(response_tokens_scored(1, 1, 2), 1);
    assert_eq!(response_tokens_scored(12, 1, 64), 1);

    // Partial response truncated at max_seq_len.
    assert_eq!(response_tokens_scored(10, 5, 12), 2);
    assert_eq!(response_tokens_scored(10, 5, 11), 1);

    // Prompt fills or exceeds the window: no response token survives.
    assert_eq!(response_tokens_scored(10, 5, 10), 0);
    assert_eq!(response_tokens_scored(20, 5, 10), 0);
    assert_eq!(response_tokens_scored(51, 11, 32), 0);

    // Window of 1 or 0 leaves no causal pair to score.
    assert_eq!(response_tokens_scored(0, 5, 1), 0);
    assert_eq!(response_tokens_scored(1, 1, 1), 0);
    assert_eq!(response_tokens_scored(5, 5, 1), 0);
    assert_eq!(response_tokens_scored(5, 5, 0), 0);

    // Empty prompt, empty response, and both empty.
    assert_eq!(response_tokens_scored(0, 5, 64), 4);
    assert_eq!(response_tokens_scored(0, 2, 2), 1);
    assert_eq!(response_tokens_scored(0, 1, 64), 0);
    assert_eq!(response_tokens_scored(10, 0, 64), 0);
    assert_eq!(response_tokens_scored(0, 0, 64), 0);
    assert_eq!(response_tokens_scored(0, 0, 1), 0);
    assert_eq!(response_tokens_scored(0, 0, 0), 0);

    // Overflow guard on huge prompt_len.
    assert_eq!(response_tokens_scored(usize::MAX, 1, 16), 0);
}
