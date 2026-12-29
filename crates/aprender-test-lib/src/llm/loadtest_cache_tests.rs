//! `cached_prompt_tokens_total`: a sum of what the server reported, or absent.

use super::*;

/// The cached tokens are summed only when every request reported them.
#[test]
fn cached_prompt_tokens_are_a_sum_or_absent_never_a_guess() {
    let record = |cached| RequestRecord {
        success: true,
        prompt_tokens: 20,
        cached_prompt_tokens: cached,
        ..failed_record()
    };
    let total = |records: &[RequestRecord]| {
        aggregate_results(records, 1.0, "t", 1, None, None, None, None).cached_prompt_tokens_total
    };
    assert_eq!(total(&[record(Some(3)), record(Some(4))]), Some(7));
    assert_eq!(total(&[record(Some(0))]), Some(0));
    assert_eq!(total(&[record(Some(3)), record(None)]), None);
    assert_eq!(total(&[record(Some(3)), failed_record()]), Some(3));
    assert_eq!(total(&[]), None);
}
