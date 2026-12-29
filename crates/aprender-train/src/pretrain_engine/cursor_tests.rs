use proptest::prelude::*;

use super::*;

proptest! {
    #[test]
    fn pv_pretrain_001_cursor_resume_bijection(
        shard_count in 1u64..16,
        tokens_per_shard in 8u64..512,
        m in 0u64..4096,
        n in 0u64..4096,
        seed in any::<u64>(),
    ) {
        let spec = ShardSpec::new(shard_count, tokens_per_shard).unwrap();
        let c0 = PretrainCursor::initial(seed);
        let c_m = spec.advance(&c0, m).unwrap();
        let c_mn_split = spec.advance(&c_m, n).unwrap();
        let c_mn_cont = spec.advance(&c0, m + n).unwrap();
        prop_assert_eq!(c_mn_split, c_mn_cont);
        let lin = spec.to_linear(&c_m).unwrap();
        prop_assert_eq!(spec.of_linear(lin, c_m.stage_idx, c_m.rng_state), c_m);
    }
}

#[test]
fn xoshiro_rejects_all_zero_state() {
    assert!(Xoshiro256PlusPlus::try_from_state([0; 4]).is_err());
    let spec = ShardSpec::new(2, 16).unwrap();
    let bad_cursor =
        PretrainCursor { stage_idx: 0, epoch: 0, shard_idx: 0, token_offset: 0, rng_state: [0; 4] };
    assert!(!spec.is_valid(&bad_cursor));
    assert!(spec.to_linear(&bad_cursor).is_err());
}
