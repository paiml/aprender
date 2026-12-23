use super::*;

#[test]
fn test_progressive_distillation_ends_exactly_at_target() {
    for (start, target) in [(64, 4), (8, 4), (6, 4), (5, 2), (100, 7), (2, 1)] {
        let mut pd = ProgressiveDistillation::new(start, target, 1.0);
        let mut steps = 0;
        while pd.should_halve() && steps < 64 {
            pd.halve_steps();
            steps += 1;
            assert!(pd.current_steps() >= target, "{start}->{target} went below");
        }
        assert_eq!(pd.current_steps(), target, "{start}->{target}");
        pd.halve_steps();
        assert_eq!(
            pd.current_steps(),
            target,
            "{start}->{target} after the end"
        );
    }
}
