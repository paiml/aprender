//! Honesty tests for `PruningCallback`: because a callback has no access to
//! model weights, both `on_train_begin` and `on_step_end` stop when enabled
//! and never advance `current_sparsity` or `last_prune_step`.

use super::PruningCallback;
use crate::prune::config::PruningConfig;
use crate::prune::schedule::PruningSchedule;
use crate::train::callback::{CallbackAction, CallbackContext, TrainerCallback};

fn schedule_config() -> PruningConfig {
    PruningConfig::default().with_schedule(PruningSchedule::Gradual {
        start_step: 10,
        end_step: 100,
        initial_sparsity: 0.0,
        final_sparsity: 0.5,
        frequency: 10,
    })
}

#[test]
fn enabled_callback_stops_on_begin_and_step_without_faking_sparsity() {
    let mut cb = PruningCallback::new(schedule_config());
    let mut ctx = CallbackContext::default();

    assert_eq!(cb.on_train_begin(&ctx), CallbackAction::Stop);

    // Even if a loop ignores on_train_begin and calls on_step_end,
    // on_step_end must stop and leave sparsity and last_prune_step untouched.
    for step in [10, 20, 50, 100] {
        ctx.global_step = step;
        assert_eq!(cb.on_step_end(&ctx), CallbackAction::Stop);
        assert_eq!(cb.current_sparsity(), 0.0);
        assert_eq!(cb.last_prune_step(), None);
        assert_eq!(cb.parameters_pruned(), 0);
        assert!(!cb.is_complete());
    }
}

#[test]
fn disabled_callback_continues_without_changing_sparsity() {
    let mut cb = PruningCallback::new(schedule_config());
    cb.set_enabled(false);
    let mut ctx = CallbackContext::default();

    assert_eq!(cb.on_train_begin(&ctx), CallbackAction::Continue);
    ctx.global_step = 50;
    assert_eq!(cb.on_step_end(&ctx), CallbackAction::Continue);
    assert_eq!(cb.current_sparsity(), 0.0);
    assert_eq!(cb.last_prune_step(), None);
}
