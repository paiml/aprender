use aprender_train_protocol::{
    Interrupter, JobStateMachine, JobStatus, TransitionError, ALLOWED_TRANSITIONS,
};
use std::collections::BTreeSet;
use std::sync::Arc;

#[test]
fn legal_lifecycle_transitions_succeed_and_exhaustively_match_table() {
    let expected_legal: BTreeSet<(u8, u8)> = [
        (JobStatus::Validating, JobStatus::Planned),
        (JobStatus::Validating, JobStatus::Failed),
        (JobStatus::Validating, JobStatus::Cancelled),
        (JobStatus::Planned, JobStatus::Queued),
        (JobStatus::Planned, JobStatus::Failed),
        (JobStatus::Planned, JobStatus::Cancelled),
        (JobStatus::Queued, JobStatus::Running),
        (JobStatus::Queued, JobStatus::Failed),
        (JobStatus::Queued, JobStatus::Cancelled),
        (JobStatus::Running, JobStatus::Cancelling),
        (JobStatus::Running, JobStatus::Succeeded),
        (JobStatus::Running, JobStatus::Failed),
        (JobStatus::Running, JobStatus::Cancelled),
        (JobStatus::Cancelling, JobStatus::Cancelled),
        (JobStatus::Cancelling, JobStatus::Failed),
    ]
    .into_iter()
    .map(|(f, t)| (f as u8, t as u8))
    .collect();

    let table_set: BTreeSet<(u8, u8)> = ALLOWED_TRANSITIONS
        .iter()
        .map(|&(f, t)| (f as u8, t as u8))
        .collect();
    assert_eq!(table_set, expected_legal);
    assert_eq!(ALLOWED_TRANSITIONS.len(), expected_legal.len());

    // Exhaustively check all 8 x 8 = 64 pairs.
    for &from in &JobStatus::ALL {
        for &to in &JobStatus::ALL {
            let is_legal = expected_legal.contains(&(from as u8, to as u8));
            assert_eq!(
                from.can_transition_to(to),
                is_legal,
                "transition {from:?} -> {to:?}"
            );
            let res = from.transition(to);
            if is_legal {
                assert_eq!(res, Ok(to));
            } else {
                assert_eq!(res, Err(TransitionError { from, to }));
            }
        }
    }
}

#[test]
fn illegal_transitions_fail_closed_without_mutating_state_machine() {
    // Happy path: Validating -> Planned -> Queued -> Running -> Succeeded.
    let mut sm = JobStateMachine::new();
    assert_eq!(sm.status(), JobStatus::Validating);
    assert!(!sm.is_terminal());

    // Self-loop, skipped state, and backward jumps rejected without mutating state.
    for bad in [
        JobStatus::Validating,
        JobStatus::Queued,
        JobStatus::Running,
        JobStatus::Cancelling,
        JobStatus::Succeeded,
    ] {
        assert_eq!(
            sm.transition(bad),
            Err(TransitionError {
                from: JobStatus::Validating,
                to: bad,
            })
        );
        assert_eq!(sm.status(), JobStatus::Validating);
    }

    assert_eq!(sm.transition(JobStatus::Planned), Ok(JobStatus::Planned));
    assert!(sm.transition(JobStatus::Validating).is_err());
    assert!(sm.transition(JobStatus::Running).is_err());
    assert_eq!(sm.status(), JobStatus::Planned);

    assert_eq!(sm.transition(JobStatus::Queued), Ok(JobStatus::Queued));
    assert!(sm.transition(JobStatus::Planned).is_err());
    assert!(sm.transition(JobStatus::Succeeded).is_err());
    assert_eq!(sm.status(), JobStatus::Queued);

    assert_eq!(sm.transition(JobStatus::Running), Ok(JobStatus::Running));
    assert!(sm.transition(JobStatus::Queued).is_err());
    assert!(sm.transition(JobStatus::Running).is_err());

    assert_eq!(
        sm.transition(JobStatus::Succeeded),
        Ok(JobStatus::Succeeded)
    );
    assert!(sm.is_terminal());

    // Terminal states reject every outgoing transition, including self-loops.
    for &terminal in &[
        JobStatus::Succeeded,
        JobStatus::Failed,
        JobStatus::Cancelled,
    ] {
        assert!(terminal.is_terminal());
        let mut tsm = JobStateMachine::with_status(terminal);
        for &next in &JobStatus::ALL {
            assert_eq!(
                tsm.transition(next),
                Err(TransitionError {
                    from: terminal,
                    to: next,
                })
            );
            assert_eq!(tsm.status(), terminal);
        }
    }

    // Graceful cancel path: Running -> Cancelling -> Cancelled.
    let mut cancel_sm = JobStateMachine::with_status(JobStatus::Running);
    assert_eq!(
        cancel_sm.transition(JobStatus::Cancelling),
        Ok(JobStatus::Cancelling)
    );
    assert!(!cancel_sm.is_terminal());
    assert!(cancel_sm.transition(JobStatus::Running).is_err());
    assert!(cancel_sm.transition(JobStatus::Succeeded).is_err());
    assert_eq!(
        cancel_sm.transition(JobStatus::Cancelled),
        Ok(JobStatus::Cancelled)
    );
    assert!(cancel_sm.is_terminal());

    // OpenAI 8 -> 6 status mapping.
    assert_eq!(JobStatus::Validating.openai_status(), "validating_files");
    assert_eq!(JobStatus::Planned.openai_status(), "queued");
    assert_eq!(JobStatus::Queued.openai_status(), "queued");
    assert_eq!(JobStatus::Running.openai_status(), "running");
    assert_eq!(JobStatus::Cancelling.openai_status(), "running");
    assert_eq!(JobStatus::Succeeded.openai_status(), "succeeded");
    assert_eq!(JobStatus::Failed.openai_status(), "failed");
    assert_eq!(JobStatus::Cancelled.openai_status(), "cancelled");
}

#[test]
fn f_proto_004_checkpoint_request_fires_exactly_once_over_100_steps() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Interrupter>();

    let interrupter = Interrupter::new();
    assert!(!interrupter.should_stop());
    assert!(!interrupter.take_checkpoint_request());

    // F-PROTO-004: call request_checkpoint() once, step 100 times -> fires exactly once (step 0).
    interrupter.request_checkpoint();
    let mut fired_steps = Vec::new();
    for step in 0..100 {
        if interrupter.take_checkpoint_request() {
            fired_steps.push(step);
        }
    }
    assert_eq!(fired_steps, vec![0]);

    // A second request fires once again, then clears.
    interrupter.request_checkpoint();
    assert!(interrupter.take_checkpoint_request());
    assert!(!interrupter.take_checkpoint_request());

    // Stop flag persists across reads until reset.
    let shared = Arc::new(Interrupter::default());
    let writer = Arc::clone(&shared);
    let handle = std::thread::spawn(move || {
        writer.request_stop();
    });
    handle.join().expect("thread joined");
    assert!(shared.should_stop());
    assert!(shared.should_stop());
    shared.reset();
    assert!(!shared.should_stop());
    assert!(!shared.take_checkpoint_request());

    // Cache-padded fields sit on distinct cache lines (2x CachePadded alignment).
    let expected_align = if cfg!(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "arm64ec",
        target_arch = "powerpc64"
    )) {
        128
    } else {
        64
    };
    assert_eq!(core::mem::align_of::<Interrupter>(), expected_align);
    assert_eq!(core::mem::size_of::<Interrupter>(), expected_align * 2);
}
