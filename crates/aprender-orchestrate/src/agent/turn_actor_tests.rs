use super::*;

#[test]
fn full_lifecycle_idle_active_completed_idle_and_model_switch() {
    let mut actor = TurnActor::new();
    assert!(actor.allow_model_switch(true).is_ok());
    assert_eq!(actor.allow_model_switch(false), Err(TurnActorError::NotQuiescent));

    let (epoch, turn_id) = actor.begin_turn().expect("begin");
    assert_eq!((epoch, turn_id), (1, 1));
    assert_eq!(actor.allow_model_switch(true), Err(TurnActorError::NotQuiescent));

    actor.register_intent(epoch, "c1").expect("intent");
    assert!(matches!(
        actor.complete_turn(epoch),
        Err(TurnActorError::UnresolvedIntents(ref ids)) if ids == &vec!["c1".to_string()]
    ));

    assert_eq!(actor.complete_intent(epoch, "c1"), CompletionRoute::ActiveAccepted);
    actor.complete_turn(epoch).expect("complete");
    assert!(matches!(actor.state(), TurnActorState::Completed { epoch: 1, turn_id: 1 }));
    assert!(actor.begin_turn().is_err());

    actor.return_to_idle().expect("idle");
    assert_eq!(actor.state(), &TurnActorState::Idle);
    assert!(actor.allow_model_switch(true).is_ok());
}

#[test]
fn stale_completion_routes_to_audit_instead_of_silent_drop() {
    let mut actor = TurnActor::new();
    let (e1, _) = actor.begin_turn().expect("e1");
    actor.complete_turn(e1).expect("complete");
    actor.return_to_idle().expect("idle");
    let (e2, _) = actor.begin_turn().expect("e2");
    assert_eq!(e2, 2);
    assert_eq!(
        actor.complete_intent(e1, "late_call"),
        CompletionRoute::RecordStaleAudit { original_epoch: 1 }
    );
    assert_eq!(actor.commit_event(e1), CommitVerdict::StaleDropped);
    assert_eq!(actor.commit_event(e2), CommitVerdict::Accepted);
}

#[test]
fn rejects_duplicate_and_unknown_intents_and_stale_epochs() {
    let mut actor = TurnActor::new();
    assert_eq!(actor.register_intent(1, "c1"), Err(TurnActorError::NotActive));
    assert_eq!(actor.complete_turn(1), Err(TurnActorError::NotActive));
    assert_eq!(
        actor.poison_turn(1, PoisonReason::Interrupted("boom".to_string())),
        Err(TurnActorError::NotActive)
    );

    let (e1, _) = actor.begin_turn().expect("e1");
    actor.register_intent(e1, "c1").expect("first");
    assert_eq!(
        actor.register_intent(e1, "c1"),
        Err(TurnActorError::DuplicateIntent("c1".to_string()))
    );
    assert_eq!(
        actor.register_intent(e1 + 1, "c2"),
        Err(TurnActorError::StaleEpoch { expected: e1, got: e1 + 1 })
    );
    assert_eq!(
        actor.complete_turn(e1 + 1),
        Err(TurnActorError::StaleEpoch { expected: e1, got: e1 + 1 })
    );
    assert_eq!(
        actor.poison_turn(e1 + 1, PoisonReason::Interrupted("wrong".to_string())),
        Err(TurnActorError::StaleEpoch { expected: e1, got: e1 + 1 })
    );

    // Unknown and already-completed active-epoch intents MUST NOT return ActiveAccepted.
    assert_eq!(actor.complete_intent(e1, "unknown"), CompletionRoute::UnknownOrDuplicateRejected);
    assert_eq!(actor.complete_intent(e1, "c1"), CompletionRoute::ActiveAccepted);
    assert_eq!(actor.complete_intent(e1, "c1"), CompletionRoute::UnknownOrDuplicateRejected);
}

#[test]
fn poison_turn_surfaces_poisoned_error_on_all_active_operations() {
    let mut actor = TurnActor::new();
    let (e1, _) = actor.begin_turn().expect("e1");
    let reason = PoisonReason::Interrupted("panic".to_string());
    actor.poison_turn(e1, reason.clone()).expect("poison");

    assert_eq!(actor.register_intent(e1, "c1"), Err(TurnActorError::Poisoned(reason.clone())));
    assert_eq!(actor.complete_turn(e1), Err(TurnActorError::Poisoned(reason.clone())));
    assert_eq!(
        actor.poison_turn(e1, reason.clone()),
        Err(TurnActorError::Poisoned(reason.clone()))
    );
    assert_eq!(actor.return_to_idle(), Err(TurnActorError::Poisoned(reason.clone())));
    assert_eq!(actor.allow_model_switch(true), Err(TurnActorError::Poisoned(reason)));
}

#[test]
fn recovered_multi_intents_preserve_all_ids_and_overflow_fails_closed() {
    let mut actor = TurnActor::from_recovered(4, 4, &["call_b".to_string(), "call_a".to_string()])
        .expect("recover");
    assert_eq!(actor.pending_intent_count(), 2);
    assert_eq!(
        actor.pending_intents().iter().cloned().collect::<Vec<_>>(),
        vec!["call_a".to_string(), "call_b".to_string()]
    );
    assert!(matches!(
        actor.state(),
        TurnActorState::Poisoned {
            epoch: 4,
            turn_id: 4,
            reason: PoisonReason::UnreconciledToolIntents { ref tool_call_ids },
        } if tool_call_ids == &vec!["call_a".to_string(), "call_b".to_string()]
    ));
    assert!(matches!(actor.begin_turn(), Err(TurnActorError::Poisoned(_))));
    assert!(matches!(actor.allow_model_switch(true), Err(TurnActorError::Poisoned(_))));

    actor.reconcile().expect("reconcile");
    assert!(actor.pending_intents().is_empty());
    let (epoch, turn_id) = actor.begin_turn().expect("next turn");
    assert_eq!((epoch, turn_id), (5, 5));

    // Counter overflow in from_recovered and begin_turn MUST fail closed.
    assert_eq!(
        TurnActor::from_recovered(u64::MAX, 1, &[]).unwrap_err(),
        TurnActorError::CounterOverflow { kind: "epoch" }
    );
    assert_eq!(
        TurnActor::from_recovered(1, u64::MAX, &[]).unwrap_err(),
        TurnActorError::CounterOverflow { kind: "turn_id" }
    );
    let mut maxed = TurnActor::from_recovered(u64::MAX - 1, 1, &[]).expect("near max");
    assert_eq!(maxed.begin_turn(), Err(TurnActorError::CounterOverflow { kind: "epoch" }));
}
