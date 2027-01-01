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
fn recovered_interrupted_intents_poison_actor_until_reconciled() {
    let mut actor = TurnActor::from_recovered(4, 4, &["call_crash".to_string()]);
    assert!(matches!(
        actor.state(),
        TurnActorState::Poisoned {
            epoch: 4,
            turn_id: 4,
            reason: PoisonReason::UnreconciledToolIntent { ref tool_call_id },
        } if tool_call_id == "call_crash"
    ));
    assert!(actor.begin_turn().is_err());
    assert!(actor.allow_model_switch(true).is_err());

    actor.reconcile().expect("reconcile");
    let (epoch, turn_id) = actor.begin_turn().expect("next turn");
    assert_eq!((epoch, turn_id), (5, 5));
}
