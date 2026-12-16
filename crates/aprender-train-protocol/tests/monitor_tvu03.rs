//! Tests for `TrainingMonitorState` deterministic WAL reduction (`TVU-03`, `#8662`).

use aprender_train_protocol::{
    AndonCode, GpuTelemetry, InlineStr, JobStatus, MetricF32, SequencedTrainEvent, Sha256Digest,
    TrainEventPayload, TrainingMonitorState, WalError,
};

#[test]
fn reduces_full_training_stream_deterministically() {
    let events = vec![
        SequencedTrainEvent {
            seq_id: 1,
            timestamp_unix_ms: 1000,
            payload: TrainEventPayload::StateChanged {
                from: JobStatus::Queued,
                to: JobStatus::Running,
            },
        },
        SequencedTrainEvent {
            seq_id: 2,
            timestamp_unix_ms: 2000,
            payload: TrainEventPayload::StepMetrics {
                step: 10,
                epoch: 1,
                train_loss: MetricF32(0.85),
                lr: MetricF32(2e-4),
                grad_norm: MetricF32(1.2),
                tokens_per_sec: MetricF32(420.0),
            },
        },
        SequencedTrainEvent {
            seq_id: 3,
            timestamp_unix_ms: 2500,
            payload: TrainEventPayload::GpuTelemetry(GpuTelemetry {
                util_pct: 95,
                temp_c: 68,
                power_w: 310,
                vram_used_mib: 18_432,
                vram_total_mib: 24_576,
            }),
        },
        SequencedTrainEvent {
            seq_id: 4,
            timestamp_unix_ms: 3000,
            payload: TrainEventPayload::AndonAlert {
                code: AndonCode::LossDivergence,
                message: InlineStr::from_trunc("loss spike"),
            },
        },
        SequencedTrainEvent {
            seq_id: 5,
            timestamp_unix_ms: 3500,
            payload: TrainEventPayload::CheckpointSaved {
                step: 10,
                sha256: Sha256Digest([7u8; 32]),
                path: InlineStr::from_trunc("ckpt-10.apr"),
            },
        },
    ];
    let st = TrainingMonitorState::from_events(&events).expect("reduce");
    assert_eq!(st.status, JobStatus::Running);
    assert_eq!(st.step, 10);
    assert_eq!(st.epoch, 1);
    assert_eq!(st.train_loss, Some(MetricF32(0.85)));
    assert_eq!(st.tokens_per_sec, Some(MetricF32(420.0)));
    assert_eq!(st.gpu.expect("gpu").vram_used_mib, 18_432);
    assert_eq!(st.andon_alerts, vec![AndonCode::LossDivergence]);
    assert_eq!(st.last_checkpoint_step, Some(10));
    assert_eq!(st.events_applied, 5);
}

#[test]
fn refuses_non_monotonic_seq_id() {
    let mut st = TrainingMonitorState::default();
    let e1 = SequencedTrainEvent {
        seq_id: 5,
        timestamp_unix_ms: 1000,
        payload: TrainEventPayload::StateChanged {
            from: JobStatus::Queued,
            to: JobStatus::Running,
        },
    };
    let e2 = SequencedTrainEvent {
        seq_id: 5,
        timestamp_unix_ms: 1001,
        payload: TrainEventPayload::StateChanged {
            from: JobStatus::Running,
            to: JobStatus::Succeeded,
        },
    };
    st.apply(&e1).expect("first");
    assert!(matches!(
        st.apply(&e2),
        Err(WalError::NonMonotonicSeq(5, 5))
    ));
}
