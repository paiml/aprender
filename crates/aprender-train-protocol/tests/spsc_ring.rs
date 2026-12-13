use aprender_train_protocol::{
    spsc_ring, spsc_ring_typed, AndonCode, InlineStr, JobStatus, RingFull, SequencedTrainEvent,
    SpscConsumer, SpscProducer, TrainEventPayload, RING_CAPACITY,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

fn make_event(seq_id: u64) -> SequencedTrainEvent {
    SequencedTrainEvent {
        seq_id,
        timestamp_unix_ms: 1_700_000_000_000 + seq_id,
        payload: TrainEventPayload::StateChanged {
            from: JobStatus::Queued,
            to: JobStatus::Running,
        },
    }
}

#[test]
fn f_wal_005_stalled_consumer_drops_904_of_5000_and_drains_4096_fifo() {
    assert_eq!(RING_CAPACITY, 4096);
    let (mut prod, mut cons): (SpscProducer, SpscConsumer) = spsc_ring();
    assert_eq!(prod.capacity(), 4096);
    assert_eq!(cons.capacity(), 4096);
    assert!(cons.try_pop().is_none());

    let mut ok_count = 0usize;
    let mut err_count = 0usize;
    for seq in 0..5_000u64 {
        match prod.try_push(make_event(seq)) {
            Ok(()) => ok_count += 1,
            Err(full) => {
                assert_eq!(full.into_inner().seq_id, seq);
                err_count += 1;
            }
        }
    }
    assert_eq!(ok_count, 4096);
    assert_eq!(err_count, 904);
    assert_eq!(prod.dropped(), 904);
    assert_eq!(cons.dropped(), 904);

    // Drain all 4096 events in strict FIFO order.
    let mut drained = Vec::with_capacity(4096);
    while let Some(ev) = cons.try_pop() {
        drained.push(ev.seq_id);
    }
    assert_eq!(drained.len(), 4096);
    for (idx, &seq) in drained.iter().enumerate() {
        assert_eq!(seq, idx as u64);
    }
    assert!(cons.try_pop().is_none());

    // Mux drains dropped counter into one TelemetryOverflow Andon alert and resets to 0.
    let dropped = cons.take_dropped();
    assert_eq!(dropped, 904);
    assert_eq!(cons.take_dropped(), 0);
    assert_eq!(prod.dropped(), 0);

    let overflow_alert = SequencedTrainEvent {
        seq_id: 5000,
        timestamp_unix_ms: 1_700_000_005_000,
        payload: TrainEventPayload::AndonAlert {
            code: AndonCode::TelemetryOverflow,
            message: InlineStr::from_trunc(&format!("dropped {dropped} telemetry events")),
        },
    };
    assert!(prod.try_push(overflow_alert).is_ok());
    let popped = cons.try_pop().expect("overflow event present");
    assert_eq!(popped.seq_id, 5000);
}

#[test]
fn spsc_ring_cross_thread_wraparound_preserves_fifo_order() {
    let (mut prod, mut cons) = spsc_ring();
    let total = (RING_CAPACITY * 4) as u64;

    let handle = std::thread::spawn(move || {
        for seq in 0..total {
            let mut ev = make_event(seq);
            while let Err(RingFull(returned)) = prod.try_push(ev) {
                ev = returned;
                std::thread::yield_now();
            }
        }
    });

    let mut received = 0u64;
    while received < total {
        if let Some(ev) = cons.try_pop() {
            assert_eq!(ev.seq_id, received);
            received += 1;
        } else {
            std::thread::yield_now();
        }
    }
    handle.join().expect("producer thread joined");
    assert!(cons.try_pop().is_none());
}

struct DropTracker {
    drops: Arc<AtomicUsize>,
    id: usize,
}

impl Drop for DropTracker {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn spsc_ring_drops_unread_initialized_items_including_wraparound() {
    let drops = Arc::new(AtomicUsize::new(0));

    // Empty ring drop performs zero drops.
    {
        let (_prod, _cons) = spsc_ring_typed::<DropTracker>();
    }
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // Partial unread drop: push 100, pop 37, leave 63 unread.
    {
        let (mut prod, mut cons) = spsc_ring_typed::<DropTracker>();
        for id in 0..100 {
            assert!(prod
                .try_push(DropTracker {
                    drops: Arc::clone(&drops),
                    id,
                })
                .is_ok());
        }
        for id in 0..37 {
            let item = cons.try_pop().expect("item present");
            assert_eq!(item.id, id);
        }
        assert_eq!(drops.load(Ordering::Relaxed), 37);
    }
    assert_eq!(drops.load(Ordering::Relaxed), 100);

    // Wrapped-around unread drop: fill 4096, pop 3000, push 2000 (wraps past slot 0).
    let wrap_drops = Arc::new(AtomicUsize::new(0));
    {
        let (mut prod, mut cons) = spsc_ring_typed::<DropTracker>();
        for id in 0..RING_CAPACITY {
            assert!(prod
                .try_push(DropTracker {
                    drops: Arc::clone(&wrap_drops),
                    id,
                })
                .is_ok());
        }
        for id in 0..3000 {
            let item = cons.try_pop().expect("item present");
            assert_eq!(item.id, id);
        }
        assert_eq!(wrap_drops.load(Ordering::Relaxed), 3000);
        for id in 0..2000 {
            assert!(prod
                .try_push(DropTracker {
                    drops: Arc::clone(&wrap_drops),
                    id: RING_CAPACITY + id,
                })
                .is_ok());
        }
    }
    assert_eq!(wrap_drops.load(Ordering::Relaxed), RING_CAPACITY + 2000);

    // Completely full 4096-item unread ring drop (tail == head + RING_CAPACITY).
    let full_drops = Arc::new(AtomicUsize::new(0));
    {
        let (mut prod, _cons) = spsc_ring_typed::<DropTracker>();
        for id in 0..RING_CAPACITY {
            assert!(prod
                .try_push(DropTracker {
                    drops: Arc::clone(&full_drops),
                    id,
                })
                .is_ok());
        }
    }
    assert_eq!(full_drops.load(Ordering::Relaxed), RING_CAPACITY);

    // Send + !Sync element type transfers cleanly across threads.
    let (mut prod, mut cons) = spsc_ring_typed::<core::cell::Cell<usize>>();
    let handle = std::thread::spawn(move || {
        assert!(prod.try_push(core::cell::Cell::new(42)).is_ok());
    });
    handle.join().expect("send+!sync thread joined");
    assert_eq!(cons.try_pop().expect("cell present").get(), 42);
}
