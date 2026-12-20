use super::*;
use presentar_widgets::Button;

fn on_tick(ts: u64) -> Box<dyn Any + Send> {
    Box::new(ts)
}

fn on_frame(ts: f64) -> Box<dyn Any + Send> {
    Box::new(ts)
}

#[test]
fn set_animating_emits_frame_ticks_and_clears_on_disable_even_after_repaint() {
    let mut mounted = Mounted::new(Box::new(Button::new("ok")), 200.0, 100.0);
    mounted.set_animating(true);
    for _ in 0..3 {
        assert!(matches!(mounted.frame(), Frame::Painted(_)));
    }
    let ticks: Vec<f64> = mounted
        .take_messages()
        .into_iter()
        .filter_map(|m| m.downcast_ref::<FrameTick>().map(|t| t.0))
        .collect();
    assert_eq!(ticks, vec![16.0, 32.0, 48.0]);

    // Disabling animation clears subscriptions; even a forced repaint must emit 0 FrameTicks.
    mounted.set_animating(false);
    assert_eq!(mounted.frame(), Frame::Idle);
    mounted.request_repaint();
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert!(mounted.take_messages().is_empty());
}

#[test]
fn late_installed_interval_anchors_clock_and_tick_and_drain_prevents_backlog() {
    let mut mounted = Mounted::new(Box::new(Button::new("ok")), 200.0, 100.0);
    // Simulate a page running for 5 minutes (300_000 ms) before installing an interval.
    assert!(matches!(mounted.frame_at(300_000), Frame::Painted(_)));

    mounted.set_subscriptions(Subscription::batch([
        Subscription::interval(1, 50, on_tick).expect("50ms"),
        Subscription::animation_frame(2, on_frame),
    ]));

    // First frame after late install anchors at 300_016 without tripping the 1024 burst cap.
    let mut seen_ticks = Vec::new();
    let mut seen_frames = Vec::new();
    let frame1 = mounted.tick_and_drain(300_016, |_, msg| {
        if let Some(&t) = msg.downcast_ref::<u64>() {
            seen_ticks.push(t);
        } else if let Some(&f) = msg.downcast_ref::<f64>() {
            seen_frames.push(f);
        }
    });
    assert!(matches!(frame1, Frame::Painted(_)));
    assert!(seen_ticks.is_empty());
    assert_eq!(seen_frames, vec![300_016.0]);
    // Drain guarantee: no backlog remains in mounted.messages after tick_and_drain.
    assert!(mounted.take_messages().is_empty());

    // Subsequent frame at +100 ms fires the 50 ms interval ticks cleanly.
    let frame2 = mounted.tick_and_drain(300_116, |_, msg| {
        if let Some(&t) = msg.downcast_ref::<u64>() {
            seen_ticks.push(t);
        } else if let Some(&f) = msg.downcast_ref::<f64>() {
            seen_frames.push(f);
        }
    });
    assert!(matches!(frame2, Frame::Painted(_)));
    assert_eq!(seen_ticks, vec![300_050, 300_100]);
    assert_eq!(seen_frames, vec![300_016.0, 300_116.0]);
    assert!(mounted.take_messages().is_empty());

    // Passing Subscription::None stops animation (no stuck animating=true).
    mounted.set_subscriptions(Subscription::None);
    assert_eq!(mounted.frame(), Frame::Idle);
    mounted.request_repaint();
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert!(mounted.take_messages().is_empty());
}

#[test]
fn invalid_subscription_blocks_frame_and_emits_no_messages() {
    let mut mounted = Mounted::new(Box::new(Button::new("ok")), 200.0, 100.0);
    mounted.set_subscriptions(Subscription::Interval {
        id: 3,
        period_ms: 0,
        on_tick,
    });
    assert!(matches!(
        mounted.frame(),
        Frame::Blocked(ref why) if why.contains("period_ms must be > 0")
    ));
    assert!(mounted.take_messages().is_empty());
}
