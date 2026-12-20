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
fn set_subscriptions_none_stops_animation_and_frame_at_uses_real_timestamp() {
    let mut mounted = Mounted::new(Box::new(Button::new("ok")), 200.0, 100.0);
    mounted.set_subscriptions(Subscription::batch([
        Subscription::interval(1, 50, on_tick).expect("50ms"),
        Subscription::animation_frame(2, on_frame),
    ]));
    assert!(matches!(mounted.frame_at(100), Frame::Painted(_)));
    let msgs = mounted.take_messages();
    assert_eq!(msgs.len(), 3);
    assert_eq!(msgs[0].downcast_ref::<u64>(), Some(&50));
    assert_eq!(msgs[1].downcast_ref::<u64>(), Some(&100));
    assert_eq!(msgs[2].downcast_ref::<f64>(), Some(&100.0));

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
