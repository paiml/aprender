use super::*;
use presentar_core::widget::LayoutResult;
use presentar_core::{
    Brick, BrickAssertion, BrickBudget, BrickVerification, Canvas, Color, MouseButton, Point,
    TypeId,
};
use presentar_widgets::Column;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::Duration;

struct CountingLeaf {
    layouts: Arc<AtomicUsize>,
    bounds: Rect,
    grow_on_hover: bool,
    grow_on_any_move: bool,
    grow_on_resize: bool,
    grow_on_mousedown: bool,
    emit_on_mousemove: bool,
    hovered: bool,
    extra_w: Arc<AtomicUsize>,
}

impl CountingLeaf {
    fn new(layouts: Arc<AtomicUsize>, grow_on_hover: bool) -> Self {
        Self {
            layouts,
            bounds: Rect::default(),
            grow_on_hover,
            grow_on_any_move: false,
            grow_on_resize: false,
            grow_on_mousedown: false,
            emit_on_mousemove: false,
            hovered: false,
            extra_w: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Brick for CountingLeaf {
    fn brick_name(&self) -> &'static str {
        "CountingLeaf"
    }
    fn assertions(&self) -> &[BrickAssertion] {
        &[]
    }
    fn budget(&self) -> BrickBudget {
        BrickBudget::uniform(16)
    }
    fn verify(&self) -> BrickVerification {
        BrickVerification {
            passed: Vec::new(),
            failed: Vec::new(),
            verification_time: Duration::ZERO,
        }
    }
    fn to_html(&self) -> String {
        String::new()
    }
    fn to_css(&self) -> String {
        String::new()
    }
}

impl Widget for CountingLeaf {
    fn type_id(&self) -> TypeId {
        TypeId::of::<Self>()
    }
    fn measure(&self, constraints: Constraints) -> Size {
        let base = if self.hovered && (self.grow_on_hover || self.grow_on_any_move) {
            80.0
        } else {
            40.0
        };
        let extra = self.extra_w.load(Ordering::SeqCst) as f32;
        constraints.constrain(Size::new(base + extra, 20.0))
    }
    fn layout(&mut self, bounds: Rect) -> LayoutResult {
        self.layouts.fetch_add(1, Ordering::SeqCst);
        self.bounds = bounds;
        LayoutResult {
            size: bounds.size(),
        }
    }
    fn paint(&self, canvas: &mut dyn Canvas) {
        canvas.fill_rect(self.bounds, Color::WHITE);
    }
    fn event(&mut self, event: &Event) -> Option<Box<dyn Any + Send>> {
        match event {
            Event::MouseMove { position } => {
                self.hovered = self.grow_on_any_move || self.bounds.contains_point(position);
                if self.emit_on_mousemove {
                    return Some(Box::new(()));
                }
            }
            Event::MouseDown { .. } if self.grow_on_mousedown => {
                self.extra_w.store(30, Ordering::SeqCst);
            }
            Event::Resize { .. } if self.grow_on_resize => {
                self.extra_w.store(50, Ordering::SeqCst);
            }
            _ => {}
        }
        None
    }
    fn children(&self) -> &[Box<dyn Widget>] {
        &[]
    }
    fn children_mut(&mut self) -> &mut [Box<dyn Widget>] {
        &mut []
    }
    fn bounds(&self) -> Rect {
        self.bounds
    }
}

#[test]
fn clean_mousemove_skips_relayout_for_untouched_siblings() {
    let sibling_a = Arc::new(AtomicUsize::new(0));
    let sibling_b = Arc::new(AtomicUsize::new(0));
    let tree = Column::new()
        .child(CountingLeaf::new(Arc::clone(&sibling_a), false))
        .child(CountingLeaf::new(Arc::clone(&sibling_b), false));
    let mut mounted = Mounted::new(Box::new(tree), 400.0, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(sibling_a.load(Ordering::SeqCst), 1);
    assert_eq!(sibling_b.load(Ordering::SeqCst), 1);

    for x in 1..=5 {
        assert!(!mounted.dispatch(&Event::MouseMove {
            position: Point::new(x as f32, 5.0),
        }));
        assert_eq!(mounted.tracker.dirty_count(), 0);
        assert!(matches!(mounted.frame(), Frame::Painted(_)));
    }
    assert_eq!(sibling_a.load(Ordering::SeqCst), 1);
    assert_eq!(sibling_b.load(Ordering::SeqCst), 1);
}

#[test]
fn hover_resize_sibling_resize_event_animating_and_root_mut_all_relayout() {
    let layouts = Arc::new(AtomicUsize::new(0));
    let mut leaf = CountingLeaf::new(Arc::clone(&layouts), true);
    leaf.grow_on_resize = true;
    let extra_w = Arc::clone(&leaf.extra_w);
    let mut mounted = Mounted::new(Box::new(leaf), 400.0, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 1);
    assert_eq!(mounted.root.bounds().width, 40.0);

    // Hover-enter growth (40 -> 80) and hover-leave shrink (80 -> 40).
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 80.0);

    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(300.0, 10.0),
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 40.0);

    // Resize where widget mutates its preferred size without emitting a message (40 -> 90).
    assert!(!mounted.dispatch(&Event::Resize {
        width: 500.0,
        height: 300.0,
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 90.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // root_mut alone marks tracker dirty (without calling request_repaint) — kills mutant.
    let _ = mounted.root_mut();
    assert!(mounted.tracker.dirty_count() > 0);
    mounted.request_repaint();
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // request_repaint alone marks tracker dirty — kills mutant.
    mounted.request_repaint();
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // Animating tick always relayouts fail-safe even when dirty_count == 0.
    mounted.set_animating(true);
    extra_w.store(100, Ordering::SeqCst);
    assert_eq!(mounted.tracker.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 140.0);
}

#[test]
fn non_hit_sibling_resizing_on_mousemove_triggers_relayout() {
    let layouts_a = Arc::new(AtomicUsize::new(0));
    let layouts_b = Arc::new(AtomicUsize::new(0));
    let mut sibling_b = CountingLeaf::new(Arc::clone(&layouts_b), false);
    sibling_b.grow_on_any_move = true;
    let tree = Column::new()
        .child(CountingLeaf::new(Arc::clone(&layouts_a), false))
        .child(sibling_b);
    let mut mounted = Mounted::new(Box::new(tree), 400.0, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts_b.load(Ordering::SeqCst), 1);

    // Pointer hits sibling_a (not sibling_b), yet sibling_b grows on MouseMove.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(5.0, 5.0),
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts_b.load(Ordering::SeqCst), 2);
}

#[test]
fn drag_mousemove_msg_only_mousemove_and_mousedown_resize_all_relayout() {
    let layouts = Arc::new(AtomicUsize::new(0));
    let mut leaf = CountingLeaf::new(Arc::clone(&layouts), false);
    leaf.grow_on_mousedown = true;
    let mut mounted = Mounted::new(Box::new(leaf), 400.0, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 1);
    assert_eq!(mounted.root.bounds().width, 40.0);

    // 1. MouseDown changes size without emitting a message -> mark_dirty(0) updates bounds.
    assert!(!mounted.dispatch(&Event::MouseDown {
        position: Point::new(10.0, 10.0),
        button: MouseButton::Left,
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 70.0);
    assert_eq!(layouts.load(Ordering::SeqCst), 2);

    // 2. Drag MouseMove (pointer_pressed == true, unchanged measure()) MUST still relayout.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(25.0, 10.0),
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 3);

    // After MouseUp, clean hover MouseMove skips relayout again.
    assert!(!mounted.dispatch(&Event::MouseUp {
        position: Point::new(25.0, 10.0),
        button: MouseButton::Left,
    }));
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    let before_hover = layouts.load(Ordering::SeqCst);
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(30.0, 10.0),
    }));
    assert_eq!(mounted.tracker.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), before_hover);

    // MouseLeave also clears pointer_pressed so a subsequent hover MouseMove skips relayout.
    assert!(!mounted.dispatch(&Event::MouseDown {
        position: Point::new(10.0, 10.0),
        button: MouseButton::Left,
    }));
    assert!(!mounted.dispatch(&Event::MouseLeave));
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    let after_leave = layouts.load(Ordering::SeqCst);
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(35.0, 10.0),
    }));
    assert_eq!(mounted.tracker.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), after_leave);

    // 3. MouseMove emitting a message with unchanged measure() MUST relayout (kills `msg.is_some() ||` mutant).
    let msg_layouts = Arc::new(AtomicUsize::new(0));
    let mut emitter = CountingLeaf::new(Arc::clone(&msg_layouts), false);
    emitter.emit_on_mousemove = true;
    let mut mounted_msg = Mounted::new(Box::new(emitter), 400.0, 200.0);
    assert!(matches!(mounted_msg.frame(), Frame::Painted(_)));
    assert_eq!(msg_layouts.load(Ordering::SeqCst), 1);
    assert!(mounted_msg.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert!(mounted_msg.tracker.dirty_count() > 0);
    assert!(matches!(mounted_msg.frame(), Frame::Painted(_)));
    assert_eq!(msg_layouts.load(Ordering::SeqCst), 2);
}
