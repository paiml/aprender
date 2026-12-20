use super::*;
use presentar_core::widget::LayoutResult;
use presentar_core::{
    Brick, BrickAssertion, BrickBudget, BrickVerification, Canvas, Color, Key, MouseButton, Point,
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
    extra_w: Arc<AtomicUsize>,
    seen_resize_w: Arc<AtomicUsize>,
}

impl CountingLeaf {
    fn new(layouts: Arc<AtomicUsize>, extra_w: Arc<AtomicUsize>) -> Self {
        Self {
            layouts,
            bounds: Rect::default(),
            extra_w,
            seen_resize_w: Arc::new(AtomicUsize::new(0)),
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
        let w = 40.0 + self.extra_w.load(Ordering::SeqCst) as f32;
        constraints.constrain(Size::new(w, 20.0))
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
            Event::MouseMove { .. } => self.extra_w.store(10, Ordering::SeqCst),
            Event::MouseDown { .. } => self.extra_w.store(20, Ordering::SeqCst),
            Event::KeyDown { .. } => self.extra_w.store(30, Ordering::SeqCst),
            Event::Resize { .. } => {
                self.seen_resize_w
                    .store(self.bounds.width as usize, Ordering::SeqCst);
                self.extra_w.store(40, Ordering::SeqCst);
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
fn new_and_set_root_skip_redundant_second_relayout_on_first_frame() {
    let layouts_a = Arc::new(AtomicUsize::new(0));
    let layouts_b = Arc::new(AtomicUsize::new(0));
    let tree = Column::new()
        .child(CountingLeaf::new(
            Arc::clone(&layouts_a),
            Arc::new(AtomicUsize::new(0)),
        ))
        .child(CountingLeaf::new(
            Arc::clone(&layouts_b),
            Arc::new(AtomicUsize::new(0)),
        ));
    let mut mounted = Mounted::new(Box::new(tree), 400.0, 200.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts_a.load(Ordering::SeqCst), 1);
    assert_eq!(layouts_b.load(Ordering::SeqCst), 1);

    // set_root lays out once and leaves tracker clean, so the next frame does not relayout again.
    let swapped_layouts = Arc::new(AtomicUsize::new(0));
    mounted.set_root(Box::new(CountingLeaf::new(
        Arc::clone(&swapped_layouts),
        Arc::new(AtomicUsize::new(0)),
    )));
    assert_eq!(mounted.tracker.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(swapped_layouts.load(Ordering::SeqCst), 1);

    // Shared interior-state size change between new() and first frame() still relayouts.
    let shared_layouts = Arc::new(AtomicUsize::new(0));
    let shared_extra = Arc::new(AtomicUsize::new(0));
    let mut shared_mounted = Mounted::new(
        Box::new(CountingLeaf::new(
            Arc::clone(&shared_layouts),
            Arc::clone(&shared_extra),
        )),
        400.0,
        200.0,
    );
    assert_eq!(shared_mounted.tracker.dirty_count(), 0);
    shared_extra.store(25, Ordering::SeqCst);
    assert!(matches!(shared_mounted.frame(), Frame::Painted(_)));
    assert_eq!(shared_mounted.root.bounds().width, 65.0);
    assert_eq!(shared_layouts.load(Ordering::SeqCst), 2);
}

#[test]
fn dispatch_request_repaint_root_mut_and_animating_all_relayout_failsafe() {
    let layouts = Arc::new(AtomicUsize::new(0));
    let extra_w = Arc::new(AtomicUsize::new(0));
    let leaf = CountingLeaf::new(Arc::clone(&layouts), Arc::clone(&extra_w));
    let seen_resize_w = Arc::clone(&leaf.seen_resize_w);
    let mut mounted = Mounted::new(Box::new(leaf), 400.0, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 1);
    assert_eq!(mounted.root.bounds().width, 40.0);

    // Every dispatched event marks dirty and relayouts fail-safe (MouseMove, MouseDown, KeyDown, Resize).
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(5.0, 5.0),
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 50.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    assert!(!mounted.dispatch(&Event::MouseDown {
        position: Point::new(5.0, 5.0),
        button: MouseButton::Left,
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 60.0);

    assert!(!mounted.dispatch(&Event::key_down(Key::Enter)));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 70.0);

    // Resize lays out to the new surface BEFORE root.event() runs (kills deleting Resize relayout).
    assert!(!mounted.dispatch(&Event::Resize {
        width: 50.0,
        height: 300.0,
    }));
    assert_eq!(seen_resize_w.load(Ordering::SeqCst), 50);
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 50.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // Resize wider to 500 so subsequent tests are unconstrained.
    assert!(!mounted.dispatch(&Event::Resize {
        width: 500.0,
        height: 300.0,
    }));
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 80.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // root_mut alone marks tracker dirty (kills deleting mark_dirty in root_mut).
    let _ = mounted.root_mut();
    assert!(mounted.tracker.dirty_count() > 0);
    extra_w.store(50, Ordering::SeqCst);
    mounted.dirty = true;
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 90.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // request_repaint alone marks tracker dirty (kills deleting mark_dirty in request_repaint).
    extra_w.store(60, Ordering::SeqCst);
    mounted.request_repaint();
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 100.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // Animating tick always relayouts fail-safe even with dirty_count == 0.
    mounted.set_animating(true);
    extra_w.store(70, Ordering::SeqCst);
    assert_eq!(mounted.tracker.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.root.bounds().width, 110.0);
}
