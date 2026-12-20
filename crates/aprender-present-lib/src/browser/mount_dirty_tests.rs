use super::*;
use presentar_core::widget::LayoutResult;
use presentar_core::{
    Brick, BrickAssertion, BrickBudget, BrickVerification, Canvas, Color, TypeId,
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
    hovered: bool,
}

impl CountingLeaf {
    fn new(layouts: Arc<AtomicUsize>, grow_on_hover: bool) -> Self {
        Self {
            layouts,
            bounds: Rect::default(),
            grow_on_hover,
            hovered: false,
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
        let w = if self.hovered && self.grow_on_hover {
            80.0
        } else {
            40.0
        };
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
        if let Event::MouseMove { position } = event {
            self.hovered = self.bounds.contains_point(position);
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
    let after_init_a = sibling_a.load(Ordering::SeqCst);
    let after_init_b = sibling_b.load(Ordering::SeqCst);
    assert_eq!(after_init_a, 1);
    assert_eq!(after_init_b, 1);

    // 5 clean hover moves over sibling_a must NOT trigger relayout on either sibling.
    for x in 1..=5 {
        assert!(!mounted.dispatch(&Event::MouseMove {
            position: Point::new(x as f32, 5.0),
        }));
        assert_eq!(mounted.tracker.dirty_count(), 0);
        assert!(matches!(mounted.frame(), Frame::Painted(_)));
    }
    assert_eq!(sibling_a.load(Ordering::SeqCst), after_init_a);
    assert_eq!(sibling_b.load(Ordering::SeqCst), after_init_b);
}

#[test]
fn hover_resize_leaf_and_resize_event_trigger_relayout_cleanly() {
    let layouts = Arc::new(AtomicUsize::new(0));
    let mut mounted = Mounted::new(
        Box::new(CountingLeaf::new(Arc::clone(&layouts), true)),
        400.0,
        200.0,
    );
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 1);
    assert_eq!(mounted.root.bounds().width, 40.0);

    // Hovering a conforming widget that grows on hover marks dirty and relayouts.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 2);
    assert_eq!(mounted.root.bounds().width, 80.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // Moving the pointer OFF the widget shrinks it back via last_pointer tracking.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(300.0, 10.0),
    }));
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 3);
    assert_eq!(mounted.root.bounds().width, 40.0);
    assert_eq!(mounted.tracker.dirty_count(), 0);

    // Resize performs a single relayout (not double on frame) and leaves tracker clean.
    assert!(!mounted.dispatch(&Event::Resize {
        width: 500.0,
        height: 300.0,
    }));
    assert_eq!(layouts.load(Ordering::SeqCst), 4);
    assert_eq!(mounted.tracker.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 4);

    // Mutating through root_mut marks dirty so next frame relayouts.
    let _ = mounted.root_mut();
    mounted.request_repaint();
    assert!(mounted.tracker.dirty_count() > 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::SeqCst), 5);
}
