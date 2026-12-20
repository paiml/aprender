use super::*;
use presentar_core::{
    Brick, BrickAssertion, BrickBudget, BrickVerification, Canvas, Color, LayoutResult, TypeId,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

struct CountingNode {
    rect: Rect,
    children: Vec<Box<dyn Widget>>,
    measures: Arc<AtomicUsize>,
    layouts: Arc<AtomicUsize>,
    emit_on_move: bool,
}

impl CountingNode {
    fn binary_tree(
        depth: usize,
        rect: Rect,
        measures: &Arc<AtomicUsize>,
        layouts: &Arc<AtomicUsize>,
    ) -> Box<dyn Widget> {
        let children = if depth <= 1 {
            Vec::new()
        } else {
            let half_w = rect.width * 0.5;
            let left = Rect::new(rect.x, rect.y, half_w, rect.height);
            let right = Rect::new(rect.x + half_w, rect.y, half_w, rect.height);
            vec![
                Self::binary_tree(depth - 1, left, measures, layouts),
                Self::binary_tree(depth - 1, right, measures, layouts),
            ]
        };
        Box::new(Self {
            rect,
            children,
            measures: Arc::clone(measures),
            layouts: Arc::clone(layouts),
            emit_on_move: false,
        })
    }
}

impl Brick for CountingNode {
    fn brick_name(&self) -> &'static str {
        "counting_node"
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

impl Widget for CountingNode {
    fn type_id(&self) -> TypeId {
        TypeId::of::<Self>()
    }

    fn measure(&self, constraints: Constraints) -> Size {
        self.measures.fetch_add(1, Ordering::Relaxed);
        for child in &self.children {
            let _ = child.measure(constraints);
        }
        Size::new(self.rect.width, self.rect.height)
    }

    fn layout(&mut self, bounds: Rect) -> LayoutResult {
        self.layouts.fetch_add(1, Ordering::Relaxed);
        for child in &mut self.children {
            let child_rect = child.bounds();
            let _ = child.layout(child_rect);
        }
        LayoutResult {
            size: Size::new(bounds.width, bounds.height),
        }
    }

    fn paint(&self, canvas: &mut dyn Canvas) {
        if self.children.is_empty() {
            canvas.fill_rect(self.rect, Color::WHITE);
        }
        for child in &self.children {
            child.paint(canvas);
        }
    }

    fn event(&mut self, event: &Event) -> Option<Box<dyn Any + Send>> {
        if self.emit_on_move && matches!(event, Event::MouseMove { .. }) {
            return Some(Box::new(1u8));
        }
        None
    }

    fn children(&self) -> &[Box<dyn Widget>] {
        &self.children
    }

    fn children_mut(&mut self) -> &mut [Box<dyn Widget>] {
        &mut self.children
    }

    fn bounds(&self) -> Rect {
        self.rect
    }
}

#[test]
fn mousemove_over_1023_node_tree_marks_only_depth_and_skips_relayout() {
    const DEPTH: usize = 10;
    const TOTAL_NODES: usize = (1 << DEPTH) - 1;
    let measures = Arc::new(AtomicUsize::new(0));
    let layouts = Arc::new(AtomicUsize::new(0));
    let root = CountingNode::binary_tree(
        DEPTH,
        Rect::new(0.0, 0.0, 1024.0, 600.0),
        &measures,
        &layouts,
    );
    let mut mounted = Mounted::new(root, 1024.0, 600.0);
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES);
    assert_eq!(layouts.load(Ordering::Relaxed), TOTAL_NODES);

    // First frame paints without redundant relayout (new() already laid out).
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES);
    assert_eq!(layouts.load(Ordering::Relaxed), TOTAL_NODES);

    // MouseMove over a single leaf marks O(depth) = 10 nodes, probes only the 1 hit leaf,
    // and triggers 0 full-tree relayouts (0 layout calls).
    let hit = Point::new(1.0, 10.0);
    assert!(!mounted.dispatch(&Event::MouseMove { position: hit }));
    assert_eq!(mounted.dirty_paint.dirty_count(), DEPTH);
    assert_eq!(mounted.dirty_layout.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.dirty_paint.dirty_count(), 0);
    assert_eq!(
        measures.load(Ordering::Relaxed),
        TOTAL_NODES + 1,
        "MouseMove must probe only the single hit leaf (1 vs 1,023)"
    );
    assert_eq!(
        layouts.load(Ordering::Relaxed),
        TOTAL_NODES,
        "MouseMove must not re-layout the 1,023-node tree"
    );

    // MouseMove outside root bounds marks 0 dirty nodes and performs 0 measures/layouts.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(2000.0, 2000.0),
    }));
    assert_eq!(mounted.dirty_paint.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES + 1);
    assert_eq!(layouts.load(Ordering::Relaxed), TOTAL_NODES);

    // Structural event (KeyDown) MUST still invalidate layout and re-run measure+layout.
    assert!(!mounted.dispatch(&Event::key_down(presentar_core::Key::End)));
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES * 2 + 1);
    assert_eq!(layouts.load(Ordering::Relaxed), TOTAL_NODES * 2);
}

#[test]
fn mousemove_that_emits_message_still_invalidates_layout() {
    let measures = Arc::new(AtomicUsize::new(0));
    let layouts = Arc::new(AtomicUsize::new(0));
    let root = Box::new(CountingNode {
        rect: Rect::new(0.0, 0.0, 100.0, 100.0),
        children: Vec::new(),
        measures: Arc::clone(&measures),
        layouts: Arc::clone(&layouts),
        emit_on_move: true,
    });
    let mut mounted = Mounted::new(root, 100.0, 100.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), 1);

    assert!(mounted.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), 2);
    assert_eq!(layouts.load(Ordering::Relaxed), 2);
}

#[test]
fn pointer_move_and_touch_move_mark_only_depth_and_skip_relayout() {
    const DEPTH: usize = 6;
    const TOTAL_NODES: usize = (1 << DEPTH) - 1;
    let measures = Arc::new(AtomicUsize::new(0));
    let layouts = Arc::new(AtomicUsize::new(0));
    let root = CountingNode::binary_tree(
        DEPTH,
        Rect::new(0.0, 0.0, 512.0, 300.0),
        &measures,
        &layouts,
    );
    let mut mounted = Mounted::new(root, 512.0, 300.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES);

    // PointerMove skips relayout and marks O(depth) nodes.
    let ptr_move = Event::PointerMove {
        pointer_id: presentar_core::PointerId::new(1),
        pointer_type: presentar_core::PointerType::Mouse,
        position: Point::new(10.0, 10.0),
        pressure: 0.0,
        is_primary: true,
    };
    assert!(!mounted.dispatch(&ptr_move));
    assert_eq!(mounted.dirty_paint.dirty_count(), DEPTH);
    assert_eq!(mounted.dirty_layout.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES + 1);
    assert_eq!(layouts.load(Ordering::Relaxed), TOTAL_NODES);

    // TouchMove skips relayout and marks O(depth) nodes.
    let touch_move = Event::TouchMove {
        id: presentar_core::TouchId::new(1),
        position: Point::new(401.0, 10.0),
        pressure: 0.5,
    };
    assert!(!mounted.dispatch(&touch_move));
    assert_eq!(mounted.dirty_paint.dirty_count(), DEPTH);
    assert_eq!(mounted.dirty_layout.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES + 2);
    assert_eq!(layouts.load(Ordering::Relaxed), TOTAL_NODES);
}

#[test]
fn structural_events_and_request_repaint_invalidate_layout() {
    let measures = Arc::new(AtomicUsize::new(0));
    let layouts = Arc::new(AtomicUsize::new(0));
    let root = Box::new(CountingNode {
        rect: Rect::new(0.0, 0.0, 200.0, 200.0),
        children: Vec::new(),
        measures: Arc::clone(&measures),
        layouts: Arc::clone(&layouts),
        emit_on_move: false,
    });
    let mut mounted = Mounted::new(root, 200.0, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), 1);

    // MouseDown must invalidate layout (cannot be in pointer_position skip set).
    assert!(!mounted.dispatch(&Event::MouseDown {
        position: Point::new(10.0, 10.0),
        button: presentar_core::MouseButton::Left,
    }));
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), 2);
    assert_eq!(layouts.load(Ordering::Relaxed), 2);

    // KeyUp must invalidate layout (cannot be in pointer_position skip set).
    assert!(!mounted.dispatch(&Event::key_up(presentar_core::Key::Space)));
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), 3);
    assert_eq!(layouts.load(Ordering::Relaxed), 3);

    // request_repaint must invalidate layout (kills mutant removing mark_dirty(0)).
    mounted.request_repaint();
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), 4);
    assert_eq!(layouts.load(Ordering::Relaxed), 4);

    // Resize after MouseMove must relayout EXACTLY ONCE (not twice) and update size.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::Relaxed), 4);

    assert!(!mounted.dispatch(&Event::Resize {
        width: 320.0,
        height: 240.0,
    }));
    assert_eq!(mounted.size(), Size::new(320.0, 240.0));
    assert_eq!(layouts.load(Ordering::Relaxed), 5);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(
        layouts.load(Ordering::Relaxed),
        5,
        "Resize must relayout once, not twice"
    );
}

struct HoverResizeLeaf {
    rect: Rect,
    hovered: bool,
    layouts: Arc<AtomicUsize>,
}

impl Brick for HoverResizeLeaf {
    fn brick_name(&self) -> &'static str {
        "hover_resize_leaf"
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

impl Widget for HoverResizeLeaf {
    fn type_id(&self) -> TypeId {
        TypeId::of::<Self>()
    }
    fn measure(&self, constraints: Constraints) -> Size {
        let wanted = if self.hovered {
            Size::new(120.0, 60.0)
        } else {
            Size::new(80.0, 40.0)
        };
        constraints.constrain(wanted)
    }
    fn layout(&mut self, bounds: Rect) -> LayoutResult {
        self.rect = bounds;
        self.layouts.fetch_add(1, Ordering::Relaxed);
        LayoutResult {
            size: bounds.size(),
        }
    }
    fn paint(&self, canvas: &mut dyn Canvas) {
        canvas.fill_rect(self.rect, Color::WHITE);
    }
    fn event(&mut self, event: &Event) -> Option<Box<dyn Any + Send>> {
        if let Event::MouseMove { position } = event {
            self.hovered = self.rect.contains_point(position);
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
        self.rect
    }
}

#[test]
fn hover_resize_leaf_and_animating_tick_never_paint_stale_layout() {
    let layouts = Arc::new(AtomicUsize::new(0));
    let leaf = Box::new(HoverResizeLeaf {
        rect: Rect::new(0.0, 0.0, 80.0, 40.0),
        hovered: false,
        layouts: Arc::clone(&layouts),
    });
    let mut mounted = Mounted::new(leaf, 400.0, 400.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::Relaxed), 1);

    // MouseMove into leaf expands its measure without emitting a message -> MUST relayout.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::Relaxed), 2);
    assert_eq!(mounted.root_mut().bounds().width, 120.0);

    // Animating tick without request_repaint MUST relayout to keep animated sizes fresh.
    mounted.set_animating(true);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::Relaxed), 3);
}

struct InteractiveContainer {
    rect: Rect,
    hovered: bool,
    children: Vec<Box<dyn Widget>>,
    layouts: Arc<AtomicUsize>,
}

impl Brick for InteractiveContainer {
    fn brick_name(&self) -> &'static str {
        "interactive_container"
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

impl Widget for InteractiveContainer {
    fn type_id(&self) -> TypeId {
        TypeId::of::<Self>()
    }
    fn measure(&self, constraints: Constraints) -> Size {
        let wanted = if self.hovered {
            Size::new(260.0, 120.0)
        } else {
            Size::new(200.0, 100.0)
        };
        constraints.constrain(wanted)
    }
    fn layout(&mut self, bounds: Rect) -> LayoutResult {
        self.rect = bounds;
        self.layouts.fetch_add(1, Ordering::Relaxed);
        LayoutResult {
            size: bounds.size(),
        }
    }
    fn paint(&self, canvas: &mut dyn Canvas) {
        canvas.fill_rect(self.rect, Color::WHITE);
    }
    fn event(&mut self, event: &Event) -> Option<Box<dyn Any + Send>> {
        match event {
            Event::MouseMove { position } => {
                self.hovered = self.rect.contains_point(position);
            }
            Event::Resize { width, .. } => {
                self.hovered = *width > 300.0;
            }
            _ => {}
        }
        None
    }
    fn children(&self) -> &[Box<dyn Widget>] {
        &self.children
    }
    fn children_mut(&mut self) -> &mut [Box<dyn Widget>] {
        &mut self.children
    }
    fn is_interactive(&self) -> bool {
        true
    }
    fn bounds(&self) -> Rect {
        self.rect
    }
}

#[test]
fn interactive_container_hover_and_resize_event_mutation_never_paint_stale_layout() {
    let measures = Arc::new(AtomicUsize::new(0));
    let layouts = Arc::new(AtomicUsize::new(0));
    let child = Box::new(CountingNode {
        rect: Rect::new(0.0, 0.0, 50.0, 50.0),
        children: Vec::new(),
        measures,
        layouts: Arc::new(AtomicUsize::new(0)),
        emit_on_move: false,
    });
    let container = Box::new(InteractiveContainer {
        rect: Rect::new(0.0, 0.0, 200.0, 100.0),
        hovered: false,
        children: vec![child],
        layouts: Arc::clone(&layouts),
    });
    let mut mounted = Mounted::new(container, 400.0, 400.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::Relaxed), 1);
    assert_eq!(mounted.root_mut().bounds().width, 200.0);

    // MouseMove over interactive non-leaf container MUST invalidate layout and relayout.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::Relaxed), 2);
    assert_eq!(mounted.root_mut().bounds().width, 260.0);

    // Resize that mutates state in root.event(&Event::Resize) with no message MUST be
    // reflected in layout after exactly 1 relayout (not stale, not double relayout).
    assert!(!mounted.dispatch(&Event::Resize {
        width: 280.0,
        height: 200.0,
    }));
    assert_eq!(layouts.load(Ordering::Relaxed), 3);
    assert_eq!(mounted.root_mut().bounds().width, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(layouts.load(Ordering::Relaxed), 3);
}

#[test]
fn zero_bounds_container_and_set_root_resize_dirty_tracker() {
    let measures = Arc::new(AtomicUsize::new(0));
    let layouts = Arc::new(AtomicUsize::new(0));
    // Zero-bounds wrapper containing a bounded leaf.
    let leaf = Box::new(CountingNode {
        rect: Rect::new(10.0, 10.0, 40.0, 40.0),
        children: Vec::new(),
        measures: Arc::clone(&measures),
        layouts: Arc::clone(&layouts),
        emit_on_move: false,
    });
    let wrapper = Box::new(CountingNode {
        rect: Rect::new(0.0, 0.0, 0.0, 0.0),
        children: vec![leaf],
        measures: Arc::clone(&measures),
        layouts: Arc::clone(&layouts),
        emit_on_move: false,
    });
    let mut mounted = Mounted::new(wrapper, 200.0, 200.0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));

    // Hit inside leaf marks both wrapper + leaf (2 nodes).
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(20.0, 20.0),
    }));
    assert_eq!(mounted.dirty_paint.dirty_count(), 2);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));

    // Miss outside leaf marks 0 nodes.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(100.0, 100.0),
    }));
    assert_eq!(mounted.dirty_paint.dirty_count(), 0);

    // set_root to a larger 63-node tree resizes dirty trackers to fit all nodes.
    let bigger =
        CountingNode::binary_tree(6, Rect::new(0.0, 0.0, 512.0, 300.0), &measures, &layouts);
    mounted.set_root(bigger);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(10.0, 10.0),
    }));
    assert_eq!(mounted.dirty_paint.dirty_count(), 6);
}
