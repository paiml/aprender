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

    // MouseMove over a single leaf marks O(depth) = 10 nodes and triggers 0 relayouts.
    let hit = Point::new(1.0, 10.0);
    assert!(!mounted.dispatch(&Event::MouseMove { position: hit }));
    assert_eq!(mounted.dirty_paint.dirty_count(), DEPTH);
    assert_eq!(mounted.dirty_layout.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(mounted.dirty_paint.dirty_count(), 0);
    assert_eq!(
        measures.load(Ordering::Relaxed),
        TOTAL_NODES,
        "MouseMove must not re-measure the 1,023-node tree"
    );
    assert_eq!(
        layouts.load(Ordering::Relaxed),
        TOTAL_NODES,
        "MouseMove must not re-layout the 1,023-node tree"
    );

    // MouseMove outside root bounds marks 0 dirty nodes.
    assert!(!mounted.dispatch(&Event::MouseMove {
        position: Point::new(2000.0, 2000.0),
    }));
    assert_eq!(mounted.dirty_paint.dirty_count(), 0);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES);

    // Structural event (KeyDown) MUST still invalidate layout and re-run measure+layout.
    assert!(!mounted.dispatch(&Event::key_down(presentar_core::Key::End)));
    assert_eq!(mounted.dirty_layout.dirty_count(), 1);
    assert!(matches!(mounted.frame(), Frame::Painted(_)));
    assert_eq!(measures.load(Ordering::Relaxed), TOTAL_NODES * 2);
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
