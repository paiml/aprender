//! `build_tree` and `build_regression_tree` keep their pending nodes on an
//! explicit stack. The recursive builders are the reference: every field of
//! every node must match. A deep tree must fit on a thread with a small stack.

use super::*;
use crate::primitives::{Matrix, Vector};
use crate::tree::{DecisionTreeClassifier, DecisionTreeRegressor};

fn build_tree_recursive(
    x: &Matrix<f32>,
    y: &[usize],
    depth: usize,
    max_depth: Option<usize>,
) -> TreeNode {
    let n_samples = y.len();
    let node_impurity = gini_impurity(y);

    if let Some(leaf) = check_stopping_criteria(y, depth, max_depth) {
        return leaf;
    }
    let Some((feature_idx, threshold, _gain)) = find_best_split(x, y) else {
        return TreeNode::Leaf(Leaf {
            class_label: majority_class(y),
            n_samples,
            impurity: node_impurity,
        });
    };
    let Some((left_indices, right_indices)) =
        split_indices_by_threshold(x, feature_idx, threshold, n_samples)
    else {
        return TreeNode::Leaf(Leaf {
            class_label: majority_class(y),
            n_samples,
            impurity: node_impurity,
        });
    };

    let (left_matrix, left_labels) = split_data_by_indices(x, y, &left_indices);
    let (right_matrix, right_labels) = split_data_by_indices(x, y, &right_indices);
    let left_child = build_tree_recursive(&left_matrix, &left_labels, depth + 1, max_depth);
    let right_child = build_tree_recursive(&right_matrix, &right_labels, depth + 1, max_depth);

    TreeNode::Node(Node {
        feature_idx,
        threshold,
        impurity: node_impurity,
        n_node_samples: n_samples,
        left: Box::new(left_child),
        right: Box::new(right_child),
    })
}

fn build_regression_tree_recursive(
    x: &Matrix<f32>,
    y: &Vector<f32>,
    depth: usize,
    max_depth: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
) -> RegressionTreeNode {
    let n_samples = y.len();
    let y_slice: Vec<f32> = y.as_slice().to_vec();
    let node_impurity = variance_f32(&y_slice);

    if n_samples < min_samples_split || at_max_depth(depth, max_depth) || node_impurity < 1e-10 {
        return make_regression_leaf(&y_slice, n_samples);
    }
    let Some((feature_idx, threshold, _gain)) = find_best_regression_split(x, &y_slice) else {
        return make_regression_leaf(&y_slice, n_samples);
    };
    let (left_indices, right_indices) =
        partition_by_threshold(x, n_samples, feature_idx, threshold);
    if left_indices.len() < min_samples_leaf || right_indices.len() < min_samples_leaf {
        return make_regression_leaf(&y_slice, n_samples);
    }

    let build = |indices: &[usize]| {
        let (matrix, labels) = split_regression_data_by_indices(x, &y_slice, indices);
        Box::new(build_regression_tree_recursive(
            &matrix,
            &Vector::from_vec(labels),
            depth + 1,
            max_depth,
            min_samples_split,
            min_samples_leaf,
        ))
    };
    let (left, right) = (build(&left_indices), build(&right_indices));
    RegressionTreeNode::Node(RegressionNode {
        feature_idx,
        threshold,
        impurity: node_impurity,
        n_node_samples: n_samples,
        left,
        right,
    })
}

/// Values from a small set give ties between features and thresholds, values
/// from a large set give trees with many levels.
fn random_values(state: &mut u64, len: usize, distinct: u64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            ((*state >> 16) % distinct) as f32 * 0.37 - 4.0
        })
        .collect()
}

#[test]
fn trees_match_the_recursive_builders() {
    let mut state = 0x9E37_79B9_7F4A_7C15;
    for (n, d, distinct) in [
        (1, 1, 5),
        (2, 3, 2),
        (30, 2, 3),
        (90, 4, 7),
        (150, 3, 1_000_003),
        (400, 5, 100),
    ] {
        let x = Matrix::from_vec(n, d, random_values(&mut state, n * d, distinct)).expect("shape");
        let targets = random_values(&mut state, n, distinct);
        let labels: Vec<usize> = targets.iter().map(|v| (v + 4.0) as usize % 5).collect();
        let targets = Vector::from_vec(targets);
        for max_depth in [None, Some(0), Some(1), Some(4)] {
            // Debug prints floats exactly, and the nodes have no `PartialEq`
            assert_eq!(
                format!("{:?}", build_tree(&x, &labels, 0, max_depth)),
                format!("{:?}", build_tree_recursive(&x, &labels, 0, max_depth)),
                "classifier {n} x {d}, max_depth {max_depth:?}"
            );
            for (min_split, min_leaf) in [(2, 1), (9, 1), (2, 6)] {
                let got = build_regression_tree(&x, &targets, 0, max_depth, min_split, min_leaf);
                let want = build_regression_tree_recursive(
                    &x, &targets, 0, max_depth, min_split, min_leaf,
                );
                assert_eq!(
                    format!("{got:?}"),
                    format!("{want:?}"),
                    "regressor {n} x {d}, {max_depth:?}, {min_split}, {min_leaf}"
                );
            }
        }
    }
}

/// Number of levels on one path from the root to a leaf: the left child where it
/// is split further, else the right one.
fn path_length<'a, T>(mut node: &'a T, children: impl Fn(&'a T) -> Option<[&'a T; 2]>) -> usize {
    let mut length = 0;
    while let Some([left, right]) = children(node) {
        length += 1;
        node = if children(left).is_some() {
            left
        } else {
            right
        };
    }
    length
}

/// Row numbers with alternating targets: every split takes one sample off, so the
/// tree has about one level per sample.
fn alternating(n: usize) -> (Matrix<f32>, Vec<usize>) {
    let rows = (0..n).map(|i| i as f32).collect();
    let x = Matrix::from_vec(n, 1, rows).expect("shape");
    (x, (0..n).map(|i| i % 2).collect())
}

fn fit_deep_regression_tree() {
    let (x, labels) = alternating(3000);
    let targets: Vec<f32> = labels.iter().map(|&label| label as f32).collect();
    let mut model = DecisionTreeRegressor::new();
    model.fit(&x, &Vector::from_slice(&targets)).expect("fit");
    assert_eq!(model.predict(&x).as_slice(), targets);
    let depth = path_length(model.tree.as_ref().expect("fitted"), |node| match node {
        RegressionTreeNode::Node(node) => Some([&*node.left, &*node.right]),
        RegressionTreeNode::Leaf(_) => None,
    });
    assert!(depth > 2700, "regression tree has {depth} levels");

    // The second fit drops the deep tree
    model
        .fit(&alternating(2).0, &Vector::from_slice(&[0.0, 1.0]))
        .expect("fit");
    assert_eq!(model.predict(&x).as_slice()[..2], [0.0, 1.0]);
}

fn fit_deep_classification_tree() {
    let (x, labels) = alternating(1000);
    let mut model = DecisionTreeClassifier::new();
    model.fit(&x, &labels).expect("fit");
    assert_eq!(model.predict(&x), labels);
    let depth = path_length(model.tree.as_ref().expect("fitted"), |node| match node {
        TreeNode::Node(node) => Some([&*node.left, &*node.right]),
        TreeNode::Leaf(_) => None,
    });
    assert!(depth > 900, "classification tree has {depth} levels");
}

/// The recursive builders need several hundred bytes of stack per level, so on a
/// rayon worker with 2 MiB they overflowed between 3000 and 4000 levels. The
/// threads here have at most 132 bytes per level.
#[test]
fn deep_trees_fit_on_a_small_stack() {
    for fit in [
        fit_deep_regression_tree as fn(),
        fit_deep_classification_tree,
    ] {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(fit)
            .expect("spawn")
            .join()
            .expect("the tree fits on the small stack");
    }
}

fn tree_node_count(root: &TreeNode) -> usize {
    let (mut pending, mut count) = (vec![root], 0);
    while let Some(cur) = pending.pop() {
        count += 1;
        if let TreeNode::Node(n) = cur {
            pending.extend([&*n.left, &*n.right]);
        }
    }
    count
}

fn build_tree_fault(x: &Matrix<f32>, y: &[usize], max_depth: Option<usize>, fault: u8) -> TreeNode {
    let mk = |c, n, imp| {
        TreeNode::Leaf(Leaf {
            class_label: c,
            n_samples: n,
            impurity: imp,
        })
    };
    let mut root = mk(0, 0, 0.0);
    let mut pending = vec![(&mut root, Cow::Borrowed(x), Cow::Borrowed(y), 0usize)];
    while let Some((slot, x, y, depth)) = pending.pop() {
        let (n, imp) = (y.len(), gini_impurity(&y));
        let limit = match (fault, max_depth) {
            (4, Some(m)) => depth > m,
            (5, Some(m)) => depth + 1 >= m,
            (_, Some(m)) => depth >= m,
            (_, None) => false,
        };
        if limit || fault == 3 || check_stopping_criteria(&y, depth, None).is_some() {
            *slot = mk(majority_class(&y), n, imp);
            continue;
        }
        let split = find_best_split(&x, &y)
            .and_then(|(f, t, _)| Some((f, t, split_indices_by_threshold(&x, f, t, n)?)));
        let Some((feature_idx, threshold, (li, ri))) = split else {
            *slot = mk(majority_class(&y), n, imp);
            continue;
        };
        let ((lm, ly), (rm, ry)) = (
            split_data_by_indices(&x, &y, &li),
            split_data_by_indices(&x, &y, &ri),
        );
        *slot = TreeNode::Node(Node {
            feature_idx,
            threshold,
            impurity: imp,
            n_node_samples: n,
            left: Box::new(mk(0, 0, 0.0)),
            right: Box::new(mk(0, 0, 0.0)),
        });
        if let TreeNode::Node(node) = slot {
            let (l, r) = (Cow::Owned(lm), Cow::Owned(rm));
            if fault == 1 {
                pending.push((&mut node.left, r, Cow::Owned(ry), depth + 1));
                pending.push((&mut node.right, l, Cow::Owned(ly), depth + 1));
            } else {
                if fault != 2 {
                    pending.push((&mut node.right, r, Cow::Owned(ry), depth + 1));
                }
                pending.push((&mut node.left, l, Cow::Owned(ly), depth + 1));
            }
        }
    }
    root
}

#[test]
fn shared_table_matches_and_catches_faults() {
    let Some(table) = provable_contracts::workspace_file_or_skip!(
        "shared_table_matches_and_catches_faults",
        "contracts/fixtures/decision-tree-stack-cases.tsv"
    ) else {
        return;
    };
    let mut caught = [false; 5];
    for line in table.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let c: Vec<&str> = line.split('\t').collect();
        let md = (c[1] != "none").then(|| c[1].parse::<usize>().expect("depth"));
        let xs: Vec<f32> = c[2].split(',').map(|v| v.parse().expect("x")).collect();
        let ys: Vec<usize> = c[3].split(',').map(|v| v.parse().expect("y")).collect();
        let exp: (usize, usize) = (c[4].parse().expect("nodes"), c[5].parse().expect("depth"));
        let x = Matrix::from_vec(xs.len(), 1, xs.clone()).expect("shape");
        let (got, want) = (
            build_tree(&x, &ys, 0, md),
            build_tree_recursive(&x, &ys, 0, md),
        );
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "cls {}", c[0]);
        assert_eq!((tree_node_count(&got), got.depth()), exp, "{}", c[0]);
        let yv = Vector::from_slice(&xs);
        let reg = build_regression_tree(&x, &yv, 0, md, 2, 1);
        let rref = build_regression_tree_recursive(&x, &yv, 0, md, 2, 1);
        assert_eq!(format!("{reg:?}"), format!("{rref:?}"), "reg {}", c[0]);
        for (i, f) in (1u8..=5).enumerate() {
            caught[i] |= format!("{:?}", build_tree_fault(&x, &ys, md, f)) != format!("{want:?}");
        }
        drop_tree(Some(got));
        drop_regression_tree(Some(reg));
    }
    assert!(
        caught.iter().all(|&c| c),
        "uncaught planted fault: {caught:?}"
    );
}
