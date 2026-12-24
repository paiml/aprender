//! Itemsets are sorted lists joined by prefix, and supports come from an
//! index. The version that searched every pair of hash sets and every
//! transaction is the reference. It lists itemsets in hash-map order, so both
//! sides are compared after sorting.

use super::*;

type Itemsets = Vec<(Vec<usize>, u64)>;
type Rules = Vec<(Vec<usize>, Vec<usize>, [u64; 3])>;

fn next_rand(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as usize
}

fn sorted(items: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut items: Vec<usize> = items.into_iter().collect();
    items.sort_unstable();
    items
}

fn candidates_reference(prev: &[(HashSet<usize>, f64)]) -> Vec<HashSet<usize>> {
    let mut candidates: Vec<HashSet<usize>> = Vec::new();
    for (i, (first, _)) in prev.iter().enumerate() {
        for (second, _) in &prev[i + 1..] {
            let union: HashSet<usize> = first.union(second).copied().collect();
            let all_subsets_frequent = || {
                union.iter().all(|item| {
                    let mut subset = union.clone();
                    subset.remove(item);
                    prev.iter().any(|(frequent, _)| frequent == &subset)
                })
            };
            if union.len() == first.len() + 1
                && all_subsets_frequent()
                && !candidates.contains(&union)
            {
                candidates.push(union);
            }
        }
    }
    candidates
}

fn fit_reference(
    transactions: &[Vec<usize>],
    min_support: f64,
    min_confidence: f64,
) -> (Itemsets, Rules) {
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &item in transactions.iter().flatten() {
        *counts.entry(item).or_insert(0) += 1;
    }
    let mut current: Vec<(HashSet<usize>, f64)> = counts
        .into_iter()
        .map(|(item, count)| {
            let support = count as f64 / transactions.len() as f64;
            (HashSet::from([item]), support)
        })
        .filter(|(_, support)| *support >= min_support)
        .collect();
    let mut frequent = Vec::new();
    while !current.is_empty() {
        frequent.extend(current.clone());
        current = candidates_reference(&current)
            .into_iter()
            .map(|set| {
                let support = Apriori::calculate_support(&set, transactions);
                (set, support)
            })
            .filter(|(_, support)| *support >= min_support)
            .collect();
    }

    let mut rules = Vec::new();
    for (itemset, support) in &frequent {
        let items: Vec<usize> = itemset.iter().copied().collect();
        for mask in 1..(1usize << items.len()) - 1 {
            let (antecedent, consequent): (Vec<_>, Vec<_>) =
                (0..items.len()).partition(|i| mask & (1 << i) != 0);
            let pick =
                |ids: Vec<usize>| -> HashSet<usize> { ids.iter().map(|&i| items[i]).collect() };
            let (antecedent, consequent) = (pick(antecedent), pick(consequent));
            let confidence = support / Apriori::calculate_support(&antecedent, transactions);
            if confidence >= min_confidence {
                let lift = confidence / Apriori::calculate_support(&consequent, transactions);
                rules.push((
                    sorted(antecedent),
                    sorted(consequent),
                    [support, &confidence, &lift].map(|v| v.to_bits()),
                ));
            }
        }
    }
    rules.sort();

    let mut itemsets: Itemsets = frequent
        .into_iter()
        .map(|(set, support)| (sorted(set), support.to_bits()))
        .collect();
    itemsets.sort();
    (itemsets, rules)
}

fn assert_same_result(transactions: &[Vec<usize>], min_support: f64, min_confidence: f64) {
    let mut model = Apriori::new()
        .with_min_support(min_support)
        .with_min_confidence(min_confidence);
    model.fit(transactions);

    let found = model.get_frequent_itemsets();
    assert!(found.windows(2).all(|pair| pair[0].1 >= pair[1].1));
    let mut itemsets: Itemsets = found
        .into_iter()
        .map(|(items, support)| (sorted(items), support.to_bits()))
        .collect();
    itemsets.sort();

    let found = model.get_rules();
    assert!(found
        .windows(2)
        .all(|pair| pair[0].confidence >= pair[1].confidence));
    let mut rules: Rules = found
        .into_iter()
        .map(|rule| {
            (
                sorted(rule.antecedent),
                sorted(rule.consequent),
                [rule.support, rule.confidence, rule.lift].map(f64::to_bits),
            )
        })
        .collect();
    rules.sort();

    let expected = fit_reference(transactions, min_support, min_confidence);
    assert_eq!(
        (itemsets, rules),
        expected,
        "support {min_support}, confidence {min_confidence}, {transactions:?}"
    );
}

#[test]
fn itemsets_and_rules_match_the_reference() {
    let mut state = 0x2545_F491_4F6C_DD1D;
    for case in 0..60 {
        let n_items = 1 + next_rand(&mut state) % 6;
        // Items repeat inside a transaction, and some transactions are empty.
        let transactions: Vec<Vec<usize>> = (0..1 + case)
            .map(|_| {
                (0..next_rand(&mut state) % 7)
                    .map(|_| next_rand(&mut state) % n_items * 1000)
                    .collect()
            })
            .collect();
        for min_support in [0.0, 0.1, 0.3, 0.6] {
            for min_confidence in [0.0, 0.5, 1.0] {
                assert_same_result(&transactions, min_support, min_confidence);
            }
        }
    }
}

/// A 1-itemset counts every occurrence, so its support can exceed 1; a rule
/// counts transactions. Both quirks must survive.
#[test]
fn repeated_items_keep_both_support_definitions() {
    let transactions = vec![vec![1, 1, 1, 2], vec![1, 2, 2], vec![3, 3], vec![]];
    for min_support in [0.0, 0.25, 0.5, 0.75, 1.0] {
        assert_same_result(&transactions, min_support, 0.0);
    }

    let mut model = Apriori::new().with_min_support(0.5);
    model.fit(&transactions);
    assert!(model.get_frequent_itemsets().contains(&(vec![1], 1.0)));
    assert!(model.get_rules().iter().all(|rule| rule.confidence == 1.0));
}

#[test]
fn no_transactions_and_only_empty_ones() {
    assert_same_result(&[vec![]], 0.0, 0.0);
    let mut model = Apriori::new();
    model.fit(&[]);
    assert!(model.get_frequent_itemsets().is_empty());
    assert!(model.get_rules().is_empty());
}

/// With fewer than two frequent items `fit` returns early. It must still
/// replace the results of an earlier fit.
#[test]
fn refit_with_one_or_no_frequent_item_drops_old_results() {
    let mut model = Apriori::new().with_min_support(0.5);
    for (transactions, itemsets) in [
        (vec![vec![7], vec![7, 7], vec![]], vec![(vec![7], 1.0)]),
        (vec![vec![1], vec![2], vec![3]], Vec::new()),
    ] {
        model.fit(&[vec![1, 2], vec![1, 2]]);
        assert!(!model.get_rules().is_empty());
        model.fit(&transactions);
        assert_eq!(model.get_frequent_itemsets(), itemsets);
        assert!(model.get_rules().is_empty());
        assert_same_result(&transactions, 0.5, 0.0);
    }
}
