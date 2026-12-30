//! Pattern mining algorithms for association rule discovery.
//!
//! This module provides algorithms for discovering patterns in transactional data,
//! particularly association rules used in market basket analysis.
//!
//! # Algorithms
//!
//! - [`Apriori`]: Frequent itemset mining and association rule generation
//!
//! # Example
//!
//! ```
//! use aprender::mining::Apriori;
//!
//! // Market basket transactions (each transaction is a set of item IDs)
//! let transactions = vec![
//!     vec![1, 2, 3],    // Transaction 1: items 1, 2, 3
//!     vec![1, 2],       // Transaction 2: items 1, 2
//!     vec![1, 3],       // Transaction 3: items 1, 3
//!     vec![2, 3],       // Transaction 4: items 2, 3
//! ];
//!
//! // Find frequent itemsets with minimum support 0.5 (50%)
//! let mut apriori = Apriori::new()
//!     .with_min_support(0.5)
//!     .with_min_confidence(0.7);
//!
//! apriori.fit(&transactions);
//!
//! // Get association rules
//! let rules = apriori.get_rules();
//! for rule in rules {
//!     println!("{:?} => {:?} (conf={:.2}, lift={:.2})",
//!         rule.antecedent, rule.consequent, rule.confidence, rule.lift);
//! }
//! ```

use std::collections::{HashMap, HashSet};

/// Association rule: antecedent => consequent
#[derive(Debug, Clone, PartialEq)]
pub struct AssociationRule {
    /// Items in the antecedent (left side)
    pub antecedent: Vec<usize>,
    /// Items in the consequent (right side)
    pub consequent: Vec<usize>,
    /// Support: P(antecedent ∪ consequent)
    pub support: f64,
    /// Confidence: P(consequent | antecedent) = support / P(antecedent)
    pub confidence: f64,
    /// Lift: confidence / P(consequent)
    pub lift: f64,
}

/// Apriori algorithm for frequent itemset mining and association rule generation.
///
/// The Apriori algorithm discovers frequent itemsets in transactional data
/// and generates association rules based on support and confidence thresholds.
///
/// # Algorithm
///
/// 1. Find frequent 1-itemsets (support >= `min_support`)
/// 2. Generate candidate k-itemsets from frequent (k-1)-itemsets
/// 3. Prune candidates that don't meet minimum support
/// 4. Repeat until no more frequent itemsets can be generated
/// 5. Generate association rules from frequent itemsets
/// 6. Filter rules by minimum confidence
///
/// # Parameters
///
/// - `min_support`: Minimum support threshold (0.0 to 1.0)
/// - `min_confidence`: Minimum confidence threshold (0.0 to 1.0)
///
/// # Example
///
/// ```
/// use aprender::mining::Apriori;
///
/// let transactions = vec![
///     vec![1, 2, 3],
///     vec![1, 2],
///     vec![1, 3],
///     vec![2, 3],
/// ];
///
/// let mut apriori = Apriori::new()
///     .with_min_support(0.5)
///     .with_min_confidence(0.7);
///
/// apriori.fit(&transactions);
/// let rules = apriori.get_rules();
/// ```
#[derive(Debug, Clone)]
pub struct Apriori {
    min_support: f64,
    min_confidence: f64,
    frequent_itemsets: Vec<(Vec<usize>, f64)>, // (items ascending, support)
    rules: Vec<AssociationRule>,
}

/// Transactions containing each frequent item, by ascending position.
///
/// The support of an itemset is then the size of an intersection of sorted
/// lists, with no need to search every transaction.
struct TransactionIndex {
    /// The frequent items, ascending.
    items: Vec<usize>,
    /// `positions[i]` belongs to `items[i]`.
    positions: Vec<Vec<usize>>,
    n_transactions: usize,
}

impl TransactionIndex {
    /// `frequent_1_itemsets` must be in ascending order.
    fn new(transactions: &[Vec<usize>], frequent_1_itemsets: &[(Vec<usize>, f64)]) -> Self {
        let items: Vec<usize> = frequent_1_itemsets
            .iter()
            .map(|(itemset, _)| itemset[0])
            .collect();
        let mut positions = vec![Vec::new(); items.len()];
        for (position, transaction) in transactions.iter().enumerate() {
            for item in transaction {
                if let Ok(slot) = items.binary_search(item) {
                    let list: &mut Vec<usize> = &mut positions[slot];
                    // An item repeated in one transaction counts once
                    if list.last() != Some(&position) {
                        list.push(position);
                    }
                }
            }
        }
        Self {
            items,
            positions,
            n_transactions: transactions.len(),
        }
    }

    /// Positions of the transactions containing `item`, which must be frequent.
    fn positions_of(&self, item: usize) -> &[usize] {
        let slot = self.items.binary_search(&item);
        &self.positions[slot.expect("Itemsets are made of frequent items")]
    }

    /// Fraction of transactions containing all `items`, which must be
    /// non-empty and frequent. Equal to [`Apriori::calculate_support`].
    fn support(&self, items: &[usize]) -> f64 {
        let mut common = self.positions_of(items[0]).to_vec();
        for &item in &items[1..] {
            let list = self.positions_of(item);
            let mut next = 0;
            common.retain(|&position| {
                while next < list.len() && list[next] < position {
                    next += 1;
                }
                list.get(next) == Some(&position)
            });
        }
        common.len() as f64 / self.n_transactions as f64
    }
}

impl Apriori {
    /// Create a new Apriori instance with default parameters.
    ///
    /// # Default Parameters
    ///
    /// - `min_support`: 0.1 (10%)
    /// - `min_confidence`: 0.5 (50%)
    #[must_use]
    pub fn new() -> Self {
        Self {
            min_support: 0.1,
            min_confidence: 0.5,
            frequent_itemsets: Vec::new(),
            rules: Vec::new(),
        }
    }

    /// Set the minimum support threshold.
    ///
    /// # Arguments
    ///
    /// * `min_support` - Minimum support (0.0 to 1.0)
    #[must_use]
    pub fn with_min_support(mut self, min_support: f64) -> Self {
        self.min_support = min_support;
        self
    }

    /// Set the minimum confidence threshold.
    ///
    /// # Arguments
    ///
    /// * `min_confidence` - Minimum confidence (0.0 to 1.0)
    #[must_use]
    pub fn with_min_confidence(mut self, min_confidence: f64) -> Self {
        self.min_confidence = min_confidence;
        self
    }

    /// Find all frequent 1-itemsets, by ascending item.
    fn find_frequent_1_itemsets(&self, transactions: &[Vec<usize>]) -> Vec<(Vec<usize>, f64)> {
        let mut item_counts: HashMap<usize, usize> = HashMap::new();

        // Count occurrences of each item
        for transaction in transactions {
            for &item in transaction {
                *item_counts.entry(item).or_insert(0) += 1;
            }
        }

        // Filter by minimum support
        let n_transactions = transactions.len() as f64;
        let mut frequent_1_itemsets = Vec::new();

        for (item, count) in item_counts {
            let support = count as f64 / n_transactions;
            if support >= self.min_support {
                frequent_1_itemsets.push((vec![item], support));
            }
        }

        frequent_1_itemsets.sort_unstable_by_key(|(itemset, _)| itemset[0]);
        frequent_1_itemsets
    }

    /// Generate candidate k-itemsets from frequent (k-1)-itemsets.
    ///
    /// `prev_itemsets` must be in lexicographic order; the result is too. Each
    /// candidate is built once, from the two subsets that lack its last and its
    /// second-to-last item, so there are no duplicates to search for.
    fn generate_candidates(prev_itemsets: &[(Vec<usize>, f64)]) -> Vec<Vec<usize>> {
        let frequent: HashSet<&[usize]> = prev_itemsets
            .iter()
            .map(|(itemset, _)| itemset.as_slice())
            .collect();
        let mut candidates = Vec::new();

        for (i, (first, _)) in prev_itemsets.iter().enumerate() {
            let prefix = &first[..first.len() - 1];

            // Join step: the itemsets sharing this prefix are adjacent
            for (second, _) in &prev_itemsets[i + 1..] {
                let Some(last) = second.strip_prefix(prefix) else {
                    break;
                };
                let mut candidate = first.clone();
                candidate.extend_from_slice(last);

                // Prune step: ensure all (k-1)-subsets are frequent
                if !Self::has_infrequent_subset(&candidate, &frequent) {
                    candidates.push(candidate);
                }
            }
        }

        candidates
    }

    /// Check if an itemset has any infrequent subset one item smaller.
    fn has_infrequent_subset(itemset: &[usize], frequent: &HashSet<&[usize]>) -> bool {
        let mut subset = Vec::with_capacity(itemset.len());
        (0..itemset.len()).any(|skipped| {
            subset.clear();
            subset.extend_from_slice(&itemset[..skipped]);
            subset.extend_from_slice(&itemset[skipped + 1..]);
            !frequent.contains(subset.as_slice())
        })
    }

    /// Prune candidates by minimum support.
    fn prune_candidates(
        &self,
        candidates: Vec<Vec<usize>>,
        index: &TransactionIndex,
    ) -> Vec<(Vec<usize>, f64)> {
        let mut frequent = Vec::new();

        for candidate in candidates {
            let support = index.support(&candidate);
            if support >= self.min_support {
                frequent.push((candidate, support));
            }
        }

        frequent
    }

    /// Generate association rules from frequent itemsets.
    ///
    /// Every subset of a frequent itemset passed the prune step, so its support
    /// is already known. The supports of single items are taken from `index`:
    /// the frequent 1-itemsets count an item once per occurrence, a rule counts
    /// it once per transaction.
    fn generate_rules(&mut self, index: &TransactionIndex) {
        let mut rules = Vec::new();
        let supports: HashMap<&[usize], f64> = self
            .frequent_itemsets
            .iter()
            .map(|(itemset, support)| match itemset.len() {
                1 => (itemset.as_slice(), index.support(itemset)),
                _ => (itemset.as_slice(), *support),
            })
            .collect();

        // For each frequent itemset with at least 2 items
        for (items, itemset_support) in &self.frequent_itemsets {
            if items.len() < 2 {
                continue;
            }

            // Generate all non-empty proper subsets as antecedents
            for antecedent in self.generate_subsets(items) {
                if antecedent.is_empty() || antecedent.len() == items.len() {
                    continue; // Skip empty and full sets
                }

                // Calculate confidence = support(itemset) / support(antecedent)
                let confidence = itemset_support / supports[antecedent.as_slice()];

                if confidence >= self.min_confidence {
                    // Consequent = itemset \ antecedent
                    let consequent: Vec<usize> = items
                        .iter()
                        .filter(|item| !antecedent.contains(item))
                        .copied()
                        .collect();

                    // Calculate lift = confidence / support(consequent)
                    let lift = confidence / supports[consequent.as_slice()];

                    rules.push(AssociationRule {
                        antecedent,
                        consequent,
                        support: *itemset_support,
                        confidence,
                        lift,
                    });
                }
            }
        }

        self.rules = rules;
    }

    /// Generate all non-empty subsets of items.
    #[allow(clippy::unused_self)]
    fn generate_subsets(&self, items: &[usize]) -> Vec<Vec<usize>> {
        let mut subsets = Vec::new();
        let n = items.len();

        // Generate all 2^n - 1 non-empty subsets (skip 0 and 2^n - 1)
        for mask in 1..(1 << n) {
            let mut subset = Vec::new();
            for (i, &item) in items.iter().enumerate() {
                if (mask & (1 << i)) != 0 {
                    subset.push(item);
                }
            }
            subsets.push(subset);
        }

        subsets
    }

    /// Fit the Apriori algorithm on transaction data.
    ///
    /// # Arguments
    ///
    /// * `transactions` - Vector of transactions, where each transaction is a vector of item IDs
    pub fn fit(&mut self, transactions: &[Vec<usize>]) {
        if transactions.is_empty() {
            self.frequent_itemsets = Vec::new();
            self.rules = Vec::new();
            return;
        }

        self.frequent_itemsets = Vec::new();

        // Step 1: Find frequent 1-itemsets
        let mut current_itemsets = self.find_frequent_1_itemsets(transactions);
        if current_itemsets.len() < 2 {
            // Nothing to combine, so no larger itemset and no rule
            self.frequent_itemsets = current_itemsets;
            self.rules = Vec::new();
            return;
        }
        let index = TransactionIndex::new(transactions, &current_itemsets);

        // Step 2: Iteratively generate frequent k-itemsets (k >= 2)
        loop {
            if current_itemsets.is_empty() {
                break;
            }

            // Add current frequent itemsets to results
            self.frequent_itemsets.extend(current_itemsets.clone());

            // Generate candidates for next level
            let candidates = Self::generate_candidates(&current_itemsets);
            if candidates.is_empty() {
                break;
            }

            // Prune candidates by support
            current_itemsets = self.prune_candidates(candidates, &index);
        }

        // Step 3: Generate association rules from frequent itemsets
        self.generate_rules(&index);

        // Sort frequent itemsets by support descending
        self.frequent_itemsets.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .expect("Support values must be valid f64 (not NaN)")
        });

        // Sort rules by confidence descending
        self.rules.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .expect("Confidence values must be valid f64 (not NaN)")
        });
    }

    /// Get the discovered frequent itemsets.
    ///
    /// Returns a vector of (itemset, support) tuples sorted by support descending.
    #[must_use]
    pub fn get_frequent_itemsets(&self) -> Vec<(Vec<usize>, f64)> {
        self.frequent_itemsets.clone()
    }

    /// Get the generated association rules.
    ///
    /// Returns rules sorted by confidence descending.
    #[must_use]
    pub fn get_rules(&self) -> Vec<AssociationRule> {
        self.rules.clone()
    }

    /// Calculate support for a specific itemset.
    ///
    /// # Arguments
    ///
    /// * `itemset` - The itemset to calculate support for
    /// * `transactions` - Transaction data
    ///
    /// # Returns
    ///
    /// Support value (0.0 to 1.0)
    #[must_use]
    pub fn calculate_support(itemset: &HashSet<usize>, transactions: &[Vec<usize>]) -> f64 {
        if transactions.is_empty() {
            return 0.0;
        }

        let mut count = 0;

        for transaction in transactions {
            // Check if all items in itemset appear in this transaction
            if itemset.iter().all(|item| transaction.contains(item)) {
                count += 1;
            }
        }

        f64::from(count) / transactions.len() as f64
    }
}

impl Default for Apriori {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "mining_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_apriori_reference.rs"]
mod tests_apriori_reference;
