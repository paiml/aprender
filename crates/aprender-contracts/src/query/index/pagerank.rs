//! Pagerank over the contract dependency graph.

use std::collections::HashMap;

use crate::query::types::ContractEntry;

/// The dependency graph in the shape one iteration reads.
struct DependencyGraph {
    /// Per contract: how many dependencies it declares, and the slot in `cited` of every one of
    /// them that names an indexed contract.
    links: Vec<(usize, Vec<usize>)>,
    /// The contracts at least one contract depends on, as positions in the entry list.
    cited: Vec<usize>,
}

impl DependencyGraph {
    fn new(entries: &[ContractEntry], name_index: &HashMap<String, usize>) -> Self {
        let mut slot_of: HashMap<usize, usize> = HashMap::new();
        let mut cited: Vec<usize> = Vec::new();
        let mut links = Vec::with_capacity(entries.len());
        for entry in entries {
            let mut slots = Vec::new();
            for target in entry.depends_on.iter().filter_map(|d| name_index.get(d)) {
                let slot = *slot_of.entry(*target).or_insert_with(|| {
                    cited.push(*target);
                    cited.len() - 1
                });
                slots.push(slot);
            }
            links.push((entry.depends_on.len(), slots));
        }
        Self { links, cited }
    }

    /// One iteration: the scores that follow from `scores`.
    ///
    /// A contract without dependencies (a dangling node) spreads its rank over every contract. All
    /// contracts that nobody depends on receive exactly those shares, in the same order, so one
    /// running sum (`uncited`) serves all of them and only the cited contracts need a sum of their
    /// own. Adding each share to every contract separately was O(n^2) per iteration: about 57
    /// million additions per index build, on a corpus where 131 of 1788 contracts are cited.
    ///
    /// Every sum still adds the same terms in the same order, so the scores are bit-identical to
    /// the direct rule. Collecting the dangling rank first and adding it once would be shorter, but
    /// it reorders the additions and changes the last bits.
    #[allow(clippy::cast_precision_loss)]
    fn step(&self, scores: &[f64], damping: f64) -> Vec<f64> {
        let n_f = scores.len() as f64;
        let base = (1.0 - damping) / n_f;
        let mut uncited = base;
        let mut cited = vec![base; self.cited.len()];
        for (&score, (out_degree, slots)) in scores.iter().zip(&self.links) {
            if *out_degree == 0 {
                let share = damping * score / n_f;
                uncited += share;
                for s in &mut cited {
                    *s += share;
                }
            } else {
                let share = damping * score / *out_degree as f64;
                for &slot in slots {
                    cited[slot] += share;
                }
            }
        }
        let mut next = vec![uncited; scores.len()];
        for (&i, &s) in self.cited.iter().zip(&cited) {
            next[i] = s;
        }
        next
    }
}

/// Pagerank score per contract stem. `name_index` maps a stem to its position in `entries`.
#[allow(clippy::cast_precision_loss)]
pub(super) fn pagerank(
    entries: &[ContractEntry],
    name_index: &HashMap<String, usize>,
    iterations: usize,
    damping: f64,
) -> HashMap<String, f64> {
    let n = entries.len();
    if n == 0 {
        return HashMap::new();
    }
    let graph = DependencyGraph::new(entries, name_index);
    let mut scores: Vec<f64> = vec![1.0 / n as f64; n];
    for _ in 0..iterations {
        scores = graph.step(&scores, damping);
    }
    entries
        .iter()
        .zip(scores)
        .map(|(e, score)| (e.stem.clone(), score))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule as it was first written: every dangling node visits every contract.
    #[allow(clippy::cast_precision_loss)]
    fn direct_rule(
        entries: &[ContractEntry],
        name_index: &HashMap<String, usize>,
        iterations: usize,
        damping: f64,
    ) -> HashMap<String, f64> {
        let n = entries.len();
        let n_f = n as f64;
        let mut scores: Vec<f64> = vec![1.0 / n_f; n];
        for _ in 0..iterations {
            let mut new_scores = vec![(1.0 - damping) / n_f; n];
            for (i, entry) in entries.iter().enumerate() {
                let out_degree = entry.depends_on.len();
                if out_degree == 0 {
                    let share = damping * scores[i] / n_f;
                    for s in &mut new_scores {
                        *s += share;
                    }
                } else {
                    let share = damping * scores[i] / out_degree as f64;
                    for dep in &entry.depends_on {
                        if let Some(&j) = name_index.get(dep) {
                            new_scores[j] += share;
                        }
                    }
                }
            }
            scores = new_scores;
        }
        entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.stem.clone(), scores[i]))
            .collect()
    }

    fn entry(stem: &str, depends_on: &[&str]) -> ContractEntry {
        ContractEntry {
            stem: stem.to_string(),
            path: format!("{stem}.yaml"),
            description: String::new(),
            equations: Vec::new(),
            obligation_types: Vec::new(),
            properties: Vec::new(),
            references: Vec::new(),
            depends_on: depends_on.iter().map(|d| (*d).to_string()).collect(),
            is_registry: false,
            kind: crate::schema::ContractKind::default(),
            obligation_count: 0,
            falsification_count: 0,
            kani_count: 0,
            corpus_text: String::new(),
        }
    }

    /// Same bits, not same to within a tolerance. The graph holds every case the two rules treat
    /// differently: a dangling contract that is cited, one that is not, a dependency on an unknown
    /// stem, the same dependency twice, a self-dependency, a cycle, and two contracts sharing a stem.
    #[test]
    fn scores_are_bit_identical_to_the_direct_rule() {
        let mut entries = vec![
            entry("cited-and-dangling", &[]),
            entry("one-dep", &["cited-and-dangling"]),
            entry("two-deps", &["one-dep", "cited-and-dangling"]),
            entry("lonely", &[]),
            entry("unknown-dep", &["not-in-the-index"]),
            entry("same-dep-twice", &["one-dep", "one-dep", "lonely-2"]),
            entry("self", &["self", "cycle-a"]),
            entry("cycle-a", &["cycle-b"]),
            entry("cycle-b", &["cycle-a"]),
            entry("shared-stem", &[]),
            entry("shared-stem", &["cycle-a"]),
            entry("on-shared", &["shared-stem"]),
        ];
        entries.extend((0..40).map(|i| entry(&format!("lonely-{i}"), &[])));
        let name_index: HashMap<String, usize> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (e.stem.clone(), i))
            .collect();

        for (iterations, damping) in [(1, 0.5), (7, 0.9), (20, 0.85)] {
            let new = pagerank(&entries, &name_index, iterations, damping);
            let old = direct_rule(&entries, &name_index, iterations, damping);
            assert_eq!(new.len(), old.len());
            for (stem, score) in &old {
                assert_eq!(
                    new[stem].to_bits(),
                    score.to_bits(),
                    "{stem} after {iterations} iterations at {damping}"
                );
            }
        }
    }
}
