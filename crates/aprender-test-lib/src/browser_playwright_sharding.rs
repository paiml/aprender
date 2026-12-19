//! Wave 9C: Playwright `--shard=i/n` Deterministic Sharding & Multi-Worker Concurrent Suite Runner
//! (`ShardSpec::parse`, `partition_shard`, `run_sharded_concurrent`) for zero-overlap CI parallelism.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::sync::Arc;
use std::time::Instant;

/// 1-based Playwright-compatible shard specification (`--shard=index/total`, e.g. `1/4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardSpec {
    /// 1-based shard index (`1..=total`).
    pub index: usize,
    /// Total number of shards (`>= 1`).
    pub total: usize,
}

impl ShardSpec {
    /// Create and validate a 1-based shard spec.
    pub fn new(index: usize, total: usize) -> ProbarResult<Self> {
        if total == 0 || index == 0 || index > total {
            return Err(ProbarError::PageError {
                message: format!(
                    "Invalid shard spec {index}/{total}: expected 1 <= index <= total"
                ),
            });
        }
        Ok(Self { index, total })
    }

    /// Parse Playwright `--shard=i/n` syntax (e.g. `"2/4"`).
    pub fn parse(spec: &str) -> ProbarResult<Self> {
        let (a, b) = spec
            .trim()
            .split_once('/')
            .ok_or_else(|| ProbarError::PageError {
                message: format!("Invalid shard string {spec:?}: expected \"<index>/<total>\""),
            })?;
        let index: usize = a.trim().parse().map_err(|e| ProbarError::PageError {
            message: format!("Invalid shard index {a:?}: {e}"),
        })?;
        let total: usize = b.trim().parse().map_err(|e| ProbarError::PageError {
            message: format!("Invalid shard total {b:?}: {e}"),
        })?;
        Self::new(index, total)
    }

    /// Deterministically select the exact disjoint slice of `items` assigned to this shard
    /// using round-robin assignment (every item belongs to exactly one shard across `1..=total`).
    #[must_use]
    pub fn partition<T: Clone>(&self, items: &[T]) -> Vec<T> {
        let target_rem = self.index - 1;
        items
            .iter()
            .enumerate()
            .filter(|(i, _)| i % self.total == target_rem)
            .map(|(_, item)| item.clone())
            .collect()
    }
}

/// Outcome of a single sharded test item executed in a concurrent worker pool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardItemOutcome {
    /// Item label / test name.
    pub name: String,
    /// Whether the item succeeded.
    pub passed: bool,
    /// Execution duration in milliseconds.
    pub duration_ms: u64,
    /// Optional error message on failure.
    pub error: Option<String>,
}

/// Aggregated report for a sharded parallel run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardRunReport {
    /// Shard spec executed.
    pub shard: ShardSpec,
    /// Maximum worker concurrency used.
    pub workers: usize,
    /// Total elapsed wall time in milliseconds.
    pub wall_ms: u64,
    /// Per-item outcomes in deterministic input order.
    pub outcomes: Vec<ShardItemOutcome>,
}

impl ShardRunReport {
    /// Number of passed items in this shard.
    #[must_use]
    pub fn passed_count(&self) -> usize {
        self.outcomes.iter().filter(|o| o.passed).count()
    }

    /// Number of failed items in this shard.
    #[must_use]
    pub fn failed_count(&self) -> usize {
        self.outcomes.iter().filter(|o| !o.passed).count()
    }
}

/// Execute the items belonging to `shard` concurrently with up to `workers` in-flight tasks
/// (semaphore-bounded Tokio pool, deterministic output order).
pub async fn run_sharded_concurrent<F, Fut>(
    all_items: &[String],
    shard: ShardSpec,
    workers: usize,
    runner: F,
) -> ShardRunReport
where
    F: Fn(String) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = ProbarResult<()>> + Send + 'static,
{
    let assigned = shard.partition(all_items);
    let max_workers = workers.max(1);
    let sem = Arc::new(tokio::sync::Semaphore::new(max_workers));
    let runner = Arc::new(runner);
    let t0 = Instant::now();

    let mut handles = Vec::with_capacity(assigned.len());
    for name in assigned {
        let sem_c = Arc::clone(&sem);
        let run_c = Arc::clone(&runner);
        let task_name = name.clone();
        handles.push((
            name,
            tokio::spawn(async move {
                let _permit = sem_c.acquire_owned().await;
                let item_t0 = Instant::now();
                let res = run_c(task_name.clone()).await;
                let duration_ms = u64::try_from(item_t0.elapsed().as_millis()).unwrap_or(u64::MAX);
                match res {
                    Ok(()) => ShardItemOutcome {
                        name: task_name,
                        passed: true,
                        duration_ms,
                        error: None,
                    },
                    Err(e) => ShardItemOutcome {
                        name: task_name,
                        passed: false,
                        duration_ms,
                        error: Some(e.to_string()),
                    },
                }
            }),
        ));
    }

    let mut outcomes = Vec::with_capacity(handles.len());
    for (name, h) in handles {
        match h.await {
            Ok(o) => outcomes.push(o),
            Err(e) => outcomes.push(ShardItemOutcome {
                name,
                passed: false,
                duration_ms: 0,
                error: Some(format!("join error: {e}")),
            }),
        }
    }

    ShardRunReport {
        shard,
        workers: max_workers,
        wall_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        outcomes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_partition_is_disjoint_and_exhaustive() {
        let items: Vec<usize> = (0..11).collect();
        let mut seen = Vec::new();
        for idx in 1..=3 {
            let spec = ShardSpec::parse(&format!("{idx}/3")).unwrap();
            seen.extend(spec.partition(&items));
        }
        seen.sort_unstable();
        assert_eq!(seen, items);
        assert!(ShardSpec::parse("0/3").is_err());
        assert!(ShardSpec::parse("4/3").is_err());
        assert!(ShardSpec::parse("bad").is_err());
    }

    #[tokio::test]
    async fn sharded_concurrent_runner_executes_disjoint_slice() {
        let items: Vec<String> = (0..6).map(|i| format!("spec_{i}")).collect();
        let shard = ShardSpec::parse("1/2").unwrap();
        let rep = run_sharded_concurrent(&items, shard, 2, |name| async move {
            if name == "spec_2" {
                Err(ProbarError::AssertionError {
                    message: "seeded failure".into(),
                })
            } else {
                Ok(())
            }
        })
        .await;
        assert_eq!(rep.outcomes.len(), 3);
        assert_eq!(rep.passed_count(), 2);
        assert_eq!(rep.failed_count(), 1);
    }
}
