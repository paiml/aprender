//! Wave 11A: Distributed Remote Worker Grid & CDP Pool Scheduler (`GridEndpoint`,
//! `GridScheduler`, `run_distributed_grid`), closing `CRUX-2703` (`roadmap-grid`)
//! with Playwright `connectOverCDP` + Selenium Grid multi-endpoint parity.

use crate::result::{ProbarError, ProbarResult};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::sync::Arc;
use std::time::Instant;

/// A remote browser worker endpoint in a distributed Probar grid
/// (Selenium Grid / Browserless / Docker / remote `ssh` Chrome CDP host).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridEndpoint {
    /// Human-readable worker node name (e.g. `"mac-studio-1"`, `"gpu-node-a"`).
    pub name: String,
    /// Remote CDP WebSocket or HTTP endpoint URL (`ws://...` or `http://host:9222`).
    pub cdp_url: String,
    /// Maximum concurrent tabs/sessions allowed on this remote worker.
    pub max_concurrency: usize,
    /// Optional capability tags (e.g. `["gpu", "linux", "wasm-threads"]`).
    pub tags: Vec<String>,
}

impl GridEndpoint {
    /// Create a new remote grid worker endpoint.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        cdp_url: impl Into<String>,
        max_concurrency: usize,
    ) -> Self {
        Self {
            name: name.into(),
            cdp_url: cdp_url.into(),
            max_concurrency: max_concurrency.max(1),
            tags: Vec::new(),
        }
    }

    /// Attach capability tags for tag-filtered scheduling.
    #[must_use]
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }
}

/// Per-spec execution outcome from a distributed grid worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridSpecOutcome {
    /// Spec / test identifier.
    pub spec: String,
    /// Worker endpoint name that executed this spec.
    pub worker_name: String,
    /// Whether the spec passed.
    pub passed: bool,
    /// Execution time in milliseconds.
    pub duration_ms: u64,
    /// Optional failure message.
    pub error: Option<String>,
}

/// Aggregated report across all remote grid workers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridRunReport {
    /// Total elapsed wall time across the distributed grid in milliseconds.
    pub wall_ms: u64,
    /// Number of remote worker endpoints that participated.
    pub worker_count: usize,
    /// Per-spec outcomes in deterministic input order.
    pub outcomes: Vec<GridSpecOutcome>,
}

impl GridRunReport {
    /// Count passed specs.
    #[must_use]
    pub fn passed_count(&self) -> usize {
        self.outcomes.iter().filter(|o| o.passed).count()
    }

    /// Count failed specs.
    #[must_use]
    pub fn failed_count(&self) -> usize {
        self.outcomes.iter().filter(|o| !o.passed).count()
    }
}

/// Deterministic weighted round-robin scheduler for distributed remote browser workers.
#[derive(Debug, Clone)]
pub struct GridScheduler {
    endpoints: Vec<GridEndpoint>,
}

impl GridScheduler {
    /// Construct a scheduler over one or more remote worker endpoints.
    pub fn new(endpoints: Vec<GridEndpoint>) -> ProbarResult<Self> {
        if endpoints.is_empty() {
            return Err(ProbarError::PageError {
                message: "GridScheduler requires at least one GridEndpoint".to_string(),
            });
        }
        let mut seen = std::collections::HashSet::new();
        for ep in &endpoints {
            if !seen.insert(&ep.name) {
                return Err(ProbarError::PageError {
                    message: format!("Duplicate GridEndpoint name {:?}", ep.name),
                });
            }
        }
        Ok(Self { endpoints })
    }

    /// Filter endpoints matching every required tag.
    #[must_use]
    pub fn filter_by_tags(&self, required_tags: &[&str]) -> Vec<GridEndpoint> {
        self.endpoints
            .iter()
            .filter(|ep| {
                required_tags
                    .iter()
                    .all(|req| ep.tags.iter().any(|t| t == req))
            })
            .cloned()
            .collect()
    }

    /// Deterministically assign each spec to a remote endpoint using capacity-weighted round-robin
    /// without materializing a large ring buffer.
    #[must_use]
    pub fn assign_specs(&self, specs: &[String]) -> Vec<(GridEndpoint, String)> {
        let weights: Vec<usize> = self
            .endpoints
            .iter()
            .map(|ep| ep.max_concurrency.clamp(1, 1024))
            .collect();
        let total_weight: usize = weights.iter().sum::<usize>().max(1);
        specs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let mut slot = i % total_weight;
                let mut chosen = &self.endpoints[0];
                for (ep, &w) in self.endpoints.iter().zip(weights.iter()) {
                    if slot < w {
                        chosen = ep;
                        break;
                    }
                    slot -= w;
                }
                (chosen.clone(), s.clone())
            })
            .collect()
    }
}

/// Execute `specs` across the remote endpoints in `scheduler`, enforcing each endpoint's
/// `max_concurrency` semaphore while running all remote workers concurrently.
pub async fn run_distributed_grid<F, Fut>(
    scheduler: &GridScheduler,
    specs: &[String],
    runner: F,
) -> GridRunReport
where
    F: Fn(GridEndpoint, String) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = ProbarResult<()>> + Send + 'static,
{
    run_distributed_grid_with_timeout(
        scheduler,
        specs,
        std::time::Duration::from_secs(300),
        runner,
    )
    .await
}

/// Execute `specs` across remote grid endpoints with an explicit per-spec execution timeout.
pub async fn run_distributed_grid_with_timeout<F, Fut>(
    scheduler: &GridScheduler,
    specs: &[String],
    per_spec_timeout: std::time::Duration,
    runner: F,
) -> GridRunReport
where
    F: Fn(GridEndpoint, String) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = ProbarResult<()>> + Send + 'static,
{
    let t0 = Instant::now();
    let assignments = scheduler.assign_specs(specs);
    let mut semaphores: std::collections::HashMap<String, Arc<tokio::sync::Semaphore>> =
        std::collections::HashMap::new();
    for ep in &scheduler.endpoints {
        semaphores.insert(
            ep.name.clone(),
            Arc::new(tokio::sync::Semaphore::new(ep.max_concurrency.max(1))),
        );
    }

    let runner = Arc::new(runner);
    let total = assignments.len();
    let mut join_set = tokio::task::JoinSet::new();
    for (idx, (ep, spec)) in assignments.into_iter().enumerate() {
        let sem = semaphores
            .get(&ep.name)
            .cloned()
            .unwrap_or_else(|| Arc::new(tokio::sync::Semaphore::new(1)));
        let run_c = Arc::clone(&runner);
        let worker_name = ep.name.clone();
        let spec_name = spec.clone();
        join_set.spawn(async move {
            let Ok(_permit) = sem.acquire_owned().await else {
                return (
                    idx,
                    GridSpecOutcome {
                        spec: spec_name,
                        worker_name,
                        passed: false,
                        duration_ms: 0,
                        error: Some("worker semaphore closed".to_string()),
                    },
                );
            };
            let st0 = Instant::now();
            let res = match tokio::time::timeout(per_spec_timeout, run_c(ep, spec_name.clone()))
                .await
            {
                Ok(inner) => inner,
                Err(_) => Err(ProbarError::PageError {
                    message: format!(
                        "Grid spec {spec_name:?} on worker {worker_name:?} timed out after {}ms",
                        per_spec_timeout.as_millis()
                    ),
                }),
            };
            let duration_ms = u64::try_from(st0.elapsed().as_millis()).unwrap_or(u64::MAX);
            let outcome = match res {
                Ok(()) => GridSpecOutcome {
                    spec: spec_name,
                    worker_name,
                    passed: true,
                    duration_ms,
                    error: None,
                },
                Err(e) => GridSpecOutcome {
                    spec: spec_name,
                    worker_name,
                    passed: false,
                    duration_ms,
                    error: Some(e.to_string()),
                },
            };
            (idx, outcome)
        });
    }

    let mut ordered: Vec<Option<GridSpecOutcome>> = vec![None; total];
    while let Some(res) = join_set.join_next().await {
        if let Ok((idx, outcome)) = res {
            if idx < ordered.len() {
                ordered[idx] = Some(outcome);
            }
        }
    }
    let outcomes: Vec<GridSpecOutcome> = ordered
        .into_iter()
        .enumerate()
        .map(|(idx, slot)| {
            slot.unwrap_or_else(|| GridSpecOutcome {
                spec: specs.get(idx).cloned().unwrap_or_default(),
                worker_name: "unknown".to_string(),
                passed: false,
                duration_ms: 0,
                error: Some("worker task panicked".to_string()),
            })
        })
        .collect();

    GridRunReport {
        wall_ms: u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
        worker_count: scheduler.endpoints.len(),
        outcomes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_scheduler_weights_assignments_and_filters_tags() {
        let ep1 = GridEndpoint::new("mac-1", "ws://10.0.0.2:9222", 2)
            .with_tags(vec!["arm64".into(), "wasm".into()]);
        let ep2 = GridEndpoint::new("linux-1", "ws://10.0.0.3:9222", 1)
            .with_tags(vec!["x86_64".into(), "wasm".into()]);
        let sched = GridScheduler::new(vec![ep1, ep2]).unwrap();
        assert_eq!(sched.filter_by_tags(&["wasm"]).len(), 2);
        assert_eq!(sched.filter_by_tags(&["arm64"]).len(), 1);
        let specs: Vec<String> = (1..=6).map(|i| format!("s{i}")).collect();
        let assigned = sched.assign_specs(&specs);
        assert_eq!(assigned.len(), 6);
        assert_eq!(
            assigned.iter().filter(|(e, _)| e.name == "mac-1").count(),
            4
        );
        assert_eq!(
            assigned.iter().filter(|(e, _)| e.name == "linux-1").count(),
            2
        );
    }
}
