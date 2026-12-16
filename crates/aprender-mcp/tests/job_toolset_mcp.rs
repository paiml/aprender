//! F-MCP-001..005 tests for `TrainToolSet` over `Arc<dyn JobController>` (zero subprocesses).

use aprender_mcp::job_toolset::{
    resolve_tool_name, JobController, JobStatusView, StartJobRequest, TrainToolSet, PRIMARY_TOOLS,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

struct InMemoryController {
    jobs: Mutex<BTreeMap<String, JobStatusView>>,
}

impl InMemoryController {
    fn new() -> Self {
        Self {
            jobs: Mutex::new(BTreeMap::new()),
        }
    }
}

impl JobController for InMemoryController {
    fn start_job(&self, req: StartJobRequest) -> Result<JobStatusView, String> {
        let mut g = self.jobs.lock().expect("lock");
        let id = format!("job_{}", g.len() + 1);
        let view = JobStatusView {
            job_id: id.clone(),
            state: if req.dry_run { "planned" } else { "running" }.into(),
            step: 0,
            message: Some(req.recipe_path),
        };
        g.insert(id, view.clone());
        Ok(view)
    }

    fn job_status(&self, job_id: &str) -> Result<JobStatusView, String> {
        self.jobs
            .lock()
            .expect("lock")
            .get(job_id)
            .cloned()
            .ok_or_else(|| format!("unknown job: {job_id}"))
    }

    fn cancel_job(&self, job_id: &str) -> Result<JobStatusView, String> {
        let mut g = self.jobs.lock().expect("lock");
        let job = g
            .get_mut(job_id)
            .ok_or_else(|| format!("unknown job: {job_id}"))?;
        job.state = "cancelled".into();
        Ok(job.clone())
    }

    fn list_events(&self, job_id: &str, limit: usize) -> Result<Vec<Value>, String> {
        let _ = self.job_status(job_id)?;
        Ok((0..limit.min(3))
            .map(|i| json!({"seq": i + 1, "job_id": job_id}))
            .collect())
    }
}

#[test]
fn primary_names_and_dot_aliases_dispatch_in_process() {
    let ts = TrainToolSet::new(Arc::new(InMemoryController::new()));
    assert_eq!(ts.tool_names(), &PRIMARY_TOOLS);
    assert_eq!(
        resolve_tool_name("apr.train.start"),
        Some("apr_train_start")
    );
    assert_eq!(
        resolve_tool_name("apr.train.cancel"),
        Some("apr_train_cancel")
    );

    let started = ts
        .call(
            "apr_train_start",
            &json!({"recipe_path": "qlora.yaml", "dry_run": false}),
        )
        .expect("start");
    let job_id = started["job_id"].as_str().expect("id");
    assert_eq!(started["state"], "running");

    // Alias dispatch must hit the same in-process state.
    let status = ts
        .call("apr.train.status", &json!({"job_id": job_id}))
        .expect("status");
    assert_eq!(status["state"], "running");

    let ev = ts
        .call("apr_train_events", &json!({"job_id": job_id, "limit": 2}))
        .expect("events");
    assert_eq!(ev["events"].as_array().expect("arr").len(), 2);

    let cancelled = ts
        .call("apr.train.cancel", &json!({"job_id": job_id}))
        .expect("cancel");
    assert_eq!(cancelled["state"], "cancelled");
}

#[test]
fn refuses_unknown_tool_empty_recipe_and_traversal_job_id() {
    let ts = TrainToolSet::new(Arc::new(InMemoryController::new()));
    assert!(ts.call("apr_train_nonexistent", &json!({})).is_err());
    assert!(ts
        .call("apr_train_start", &json!({"recipe_path": "  "}))
        .is_err());
    assert!(ts
        .call("apr_train_status", &json!({"job_id": "../etc"}))
        .is_err());
    assert!(ts.call("apr_train_status", &json!({})).is_err());
}
