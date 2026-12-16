//! OpenAI-compatible `/v1/fine_tuning/jobs`, `/cancel`, `/events`, and `/checkpoints` store (`#8662` PR 17–18, `F-HTTP-003`).

pub use crate::api::fine_tuning_types::{
    CreateFineTuningJobRequest, FineTuningCheckpoint, FineTuningEvent, FineTuningJob,
    FineTuningStatus,
};
use std::collections::BTreeMap;

/// In-memory store backing `/v1/fine_tuning/jobs`, `/cancel`, `/events`, and `/checkpoints`.
#[derive(Debug, Clone)]
pub struct FineTuningStore {
    jobs: BTreeMap<String, FineTuningJob>,
    events: BTreeMap<String, Vec<FineTuningEvent>>,
    checkpoints: BTreeMap<String, Vec<FineTuningCheckpoint>>,
    next_seq: u64,
}

impl Default for FineTuningStore {
    fn default() -> Self {
        Self::new()
    }
}

impl FineTuningStore {
    /// Creates an empty fine-tuning job store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            jobs: BTreeMap::new(),
            events: BTreeMap::new(),
            checkpoints: BTreeMap::new(),
            next_seq: 1,
        }
    }

    /// Creates a new fine-tuning job in `Queued` state and logs its initial event.
    pub fn create_job(
        &mut self,
        req: CreateFineTuningJobRequest,
        created_at: u64,
    ) -> Result<FineTuningJob, String> {
        if req.model.trim().is_empty() || req.training_file.trim().is_empty() {
            return Err("model and training_file must be non-empty".into());
        }
        let id = format!("ftjob-{}", self.next_seq);
        self.next_seq += 1;
        let job = FineTuningJob {
            id: id.clone(),
            model: req.model,
            training_file: req.training_file,
            validation_file: req.validation_file,
            status: FineTuningStatus::Queued,
            created_at,
            finished_at: None,
        };
        self.jobs.insert(id.clone(), job.clone());
        self.events.insert(
            id.clone(),
            vec![FineTuningEvent {
                seq: 1,
                created_at,
                level: "info".into(),
                message: "fine-tuning job created".into(),
            }],
        );
        self.checkpoints.insert(id, Vec::new());
        Ok(job)
    }

    /// Returns the job record for `id`, if present.
    #[must_use]
    pub fn get_job(&self, id: &str) -> Option<&FineTuningJob> {
        self.jobs.get(id)
    }

    /// Transitions a non-terminal job to `Cancelled`; refuses cancelling succeeded/failed jobs.
    pub fn cancel_job(&mut self, id: &str, now: u64) -> Result<FineTuningJob, String> {
        let job = self
            .jobs
            .get_mut(id)
            .ok_or_else(|| format!("unknown fine-tuning job: '{id}'"))?;
        match job.status {
            FineTuningStatus::Succeeded | FineTuningStatus::Failed => {
                return Err(format!(
                    "cannot cancel terminal job '{id}' in state {:?}",
                    job.status
                ));
            },
            FineTuningStatus::Cancelled => return Ok(job.clone()),
            FineTuningStatus::Queued | FineTuningStatus::Running => {
                job.status = FineTuningStatus::Cancelled;
                job.finished_at = Some(now);
            },
        }
        let out = job.clone();
        self.push_event(id, now, "warn", "fine-tuning job cancelled")?;
        Ok(out)
    }

    /// Appends a sequenced event to `id`.
    pub fn push_event(
        &mut self,
        id: &str,
        created_at: u64,
        level: &str,
        message: &str,
    ) -> Result<FineTuningEvent, String> {
        let list = self
            .events
            .get_mut(id)
            .ok_or_else(|| format!("unknown fine-tuning job: '{id}'"))?;
        let ev = FineTuningEvent {
            seq: (list.len() as u64) + 1,
            created_at,
            level: level.into(),
            message: message.into(),
        };
        list.push(ev.clone());
        Ok(ev)
    }

    /// Cursor-paginated event listing (`after_seq`, `limit` clamped to `1..=200`).
    pub fn list_events(
        &self,
        id: &str,
        after_seq: Option<u64>,
        limit: usize,
    ) -> Result<(Vec<FineTuningEvent>, bool), String> {
        let list = self
            .events
            .get(id)
            .ok_or_else(|| format!("unknown fine-tuning job: '{id}'"))?;
        let cap = limit.clamp(1, 200);
        let filtered: Vec<_> = list
            .iter()
            .filter(|e| after_seq.is_none_or(|a| e.seq > a))
            .cloned()
            .collect();
        let has_more = filtered.len() > cap;
        Ok((filtered.into_iter().take(cap).collect(), has_more))
    }

    /// Records a checkpoint for `id`.
    pub fn record_checkpoint(
        &mut self,
        id: &str,
        step_number: u64,
        sha256: String,
        created_at: u64,
    ) -> Result<FineTuningCheckpoint, String> {
        let list = self
            .checkpoints
            .get_mut(id)
            .ok_or_else(|| format!("unknown fine-tuning job: '{id}'"))?;
        let ckpt = FineTuningCheckpoint {
            id: format!("ftckpt-{id}-{step_number}"),
            step_number,
            sha256,
            created_at,
        };
        list.push(ckpt.clone());
        Ok(ckpt)
    }

    /// Lists all recorded checkpoints for `id`.
    pub fn list_checkpoints(&self, id: &str) -> Result<Vec<FineTuningCheckpoint>, String> {
        self.checkpoints
            .get(id)
            .cloned()
            .ok_or_else(|| format!("unknown fine-tuning job: '{id}'"))
    }
}
