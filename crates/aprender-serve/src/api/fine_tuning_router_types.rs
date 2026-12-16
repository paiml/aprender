//! Shared state and JSON payload types for [`crate::api::fine_tuning_router`] (`#8662` Track A PR 14).

use crate::api::admin_auth::AdminAuthPolicy;
use crate::api::files_store::FilesStore;
use crate::api::fine_tuning_store::FineTuningStore;
use crate::api::fine_tuning_types::FineTuningEvent;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

/// Shared state for [`crate::api::fine_tuning_router::fine_tuning_router`].
#[derive(Clone)]
pub struct FineTuningRouterState {
    /// Bearer auth & loopback policy governing all routes in this router.
    pub auth: AdminAuthPolicy,
    /// Content-addressed `/v1/files` store.
    pub files: Arc<Mutex<FilesStore>>,
    /// Fine-tuning jobs/events/checkpoints store.
    pub jobs: Arc<Mutex<FineTuningStore>>,
}

impl FineTuningRouterState {
    /// Constructs router state with `auth` and a `max_file_bytes` upload cap.
    #[must_use]
    pub fn new(auth: AdminAuthPolicy, max_file_bytes: usize) -> Self {
        Self {
            auth,
            files: Arc::new(Mutex::new(FilesStore::new(max_file_bytes))),
            jobs: Arc::new(Mutex::new(FineTuningStore::new())),
        }
    }
}

/// JSON error envelope returned by fine-tuning and file endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminApiError {
    /// Human-readable error message.
    pub error: String,
}

/// JSON upload payload for `POST /v1/files`.
#[derive(Debug, Clone, Deserialize)]
pub struct UploadFilePayload {
    /// Basename of the uploaded file.
    pub filename: String,
    /// OpenAI-compatible purpose (`fine-tune`, `eval`, `assistants`).
    pub purpose: String,
    /// UTF-8 file contents (e.g. JSONL rows).
    pub content: String,
}

/// Query parameters for `GET /v1/fine_tuning/jobs/:job_id/events`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct EventsQuery {
    /// Return events with `seq > after`.
    pub after: Option<u64>,
    /// Maximum number of events to return (`1..=200`).
    pub limit: Option<usize>,
}

/// Paginated response envelope for `GET /v1/fine_tuning/jobs/:job_id/events`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventsPage {
    /// Event slice for this page.
    pub data: Vec<FineTuningEvent>,
    /// Whether additional events follow after this page.
    pub has_more: bool,
}
