//! Axum HTTP router for `/v1/files` and `/v1/fine_tuning/jobs` (`#8662` Track A PR 14).

use crate::api::admin_auth::AdminAuthPolicy;
use crate::api::files_store::UploadedFileRecord;
pub use crate::api::fine_tuning_router_types::{
    AdminApiError, EventsPage, EventsQuery, FineTuningRouterState, UploadFilePayload,
};
use crate::api::fine_tuning_types::{
    CreateFineTuningJobRequest, FineTuningCheckpoint, FineTuningJob,
};
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use std::time::{SystemTime, UNIX_EPOCH};

type ApiResult<T> = Result<(StatusCode, Json<T>), (StatusCode, Json<AdminApiError>)>;

/// Builds the Axum router mounting `/v1/files` and `/v1/fine_tuning/jobs` behind [`AdminAuthPolicy`].
pub fn fine_tuning_router(state: FineTuningRouterState) -> Router {
    Router::new()
        .route("/v1/files", post(upload_file).get(list_files))
        .route("/v1/files/:file_id", get(get_file))
        .route("/v1/fine_tuning/jobs", post(create_job))
        .route("/v1/fine_tuning/jobs/:job_id", get(get_job))
        .route("/v1/fine_tuning/jobs/:job_id/cancel", post(cancel_job))
        .route("/v1/fine_tuning/jobs/:job_id/events", get(list_events))
        .route(
            "/v1/fine_tuning/jobs/:job_id/checkpoints",
            get(list_checkpoints),
        )
        .with_state(state)
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn err_resp(code: StatusCode, msg: impl Into<String>) -> (StatusCode, Json<AdminApiError>) {
    (code, Json(AdminApiError { error: msg.into() }))
}

fn authorize_req(
    auth: &AdminAuthPolicy,
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<AdminApiError>)> {
    let raw = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    auth.authorize(raw).map_err(|msg| {
        let code = if auth.enable_admin {
            StatusCode::UNAUTHORIZED
        } else {
            StatusCode::FORBIDDEN
        };
        err_resp(code, msg)
    })
}

fn lock_or_500<'a, T>(
    m: &'a std::sync::Mutex<T>,
    name: &'static str,
) -> Result<std::sync::MutexGuard<'a, T>, (StatusCode, Json<AdminApiError>)> {
    m.lock().map_err(|_| {
        err_resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("{name} store poisoned"),
        )
    })
}

async fn upload_file(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
    Json(body): Json<UploadFilePayload>,
) -> ApiResult<UploadedFileRecord> {
    authorize_req(&st.auth, &headers)?;
    let mut store = lock_or_500(&st.files, "files")?;
    let rec = store
        .upload(
            &body.filename,
            &body.purpose,
            body.content.as_bytes(),
            now_unix_secs(),
        )
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, e))?;
    Ok((StatusCode::CREATED, Json(rec)))
}

async fn list_files(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
) -> ApiResult<Vec<UploadedFileRecord>> {
    authorize_req(&st.auth, &headers)?;
    let store = lock_or_500(&st.files, "files")?;
    Ok((
        StatusCode::OK,
        Json(store.list().into_iter().cloned().collect()),
    ))
}

async fn get_file(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
    Path(file_id): Path<String>,
) -> ApiResult<UploadedFileRecord> {
    authorize_req(&st.auth, &headers)?;
    let store = lock_or_500(&st.files, "files")?;
    let rec = store
        .get(&file_id)
        .cloned()
        .ok_or_else(|| err_resp(StatusCode::NOT_FOUND, format!("unknown file: '{file_id}'")))?;
    Ok((StatusCode::OK, Json(rec)))
}

async fn create_job(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
    Json(req): Json<CreateFineTuningJobRequest>,
) -> ApiResult<FineTuningJob> {
    authorize_req(&st.auth, &headers)?;
    let mut store = lock_or_500(&st.jobs, "jobs")?;
    let job = store
        .create_job(req, now_unix_secs())
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, e))?;
    Ok((StatusCode::CREATED, Json(job)))
}

async fn get_job(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> ApiResult<FineTuningJob> {
    authorize_req(&st.auth, &headers)?;
    let store = lock_or_500(&st.jobs, "jobs")?;
    let job = store
        .get_job(&job_id)
        .cloned()
        .ok_or_else(|| err_resp(StatusCode::NOT_FOUND, format!("unknown job: '{job_id}'")))?;
    Ok((StatusCode::OK, Json(job)))
}

async fn cancel_job(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> ApiResult<FineTuningJob> {
    authorize_req(&st.auth, &headers)?;
    let mut store = lock_or_500(&st.jobs, "jobs")?;
    let exists = store.get_job(&job_id).is_some();
    let job = store.cancel_job(&job_id, now_unix_secs()).map_err(|e| {
        err_resp(
            if exists {
                StatusCode::CONFLICT
            } else {
                StatusCode::NOT_FOUND
            },
            e,
        )
    })?;
    Ok((StatusCode::OK, Json(job)))
}

async fn list_events(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
    Query(q): Query<EventsQuery>,
) -> ApiResult<EventsPage> {
    authorize_req(&st.auth, &headers)?;
    let store = lock_or_500(&st.jobs, "jobs")?;
    let (data, has_more) = store
        .list_events(&job_id, q.after, q.limit.unwrap_or(50))
        .map_err(|e| err_resp(StatusCode::NOT_FOUND, e))?;
    Ok((StatusCode::OK, Json(EventsPage { data, has_more })))
}

async fn list_checkpoints(
    State(st): State<FineTuningRouterState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> ApiResult<Vec<FineTuningCheckpoint>> {
    authorize_req(&st.auth, &headers)?;
    let store = lock_or_500(&st.jobs, "jobs")?;
    let list = store
        .list_checkpoints(&job_id)
        .map_err(|e| err_resp(StatusCode::NOT_FOUND, e))?;
    Ok((StatusCode::OK, Json(list)))
}
