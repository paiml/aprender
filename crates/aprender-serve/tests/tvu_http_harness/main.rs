//! Integration tests for `#8662` Track A HTTP primitives (`admin_auth`, `files_store`, `fine_tuning_store`).

use realizar::api::admin_auth::{constant_time_eq, AdminAuthPolicy};
use realizar::api::files_store::FilesStore;
use realizar::api::fine_tuning_store::{
    CreateFineTuningJobRequest, FineTuningStatus, FineTuningStore,
};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

#[test]
fn f_http_002_004_admin_auth_enforces_loopback_and_bearer_token() {
    let def = AdminAuthPolicy::loopback_default();
    assert!(def.check_bind_addr(IpAddr::V4(Ipv4Addr::LOCALHOST)).is_ok());
    assert!(def.check_bind_addr(IpAddr::V6(Ipv6Addr::LOCALHOST)).is_ok());
    assert!(def
        .check_bind_addr(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        .is_err());
    assert!(def.authorize(Some("Bearer anything-at-all-1234")).is_err());

    assert!(AdminAuthPolicy::with_bearer_token("short").is_err());
    let enabled = AdminAuthPolicy::with_bearer_token("super-secret-token-078").expect("valid");
    assert!(enabled
        .check_bind_addr(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        .is_ok());
    assert!(enabled
        .authorize(Some("Bearer super-secret-token-078"))
        .is_ok());
    assert!(enabled
        .authorize(Some("Bearer wrong-secret-token-078"))
        .is_err());
    assert!(enabled.authorize(Some("Basic abc")).is_err());
    assert!(enabled.authorize(None).is_err());
    assert!(format!("{enabled:?}").contains("<redacted>"));
    assert!(!format!("{enabled:?}").contains("super-secret-token-078"));
    assert!(constant_time_eq(b"abc", b"abc"));
    assert!(!constant_time_eq(b"abc", b"abd"));
    assert!(!constant_time_eq(b"abc", b"ab"));
}

#[test]
fn files_store_deduplicates_sha256_and_refuses_traversal_or_oversize() {
    let mut store = FilesStore::new(64);
    let r1 = store
        .upload("train.jsonl", "fine-tune", b"{\"x\":1}\n", 100)
        .expect("upload 1");
    let r2 = store
        .upload("train_dup.jsonl", "fine-tune", b"{\"x\":1}\n", 101)
        .expect("dedup upload");
    assert_eq!(r1.id, r2.id);
    assert_eq!(r1.sha256.len(), 64);
    assert_eq!(store.list().len(), 1);
    assert_eq!(store.get(&r1.id).expect("get").bytes, 8);

    assert!(store
        .upload("../escape.jsonl", "fine-tune", b"x", 102)
        .is_err());
    assert!(store.upload("a/b.jsonl", "fine-tune", b"x", 102).is_err());
    assert!(store.upload("ok.jsonl", "bad-purpose", b"x", 102).is_err());
    assert!(store.upload("ok.jsonl", "fine-tune", b"", 102).is_err());
    assert!(store
        .upload("big.jsonl", "fine-tune", &[0u8; 65], 102)
        .is_err());
}

#[test]
fn f_http_003_fine_tuning_store_lifecycle_cancel_pagination_and_checkpoints() {
    let mut store = FineTuningStore::new();
    let job = store
        .create_job(
            CreateFineTuningJobRequest {
                model: "qwen2.5-0.5b".into(),
                training_file: "file-1".into(),
                validation_file: None,
            },
            1000,
        )
        .expect("create");
    assert_eq!(job.status, FineTuningStatus::Queued);

    store
        .push_event(&job.id, 1001, "info", "step 1")
        .expect("ev 2");
    store
        .push_event(&job.id, 1002, "info", "step 2")
        .expect("ev 3");
    let (page1, more1) = store.list_events(&job.id, None, 2).expect("p1");
    assert_eq!(page1.len(), 2);
    assert!(more1);
    let (page2, more2) = store.list_events(&job.id, Some(2), 2).expect("p2");
    assert_eq!(page2.len(), 1);
    assert!(!more2);

    store
        .record_checkpoint(&job.id, 10, "a".repeat(64), 1003)
        .expect("ckpt");
    assert_eq!(store.list_checkpoints(&job.id).expect("ckpts").len(), 1);

    let cancelled = store.cancel_job(&job.id, 1004).expect("cancel");
    assert_eq!(cancelled.status, FineTuningStatus::Cancelled);
    // Idempotent second cancel returns Cancelled.
    assert_eq!(
        store.cancel_job(&job.id, 1005).expect("idempotent").status,
        FineTuningStatus::Cancelled
    );
}

#[tokio::test]
async fn fine_tuning_axum_router_enforces_bearer_auth_and_serves_files_and_jobs() {
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use realizar::api::fine_tuning_router::{fine_tuning_router, FineTuningRouterState};
    use tower::ServiceExt;

    let token = "tvu-router-secret-078";
    let auth = AdminAuthPolicy::with_bearer_token(token).expect("valid token");
    let app = fine_tuning_router(FineTuningRouterState::new(auth, 1024));

    // Unauthenticated request refused with 401.
    let unauth = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/files")
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // Authenticated POST /v1/files -> 201 CREATED.
    let upload = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/files")
                .header("authorization", format!("Bearer {token}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"filename":"train.jsonl","purpose":"fine-tune","content":"{\"x\":1}\n"}"#,
                ))
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(upload.status(), StatusCode::CREATED);

    // Authenticated POST /v1/fine_tuning/jobs -> 201 CREATED, then cancel -> 200 OK.
    let create = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/fine_tuning/jobs")
                .header("authorization", format!("Bearer {token}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"qwen2.5-0.5b","training_file":"file-1"}"#,
                ))
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(create.status(), StatusCode::CREATED);

    let cancel = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/fine_tuning/jobs/ftjob-1/cancel")
                .header("authorization", format!("Bearer {token}"))
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(cancel.status(), StatusCode::OK);

    let events = app
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/v1/fine_tuning/jobs/ftjob-1/events?limit=10")
                .header("authorization", format!("Bearer {token}"))
                .body(Body::empty())
                .expect("req"),
        )
        .await
        .expect("resp");
    assert_eq!(events.status(), StatusCode::OK);
}
