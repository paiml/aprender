# Alfredo Org Platform — Unified WASM Workbench Integration Guide

**Epic:** `paiml/aprender#9093` (`EPIC 0.85.0: UNIFIED-WASM-WORKBENCH`)
**Audience:** Hosted org platform engineers implementing the backend Host Adapter for `aprender-web.wasm`.

This guide explains how to host the exact same `aprender-web.wasm` binary shipped in local `apr board` against your org-scoped storage, RBAC, quota, and audit backend, and verify full compliance with `apr board conformance`.

---

## 1. Normative Contracts

Implement against these three provable contracts (validated via `pv validate`):

1. `contracts/org-storage-api-v1.yaml` (`UW-01`) — `/v1/meta`, BFF auth & CSRF, orgs/projects, `OrgCapabilities` (`ETag`, typed `402`/`403` errors), org panels, append-only audit log, and objects/revisions (`If-Match`, cross-org `404`).
2. `contracts/org-storage-uploads-sse-v1.yaml` (`UW-02`) — object lifecycle state machine (`pending -> committed -> tombstoned -> purged`), quota reservation/release, resumable multi-GB multipart uploads, `size_bytes_str` JSON safety, scoped `Idempotency-Key`, presigned downloads, bucket CORS, and `fetch`+`ReadableStream` SSE telemetry.
3. `contracts/unified-wasm-workbench-v1.yaml` (`UW-03`) — browser security model, CSP/CORS headers, Dedicated Worker OPFS+IndexedDB tenant isolation `(issuer, org_id, actor_id)`, declarative v1 Notebooks (zero raw HTML), `boot.js` shim gate, and conformance criteria.

---

## 2. BFF Session Cookie, CSRF, and Tenant Headers

The workbench defaults to the **Backend-for-Frontend (BFF)** pattern so `aprender-web.wasm` never touches raw OIDC tokens:

- **Login (`POST /v1/auth/login`)**: Complete OIDC server-side and set the session cookie with:
  ```http
  Set-Cookie: apr_session=<opaque-id>; Path=/; HttpOnly; Secure; SameSite=Lax
  ```
- **Session & Logout**: Expose `GET /v1/auth/session` (returns active `TenantContext` + org summary or `401`) and `POST /v1/auth/logout` (invalidates server session and clears cookie; client purges worker OPFS handles and increments `tenant_epoch`).
- **CSRF Protection (Mandatory on every mutating cookie route)**:
  - Require header `X-Apr-Requested-With: 1` (reject missing/wrong value with `403`).
  - Validate `Origin` against your configured workbench origin allowlist (reject mismatch with `403`).
- **Org Header Consistency**: If a request includes both path `{org}` and `X-Apr-Org-Id`, return `400 Bad Request` on mismatch.
- **Cross-Org Isolation**: Any access to an object belonging to another org MUST return `404 Not Found` (never `403`).
- **Idempotency**: Honor `Idempotency-Key` scoped to `(actor_id, org_id, route)` for 24 hours; replay stored response on identical body SHA-256 and return `409 Conflict` on body mismatch.
- **Optimistic Concurrency**: Require `If-Match: <revision>` on `PATCH` and `DELETE` (`412 Precondition Failed` on stale revision).

---

## 3. Required CSP, Download, and Object-Storage CORS Headers

### App Content-Security-Policy (Workbench HTML Response)

```http
Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; frame-ancestors 'none'; base-uri 'none'; require-trusted-types-for 'script'; connect-src 'self' https://api.example-org.com https://uploads.s3.amazonaws.com; frame-src https://panels.example-org.com;
```

### Presigned Download Headers (`GET /v1/orgs/{org}/objects/{id}/download`)

- Presigned URL TTL MUST be `<= 300` seconds (`5 min`).
- Responses MUST include:
  ```http
  Content-Disposition: attachment
  X-Content-Type-Options: nosniff
  ```

### S3 / GCS Bucket CORS (Direct Multipart `Blob.slice()` Uploads)

Multi-GB files stream directly from the browser Worker via `File`/`Blob.slice()` PUTs without passing through WASM linear memory. Configure bucket CORS to expose `ETag`:

```json
[
  {
    "AllowedOrigins": ["https://workbench.example-org.com"],
    "AllowedMethods": ["PUT", "GET", "HEAD"],
    "AllowedHeaders": ["Content-Type", "x-amz-checksum-sha256"],
    "ExposeHeaders": ["ETag"],
    "MaxAgeSeconds": 300
  }
]
```

---

## 4. Org Extension Panels (`GET /v1/orgs/{org}/panels`)

Because the workbench enforces a zero-JS CSP, custom org panels use two explicit mechanisms:

1. **Closed Declarative Widget Schema (Preferred)**: Return versioned JSON descriptors rendered natively by `aprender-web` (`kind: "DeclarativeWidget"`, e.g., quota meters, audit tables, key-value summaries, or typed `aprender-viz` charts). No arbitrary HTML or JS is permitted.
2. **Sandboxed Cross-Origin `<iframe>` Escape Hatch**: For custom org admin UIs that cannot be expressed declaratively, return a `SandboxedIframe` descriptor pointing to an origin allowlisted in CSP `frame-src`:
   ```json
   {
     "id": "org-billing-panel",
     "kind": "SandboxedIframe",
     "title": "Org Billing & Quotas",
     "src": "https://panels.example-org.com/billing",
     "sandbox": "allow-scripts",
     "protocol_version": "1.0"
   }
   ```
   The workbench mounts the iframe strictly with `sandbox="allow-scripts"` (no `allow-same-origin`) and exchanges typed JSON envelopes over `window.postMessage`.

---

## 5. Telemetry SSE (`GET /v1/orgs/{org}/runs/{run_id}/events`)

`aprender-web` consumes SSE via **`fetch` + `ReadableStream`** (never `EventSource`) so `X-Apr-Org-Id` and auth headers/cookies work uniformly:

- Emit typed SSE event names: `event: metric_step` (step telemetry JSON), `event: run_status` (lifecycle transitions), and `event: run_error` (typed terminal error).
- Support `Last-Event-ID` resume header and `?max_hz=10` server-side step downsampling.
- Emit periodic `: keepalive\n\n` comments so the client detects dead connections.
- On `401`, the client refreshes the session and resumes from the last received `id:`.

---

## 6. Verifying Compliance with `apr board conformance`

Run the black-box conformance suite (`UW-13`) against your staging deployment (the same suite CI runs against local `apr board`):

```bash
apr board conformance --url https://staging-api.example-org.com
```

### Mandatory Checks Verified by the Runner

| Check | Expected Server Behavior |
|---|---|
| Cross-org object read/write | `404 Not Found` (never `403` or `200`) |
| Viewer mutation attempt | `403 Forbidden` with `{code, required_action, quota}` |
| Over-quota upload init | `402` with `{code, required_action, quota}` or `413 Payload Too Large` |
| `Idempotency-Key` body mismatch | `409 Conflict` |
| Path `{org}` vs `X-Apr-Org-Id` mismatch | `400 Bad Request` |
| Mutating cookie request missing `X-Apr-Requested-With: 1` | `403 Forbidden` |
| Stale `If-Match` on `PATCH`/`DELETE` | `412 Precondition Failed` |
| Soft-delete quota accounting | Quota stays reserved in `tombstoned`; released only on `purged` / upload abort |
| Delete during active upload | Aborts in-flight upload and releases reserved quota immediately |
| Expired presigned download URL | Fails closed (non-200) once TTL (`<= 300s`) elapses |
| Presigned download hardening | `TTL <= 300s`, `Content-Disposition: attachment`, `X-Content-Type-Options: nosniff` |
| SSE resume & downsampling | Honors `Last-Event-ID`, `?max_hz=10`, and `: keepalive` |
