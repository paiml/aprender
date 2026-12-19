//! Wave 7A: True Out-Of-Process Cross-Origin Iframe (`OOIF`) CDP Target Attachment
//! (`Target.attachToTarget` + `Target.sendMessageToTarget` + `Target.detachFromTarget`),
//! closing `CRUX-2671` (`roadmap-ooif`) for [`crate::browser::Page`].

use serde::{Deserialize, Serialize};

#[cfg(feature = "browser")]
use crate::browser::Page;
#[cfg(feature = "browser")]
use crate::result::{ProbarError, ProbarResult};

/// Summary of an Out-Of-Process Cross-Origin Iframe (`OOIF`) CDP target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OoifTarget {
    /// CDP `TargetId`.
    pub target_id: String,
    /// Cross-origin iframe URL.
    pub url: String,
    /// Cross-origin iframe title.
    pub title: String,
}

/// Result of evaluating JavaScript inside a true cross-origin `OOIF` target session.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OoifEvalResult {
    /// CDP `TargetId` of the OOIF.
    pub target_id: String,
    /// CDP `SessionId` created via `Target.attachToTarget`.
    pub session_id: String,
    /// JSON-serialized evaluation return value.
    pub value: serde_json::Value,
}

/// Build the inner CDP JSON-RPC `Runtime.evaluate` payload sent via `Target.sendMessageToTarget`.
#[must_use]
pub fn build_ooif_eval_rpc(rpc_id: u64, expression: &str) -> String {
    serde_json::json!({
        "id": rpc_id,
        "method": "Runtime.evaluate",
        "params": {
            "expression": expression,
            "returnByValue": true,
            "awaitPromise": true
        }
    })
    .to_string()
}

#[cfg(feature = "browser")]
mod ooif_impl {
    use super::*;
    use chromiumoxide::cdp::browser_protocol::target::{
        AttachToTargetParams, DetachFromTargetParams, EventReceivedMessageFromTarget,
        GetTargetsParams, TargetId,
    };
    use chromiumoxide::types::{Command, Method, MethodId};
    use futures::StreamExt;
    use std::time::{Duration, Instant};

    #[derive(Debug, Clone, Serialize)]
    struct SendMessageToTargetCmd {
        #[serde(rename = "sessionId")]
        session_id: String,
        message: String,
    }

    #[derive(Debug, Clone, Deserialize)]
    struct SendMessageToTargetAck {}

    impl Method for SendMessageToTargetCmd {
        fn identifier(&self) -> MethodId {
            "Target.sendMessageToTarget".into()
        }
    }

    impl Command for SendMessageToTargetCmd {
        type Response = SendMessageToTargetAck;
    }

    fn page_err(message: impl Into<String>) -> ProbarError {
        ProbarError::PageError {
            message: message.into(),
        }
    }

    impl Page {
        /// List all Out-Of-Process Cross-Origin Iframe (`type == "iframe"`) CDP targets.
        pub async fn cross_origin_iframe_targets(&self) -> ProbarResult<Vec<OoifTarget>> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for cross_origin_iframe_targets"))?;
            let res = inner
                .execute(GetTargetsParams::default())
                .await
                .map_err(|e| page_err(format!("Target.getTargets: {e}")))?;
            Ok(res
                .result
                .target_infos
                .into_iter()
                .filter(|t| t.r#type == "iframe")
                .map(|t| OoifTarget {
                    target_id: t.target_id.as_ref().to_string(),
                    url: t.url,
                    title: t.title,
                })
                .collect())
        }

        /// Attach to a true Cross-Origin Iframe (`OOIF`) target matching `url_substring` via
        /// `Target.attachToTarget(flatten=false)`, evaluate `expression` via
        /// `Target.sendMessageToTarget(Runtime.evaluate)`, and cleanly detach.
        pub async fn eval_in_cross_origin_iframe(
            &self,
            url_substring: &str,
            expression: &str,
            timeout_ms: u64,
        ) -> ProbarResult<OoifEvalResult> {
            let inner = self
                .cdp_page()
                .await
                .ok_or_else(|| page_err("No CDP page connected for eval_in_cross_origin_iframe"))?;
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);

            // 1. Poll Target.getTargets until the OOIF target matching url_substring appears.
            let target = loop {
                let res = inner
                    .execute(GetTargetsParams::default())
                    .await
                    .map_err(|e| page_err(format!("Target.getTargets: {e}")))?;
                if let Some(found) = res
                    .result
                    .target_infos
                    .into_iter()
                    .find(|t| t.r#type == "iframe" && t.url.contains(url_substring))
                {
                    break found;
                }
                if Instant::now() >= deadline {
                    return Err(page_err(format!(
                        "No cross-origin iframe target matching {url_substring:?} found within {timeout_ms}ms"
                    )));
                }
                tokio::time::sleep(Duration::from_millis(30)).await;
            };

            let target_id_str = target.target_id.as_ref().to_string();

            // 2. Subscribe BEFORE attach/send so no Target.receivedMessageFromTarget event is missed.
            let mut msg_stream = inner
                .event_listener::<EventReceivedMessageFromTarget>()
                .await
                .map_err(|e| page_err(format!("listen receivedMessageFromTarget: {e}")))?;

            // 3. Attach to OOIF target in non-flattened session mode.
            let attach_params = AttachToTargetParams::builder()
                .target_id(TargetId::from(target_id_str.clone()))
                .flatten(false)
                .build()
                .map_err(|e| page_err(format!("AttachToTarget build: {e}")))?;
            let attached = inner
                .execute(attach_params)
                .await
                .map_err(|e| page_err(format!("Target.attachToTarget: {e}")))?;
            let session_id = attached.result.session_id.as_ref().to_string();

            // 4. Send Runtime.evaluate inside the OOIF session.
            let rpc_id: u64 = 9001;
            let payload = build_ooif_eval_rpc(rpc_id, expression);
            let send_res = inner
                .execute(SendMessageToTargetCmd {
                    session_id: session_id.clone(),
                    message: payload,
                })
                .await;

            if let Err(e) = send_res {
                let _ = inner
                    .execute(
                        DetachFromTargetParams::builder()
                            .session_id(attached.result.session_id.clone())
                            .build(),
                    )
                    .await;
                return Err(page_err(format!("Target.sendMessageToTarget: {e}")));
            }

            // 5. Await matching JSON-RPC response on EventReceivedMessageFromTarget.
            let eval_result = loop {
                let now = Instant::now();
                if now >= deadline {
                    break Err(page_err(format!(
                        "eval_in_cross_origin_iframe({url_substring:?}) timed out after {timeout_ms}ms"
                    )));
                }
                let remaining = deadline.saturating_duration_since(now);
                match tokio::time::timeout(remaining, msg_stream.next()).await {
                    Ok(Some(ev)) if ev.session_id.as_ref() == session_id => {
                        let parsed: serde_json::Value = match serde_json::from_str(&ev.message) {
                            Ok(v) => v,
                            Err(_) => continue,
                        };
                        if parsed.get("id").and_then(serde_json::Value::as_u64) != Some(rpc_id) {
                            continue;
                        }
                        if let Some(err) = parsed.get("error") {
                            break Err(page_err(format!("OOIF RPC error: {err}")));
                        }
                        if let Some(exc) =
                            parsed.get("result").and_then(|r| r.get("exceptionDetails"))
                        {
                            break Err(page_err(format!("OOIF JS exception: {exc}")));
                        }
                        let val = parsed
                            .get("result")
                            .and_then(|r| r.get("result"))
                            .and_then(|r| r.get("value"))
                            .cloned()
                            .unwrap_or(serde_json::Value::Null);
                        break Ok(OoifEvalResult {
                            target_id: target_id_str.clone(),
                            session_id: session_id.clone(),
                            value: val,
                        });
                    }
                    Ok(Some(_)) => continue,
                    Ok(None) => break Err(page_err("OOIF message stream closed")),
                    Err(_) => {
                        break Err(page_err(format!(
                            "eval_in_cross_origin_iframe({url_substring:?}) timed out after {timeout_ms}ms"
                        )));
                    }
                }
            };

            // 6. Always detach cleanly.
            let _ = inner
                .execute(
                    DetachFromTargetParams::builder()
                        .session_id(attached.result.session_id)
                        .build(),
                )
                .await;

            eval_result
        }

        /// Click an element matching `css_selector` inside a true Cross-Origin Iframe (`OOIF`).
        pub async fn click_in_cross_origin_iframe(
            &self,
            url_substring: &str,
            css_selector: &str,
            timeout_ms: u64,
        ) -> ProbarResult<()> {
            let sel_json = serde_json::to_string(css_selector)
                .map_err(|e| page_err(format!("serialize selector: {e}")))?;
            let expr = format!(
                "(() => {{ const el = document.querySelector({sel_json}); if (!el) return false; el.click(); return true; }})()"
            );
            let res = self
                .eval_in_cross_origin_iframe(url_substring, &expr, timeout_ms)
                .await?;
            if res.value.as_bool() != Some(true) {
                return Err(page_err(format!(
                    "click_in_cross_origin_iframe({url_substring:?}, {css_selector:?}): element not found"
                )));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ooif_eval_rpc_payload_is_valid_cdp_json() {
        let rpc = build_ooif_eval_rpc(42, "document.title");
        let v: serde_json::Value = serde_json::from_str(&rpc).unwrap();
        assert_eq!(v["id"], 42);
        assert_eq!(v["method"], "Runtime.evaluate");
        assert_eq!(v["params"]["expression"], "document.title");
        assert_eq!(v["params"]["returnByValue"], true);
    }

    #[test]
    fn ooif_types_roundtrip_json() {
        let t = OoifTarget {
            target_id: "OOIF-1".into(),
            url: "http://localhost:9999/child".into(),
            title: "Cross Origin".into(),
        };
        assert_eq!(
            serde_json::from_str::<OoifTarget>(&serde_json::to_string(&t).unwrap()).unwrap(),
            t
        );
    }
}
