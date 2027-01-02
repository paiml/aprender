//! Typed Chrome DevTools Protocol envelopes, distinct ID newtypes, and command builders.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

/// Stable DOM backend node identifier (`DOM.BackendNodeId`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BackendNodeId(pub i64);

/// Ephemeral DOM document node identifier (`DOM.NodeId`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub i64);

/// JavaScript runtime remote object identifier (`Runtime.RemoteObjectId`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RemoteObjectId(pub String);

/// Flattened CDP session identifier (`Target.SessionID`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SessionId(pub String);

/// CDP target identifier (`Target.TargetID`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TargetId(pub String);

/// Outbound JSON-RPC 2.0 CDP command frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdpCommand {
    /// Monotonic client request ID.
    pub id: u64,
    /// CDP method name (e.g., `"Page.navigate"`).
    pub method: String,
    /// Method parameters object.
    #[serde(default = "default_empty_object")]
    pub params: Value,
    /// Optional flattened target session ID.
    #[serde(rename = "sessionId", skip_serializing_if = "Option::is_none")]
    pub session_id: Option<SessionId>,
}

fn default_empty_object() -> Value {
    Value::Object(Map::new())
}

fn json_obj(entries: Vec<(&str, Value)>) -> Value {
    let mut map = Map::with_capacity(entries.len());
    for (k, v) in entries {
        map.insert(k.to_string(), v);
    }
    Value::Object(map)
}

fn json_f64(v: f64) -> Value {
    Number::from_f64(v).map_or(Value::Null, Value::Number)
}

impl CdpCommand {
    /// Construct a new command targeting either the browser root or a flattened session.
    #[must_use]
    pub fn new(
        id: u64,
        method: impl Into<String>,
        params: Value,
        session_id: Option<SessionId>,
    ) -> Self {
        Self {
            id,
            method: method.into(),
            params,
            session_id,
        }
    }

    /// `Browser.getVersion`
    #[must_use]
    pub fn browser_get_version(id: u64) -> Self {
        Self::new(id, "Browser.getVersion", default_empty_object(), None)
    }

    /// `Target.setAutoAttach` with `flatten: true` and `waitForDebuggerOnStart: true`
    /// so OOPIFs, workers, shared workers, and service workers cannot egress before `Fetch.enable`.
    #[must_use]
    pub fn target_set_auto_attach(id: u64, session_id: Option<SessionId>) -> Self {
        Self::new(
            id,
            "Target.setAutoAttach",
            json_obj(vec![
                ("autoAttach", Value::Bool(true)),
                ("waitForDebuggerOnStart", Value::Bool(true)),
                ("flatten", Value::Bool(true)),
            ]),
            session_id,
        )
    }

    /// `Fetch.enable` at `Request` stage across all URLs for pre-egress gating.
    #[must_use]
    pub fn fetch_enable_all_requests(id: u64, session_id: Option<SessionId>) -> Self {
        let pattern = json_obj(vec![
            ("urlPattern", Value::String("*".to_string())),
            ("requestStage", Value::String("Request".to_string())),
        ]);
        Self::new(
            id,
            "Fetch.enable",
            json_obj(vec![
                ("patterns", Value::Array(vec![pattern])),
                ("handleAuthRequests", Value::Bool(false)),
            ]),
            session_id,
        )
    }

    /// `Fetch.continueRequest`
    #[must_use]
    pub fn fetch_continue(id: u64, request_id: &str, session_id: Option<SessionId>) -> Self {
        Self::new(
            id,
            "Fetch.continueRequest",
            json_obj(vec![("requestId", Value::String(request_id.to_string()))]),
            session_id,
        )
    }

    /// `Fetch.failRequest` with `BlockedByClient` to abort before any network egress.
    #[must_use]
    pub fn fetch_fail_blocked(id: u64, request_id: &str, session_id: Option<SessionId>) -> Self {
        Self::new(
            id,
            "Fetch.failRequest",
            json_obj(vec![
                ("requestId", Value::String(request_id.to_string())),
                ("errorReason", Value::String("BlockedByClient".to_string())),
            ]),
            session_id,
        )
    }

    /// `Page.navigate`
    #[must_use]
    pub fn page_navigate(id: u64, url: &str, session_id: Option<SessionId>) -> Self {
        Self::new(
            id,
            "Page.navigate",
            json_obj(vec![("url", Value::String(url.to_string()))]),
            session_id,
        )
    }

    /// `Page.stopLoading`
    #[must_use]
    pub fn page_stop_loading(id: u64, session_id: Option<SessionId>) -> Self {
        Self::new(id, "Page.stopLoading", default_empty_object(), session_id)
    }

    /// `Page.handleJavaScriptDialog`
    #[must_use]
    pub fn page_handle_js_dialog(
        id: u64,
        accept: bool,
        prompt_text: Option<&str>,
        session_id: Option<SessionId>,
    ) -> Self {
        let mut entries = vec![("accept", Value::Bool(accept))];
        if let Some(text) = prompt_text {
            entries.push(("promptText", Value::String(text.to_string())));
        }
        Self::new(
            id,
            "Page.handleJavaScriptDialog",
            json_obj(entries),
            session_id,
        )
    }

    /// `Accessibility.getFullAXTree`
    #[must_use]
    pub fn accessibility_get_full_ax_tree(id: u64, session_id: Option<SessionId>) -> Self {
        Self::new(
            id,
            "Accessibility.getFullAXTree",
            default_empty_object(),
            session_id,
        )
    }

    /// `DOM.scrollIntoViewIfNeeded`
    #[must_use]
    pub fn dom_scroll_into_view(
        id: u64,
        backend_node_id: BackendNodeId,
        session_id: Option<SessionId>,
    ) -> Self {
        Self::new(
            id,
            "DOM.scrollIntoViewIfNeeded",
            json_obj(vec![(
                "backendNodeId",
                Value::Number(Number::from(backend_node_id.0)),
            )]),
            session_id,
        )
    }

    /// `DOM.getBoxModel`
    #[must_use]
    pub fn dom_get_box_model(
        id: u64,
        backend_node_id: BackendNodeId,
        session_id: Option<SessionId>,
    ) -> Self {
        Self::new(
            id,
            "DOM.getBoxModel",
            json_obj(vec![(
                "backendNodeId",
                Value::Number(Number::from(backend_node_id.0)),
            )]),
            session_id,
        )
    }

    /// `DOM.getNodeForLocation`
    #[must_use]
    pub fn dom_get_node_for_location(
        id: u64,
        x: i64,
        y: i64,
        session_id: Option<SessionId>,
    ) -> Self {
        Self::new(
            id,
            "DOM.getNodeForLocation",
            json_obj(vec![
                ("x", Value::Number(Number::from(x))),
                ("y", Value::Number(Number::from(y))),
                ("includeUserAgentShadowDOM", Value::Bool(false)),
                ("ignorePointerEventsNone", Value::Bool(true)),
            ]),
            session_id,
        )
    }

    /// `Input.dispatchMouseEvent`
    #[must_use]
    pub fn input_dispatch_mouse_event(
        id: u64,
        event_type: &str,
        x: f64,
        y: f64,
        button: &str,
        click_count: u32,
        session_id: Option<SessionId>,
    ) -> Self {
        Self::new(
            id,
            "Input.dispatchMouseEvent",
            json_obj(vec![
                ("type", Value::String(event_type.to_string())),
                ("x", json_f64(x)),
                ("y", json_f64(y)),
                ("button", Value::String(button.to_string())),
                ("clickCount", Value::Number(Number::from(click_count))),
            ]),
            session_id,
        )
    }
}

/// JSON-RPC 2.0 error object returned by Chrome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpErrorObject {
    /// Numeric error code.
    pub code: i64,
    /// Error description.
    pub message: String,
}

/// Inbound JSON-RPC 2.0 response frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdpResponse {
    /// Matching command ID.
    pub id: u64,
    /// Result payload when successful.
    #[serde(default)]
    pub result: Option<Value>,
    /// Error payload when failed.
    #[serde(default)]
    pub error: Option<CdpErrorObject>,
    /// Optional flattened session ID.
    #[serde(rename = "sessionId", default)]
    pub session_id: Option<SessionId>,
}

/// Inbound CDP event notification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdpEvent {
    /// Event method name (e.g., `"Page.navigatedWithinDocument"`).
    pub method: String,
    /// Event parameters object.
    #[serde(default = "default_empty_object")]
    pub params: Value,
    /// Optional flattened session ID.
    #[serde(rename = "sessionId", default)]
    pub session_id: Option<SessionId>,
}

/// Decoded inbound CDP message (either a command response or an asynchronous event).
#[derive(Debug, Clone, PartialEq)]
pub enum CdpMessage {
    /// Command response matched by `id`.
    Response(CdpResponse),
    /// Unsolicited event notification.
    Event(CdpEvent),
}

impl CdpMessage {
    /// Parse a raw JSON-RPC 2.0 payload into either a `Response` or an `Event`.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        let val: Value = serde_json::from_slice(bytes)?;
        if val.get("id").is_some() {
            let resp: CdpResponse = serde_json::from_value(val)?;
            Ok(Self::Response(resp))
        } else {
            let ev: CdpEvent = serde_json::from_value(val)?;
            Ok(Self::Event(ev))
        }
    }
}
