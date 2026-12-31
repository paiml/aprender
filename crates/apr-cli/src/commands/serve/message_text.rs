//! Message text is encoded as text: the chat handlers ask here before they write a
//! prompt.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use realizar::control_marks::{refuse_control_marks, ControlMarks};
use serde_json::Value;

/// Set on the refusal, so that the Ollama reshaping passes it through as it is.
#[derive(Clone, Copy)]
pub(crate) struct Refused;

/// A 400 that names the first message whose fields, or the tool text, spell a mark.
pub(crate) fn refusal(
    marks: &ControlMarks,
    messages: &[Vec<&str>],
    tools: &str,
) -> Option<Response> {
    let error = refuse_control_marks(marks, messages, tools).err()?;
    let body = axum::Json(serde_json::json!({ "error": error }));
    let mut response = (StatusCode::BAD_REQUEST, body).into_response();
    response.extensions_mut().insert(Refused);
    Some(response)
}

/// Role and content of OpenAI-shaped messages, as `format_chatml` writes them.
pub(crate) fn role_and_content(messages: &[Value]) -> Vec<Vec<&str>> {
    messages
        .iter()
        .map(|m| {
            vec![
                m.get("role").and_then(Value::as_str).unwrap_or("user"),
                m.get("content").and_then(Value::as_str).unwrap_or(""),
            ]
        })
        .collect()
}

/// For a route whose prompt is the last message's content alone, at its own number.
pub(crate) fn last_content(body: &Value) -> Vec<Vec<&str>> {
    let messages = body["messages"].as_array().map_or(&[][..], Vec::as_slice);
    let mut fields = vec![Vec::new(); messages.len()];
    if let (Some(slot), Some(last)) = (fields.last_mut(), messages.last()) {
        slot.push(last["content"].as_str().unwrap_or(""));
    }
    fields
}

/// Everything the SafeTensors route writes from a message.
pub(crate) fn chat_fields(messages: &[super::types::ChatMessage]) -> Vec<Vec<&str>> {
    messages
        .iter()
        .map(|m| {
            let mut fields = vec![m.role.as_str()];
            if m.role == "tool" {
                fields.extend(m.tool_call_id.as_deref());
            }
            fields.extend(m.content.as_deref());
            for call in m.tool_calls.iter().flatten() {
                fields.extend([&*call.function.name, &*call.function.arguments]);
            }
            fields
        })
        .collect()
}

/// The marks of a loaded `tokenizer.json` tokenizer.
pub(crate) fn of_info(info: Option<&super::safetensors::SafeTensorsTokenizerInfo>) -> ControlMarks {
    info.map_or_else(ControlMarks::unread, |i| {
        ControlMarks::from_tokenizer_with_ids(&i.tokenizer, &[i.bos_token_id, i.eos_token_id])
    })
}

/// The marks of the tokenizer embedded in an `.apr`: its vocabulary and the special
/// tokens its encoder matches whole.
pub(crate) fn of_embedded(tokenizer: &realizar::apr::BpeTokenizer) -> ControlMarks {
    let words = (0u32..).zip(tokenizer.id_to_token.iter().map(String::as_str));
    let ids = [tokenizer.bos_id, tokenizer.eos_id];
    ControlMarks::from_vocab(words, &[], &ids)
        .with_extra_marks(tokenizer.special_tokens.keys().map(String::as_str))
}

/// The parsed request as it is, or the refusal for its message or tool text.
pub(crate) fn unmarked(
    info: Option<&super::safetensors::SafeTensorsTokenizerInfo>,
    request: super::types::ChatCompletionRequest,
) -> Result<super::types::ChatCompletionRequest, Response> {
    let tools = super::types::format_tools_prompt(request.tools.as_deref().unwrap_or(&[]));
    let refused = refusal(&of_info(info), &chat_fields(&request.messages), &tools);
    refused.map_or(Ok(request), Err)
}
