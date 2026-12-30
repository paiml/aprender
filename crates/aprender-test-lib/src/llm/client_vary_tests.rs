//! `LlmClient::with_varied_prompts`: no request repeats another's beginning.

use super::*;

/// Every request differs from every other in its FIRST characters, also
/// across clones, and all grow by the same length; without the option the
/// prompt goes out untouched.
#[test]
fn varied_prompts_never_repeat_and_plain_ones_are_untouched() {
    let plain = LlmClient::new("http://127.0.0.1:1", "m");
    let message = ChatMessage {
        role: Role::User,
        content: "Tell me a story".to_string(),
    };
    let base = ChatRequest::new("m", vec![message]);
    let text = |c: &LlmClient| {
        c.wire_request(&base, Some(true)).messages[0]
            .content
            .clone()
    };
    assert_eq!(text(&plain), base.messages[0].content);

    let one = plain.with_varied_prompts();
    let two = one.clone();
    let sent: Vec<String> = (0..50).flat_map(|_| [text(&one), text(&two)]).collect();
    let distinct: std::collections::HashSet<&String> = sent.iter().collect();
    assert_eq!(distinct.len(), 100, "a clone repeated a number");
    for pair in sent.windows(2) {
        assert_ne!(pair[0][..1], pair[1][..1], "neighbours share a beginning");
    }
    for s in &sent {
        assert_eq!(s.len(), base.messages[0].content.len() + 17);
        assert!(s.ends_with(&base.messages[0].content));
    }
}
