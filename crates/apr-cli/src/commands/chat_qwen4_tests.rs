use super::answer_part;

/// With thinking on the first end mark closes the thinking: a later one is the answer's own.
#[test]
fn an_answer_is_what_follows_the_first_end_of_thinking() {
    let reply = "Add.\n</think>\n\nClose it with </think>.";
    assert_eq!(
        answer_part(reply, Some(true)),
        Some("Close it with </think>.")
    );
    assert_eq!(answer_part("Add.", Some(true)), None);
    assert_eq!(answer_part(reply, Some(false)), Some(reply));
    assert_eq!(answer_part(reply, None), Some(reply));
}
