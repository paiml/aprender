//! The statement of a Lean theorem, read from blanked source, and whether it says anything.

use crate::discharge::lex;

/// One word or sign.
pub struct Symbol {
    pub text: String,
    /// Nothing but spaces stands before it on its line.
    first: bool,
    /// It touches the symbol before it.
    glued: bool,
}

/// Blanked Lean source as words and single signs.
pub fn symbols(blanked: &str) -> Vec<Symbol> {
    let mut out: Vec<Symbol> = Vec::new();
    for line in blanked.lines() {
        let (mut glued, mut first) = (false, true);
        for ch in line.chars() {
            if ch.is_whitespace() {
                glued = false;
                continue;
            }
            match out
                .last_mut()
                .filter(|s| glued && s.text.chars().all(lex::is_ident_char))
            {
                Some(word) if lex::is_ident_char(ch) => word.text.push(ch),
                _ => out.push(Symbol {
                    text: ch.to_string(),
                    first,
                    glued,
                }),
            }
            (glued, first) = (true, false);
        }
    }
    out
}

/// How a symbol changes the bracket depth.
fn step(text: &str) -> i32 {
    match text {
        "(" | "[" | "{" | "⟨" | "⦃" | "⌊" | "⌈" => 1,
        ")" | "]" | "}" | "⟩" | "⦄" | "⌋" | "⌉" => -1,
        _ => 0,
    }
}

/// The symbols from after a theorem's name to its proof: `:=`, `where`, or a line that starts with `|`.
pub fn statement(after: &[Symbol]) -> String {
    let mut depth = 0;
    let mut words = Vec::new();
    for (i, symbol) in after.iter().enumerate() {
        let proof = symbol.text == "where"
            || (symbol.text == "|" && symbol.first)
            || (symbol.text == ":" && after.get(i + 1).is_some_and(|n| n.glued && n.text == "="));
        if depth == 0 && proof {
            break;
        }
        depth += step(&symbol.text);
        words.push(symbol.text.as_str());
    }
    words.join(" ")
}

/// The parts of `words` between the signs of `at` that stand outside every bracket.
fn split<'a>(words: &'a [&'a str], at: &[&str]) -> Vec<&'a [&'a str]> {
    let (mut depth, mut from, mut parts) = (0, 0, Vec::new());
    for (i, word) in words.iter().enumerate() {
        depth += step(word);
        if depth == 0 && at.contains(word) {
            parts.push(&words[from..i]);
            from = i + 1;
        }
    }
    parts.push(&words[from..]);
    parts
}

/// Without brackets around the whole.
fn bare<'a>(mut words: &'a [&'a str]) -> &'a [&'a str] {
    while words.len() > 1 && words[0] == "(" && words[words.len() - 1] == ")" {
        let inner = &words[1..words.len() - 1];
        let mut depth = 0;
        if inner.iter().any(|w| {
            depth += step(w);
            depth < 0
        }) {
            break;
        }
        words = inner;
    }
    words
}

/// Is the statement one that holds whatever the code does: `True`, `X = X`, a `False` hypothesis?
pub fn says_nothing(statement: &str) -> bool {
    let plain = statement
        .replace("< - >", "↔")
        .replace("- >", "→")
        .replace("< =", "≤")
        .replace("> =", "≥");
    let symbols = symbols(&plain);
    let words: Vec<&str> = symbols.iter().map(|s| s.text.as_str()).collect();
    let colon = split(&words, &[":"])[0].len();
    let mut kind = words.get(colon + 1..).unwrap_or_default();
    while matches!(kind.first(), Some(&("∀" | "forall"))) {
        let skipped = split(kind, &[","])[0].len();
        kind = kind.get(skipped + 1..).unwrap_or_default();
    }
    let arrows = split(kind, &["→"]);
    let Some((conclusion, hypotheses)) = arrows.split_last() else {
        return false;
    };
    let binds_false = words[..colon].windows(3).any(|w| w == [":", "False", ")"]);
    let conclusion = bare(conclusion);
    let same =
        |at: &[&str]| matches!(split(conclusion, at).as_slice(), [left, right] if left == right);
    binds_false
        || hypotheses.iter().any(|h| bare(h) == ["False"])
        || conclusion == ["True"]
        || same(&["↔"])
        || same(&["=", "≤", "≥"])
}

#[cfg(test)]
#[path = "statement_tests.rs"]
mod tests;
