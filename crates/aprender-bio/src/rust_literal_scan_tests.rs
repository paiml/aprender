//! Test-only scanner: the string literals of a Rust source text.
//!
//! `string_literals` returns, in source order, the contents of every string
//! literal that is outside comments and outside `#[cfg(test)] mod name { .. }`
//! blocks. It is a character scanner, not a parser.
//!
//! What it does, each pinned by a test below:
//! - plain, byte (`b".."`), C (`c".."`) and raw (`r#".."#`, `br".."`, `cr".."`)
//!   strings, with any number of `#`;
//! - in a plain string, a backslash and the one character after it become ONE
//!   space (so `"\nX"` yields ` X`, but `"\x41"` yields ` 41` and `"\u{41}"`
//!   yields ` {41}`: only the character right after the backslash is dropped);
//! - `//` and (nested) `/* */` comments, including `//!`, `///`, `/**/`;
//! - char and byte-char literals (`'"'`, `'\''`, `'\\'`, `'\u{..}'`, `b'x'`)
//!   and lifetimes (`'a`, `'static`), which are never string starts;
//! - one `#[cfg(test)]` attribute, written exactly so, directly followed by
//!   optional `pub` / `pub(..)` and an inline `mod name { .. }`; the whole mod
//!   is skipped, with braces inside strings, chars and comments not counted,
//!   and a comment between `mod name` and its `{` (even one holding `;` or `{`)
//!   stepped over;
//! - an unterminated string, raw string, block comment, char escape or test
//!   mod brace is an `Err`; a `//` comment at end of input needs no newline.
//!
//! What it does NOT handle (each is pinned by a test, none is detected):
//! - any other test marker: `#![cfg(test)]`, `#[cfg(not(test))]`,
//!   `#[cfg(all(test, ..))]`, `#[cfg( test )]`: the text is scanned as
//!   production code;
//! - `macro_rules!` bodies, `include!`/`include_str!`, `concat!` and `stringify!`:
//!   a literal in a macro body counts, a string built by a macro is not seen;
//! - `#[cfg(test)]` on anything but an inline mod (an item, a `mod x;`, or an
//!   attribute or comment between the marker and the `mod`): `Err`, because
//!   the scanner cannot tell what code it would be hiding;
//! - escapes are not decoded: `\x`, `\u{..}` and a string-continuation
//!   backslash only turn into a space as described above;
//! - whether an `r` starts a raw string is judged from the previous one or two
//!   characters only, so text that is not valid Rust (`ar"x"`) is read as an
//!   identifier followed by a plain string.

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Number of `#` of a raw-string opener at `i` (`#*"`), if there is one.
fn raw_open(b: &[char], i: usize) -> Option<usize> {
    let hashes = b[i..].iter().take_while(|&&c| c == '#').count();
    (b.get(i + hashes) == Some(&'"')).then_some(hashes)
}

/// True when the `r` at `i` starts a raw string: it is not the tail of an
/// identifier, except for a lone `b` or `c` prefix (`br".."`, `cr".."`).
fn is_raw_start(b: &[char], i: usize) -> bool {
    let prefix = |k: usize| b[k] == 'b' || b[k] == 'c';
    i == 0 || !is_ident(b[i - 1]) || (prefix(i - 1) && (i < 2 || !is_ident(b[i - 2])))
}

/// End of a `//` comment: the index of its newline, or the end of input.
fn line_comment(b: &[char], mut i: usize) -> usize {
    while i < b.len() && b[i] != '\n' {
        i += 1;
    }
    i
}

/// End of a (nested) `/* */` comment that opens at `i`.
fn block_comment(b: &[char], mut i: usize) -> Result<usize, String> {
    let mut depth = 0usize;
    while i < b.len() {
        match (b[i], b.get(i + 1).copied()) {
            ('/', Some('*')) => {
                depth += 1;
                i += 2;
            }
            ('*', Some('/')) => {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => i += 1,
        }
    }
    Err("unterminated block comment".to_string())
}

/// A raw string whose `r` is at `start` and which has `hashes` `#`.
fn raw_string(b: &[char], start: usize, hashes: usize) -> Result<(usize, String), String> {
    let mut i = start + 2 + hashes;
    let mut s = String::new();
    while i < b.len() {
        if b[i] == '"' && (0..hashes).all(|k| b.get(i + 1 + k) == Some(&'#')) {
            return Ok((i + 1 + hashes, s));
        }
        s.push(b[i]);
        i += 1;
    }
    Err("unterminated raw string literal".to_string())
}

/// A `"` string whose opening quote is at `start`. A backslash and the next
/// character become one space.
fn plain_string(b: &[char], start: usize) -> Result<(usize, String), String> {
    let mut i = start + 1;
    let mut s = String::new();
    while i < b.len() {
        match b[i] {
            '"' => return Ok((i + 1, s)),
            '\\' => {
                s.push(' ');
                i += 2;
            }
            c => {
                s.push(c);
                i += 1;
            }
        }
    }
    Err("unterminated string literal".to_string())
}

/// End of the char literal (or lifetime tick) at `i`.
fn char_literal(b: &[char], i: usize) -> Result<usize, String> {
    let at = |k: usize| b.get(k).copied();
    if at(i + 1) == Some('\\') {
        let mut j = i + 3;
        while j < b.len() && b[j] != '\'' {
            j += 1;
        }
        if j >= b.len() {
            return Err("unterminated char literal".to_string());
        }
        Ok(j + 1)
    } else if at(i + 2) == Some('\'') {
        Ok(i + 3)
    } else {
        Ok(i + 1)
    }
}

/// Consumes one comment, string literal, raw string literal or char literal
/// at `i`, and any other character as a single step. Returns the next index
/// and, for a string literal, its contents.
fn step(b: &[char], i: usize) -> Result<(usize, Option<String>), String> {
    let next = b.get(i + 1).copied();
    Ok(match b[i] {
        '/' if next == Some('/') => (line_comment(b, i), None),
        '/' if next == Some('*') => (block_comment(b, i)?, None),
        'r' if is_raw_start(b, i) => match raw_open(b, i + 1) {
            Some(hashes) => {
                let (n, s) = raw_string(b, i, hashes)?;
                (n, Some(s))
            }
            None => (i + 1, None),
        },
        '"' => {
            let (n, s) = plain_string(b, i)?;
            (n, Some(s))
        }
        '\'' => (char_literal(b, i)?, None),
        _ => (i + 1, None),
    })
}

fn skip_ws(b: &[char], mut i: usize) -> usize {
    while i < b.len() && b[i].is_whitespace() {
        i += 1;
    }
    i
}

fn word_at(b: &[char], i: usize, w: &str) -> bool {
    b[i..].starts_with(&w.chars().collect::<Vec<_>>())
}

/// Skips whitespace and an optional `pub` / `pub(...)`.
fn skip_visibility(b: &[char], i: usize) -> usize {
    let mut i = skip_ws(b, i);
    if word_at(b, i, "pub") {
        i = skip_ws(b, i + 3);
        if b.get(i) == Some(&'(') {
            while i < b.len() && b[i] != ')' {
                i += 1;
            }
            i = skip_ws(b, (i + 1).min(b.len()));
        }
    }
    i
}

/// Index of the `{` that opens the inline `mod` behind a `#[cfg(test)]`
/// attribute that ended at `i`. Anything else behind the attribute is an
/// error: it could hide production code.
fn mod_body_start(b: &[char], i: usize) -> Result<usize, String> {
    let mut i = skip_visibility(b, i);
    if !(word_at(b, i, "mod") && b.get(i + 3).is_some_and(|c| c.is_whitespace())) {
        return Err("a #[cfg(test)] attribute does not open an inline mod".to_string());
    }
    while i < b.len() && b[i] != '{' {
        if b[i] == ';' {
            return Err("a #[cfg(test)] mod has no inline body".to_string());
        }
        // A comment before the `{` may hold `;` or `{`: step over it whole.
        i = if b[i] == '/' { step(b, i)?.0 } else { i + 1 };
    }
    Ok(i)
}

/// Index just past the `}` that closes the block opened at `i`.
fn skip_braced(b: &[char], mut i: usize) -> Result<usize, String> {
    let mut depth = 0usize;
    while i < b.len() {
        match b[i] {
            '{' => {
                depth += 1;
                i += 1;
            }
            '}' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            _ => i = step(b, i)?.0,
        }
    }
    Err("a #[cfg(test)] mod is never closed".to_string())
}

/// Skips a `#[cfg(test)] mod name { ... }` whose attribute ended at `i`.
fn skip_test_mod(b: &[char], i: usize) -> Result<usize, String> {
    skip_braced(b, mod_body_start(b, i)?)
}

/// Contents of every string literal outside comments and outside
/// `#[cfg(test)] mod` blocks.
pub(crate) fn string_literals(src: &str) -> Result<Vec<String>, String> {
    let b: Vec<char> = src.chars().collect();
    let mark: Vec<char> = "#[cfg(test)]".chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(&mark) {
            i = skip_test_mod(&b, i + mark.len())?;
            continue;
        }
        let (next, literal) = step(&b, i)?;
        out.extend(literal);
        i = next;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lits(src: &str) -> Vec<String> {
        string_literals(src).expect("source scans")
    }

    fn err(src: &str) -> String {
        string_literals(src).expect_err("source is refused")
    }

    #[test]
    fn escaped_quote_and_backslash_stay_inside_the_string() {
        // `"x\"y"` keeps going past the escaped quote; `"p\\"` ends at the
        // quote after the escaped backslash, so `"q"` is a separate literal.
        let src = r#"a("x\"y"); b("p\\"); c("q");"#;
        assert_eq!(lits(src), ["x y", "p ", "q"]);
    }

    #[test]
    fn escapes_become_one_space_and_are_not_decoded() {
        assert_eq!(lits(r#""a\nb""#), ["a b"]);
        assert_eq!(lits(r#""\x41""#), [" 41"]);
        assert_eq!(lits(r#""\u{41}""#), [" {41}"]);
        // A backslash at the end of a line eats the newline; the indent stays.
        assert_eq!(lits("\"a\\\n  b\""), ["a   b"]);
        assert_eq!(lits(r#""\nSAM_X""#), [" SAM_X"]);
    }

    #[test]
    fn raw_strings_with_zero_one_and_two_hashes() {
        let src = "r\"a\\b\"; r#\"say \"hi\" now\"#; r##\"has \"# inside\"##; \"after\";";
        assert_eq!(
            lits(src),
            ["a\\b", "say \"hi\" now", "has \"# inside", "after"]
        );
        // A raw string with no closing hash count match is not closed early.
        assert_eq!(lits("r##\"a\"#b\"##"), ["a\"#b"]);
        assert_eq!(lits("r\"\""), [""]);
    }

    #[test]
    fn byte_strings_and_byte_chars() {
        let src = "b\"SAM_B\"; b'x'; b'\"'; b'\\''; br#\"SAM_BR \"q\"\"#; br\"raw\\\"; \"after\";";
        assert_eq!(lits(src), ["SAM_B", "SAM_BR \"q\"", "raw\\", "after"]);
    }

    #[test]
    fn c_strings_including_raw_c_strings() {
        let src = "c\"SAM_C\"; cr#\"SAM_CR \\\"q\\\" \"#; cr\"a\\\"; \"after\";";
        assert_eq!(lits(src), ["SAM_C", "SAM_CR \\\"q\\\" ", "a\\", "after"]);
    }

    #[test]
    fn a_two_character_raw_prefix_at_the_very_start_is_read_raw() {
        // `r` at index 1: the look-behind to index -1 must not be taken.
        assert_eq!(lits("br\"raw\"; \"after\""), ["raw", "after"]);
        assert_eq!(lits("cr\"raw\"; \"after\""), ["raw", "after"]);
        assert_eq!(lits("br#\"a\"b\"#; \"after\""), ["a\"b", "after"]);
    }

    #[test]
    fn an_identifier_ending_in_r_is_not_a_raw_prefix() {
        // Not valid Rust; it pins the rule that only a lone `b` / `c` prefix
        // and a non-identifier character make an `r` a raw-string start.
        assert_eq!(lits("ar\"a\\\"b\"; \"after\""), ["a b", "after"]);
        assert_eq!(lits("abr\"a\\\"b\"; \"after\""), ["a b", "after"]);
        assert_eq!(lits("zc\"a\\\"b\"; \"after\""), ["a b", "after"]);
        // `c` then `r` behind an identifier character: read raw, this would be
        // `a\` and then an unterminated string.
        assert_eq!(lits("zcr\"a\\\"b\"; \"after\""), ["a b", "after"]);
    }

    #[test]
    fn raw_identifiers_and_loop_variables_are_not_strings() {
        let src = "let r#type = 1; for r in x { } let r = 2; \"SAM_R\";";
        assert_eq!(lits(src), ["SAM_R"]);
        assert_eq!(lits("r#\"a\"#"), ["a"]);
        assert_eq!(lits("r"), Vec::<String>::new());
    }

    #[test]
    fn char_literals_hide_quotes_and_braces() {
        let src = "('\"', '\\'', '\\\\', '{', '\\u{1F600}', 'é', '/', \"after\");";
        assert_eq!(lits(src), ["after"]);
    }

    #[test]
    fn lifetimes_are_not_char_literals() {
        let src = "fn f<'a, 'b: 'a>(x: &'a str, y: &'static str) -> &'a str { \"SAM_L\" }";
        assert_eq!(lits(src), ["SAM_L"]);
        // A lifetime tick two characters before a quote must not eat the string.
        assert_eq!(lits("impl<'a>X<'a> { \"SAM_M\" }"), ["SAM_M"]);
    }

    #[test]
    fn comments_hide_strings_and_do_not_leak_quotes() {
        let src = "// \"line\"\n/// \"doc\"\n//! \"inner\"\n// don't \"quote\n\"a\";\n";
        assert_eq!(lits(src), ["a"]);
        // A line comment at the end of input needs no newline.
        assert_eq!(lits("\"a\"; // \"b\""), ["a"]);
        // The line comment stops at the newline: the next line is code.
        assert_eq!(lits("// \"x\"\n\"y\""), ["y"]);
    }

    #[test]
    fn block_comments_nest_and_end_at_the_matching_close() {
        let src = "/* a /* \"b\" */ \"c\" */ \"real\"; /**/ \"two\"; /*/ \"hidden\" */ \"three\";";
        assert_eq!(lits(src), ["real", "two", "three"]);
        assert_eq!(lits("/* /* /* \"d\" */ */ \"e\" */ \"f\""), ["f"]);
    }

    #[test]
    fn a_string_may_contain_comment_openers() {
        let src = "\"http://x\"; \"/* not a comment\"; \"*/\"; \"after\";";
        assert_eq!(lits(src), ["http://x", "/* not a comment", "*/", "after"]);
    }

    #[test]
    fn production_code_around_a_test_mod_still_counts() {
        let src = "\"before\";\n#[cfg(test)]\nmod tests {\n    fn t() { \"in_test\"; let _ = '}'; \"}\"; r#\"}\"#; /* } */ // }\n    }\n    mod inner { fn u() { \"deep\"; } }\n}\n\"after\";\n";
        assert_eq!(lits(src), ["before", "after"]);
    }

    #[test]
    fn production_code_after_an_inner_test_mod_still_counts() {
        let src = "#[cfg(test)]\npub(super) mod tests { fn t() { \"SAM_IN_TEST\"; let _ = '{'; \"}\"; } }\nfn f() { err(\"SAM_REAL\"); }\n";
        assert_eq!(lits(src), ["SAM_REAL"]);
    }

    #[test]
    fn every_visibility_form_of_a_test_mod_is_skipped() {
        for vis in [
            "",
            "pub ",
            "pub(crate) ",
            "pub ( super ) ",
            "pub(in crate::a) ",
        ] {
            let src = format!("#[cfg(test)] {vis}mod t {{ \"hidden\"; }} \"kept\";");
            assert_eq!(lits(&src), ["kept"], "{vis:?}");
        }
    }

    #[test]
    fn checker_fails_when_the_test_marker_does_not_open_a_mod() {
        let src = "#[cfg(test)]\nfn helper() {}\nfn f() { err(\"SAM_REAL\"); }\n";
        assert_eq!(
            err(src),
            "a #[cfg(test)] attribute does not open an inline mod"
        );
        // Another attribute or a comment behind the marker is also refused.
        for gap in ["#[allow(dead_code)] ", "/* c */ ", "// c\n", "/// d\n"] {
            let src = format!("#[cfg(test)] {gap}mod t {{ }}");
            assert_eq!(
                err(&src),
                "a #[cfg(test)] attribute does not open an inline mod",
                "{gap:?}"
            );
        }
        // `mod` must be a whole word.
        assert_eq!(
            err("#[cfg(test)] modx t { }"),
            "a #[cfg(test)] attribute does not open an inline mod"
        );
    }

    #[test]
    fn a_test_mod_without_an_inline_body_is_refused() {
        assert_eq!(
            err("#[cfg(test)] mod tests;"),
            "a #[cfg(test)] mod has no inline body"
        );
    }

    #[test]
    fn an_unclosed_test_mod_is_refused() {
        let msg = "a #[cfg(test)] mod is never closed";
        assert_eq!(err("#[cfg(test)] mod t { fn f() { }"), msg);
        assert_eq!(err("#[cfg(test)] mod t { \"}\" "), msg);
        // No `{` at all before the end of input.
        assert_eq!(err("#[cfg(test)] mod t"), msg);
    }

    #[test]
    fn an_unfinished_visibility_paren_is_an_error_not_a_panic() {
        assert_eq!(
            err("#[cfg(test)] pub(crate"),
            "a #[cfg(test)] attribute does not open an inline mod"
        );
    }

    #[test]
    fn unterminated_literals_and_comments_are_refused() {
        assert_eq!(err("\"abc"), "unterminated string literal");
        assert_eq!(err("\"abc\\"), "unterminated string literal");
        assert_eq!(err("b\"abc"), "unterminated string literal");
        assert_eq!(err("r#\"abc\""), "unterminated raw string literal");
        assert_eq!(err("r\"abc"), "unterminated raw string literal");
        assert_eq!(err("/* a /* b */ c"), "unterminated block comment");
        assert_eq!(err("'\\n"), "unterminated char literal");
        assert_eq!(err("'\\"), "unterminated char literal");
        // The same inside a skipped test mod.
        assert_eq!(
            err("#[cfg(test)] mod t { \"x }"),
            "unterminated string literal"
        );
        assert_eq!(
            err("#[cfg(test)] mod t { /* x }"),
            "unterminated block comment"
        );
    }

    #[test]
    fn other_test_markers_are_not_recognised_and_their_code_counts() {
        for src in [
            "#[cfg(not(test))] mod m { \"kept\"; }",
            "#[cfg(all(test, unix))] mod m { \"kept\"; }",
            "#[cfg( test )] mod m { \"kept\"; }",
            "#![cfg(test)] \"kept\";",
        ] {
            assert_eq!(lits(src), ["kept"], "{src}");
        }
    }

    #[test]
    fn a_marker_inside_a_string_or_comment_is_not_a_marker() {
        let src = "\"#[cfg(test)]\"; // #[cfg(test)]\n/* #[cfg(test)] */ \"x\";";
        assert_eq!(lits(src), ["#[cfg(test)]", "x"]);
    }

    #[test]
    fn comment_gaps_before_the_brace_are_stepped_over() {
        for gap in ["/* ; */", "/* { */", "// ;\n", "// {\n", "/* /* { */ ; */"] {
            let src = format!("#[cfg(test)] mod t {gap} {{ \"hidden\"; }} \"kept\";");
            assert_eq!(lits(&src), ["kept"], "{gap:?}");
            // Inside an enclosing block, no closing `}` may supply a missing balance.
            let src =
                format!("mod outer {{ #[cfg(test)] mod t {gap} {{ }} fn x() {{ \"kept\"; }} }}");
            assert_eq!(lits(&src), ["kept"], "{gap:?}");
        }
        // A comment that never ends is refused, not skipped.
        assert_eq!(
            err("#[cfg(test)] mod t /* { "),
            "unterminated block comment"
        );
    }

    #[test]
    fn macro_bodies_and_macro_arguments_are_read_as_plain_code() {
        // A literal in a macro body counts as production code.
        assert_eq!(
            lits("macro_rules! m { () => { \"in_macro\" } }"),
            ["in_macro"]
        );
        // Macro arguments are read as plain literals: the path given to `include!` /
        // `include_str!` counts and the file is not read; `concat!` is not joined.
        let src = "concat!(\"a\", \"b\"); stringify!(\"c\"); include_str!(\"d.txt\"); include!(\"e.rs\");";
        assert_eq!(lits(src), ["a", "b", "c", "d.txt", "e.rs"]);
    }

    #[test]
    fn empty_and_literal_free_sources_yield_nothing() {
        assert_eq!(lits(""), Vec::<String>::new());
        assert_eq!(lits("fn f() -> u8 { 1 }"), Vec::<String>::new());
    }
}
