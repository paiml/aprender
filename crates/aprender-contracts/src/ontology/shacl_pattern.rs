//! aprender#8039 — `sh:pattern` as XPath and Java read it, rewritten where this engine's syntax means more.
//! A value must not pass here that another processor rejects, so what is not read alike is refused.

use std::iter::Peekable;
use std::str::Chars;

/// Escapes of one letter that stand for themselves in all three.
const CONTROL: &str = "nrt";

/// What is left of a pattern, what is written so far, and where in the pattern this is.
struct Rewriter<'a> {
    chars: Peekable<Chars<'a>>,
    out: String,
    class: bool,
    /// Where in `out` the class starts, and whether its last character is a `-` after another: an open range.
    start: usize,
    dash: bool,
    depth: usize,
    dot_all: bool,
}

/// The expression to compile for `pattern`: `\d` and `\w` are ASCII, and without `dot_all` the `.` stops at
/// every line end.
///
/// # Errors
/// The name of the construct that is refused.
pub fn rewrite(pattern: &str, dot_all: bool) -> Result<String, String> {
    let mut to = Rewriter {
        chars: pattern.chars().peekable(),
        out: String::with_capacity(pattern.len()),
        class: false,
        start: 0,
        dash: false,
        depth: 0,
        dot_all,
    };
    while let Some(c) = to.chars.next() {
        match c {
            '\\' => to.escape()?,
            _ if to.class => to.inside_class(c)?,
            _ => to.outside_class(c)?,
        }
    }
    Ok(to.out)
}

impl Rewriter<'_> {
    fn escape(&mut self) -> Result<(), String> {
        let dash = std::mem::take(&mut self.dash);
        match self.chars.next() {
            Some(e) if dash && "dDwW".contains(e) => {
                return Err(format!("\\{e} as the end of a range"));
            }
            Some('d') => self.out.push_str("[0-9]"),
            Some('D') => self.out.push_str("[^0-9]"),
            Some('w') => self.out.push_str("[0-9A-Za-z_]"),
            Some('W') => self.out.push_str("[^0-9A-Za-z_]"),
            // `\<` and `\>` are word boundaries here and plain characters elsewhere
            Some(e) if CONTROL.contains(e) || (e.is_ascii_punctuation() && !"<>".contains(e)) => {
                self.out.extend(['\\', e]);
            }
            e => return Err(format!("\\{}", e.map(String::from).unwrap_or_default())),
        }
        Ok(())
    }

    fn inside_class(&mut self, c: char) -> Result<(), String> {
        match c {
            '[' => return Err("a class inside a class".into()),
            '&' | '~' | '-' if self.chars.peek() == Some(&c) => {
                return Err("a doubled operator in a class".into());
            }
            ']' => self.class = false,
            _ => {}
        }
        self.dash = c == '-' && self.out.len() > self.start;
        self.out.push(c);
        Ok(())
    }

    fn outside_class(&mut self, c: char) -> Result<(), String> {
        match c {
            '[' => return self.open_class(),
            '(' => return self.open_group(),
            '.' if !self.dot_all => {
                self.out.push_str(r"[^\n\r\x{85}\x{2028}\x{2029}]");
                return Ok(());
            }
            // `{ 2 }` is a count here and an error in Java
            '{' => counted(self.chars.clone())?,
            ')' => self.depth = self.depth.saturating_sub(1),
            '*' | '+' | '?' | '}' if self.repeats_again() => {
                return Err("a quantifier of a quantifier".into());
            }
            '$' if !self.ends_here() => return Err("`$` before the end".into()),
            _ => {}
        }
        self.out.push(c);
        Ok(())
    }

    fn open_class(&mut self) -> Result<(), String> {
        self.class = true;
        self.out.push('[');
        self.out.extend(self.chars.next_if_eq(&'^'));
        self.start = self.out.len();
        if self.chars.peek() == Some(&']') {
            return Err("`]` at the start of a class".into());
        }
        Ok(())
    }

    fn open_group(&mut self) -> Result<(), String> {
        self.depth += 1;
        self.out.push('(');
        if self.chars.next_if_eq(&'?').is_some() {
            if self.chars.next_if_eq(&':').is_none() {
                return Err("a `(?` group other than `(?:`".into());
            }
            self.out.push_str("?:");
        }
        Ok(())
    }

    /// `a++` is possessive in Java and a repeated repetition here; `a???` is an error there.
    fn repeats_again(&mut self) -> bool {
        matches!(self.chars.peek(), Some('*' | '+' | '{'))
            || self.chars.clone().take(2).eq(['?', '?'])
    }

    /// The caller reads `$` as Java does, which holds only where the match ends there: before nothing but closing
    /// parentheses, or before a `|` outside every group.
    fn ends_here(&self) -> bool {
        let closes = self.chars.clone().take_while(|c| *c == ')').count();
        match self.chars.clone().nth(closes) {
            None => true,
            Some(next) => next == '|' && closes == self.depth,
        }
    }
}

/// `n}`, `n,}` or `n,m}` of ASCII digits next, none over 1000: Java holds no count over 2147483647.
fn counted(mut after: Peekable<Chars<'_>>) -> Result<(), &'static str> {
    let mut text = String::new();
    while let Some(c) = after.next_if(|c| c.is_ascii_digit() || *c == ',') {
        text.push(c);
    }
    let (low, high) = text.split_once(',').unwrap_or((&text, ""));
    if low.is_empty() || high.contains(',') || after.next() != Some('}') {
        return Err("`{` that opens no count");
    }
    let over = |n: &str| !n.is_empty() && !n.parse::<u32>().is_ok_and(|n| n <= 1000);
    if over(low) || over(high) {
        return Err("a count over 1000");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::rewrite;

    fn matches(pattern: &str, value: &str) -> bool {
        let text = rewrite(pattern, false).expect(pattern);
        regex::Regex::new(&text).expect(pattern).is_match(value)
    }

    #[test]
    fn digits_and_word_characters_are_ascii() {
        for (pattern, yes, no) in [
            (r"^\d+$", "12", "\u{661}"),
            (r"^\w+$", "a_1", "é"),
            (r"^\D$", "\u{661}", "1"),
            (r"^\W$", "é", "a"),
            (r"^[\d-]+$", "1-2", "\u{661}"),
            (r"^[^\w]$", "é", "a"),
        ] {
            assert!(matches(pattern, yes), "{pattern} {yes}");
            assert!(!matches(pattern, no), "{pattern} {no}");
        }
    }

    #[test]
    fn a_dot_stops_at_every_line_end() {
        for end in ["\n", "\r", "\u{85}", "\u{2028}", "\u{2029}"] {
            let value = format!("a{end}b");
            assert!(!matches("^a.b$", &value), "{end:?}");
            let all = rewrite("^a.b$", true).expect("plain");
            let all = regex::RegexBuilder::new(&all)
                .dot_matches_new_line(true)
                .build();
            assert!(all.expect("compiles").is_match(&value), "{end:?}");
        }
        assert!(matches(r"^a\.[.]$", "a.."));
    }

    #[test]
    fn what_is_read_alike_is_kept() {
        for (pattern, value) in [
            (r"^(?:ab)+?c??$", "ab"),
            (
                r"^\{\}\$\^\|\/\-x{1000}$",
                &format!("{{}}$^|/-{}", "x".repeat(1000)),
            ),
            (r"^x{2,3}\++$", "xx++"),
            (r"^x{2}y{1,}[{ ]\{ 2 }$", "xxy{{ 2 }"),
            (r"^[a-z&~]\t$", "&\t"),
            (r"^[-\d][^-\d][\d-z][a\-\d]$", "-x-5"),
            (r"^\???(a$)|b$", "a"),
        ] {
            assert!(matches(pattern, value), "{pattern}");
        }
    }

    #[test]
    fn what_is_not_read_alike_is_refused() {
        for pattern in [
            r"[0-\d]",
            r"[ -\D]",
            r"[\[-\w]",
            r"[^\\-\W]",
            r"\s",
            r"\S",
            r"\b",
            r"\<",
            r"\>",
            r"\v",
            r"\h",
            r"\A",
            r"\z",
            r"\1",
            r"\u0041",
            "a\\",
            r"\p{Alpha}",
            r"\p{IsLatin}",
            r"\pL",
            r"\p{Lu}",
            r"\P{L}",
            r"[\p{L}]",
            "a{1001}",
            "a{1,1001}",
            "a{1001,}",
            "a{3000000000}",
            "[[:alpha:]]",
            "[a[b]]",
            "[]a]",
            "[^]a]",
            "[a&&b]",
            "[a--b]",
            "[a~~b]",
            "(?i)a",
            "(?=a)",
            "a++",
            "a*+",
            "a?+",
            "^a???$",
            "a*??",
            "a{2}??",
            "(a$|b)\n",
            "((a$)|b)c",
            "a{2}+",
            "a**",
            "a+{2}",
            "a{ 2 }",
            "a{2, 3}",
            "a{2 ,3}",
            "a{,2}",
            "a{x}",
            "a{2",
            "a{",
        ] {
            assert!(rewrite(pattern, false).is_err(), "{pattern}");
        }
        let refused = Err("a count over 1000".to_string());
        assert_eq!(rewrite("a{1001}", false), refused);
    }
}
