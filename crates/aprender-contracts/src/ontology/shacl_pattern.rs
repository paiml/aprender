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
    /// The open groups, and whether a `^` is in each.
    groups: Vec<bool>,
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
        groups: Vec::new(),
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
            '^' => self.start_of_text()?,
            ')' => self.close_group()?,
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
        self.groups.push(false);
        self.out.push('(');
        if self.chars.next_if_eq(&'?').is_some() {
            if self.chars.next_if_eq(&':').is_none() {
                return Err("a `(?` group other than `(?:`".into());
            }
            self.out.push_str("?:");
        }
        Ok(())
    }

    fn close_group(&mut self) -> Result<(), String> {
        match self.groups.pop() {
            Some(true) => self.start_of_text(),
            _ => Ok(()),
        }
    }

    /// After a `^`, or a group with one: Java ends a repetition at the first round that takes no character, and this
    /// engine does not. Without a `^` in it that decides nothing.
    fn start_of_text(&mut self) -> Result<(), String> {
        if matches!(self.chars.peek(), Some('*' | '+' | '?' | '{')) {
            return Err("a `^` that is repeated".into());
        }
        if let Some(group) = self.groups.last_mut() {
            *group = true;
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
            Some(next) => next == '|' && closes == self.groups.len(),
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
#[path = "shacl_pattern_tests.rs"]
mod tests;
