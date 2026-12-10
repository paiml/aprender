//! A small RFC 5234 and RFC 7405 matcher, enough to run the grammars in
//! `tables/grammars`. Test-only: nothing in the shipped crate reads those files.
//!
//! Supported: rule definitions with indented continuation lines, `;` comments,
//! `/` alternation, concatenation, groups, options, `n`, `n*m`, `*` repetition,
//! `"..."` (case-insensitive), `%s"..."` and `%i"..."`, `%xNN` and `%xNN-MM`.
//! Matching returns the set of end offsets, so alternation never commits early.

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Node {
    Alt(Vec<Node>),
    Seq(Vec<Node>),
    Rep {
        min: usize,
        max: Option<usize>,
        node: Box<Node>,
    },
    Lit {
        text: Vec<u8>,
        sensitive: bool,
    },
    Range(u8, u8),
    Rule(String),
}

pub(super) struct Grammar {
    pub(super) rules: BTreeMap<String, Node>,
}

fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            ';' if !quoted => return &line[..idx],
            _ => {}
        }
    }
    line
}

/// The RFC 5234 core rules this suite uses.
fn core_rule(name: &str) -> Option<Node> {
    let range = |lo, hi| Node::Range(lo, hi);
    Some(match name {
        "ALPHA" => Node::Alt(vec![range(0x41, 0x5A), range(0x61, 0x7A)]),
        "DIGIT" => range(0x30, 0x39),
        "HEXDIG" => Node::Alt(vec![
            range(0x30, 0x39),
            range(0x41, 0x46),
            range(0x61, 0x66),
        ]),
        "HTAB" => range(0x09, 0x09),
        "SP" => range(0x20, 0x20),
        "LF" => range(0x0A, 0x0A),
        _ => return None,
    })
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn skip_space(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.pos += 1;
        }
    }

    fn number(&mut self) -> Option<usize> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        let digits: String = self.chars[start..self.pos].iter().collect();
        digits.parse().ok()
    }

    fn alternation(&mut self) -> Result<Node, String> {
        let mut arms = vec![self.sequence()?];
        while self.peek() == Some('/') {
            self.pos += 1;
            arms.push(self.sequence()?);
        }
        Ok(if arms.len() == 1 {
            arms.remove(0)
        } else {
            Node::Alt(arms)
        })
    }

    fn sequence(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        loop {
            self.skip_space();
            if matches!(self.peek(), None | Some('/' | ')' | ']')) {
                break;
            }
            items.push(self.repeat()?);
        }
        if items.is_empty() {
            return Err("empty alternative".to_owned());
        }
        Ok(if items.len() == 1 {
            items.remove(0)
        } else {
            Node::Seq(items)
        })
    }

    fn repeat(&mut self) -> Result<Node, String> {
        let low = self.number();
        let star = self.peek() == Some('*');
        let bounds = if star {
            self.pos += 1;
            Some((low.unwrap_or(0), self.number()))
        } else {
            low.map(|n| (n, Some(n)))
        };
        let element = self.element()?;
        Ok(match bounds {
            Some((min, max)) => Node::Rep {
                min,
                max,
                node: Box::new(element),
            },
            None => element,
        })
    }

    fn quoted(&mut self) -> Result<Vec<u8>, String> {
        if self.peek() != Some('"') {
            return Err("expected a quote".to_owned());
        }
        self.pos += 1;
        let mut text = Vec::new();
        loop {
            match self.peek() {
                Some('"') => break,
                Some(c) if c.is_ascii() => text.push(c as u8),
                _ => return Err("unterminated or non-ASCII string".to_owned()),
            }
            self.pos += 1;
        }
        self.pos += 1;
        Ok(text)
    }

    fn hex(&mut self) -> Result<u8, String> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
            self.pos += 1;
        }
        let digits: String = self.chars[start..self.pos].iter().collect();
        u8::from_str_radix(&digits, 16).map_err(|e| format!("bad hex {digits:?}: {e}"))
    }

    fn element(&mut self) -> Result<Node, String> {
        match self.peek() {
            Some('(') => {
                self.pos += 1;
                let inner = self.alternation()?;
                self.close(')')?;
                Ok(inner)
            }
            Some('[') => {
                self.pos += 1;
                let inner = self.alternation()?;
                self.close(']')?;
                Ok(Node::Rep {
                    min: 0,
                    max: Some(1),
                    node: Box::new(inner),
                })
            }
            Some('"') => Ok(Node::Lit {
                text: self.quoted()?,
                sensitive: false,
            }),
            Some('%') => self.percent(),
            Some(c) if c.is_ascii_alphabetic() => {
                let start = self.pos;
                while self
                    .peek()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '-')
                {
                    self.pos += 1;
                }
                Ok(Node::Rule(self.chars[start..self.pos].iter().collect()))
            }
            other => Err(format!("unexpected {other:?} at {}", self.pos)),
        }
    }

    fn close(&mut self, want: char) -> Result<(), String> {
        self.skip_space();
        if self.peek() != Some(want) {
            return Err(format!("expected {want:?} at {}", self.pos));
        }
        self.pos += 1;
        Ok(())
    }

    fn percent(&mut self) -> Result<Node, String> {
        self.pos += 1;
        let kind = self.peek();
        self.pos += 1;
        match kind {
            Some(c @ ('s' | 'i')) => Ok(Node::Lit {
                text: self.quoted()?,
                sensitive: c == 's',
            }),
            Some('x') => {
                let low = self.hex()?;
                if self.peek() != Some('-') {
                    return Ok(Node::Range(low, low));
                }
                self.pos += 1;
                Ok(Node::Range(low, self.hex()?))
            }
            other => Err(format!("unsupported % form {other:?}")),
        }
    }
}

impl Grammar {
    pub(super) fn parse(source: &str) -> Result<Self, String> {
        let mut logical: Vec<String> = Vec::new();
        for raw in source.lines() {
            let line = strip_comment(raw);
            if line.trim().is_empty() {
                continue;
            }
            if line.starts_with([' ', '\t']) {
                let last = logical.last_mut().ok_or("continuation before a rule")?;
                last.push(' ');
                last.push_str(line.trim());
            } else {
                logical.push(line.trim().to_owned());
            }
        }
        let mut rules = BTreeMap::new();
        for text in logical {
            let (name, body) = text
                .split_once('=')
                .ok_or_else(|| format!("no '=' in {text:?}"))?;
            let mut parser = Parser {
                chars: body.chars().collect(),
                pos: 0,
            };
            let node = parser.alternation()?;
            if parser.peek().is_some() {
                return Err(format!("trailing text in rule {}", name.trim()));
            }
            if rules.insert(name.trim().to_owned(), node).is_some() {
                return Err(format!("rule {} defined twice", name.trim()));
            }
        }
        Ok(Self { rules })
    }

    /// True when `rule` matches the whole of `input`.
    pub(super) fn accepts(&self, rule: &str, input: &str) -> bool {
        let node = Node::Rule(rule.to_owned());
        self.ends(&node, input.as_bytes(), 0).contains(&input.len())
    }

    fn ends(&self, node: &Node, input: &[u8], pos: usize) -> BTreeSet<usize> {
        match node {
            Node::Alt(arms) => arms
                .iter()
                .flat_map(|arm| self.ends(arm, input, pos))
                .collect(),
            Node::Seq(items) => self.ends_seq(items, input, pos),
            Node::Rep { min, max, node } => self.ends_rep(*min, *max, node, input, pos),
            Node::Lit { text, sensitive } => ends_lit(text, *sensitive, input, pos),
            Node::Range(low, high) => match input.get(pos) {
                Some(byte) if (*low..=*high).contains(byte) => BTreeSet::from([pos + 1]),
                _ => BTreeSet::new(),
            },
            Node::Rule(name) => match self.rules.get(name) {
                Some(body) => self.ends(body, input, pos),
                None => {
                    core_rule(name).map_or_else(BTreeSet::new, |body| self.ends(&body, input, pos))
                }
            },
        }
    }

    fn ends_seq(&self, items: &[Node], input: &[u8], pos: usize) -> BTreeSet<usize> {
        let mut current = BTreeSet::from([pos]);
        for item in items {
            let mut next = BTreeSet::new();
            for &at in &current {
                next.extend(self.ends(item, input, at));
            }
            current = next;
        }
        current
    }

    fn ends_rep(
        &self,
        min: usize,
        max: Option<usize>,
        node: &Node,
        input: &[u8],
        pos: usize,
    ) -> BTreeSet<usize> {
        let limit = max.unwrap_or(input.len() + 1);
        let mut found = BTreeSet::new();
        let mut frontier = BTreeSet::from([pos]);
        for count in 0..=limit {
            if count >= min {
                found.extend(frontier.iter().copied());
            }
            let mut next = BTreeSet::new();
            for &at in &frontier {
                next.extend(self.ends(node, input, at));
            }
            if count == limit || next.is_empty() {
                break;
            }
            frontier = next;
        }
        found
    }

    fn references(node: &Node, into: &mut BTreeSet<String>) {
        match node {
            Node::Alt(items) | Node::Seq(items) => {
                for item in items {
                    Self::references(item, into);
                }
            }
            Node::Rep { node, .. } => Self::references(node, into),
            Node::Rule(name) => {
                into.insert(name.clone());
            }
            Node::Lit { .. } | Node::Range(..) => {}
        }
    }

    /// Rules that are named in a body but defined neither here nor as a core rule.
    pub(super) fn undefined_rules(&self) -> BTreeSet<String> {
        let mut used = BTreeSet::new();
        self.rules
            .values()
            .for_each(|body| Self::references(body, &mut used));
        used.into_iter()
            .filter(|name| !self.rules.contains_key(name) && core_rule(name).is_none())
            .collect()
    }

    /// Defined rules that `start` never reaches.
    pub(super) fn unreachable_rules(&self, start: &str) -> BTreeSet<String> {
        let mut seen = BTreeSet::from([start.to_owned()]);
        let mut todo = vec![start.to_owned()];
        while let Some(name) = todo.pop() {
            let mut used = BTreeSet::new();
            if let Some(body) = self.rules.get(&name) {
                Self::references(body, &mut used);
            }
            for next in used {
                if self.rules.contains_key(&next) && seen.insert(next.clone()) {
                    todo.push(next);
                }
            }
        }
        self.rules
            .keys()
            .filter(|name| !seen.contains(*name))
            .cloned()
            .collect()
    }

    /// Case-insensitive literals that hold a letter: the places where RFC 5234
    /// would match both cases, so each one has to be a deliberate choice.
    pub(super) fn plain_letter_literals(&self) -> BTreeSet<String> {
        fn walk(node: &Node, into: &mut BTreeSet<String>) {
            match node {
                Node::Alt(items) | Node::Seq(items) => {
                    for item in items {
                        walk(item, into);
                    }
                }
                Node::Rep { node, .. } => walk(node, into),
                Node::Lit { text, sensitive } if !sensitive => {
                    if text.iter().any(u8::is_ascii_alphabetic) {
                        into.insert(String::from_utf8_lossy(text).into_owned());
                    }
                }
                _ => {}
            }
        }
        let mut found = BTreeSet::new();
        self.rules.values().for_each(|body| walk(body, &mut found));
        found
    }
}

/// The ids listed under `semantic_rules:` in a grammar's header comment.
pub(super) fn semantic_ids(source: &str) -> BTreeSet<String> {
    source
        .lines()
        .filter_map(|line| line.strip_prefix(";   - id: "))
        .map(|id| id.trim().to_owned())
        .collect()
}

fn ends_lit(text: &[u8], sensitive: bool, input: &[u8], pos: usize) -> BTreeSet<usize> {
    let end = pos + text.len();
    let same = input.get(pos..end).is_some_and(|window| {
        if sensitive {
            window == text
        } else {
            window.eq_ignore_ascii_case(text)
        }
    });
    if same {
        BTreeSet::from([end])
    } else {
        BTreeSet::new()
    }
}
