//! Does a Rust source lex? The quick answer, for the files where the token tree itself is not wanted.
//!
//! [`surely_lexes`] walks the bytes once and keeps nothing. It answers `true` only for text made of the common
//! token forms, each by the rule `proc_macro2` has for it, and `false` for everything it does not know: a caller
//! that needs the verdict or the message for such a text asks `proc_macro2` itself.

/// `true` only if `text.parse::<proc_macro2::TokenStream>()` succeeds. `false` says nothing.
pub(crate) fn surely_lexes(text: &str) -> bool {
    // A carriage return is an error in some places and white space in others.
    if text.contains('\r') {
        return false;
    }
    let mut scan = Scan {
        b: text.as_bytes(),
        i: 0,
        open: Vec::new(),
    };
    while scan.i < scan.b.len() {
        if scan.token().is_none() {
            return false;
        }
    }
    scan.open.is_empty()
}

struct Scan<'a> {
    b: &'a [u8],
    i: usize,
    /// The closing delimiters still to come.
    open: Vec<u8>,
}

fn is_word(c: u8) -> bool {
    c == b'_' || c.is_ascii_alphanumeric()
}

/// `None` from any method: not known to lex.
impl Scan<'_> {
    /// The byte `n` places on; 0 past the end, which no rule accepts.
    fn at(&self, n: usize) -> u8 {
        self.b.get(self.i + n).copied().unwrap_or(0)
    }

    fn skip_while(&mut self, wanted: impl Fn(u8) -> bool) {
        let rest = self.b.get(self.i..).unwrap_or_default();
        self.i += rest.iter().position(|&c| !wanted(c)).unwrap_or(rest.len());
    }

    /// One token, one stretch of white space or one comment.
    fn token(&mut self) -> Option<()> {
        let c = self.at(0);
        match c {
            b' ' | 0x09..=0x0d => self.skip_while(|c| matches!(c, b' ' | 0x09..=0x0d)),
            b'/' => return self.lex_slash(),
            b'(' => self.delimiter(b')'),
            b'[' => self.delimiter(b']'),
            b'{' => self.delimiter(b'}'),
            b')' | b']' | b'}' => return self.close_delimiter(c),
            b'"' => return self.quoted(1, false),
            b'\'' => return self.char_or_lifetime(),
            b'0'..=b'9' => return self.number(),
            _ if is_word(c) => return self.word(),
            _ if is_punct(c) => self.i += 1,
            _ => return None,
        }
        Some(())
    }

    fn lex_slash(&mut self) -> Option<()> {
        match self.at(1) {
            b'/' => self.skip_while(|c| c != b'\n'),
            b'*' => return self.block_comment(),
            _ => self.i += 1,
        }
        Some(())
    }

    fn close_delimiter(&mut self, c: u8) -> Option<()> {
        if self.open.pop() != Some(c) {
            return None;
        }
        self.i += 1;
        Some(())
    }

    fn delimiter(&mut self, closing: u8) {
        self.open.push(closing);
        self.i += 1;
    }

    fn block_comment(&mut self) -> Option<()> {
        let mut depth = 0usize;
        loop {
            match (self.b.get(self.i)?, self.b.get(self.i + 1)?) {
                (b'/', b'*') => {
                    depth += 1;
                    self.i += 2;
                }
                (b'*', b'/') => {
                    depth -= 1;
                    self.i += 2;
                    if depth == 0 {
                        return Some(());
                    }
                }
                _ => self.i += 1,
            }
        }
    }

    /// The end of a literal. What touches it would be its suffix.
    fn literal_ends(&self) -> Option<()> {
        let next = self.at(0);
        (!is_word(next) && next.is_ascii()).then_some(())
    }

    /// A `"…"` string whose text starts `start` places on; `bytes` for a byte string.
    fn quoted(&mut self, start: usize, bytes: bool) -> Option<()> {
        self.i += start;
        loop {
            match *self.b.get(self.i)? {
                b'"' => {
                    self.i += 1;
                    return self.literal_ends();
                }
                b'\\' if self.at(1) == b'\n' => self.i += 2,
                b'\\' => self.escape(bytes)?,
                c if bytes && !c.is_ascii() => return None,
                _ => self.i += 1,
            }
        }
    }

    /// An escape in a string or a character literal.
    fn escape(&mut self, bytes: bool) -> Option<()> {
        match self.at(1) {
            b'n' | b'r' | b't' | b'\\' | b'0' | b'\'' | b'"' => self.i += 2,
            b'x' => {
                let high = self.at(2);
                let in_range = matches!(high, b'0'..=b'7') || (bytes && high.is_ascii_hexdigit());
                if !in_range || !self.at(3).is_ascii_hexdigit() {
                    return None;
                }
                self.i += 4;
            }
            b'u' if !bytes && self.at(2) == b'{' => {
                self.i += 3;
                let from = self.i;
                self.skip_while(|c| c.is_ascii_hexdigit());
                let digits = std::str::from_utf8(self.b.get(from..self.i)?).ok()?;
                if digits.len() > 6 || self.at(0) != b'}' {
                    return None;
                }
                char::from_u32(u32::from_str_radix(digits, 16).ok()?)?;
                self.i += 1;
            }
            _ => return None,
        }
        Some(())
    }

    /// A raw string from its first `#` or `"` on. No text before the closing quote is special.
    fn raw(&mut self, bytes: bool) -> Option<()> {
        let from = self.i;
        self.skip_while(|c| c == b'#');
        let hashes = self.i - from;
        if hashes > 255 || self.at(0) != b'"' {
            return None;
        }
        loop {
            self.i += 1;
            let text = self.i;
            self.skip_while(|c| c != b'"');
            if bytes && !self.b.get(text..self.i)?.is_ascii() {
                return None;
            }
            let closing = self.b.get(self.i + 1..self.i + 1 + hashes)?;
            if closing.iter().all(|&c| c == b'#') {
                self.i += 1 + hashes;
                return self.literal_ends();
            }
        }
    }

    fn char_or_lifetime(&mut self) -> Option<()> {
        let c = self.at(1);
        let width = match c {
            b'\\' => {
                self.i += 1;
                self.escape(false)?;
                return self.closing_quote();
            }
            0..=0x7f => 1,
            0xc0..=0xdf => 2,
            0xe0..=0xef => 3,
            _ => 4,
        };
        if self.at(1 + width) == b'\'' {
            self.i += 1 + width;
            return self.closing_quote();
        }
        if !is_word(c) || c.is_ascii_digit() {
            return None;
        }
        self.i += 1;
        self.skip_while(is_word);
        let next = self.at(0);
        (next.is_ascii() && !matches!(next, b'\'' | b'"' | b'#')).then_some(())
    }

    fn closing_quote(&mut self) -> Option<()> {
        if self.at(0) != b'\'' {
            return None;
        }
        self.i += 1;
        self.literal_ends()
    }

    /// An identifier or keyword, or the literal it is the prefix of.
    fn word(&mut self) -> Option<()> {
        let from = self.i;
        self.skip_while(is_word);
        let next = self.at(0);
        match (self.b.get(from..self.i)?, next) {
            (_, 0x80..) | (b"c" | b"cr", b'"' | b'#') => None,
            (b"r", b'#') if self.at(1) != b'#' && self.at(1) != b'"' => {
                self.i += 1;
                let name = self.i;
                self.skip_while(is_word);
                let name = self.b.get(name..self.i)?;
                let first = *name.first()?;
                let refused = matches!(name, b"_" | b"super" | b"self" | b"Self" | b"crate");
                (!first.is_ascii_digit() && !refused && self.at(0).is_ascii()).then_some(())
            }
            (b"r", b'"' | b'#') => self.raw(false),
            (b"br", b'"' | b'#') => self.raw(true),
            (b"b", b'"') => self.quoted(1, true),
            (b"b", b'\'') => {
                self.i += 1;
                match self.at(0) {
                    b'\\' => self.escape(true)?,
                    c if c.is_ascii() => self.i += 1,
                    _ => return None,
                }
                self.closing_quote()
            }
            _ => Some(()),
        }
    }

    fn number(&mut self) -> Option<()> {
        let digits: fn(u8) -> bool = match (self.at(0), self.at(1)) {
            (b'0', b'x') => |c| c.is_ascii_hexdigit(),
            (b'0', b'o') => |c| matches!(c, b'0'..=b'7'),
            (b'0', b'b') => |c| matches!(c, b'0' | b'1'),
            _ => return self.decimal(),
        };
        if !digits(self.at(2)) {
            return None;
        }
        self.i += 2;
        self.skip_while(|c| c == b'_' || digits(c));
        self.suffix()
    }

    fn decimal(&mut self) -> Option<()> {
        let digits = |c: u8| c == b'_' || c.is_ascii_digit();
        self.skip_while(digits);
        if self.at(0) == b'.' {
            match self.at(1) {
                0x80.. => return None,
                // `1..2`, `1.max(2)`: the number ends before the point.
                c if c == b'.' || c == b'_' || c.is_ascii_alphabetic() => return Some(()),
                _ => self.i += 1,
            }
            self.skip_while(digits);
        }
        if matches!(self.at(0), b'e' | b'E') {
            let sign = usize::from(matches!(self.at(1), b'+' | b'-'));
            if !self.at(1 + sign).is_ascii_digit() {
                return None;
            }
            self.i += 1 + sign;
            self.skip_while(digits);
        }
        self.suffix()
    }

    /// `u8`, `_f32` and the like: a word that does not begin with a digit the number could not take.
    fn suffix(&mut self) -> Option<()> {
        if self.at(0).is_ascii_digit() {
            return None;
        }
        self.skip_while(is_word);
        self.at(0).is_ascii().then_some(())
    }
}

fn is_punct(c: u8) -> bool {
    b"~!@#$%^&*-=+|;:,<.>/?".contains(&c)
}

#[cfg(test)]
#[path = "plain_lex_tests.rs"]
mod tests;
