use super::*;
use std::path::Path;

fn lexes(text: &str) -> bool {
    let lexed = text.parse::<proc_macro2::TokenStream>().is_ok();
    // The parser keeps every text it has seen for its spans.
    proc_macro2::extra::invalidate_current_thread_spans();
    lexed
}

/// Pieces of every form the scanner knows, broken ones, and ones it leaves to the parser.
const PIECES: &[&str] = &[
    "a",
    "_",
    "r",
    "b",
    "c",
    "br",
    "cr",
    "r#",
    "r##",
    "br#",
    "cr#",
    "r#type",
    "r#self",
    "r#_",
    "r#1",
    "'",
    "'a",
    "'a'",
    "'''",
    "''",
    "'\\''",
    "'\\n'",
    "'\\x7f'",
    "'\\x80'",
    "'\\u{e9}'",
    "'\\u{d800}'",
    "'\\u{}'",
    "'\\u{1_0}'",
    "'\u{e9}'",
    "'\u{e9}",
    "'\u{1f600}'",
    "'ab'",
    "'1",
    "'\\q'",
    "b'a'",
    "b'\\xff'",
    "b'\u{e9}'",
    "b'\\u{61}'",
    "b'",
    "b'''",
    "\"",
    "\"s\"",
    "\"\\\"\"",
    "\"\\",
    "\"\\\n  x\"",
    "\"\\x41\"",
    "\"\\xff\"",
    "\"\\u{10ffff}\"",
    "\"\\u{110000}\"",
    "\"\\u{0000041}\"",
    "\"\u{e9}\"",
    "\"\\q\"",
    "b\"s\"",
    "b\"\\xff\"",
    "b\"\u{e9}\"",
    "c\"s\"",
    "c\"\\0\"",
    "r\"\\\"",
    "r#\"a\"b\"#",
    "r##\"\"#\"##",
    "br\"\u{e9}\"",
    "br#\"x\"#",
    "#",
    "##",
    "\"#",
    "0",
    "1",
    "9",
    "1_",
    "0x",
    "0x_1",
    "0xe",
    "0xfg",
    "0b",
    "0b2",
    "0b12",
    "0b1",
    "0o8",
    "0o17",
    "0o",
    "1.",
    "1.0",
    "1.0.0",
    "1..2",
    "1.a",
    "1._",
    "1._0",
    "1.\u{e9}",
    "1e",
    "1e5",
    "1E+5",
    "1e-",
    "1e_5",
    "1.5e5_",
    "1.e5",
    "1u8",
    "1.0f32",
    "1_f32",
    "1a2",
    "2e3f64",
    ".",
    "..",
    "e5",
    "/",
    "//",
    "// x",
    "///",
    "//!",
    "/*",
    "*/",
    "/**/",
    "/***/",
    "/** x */",
    "/*! x */",
    "/*/",
    "/* /* */ */",
    "/* /* */",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "()",
    "(]",
    "(/*ERROR*/)",
    "\n",
    " ",
    "\t",
    "\u{b}",
    "\0",
    "\u{a0}",
    "\u{200e}",
    "\u{feff}",
    "\u{e9}",
    "`",
    "\\",
    "$",
    "=>",
    "::",
    "&",
    "-",
    "~",
    "?",
    "\r",
    "\r\n",
    "",
];

#[test]
fn surely_lexes_is_never_wrong_on_pieces_put_together() {
    let mut sure = 0;
    let mut check = |text: &str| {
        if surely_lexes(text) {
            sure += 1;
            assert!(lexes(text), "{text:?}");
        }
    };
    for (i, a) in PIECES.iter().enumerate() {
        check(a);
        for (j, b) in PIECES.iter().enumerate() {
            for join in ["", " ", "\n"] {
                check(&format!("{a}{join}{b}"));
            }
            for c in PIECES.iter().skip((i + j) % 13).step_by(13) {
                check(&format!("{a}{b}{c}"));
            }
        }
    }
    assert!(sure > 50_000, "{sure}");
}

/// Real sources: nearly all of them take the quick answer, and every cut or patched one is judged no better than
/// the parser judges it.
#[test]
fn surely_lexes_is_never_wrong_on_real_sources() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let (mut files, mut errors) = (Vec::new(), Vec::new());
    super::super::vacuous_macros_gate::collect_src_rs(&src, true, &mut files, &mut errors);
    assert_eq!(errors, Vec::<String>::new());
    files.sort();
    assert!(files.len() > 200);
    let (mut sure, mut patched_n) = (0, 0);
    for (n, file) in files.iter().enumerate() {
        let text = std::fs::read_to_string(file).expect("a source file");
        if surely_lexes(&text) {
            sure += 1;
            assert!(lexes(&text), "{}", file.display());
        }
        for k in 0..3 {
            let mut at = (n * 7919 + k * 104_729) % text.len().max(1);
            while !text.is_char_boundary(at) {
                at -= 1;
            }
            let piece = PIECES[(n * 31 + k * 57) % PIECES.len()];
            let patched = format!("{}{piece}{}", &text[..at], &text[at..]);
            for changed in [&patched, &text[at..]] {
                if surely_lexes(changed) {
                    patched_n += 1;
                    assert!(lexes(changed), "{} at {at} {piece:?}", file.display());
                }
            }
        }
    }
    assert!(sure * 10 > files.len() * 9, "{sure} of {}", files.len());
    assert!(patched_n > 100, "{patched_n}");
}

#[test]
fn surely_lexes_knows_the_common_forms() {
    for text in [
        "fn f<'a>(x: &'a str) -> char { '\\u{e9}' }",
        "let x = 1.0e-5_f32 + 0xff_u8 as f32 + 1.max(2) + t.0.1; for i in 0..=9 {}",
        "/// doc \u{e9}\n/* a /* b */ c */ #[x = r#\"a \"q\" b\"#] mod m;",
        "b\"\\xff\" b'\\'' br##\"\"# \"## r#type \"a \\\n   b \\\" \\x7f\"",
        "",
    ] {
        assert!(surely_lexes(text), "{text}");
    }
}
