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
        (r"(?:^|/)b{1}$", "a/b"),
        (r"((^)|/)b?(a){1}$", "a"),
        (r"^[^/^]+[$^]{2}$", "a$^"),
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
        "^(?:^|b){2}$",
        "^(?:^|b){2,}$",
        "(?:^a?){2}$",
        "(?:b|(a|(^)))+$",
        "(^a)?b",
        "((^a)b)*",
        "^*a",
        "^{2}a",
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
