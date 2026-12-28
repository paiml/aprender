use super::*;

#[test]
fn iris_that_follow_their_scheme() {
    for good in [
        "urn:example-data:ab/cd-e",
        "urn:abc:x#f",
        "urn:abc:x?+r",
        "urn:abc:x?=q",
        "urn:abc:/a",
        "urn:ab-:é",
        "URN:uuid:12345678-1234-1234-1234-12345678901A",
        "uuid:12345678-1234-1234-1234-123456789012",
        "http://h",
        "HTTP://H/p?q/#f/?",
        "http://h:80/",
        "http://h:/p",
        "http://1.2.3.4/",
        "http://[::1]:8/",
        "http://h_x/a:b@c!$&'()*+,;=",
        "http://example.org/%41",
        "http://1.2.3.0/",
        "http://1.2.3.04a/",
        "file:///x",
        "file://host/y",
        "x:",
        "x://",
        "x://u@h/",
        "tag:example.org,2026:x",
        "mailto:a@b.org",
        "about:blank",
    ] {
        assert_eq!(iri(good), Ok(()), "{good}");
    }
}

#[test]
fn iris_that_break_a_rule() {
    for bad in [
        "urn:",
        "urn:x",
        "urn:a:x",
        "urn:-ab:x",
        "urn:urn:x",
        "urn:abc:",
        "urn:abc:x?q",
        "urn:abc:x?",
        "urn:uuid:123",
        "uuid:123",
        "http:",
        "http:x",
        "http:/x",
        "http://",
        "http:///p",
        "https:x",
        "ftp://",
        "http://u@h/",
        "http://-h/",
        "http://a.b-/",
        "http://999.1.1.1/",
        "http://h:8a/",
        "x://h:a/",
        "http://[::1/",
        "http://[zz]/",
        "http://h/a[1]",
        "http://h/#[",
        "http://h/%4",
        "http://h/%zz",
        "http://h/a#b#c",
        "mailto://h",
        "news:a",
        "nntp://h/a",
        "x://[::A]/",
        "x://-a/p",
        "x://a.b-/p",
        "http://exämple.org/",
        "http://a%41/",
        "http://xn--é/",
        "ftp://é/",
        "x://é_/p",
        "file://é/d",
        "ws://u@é:1/",
        "x://u@@h/",
        "x://u[@h/",
        "x://u]@h/",
        "x://a]b/",
        "urn:a_b:x",
        "http://1.2.3.04/",
        "x://01.2.3.4/",
        "x://1.2.3.256/",
        "file://h",
        "file://h?q",
        "file://#f",
        "file:/x",
        "file://h:80/a",
        "file://u@h/a",
        "file:x",
        "file://",
        "rel",
        "http://h/\u{e000}",
        "http://h/\u{2028}",
        "http://h/\u{ffff}",
        "http://h/\u{149}",
    ] {
        assert!(iri(bad).is_err(), "{bad}");
    }
}

#[test]
fn a_namespace_of_a_urn_has_at_most_32_characters() {
    assert_eq!(iri(&format!("urn:{}:x", "a".repeat(32))), Ok(()));
    assert!(iri(&format!("urn:{}:x", "a".repeat(33))).is_err());
}

/// Both ends of every range, and each single one.
#[test]
fn characters_that_no_iri_has() {
    for n in [
        0x20, 0x7F, 0x85, 0xA0, 0x149, 0x673, 0xF77, 0xF79, 0x17A3, 0x17A4, 0x2028, 0x206A, 0x206F,
        0x2329, 0x232A, 0xE000, 0xF8FF, 0xFDD0, 0xFDEF, 0xFFFE, 0xFFFF, 0x1FFFE, 0xE0000, 0xE0FFF,
        0xF0000, 0x10_FFFD,
    ] {
        let c = char::from_u32(n).expect("a character");
        assert!(iri(&format!("x:a{c}b")).is_err(), "U+{n:04X}");
    }
    for c in [
        '\u{148}',
        '\u{14A}',
        '\u{672}',
        '\u{674}',
        '\u{F900}',
        '\u{10000}',
    ] {
        assert_eq!(iri(&format!("x:a{c}b")), Ok(()), "{c:?}");
    }
}
