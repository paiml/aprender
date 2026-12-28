use super::*;

const BASE: &str = "http://a/b/c/d;p?q";

/// RFC 3986 §5.4.1 and §5.4.2, every example.
#[test]
fn the_rfc_3986_reference_resolution_examples() {
    for (reference, want) in [
        ("g:h", "g:h"),
        ("g", "http://a/b/c/g"),
        ("./g", "http://a/b/c/g"),
        ("g/", "http://a/b/c/g/"),
        ("/g", "http://a/g"),
        ("//g", "http://g"),
        ("?y", "http://a/b/c/d;p?y"),
        ("g?y", "http://a/b/c/g?y"),
        ("#s", "http://a/b/c/d;p?q#s"),
        ("g#s", "http://a/b/c/g#s"),
        ("g?y#s", "http://a/b/c/g?y#s"),
        (";x", "http://a/b/c/;x"),
        ("g;x", "http://a/b/c/g;x"),
        ("g;x?y#s", "http://a/b/c/g;x?y#s"),
        ("", "http://a/b/c/d;p?q"),
        (".", "http://a/b/c/"),
        ("./", "http://a/b/c/"),
        ("..", "http://a/b/"),
        ("../", "http://a/b/"),
        ("../g", "http://a/b/g"),
        ("../..", "http://a/"),
        ("../../", "http://a/"),
        ("../../g", "http://a/g"),
        ("../../../g", "http://a/g"),
        ("../../../../g", "http://a/g"),
        ("/./g", "http://a/g"),
        ("/../g", "http://a/g"),
        ("g.", "http://a/b/c/g."),
        (".g", "http://a/b/c/.g"),
        ("g..", "http://a/b/c/g.."),
        ("..g", "http://a/b/c/..g"),
        ("./../g", "http://a/b/g"),
        ("./g/.", "http://a/b/c/g/"),
        ("g/./h", "http://a/b/c/g/h"),
        ("g/../h", "http://a/b/c/h"),
        ("g;x=1/./y", "http://a/b/c/g;x=1/y"),
        ("g;x=1/../y", "http://a/b/c/y"),
        ("g?y/./x", "http://a/b/c/g?y/./x"),
        ("g?y/../x", "http://a/b/c/g?y/../x"),
        ("g#s/./x", "http://a/b/c/g#s/./x"),
        ("g#s/../x", "http://a/b/c/g#s/../x"),
        ("http:g", "http:g"),
    ] {
        assert_eq!(resolve(Some(BASE), reference).as_deref(), Ok(want));
    }
}

#[test]
fn an_absolute_reference_loses_dot_segments_only_under_a_base() {
    for (reference, want) in [
        ("http://h/a/./b/../c?d/..#e/..", "http://h/a/c?d/..#e/.."),
        ("x:/../y", "x:/y"),
        ("x:../y", "x:../y"),
        ("HTTP://H/p", "HTTP://H/p"),
    ] {
        assert_eq!(resolve(Some(BASE), reference).as_deref(), Ok(want));
    }
    assert_eq!(
        resolve(None, "http://h/a/..").as_deref(),
        Ok("http://h/a/..")
    );
}

#[test]
fn bases_without_a_path_or_an_authority() {
    for (base, reference, want) in [
        ("http://a", "g", "http://a/g"),
        ("file:///d/f.ttl", "g", "file:///d/g"),
        ("file:///d/f.ttl", "", "file:///d/f.ttl"),
        ("file:///d/f.ttl", "#x", "file:///d/f.ttl#x"),
        ("urn:abc", "x", "urn:x"),
        ("urn:abc", "#y", "urn:abc#y"),
    ] {
        assert_eq!(resolve(Some(base), reference).as_deref(), Ok(want));
    }
}

#[test]
fn a_relative_reference_needs_an_absolute_base() {
    assert!(resolve(None, "x").expect_err("no base").contains("no base"));
    assert!(resolve(None, "").is_err());
    assert!(
        resolve(None, "a/b:c").is_err(),
        "`:` after `/` is no scheme"
    );
    assert!(
        resolve(None, "1a:c").is_err(),
        "a scheme starts with a letter"
    );
    let colon = resolve(Some(BASE), "1a:c").expect_err("no scheme, no path");
    assert!(colon.contains("first segment"), "{colon}");
    let relative = resolve(Some("x/y"), "z").expect_err("relative base");
    assert!(relative.contains("not absolute"));
    assert_eq!(resolve(None, "urn:a").as_deref(), Ok("urn:a"));
}

/// Apache Jena reads these as `tag:/b`, `urn:isbn:a/b`, `x:/` and `x:/b`: kept as written they were other nodes.
#[test]
fn a_dot_segment_in_a_rootless_path_is_refused() {
    for reference in [
        "tag:e,2000:a/../b",
        "urn:isbn:a/./b",
        "x:a/..",
        "x:../a/../b?q#f",
        "x:a/.",
    ] {
        for base in [None, Some(BASE)] {
            let error = resolve(base, reference).unwrap_err();
            assert!(error.contains("dot segment"), "{reference}: {error}");
        }
    }
    for reference in [
        "x:..",
        "x:./a",
        "urn:x:a/.b/..c/d..",
        "mailto:a?x/../y#z/./",
    ] {
        assert_eq!(resolve(Some(BASE), reference).as_deref(), Ok(reference));
    }
}

#[test]
fn the_file_scheme_is_in_small_letters() {
    assert!(resolve(None, "File:///a").is_err());
    assert_eq!(resolve(None, "HTTP://h/a").as_deref(), Ok("HTTP://h/a"));
}

/// Apache Jena reads `../c` against `x:a/b` as `x:c`, the RFC as `x:/c`.
#[test]
fn a_dot_segment_against_a_rootless_base_is_refused() {
    for (base, reference) in [
        ("x:a/b", "../c"),
        ("x:a/b", ".."),
        ("x:../a", "b"),
        ("tag:e,2000:a/b", "../c"),
    ] {
        let error = resolve(Some(base), reference).unwrap_err();
        assert!(error.contains("dot segment"), "{base} {reference}: {error}");
    }
    for (base, reference, want) in [
        ("x:a/b", "c", "x:a/c"),
        ("x:../a", "", "x:../a"),
        ("x:a/b", "/c/../d", "x:/d"),
    ] {
        assert_eq!(resolve(Some(base), reference).as_deref(), Ok(want));
    }
}
