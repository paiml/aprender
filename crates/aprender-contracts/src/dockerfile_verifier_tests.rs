//! Unit tests for fail-closed Tier 1 `dockerfile_verifier` (PV-ENT-09a).

use super::*;

const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn valid_multistage_scratch_and_continuation_dockerfiles_pass() {
    let multi = format!(
        "# header comment\n\
         FROM --platform=linux/amd64 debian:12@sha256:{SHA} AS builder\n\
         RUN echo ok \\\n  && echo done\n\
         FROM builder\nUSER 1000:1000\n"
    );
    let r = verify_dockerfile(&multi);
    assert!(r.passed && r.violations.is_empty(), "{r:?}");

    assert!(verify_dockerfile("FROM scratch\nUSER 65532\n").passed);
    assert!(verify_dockerfile("FROM scratch\nUSER 1:65534\n").passed);
    assert!(verify_dockerfile(&format!("FROM debian:12@sha256:{SHA}\nUSER 1000\\")).passed);
}

#[test]
fn rejects_missing_or_unpinned_from_self_alias_and_forbidden_chars() {
    let empty = verify_dockerfile("# only comments\n\n");
    assert_eq!(empty.violations, vec!["missing FROM instruction"]);

    let bare = verify_dockerfile("FROM\nUSER 1000\n");
    assert!(bare
        .violations
        .iter()
        .any(|v| v.contains("missing base image")));

    for df in [
        "FROM ubuntu:24.04\nUSER 1000\n",
        "FROM ubuntu:latest\nUSER 1000\n",
        // Split-keyword continuation (Docker joins with NO separator) must still be caught!
        "FR\\\nOM debian:latest\nUSER 1000\n",
        "FROM debian AS debian\nUSER 1000\n",
        &format!("FROM $BASE@sha256:{SHA}\nUSER 1000\n"),
        &format!("FROM \"debian\"@sha256:{SHA}\nUSER 1000\n"),
        &format!("FROM 'debian'@sha256:{SHA}\nUSER 1000\n"),
        &format!("FROM deb\\ian@sha256:{SHA}\nUSER 1000\n"),
        &format!("FROM deb`ian@sha256:{SHA}\nUSER 1000\n"),
        &format!("FROM @sha256:{SHA}\nUSER 1000\n"),
        "FROM debian:12@sha256:deadbeef\nUSER 1000\n",
        "FROM debian:12@sha256:0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF\nUSER 1000\n",
        "FROM debian:12@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg\nUSER 1000\n",
    ] {
        let r = verify_dockerfile(df);
        assert!(
            !r.passed && r.violations.iter().any(|v| v.contains("unpinned FROM")),
            "{df}: {r:?}"
        );
    }
}

#[test]
fn rejects_root_named_signed_overflow_quoted_trailing_and_continuation_hidden_users() {
    for df in [
        format!("FROM debian:12@sha256:{SHA}\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER ROOT:root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER toor\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER app\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER app:root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000:0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000:root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000:1000:1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0:1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 00\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0001\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 01000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000:0001\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0000:0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER -0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER +0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER +1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 65535\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 4294967296\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 8589934592\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000 extra\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0 # x\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000 # x\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER :1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER $UID\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"1000\"\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER '1000'\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"0\"0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER `id`\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\\n# hidden\n0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\\n\nroot\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0\\\n\n0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000\\\n\nextra\n"),
        // Bare `\` line and split-keyword `US\\\nER 0` must NOT hide root USER!
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000\n\\\nUSER 0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nUS\\\nER 0\n"),
        format!("FROM debian:12@sha256:{SHA} AS s1\nUSER 1000\nFROM s1\n"),
    ] {
        let r = verify_dockerfile(&df);
        assert_eq!(
            r.violations,
            vec!["final stage missing numeric non-root USER (1..=65534)"],
            "{df}"
        );
    }
}

#[test]
fn fails_closed_on_bom_parser_directives_heredocs_and_onbuild() {
    for (df, needle) in [
        (
            format!("# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            "parser directive",
        ),
        (
            format!("\u{FEFF}# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            "parser directive",
        ),
        (
            format!(
                "# syntax=evil.example/fe@sha256:{SHA}\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"
            ),
            "parser directive",
        ),
        (
            format!("# check=skip=all\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            "parser directive",
        ),
        (
            format!("\n# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            "parser directive",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nRUN <<EOF\nUSER 1000\nEOF\nUSER 1000\n"),
            "heredoc",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nRUN echo hi \\\n  <<EOF\nUSER 1000\n"),
            "heredoc",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nLABEL a=\"<<EOF\"\nUSER 1000\n"),
            "heredoc",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nONBUILD RUN echo hi\nUSER 1000\n"),
            "ONBUILD",
        ),
        // Non-ASCII whitespace / control chars (NBSP, FF) anywhere in Dockerfile fail closed!
        (
            "FROM scratch\nUSER 1000\n\u{00A0}USER 0\n".to_string(),
            "non-ASCII whitespace or control character",
        ),
        (
            "FROM scratch\nUSER 1000\n\u{000C}USER 0\n".to_string(),
            "non-ASCII whitespace or control character",
        ),
        (
            "FROM scratch\nUSER 1000\n\u{00A0}FROM scratch\n".to_string(),
            "non-ASCII whitespace or control character",
        ),
        (
            "\u{00A0}# escape=`\nFROM scratch\nUSER 1000\n".to_string(),
            "non-ASCII whitespace or control character",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nRUN true\\\u{00A0}\nUSER 0\n"),
            "non-ASCII whitespace or control character",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nRUN true\\\u{000C}\nUSER 0\n"),
            "non-ASCII whitespace or control character",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nBOGUS_INSTR foo\nUSER 1000\n"),
            "unknown Dockerfile instruction",
        ),
    ] {
        let r = verify_dockerfile(&df);
        assert!(
            !r.passed && r.violations.iter().any(|v| v.contains(needle)),
            "{df}: {r:?}"
        );
    }
}
