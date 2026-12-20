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
    assert!(verify_dockerfile(&format!("FROM debian:12@sha256:{SHA}\nUSER app\\")).passed);
    assert!(verify_dockerfile(&format!("FROM debian:12@sha256:{SHA}\n# é\nUSER café\n")).passed);
}

#[test]
fn rejects_missing_or_unpinned_from_self_alias_and_var_from() {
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
        "FROM debian AS debian\nUSER 1000\n",
        "FROM $BASE\nUSER 1000\n",
        "FROM @sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\nUSER 1000\n",
        "FROM debian:12@sha256:deadbeef\nUSER 1000\n",
        "FROM debian:12@sha256:0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF\nUSER 1000\n",
        "FROM debian:12@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg\nUSER 1000\n",
    ] {
        let r = verify_dockerfile(df);
        assert!(!r.passed && r.violations.iter().any(|v| v.contains("unpinned FROM")), "{df}: {r:?}");
    }
}

#[test]
fn rejects_root_numeric_zero_quoted_var_and_continuation_hidden_users() {
    for df in [
        format!("FROM debian:12@sha256:{SHA}\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER ROOT:root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0:1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 00\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0000:0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER :1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER $UID\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"root\"\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"0\"0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"ro\"ot\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER `id`\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\\n# hidden\n0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\\n\nroot\n"),
        format!("FROM debian:12@sha256:{SHA} AS s1\nUSER 1000\nFROM s1\n"),
    ] {
        let r = verify_dockerfile(&df);
        assert_eq!(
            r.violations,
            vec!["final stage missing non-root USER"],
            "{df}"
        );
    }
}

#[test]
fn fails_closed_on_escape_directive_heredocs_and_onbuild() {
    for (df, needle) in [
        (
            format!("# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            "escape=",
        ),
        (
            format!("\n# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            "escape=",
        ),
        (
            format!("# comment\n# ESCAPE = \\\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            "escape=",
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nRUN <<EOF\nUSER 1000\nEOF\nUSER 1000\n"),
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
    ] {
        let r = verify_dockerfile(&df);
        assert!(
            !r.passed && r.violations.iter().any(|v| v.contains(needle)),
            "{df}: {r:?}"
        );
    }
}
