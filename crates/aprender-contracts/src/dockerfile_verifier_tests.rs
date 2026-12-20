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

    // Every standard allowlisted Dockerfile instruction passes in a valid pinned non-root file.
    let all_instrs = format!(
        "FROM debian:12@sha256:{SHA}\n\
         MAINTAINER team@example.com\n\
         ARG MODE=prod\n\
         ENV APP_ENV=prod\n\
         WORKDIR /app\n\
         COPY bin /app/bin\n\
         ADD data.tar /app/\n\
         RUN echo ok\n\
         EXPOSE 8080\n\
         VOLUME /data\n\
         LABEL org.opencontainers.image.title=demo\n\
         HEALTHCHECK NONE\n\
         SHELL [\"/bin/sh\", \"-c\"]\n\
         STOPSIGNAL SIGTERM\n\
         ENTRYPOINT [\"/app/bin\"]\n\
         CMD [\"--serve\"]\n\
         USER 1000\n"
    );
    let r_all = verify_dockerfile(&all_instrs);
    assert!(r_all.passed && r_all.violations.is_empty(), "{r_all:?}");
}

#[test]
fn rejects_missing_or_unpinned_from_self_alias_and_forbidden_chars() {
    let empty = verify_dockerfile("# only comments\n\n");
    assert_eq!(empty.violations, vec!["missing FROM instruction"]);

    let bare = verify_dockerfile("FROM\nUSER 1000\n");
    assert_eq!(bare.violations, vec!["FROM instruction missing base image"]);

    for df in [
        "FROM ubuntu:24.04\nUSER 1000\n",
        "FROM ubuntu:latest\nUSER 1000\n",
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
            !r.passed && r.violations.len() == 1 && r.violations[0].contains("unpinned FROM"),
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
    let dir_v = "parser directive (# escape=/syntax=/check=) not permitted";
    let hdoc_v = "heredoc syntax (<<) not permitted";
    let ws_v = "non-ASCII whitespace or control character not permitted";
    for (df, expected) in [
        (
            format!("# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            vec![dir_v],
        ),
        (
            format!("\u{FEFF}# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            vec![dir_v],
        ),
        (
            format!(
                "# syntax=evil.example/fe@sha256:{SHA}\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"
            ),
            vec![dir_v],
        ),
        (
            format!("# check=skip=all\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            vec![dir_v],
        ),
        (
            format!("\n# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\n"),
            vec![dir_v],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nRUN <<EOF\nUSER 1000\nEOF\nUSER 1000\n"),
            vec![hdoc_v, "unknown Dockerfile instruction `EOF`"],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nRUN echo hi \\\n  <<EOF\nUSER 1000\n"),
            vec![hdoc_v],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nLABEL a=\"<<EOF\"\nUSER 1000\n"),
            vec![hdoc_v],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nONBUILD RUN echo hi\nUSER 1000\n"),
            vec!["ONBUILD instruction not permitted"],
        ),
        (
            "FROM scratch\nUSER 1000\n\u{00A0}USER 0\n".to_string(),
            vec![ws_v, "unknown Dockerfile instruction `\u{00A0}USER`"],
        ),
        (
            "FROM scratch\nUSER 1000\n\u{000C}USER 0\n".to_string(),
            vec![ws_v, "unknown Dockerfile instruction `\u{000C}USER`"],
        ),
        (
            "FROM scratch\nUSER 1000\n\u{00A0}FROM scratch\n".to_string(),
            vec![ws_v, "unknown Dockerfile instruction `\u{00A0}FROM`"],
        ),
        (
            "\u{00A0}# escape=`\nFROM scratch\nUSER 1000\n".to_string(),
            vec![ws_v, "unknown Dockerfile instruction `\u{00A0}#`"],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nRUN true\\\u{00A0}\nUSER 0\n"),
            vec![
                ws_v,
                "final stage missing numeric non-root USER (1..=65534)",
            ],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nRUN true\\\u{000C}\nUSER 0\n"),
            vec![
                ws_v,
                "final stage missing numeric non-root USER (1..=65534)",
            ],
        ),
        (
            "FROM scratch\n# comment\u{00A0}nbsp\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\n# comment\u{200B}zwsp\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\n# comment\u{200C}zwnj\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\n# comment\u{200D}zwj\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\n# comment\u{2060}wj\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\nRUN echo \u{FEFF}mid\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "# SYNTAX=docker/dockerfile:1\nFROM scratch\nUSER 1000\n".to_string(),
            vec!["parser directive (# escape=/syntax=/check=) not permitted"],
        ),
        (
            "# Escape=`\nFROM scratch\nUSER 1000\n".to_string(),
            vec!["parser directive (# escape=/syntax=/check=) not permitted"],
        ),
        (
            "# CHECK=skip=all\nFROM scratch\nUSER 1000\n".to_string(),
            vec!["parser directive (# escape=/syntax=/check=) not permitted"],
        ),
        (
            "# escape = \\\nFROM scratch\nUSER 1000\n".to_string(),
            vec!["parser directive (# escape=/syntax=/check=) not permitted"],
        ),
        (
            "#  escape=\\\nFROM scratch\nUSER 1000\n".to_string(),
            vec!["parser directive (# escape=/syntax=/check=) not permitted"],
        ),
        (
            "  # escape=\\\nFROM scratch\nUSER 1000\n".to_string(),
            vec!["parser directive (# escape=/syntax=/check=) not permitted"],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}0\nUSER 1000\n"),
            vec!["unpinned FROM image `debian:12@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0` (require literal @sha256:<64hex>)"],
        ),
        (
            "FROM scratch\nUSER 1000\rUSER 0\n".to_string(),
            vec![
                ws_v,
                "final stage missing numeric non-root USER (1..=65534)",
            ],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nRUN x\\\r \nUSER 0\n"),
            vec![
                ws_v,
                "final stage missing numeric non-root USER (1..=65534)",
            ],
        ),
        (
            "FROM scratch\nUSER 1000\r".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\nUSER 1\\\n   000\n".to_string(),
            vec!["final stage missing numeric non-root USER (1..=65534)"],
        ),
        (
            "FROM scratch\nRUN echo \u{0000}\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\nRUN echo \u{0007}\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            "FROM scratch\nRUN echo \u{007F}\nUSER 1000\n".to_string(),
            vec![ws_v],
        ),
        (
            format!("FROM debian:12@sha256:{SHA}\nBOGUS_INSTR foo\nUSER 1000\n"),
            vec!["unknown Dockerfile instruction `BOGUS_INSTR`"],
        ),
    ] {
        let r = verify_dockerfile(&df);
        assert!(!r.passed, "{df}");
        assert_eq!(r.violations, expected, "{df}");
    }

    // Valid CRLF + tab-indented USER + legal non-ASCII UTF-8 (é, ç, —) must pass.
    let crlf_utf8 = format!(
        "# café — façade\r\nFROM debian:12@sha256:{SHA}\r\nLABEL desc=\"café — façade\"\r\nENV NOTE=français\r\n\tUSER\t1000:1000\r\n"
    );
    let r_crlf = verify_dockerfile(&crlf_utf8);
    assert!(
        r_crlf.passed && r_crlf.violations.is_empty(),
        "valid CRLF+tab+UTF-8 Dockerfile must pass: {r_crlf:?}"
    );

    // Pin lowercase `as`, mixed-case `AS Base` -> `FROM base`, uppercase `FROM SCRATCH`, and dangling `AS` (no panic).
    for ok_df in [
        format!("FROM debian:12@sha256:{SHA} as base\nFROM base\nUSER 1000\n"),
        format!("FROM debian:12@sha256:{SHA} AS Base\nFROM base\nUSER 1000\n"),
        format!("FROM debian:12@sha256:{SHA} AS\nUSER 1000\n"),
        "FROM SCRATCH\nUSER 1000\n".to_string(),
        "from scratch\nuser 1000\n".to_string(),
        format!("FROM debian:12@sha256:{SHA}\nRUN echo ok\\ \n&& echo done\nUSER 1000\n"),
    ] {
        let r = verify_dockerfile(&ok_df);
        assert!(
            r.passed && r.violations.is_empty(),
            "must pass: {ok_df} -> {r:?}"
        );
    }
}
