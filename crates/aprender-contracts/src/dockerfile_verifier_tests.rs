//! Unit tests for `dockerfile_verifier` (PV-ENT-09a).

use super::*;

const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn valid_multistage_scratch_and_arg_expanded_dockerfiles_pass() {
    let multi = format!(
        "# header\nARG B=alpine\nARG BASE=debian:12@sha256:{SHA}\n\
         FROM --platform=linux/amd64 $BASE AS builder\n\
         RUN echo ok \\\n  && echo done\n\
         FROM builder\nUSER 1000:1000\n"
    );
    let r = verify_dockerfile(&multi);
    assert!(r.passed && r.violations.is_empty(), "{r:?}");

    let braced =
        format!("ARG IMG=debian:12\nARG DIG={SHA}\nFROM ${{IMG}}@sha256:${{DIG}}\nUSER app\n");
    assert!(verify_dockerfile(&braced).passed);

    let scratch = "FROM scratch\nUSER 65532\n";
    assert!(verify_dockerfile(scratch).passed);

    let trailing_bs = format!("FROM debian:12@sha256:{SHA}\nUSER app\\");
    assert!(verify_dockerfile(&trailing_bs).passed);

    let utf8_user = format!("FROM debian:12@sha256:{SHA}\n# comment é\nUSER café\n");
    assert!(verify_dockerfile(&utf8_user).passed);
}

#[test]
fn rejects_missing_or_unpinned_from_and_bad_sha256_digests() {
    let empty = verify_dockerfile("# only comments\n\n");
    assert!(!empty.passed);
    assert_eq!(empty.violations, vec!["missing FROM instruction"]);

    let bare_from = verify_dockerfile("FROM\nUSER 1000\n");
    assert!(!bare_from.passed);
    assert!(bare_from
        .violations
        .iter()
        .any(|v| v.contains("missing base image")));

    let cases = [
        "FROM ubuntu:24.04\nUSER 1000\n",
        "FROM ubuntu:latest\nUSER 1000\n",
        // Self-aliased unpinned stage must NOT bypass pinning!
        "FROM debian AS debian\nUSER 1000\n",
        "FROM @sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\nUSER 1000\n",
        "FROM debian:12@sha256:deadbeef\nUSER 1000\n",
        "FROM debian:12@sha256:0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF\nUSER 1000\n",
        "FROM debian:12@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg\nUSER 1000\n",
        "ARG IMG=debian:12\nFROM ${IMG\nUSER 1000\n",
    ];
    for df in cases {
        let r = verify_dockerfile(df);
        assert!(!r.passed, "must reject: {df}");
        assert!(
            r.violations.iter().any(|v| v.contains("unpinned FROM")),
            "{r:?}"
        );
    }
}

#[test]
fn rejects_missing_root_numeric_zero_and_prefix_shadowed_arg_users() {
    let cases = [
        format!("FROM debian:12@sha256:{SHA}\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER ROOT:root\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"root\"\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 'root'\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"0\"\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER '00'\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"0\":1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"0\"0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \"ro\"ot\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\root\n"),
        // Comment or blank line inside `\` continuation must NOT hide root USER!
        format!("FROM debian:12@sha256:{SHA}\nUSER \\\n# hidden comment\n0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER \\\n\nroot\n"),
        // `# escape=` ` directive continuation must NOT hide root USER, and is ignored after a plain comment!
        format!("# escape=`\nFROM debian:12@sha256:{SHA}\nUSER `\n0\n"),
        format!("# plain comment\n# escape=`\nFROM debian:12@sha256:{SHA}\nUSER 1000\nRUN echo ok `\nUSER 0\n"),
        // ENV overriding ARG AND ENV-before-ARG precedence (later ARG must NOT override ENV)!
        format!("FROM debian:12@sha256:{SHA}\nARG U=1000\nENV U=0\nUSER $U\n"),
        format!("FROM debian:12@sha256:{SHA}\nARG U=1000\nENV U 0\nUSER $U\n"),
        format!("FROM debian:12@sha256:{SHA}\nENV U=0\nARG U=1000\nUSER $U\n"),
        // RUN heredoc body must NOT forge a non-root USER, and `<<` in LABEL must NOT swallow USER 0!
        format!("FROM debian:12@sha256:{SHA}\nRUN <<EOF\nUSER 1000\nEOF\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nRUN <<-EOF\necho hi\nEOF\nUSER 0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 1000\nLABEL note=\"<<EOF\"\nUSER 0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0:1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 00\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER 0000:0\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER :1000\n"),
        format!("FROM debian:12@sha256:{SHA}\nUSER $UNSET_USER\n"),
        // Global ARG before FROM must NOT leak into stage USER without re-declaring ARG in stage!
        format!("ARG U=1000\nFROM debian:12@sha256:{SHA}\nUSER $U\n"),
        // Earlier-stage ARG must NOT leak into a later stage!
        format!("FROM debian:12@sha256:{SHA} AS s1\nARG U=1000\nFROM s1\nUSER $U\n"),
        // Prefix-shadowing regression cases: $U must NOT substitute inside $UID, $UID must NOT substitute inside $UIDX.
        format!("FROM debian:12@sha256:{SHA}\nARG U=1000\nUSER $UID\n"),
        format!("FROM debian:12@sha256:{SHA}\nARG UID=0\nUSER $UIDX\n"),
        format!("FROM debian:12@sha256:{SHA}\nARG U=1000\nARG UID=0\nUSER $UID\n"),
        format!("FROM debian:12@sha256:{SHA}\nARG U=1000\nUSER ${{UID}}\n"),
        // USER in stage 1 does NOT carry over to stage 2.
        format!("FROM debian:12@sha256:{SHA} AS s1\nUSER 1000\nFROM s1\n"),
    ];
    for df in cases {
        let r = verify_dockerfile(&df);
        assert!(!r.passed, "must reject: {df}");
        assert_eq!(
            r.violations,
            vec!["final stage missing non-root USER"],
            "{df}"
        );
    }

    // In-stage ARG and explicit global-ARG re-declaration pass.
    let ok_stage = format!("FROM debian:12@sha256:{SHA}\nARG U=\"1000\"\nUSER $U\n");
    assert!(verify_dockerfile(&ok_stage).passed);
    let ok_redecl = format!("ARG U=1000\nFROM debian:12@sha256:{SHA}\nARG U\nUSER $U\n");
    assert!(verify_dockerfile(&ok_redecl).passed);
}
