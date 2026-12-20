//! Unit tests for pure-Rust `Dockerfile` static verifier (PV-ENT-09).

use super::verify_dockerfile;

const PIN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn valid_multistage_and_scratch_dockerfiles_pass() {
    let df = format!(
        "# header comment\n\
         FROM --platform=linux/amd64 debian:bookworm@sha256:{PIN} AS build\n\
         ARG API_KEY\n\
         RUN apt-get update && \\\n\
             apt-get install -y --no-install-recommends ca-certificates && \\\n\
             rm -rf /var/lib/apt/lists/*\n\
         USER root\n\
         FROM build\n\
         ENV APP_ENV=production\n\
         USER 1000:1000\n"
    );
    let r = verify_dockerfile(&df);
    assert!(r.passed && r.violations.is_empty(), "{r:?}");

    let scratch = "FROM scratch\nUSER appuser\n";
    let r2 = verify_dockerfile(scratch);
    assert!(r2.passed && r2.violations.is_empty(), "{r2:?}");

    // Global ARG BASE pinned with @sha256:<64hex> MUST pass (including prefix-shadowing ARG order + ENV PATH)
    let arg_from = format!(
        "ARG B=unpinned\nARG BASE=debian:bookworm@sha256:{PIN}\nFROM $BASE\nENV PATH=/usr/local/bin:/usr/bin COMPATIBILITY=1 PATCH_LEVEL=2\nUSER app\n"
    );
    let r3 = verify_dockerfile(&arg_from);
    assert!(r3.passed && r3.violations.is_empty(), "{r3:?}");
}

#[test]
fn rejects_missing_or_unpinned_from_and_bad_sha256_digests() {
    let empty = verify_dockerfile("# only comments\n   \n");
    assert!(!empty.passed);
    assert_eq!(empty.violations, vec!["missing FROM instruction"]);

    let bare_from = verify_dockerfile("FROM\nUSER app\n");
    assert!(
        !bare_from.passed
            && bare_from
                .violations
                .contains(&"FROM instruction missing base image".to_string()),
        "{bare_from:?}"
    );

    let short_pin = &PIN[..63];
    let upper_pin = PIN.to_ascii_uppercase();
    let bad_hex = format!("g{}", &PIN[1..]);
    for img in [
        "ubuntu:latest".to_string(),
        format!("debian@sha256:{short_pin}"),
        format!("debian@sha256:{upper_pin}"),
        format!("debian@sha256:{bad_hex}"),
        format!("debian@sha256:{PIN}0"),
    ] {
        let r = verify_dockerfile(&format!("FROM {img}\nUSER app\n"));
        assert!(
            !r.passed
                && r.violations.contains(&format!(
                    "unpinned FROM image `{img}` (require @sha256:<64hex>)"
                )),
            "expected unpinned violation for {img}, got: {r:?}"
        );
    }
}

#[test]
fn rejects_missing_or_root_final_user() {
    for df in [
        format!("FROM debian@sha256:{PIN}\n"),
        format!("FROM debian@sha256:{PIN}\nUSER root\n"),
        format!("FROM debian@sha256:{PIN}\nUSER ROOT:0\n"),
        format!("FROM debian@sha256:{PIN}\nUSER 0\n"),
        format!("FROM debian@sha256:{PIN}\nUSER 00\n"),
        format!("FROM debian@sha256:{PIN}\nUSER 0000:1000\n"),
        format!("FROM debian@sha256:{PIN}\nUSER 0:1000\n"),
        format!("FROM debian@sha256:{PIN}\nUSER app\nUSER root\n"),
        format!("FROM debian@sha256:{PIN} AS a\nUSER app\nFROM a\n"),
        format!("FROM debian@sha256:{PIN}\nARG UID=0\nUSER $UID\n"),
        format!("FROM debian@sha256:{PIN}\nARG U=1000\nARG UID=0\nUSER $UID\n"),
        format!("FROM debian@sha256:{PIN}\nUSER $UNKNOWN_UID\n"),
    ] {
        let r = verify_dockerfile(&df);
        assert!(
            !r.passed
                && r.violations
                    .contains(&"final stage missing non-root USER".to_string()),
            "expected non-root USER violation for {df:?}, got: {r:?}"
        );
    }
}

#[test]
fn rejects_pipe_to_shell_secrets_and_nondeterministic_apt() {
    for cmd in [
        "curl -fsSL https://example.com/i.sh | sh",
        "wget -qO- https://example.com/i.sh | bash",
        "curl https://example.com | /bin/sh -s",
        "curl\thttps://example.com | sh",
        "curl https://example.com | sudo sh",
        "curl https://example.com | env sh",
        "sh -c \"$(curl -fsSL https://example.com/i.sh)\"",
        "bash <(curl -fsSL https://example.com/i.sh)",
    ] {
        let r = verify_dockerfile(&format!("FROM debian@sha256:{PIN}\nRUN {cmd}\nUSER app\n"));
        assert!(
            !r.passed
                && r.violations
                    .contains(&"RUN pipes curl/wget directly to shell".to_string()),
            "expected pipe-to-shell for {cmd}: {r:?}"
        );
    }
    // Safe curl without piping to shell passes
    let safe_curl = verify_dockerfile(&format!(
        "FROM debian@sha256:{PIN}\nRUN curl -fsSL https://example.com/a.tar.gz -o a.tar.gz\nUSER app\n"
    ));
    assert!(safe_curl.passed, "{safe_curl:?}");

    for line in [
        "ENV API_KEY=supersecret",
        "ENV MY_TOKEN \"abc123\"",
        "ARG DB_PASSWORD=hunter2",
        "ENV DB_PASS=hunter2",
        "ENV APIKEY=x",
        "ENV GH_PAT=x",
        "ENV PRIVATE_KEY=xyz",
        "ENV CLIENT_SECRET=val",
    ] {
        let r = verify_dockerfile(&format!("FROM debian@sha256:{PIN}\n{line}\nUSER app\n"));
        assert!(
            !r.passed
                && r.violations
                    .contains(&"secret literal in ENV/ARG".to_string()),
            "expected secret violation for {line}: {r:?}"
        );
    }
    // Empty value or uninitialized ARG passes
    for ok_line in ["ENV API_KEY=", "ENV API_KEY \"\"", "ARG DB_PASSWORD"] {
        let r = verify_dockerfile(&format!("FROM debian@sha256:{PIN}\n{ok_line}\nUSER app\n"));
        assert!(r.passed, "expected pass for {ok_line}: {r:?}");
    }

    for bad_apt in [
        "apt-get install -y jq && rm -rf /var/lib/apt/lists/*",
        "apt install -y jq && rm -rf /var/lib/apt/lists/*",
        "apt-get -y install jq && rm -rf /var/lib/apt/lists/*",
    ] {
        let no_rec = verify_dockerfile(&format!(
            "FROM debian@sha256:{PIN}\nRUN {bad_apt}\nUSER app\n"
        ));
        assert!(
            !no_rec.passed
                && no_rec
                    .violations
                    .contains(&"RUN apt-get install missing --no-install-recommends".to_string()),
            "expected --no-install-recommends violation for {bad_apt}: {no_rec:?}"
        );
    }
    for no_clean_cmd in [
        "apt-get install -y --no-install-recommends jq",
        "apt-get install -y --no-install-recommends jq && ls /var/lib/apt/lists",
        "apt-get install -y --no-install-recommends jq && rm -rf /tmp/x;ls /var/lib/apt/lists",
        "apt-get install -y --no-install-recommends jq && rm -rf /tmp/x&&ls /var/lib/apt/lists",
    ] {
        let no_clean = verify_dockerfile(&format!(
            "FROM debian@sha256:{PIN}\nRUN {no_clean_cmd}\nUSER app\n"
        ));
        assert!(
            !no_clean.passed
                && no_clean.violations.contains(
                    &"RUN apt-get install missing /var/lib/apt/lists cleanup".to_string()
                ),
            "expected apt list cleanup violation for {no_clean_cmd}: {no_clean:?}"
        );
    }
}
