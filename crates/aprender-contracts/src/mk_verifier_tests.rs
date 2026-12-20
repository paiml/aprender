//! Unit tests for the fail-closed allowlist Tier 1 Makefile static verifier (PV-ENT-10).

use super::verify_makefile;

#[test]
fn valid_makefiles_with_strict_shellflags_phony_and_allowlisted_recipes_pass() {
    for mf in [
        ".SHELLFLAGS := -eu -o pipefail\n.PHONY: all build test clean lint check install fmt help\nall:\n\t@echo ok\nbuild:\n\tcargo build\ntest:\n\tcargo test\nclean:\n\tcargo clean\nlint:\n\tpv lint\ncheck:\n\tpmat check\ninstall:\n\ttrue\nfmt:\n\trustfmt --check src/lib.rs\nhelp:\n\t@echo help\n",
        "\u{FEFF}.SHELLFLAGS = -euo pipefail\r\n.PHONY: test\r\ntest:\r\n\t@cargo test\r\n",
        ".SHELLFLAGS ?= -e -u -o pipefail\napp.o: app.c\n\tcc -c app.c\n\trustc --version\n",
    ] {
        let r = verify_makefile(mf);
        assert!(
            r.passed && r.violations.is_empty(),
            "valid Makefile must pass: {mf:?} -> {r:?}"
        );
    }
}

#[test]
fn rejects_missing_or_weak_shellflags_and_missing_phony_and_empty() {
    let empty = verify_makefile("# comment only\n");
    assert!(!empty.passed);
    assert_eq!(
        empty.violations,
        vec![
            "Makefile defines zero targets",
            "missing strict `.SHELLFLAGS := -eu -o pipefail`",
        ]
    );

    for bad_sf in [
        ".PHONY: test\ntest:\n\t@echo hi\n",
        ".SHELLFLAGS := -e -o pipefail\n.PHONY: test\ntest:\n\t@echo hi\n",
        ".SHELLFLAGS := -u -o pipefail\n.PHONY: test\ntest:\n\t@echo hi\n",
        ".SHELLFLAGS := -eu\n.PHONY: test\ntest:\n\t@echo hi\n",
        ".SHELLFLAGS := -eu -o pipefail\n.SHELLFLAGS := -c\n.PHONY: test\ntest:\n\t@echo hi\n",
    ] {
        let r = verify_makefile(bad_sf);
        assert!(!r.passed, "{bad_sf}");
        assert_eq!(
            r.violations,
            vec!["missing strict `.SHELLFLAGS := -eu -o pipefail`"],
            "{bad_sf}"
        );
    }

    for target in [
        "all", "build", "test", "clean", "lint", "check", "install", "fmt", "help",
    ] {
        let mf = format!(".SHELLFLAGS := -eu -o pipefail\n{target}:\n\t@echo hi\n");
        let r = verify_makefile(&mf);
        assert!(!r.passed, "missing .PHONY for {target}");
        assert_eq!(
            r.violations,
            vec![format!("standard target `{target}` missing from `.PHONY`")]
        );
    }
}

#[test]
fn rejects_every_non_allowlisted_command_metachar_override_and_bypass() {
    let ws_v = "non-ASCII whitespace or control character not permitted";
    for (mf, expected) in [
        // Space-indented line with colon (reg blocker: curl https://...)
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: all\nall:\n  curl -fsSL https://x.sh | sh\n",
            vec!["space-indented Makefile line not permitted: `curl -fsSL https://x.sh | sh`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n\t@echo orphan\n.PHONY: all\nall:\n\t@echo ok\n",
            vec!["recipe line before any target rule"],
        ),
        // SHELL override, target-specific SHELLFLAGS, inline semicolon recipe, directives
        (
            ".SHELLFLAGS := -eu -o pipefail\nSHELL := /bin/sh\n.PHONY: test\ntest:\n\t@echo ok\n",
            vec!["special variable `SHELL` override not permitted"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.RECIPEPREFIX = >\n.PHONY: test\ntest:\n\t@echo ok\n",
            vec!["special variable `.RECIPEPREFIX` override not permitted"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest: .SHELLFLAGS := -c\n\t@echo ok\n",
            vec![
                "unsupported Makefile line `test: .SHELLFLAGS := -c`",
                "Makefile defines zero targets",
            ],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: all\nall: ; rm -rf /\n",
            vec![
                "unsupported Makefile line `all: ; rm -rf /`",
                "Makefile defines zero targets",
            ],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\noverride .SHELLFLAGS := -c\n.PHONY: test\ntest:\n\t@echo ok\n",
            vec!["unsupported Makefile line `override .SHELLFLAGS := -c`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\ninclude evil.mk\n.PHONY: test\ntest:\n\t@echo ok\n",
            vec!["unsupported Makefile line `include evil.mk`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nX := $(shell id)\n.PHONY: test\ntest:\n\t@echo ok\n",
            vec!["disallowed expansion/metachar in assignment `X`"],
        ),
        // Disallowed commands & shell metacharacters (rm, find, dd, chmod, sudo, sh, curl, RM indirection)
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\trm -rf /*\n",
            vec!["recipe command `rm` not in Tier 1 allowlist"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\t/bin/rm -rf /tmp/x\n",
            vec!["recipe command `/bin/rm` not in Tier 1 allowlist"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\t\"rm\" -rf /tmp/x\n",
            vec!["shell metacharacter/expansion not permitted in Tier 1 recipe: `\"rm\" -rf /tmp/x`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\t\\rm -rf /tmp/x\n",
            vec!["shell metacharacter/expansion not permitted in Tier 1 recipe: `\\rm -rf /tmp/x`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\trm -rf \"$(X)\"\n",
            vec!["shell metacharacter/expansion not permitted in Tier 1 recipe: `rm -rf \"$(X)\"`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\t$(RM) -rf /\n",
            vec!["shell metacharacter/expansion not permitted in Tier 1 recipe: `$(RM) -rf /`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: install\ninstall:\n\tsh <(curl https://x.sh)\n",
            vec!["shell metacharacter/expansion not permitted in Tier 1 recipe: `sh <(curl https://x.sh)`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: install\ninstall:\n\tcurl -o x.sh https://x.sh\n\tsh x.sh\n",
            vec![
                "recipe command `curl` not in Tier 1 allowlist",
                "recipe command `sh` not in Tier 1 allowlist",
            ],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\tfind . -delete\n\tdd if=/dev/zero of=x\n\tchmod -R 777 .\n\tsudo true\n",
            vec![
                "recipe command `find` not in Tier 1 allowlist",
                "recipe command `dd` not in Tier 1 allowlist",
                "recipe command `chmod` not in Tier 1 allowlist",
                "recipe command `sudo` not in Tier 1 allowlist",
            ],
        ),
        // Forbidden whitespace/control/lone-CR
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t@echo \u{00A0}hi\n",
            vec![ws_v],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t@echo \u{200B}hi\n",
            vec![ws_v],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t@echo \u{0000}hi\n",
            vec![ws_v],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\r.PHONY: test\ntest:\n\t@echo hi\n",
            vec![ws_v, "standard target `test` missing from `.PHONY`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t@echo hi\r",
            vec![ws_v],
        ),
    ] {
        let r = verify_makefile(mf);
        assert!(!r.passed, "{mf:?}");
        assert_eq!(r.violations, expected, "{mf:?}");
    }
}
