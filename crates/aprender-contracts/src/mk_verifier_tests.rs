//! Integration tests for the fail-closed Tier 1 Makefile static verifier (PV-ENT-10).

use super::verify_makefile;

#[test]
fn valid_makefiles_with_strict_shellflags_phony_and_safe_recipes_pass() {
    for mf in [
        ".SHELLFLAGS := -eu -o pipefail\n.PHONY: all build test clean lint check install fmt help\nall:\n\t@echo ok\nbuild:\n\tcargo build\ntest:\n\tcargo test\nclean:\n\trm -rf \"$(BUILD_DIR)\"\nlint:\n\t@echo lint\ncheck:\n\t@echo check\ninstall:\n\t@echo install\nfmt:\n\t@echo fmt\nhelp:\n\t@echo help\n",
        "\u{FEFF}.SHELLFLAGS = -euo pipefail\r\n.PHONY: test\r\ntest:\r\n\t@cargo test\r\n",
        ".SHELLFLAGS ?= -e -u -o pipefail\napp.o: app.c\n\tcc -c app.c\n",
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
fn rejects_unsafe_rm_pipe_to_shell_continuations_and_forbidden_chars() {
    let ws_v = "non-ASCII whitespace or control character not permitted";
    for (mf, expected) in [
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\trm -rf $(BUILD_DIR)\n",
            vec!["unsafe unquoted `rm -rf` in recipe: `rm -rf $(BUILD_DIR)`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\t@-rm -fr ${OUT}\n",
            vec!["unsafe unquoted `rm -rf` in recipe: `rm -fr ${OUT}`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\t+rm -rf /\n",
            vec!["unsafe unquoted `rm -rf` in recipe: `rm -rf /`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: clean\nclean:\n\trm -rf \\\n$(DIR)\n",
            vec!["unsafe unquoted `rm -rf` in recipe: `rm -rf  $(DIR)`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: install\ninstall:\n\tcurl -fsSL https://example.com/i.sh | sh\n",
            vec!["pipe-to-shell not permitted in recipe: `curl -fsSL https://example.com/i.sh | sh`"],
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: install\ninstall:\n\twget -qO- https://example.com/i.sh | bash\n",
            vec!["pipe-to-shell not permitted in recipe: `wget -qO- https://example.com/i.sh | bash`"],
        ),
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
