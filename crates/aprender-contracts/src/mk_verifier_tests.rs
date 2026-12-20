use super::*;

#[test]
fn valid_strict_subset_makefile_passes() {
    let mk = "\u{FEFF}# Tier 1 Makefile\n\
.SHELLFLAGS := -eu -o pipefail\n\
.PHONY: all build test clean lint check install fmt help\n\
all: build test\n\
\techo building\n\
build:\n\
\tcargo build --release\n\
test:\n\
\tcargo test --lib\n\
clean:\n\
\ttrue\n\
lint:\n\
\tpv lint contracts\n\
check:\n\
\tpmat comply check\n\
install:\n\
\ttrue\n\
fmt:\n\
\trustfmt --check src/lib.rs\n\
help:\n\
\techo help\n";
    let r = verify_makefile(mk);
    assert!(r.passed, "expected pass, got {:?}", r.violations);
    assert!(r.violations.is_empty());

    // CRLF line endings accepted
    let crlf = ".SHELLFLAGS := -eu -o pipefail\r\n.PHONY: test\r\ntest:\r\n\tcargo test\r\n";
    assert!(verify_makefile(crlf).passed);

    // Non-standard target does not require .PHONY
    let custom = ".SHELLFLAGS := -eu -o pipefail\ncustom_target: src/lib.rs\n\techo ok\n";
    assert!(verify_makefile(custom).passed);
}

#[test]
fn rejects_all_disallowed_forms_and_bypasses() {
    let cases: &[(&str, &str)] = &[
        // 1. Backslash-newline continuation rejected outright
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo a \\\n\tsh\n",
            "line continuation",
        ),
        // 2. Extra flags in .SHELLFLAGS (e.g. -c ./payload.sh) rejected
        (
            ".SHELLFLAGS := -eu -o pipefail -c ./payload.sh\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        // 3. .PHONY must NOT open a recipe block
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\n\techo stealth\ntest:\n\techo ok\n",
            "recipe line before any target rule",
        ),
        // 4. Recipe before any target rule
        (
            ".SHELLFLAGS := -eu -o pipefail\n\techo early\n.PHONY: test\ntest:\n\techo ok\n",
            "recipe line before any target rule",
        ),
        // 5. Colon-form Make directives rejected
        (
            ".SHELLFLAGS := -eu -o pipefail\ninclude: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n-include: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nsinclude: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nload: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nexport: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\noverride: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nprivate: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nvpath: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\ndefine: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nifeq: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\nifdef: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        // 6. Compiler/shell commands not in allowlist (cc, rustc, sh, curl, rm)
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcc main.c\n",
            "not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\trustc main.rs\n",
            "not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tsh evil.sh\n",
            "not in Tier 1 allowlist",
        ),
        // 7. Dangerous cargo/linker flags (-C, -B, --config, --rustc) and metachars
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo build -C linker=sh\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo build -B /tmp\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo build --config bad\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo build --rustc evil\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo a; rm -rf /\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo $(shell id)\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo foo=bar\n",
            "disallowed recipe argument",
        ),
        // 8. Malformed recipe prefixes (@, -, +, #, leading space after tab)
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t@echo ok\n",
            "malformed Tier 1 recipe",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t# comment\n",
            "malformed Tier 1 recipe",
        ),
        // 9. Space-indented lines (including colons), SHELL override, inline ;, double-colon, assignments
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n  http://evil\n",
            "space-indented",
        ),
        (
            "SHELL := /bin/sh\n.SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest: ; echo hi\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:: dep\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY:\ntest:\n\techo ok\n",
            "invalid .PHONY",
        ),
        // 10. Missing targets, missing .SHELLFLAGS, missing .PHONY for standard target
        (".SHELLFLAGS := -eu -o pipefail\n", "zero targets"),
        (".PHONY: test\ntest:\n\techo ok\n", "missing exact"),
        (
            ".SHELLFLAGS := -eu -o pipefail\ntest:\n\techo ok\n",
            "missing from `.PHONY`",
        ),
        // 11. Forbidden characters (lone CR, NBSP, U+200B, NUL)
        (
            ".SHELLFLAGS := -eu -o pipefail\r.PHONY: test\ntest:\n\techo ok\n",
            "non-ASCII whitespace or control",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo\u{00A0}ok\n",
            "non-ASCII whitespace or control",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo\u{200B}ok\n",
            "non-ASCII whitespace or control",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo\0ok\n",
            "non-ASCII whitespace or control",
        ),
        // 12. Comment-continuation forms (tab-comment and # comment ending in \)
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t# x\\\n\trm -rf /\n",
            "line continuation",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n# x\\\n\trm -rf /\n.PHONY: test\ntest:\n\techo ok\n",
            "line continuation",
        ),
        // 13. Command exactness (prefix-match mutants)
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo-evil x\n",
            "not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techox hi\n",
            "not in Tier 1 allowlist",
        ),
        // 14. Cargo/pv/pmat subcommand allowlist & out-of-repo / unknown-flag args
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo run\n",
            "`cargo` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo install --path ../../x\n",
            "`cargo` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo xtask\n",
            "`cargo` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo\n",
            "`cargo` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo +nightly build\n",
            "`cargo` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo BUILD\n",
            "`cargo` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo --release build\n",
            "`cargo` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tpv exec\n",
            "`pv` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tpv\n",
            "`pv` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tpmat mutate\n",
            "`pmat` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tpmat\n",
            "`pmat` subcommand not in Tier 1 allowlist",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --manifest-path /tmp/evil/Cargo.toml\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --manifest-pat /tmp/x\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --manifest-path=/x\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --path=../x\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --config=x\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --target-dir out\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --lockfile-path lock\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --out-dir out\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test -- ../x\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\trustfmt --config x\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test --manifest-path ../../x/Cargo.toml\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo build --path /tmp/x\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test /etc/passwd\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test ../evil\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tcargo test -Zscript\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\trustfmt --config-path /tmp/evil\n",
            "disallowed recipe argument",
        ),
        // 15. endef directive + remaining adv rejection-only vectors
        (
            ".SHELLFLAGS := -eu -o pipefail\nendef: foo\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t-echo ok\n",
            "malformed Tier 1 recipe",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\t+echo ok\n",
            "malformed Tier 1 recipe",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo $(call f,1)\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo $(eval x)\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo $(value x)\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\techo `id`\n",
            "disallowed recipe argument",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest: | build\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.ONESHELL:\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.RECIPEPREFIX := >\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS ?= -eu -o pipefail\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS += -eu -o pipefail\n.PHONY: test\ntest:\n\techo ok\n",
            "unsupported Makefile line",
        ),
        (
            ".SHELLFLAGS := -eu -o pipefail\n.PHONY: test\ntest:\n\tFOO=bar cargo test\n",
            "not in Tier 1 allowlist",
        ),
    ];
    for (mk, needle) in cases {
        let r = verify_makefile(mk);
        assert!(!r.passed, "expected failure for:\n{mk}");
        assert!(
            r.violations.iter().any(|v| v.contains(needle)),
            "expected `{needle}` in {:?} for:\n{mk}",
            r.violations
        );
    }
}
