use std::path::Path;

#[derive(Default)]
struct Avx2AuditState {
    pending_avx2: bool,
    pending_fma: bool,
    in_avx2_only_fn: bool,
    brace_depth: i32,
}

impl Avx2AuditState {
    fn step_header(&mut self, trimmed: &str) {
        if trimmed.contains("target_feature") {
            self.pending_avx2 |= trimmed.contains("\"avx2\"");
            self.pending_fma |= trimmed.contains("\"fma\"");
            return;
        }
        if trimmed.contains("fn ") {
            self.in_avx2_only_fn = self.pending_avx2 && !self.pending_fma;
            self.brace_depth = 0;
            self.pending_avx2 = false;
            self.pending_fma = false;
            return;
        }
        if !trimmed.is_empty() && !trimmed.starts_with('#') {
            self.pending_avx2 = false;
            self.pending_fma = false;
        }
    }

    fn step_body(&mut self, code: &str) -> bool {
        let hit = code.contains(".mul_add(");
        let opens = code.chars().filter(|&c| c == '{').count() as i32;
        let closes = code.chars().filter(|&c| c == '}').count() as i32;
        let had_open = self.brace_depth > 0 || opens > 0;
        self.brace_depth += opens - closes;
        if had_open && self.brace_depth <= 0 {
            self.in_avx2_only_fn = false;
            self.brace_depth = 0;
        }
        hit
    }
}

/// Scans Rust source for `#[target_feature(enable = "avx2")]` functions
/// that lack `fma` in their `#[target_feature(...)]` attribute(s) yet call
/// `.mul_add(`. On x86-64 without `fma`, `f32::mul_add` lowers to a `libm`
/// `fmaf` call per scalar element instead of a single hardware FMA.
fn find_avx2_only_mul_add_violations(source: &str) -> Vec<usize> {
    let mut state = Avx2AuditState::default();
    let mut violations = Vec::new();
    for (idx, raw_line) in source.lines().enumerate() {
        let code = raw_line.split("//").next().unwrap_or("");
        if !state.in_avx2_only_fn {
            state.step_header(code.trim());
        }
        if state.in_avx2_only_fn && state.step_body(code) {
            violations.push(idx + 1);
        }
    }
    violations
}

fn collect_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let entries = std::fs::read_dir(dir).expect("read avx2 backend dir");
    for entry in entries {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn avx2_only_functions_never_call_mul_add_without_fma() {
    let avx2_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backends/avx2");
    let mut files = Vec::new();
    collect_rs_files(&avx2_dir, &mut files);
    assert!(
        !files.is_empty(),
        "anti-vacuity: expected at least one .rs file in {}",
        avx2_dir.display()
    );

    let mut all_violations = Vec::new();
    for file in files {
        let content = std::fs::read_to_string(&file).expect("read avx2 source file");
        for line in find_avx2_only_mul_add_violations(&content) {
            all_violations.push(format!("{}:{line}", file.display()));
        }
    }
    assert!(
        all_violations.is_empty(),
        "Found .mul_add( in avx2-only function(s) without target_feature \"fma\": {all_violations:#?}"
    );
}

#[test]
fn avx2_fma_audit_catches_bad_and_allows_fma_enabled() {
    let bad = r#"
#[target_feature(enable = "avx2")]
unsafe fn bad_kernel(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}
"#;
    assert_eq!(find_avx2_only_mul_add_violations(bad), vec![4]);

    let good = r#"
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn good_kernel(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}
"#;
    assert!(find_avx2_only_mul_add_violations(good).is_empty());
}
