use provable_contracts_macros::{contract, contract_env_key, ensures, invariant, requires};

#[requires(x > 0.0)]
fn sqrt_positive(x: f64) -> f64 {
    x.sqrt()
}

#[ensures(ret > 0)]
fn abs_val(x: i32) -> i32 {
    if x < 0 {
        -x
    } else {
        x
    }
}

#[requires(n > 0)]
#[ensures(ret >= n)]
fn factorial(n: u64) -> u64 {
    (1..=n).product()
}

#[test]
fn test_requires_passes() {
    assert!((sqrt_positive(4.0) - 2.0).abs() < f64::EPSILON);
}

#[test]
fn test_ensures_passes() {
    assert_eq!(abs_val(-5), 5);
    assert_eq!(abs_val(3), 3);
}

#[test]
fn test_stacked_contracts() {
    assert_eq!(factorial(5), 120);
    assert_eq!(factorial(1), 1);
}

#[test]
#[should_panic(expected = "Pre-condition violated")]
fn test_requires_catches_violation() {
    sqrt_positive(-1.0);
}

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_catches_violation() {
    #[ensures(ret > 0)]
    fn bad_abs(_x: i32) -> i32 {
        0
    }
    bad_abs(5);
}

// ====================================================================
// GH-702: Trait impl methods — verify macros work on trait methods
// ====================================================================

trait Validator {
    fn validate(&self, x: i32) -> bool;
    fn transform(&mut self, x: i32) -> i32;
}

struct RangeValidator {
    min: i32,
    max: i32,
    call_count: u32,
}

impl Validator for RangeValidator {
    #[requires(x >= 0)]
    fn validate(&self, x: i32) -> bool {
        x >= self.min && x <= self.max
    }

    #[ensures(ret >= 0)]
    fn transform(&mut self, x: i32) -> i32 {
        self.call_count += 1;
        x.clamp(self.min, self.max)
    }
}

#[test]
fn test_requires_on_trait_impl() {
    let v = RangeValidator {
        min: 0,
        max: 100,
        call_count: 0,
    };
    assert!(v.validate(50));
    assert!(!v.validate(200));
}

#[test]
fn test_ensures_on_trait_impl() {
    let mut v = RangeValidator {
        min: 0,
        max: 100,
        call_count: 0,
    };
    assert_eq!(v.transform(50), 50);
    assert_eq!(v.transform(-10), 0); // clamped to min
    assert_eq!(v.transform(200), 100); // clamped to max
    assert_eq!(v.call_count, 3);
}

#[test]
#[should_panic(expected = "Pre-condition violated")]
fn test_requires_on_trait_impl_catches_violation() {
    let v = RangeValidator {
        min: 0,
        max: 100,
        call_count: 0,
    };
    v.validate(-1); // violates requires(x >= 0)
}

// Invariant on trait impl method
trait Counter {
    fn increment(&mut self);
    fn count(&self) -> u32;
}

struct SafeCounter {
    value: u32,
}

impl Counter for SafeCounter {
    #[invariant(self.value < u32::MAX)]
    fn increment(&mut self) {
        self.value += 1;
    }

    fn count(&self) -> u32 {
        self.value
    }
}

#[test]
fn test_invariant_on_trait_impl() {
    let mut c = SafeCounter { value: 0 };
    c.increment();
    c.increment();
    assert_eq!(c.count(), 2);
}

/// `#[contract]` keeps the function it annotates. The method is inherent and a trait in scope has a default
/// method of the same name, so if the attribute dropped the function the call would silently resolve to the
/// trait's `0` instead of failing to compile (mutant `lib.rs:149` → empty expansion, #4588).
struct ContractProbe;

// Unused exactly when the attribute works. `allow`, not `expect`: under the mutant the trait IS used, an unmet
// `expect` would fail the build, and cargo-mutants would file the mutant as unviable instead of caught.
#[allow(dead_code)]
trait ContractFallback {
    fn value(&self) -> u32 {
        0
    }
}

impl ContractFallback for ContractProbe {}

impl ContractProbe {
    #[contract("macro-probe-v1", equation = "value")]
    fn value(&self) -> u32 {
        7
    }
}

#[test]
fn contract_keeps_the_annotated_function() {
    assert_eq!(ContractProbe.value(), 7);
}

/// `contract_env_key!` expands to the key string. Inside `vec![…]` an empty expansion still compiles (as an
/// empty vec), so the mutant is caught at run time (mutant `lib.rs:335` → empty expansion, #4588).
#[test]
fn contract_env_key_expands_to_the_key() {
    let keys: Vec<&str> = vec![contract_env_key!("rmsnorm-kernel-v1", "rmsnorm")];
    assert_eq!(keys, ["CONTRACT_RMSNORM_KERNEL_V1_RMSNORM"]);
}

// ====================================================================
// PV-AXM-06: #[ensures] & #[invariant] must NOT be bypassed by early `return` or `?`
// ====================================================================

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_catches_early_return_violation() {
    #[ensures(ret > 0)]
    fn bad_early_return(x: i32) -> i32 {
        if x < 0 {
            return -1;
        }
        x + 1
    }
    let _ = bad_early_return(-5);
}

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_catches_try_operator_violation() {
    #[ensures(ret.is_ok())]
    fn bad_try(input: Result<i32, &'static str>) -> Result<i32, &'static str> {
        let v = input?;
        Ok(v + 1)
    }
    let _ = bad_try(Err("boom"));
}

#[test]
fn test_ensures_passes_on_valid_early_return_and_try() {
    #[ensures(ret > 0)]
    fn good_early(x: i32) -> i32 {
        if x == 0 {
            return 7;
        }
        x.abs()
    }
    assert_eq!(good_early(0), 7);
    assert_eq!(good_early(-3), 3);

    #[ensures(ret.as_ref().is_ok_and(|&v| v > 0))]
    fn good_try(input: Result<i32, &'static str>) -> Result<i32, &'static str> {
        let v = input?;
        Ok(v + 1)
    }
    assert_eq!(good_try(Ok(4)), Ok(5));
}

#[test]
#[should_panic(expected = "Invariant violated (post)")]
fn test_invariant_catches_early_return_violation() {
    struct Bounded {
        value: u32,
    }
    impl Bounded {
        #[invariant(self.value < 10)]
        fn corrupt_and_return_early(&mut self, corrupt: bool) {
            if corrupt {
                self.value = 99;
                return;
            }
            self.value += 1;
        }
    }
    let mut b = Bounded { value: 1 };
    b.corrupt_and_return_early(true);
}

#[test]
fn test_ensures_supports_impl_trait_return() {
    #[ensures(ret.into_iter().count() == 2)]
    fn pair_impl(flag: bool) -> impl IntoIterator<Item = i32> {
        if flag {
            return [10, 20];
        }
        [0, 0]
    }
    assert_eq!(pair_impl(true).into_iter().sum::<i32>(), 30);
}

#[test]
fn test_ensures_supports_nested_impl_trait_return() {
    #[ensures(ret.is_some())]
    fn opt_impl(flag: bool) -> Option<impl Copy + Into<i32>> {
        if flag {
            return Some(7i32);
        }
        Some(1i32)
    }
    assert_eq!(opt_impl(true).map(Into::into), Some(7));
}

fn poll_ready<F: std::future::Future>(fut: F) -> F::Output {
    use std::future::Future;
    let mut fut = std::pin::pin!(fut);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    match fut.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(v) => v,
        std::task::Poll::Pending => panic!("future was not immediately ready"),
    }
}

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_async_catches_early_return_violation() {
    #[ensures(ret >= 0)]
    async fn async_bad_early(x: i32) -> i32 {
        if x < 0 {
            return -5;
        }
        x
    }
    let _ = poll_ready(async_bad_early(-1));
}

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_async_catches_try_operator_violation() {
    #[ensures(ret.is_ok())]
    async fn async_bad_try(input: Result<i32, &'static str>) -> Result<i32, &'static str> {
        let v = input?;
        Ok(v + 1)
    }
    let _ = poll_ready(async_bad_try(Err("boom")));
}

#[test]
fn test_ensures_async_mut_self_ref_return() {
    struct Cell(i32);
    impl Cell {
        #[ensures(*ret >= 0)]
        async fn get_mut(&mut self, early: bool) -> &mut i32 {
            if early {
                return &mut self.0;
            }
            self.0 += 1;
            &mut self.0
        }
    }
    let mut c = Cell(4);
    let r = poll_ready(c.get_mut(true));
    assert_eq!(*r, 4);
    *r = 9;
    assert_eq!(*poll_ready(c.get_mut(false)), 10);
}

#[test]
fn test_ensures_sync_mut_self_ref_return() {
    struct Cell(i32);
    impl Cell {
        #[ensures(*ret >= 0)]
        fn get_mut_sync(&mut self, early: bool) -> &mut i32 {
            if early {
                return &mut self.0;
            }
            self.0 += 1;
            &mut self.0
        }
    }
    let mut c = Cell(4);
    let r = c.get_mut_sync(true);
    assert_eq!(*r, 4);
    *r = 9;
    assert_eq!(*c.get_mut_sync(false), 10);
}

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_sync_mut_self_ref_early_return_violation() {
    struct Cell(i32);
    impl Cell {
        #[ensures(*ret >= 0)]
        fn get_mut_sync(&mut self, early: bool) -> &mut i32 {
            if early {
                return &mut self.0;
            }
            self.0 = 1;
            &mut self.0
        }
    }
    let mut c = Cell(-5);
    let _ = c.get_mut_sync(true);
}

#[test]
fn test_ensures_supports_const_fn() {
    #[ensures(ret > 0)]
    const fn one(x: i32) -> i32 {
        if x > 0 {
            return x;
        }
        1
    }
    const VAL: i32 = one(5);
    assert_eq!(VAL, 5);
    assert_eq!(one(0), 1);
}

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_const_fn_early_return_runs_postcondition() {
    #[ensures(ret >= 0)]
    const fn bad_const(x: i32) -> i32 {
        if x < 0 {
            return -1;
        }
        x
    }
    let _ = bad_const(-5);
}

#[test]
#[should_panic(expected = "Post-condition violated")]
fn test_ensures_async_awaits_future_and_checks_early_return() {
    #[ensures(ret >= 0)]
    async fn await_then_return(bad: bool) -> i32 {
        let base = async { 5i32 }.await;
        if bad {
            return -base;
        }
        base
    }
    assert_eq!(poll_ready(await_then_return(false)), 5);
    let _ = poll_ready(await_then_return(true));
}

#[test]
fn test_ensures_and_invariant_async_mut_self_reads_self_after_await() {
    struct Counter(i32);
    impl Counter {
        #[ensures(self.0 >= 0 && ret == self.0)]
        async fn bump(&mut self, delta: i32) -> i32 {
            let d = async { delta }.await;
            if d == 0 {
                return self.0;
            }
            self.0 += d;
            self.0
        }

        #[invariant(self.0 >= 0)]
        async fn bump_inv(&mut self, delta: i32) -> i32 {
            let d = async { delta }.await;
            if d == 0 {
                return self.0;
            }
            self.0 += d;
            self.0
        }
    }
    let mut c = Counter(2);
    assert_eq!(poll_ready(c.bump(0)), 2);
    assert_eq!(poll_ready(c.bump(3)), 5);
    assert_eq!(poll_ready(c.bump_inv(0)), 5);
    assert_eq!(poll_ready(c.bump_inv(4)), 9);
}

#[test]
fn test_ensures_async_and_sync_option_mut_ref_return() {
    struct Boxed(i32);
    impl Boxed {
        #[ensures(ret.as_ref().is_none_or(|v| **v >= 0))]
        async fn get_opt_async(&mut self, take: bool) -> Option<&mut i32> {
            if !take {
                return None;
            }
            Some(&mut self.0)
        }

        #[ensures(ret.as_ref().is_none_or(|v| **v >= 0))]
        fn get_opt_sync(&mut self, take: bool) -> Option<&mut i32> {
            if !take {
                return None;
            }
            Some(&mut self.0)
        }
    }
    let mut b = Boxed(7);
    assert!(poll_ready(b.get_opt_async(false)).is_none());
    assert_eq!(*poll_ready(b.get_opt_async(true)).unwrap(), 7);
    assert!(b.get_opt_sync(false).is_none());
    assert_eq!(*b.get_opt_sync(true).unwrap(), 7);
}

#[test]
#[should_panic(expected = "Post-condition violated: { ret > 0 }")]
fn test_ensures_predicate_with_braces_escapes_and_prints_full_message() {
    #[ensures({ ret > 0 })]
    fn check_pos(v: i32) -> i32 {
        v
    }
    assert_eq!(check_pos(3), 3);
    let _ = check_pos(-1);
}

#[test]
#[should_panic(expected = "Invariant violated (pre): { val >= 0 }")]
fn test_invariant_pre_check_prints_pre_label_and_predicate() {
    #[invariant({ val >= 0 })]
    fn touch(val: i32) -> i32 {
        val
    }
    assert_eq!(touch(1), 1);
    let _ = touch(-1);
}

#[test]
#[should_panic(expected = "Invariant violated (post): self.0 >= 0")]
fn test_invariant_post_check_prints_post_label_and_predicate() {
    struct Hold(i32);
    impl Hold {
        #[invariant(self.0 >= 0)]
        fn break_it(&mut self) -> i32 {
            self.0 = -2;
            self.0
        }
    }
    let mut h = Hold(1);
    let _ = h.break_it();
}

#[test]
#[should_panic(expected = "Pre-condition violated: x > 0")]
fn test_requires_release_mode_panics_on_violation() {
    #[requires(mode = "release", x > 0)]
    fn positive(x: i32) -> i32 {
        x
    }
    assert_eq!(positive(3), 3);
    let _ = positive(0);
}

#[test]
#[should_panic(expected = "Post-condition violated: ret > 0")]
fn test_ensures_release_mode_panics_on_violation() {
    #[ensures(mode = "release", ret > 0)]
    fn keep(x: i32) -> i32 {
        x
    }
    assert_eq!(keep(2), 2);
    let _ = keep(-1);
}

#[test]
#[should_panic(expected = "Invariant violated (post):")]
fn test_invariant_release_mode_panics_on_violation() {
    struct Boxed(i32);
    impl Boxed {
        #[invariant(mode = "release", self.0 > 0)]
        fn set(&mut self, v: i32) -> i32 {
            self.0 = v;
            self.0
        }
    }
    let mut b = Boxed(1);
    assert_eq!(b.set(5), 5);
    let _ = b.set(0);
}

#[test]
fn test_requires_mode_equality_predicate_is_not_eaten_as_mode_kwarg() {
    #[requires(mode == 1)]
    fn check(mode: i32) -> i32 {
        mode + 1
    }
    assert_eq!(check(1), 2);
}

#[test]
#[should_panic(expected = "Pre-condition violated: { x > 0 }")]
fn test_requires_debug_mode_escapes_braces() {
    #[requires(mode = "debug", { x > 0 })]
    fn pos(x: i32) -> i32 {
        x
    }
    assert_eq!(pos(2), 2);
    let _ = pos(0);
}

#[test]
fn test_must_contract_strict_proc_macro_end_to_end_via_rustc() {
    use std::process::Command;

    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir");
    let dylib = std::fs::read_dir(deps_dir)
        .expect("read deps dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            name.contains("provable_contracts_macros") && matches!(ext, "so" | "dylib" | "dll")
        })
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
        .expect("compiled proc-macro dylib in deps/");

    let pid = std::process::id();
    let src = std::env::temp_dir().join(format!("pv_ent_05b_must_contract_{pid}.rs"));
    let out_lib = std::env::temp_dir().join(format!("libpv_ent_05b_must_contract_{pid}.rlib"));
    std::fs::write(
        &src,
        "#[provable_contracts_macros::must_contract(module = \"pvent05b\", strict)]\n\
         pub fn checked_fn() -> i32 { 42 }\n",
    )
    .expect("write fixture");

    let run_rustc = |envs: &[(&str, &str)]| {
        let mut cmd = Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into()));
        cmd.args(["--edition=2021", "--crate-type=lib", "--extern"])
            .arg(format!("provable_contracts_macros={}", dylib.display()))
            .arg("-o")
            .arg(&out_lib)
            .arg(&src)
            .env_remove("CONTRACT_PVENT05B_CHECKED_FN")
            .env_remove("CONTRACT_OTHER_CHECKED_FN");
        for (k, v) in envs {
            cmd.env(k, v);
        }
        cmd.output().expect("spawn rustc")
    };

    // 1. Unbound under strict -> MUST fail compile with exact error (kills dropping attr.into() or returning item).
    let unbound = run_rustc(&[]);
    let err_u = String::from_utf8_lossy(&unbound.stderr);
    assert!(
        !unbound.status.success()
            && err_u.contains("has no contract binding")
            && err_u.contains("pvent05b"),
        "unbound strict must fail compile: {err_u}"
    );

    // 2. Wrong module CONTRACT_OTHER_CHECKED_FN -> MUST fail compile (kills cross-module collision).
    let wrong = run_rustc(&[("CONTRACT_OTHER_CHECKED_FN", "1")]);
    assert!(
        !wrong.status.success(),
        "wrong-module env must still fail strict compile"
    );

    // 3. Exact CONTRACT_PVENT05B_CHECKED_FN=1 -> MUST compile cleanly (kills dropping std::env::vars() collection).
    let bound = run_rustc(&[("CONTRACT_PVENT05B_CHECKED_FN", "1")]);
    let err_b = String::from_utf8_lossy(&bound.stderr);
    assert!(
        bound.status.success(),
        "bound strict must compile cleanly: {err_b}"
    );

    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out_lib);
}

#[test]
fn test_trusted_attr_works_on_free_const_and_impl_methods() {
    #[provable_contracts_macros::trusted(reason = "pure scalar demo", audit = "PMAT-4812")]
    const fn add_one(x: i32) -> i32 {
        x + 1
    }

    #[provable_contracts_macros::trusted(audit = "SEC-42", reason = "audit-first ordering")]
    fn double(x: i32) -> i32 {
        x * 2
    }

    struct Wrapper(i32);
    impl Wrapper {
        #[provable_contracts_macros::trusted(reason = "audited FFI wrapper", audit = "PV2-7")]
        fn value(&self) -> i32 {
            self.0
        }
    }

    const FOUR: i32 = add_one(3);
    assert_eq!(FOUR, 4);
    assert_eq!(double(21), 42);
    assert_eq!(Wrapper(7).value(), 7);
}

#[test]
fn test_trusted_proc_macro_end_to_end_via_rustc() {
    use std::process::Command;

    let exe = std::env::current_exe().expect("current_exe");
    let deps_dir = exe.parent().expect("deps dir");
    let dylib = std::fs::read_dir(deps_dir)
        .expect("read deps dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            name.contains("provable_contracts_macros") && matches!(ext, "so" | "dylib" | "dll")
        })
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
        .expect("compiled proc-macro dylib in deps/");

    let pid = std::process::id();
    let src = std::env::temp_dir().join(format!("pv_ent_06a_trusted_{pid}.rs"));
    let out_lib = std::env::temp_dir().join(format!("libpv_ent_06a_trusted_{pid}.rlib"));

    let compile = |code: &str| {
        std::fs::write(&src, code).expect("write fixture");
        let mut cmd = Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into()));
        cmd.args([
            "--edition=2021",
            "--crate-type=lib",
            "-D",
            "warnings",
            "--extern",
        ])
        .arg(format!("provable_contracts_macros={}", dylib.display()))
        .arg("-o")
        .arg(&out_lib)
        .arg(&src);
        cmd.output().expect("spawn rustc")
    };

    // Valid #[trusted] compiles cleanly with -D warnings (including unsafe fn).
    let ok = compile(
        "#[provable_contracts_macros::trusted(reason = \"CUDA PTX FFI\", audit = \"PMAT-4812\")]\n\
         pub unsafe fn ok_fn() -> i32 { 1 }\n",
    );
    assert!(
        ok.status.success(),
        "valid #[trusted] must compile with -D warnings: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    // Every malformed #[trusted] must fail compile with the expected diagnostic.
    for (label, code, needle) in [
        (
            "empty attr",
            "#[provable_contracts_macros::trusted]\npub fn f() {}\n",
            "requires `reason",
        ),
        (
            "empty reason",
            "#[provable_contracts_macros::trusted(reason = \"  \", audit = \"PMAT-1\")]\npub fn f() {}\n",
            "`reason` must not be empty",
        ),
        (
            "zero-width reason",
            "#[provable_contracts_macros::trusted(reason = \"\u{200B}\", audit = \"PMAT-1\")]\npub fn f() {}\n",
            "`reason` must not be empty",
        ),
        (
            "bidi reason",
            "#[provable_contracts_macros::trusted(reason = \"\u{202E}ok\", audit = \"PMAT-1\")]\npub fn f() {}\n",
            "`reason` must not be empty",
        ),
        (
            "digits-only reason",
            "#[provable_contracts_macros::trusted(reason = \"1234\", audit = \"PMAT-1\")]\npub fn f() {}\n",
            "`reason` must not be empty",
        ),
        (
            "missing audit",
            "#[provable_contracts_macros::trusted(reason = \"ok\")]\npub fn f() {}\n",
            "requires `audit",
        ),
        (
            "invalid audit",
            "#[provable_contracts_macros::trusted(reason = \"ok\", audit = \"todo\")]\npub fn f() {}\n",
            "invalid `audit` id `todo`",
        ),
        (
            "zero audit",
            "#[provable_contracts_macros::trusted(reason = \"ok\", audit = \"PMAT-0\")]\npub fn f() {}\n",
            "invalid `audit` id `PMAT-0`",
        ),
        (
            "leading-zero audit",
            "#[provable_contracts_macros::trusted(reason = \"ok\", audit = \"PMAT-01\")]\npub fn f() {}\n",
            "invalid `audit` id `PMAT-01`",
        ),
        (
            "stacked trusted",
            "#[provable_contracts_macros::trusted(reason = \"a\", audit = \"PMAT-1\")]\n#[provable_contracts_macros::trusted(reason = \"b\", audit = \"PMAT-2\")]\npub fn f() {}\n",
            "duplicate #[trusted] attribute on function",
        ),
        (
            "bodyless trait fn",
            "pub trait T { #[provable_contracts_macros::trusted(reason = \"a\", audit = \"PMAT-1\")] fn f(); }\n",
            "expected curly braces",
        ),
        (
            "unknown key",
            "#[provable_contracts_macros::trusted(reason = \"ok\", audit = \"PMAT-1\", foo = \"x\")]\npub fn f() {}\n",
            "unknown #[trusted] argument",
        ),
        (
            "non-fn item",
            "#[provable_contracts_macros::trusted(reason = \"ok\", audit = \"PMAT-1\")]\npub struct S;\n",
            "expected `fn`",
        ),
    ] {
        let res = compile(code);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains(needle),
            "{label} must fail compile containing `{needle}`, got: {stderr}"
        );
    }

    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out_lib);
}

#[test]
fn test_pv_ent_06b_total_and_effects_compile_pass_and_fail_under_rustc() {
    let exe = std::env::current_exe().expect("test binary path");
    let deps_dir = exe.parent().expect("deps dir");
    let dylib = std::fs::read_dir(deps_dir)
        .expect("read deps dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                n.starts_with("libprovable_contracts_macros-")
                    && (n.ends_with(".so") || n.ends_with(".dylib"))
            })
        })
        .max_by_key(|p| {
            std::fs::metadata(p)
                .and_then(|m| m.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
        })
        .expect("proc-macro dylib in target/debug/deps");
    let tmp = std::env::temp_dir();
    let pid = std::process::id();
    let src = tmp.join(format!("pv_ent_06b_effects_{pid}.rs"));
    let out_lib = tmp.join(format!("libpv_ent_06b_effects_{pid}.rlib"));
    let compile = |code: &str| {
        std::fs::write(&src, code).expect("write probe");
        std::process::Command::new("rustc")
            .args([
                "--edition",
                "2021",
                "--crate-type",
                "lib",
                "-D",
                "warnings",
                "-L",
            ])
            .arg(format!("dependency={}", deps_dir.display()))
            .arg("--extern")
            .arg(format!("provable_contracts_macros={}", dylib.display()))
            .arg("-o")
            .arg(&out_lib)
            .arg(&src)
            .output()
            .expect("invoke rustc")
    };

    let ok = compile(
        "#[provable_contracts_macros::total]\n\
         #[provable_contracts_macros::effects(pure)]\n\
         pub fn add(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n\
         #[provable_contracts_macros::effects(pure)]\n\
         #[provable_contracts_macros::total]\n\
         pub fn sub(a: i32, b: i32) -> i32 { a.wrapping_sub(b) }\n\
         #[provable_contracts_macros::effects(alloc, io, gpu_launch, ffi)]\n\
         pub fn impure() {}\n",
    );
    assert!(
        ok.status.success(),
        "valid #[total]/#[effects] must compile -D warnings: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    for (label, code, needle) in [
        (
            "total with args",
            "#[provable_contracts_macros::total(x)]\npub fn f() {}\n",
            "#[total] takes no arguments",
        ),
        (
            "total async",
            "#[provable_contracts_macros::total]\npub async fn f() {}\n",
            "cannot be applied to async fn",
        ),
        (
            "total unsafe",
            "#[provable_contracts_macros::total]\npub unsafe fn f() {}\n",
            "cannot be applied to unsafe fn",
        ),
        (
            "total + io",
            "#[provable_contracts_macros::total]\n#[provable_contracts_macros::effects(io)]\npub fn f() {}\n",
            "cannot declare non-pure",
        ),
        (
            "io + total",
            "#[provable_contracts_macros::effects(io)]\n#[provable_contracts_macros::total]\npub fn f() {}\n",
            "cannot declare non-pure",
        ),
        (
            "empty effects",
            "#[provable_contracts_macros::effects()]\npub fn f() {}\n",
            "at least one effect",
        ),
        (
            "pure + alloc",
            "#[provable_contracts_macros::effects(pure, alloc)]\npub fn f() {}\n",
            "cannot combine `pure` with impure",
        ),
        (
            "unknown effect",
            "#[provable_contracts_macros::effects(net)]\npub fn f() {}\n",
            "unknown #[effects] entry `net`",
        ),
    ] {
        let res = compile(code);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains(needle),
            "{label} must fail compile containing `{needle}`, got: {stderr}"
        );
    }

    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&out_lib);
}
