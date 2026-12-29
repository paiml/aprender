use super::super::PtxKernel;
use super::PtxControl;

#[test]
fn div_u32_strength_reduces_power_of_two() {
    for (divisor, expected_shift) in [(2u32, 1u32), (8, 3), (32, 5), (256, 8), (1u32 << 31, 31)] {
        let kernel = PtxKernel::new("test_div_pow2").build(|ctx| {
            let a = ctx.mov_u32_imm(1024);
            let _q = ctx.div_u32(a, divisor);
            ctx.ret();
        });
        let ptx = kernel.emit();
        assert!(
            !ptx.contains("div.u32"),
            "div_u32(_, {divisor}) must not emit div.u32:\n{ptx}"
        );
        assert!(
            ptx.lines().any(|l| l.contains("shr.b32")
                && l.trim_end().ends_with(&format!(", {expected_shift};"))),
            "div_u32(_, {divisor}) must emit shr.b32 by {expected_shift}:\n{ptx}"
        );
    }
}

#[test]
fn div_u32_by_one_emits_fresh_mov_without_div_or_shift() {
    let kernel = PtxKernel::new("test_div_one").build(|ctx| {
        let a = ctx.mov_u32_imm(42);
        let q = ctx.div_u32(a, 1);
        assert_ne!(
            q, a,
            "div_u32(a, 1) must allocate a fresh non-aliasing vreg"
        );
        ctx.ret();
    });
    let ptx = kernel.emit();
    assert!(!ptx.contains("div.u32"), "unexpected div.u32:\n{ptx}");
    assert!(!ptx.contains("shr.b32"), "unexpected shr.b32:\n{ptx}");
    let mov_count = ptx.lines().filter(|l| l.contains("mov.u32")).count();
    assert!(
        mov_count >= 2,
        "expected mov.u32 for immediate and fresh-reg copy, got {mov_count}:\n{ptx}"
    );
}

#[test]
fn rem_u32_strength_reduces_power_of_two() {
    for divisor in [2u32, 8, 32, 256, 1u32 << 31] {
        let mask = divisor - 1;
        let kernel = PtxKernel::new("test_rem_pow2").build(|ctx| {
            let a = ctx.mov_u32_imm(1024);
            let _r = ctx.rem_u32(a, divisor);
            ctx.ret();
        });
        let ptx = kernel.emit();
        assert!(
            !ptx.contains("rem.u32"),
            "rem_u32(_, {divisor}) must not emit rem.u32:\n{ptx}"
        );
        assert!(
            ptx.lines()
                .any(|l| l.contains("mov.u32") && l.trim_end().ends_with(&format!(", {mask};")))
                && ptx.lines().any(|l| l.contains("and.b32")),
            "rem_u32(_, {divisor}) must materialize mask {mask} and emit and.b32:\n{ptx}"
        );
    }
}

#[test]
fn rem_u32_by_one_emits_zero_without_rem_or_and() {
    let kernel = PtxKernel::new("test_rem_one").build(|ctx| {
        let a = ctx.mov_u32_imm(42);
        let _r = ctx.rem_u32(a, 1);
        ctx.ret();
    });
    let ptx = kernel.emit();
    assert!(!ptx.contains("rem.u32"), "unexpected rem.u32:\n{ptx}");
    assert!(!ptx.contains("and.b32"), "unexpected and.b32:\n{ptx}");
    assert!(
        ptx.contains("mov.u32") && ptx.contains(", 0;"),
        "rem_u32(_, 1) must materialize 0:\n{ptx}"
    );
}

#[test]
fn div_and_rem_u32_keep_non_power_of_two() {
    for divisor in [3u32, 7] {
        let kernel = PtxKernel::new("test_non_pow2").build(|ctx| {
            let a = ctx.mov_u32_imm(100);
            let _q = ctx.div_u32(a, divisor);
            let _r = ctx.rem_u32(a, divisor);
            ctx.ret();
        });
        let ptx = kernel.emit();
        assert!(
            ptx.contains("div.u32"),
            "div_u32(_, {divisor}) must keep div.u32:\n{ptx}"
        );
        assert!(
            ptx.contains("rem.u32"),
            "rem_u32(_, {divisor}) must keep rem.u32:\n{ptx}"
        );
    }
}
