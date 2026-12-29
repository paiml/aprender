use super::super::PtxKernel;
use super::PtxControl;

#[test]
fn div_u32_strength_reduces_power_of_two() {
    for (divisor, expected_shift) in [(2u32, 1u32), (8, 3), (32, 5), (256, 8)] {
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
            ptx.contains("shr.b32") && ptx.contains(&format!(", {expected_shift};")),
            "div_u32(_, {divisor}) must emit shr.b32 by {expected_shift}:\n{ptx}"
        );
    }
}

#[test]
fn div_u32_by_one_returns_input_without_div_or_shift() {
    let kernel = PtxKernel::new("test_div_one").build(|ctx| {
        let a = ctx.mov_u32_imm(42);
        let q = ctx.div_u32(a, 1);
        assert_eq!(q, a);
        ctx.ret();
    });
    let ptx = kernel.emit();
    assert!(!ptx.contains("div.u32"), "unexpected div.u32:\n{ptx}");
    assert!(!ptx.contains("shr.b32"), "unexpected shr.b32:\n{ptx}");
}

#[test]
fn rem_u32_strength_reduces_power_of_two() {
    for divisor in [2u32, 8, 32, 256] {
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
            ptx.contains("and.b32") && ptx.contains(&format!(", {mask};")),
            "rem_u32(_, {divisor}) must emit and.b32 with mask {mask}:\n{ptx}"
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
