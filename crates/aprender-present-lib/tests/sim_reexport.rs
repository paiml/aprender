//! SIM-L1: aprender-present re-exports the aprender-contracts sim kernel unchanged.
use aprender_present_lib::sim::{hex, run_chain, TwoBody, Yoshida4};

#[test]
fn present_reexport_gives_the_contract_golden_hash() {
    let h = run_chain(&mut Yoshida4(TwoBody::earth_sun(2.5e-4)), 10_000);
    assert_eq!(
        hex(&h),
        "aeea1b70effa6e43f25124d387589cf89fa250415c8cc5732c8a0cace63bffc9"
    );
}
