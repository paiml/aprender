//! What a page calls. Craft 0 is the simple one, craft 1 the real one.
use world_lander::judge::judge;
use world_lander::lander::{Craft, REAL, SIMPLE};
use world_lander::pilot::{starts_landed, trace, Skill, REAL_SKILL, SIMPLE_SKILL};

fn pick(craft: u32) -> (&'static Craft, &'static Skill) {
    if craft == 0 {
        (&SIMPLE, &SIMPLE_SKILL)
    } else {
        (&REAL, &REAL_SKILL)
    }
}
/// The button. Cases in the high half, sums in the low half. Zero means refused.
#[no_mangle]
pub extern "C" fn check(craft: u32) -> u64 {
    judge(pick(craft).0).map_or(0, |r| u64::from(r.cases) << 32 | u64::from(r.sums))
}
/// Law 6: how many of the 64 starts the pilot lands.
#[no_mangle]
pub extern "C" fn landed(craft: u32) -> u32 {
    let (c, q) = pick(craft);
    starts_landed(c, q) as u32
}
/// One hash for every state of `n` games.
#[no_mangle]
pub extern "C" fn games(craft: u32, seed: u64, n: u32) -> u64 {
    let (c, q) = pick(craft);
    trace(c, q, seed, n)
}
