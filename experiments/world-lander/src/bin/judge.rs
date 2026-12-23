//! Laws 1 to 5, 7 and 8 by our judge. Law 6 by flying all 64 starts. Both on the same rules, for both craft.
use std::time::Instant;
use world_lander::judge::judge;
use world_lander::lander::{REAL, SIMPLE};
use world_lander::pilot::{starts_landed, REAL_SKILL, SIMPLE_SKILL};

fn main() {
    let mut good = true;
    for (name, craft, skill) in [
        ("simple", &SIMPLE, &SIMPLE_SKILL),
        ("real", &REAL, &REAL_SKILL),
    ] {
        let t = Instant::now();
        let verdict = judge(craft);
        let read = t.elapsed().as_secs_f64() * 1e3;
        let won = starts_landed(craft, skill);
        match verdict {
            Ok(r) => println!(
                "{name}: ACCEPTED, {} cases, {} sums, {read:.1} ms. Law 6: {won} of 64 starts land",
                r.cases, r.sums
            ),
            Err(e) => println!("{name}: REFUSED, {e:?}. Law 6: {won} of 64 starts land"),
        }
        good &= verdict.is_ok() && won == 64;
    }
    std::process::exit(i32::from(!good));
}
