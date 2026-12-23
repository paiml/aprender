//! `games trace N`: one hash for every state of N games. `games logs N`: the games themselves, for Lean to replay.
//! Add `real` for the real craft.
use world_lander::lander::{hash, REAL, SIMPLE};
use world_lander::pilot::{game, trace, REAL_SKILL, SIMPLE_SKILL};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: u32 = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(1000);
    let real = a.iter().any(|v| v == "real");
    let (craft, skill) = if real {
        (&REAL, &REAL_SKILL)
    } else {
        (&SIMPLE, &SIMPLE_SKILL)
    };
    if a.get(1).map(String::as_str) != Some("logs") {
        println!("{:016x}", trace(craft, skill, 20_261_223, n));
        return;
    }
    let mut z = 7;
    for g in 0..n {
        let noise = [0, 3, 10, 40, 100][(g % 5) as usize];
        let (mut log, mut h) = (String::new(), 0u64);
        game(
            craft,
            i64::from(g % 64),
            skill,
            noise,
            &mut z,
            &mut |d, s| {
                log.push(char::from(b'0' + d as u8));
                h = h.rotate_left(5) ^ hash(s);
            },
        );
        println!("{} {log} {h}", g % 64);
    }
}
