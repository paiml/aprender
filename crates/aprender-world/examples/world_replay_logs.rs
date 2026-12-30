//! Emit deterministic lunar-lander game logs (`<start> <digits> <fingerprint>`)
//! for state-by-state replay against the Lean 4 specification (#9787).
//!
//! Usage:
//!   cargo run -p aprender-world --example world_replay_logs -- 200
//!   cargo run -p aprender-world --example world_replay_logs -- 5000

use aprender_world::pilot::noisy_play;
use aprender_world::{fingerprint, step};

fn main() {
    let n: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let mut z: u64 = 7;
    let noises = [0u64, 3, 10, 40, 100];
    for g in 0..n {
        let k = (g % 64) as i64;
        let noise = noises[(g % 5) as usize];
        let mut digits = String::new();
        let mut h = 0u64;
        noisy_play(
            k,
            noise,
            &mut z,
            |s, i| step(s, i, &mut |v| v >= 0, &mut |_, _| {}),
            |d, s| {
                digits.push(char::from(b'0' + d));
                h = fingerprint(h, s);
            },
        );
        println!("{k} {digits} {h}");
    }
}
