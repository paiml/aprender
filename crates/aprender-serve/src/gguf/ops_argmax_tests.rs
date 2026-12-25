//! [`argmax`] in blocks gives the token of the loop it replaced.

use super::argmax;

/// The loop as it was: one value at a time, with the index of the best one.
fn old_argmax(logits: &[f32]) -> u32 {
    let mut max_idx = 0u32;
    let mut max_val = f32::NEG_INFINITY;
    for (i, &val) in logits.iter().enumerate() {
        if val > max_val {
            max_val = val;
            max_idx = i as u32;
        }
    }
    max_idx
}

#[test]
fn falsify_sa_013_blocks_find_the_token_of_the_plain_loop() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let odd = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MAX,
    ];
    for round in 0..6000u64 {
        let len = match round % 4 {
            // Around the lanes and the blocks.
            0 => [0, 1, 31, 32, 33, 255, 256, 257, 511, 512, 513][next() as usize % 11],
            1 => next() as usize % 70,
            _ => next() as usize % 3000,
        };
        let logits: Vec<f32> = (0..len)
            .map(|_| {
                let r = next();
                match round % 6 {
                    // Few different values: many equal greatest ones.
                    0 => (r % 5) as f32 - 2.0,
                    // Zeros of both signs above negative numbers.
                    1 => [0.0, -0.0, -1.0][r as usize % 3],
                    // Nothing to choose.
                    2 => [f32::NAN, f32::NEG_INFINITY][r as usize % 2],
                    3 => odd[r as usize % odd.len()],
                    // Any bits at all.
                    4 => f32::from_bits(r as u32),
                    _ => (r >> 40) as f32 / 1.0e6 - 8.0,
                }
            })
            .collect();
        // Also from an odd address on.
        for logits in [&logits[..], logits.get(1..).unwrap_or(&[])] {
            assert_eq!(argmax(logits), old_argmax(logits), "round {round}, {len}");
        }
    }
}

#[test]
fn argmax_finds_a_lone_maximum_at_every_place() {
    let mut logits = vec![-1.0f32; 600];
    for place in 0..logits.len() {
        logits[place] = 2.0;
        assert_eq!(argmax(&logits), place as u32);
        logits[place] = -1.0;
    }
}
