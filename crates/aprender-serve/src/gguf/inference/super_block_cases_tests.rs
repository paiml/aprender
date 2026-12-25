//! Theorems/Kernels/BlockRows.lean proves its model of the row kernel for each row of its table.

use super::super_block_matvec_into;

#[test]
fn super_block_rows_give_the_proved_cases() {
    type Row = (usize, usize, Vec<f32>, f32);
    let lean = include_str!(
        "../../../../aprender-contracts-staging/lean/ProvableContracts/Theorems/Kernels/BlockRows.lean"
    );
    for (p, row, xs, want) in crate::lean_cases::rows::<Row>(lean, "cases") {
        // 128 rows of `p` blocks; block `k` holds `k`.
        let data: Vec<u8> = (0..128 * p as u16).flat_map(u16::to_le_bytes).collect();
        let mut x = vec![0.0_f32; 256 * p];
        for (b, &v) in xs.iter().enumerate() {
            x[256 * b] = v;
        }
        let mut dst = vec![0.0_f32; 128];
        super_block_matvec_into(
            &data,
            &x,
            &mut dst,
            |block: &[u8; 2], out: &mut [f32; 256]| {
                out.fill(0.0);
                out[0] = f32::from(u16::from_le_bytes(*block));
            },
            |_| unreachable!("the row path"),
        )
        .expect("kernel");
        assert_eq!(dst[row], want, "{p} blocks in a row, row {row}");
    }
}
