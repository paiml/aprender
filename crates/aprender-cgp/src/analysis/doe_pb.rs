//! Folded Plackett-Burman orthogonal screening designs (`PB12`, `PB20`, `PB24`, `PB48`).
//!
//! Uses Paley Type I quadratic-residue cyclic generators for prime `p = N - 1 ≡ 3 (mod 4)`,
//! guaranteeing exact orthogonality `X^T X = N I` and resolution-IV foldover `-X`.
//! Grounded in Plackett & Burman (1946) and inspired by `scientist42-lab/rooflab` (MIT License).

use serde::{Deserialize, Serialize};

/// Supported Plackett-Burman screening designs (all satisfy `N - 1` prime `≡ 3 mod 4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PbDesign {
    Pb12,
    Pb20,
    Pb24,
    Pb48,
}

impl PbDesign {
    /// Number of base runs `N` before foldover.
    #[must_use]
    pub const fn runs(self) -> usize {
        match self {
            Self::Pb12 => 12,
            Self::Pb20 => 20,
            Self::Pb24 => 24,
            Self::Pb48 => 48,
        }
    }

    /// Maximum number of binary factors `k = N - 1`.
    #[must_use]
    pub const fn max_factors(self) -> usize {
        self.runs() - 1
    }

    /// Generates the cyclic first row `c ∈ {-1, +1}^{N-1}` via Legendre quadratic residues mod `p`.
    #[must_use]
    pub fn first_row(self) -> Vec<i8> {
        let p = self.max_factors();
        let mut is_qr = vec![false; p];
        for x in 1..p {
            is_qr[(x * x) % p] = true;
        }
        (0..p)
            .map(|d| if d == 0 || is_qr[d] { 1 } else { -1 })
            .collect()
    }

    /// Generates the `N × k` Plackett-Burman design matrix (`k <= N - 1`).
    pub fn matrix(self, num_factors: usize) -> Result<Vec<Vec<i8>>, String> {
        let p = self.max_factors();
        if num_factors == 0 || num_factors > p {
            return Err(format!(
                "num_factors must be in 1..={p} for {:?}, got {num_factors}",
                self
            ));
        }
        let first = self.first_row();
        let mut rows = Vec::with_capacity(self.runs());
        for shift in 0..p {
            let row: Vec<i8> = (0..num_factors)
                .map(|col| first[(col + p - shift) % p])
                .collect();
            rows.push(row);
        }
        rows.push(vec![-1; num_factors]);
        Ok(rows)
    }

    /// Generates the `2N × k` folded Plackett-Burman matrix `[X; -X]` that de-aliases
    /// main effects from two-factor interactions.
    pub fn folded_matrix(self, num_factors: usize) -> Result<Vec<Vec<i8>>, String> {
        let base = self.matrix(num_factors)?;
        let mut folded = Vec::with_capacity(base.len() * 2);
        folded.extend(base.iter().cloned());
        for row in &base {
            folded.push(row.iter().map(|&v| -v).collect());
        }
        Ok(folded)
    }
}

fn check_binary_rect(matrix: &[Vec<i8>]) -> Result<usize, String> {
    if matrix.is_empty() || matrix[0].is_empty() {
        return Err("design matrix must be non-empty".to_string());
    }
    let k = matrix[0].len();
    for (r, row) in matrix.iter().enumerate() {
        if row.len() != k {
            return Err(format!("row {r} has len {}, expected {k}", row.len()));
        }
        if let Some((c, &v)) = row.iter().enumerate().find(|(_, &v)| v != -1 && v != 1) {
            return Err(format!("matrix[{r}][{c}] = {v}, expected -1 or +1"));
        }
    }
    Ok(k)
}

fn check_column(matrix: &[Vec<i8>], j: usize, k: usize) -> Result<(), String> {
    let col_sum: i64 = matrix.iter().map(|row| i64::from(row[j])).sum();
    if col_sum != 0 {
        return Err(format!("column {j} sum is {col_sum}, expected 0"));
    }
    let n = matrix.len() as i64;
    for c in j..k {
        let dot: i64 = matrix
            .iter()
            .map(|row| i64::from(row[j]) * i64::from(row[c]))
            .sum();
        let expected = if j == c { n } else { 0 };
        if dot != expected {
            return Err(format!("(X^T X)[{j},{c}] = {dot}, expected {expected}"));
        }
    }
    Ok(())
}

/// Explicitly verifies `X^T X == rows * I_k`, zero column sums, and `{-1, +1}` entries.
pub fn verify_orthogonality(matrix: &[Vec<i8>]) -> Result<(), String> {
    let k = check_binary_rect(matrix)?;
    for j in 0..k {
        check_column(matrix, j, k)?;
    }
    Ok(())
}

/// Estimates main-effect contrasts `beta_j = (2 / M) * sum_i (x_{i,j} * y_i)`
/// (`mean(y | x_j = +1) - mean(y | x_j = -1)`) for each factor column.
pub fn estimate_main_effects(matrix: &[Vec<i8>], responses: &[f64]) -> Result<Vec<f64>, String> {
    let k = check_binary_rect(matrix)?;
    let m = matrix.len();
    if responses.len() != m {
        return Err(format!(
            "responses len {} does not match matrix rows {m}",
            responses.len()
        ));
    }
    if let Some((i, &y)) = responses.iter().enumerate().find(|(_, y)| !y.is_finite()) {
        return Err(format!("responses[{i}] must be finite, got {y}"));
    }
    let scale = 2.0 / m as f64;
    Ok((0..k)
        .map(|j| {
            let dot: f64 = matrix
                .iter()
                .zip(responses)
                .map(|(row, &y)| f64::from(row[j]) * y)
                .sum();
            scale * dot
        })
        .collect())
}

#[cfg(test)]
#[path = "doe_pb_tests.rs"]
mod tests;
