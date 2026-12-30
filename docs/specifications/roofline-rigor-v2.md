# Roofline & Measurement Rigor v2 Specification

**Version:** 2.0.0  
**Status:** Active  
**Crate:** `aprender-cgp` (`crates/aprender-cgp/src/analysis/`)  
**Contracts:**
- `contracts/roofline-model-v1.yaml` (v2 coupled roofline extension)
- `contracts/measurement-rigor-v1.yaml`
- `contracts/disproven-optimizations-v1.yaml`

## 1. Overview & Attribution

This specification defines the four-pillar performance and measurement rigor architecture for `aprender-cgp`. Its methodology adapts ideas from `scientist42-lab/rooflab` (MIT License) and grounds every bound, statistical gate, and experimental design in primary peer-reviewed literature:

1. **Williams, Waterman, & Patterson (2009)** — *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, Communications of the ACM 52(4), 65–76.
2. **Wilcoxon (1945)** — *Individual Comparisons by Ranking Methods*, Biometrics Bulletin 1(6), 80–83.
3. **Plackett & Burman (1946)** — *The Design of Optimum Multifactorial Experiments*, Biometrika 33(4), 305–325.
4. **Miller (2024)** — *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*, arXiv:2411.00640.
5. **Kalibera & Jones (2013)** — *Rigorous Benchmarking in Reasonable Time*, OOPSLA 2013, doi:10.1145/2491894.2464160.
6. **Hoefler & Belli (2015)** — *Scientific Benchmarking of Parallel Computing Systems*, SC 2015, doi:10.1145/2807591.2807644.
7. **Yang, Adamek, & Armour (2023)** — *Part-time Power Measurements*, arXiv:2312.02741.
8. **Mytkowicz et al. (2009)** — *Producing Wrong Data Without Doing Anything Obviously Wrong!*, ASPLOS 2009, doi:10.1145/1508244.1508275.

All Rust implementations in `crates/aprender-cgp/src/analysis/` are written from first principles in pure Rust with zero third-party statistical dependencies.

---

## 2. The Four Pillars

| Pillar | Purpose | Contract | Rust Module |
| :--- | :--- | :--- | :--- |
| **1. Coupled Physical Roofline** | Bound single-token decode throughput by DRAM bandwidth, compute, P2 clock-clamped DRAM+state traffic, and CUDA Graph + host sync overhead. | `contracts/roofline-model-v1.yaml` | `analysis::roofline` (`roofline_coupled`) |
| **2. Counterbalanced Statistical Rigor** | Gate A/B performance claims on A/A noise-floor calibration, AB/BA pairing, Wilcoxon signed-rank + deterministic SplitMix64 paired bootstrap 95% CI, bounded clock elasticity, and confound detection. | `contracts/measurement-rigor-v1.yaml` | `analysis::stats_rigor` (`_clock`, `_infer`) |
| **3. Quality Non-Inferiority & Speculative Attribution** | Replace informal "0% quality loss" claims with Miller (2024) paired discordant-pair non-inferiority testing and decompose speculative throughput into acceptance length vs step latency. | `contracts/measurement-rigor-v1.yaml` | `analysis::non_inferiority` |
| **4. Orthogonal Screening & Disproven-Optimization Ledger** | Screen binary flags/patches via folded Plackett-Burman matrices (`PB12/20/24/48`) and permanently record disproven optimizations with explicit reopen conditions. | `contracts/measurement-rigor-v1.yaml`, `contracts/disproven-optimizations-v1.yaml` | `analysis::doe_pb` |

---

## 3. Coupled Roofline Equations (Pillar 1)

Classical single-ceiling rooflines overestimate achievable `B = 1` decode speed when hardware operates under compute P2 memory-clock clamping, hybrid recurrent-state traffic (e.g., Gated DeltaNet / linear-attention layers), or host launch overhead across hundreds of kernels.

1. **Model Weight Traffic:**
   $$\text{model\_bytes} = \frac{\text{total\_params} \times \text{bits\_per\_weight}}{8}$$

2. **GDN Recurrent State Traffic (Read + Write per decode step):**
   $$\text{gdn\_state\_bytes} = 2 \times N_{\text{gdn\_layers}} \times \text{state\_bytes\_per\_layer}$$

3. **P2-Clamped DRAM + State Ceiling:**
   $$\text{p2\_dram\_ceiling} = \frac{\text{p2\_effective\_bandwidth\_GB\_s}}{(\text{model\_bytes} + \text{kv\_bytes} + \text{gdn\_state\_bytes}) / 10^9}$$

4. **CUDA Graph + Host Sync Ceiling:**
   $$\text{graph\_host\_ceiling} = \frac{1000.0}{t_{\text{dram\_ms}} + t_{\text{graph\_launch\_ms}} + t_{\text{host\_sync\_ms}}}$$

5. **Coupled Throughput Bound:**
   $$\text{throughput} \le \min\bigl(\text{bw\_ceiling},\; \text{compute\_ceiling},\; \text{graph\_host\_ceiling},\; \text{p2\_dram\_ceiling}\bigr)$$

Every ceiling is strictly positive for valid hardware and model parameters; adding any non-negative launch, sync, or recurrent-state term monotonically tightens the upper bound.

---

## 4. Measurement Rigor v2 Math (Pillars 2 & 3)

### 4.1 Exit Code Contract

| Exit Code | Constant | Meaning |
| :---: | :--- | :--- |
| `0` | `EXIT_PASS` | Valid verdict: `StatWin`, `NoChange`, or `NonInferior` |
| `1` | `EXIT_FAIL` | Regression, `Inferior`, or measurement confound (`INVALID_INPUT`, `VOID_THERMAL`, `POWER_CAP_CONFOUND`) |
| `2` | `NEEDS_AA_CALIBRATION` | Release gate invoked without an A/A noise-floor calibration record |

### 4.2 Mandatory A/A Calibration & Confound Gating

Before evaluating an AB/BA comparison (evaluated in strict precedence order):
1. **A/A Calibration Gate:** If `AaCalibration` is absent (`None`), evaluation halts immediately with `ConfoundStatus::NeedsAaCalibration` and exit code `2`. A release gate must never emit `StatWin` without a measured noise floor.
2. **Input Validation Gate (`InvalidInput`):** Non-finite (`NaN`/`Inf`) or negative calibration thresholds, empty or mismatched sample/clock lengths, non-positive clocks, or out-of-range `sw_power_cap_pct ∉ [0, 100]` fail closed with `ConfoundStatus::InvalidInput` and exit code `1`.
3. **Thermal / Hardware Slowdown Gate (`VOID_THERMAL`):** If either arm reports thermal or hardware slowdown (`SW_THERMAL`, `HW_THERMAL`, `HW_SLOWDOWN`, `HW_POWER_BRAKE`), the run is voided (`ConfoundStatus::VoidThermal`, exit code `1`).
4. **Power-Cap Residency Imbalance Gate (`POWER_CAP_CONFOUND`):** Intentional power limits (e.g., 300 W or 330 W TDP) are valid when symmetric across arms. A confound is triggered iff per-arm `SW_POWER_CAP` residency differs by at least 15 percentage points:
   $$|\text{sw\_power\_cap\_pct}_A - \text{sw\_power\_cap\_pct}_B| \ge 15.0\;\text{pp} \implies \text{POWER\_CAP\_CONFOUND}$$

### 4.3 Physically Bounded Clock Elasticity

Unconstrained OLS clock regression on small-N runs can extrapolate non-physical slopes from measurement jitter. Clock elasticity is therefore clamped to the physical interval $[0, 1]$:
$$e = \operatorname{clamp}(\text{slope},\; 0.0,\; 1.0)$$
Given fractional raw delta $\delta_{\text{raw}} = \frac{\bar{y}_B}{\bar{y}_A} - 1$ and clock ratio $r = \frac{\bar{f}_B}{\bar{f}_A} > 0$, the clock-adjusted fractional delta is:
$$\delta_{\text{adj}} = \frac{1 + \delta_{\text{raw}}}{r^e} - 1$$
For $e = 0$ (purely memory- or host-bound), clock shifts do not alter $\delta_{\text{raw}}$; for $e = 1$ (linearly clock-scaled), a $+4\%$ clock boost removes a $+4\%$ artificial speedup.

### 4.4 Counterbalanced AB/BA Inference

For $n$ counterbalanced pairs $(a_i, b_i)$ with percentage deltas $d_i = 100 \cdot (b_i - a_i) / a_i$:
- **Wilcoxon Signed-Rank Test (Wilcoxon 1945):** Exact two-sided $p$-value via dynamic programming over signed rank sums for $n \le 40$, and continuity-corrected, tie-variance-adjusted normal approximation for $n > 40$.
- **Deterministic Paired Bootstrap 95% CI:** 2,000 paired resamples using a fixed-seed SplitMix64 generator (`seed: u64`) so CI bounds are bitwise reproducible across platforms.
- **Decision Rule:** Let $\tau = \max(\text{noise\_floor\_pct},\; \text{min\_detectable\_effect\_pct})$.
  - `StatWin` (exit `0`): $\text{CI}_{95,\text{low}} > \tau \land p < 0.05$
  - `Regression` (exit `1`): $\text{CI}_{95,\text{high}} < -\tau \land p < 0.05$
  - `NoChange` (exit `0`): otherwise.

### 4.5 Paired Non-Inferiority Quality Test (Miller 2024)

Given $n = a + b + c + d$ paired prompt evaluations where $a = \text{both\_pass}$, $c = \text{a\_only}$ (baseline passes, candidate fails), $b = \text{b\_only}$ (candidate passes, baseline fails), and $d = \text{both\_fail}$:
$$\hat{\Delta} = \frac{b - c}{n}, \qquad \text{SE}(\hat{\Delta}) = \frac{\sqrt{(b + c) - \frac{(b - c)^2}{n}}}{n}$$
With $z_{0.975} = 1.959963984540054$, the 95% CI in percentage points is $[\Delta_{\text{pp}} - z \cdot \text{SE}_{\text{pp}},\; \Delta_{\text{pp}} + z \cdot \text{SE}_{\text{pp}}]$:
- `NonInferior` iff $\text{CI}_{95,\text{low}} \ge -\text{margin\_pp}$ (for zero discordant pairs, requires $n \ge 30$; otherwise `Inconclusive`)
- `Inferior` iff $\text{CI}_{95,\text{high}} < -\text{margin\_pp}$
- `Inconclusive` otherwise (more prompts required).

### 4.6 Speculative Throughput Decomposition

Speculative decoding throughput separates prompt-dependent acceptance length $\tau$ from hardware step latency $t_{\text{step,ms}}$:
$$\text{tps} = \frac{1000.0 \cdot \tau}{t_{\text{step,ms}}}$$
with loud refusal if $t_{\text{step,ms}} \le 0$ or $\tau \le 0$. Comparing candidate vs baseline yields multiplicative speedup attribution:
$$\frac{\text{tps}_1}{\text{tps}_0} = \underbrace{\left(\frac{\tau_1}{\tau_0}\right)}_{\text{acceptance factor}} \times \underbrace{\left(\frac{t_{\text{step},0}}{t_{\text{step},1}}\right)}_{\text{latency factor}}$$
whose log-shares sum to 100%.

---

## 5. Folded Plackett-Burman Screening (Pillar 4)

For $N \in \{12, 20, 24, 48\}$, $p = N - 1 \in \{11, 19, 23, 47\}$ is prime with $p \equiv 3 \pmod 4$. Paley Type I quadratic-residue construction generates the cyclic first row $c \in \{-1, +1\}^p$ with $c_0 = +1$ and $c_d = \left(\frac{d}{p}\right)$ for $d \in \{1, \dots, p-1\}$. Appending the all-$(-1)$ row produces an $N \times (N-1)$ matrix $X$ satisfying:
$$X^T X = N I_{N-1}, \qquad \mathbf{1}^T X = \mathbf{0}^T$$
Appending the foldover block $-X$ produces a $2N \times k$ resolution-IV design with $X_{\text{fold}}^T X_{\text{fold}} = 2N I_k$ that de-aliases all main effects from two-factor interactions. Main-effect contrasts are estimated as:
$$\hat{\beta}_j = \frac{2}{M} \sum_{i=1}^{M} x_{i,j} y_i$$

---

## 6. Falsification Gates

| Gate ID | Rule | Verification |
| :--- | :--- | :--- |
| `FALSIFY-MR-001` | Missing A/A calibration returns `NeedsAaCalibration` with exit code `2` | `analysis::stats_rigor::tests` |
| `FALSIFY-MR-002` | Clock elasticity strictly clamped to `[0.0, 1.0]` for `-0.5` and `2.5` | `analysis::stats_rigor::tests` |
| `FALSIFY-MR-003` | `+18 pp` `SW_POWER_CAP` imbalance returns `PowerCapConfound` (exit `1`) | `analysis::stats_rigor::tests` |
| `FALSIFY-MR-004` | Thermal throttle flag on either arm returns `VoidThermal` (exit `1`) | `analysis::stats_rigor::tests` |
| `FALSIFY-MR-005` | Null A/A synthetic stream returns `NoChange` (exit `0`) | `analysis::stats_rigor::tests` |
| `FALSIFY-MR-006` | Miller (2024) discordant-pair SE matches closed form to `1e-12` | `analysis::non_inferiority::tests` |
| `FALSIFY-MR-007` | `tps == 1000.0 * tau / t_step_ms` and `t_step_ms <= 0.0` errors loudly | `analysis::non_inferiority::tests` |
| `FALSIFY-MR-008` | `PB12/20/24/48` satisfy `X^T X == N * I` across all columns | `analysis::doe_pb::tests` |
| `FALSIFY-RM-006..008` | Coupled roofline bounds (`p2_dram_ceiling`, `graph_host_ceiling`, `gdn_recurrent_state_bytes`) | `analysis::roofline_coupled::tests` |
