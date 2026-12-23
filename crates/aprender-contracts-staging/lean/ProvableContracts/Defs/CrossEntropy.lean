module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import ProvableContracts.Basic
public import ProvableContracts.Defs.Softmax

@[expose] public section

/-!
# Cross-Entropy Definitions

Mathematical definitions of log-softmax and cross-entropy loss,
matching the `cross-entropy-kernel-v1.yaml` contract equations.

## References

- Shannon (1948) A Mathematical Theory of Communication
- Milakov & Gimelshein (2018) Online normalizer calculation for softmax
-/

namespace ProvableContracts.CrossEntropy

open Real Finset

/-- Log-softmax: log(exp(xᵢ)/Z) = xᵢ - log(Z). -/
noncomputable def log_softmax {n : ℕ} (x : RVec n) (i : Fin n) : ℝ :=
  x i - Real.log (univ.sum (fun j => Real.exp (x j)))

/-- Cross-entropy loss: CE(t, x) = -Σᵢ tᵢ · log_softmax(x)ᵢ. -/
noncomputable def cross_entropy {n : ℕ} (targets : RVec n) (logits : RVec n) : ℝ :=
  -(univ.sum (fun i => targets i * log_softmax logits i))

end ProvableContracts.CrossEntropy
