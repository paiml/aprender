import Mathlib.Algebra.Group.Nat.Defs
import Mathlib.Tactic.Ring

/-!
# Shapes of the Qwen2.5-Coder-0.5B weights

`TransformerConfig::qwen2_0_5b` (`crates/aprender-train/src/transformer/config.rs`) holds the sizes of
the model. The shapes are not stored; they follow from the config:

* `TransformerConfig::head_dim` and `q_dim` in the same file,
* `kv_hidden = num_kv_heads * head_dim()` in `Transformer::validate_weight_shapes` (`model.rs`) and
  `MultiHeadAttention::from_params` (`attention.rs`),
* `matmul_nt(x, w, seq, in, out)` reads a weight as `out` rows of `in` values. `FeedForward::forward`
  (`feedforward.rs`) calls it with `in = hidden, out = intermediate` for gate and up, and the other way
  round for down.

A loaded tensor is a flat run of numbers, and the loader compares its length only.
-/

namespace ProvableContracts.Training.Qwen2WeightShapes

/-- The fields of `TransformerConfig` that decide the shapes. -/
structure Config where
  hidden : ℕ
  heads : ℕ
  kvHeads : ℕ
  intermediate : ℕ
  headDimOverride : Option ℕ

/-- `TransformerConfig::qwen2_0_5b`. -/
def qwen2_0_5b : Config := ⟨896, 14, 2, 4864, none⟩

namespace Config

variable (c : Config)

/-- `TransformerConfig::head_dim`. -/
def headDim : ℕ := c.headDimOverride.getD (c.hidden / c.heads)

/-- `TransformerConfig::q_dim`. -/
def qDim : ℕ := c.heads * c.headDim

/-- `kv_hidden`. -/
def kvDim : ℕ := c.kvHeads * c.headDim

/-- Rows and columns of a weight, as `matmul_nt` reads it: outputs, inputs. -/
def qShape : ℕ × ℕ := (c.qDim, c.hidden)
def kvShape : ℕ × ℕ := (c.kvDim, c.hidden)
def gateShape : ℕ × ℕ := (c.intermediate, c.hidden)
def upShape : ℕ × ℕ := (c.intermediate, c.hidden)
def downShape : ℕ × ℕ := (c.hidden, c.intermediate)

end Config

/-- The check of the loader: the number of values is right. -/
def loaderAccepts (shape : ℕ × ℕ) (len : ℕ) : Prop := len = shape.1 * shape.2

/-- When the Q projection is square: exactly if the heads fill the hidden size. -/
theorem q_square_iff (c : Config) (h : c.headDimOverride = none) :
    c.qShape.1 = c.qShape.2 ↔ c.heads ∣ c.hidden := by
  simp only [Config.qShape, Config.qDim, Config.headDim, h, Option.getD_none]
  exact ⟨fun e => ⟨_, e.symm⟩, Nat.mul_div_cancel'⟩

-- Status: proved
/-- **The Q projection of this model is square**, 896 × 896, because 14 heads divide 896. -/
theorem qwen2_q_projection_square :
    qwen2_0_5b.qShape.1 = qwen2_0_5b.qShape.2 ∧ qwen2_0_5b.qShape = (896, 896) :=
  ⟨(q_square_iff qwen2_0_5b rfl).mpr (by decide), by decide⟩

-- Status: proved
/-- **Seven query heads share one key/value head**, with nothing left over, and the K and V weights
have a seventh of the rows of the Q weight. -/
theorem qwen2_gqa_ratio_seven :
    qwen2_0_5b.heads / qwen2_0_5b.kvHeads = 7 ∧ qwen2_0_5b.heads % qwen2_0_5b.kvHeads = 0 ∧
      qwen2_0_5b.kvShape = (128, 896) ∧ qwen2_0_5b.qShape.1 = 7 * qwen2_0_5b.kvShape.1 := by
  decide

-- Status: proved
/-- **Gate and up weights have the shape [4864, 896]**, and the loader takes exactly the tensors with
that many values. -/
theorem qwen2_gate_up_shape :
    qwen2_0_5b.gateShape = (4864, 896) ∧ qwen2_0_5b.upShape = (4864, 896) ∧
      ∀ len, loaderAccepts qwen2_0_5b.gateShape len ↔ len = 4864 * 896 :=
  ⟨rfl, rfl, fun _ => Iff.rfl⟩

-- Status: proved
/-- **The down weight has the shape [896, 4864]**, and the loader takes exactly the tensors with that
many values. -/
theorem qwen2_down_shape :
    qwen2_0_5b.downShape = (896, 4864) ∧
      ∀ len, loaderAccepts qwen2_0_5b.downShape len ↔ len = 896 * 4864 :=
  ⟨rfl, fun _ => Iff.rfl⟩

/-- **What the loader cannot see.** A gate weight in the place of the down weight passes the check of
the loader, for every config. The tensor name alone keeps the two apart. -/
theorem loader_blind_to_transpose (c : Config) (len : ℕ) :
    loaderAccepts c.gateShape len ↔ loaderAccepts c.downShape len := by
  simp only [loaderAccepts, Config.gateShape, Config.downShape, Nat.mul_comm]

end ProvableContracts.Training.Qwen2WeightShapes
