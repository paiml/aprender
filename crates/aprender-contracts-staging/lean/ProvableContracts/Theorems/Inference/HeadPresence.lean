import Mathlib.Tactic

/-!
# Asking whether the output head is there without decoding it

The loader of `crates/aprender-serve/src/apr_transformer/embedding.rs` decoded the whole
`lm_head.weight` (or `output.weight`) matrix to learn whether the file has it. It now asks for the
raw bytes. `get_f32` is `raw_bytes` followed by the decoding: `raw name` is the listed tensor if it
lies inside the file, `decode` turns its bytes into numbers.

Not here: a decoding that stops the program. Before, that stopped the check too.
-/

namespace ProvableContracts.HeadPresence

variable {N B D : Type*}

/-- What `get_f32` gives -/
def decoded (raw : N → Option B) (decode : N → B → D) (name : N) : Option D :=
  (raw name).map (decode name)

/-- The check asks each of the two names in turn, and the answer is the same -/
theorem same_answer (raw : N → Option B) (decode : N → B → D) (names : List N) :
    names.any (fun n => (raw n).isSome) = names.any (fun n => (decoded raw decode n).isSome) := by
  simp [decoded]

end ProvableContracts.HeadPresence
