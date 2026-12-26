/-!
# APR GPU Backend Selection, Detection, Greedy Decoding, and JSON Output
Contract: `contracts/aprender/apr-gpu-backend-v1.yaml` (`AGB-INV-001..002`, `AGB-POST-003`, `AGB-INV-005..006`).
`AGB-BND-004` (`cosine_similarity > 0.99`) remains unproved (empirical IEEE-754 kernel parity).
-/
namespace ProvableContracts.Theorems.Inference.AprGpuBackend
inductive BackendFlag where | none | cpu | gpu | cuda | wgpu | metal deriving DecidableEq, Repr
inductive Wanted where | cpu | gpu | auto deriving DecidableEq, Repr
inductive ExecDevice where | cpu | gpu deriving DecidableEq, Repr
inductive BackendError where | ok (dev : ExecDevice) | errBackendUnavailable deriving DecidableEq, Repr
inductive StdoutDoc where | jsonObj (usedGpu : Bool) (tokens : Nat) | textLine (hasBanner : Bool) (body : String) deriving DecidableEq, Repr
structure CliFlags where
  noGpu : Bool
  gpu : Bool
  backend : BackendFlag
  layersWantAccel : Bool
  deriving DecidableEq
def wanted (f : CliFlags) : Wanted :=
  if f.noGpu then .cpu else match f.backend with
    | .cpu => .cpu | .gpu | .cuda | .wgpu | .metal => .gpu
    | .none => if f.gpu || f.layersWantAccel then .gpu else .auto
def selectBackend (f : CliFlags) (gpuAvail : Bool) : BackendError :=
  match wanted f with | .cpu => .ok .cpu | .gpu => if gpuAvail then .ok .gpu else .errBackendUnavailable | .auto => if gpuAvail then .ok .gpu else .ok .cpu
def gpuAllocBytes (res : BackendError) (n : Nat) : Nat := match res with | .ok .gpu => n | _ => 0
def runAfterGpuAttempt (f : CliFlags) (gpuAvail : Bool) : Nat × Nat :=
  match selectBackend f gpuAvail with | .ok .gpu => (0, 0) | .ok .cpu => (0, 1) | .errBackendUnavailable => (14, 0)
/-- `AGB-INV-001` & `AGB-INV-006`: direct `CliFlags` dispatch (`--no-gpu`, `--backend cpu`, forced GPU,
    default auto), zero GPU alloc on CPU, and quantified `(exitCode=14, cpuForwards=0)` on forced-GPU refusal. -/
theorem backend_selection_sound (f : CliFlags) (gpuAvail : Bool) (n : Nat) :
    ((f.noGpu = true ∨ f.backend = .cpu) → wanted f = .cpu ∧ selectBackend f gpuAvail = .ok .cpu ∧ gpuAllocBytes (selectBackend f gpuAvail) n = 0) ∧
    (f.noGpu = false → (f.backend = .gpu ∨ f.backend = .cuda ∨ f.backend = .wgpu ∨ f.backend = .metal ∨ (f.backend = .none ∧ (f.gpu = true ∨ f.layersWantAccel = true))) →
      wanted f = .gpu ∧ selectBackend f true = .ok .gpu ∧ selectBackend f false = .errBackendUnavailable ∧ runAfterGpuAttempt f false = (14, 0)) ∧
    (f.noGpu = false → f.backend = .none → f.gpu = false → f.layersWantAccel = false →
      wanted f = .auto ∧ selectBackend f true = .ok .gpu ∧ selectBackend f false = .ok .cpu ∧ runAfterGpuAttempt f false = (0, 1)) := by
  cases f with | mk noGpu gpu backend layers =>
    refine ⟨fun h => ?_, fun hng hf => ?_, fun hng hb hg hl => ?_⟩
    · rcases h with rfl | rfl
      · simp [wanted, selectBackend, gpuAllocBytes]
      · cases noGpu <;> simp [wanted, selectBackend, gpuAllocBytes]
    · subst hng; rcases hf with rfl | rfl | rfl | rfl | ⟨rfl, rfl | rfl⟩ <;> simp [wanted, selectBackend, runAfterGpuAttempt]
    · subst hng; subst hb; subst hg; subst hl; simp [wanted, selectBackend, runAfterGpuAttempt]
def healthComputeMode : ExecDevice → ExecDevice | .gpu => .gpu | .cpu => .cpu
def jsonUsedGpu : ExecDevice → Bool | .gpu => true | .cpu => false
def emitStdout (isJson : Bool) (dev : ExecDevice) (tokens : Nat) (body : String) : StdoutDoc :=
  if isJson then .jsonObj (jsonUsedGpu dev) tokens else .textLine true body
def isValidJsonDoc : StdoutDoc → Bool | .jsonObj _ _ => true | .textLine _ _ => false
def jsonDocUsedGpu : StdoutDoc → Option Bool | .jsonObj g _ => some g | .textLine _ _ => none
/-- `AGB-INV-002` & `AGB-INV-005`: reported `compute_mode`/`used_gpu` match execution device,
    and `--json` emits valid structured JSON whose `used_gpu` matches `dev`. -/
theorem gpu_detection_and_json_sound (d : ExecDevice) (tokens : Nat) (body : String) :
    ((healthComputeMode d == .gpu) = jsonUsedGpu d ∧ (d = .gpu ↔ jsonUsedGpu d = true) ∧
      (d = .cpu ↔ healthComputeMode d = .cpu)) ∧
    (isValidJsonDoc (emitStdout true d tokens body) = true ∧
      jsonDocUsedGpu (emitStdout true d tokens body) = some (jsonUsedGpu d)) := by
  cases d <;> simp [healthComputeMode, jsonUsedGpu, emitStdout, isValidJsonDoc, jsonDocUsedGpu]
def argmaxAux (bestIdx : Nat) (bestVal : Int) (idx : Nat) : List Int → Nat
  | [] => bestIdx
  | x :: xs => if bestVal ≤ x then argmaxAux idx x (idx + 1) xs else argmaxAux bestIdx bestVal (idx + 1) xs
def greedyArgmax : List Int → Nat | [] => 0 | x :: xs => argmaxAux 0 x 1 xs
def greedyDecode (maxTokens : Nat) (logitsOf : List Nat → List Int) (isStop : Nat → Bool) (acc : List Nat) : List Nat :=
  match maxTokens with | 0 => acc | k + 1 => match logitsOf acc with
    | [] => acc | logits => let tok := greedyArgmax logits; if isStop tok then acc else greedyDecode k logitsOf isStop (acc ++ [tok])
/-- `AGB-POST-003`: greedy argmax is in-bounds and optimal; decode emits ≥ 1 token iff budget/logits/non-EOS. -/
theorem generationTemperatureZero_sound (maxTokens : Nat) (logitsOf : List Nat → List Int) (isStop : Nat → Bool) :
    (∀ (logits : List Int), logits ≠ [] →
      ∃ hlt : greedyArgmax logits < logits.length,
        ∀ (j : Nat) (hj : j < logits.length), logits[j]'hj ≤ logits[greedyArgmax logits]'hlt) ∧
    (1 ≤ maxTokens → logitsOf [] ≠ [] → isStop (greedyArgmax (logitsOf [])) = false →
      1 ≤ (greedyDecode maxTokens logitsOf isStop []).length) ∧
    ((greedyDecode 0 logitsOf isStop []).length = 0 ∧
      (∀ k, logitsOf [] = [] → (greedyDecode (k + 1) logitsOf isStop []).length = 0) ∧
      (∀ k, isStop (greedyArgmax (logitsOf [])) = true → (greedyDecode (k + 1) logitsOf isStop []).length = 0)) := by
  have hAux : ∀ (xs pref : List Int) (bi : Nat) (bv : Int) (hb : bi < pref.length), pref[bi]'hb = bv →
      (∀ j (hj : j < pref.length), pref[j]'hj ≤ bv) →
      ∃ hlt : argmaxAux bi bv pref.length xs < (pref ++ xs).length,
        ∀ j (hj : j < (pref ++ xs).length), (pref ++ xs)[j]'hj ≤ (pref ++ xs)[argmaxAux bi bv pref.length xs]'hlt := by
    intro xs; induction xs with
    | nil => intro pref bi bv hb hv hm; exact ⟨by simpa [argmaxAux] using hb, fun j hj => by simpa [argmaxAux, hv] using hm j (by simpa using hj)⟩
    | cons x rest ih =>
      intro pref bi bv hb hv hm
      have heq : pref ++ x :: rest = (pref ++ [x]) ++ rest := by simp
      simp only [argmaxAux]; rw [heq]; split
      · rename_i hle
        simpa [List.length_append] using ih (pref ++ [x]) pref.length x (by simp) (by simp) (fun j hj => by
          by_cases hjp : j < pref.length
          · rw [List.getElem_append_left hjp]; exact Int.le_trans (hm j hjp) hle
          · have hje : j = pref.length := by simp at hj; omega
            subst hje; simp)
      · rename_i hgt
        simpa [List.length_append] using ih (pref ++ [x]) bi bv (by simp; omega) (by rw [List.getElem_append_left hb]; exact hv) (fun j hj => by
          by_cases hjp : j < pref.length
          · rw [List.getElem_append_left hjp]; exact hm j hjp
          · have hje : j = pref.length := by simp at hj; omega
            subst hje; simp; omega)
  have hLen : ∀ k acc, acc.length ≤ (greedyDecode k logitsOf isStop acc).length := by
    intro k; induction k with
    | zero => intro acc; exact Nat.le_refl _
    | succ k ih =>
      intro acc; simp only [greedyDecode]; cases logitsOf acc with
      | nil => exact Nat.le_refl _
      | cons x xs => dsimp only; split; · exact Nat.le_refl _
                     · exact Nat.le_trans (by simp) (ih (acc ++ [greedyArgmax (x :: xs)]))
  refine ⟨fun logits hne => ?_, fun hmax hne hstop => ?_, rfl, fun k h => by simp [greedyDecode, h], fun k h => ?_⟩
  · cases logits with
    | nil => contradiction
    | cons x xs =>
      simpa [greedyArgmax] using hAux xs [x] 0 x (by simp) (by simp) (fun j hj => by
        have hj0 : j = 0 := by simp at hj; omega
        subst hj0; simp)
  · cases maxTokens with
    | zero => omega
    | succ k => cases hL : logitsOf [] with
      | nil => exact False.elim (hne hL)
      | cons x xs =>
        simp only [greedyDecode, hL]; rw [hL] at hstop
        simp only [hstop, Bool.false_eq_true, ↓reduceIte, List.nil_append]
        exact hLen k [greedyArgmax (x :: xs)]
  · cases hL : logitsOf [] with | nil => simp [greedyDecode, hL] | cons x xs => simp only [greedyDecode, hL]; rw [hL] at h; simp [h]
end ProvableContracts.Theorems.Inference.AprGpuBackend
