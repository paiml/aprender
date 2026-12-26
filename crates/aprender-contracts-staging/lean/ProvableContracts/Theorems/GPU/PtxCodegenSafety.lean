/-!
# PTX Codegen Safety (`contracts/trueno/ptx-codegen-safety-v1.yaml`)
Pure Lean 4 core formalization of `PCSE2D1-INV-001`, `PCSE2D1-BND-002`, and `PCSE2D1-INV-003`
aligned with `ptx/builder/ptx_module.rs::PtxModule::emit` and `launch_budget.rs::validate_launch`.
-/
namespace ProvableContracts.Theorems.GPU.PtxCodegenSafety
inductive PtxDirective where
  | version (major minor : Nat) | target (sm : Nat) | addressSize (bits : Nat) | entry (name : String)
  deriving DecidableEq, Repr
def PtxDirective.isTarget : PtxDirective → Bool | .target _ => true | _ => false
structure PtxModule where
  verMajor : Nat
  verMinor : Nat
  targetSm : Nat
  body : List PtxDirective
  deriving DecidableEq, Repr
def emitModule (m : PtxModule) : List PtxDirective :=
  [.version m.verMajor m.verMinor, .target m.targetSm, .addressSize 64] ++ m.body
/-- `PCSE2D1-INV-001`: emitted header has `.version`, unique `.target sm`, `.address_size 64`, no hardcoded `sm_70`. -/
theorem TargetDirectivePresent (m : PtxModule) (hBody : ∀ d ∈ m.body, d.isTarget = false) :
    .version m.verMajor m.verMinor ∈ emitModule m ∧ .target m.targetSm ∈ emitModule m ∧
    .addressSize 64 ∈ emitModule m ∧ (emitModule m).countP PtxDirective.isTarget = 1 ∧
    (∀ sm', .target sm' ∈ emitModule m ↔ sm' = m.targetSm) ∧
    (m.targetSm ≠ 70 → .target 70 ∉ emitModule m) := by
  have hCountZ : ∀ l : List PtxDirective, (∀ d ∈ l, d.isTarget = false) → l.countP PtxDirective.isTarget = 0 := by
    intro l; induction l with
    | nil => intro _; rfl
    | cons x xs ih =>
      intro h; have hx := h x (List.mem_cons_self ..)
      simp [hx, ih fun y hy => h y (List.mem_cons_of_mem x hy)]
  have hNoBody : ∀ sm', .target sm' ∉ m.body := fun sm' hm => by
    have h := hBody (.target sm') hm; simp [PtxDirective.isTarget] at h
  have hCount : (emitModule m).countP PtxDirective.isTarget = 1 := by
    simp [emitModule, PtxDirective.isTarget, hCountZ m.body hBody]
  have hIff : ∀ sm', .target sm' ∈ emitModule m ↔ sm' = m.targetSm := fun sm' =>
    ⟨fun hm => by simp [emitModule] at hm; rcases hm with h | h; exact h; exact False.elim (hNoBody sm' h),
     fun h => by subst h; simp [emitModule]⟩
  exact ⟨by simp [emitModule], by simp [emitModule], by simp [emitModule], hCount, hIff,
    fun hNe h70 => hNe ((hIff 70).mp h70).symm⟩
structure KernelAttributes where
  maxThreadsPerBlock : Nat
  numRegs : Nat
  staticSharedBytes : Nat
  localBytes : Nat
  deriving DecidableEq, Repr
structure DeviceLimits where
  maxThreadsPerBlock : Nat
  maxSharedPerBlock : Nat
  maxRegsPerBlock : Nat
  warpSize : Nat
  deriving DecidableEq, Repr
inductive LaunchBudgetViolation where
  | zeroBlockSize
  | blockExceedsKernelMax (requested kernelMax : Nat)
  | blockExceedsDeviceMax (requested deviceMax : Nat)
  | sharedMemoryExceeded (staticBytes dynamicBytes total deviceMax : Nat)
  | registerBudgetExceeded (numRegs blockSize total deviceMax : Nat)
  deriving DecidableEq, Repr
def validateLaunch (attrs : KernelAttributes) (limits : DeviceLimits)
    (blockSize dynamicSharedBytes : Nat) : Except LaunchBudgetViolation Unit :=
  if blockSize = 0 then .error .zeroBlockSize
  else if blockSize > attrs.maxThreadsPerBlock then .error (.blockExceedsKernelMax blockSize attrs.maxThreadsPerBlock)
  else if blockSize > limits.maxThreadsPerBlock then .error (.blockExceedsDeviceMax blockSize limits.maxThreadsPerBlock)
  else if attrs.staticSharedBytes + dynamicSharedBytes > limits.maxSharedPerBlock then
    .error (.sharedMemoryExceeded attrs.staticSharedBytes dynamicSharedBytes
      (attrs.staticSharedBytes + dynamicSharedBytes) limits.maxSharedPerBlock)
  else if attrs.numRegs * blockSize > limits.maxRegsPerBlock then
    .error (.registerBudgetExceeded attrs.numRegs blockSize (attrs.numRegs * blockSize) limits.maxRegsPerBlock)
  else .ok ()
/-- `PCSE2D1-BND-002`: exact acceptance iff, kernel-max priority, `numRegs ≤ 255` whenever
    `maxRegsPerBlock < 256 * blockSize`, and boundary witness that `validateLaunch` alone accepts
    `numRegs = 256` at `blockSize = 256, maxRegsPerBlock = 65536`. -/
theorem RegisterBudget (attrs : KernelAttributes) (limits : DeviceLimits)
    (blockSize dynamicSharedBytes : Nat) :
    (validateLaunch attrs limits blockSize dynamicSharedBytes = .ok () ↔
      0 < blockSize ∧ blockSize ≤ Nat.min attrs.maxThreadsPerBlock limits.maxThreadsPerBlock ∧
      attrs.staticSharedBytes + dynamicSharedBytes ≤ limits.maxSharedPerBlock ∧
      attrs.numRegs * blockSize ≤ limits.maxRegsPerBlock) ∧
    (0 < blockSize → blockSize > attrs.maxThreadsPerBlock →
      validateLaunch attrs limits blockSize dynamicSharedBytes =
        .error (.blockExceedsKernelMax blockSize attrs.maxThreadsPerBlock)) ∧
    (validateLaunch attrs limits blockSize dynamicSharedBytes = .ok () →
      limits.maxRegsPerBlock < 256 * blockSize → attrs.numRegs ≤ 255) ∧
    (validateLaunch ⟨1024, 256, 0, 0⟩ ⟨1024, 49152, 65536, 32⟩ 256 0 = .ok ()) := by
  have hIff : validateLaunch attrs limits blockSize dynamicSharedBytes = .ok () ↔
      0 < blockSize ∧ blockSize ≤ Nat.min attrs.maxThreadsPerBlock limits.maxThreadsPerBlock ∧
      attrs.staticSharedBytes + dynamicSharedBytes ≤ limits.maxSharedPerBlock ∧
      attrs.numRegs * blockSize ≤ limits.maxRegsPerBlock := by
    unfold validateLaunch; simp only [Nat.le_min]; repeat (split; · simp; omega)
    simp; omega
  refine ⟨hIff, ?_, ?_, rfl⟩
  · intro hPos hExc
    unfold validateLaunch
    have hNe : blockSize ≠ 0 := by omega
    simp [hNe, hExc]
  · intro hOk hFile
    have hRegs := (hIff.mp hOk).2.2.2
    match Nat.lt_or_ge attrs.numRegs 256 with
    | .inl hLt => exact Nat.le_of_lt_succ hLt
    | .inr hGe => have := Nat.mul_le_mul_right blockSize hGe; omega
inductive PtxOpcodeClass where | base | dp4a | wmma | cpAsync | mmaSp deriving DecidableEq, Repr
def minSm : PtxOpcodeClass → Nat | .base => 50 | .dp4a => 61 | .wmma => 70 | .cpAsync => 80 | .mmaSp => 80
def opcodeValidFor (targetSm : Nat) (op : PtxOpcodeClass) : Bool := decide (minSm op ≤ targetSm)
def streamValidFor (targetSm : Nat) (ops : List PtxOpcodeClass) : Bool := ops.all (opcodeValidFor targetSm)
/-- `PCSE2D1-INV-003`: SM-gate validity (`dp4a ≥ 61`, `wmma ≥ 70`, `cp.async`/`mma.sp ≥ 80`). -/
theorem InstructionValidity (targetSm : Nat) (ops : List PtxOpcodeClass) :
    (streamValidFor targetSm ops = true ↔ ∀ op ∈ ops, minSm op ≤ targetSm) ∧
    (∀ op ∈ ops, targetSm < minSm op → streamValidFor targetSm ops = false) ∧
    (streamValidFor 70 ops = true → .cpAsync ∉ ops ∧ .mmaSp ∉ ops) ∧
    (opcodeValidFor 50 .dp4a = false ∧ opcodeValidFor 61 .wmma = false ∧
     opcodeValidFor 70 .cpAsync = false ∧ opcodeValidFor 70 .mmaSp = false) := by
  have hIff : streamValidFor targetSm ops = true ↔ ∀ op ∈ ops, minSm op ≤ targetSm := by
    simp [streamValidFor, opcodeValidFor]
  refine ⟨hIff, fun op hm hLt => ?_, fun h70 => ?_, rfl, rfl, rfl, rfl⟩
  · cases h : streamValidFor targetSm ops with
    | false => rfl | true => have := (hIff.mp h) op hm; omega
  · have hAll : ∀ op ∈ ops, minSm op ≤ 70 := by simpa [streamValidFor, opcodeValidFor] using h70
    exact ⟨fun h => by have := hAll .cpAsync h; simp [minSm] at this,
           fun h => by have := hAll .mmaSp h; simp [minSm] at this⟩
end ProvableContracts.Theorems.GPU.PtxCodegenSafety
