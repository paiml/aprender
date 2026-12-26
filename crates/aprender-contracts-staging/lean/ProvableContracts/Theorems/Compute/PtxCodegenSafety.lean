/-!
# PTX Codegen Safety Contract Theorems (`ptx-codegen-safety-v1.yaml`)

Discharges `PCSE2D1-INV-001`, `PCSE2D1-BND-002`, and `PCSE2D1-INV-003` in pure Lean 4 core.

## Rust `model_of` Targets
- `trueno_gpu::kernels::Kernel::emit_ptx_for_target` (`crates/aprender-gpu/src/kernels/mod.rs`)
- `trueno_gpu::ptx::builder::PtxModule::emit` (`crates/aprender-gpu/src/ptx/builder/ptx_module.rs`)
- `trueno_gpu::launch_budget::validate_launch` (`crates/aprender-gpu/src/launch_budget.rs`)

## Not Proved
- String formatting of PTX assembly, `cuModuleLoadDataEx` driver acceptance, hardware
  `cuDeviceGetAttribute` / occupancy queries, and `u32` saturating overflow beyond `Nat`.
-/

namespace ProvableContracts.Theorems.Compute.PtxCodegenSafety

/-- Supported SM targets from `contracts/trueno/ptx-codegen-safety-v1.yaml`. -/
def supportedTargets : List Nat := [70, 75, 80, 86, 87, 89, 90, 100, 120, 121]

/-- PTX instruction classes gated by minimum SM compute capability. -/
inductive PtxOpcode where
  | base | dp4a | wmma | cpAsync | mmaSp
  deriving DecidableEq, Repr

/-- Minimum SM compute capability required for each PTX instruction class. -/
def minSm : PtxOpcode → Nat
  | .base => 50 | .dp4a => 61 | .wmma => 70 | .cpAsync => 80 | .mmaSp => 80

abbrev opcodeValidFor (sm : Nat) (op : PtxOpcode) : Prop := minSm op ≤ sm
def streamValidFor (sm : Nat) (ops : List PtxOpcode) : Prop := ∀ op ∈ ops, opcodeValidFor sm op

/-- A kernel entry pairing its identifier with its emitted PTX opcode stream. -/
structure KernelSpec where
  id : Nat
  ops : List PtxOpcode
  deriving DecidableEq, Repr

/-- PTX module header directives and kernel entries emitted by `PtxModule::emit`. -/
inductive PtxDirective where
  | version (major minor : Nat)
  | target (sm : Nat)
  | addressSize (bits : Nat)
  | kernelBody (k : KernelSpec)
  deriving DecidableEq, Repr

/-- PTX ISA version selection matching `ptx_version_for_target` (`sm >= 100` -> `8.8`, else `8.0`). -/
def ptxVersionForTarget (sm : Nat) : Nat × Nat :=
  if sm ≥ 100 then (8, 8) else (8, 0)

/-- Fail-closed target-validated PTX module emitter modeling `emit_ptx_for_target`. -/
def emitModuleForTarget (sm : Nat) (kernels : List KernelSpec) : Option (List PtxDirective) :=
  if sm ∈ supportedTargets then
    let (maj, min) := ptxVersionForTarget sm
    some ([.version maj min, .target sm, .addressSize 64] ++ kernels.map PtxDirective.kernelBody)
  else
    none

/-- Fail-closed module validator: accepts iff `sm` is supported and every kernel opcode is valid
    for `sm` (never silently drops unsupported instructions). -/
def validateModule (sm : Nat) (kernels : List KernelSpec) : Option (List PtxDirective) :=
  if kernels.all (fun k => k.ops.all (fun op => decide (minSm op ≤ sm))) then
    emitModuleForTarget sm kernels
  else
    none

/-- Compiled kernel resource attributes (`launch_budget::KernelAttributes`). -/
structure KernelAttributes where
  maxThreadsPerBlock : Nat
  numRegs : Nat
  staticSharedBytes : Nat
  deriving DecidableEq, Repr

/-- Queried device limits (`launch_budget::DeviceLimits`). -/
structure DeviceLimits where
  maxThreadsPerBlock : Nat
  maxSharedPerBlock : Nat
  maxRegsPerBlock : Nat
  deriving DecidableEq, Repr

/-- Hardware per-thread PTX register ceiling (`PCSE2D1-BND-002`). -/
def maxRegsPerThread : Nat := 255

/-- Launch-budget validator enforcing block, shared-memory, per-block, and per-thread (`<= 255`)
    register limits (`launch_budget::validate_launch`). -/
def validateLaunch (attrs : KernelAttributes) (limits : DeviceLimits)
    (blockSize dynShared : Nat) : Bool :=
  decide (0 < blockSize) && decide (blockSize ≤ attrs.maxThreadsPerBlock) &&
  decide (blockSize ≤ limits.maxThreadsPerBlock) &&
  decide (attrs.staticSharedBytes + dynShared ≤ limits.maxSharedPerBlock) &&
  decide (attrs.numRegs ≤ maxRegsPerThread) &&
  decide (attrs.numRegs * blockSize ≤ limits.maxRegsPerBlock)

private theorem validateLaunch_iff (attrs : KernelAttributes) (limits : DeviceLimits)
    (blockSize dynShared : Nat) :
    validateLaunch attrs limits blockSize dynShared = true ↔
      0 < blockSize ∧ blockSize ≤ attrs.maxThreadsPerBlock ∧
      blockSize ≤ limits.maxThreadsPerBlock ∧
      attrs.staticSharedBytes + dynShared ≤ limits.maxSharedPerBlock ∧
      attrs.numRegs ≤ 255 ∧ attrs.numRegs * blockSize ≤ limits.maxRegsPerBlock := by
  simp [validateLaunch, maxRegsPerThread, Bool.and_eq_true, decide_eq_true_eq, and_assoc]

/-- `PCSE2D1-INV-001` & `equations.target_directive_present`: supported `sm` emits exact header
    prefix `.version maj min :: .target sm :: .addressSize 64 :: rest` matching
    `ptxVersionForTarget` with unique `.target sm`; unsupported targets fail closed (`none`). -/
theorem ptx_target_directive_present (sm : Nat) (kernels : List KernelSpec) :
    (sm ∈ supportedTargets →
      ∃ maj min rest,
        emitModuleForTarget sm kernels =
          some (.version maj min :: .target sm :: .addressSize 64 :: rest) ∧
        (sm ≥ 100 → (maj, min) = (8, 8)) ∧ (sm < 100 → (maj, min) = (8, 0)) ∧
        (.version maj min :: .target sm :: .addressSize 64 :: rest).count (.target sm) = 1) ∧
    (sm ∉ supportedTargets → emitModuleForTarget sm kernels = none) := by
  constructor
  · intro hsup
    refine ⟨(ptxVersionForTarget sm).1, (ptxVersionForTarget sm).2,
      kernels.map PtxDirective.kernelBody, by simp [emitModuleForTarget, hsup],
      fun hge => by simp [ptxVersionForTarget, hge],
      fun hlt => by have hng : ¬ sm ≥ 100 := Nat.not_le.mpr hlt; simp [ptxVersionForTarget, hng], ?_⟩
    have hnot : PtxDirective.target sm ∉ kernels.map PtxDirective.kernelBody := by
      intro hmem; rcases List.mem_map.mp hmem with ⟨_, _, heq⟩; cases heq
    simp only [List.count_cons, List.count_eq_zero.mpr hnot, beq_self_eq_true]
    have h1 : (PtxDirective.version (ptxVersionForTarget sm).1 (ptxVersionForTarget sm).2 ==
        PtxDirective.target sm) = false := beq_false_of_ne (by intro h; cases h)
    have h2 : (PtxDirective.addressSize 64 == PtxDirective.target sm) = false :=
      beq_false_of_ne (by intro h; cases h)
    simp [h1, h2]
  · intro hnsup; simp [emitModuleForTarget, hnsup]

/-- `PCSE2D1-BND-002` & `equations.register_budget`: accepted launches satisfy all block, device,
    shared-memory, per-block, and per-thread (`numRegs ≤ 255`) bounds; `numRegs > 255` fails
    closed unconditionally on every block size. -/
theorem ptx_register_budget_valid (attrs : KernelAttributes) (limits : DeviceLimits)
    (blockSize dynShared : Nat) :
    (validateLaunch attrs limits blockSize dynShared = true →
      0 < blockSize ∧ blockSize ≤ attrs.maxThreadsPerBlock ∧
      blockSize ≤ limits.maxThreadsPerBlock ∧
      attrs.staticSharedBytes + dynShared ≤ limits.maxSharedPerBlock ∧
      attrs.numRegs ≤ 255 ∧ attrs.numRegs * blockSize ≤ limits.maxRegsPerBlock) ∧
    (255 < attrs.numRegs → validateLaunch attrs limits blockSize dynShared = false) := by
  constructor
  · exact (validateLaunch_iff attrs limits blockSize dynShared).mp
  · intro hgt
    cases h : validateLaunch attrs limits blockSize dynShared
    · rfl
    · have hle := ((validateLaunch_iff attrs limits blockSize dynShared).mp h).2.2.2.2.1; omega

/-- `PCSE2D1-INV-003` & `equations.instruction_validity`: fail-closed `validateModule` accepts
    iff `sm` is supported and all kernel opcodes are valid for `sm`, validity is monotone in `sm`,
    and `cp.async`/`mma.sp` fail on `sm_70` while `dp4a` fails on `sm_50`. -/
theorem ptx_instruction_validity (sm₁ sm₂ : Nat) (kernels : List KernelSpec)
    (ptx : List PtxDirective) :
    (validateModule sm₁ kernels = some ptx ↔
      sm₁ ∈ supportedTargets ∧ (∀ k ∈ kernels, streamValidFor sm₁ k.ops) ∧
      emitModuleForTarget sm₁ kernels = some ptx) ∧
    (sm₁ ≤ sm₂ → (∀ k ∈ kernels, streamValidFor sm₁ k.ops) →
      ∀ k ∈ kernels, streamValidFor sm₂ k.ops) ∧
    ¬ opcodeValidFor 70 .cpAsync ∧ ¬ opcodeValidFor 70 .mmaSp ∧ ¬ opcodeValidFor 50 .dp4a := by
  refine ⟨?_, fun hle hv k hk op hop => Nat.le_trans (hv k hk op hop) hle,
    by decide, by decide, by decide⟩
  constructor
  · intro hval
    unfold validateModule at hval
    split at hval
    · rename_i hall
      have hsup : sm₁ ∈ supportedTargets := by
        unfold emitModuleForTarget at hval; split at hval <;> simp_all
      refine ⟨hsup, fun k hk op hop => ?_, hval⟩
      exact of_decide_eq_true ((List.all_eq_true.mp ((List.all_eq_true.mp hall) k hk)) op hop)
    · simp at hval
  · rintro ⟨_, hvalid, hemit⟩
    have hall : kernels.all (fun k => k.ops.all (fun op => decide (minSm op ≤ sm₁))) = true := by
      rw [List.all_eq_true]; intro k hk; rw [List.all_eq_true]; intro op hop
      exact decide_eq_true (hvalid k hk op hop)
    simp [validateModule, hall, hemit]

end ProvableContracts.Theorems.Compute.PtxCodegenSafety
