# **PVHF-001: Verifiable Open-Weight Model Release, Controlled 4-Arm Ablation & Hugging Face Proof Specification**

* Spec ID: PVHF-001 (Phase R4 Companion to PVSHACL-001 and PVNSYM-001)  
* Target Path: docs/specifications/pvhf-001.md  
* Target Crates & Repos: aprender (training, distillation, eval, .apr/safetensors parity), aprender-contracts (pv model-card SHACL shapes & release gate), ruchy, bashrs, Hugging Face Hub (paiml/\*)  
* Prerequisites: PVSHACL-001 (Phase R1 \+ R2, w3c::NOT\_VENDORED.is\_empty() \== true) and PVNSYM-001 (Phase R3, in-process ShaclDomainOracle, RLVR trainer, ruchy and bashrs self-play loops)  
* Goal: Empirically prove—via a controlled, reproducible, zero-trust ablation published on Hugging Face—that aprender \+ pv (W3C SHACL 1.0 \+ Lean 4 \+ RLVR \+ Iterative-SPO self-play) produces measurably superior open-weight models that beat equal-compute SFT baselines and 10x larger frontier models on executable verification tasks even with the runtime SHACL gate disabled.

# **1\. Non-Negotiable Scientific & Anti-Vanity Invariants**

Every training run, benchmark table, and Hugging Face publication under PVHF-001 must enforce all seven invariants:

1. The Ungated-Weights Burden of Proof: The flagship hypothesis is tested on Arm 3 (standard decoding, SHACL runtime gate OFF) versus Arm 1 (equal-compute SFT control). Gains that exist only when Tier-1/Tier-2 runtime gating is turned on prove a better harness, not better weights; runtime-gated scores are reported separately as Arm 3G.  
2. Strict Compute & Token Parity Across Arms: Arms 1, 2, and 3 start from the exact same pinned base revision (Git commit SHA on Hugging Face) and consume matched optimizer-token budgets (logged as exact primary-source counts).  
3. Cohort-Aligned Denominators & Explicit "not measured" Policy: Every comparison table between arms or external baselines must evaluate the exact same pinned problem IDs under identical prompt templates, sampling temperature, and pass@k rules. Any unexecuted benchmark cell must emit the literal string "not measured"—never an interpolated or vendor-copied figure.  
4. Dual-Format Weight Parity (safetensors \<-\> .apr): Every published checkpoint ships in both standard Hugging Face safetensors (immediately runnable in vLLM, SGLang, llama.cpp, and Transformers) and native .apr format, accompanied by a deterministic logit/token-parity receipt proving bit-bounded equivalence before upload.  
5. Executable, SHACL-Verified Model Cards: Every Hugging Face README.md model card is paired with a canonical model\_card.nt graph validated offline via pv shape-validate \--shapes contracts/hf-model-card-v1.ttl model\_card.nt. Publication is fail-closed: exit code 0 (Conforms) is required before hf upload executes.  
6. External Un-Gameable Benchmarks: Never grade only on internal self-play distributions. Every release must report held-out W3C SHACL 1.0 manifests, external Rust/Lean verification suites (VeriContest, dalek-lean-bench), adversarial POSIX shell traps, and general-reasoning retention (MMLU-Pro, GPQA Diamond).  
7. Zero-Trust Offline Reproducibility: Every Hugging Face repo publishes the pinned evaluation manifest, raw per-problem verdict.jsonl logs, SHA-256 receipts, and open SFT/DPO/repair trajectory datasets so any third party can re-verify every claim offline with a single pv command.

# **2\. Model Lineup & Two-Stage Distillation Plan**

Use Apache-2.0 open-weight checkpoints with proven local/cluster support so both teacher RLVR and laptop-class student distillation run cleanly on sovereign hardware.

| Role | Base Checkpoint | Architecture & License | Target Use Case |
| :---- | :---- | :---- | :---- |
| Primary Teacher (MoE) | Qwen/Qwen4-35B-A3B | 35B total / 3B active MoE, MTP support, Apache 2.0 (released Dec 4, 2026\) | Full 4-arm ablation (RLVR \+ Iterative-SPO self-play teacher) |
| Primary Student (Dense 9B) | Qwen/Qwen3.5-9B | 9B dense (82.5 MMLU-Pro, 81.7 GPQA Diamond, 65.6 LiveCodeBench v6) | Distilled developer workstation / CI runner checkpoint |
| Edge Student (Dense 4B) | Qwen/Qwen3.5-4B | 4B dense (79.1 MMLU-Pro, 76.2 GPQA Diamond, 55.8 LiveCodeBench v6) | Ultra-fast local agent & bashrs/pv sub-second pre-commit verifier |

Two-Stage Distillation Flow (Slice H5):

1. Complete the controlled 4-arm ablation on the primary teacher (Qwen4-35B-A3B).  
2. Harvest all verified Verdict::Conforms trajectories, DPO preference pairs (rejected\_violation, chosen\_conforms), and multi-turn (initial\_output, sh:ValidationReport, repaired\_output) repair traces from Arm 3\.  
3. Distill into Qwen3.5-9B and Qwen3.5-4B via verified SFT \+ DPO \+ short RLVR polish, then run the identical held-out evaluation suite to publish a Pareto frontier of accuracy vs. active parameters.

# **3\. Controlled 4-Arm (+ Gated) Ablation Protocol**

Run all arms from the exact same pinned base commit SHA and fixed RNG seeds (seed \= 42, 1337, 2026 for multi-seed variance on stochastic tasks).

| Arm | Training Recipe | Inference Decoding | Scientific Question Isolated |
| :---- | :---- | :---- | :---- |
| Arm 0 (Base) | Unmodified base weights | Standard decoding (ungated) | Raw starting competence of base weights |
| Arm 1 (SFT Control) | Standard SFT on static Rust / ruchy / POSIX / SHACL corpora (matched total tokens T) | Standard decoding (ungated) | Gain attributable purely to domain SFT data |
| Arm 2 (+ SHACL-RLVR) | Arm 1 init \+ PVNSYM-001 lexicographic Verdict RLVR (GRPO) \+ DPO repair pairs (total budget T) | Standard decoding (ungated) | Does in-process pv SHACL verifiable reward beat equal-budget SFT? |
| Arm 3 (+ Self-Play) | Arm 2 \+ ruchy & bashrs Iterative-SPO self-play anchored every M steps to ground-truth RLVR (total budget T) | Standard decoding (ungated) | Does frontier self-play add out-of-distribution generalization without collapse? |
| Arm 3G (+ Runtime Gate) | Exact Arm 3 weights | Tier-1 ShaclDecodeMask \+ Tier-2 bounded repair (k \<= 3\) | Marginal accuracy lift of neurosymbolic inference over Arm 3's improved weights |

## **Statistical Acceptance Criteria (Pass/Fail Hypothesis Gate)**

For the release to claim "Neurosymbolic SHACL-RLVR \+ Self-Play improves open weights":

1. Primary Win (Ungated): Arm 3 must beat Arm 1 by \>= \+10.0 percentage points (1,000 bps) on the primary held-out executable suite under standard decoding with paired McNemar p \< 0.01 on identical cohort denominators.  
2. Self-Play Contribution: Arm 3 must beat or match Arm 2 on held-out external suites (never regressing \> 0.5 pp) while strictly improving on out-of-distribution adversarial traps.  
3. Zero Catastrophic Forgetting: Arm 3 general reasoning retention (MMLU-Pro and GPQA Diamond) must stay within \<= 2.0 percentage points (200 bps) of Arm 0\.  
4. Zero Reward-Hacking Violations: 0% of Arm 2 / Arm 3 training checkpoints may pass a Verdict::Violation, Malformed, or Refused trace as positive reward.

# **4\. Benchmark Suite & Contamination Controls**

Split evaluation into three strictly isolated tiers—each pinned by commit hash and SHA-256 manifest before Arm 1 training starts.

## **Tier A — Primary Executable Verifier Suites (Held-Out, Zero Training Overlap)**

1. W3C SHACL 1.0 Core \+ SPARQL Synthesis & Repair (Held-Out Split): Authoring and repairing valid .ttl shapes and data graphs judged directly by pv shape-validate (Verdict::Conforms, canonical report isomorphism).  
2. bashrs Adversarial POSIX Hardening Suite (500 held-out scripts): Unquoted expansions, whitespace/newline filenames, IFS injection, TOCTOU writes, piped subshell mutation, and sandbox escape traps—judged by both bashrs-policy.ttl and hermetic POSIX differential execution.  
3. ruchy Contract-Verified Code & Parity Suite (300 held-out tasks): Typed-IR generation and transpilation judged by ruchy-invariants.ttl, Rust \<-\> WASM \<-\> PTX output parity, and pv discharge.

## **Tier B — External Un-Gameable Verification Benchmarks**

* VeriContest (Rust Verifiable Code Generation — 946 main problems): Evaluates CodeGen, SpecGen, ProofGen, and End2End against both valid and mutated test suites; even GPT-5.5 scores only 48.31% on SpecGen, 13.95% on ProofGen, and 5.29% on End2End, giving massive uncontaminated headroom.  
* dalek-lean-bench (Repository-Scale Rust \-\> Lean 4 Timeline Benchmark — 197 curve25519-dalek functions): Replays theorems in historical proof order with sorry injection on target and future theorems, testing real repository-level Lean 4 proof synthesis.  
* LiveCodeBench v6 (Hard Tier Only, Annotated with Cutoff Caveat): Because release v6's 1,055 problems end in April 2025, v6 cannot serve as a standalone contamination-free proof for late-2026 models; report it only on the 350-problem Hard tier as a secondary sanity check explicitly labeled with its cutoff date.

## **Tier C — General Capability Retention Guardrails**

* MMLU-Pro and GPQA Diamond (pinned deterministic zero-shot prompt templates) to prove neurosymbolic specialization does not degrade STEM reasoning.

## **Contamination Firewall**

Before any training run begins, compute MinHash \+ exact 13-gram overlap between all Tier A/B/C test prompts and every SFT/self-play training corpus. Any training example with \>= 13-gram overlap against a held-out test item is rejected fail-closed (exit 2\) before entering the replay buffer.

# **5\. Dual-Format Weight Parity & Hugging Face Repository Layout**

Every released model on Hugging Face (paiml/aprender---nsym-v1) must follow this exact verifiable directory layout:t  
paiml/aprender-qwen4-35b-a3b-nsym-v1/  
├── README.md                         \# Human-readable model card generated strictly from model\_card.nt  
├── config.json                       \# Standard Transformers / vLLM / SGLang config  
├── tokenizer.json                    \# Pinned base tokenizer (byte-identical SHA-256)  
├── model-00001-of-0000N.safetensors  \# Standard Hugging Face weights  
├── model.safetensors.index.json      \# Weight map  
├── apr/  
│   ├── model.apr                     \# Native pure-Rust aprender checkpoint  
│   └── parity\_receipt.json           \# Max abs logit diff, top-1 agreement, SHA-256 of both formats  
├── verification/  
│   ├── model\_card.nt                 \# Canonical N-Triples backing every claim in README.md  
│   ├── model\_card\_report.nt          \# pv shape-validate output (sh:conforms true)  
│   ├── lean\_discharge.json           \# pv discharge & pv proof-status \--binding receipts (0 sorry)  
│   ├── ablation\_table.json           \# Cohort-aligned Arm 0 / 1 / 2 / 3 / 3G results \+ McNemar p-values  
│   ├── contamination\_audit.json      \# 13-gram overlap audit receipt (0 overlaps)  
│   └── runs/  
│       ├── arm0\_verdicts.jsonl       \# Per-problem deterministic verdicts  
│       ├── arm1\_verdicts.jsonl  
│       ├── arm2\_verdicts.jsonl  
│       ├── arm3\_verdicts.jsonl  
│       └── arm3g\_verdicts.jsonl  
└── repro.sh                          \# POSIX-deterministic bashrs script to verify all receipts offline

````

Dual-Format Parity Gate (apr/parity_receipt.json):
* Evaluate 256 fixed calibration prompts across both safetensors (reference forward pass) and apr/model.apr (aprender native forward pass).
* Require top-1 next-token agreement >= 99.5% (100.0% at greedy temp=0 for unquantized bf16/fp16) and max |Δ logit| <= 1e-3 before signing the receipt.

## 6. Executable Model Card SHACL Shape & YAML Contract

### 6.1 contracts/hf-model-card-v1.ttl (Fail-Closed Publication Gate)

No checkpoint may be pushed to Hugging Face unless pv shape-validate --shapes contracts/hf-model-card-v1.ttl verification/model_card.nt exits 0 (Conforms).

```turtle
@prefix sh:    <http://www.w3.org/ns/shacl#> .
@prefix xsd:   <http://www.w3.org/2001/XMLSchema#> .
@prefix hf:    <https://paiml.com/ns/hf-release#> .

hf:ReleaseCardShape
    a sh:NodeShape ;
    sh:targetClass hf:ModelRelease ;
    sh:closed true ;
    sh:ignoredProperties ( <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> ) ;
    sh:property [
        sh:path hf:baseModelRev ;
        sh:datatype xsd:string ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:pattern "^[0-9a-f]{40}$" ;
        sh:message "Base model revision must be a pinned 40-char commit SHA." ;
    ] ;
    sh:property [
        sh:path hf:safetensorsSha256 ;
        sh:datatype xsd:string ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:pattern "^[0-9a-f]{64}$" ;
    ] ;
    sh:property [
        sh:path hf:aprSha256 ;
        sh:datatype xsd:string ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:pattern "^[0-9a-f]{64}$" ;
    ] ;
    sh:property [
        sh:path hf:parityMaxLogitDelta ;
        sh:datatype xsd:decimal ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:maxInclusive 0.001 ;
        sh:message "safetensors <-> .apr max logit delta exceeds 1e-3 parity ceiling." ;
    ] ;
    sh:property [
        sh:path hf:contaminationOverlapCount ;
        sh:datatype xsd:integer ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:maxInclusive 0 ;
        sh:message "Non-zero 13-gram contamination overlap detected against held-out benchmarks." ;
    ] ;
    sh:property [
        sh:path hf:leanSorryCount ;
        sh:datatype xsd:integer ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
        sh:maxInclusive 0 ;
    ] ;
    sh:property [
        sh:path hf:hasArmResult ;
        sh:node hf:ArmResultShape ;
        sh:minCount 5 ;
        sh:message "Release must publish all 5 arms (Arm 0, 1, 2, 3, 3G)." ;
    ] ;
    sh:sparql [
        sh:message "Cohort denominator mismatch or missing ungated Arm 3 >= +10pp win over Arm 1 on benchmark {$bench}." ;
        sh:prefixes [
            sh:declare [ sh:prefix "hf" ; sh:namespace "https://paiml.com/ns/hf-release#" ]
        ] ;
        sh:select """
            SELECT $this ?bench
            WHERE {
                $this hf:hasArmResult ?r1 .
                $this hf:hasArmResult ?r3 .
                ?r1 hf:armId "arm1_sft_control" ;
                    hf:benchmark ?bench ;
                    hf:isPrimary true ;
                    hf:cohortSize ?n1 ;
                    hf:passBps ?p1 .
                ?r3 hf:armId "arm3_self_play_ungated" ;
                    hf:benchmark ?bench ;
                    hf:isPrimary true ;
                    hf:cohortSize ?n3 ;
                    hf:passBps ?p3 .
                FILTER (?n1 != ?n3 || ?p3 < (?p1 + 1000))
            }
        """ ;
    ] .

hf:ArmResultShape
    a sh:NodeShape ;
    sh:property [
        sh:path hf:armId ;
        sh:in ( "arm0_base" "arm1_sft_control" "arm2_shacl_rlvr" "arm3_self_play_ungated" "arm3g_runtime_gated" ) ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
    ] ;
    sh:property [
        sh:path hf:cohortSize ;
        sh:datatype xsd:integer ;
        sh:minInclusive 1 ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
    ] ;
    sh:property [
        sh:path hf:passBps ;
        sh:datatype xsd:integer ;
        sh:minInclusive 0 ;
        sh:maxInclusive 10000 ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
    ] ;
    sh:property [
        sh:path hf:verdictLogSha256 ;
        sh:datatype xsd:string ;
        sh:pattern "^[0-9a-f]{64}$" ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
    ] .
````

## **6.2 contracts/hf-release-ablation-v1.yaml**

```
metadata:
  version: "1.0.0"
  created: "2026-12-30"
  kind: schema
  author: "PAIML Engineering"
  description: "Fail-closed controlled ablation, parity, and Hugging Face publication gate (PVHF-001)"
  references:
    - "docs/specifications/pvshacl-001.md"
    - "docs/specifications/pvnsym-001.md"
    - "docs/specifications/pvhf-001.md"

equations:
  release_gate_approval:
    formula: "approved(arm1, arm3, g, f) ⟺ n1 > 0 ∧ n1 == n3 ∧ p3 >= p1 + g ∧ drop3 <= f ∧ parity1 ∧ parity3"
    domain: "arm1, arm3 ∈ ArmMetrics, g = 1000 bps (+10pp), f = 200 bps (2pp)"
    codomain: "Bool"
    invariants:
      - "Cohort denominators must match exactly between Arm 1 and Arm 3"
      - "Ungated Arm 3 must strictly beat equal-compute SFT control Arm 1 by >= min_gain_bps"
      - "safetensors <-> .apr parity must hold on every published arm"
    preconditions:
      - "min_gain_bps > 0"
    postconditions:
      - "!ret || (arm1.cohort_size > 0 && arm1.cohort_size == arm3.cohort_size && arm3.pass_bps >= arm1.pass_bps + min_gain_bps && arm3.retention_drop_bps <= max_forget_bps && arm1.parity_pass && arm3.parity_pass)"
    lean_theorem: "ProvableContractsCore.Release.AblationGate.approved_implies_strict_gain"

falsification_tests:
  - id: FALSIFY-HF-001
    rule: "Mismatched cohort sizes between Arm 1 and Arm 3 fail closed"
    prediction: "Mutating arm3.cohortSize by 1 flips pv shape-validate on model_card.nt to exit 1"
    if_fails: "Denominator drift allowed onto public Hugging Face model card"
  - id: FALSIFY-HF-002
    rule: "safetensors <-> .apr logit drift above 1e-3 blocks publication"
    prediction: "Setting hf:parityMaxLogitDelta to 0.002 flips pv shape-validate to exit 1"
    if_fails: "Divergent .apr weights could ship alongside safetensors"
  - id: FALSIFY-HF-003
    rule: "Contamination overlap > 0 blocks training and publication"
    prediction: "Injecting 1 held-out VeriContest problem into SFT data triggers contamination audit exit 2"
    if_fails: "Benchmark leakage invalidates ablation claims"
```

# **7\. Formal Proof (ProvableContractsCore/Release/AblationGate.lean)**

Mathlib-free Lean 4 proof (zero sorry, compiles under 1 second, passes pv discharge):

```
namespace ProvableContractsCore.Release.AblationGate

/-- Paired evaluation metrics for a release arm in basis points (0..10000). -/
structure ArmMetrics where
  cohortSize : Nat
  passBps : Nat
  retentionDropBps : Nat
  parityPass : Bool
  deriving DecidableEq, Repr

/-- Fail-closed publication gate for claiming ungated Arm 3 beats Arm 1 (SFT control). -/
def releaseApproved (arm1 arm3 : ArmMetrics) (minGainBps maxForgetBps : Nat) : Bool :=
  decide (arm1.cohortSize > 0) &&
  decide (arm1.cohortSize = arm3.cohortSize) &&
  decide (arm3.passBps ≥ arm1.passBps + minGainBps) &&
  decide (arm3.retentionDropBps ≤ maxForgetBps) &&
  arm1.parityPass &&
  arm3.parityPass

theorem approved_implies_aligned_cohorts (arm1 arm3 : ArmMetrics) (g f : Nat)
    (h : releaseApproved arm1 arm3 g f = true) :
    arm1.cohortSize > 0 ∧ arm1.cohortSize = arm3.cohortSize := by
  unfold releaseApproved at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨hpos, heq⟩, _⟩, _⟩, _⟩, _⟩
  exact ⟨hpos, heq⟩

theorem approved_implies_strict_gain (arm1 arm3 : ArmMetrics) (g f : Nat)
    (hg : g > 0) (h : releaseApproved arm1 arm3 g f = true) :
    arm1.passBps < arm3.passBps := by
  unfold releaseApproved at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨_, _⟩, hgain⟩, _⟩, _⟩, _⟩
  omega

theorem approved_implies_retention_and_parity (arm1 arm3 : ArmMetrics) (g f : Nat)
    (h : releaseApproved arm1 arm3 g f = true) :
    arm3.retentionDropBps ≤ f ∧ arm1.parityPass = true ∧ arm3.parityPass = true := by
  unfold releaseApproved at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨_, _⟩, _⟩, hret⟩, hp1⟩, hp3⟩
  exact ⟨hret, hp1, hp3⟩

theorem mismatched_cohort_never_approved (arm1 arm3 : ArmMetrics) (g f : Nat)
    (hne : arm1.cohortSize ≠ arm3.cohortSize) :
    releaseApproved arm1 arm3 g f = false := by
  cases h : releaseApproved arm1 arm3 g f with
  | false => rfl
  | true =>
      have ⟨_, heq⟩ := approved_implies_aligned_cohorts arm1 arm3 g f h
      exact absurd heq hne

end ProvableContractsCore.Release.AblationGate
```

# **8\. Phased Implementation & Release Plan (Slices H0–H7, \<= 200 LOC / PR (sub-sliced))**

Execute strictly in order after PVSHACL-001 and PVNSYM-001 are green on main.

| Slice | Target Repo / Crate | Deliverable | Slice Exit Gate |
| :---- | :---- | :---- | :---- |
| H0 | aprender-contracts, ProvableContractsCore | Commit contracts/hf-model-card-v1.ttl, contracts/hf-release-ablation-v1.yaml, AblationGate.lean, and \#\[contract\]-bound release\_approved(). | pv validate, pv shape-check (DX-3), pv discharge, and FALSIFY-HF-001/002 pass with 0 sorry. |
| H1 | aprender (eval/) | Build deterministic eval runner \+ 13-gram contamination firewall covering Tier A (W3C SHACL held-out, 500 bashrs traps, 300 ruchy parity tasks), Tier B (VeriContest, dalek-lean-bench, LiveCodeBench v6 Hard), and Tier C (MMLU-Pro, GPQA Diamond). | FALSIFY-HF-003 passes; pinned benchmark manifest SHA-256 committed; Arm 0 baseline receipts generated. |
| H2 | aprender (train/) | Curate clean, decontaminated SFT corpus; train Arm 1 (SFT Control) from Qwen4-35B-A3B for token budget T; record full arm1\_verdicts.jsonl and safetensors \<-\> .apr parity. | Zero contamination overlap; parity max \|Δ logit\| \<= 1e-3; Arm 1 receipts stored. |
| H3 | aprender (train/rlvr\_shacl) | Train Arm 2 (+ SHACL-RLVR) on matched token budget T using PVNSYM-001 lexicographic Verdict GRPO \+ DPO repair pairs; evaluate ungated on identical cohorts. | Zero reward-hacking violations; arm2\_verdicts.jsonl and parity receipt recorded. |
| H4 | aprender, ruchy, bashrs | Train Arm 3 (+ Iterative-SPO Self-Play) on matched token budget T alternating ruchy/bashrs frontier self-play with frozen ground-truth anchor epochs; evaluate Arm 3 (ungated) and Arm 3G (gated). | release\_approved(arm1, arm3, 1000, 200\) \== true, paired McNemar p \< 0.01, retention drop \<= 2.0 pp. |
| H5 | aprender (train/distill) | Harvest verified Conforms traces, DPO pairs, and repair trajectories from Arm 3; distill into Qwen3.5-9B and Qwen3.5-4B students \+ short RLVR polish. | Both distilled students beat unadapted Qwen3.5-9B/4B and equal-budget student SFT controls on identical cohorts. |
| H6 | aprender, aprender-contracts | Build deterministic model\_card.nt \+ README.md generator, repro.sh (validated by bashrs \+ bashrs-policy.ttl), and dual-format safetensors \+ .apr packager. | pv shape-validate \--shapes contracts/hf-model-card-v1.ttl verification/model\_card.nt exits 0 (Conforms). |
| H7 | Hugging Face Hub (paiml/\*) | Publish teacher \+ student checkpoints, open verified trajectory datasets (paiml/pv-shacl-trajectories-v1), and per-problem verdicts.jsonl; run fresh-clone offline verification of repro.sh. | Clean external clone reproduces sh:conforms true and all SHA-256 receipts offline with exit 0\. |

# **9\. Definition of Done & Pre-Publish CLI Gate**

No model checkpoint or dataset may be tagged or pushed to Hugging Face until every command below exits 0:

```
# 1. Formal release contracts, SHACL model-card shapes (DX-3), and Lean 4 proofs
pv validate contracts/hf-release-ablation-v1.yaml
pv shape-check --shapes contracts/hf-model-card-v1.ttl
pv discharge
pv proof-status --binding

# 2. Contamination firewall & dual-format safetensors <-> .apr parity check
apr audit-contamination --train-manifest data/train_manifest.json --eval-manifest eval/heldout_manifest.json
apr verify-parity --safetensors dist/model --apr dist/apr/model.apr --max-logit-delta 0.001

# 3. Fail-closed SHACL validation of the generated Hugging Face model card
pv shape-validate --shapes contracts/hf-model-card-v1.ttl dist/verification/model_card.nt

# 4. Deterministic POSIX reproduction script passes bashrs SHACL gate
bashrs export-rdf dist/repro.sh --out /tmp/repro.nt
pv shape-validate --shapes contracts/bashrs-policy.ttl /tmp/repro.nt

# 5. Clean offline verification of README claims and receipts
sh dist/repro.sh --verify-only
```



### 6.1.1 Hardening Addenda (Settled in Plan Review)
* **Anti-Vacuity Per-Arm Cardinality:** `hf:ReleaseCardShape` must include five `sh:qualifiedValueShape` + `sh:qualifiedMinCount 1` constraints (one per distinct `hf:armId`: `arm0_base`, `arm1_sft_control`, `arm2_shacl_rlvr`, `arm3_self_play_ungated`, `arm3g_runtime_gated`) so duplicate arm rows cannot satisfy `sh:minCount 5` vacuously.
* **Retention & Significance Gates:** `hf:ArmResultShape` requires `hf:retentionDropBps` (`sh:maxInclusive 200` on `arm3_self_play_ungated`) and `hf:mcnemarPValue` (`< 0.01` on primary benchmark pairs in the `sh:sparql` check, plus a `NOT EXISTS` guard refusing missing primary `arm1`/`arm3` pairs).
* **Unified CLI Gate:** `apr audit-contamination`, `apr verify-parity`, and the `hf-model-card-v1.ttl` SHACL check wire directly into `APR-PUBLISH-001` (`publish_sovereign.rs`) as fail-closed pre-publish gates.
