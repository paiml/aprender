/-!
# APR-BROWSER-001 Browser Security Policy (`apr-browser-policy-v1`)

Pure Core Lean 4 (zero Mathlib) formalization of the `BrowserPolicy::evaluate`
decision kernel for `APR-BROWSER-001` (`crates/aprender-browser`).

Models the exact discrete input domain (`ActionCtx`) with zero `allow_loopback_any_port`
gap, proves nine universal security invariants with zero custom axioms, and provides
an exhaustive 2,240-row differential conformance vector generator (`BR-008`).
-/

namespace ProvableContracts.Theorems.Security.BrowserPolicy

/-- Browser profile isolation class (`dev` ephemeral vs authenticated service-UID profile). -/
inductive ProfileClass where
  | dev
  | authenticated
  deriving DecidableEq, Repr

/-- Browser tool or egress action kind. -/
inductive ActionKind where
  | navigate
  | read
  | subresourceEgress
  | mutateDom
  | evalJs
  | publish
  | webMcpUnknown
  deriving DecidableEq, Repr

/-- Parsed URL scheme class (`other` covers `file:`, `javascript:`, `data:`, `chrome:`, etc.). -/
inductive UrlScheme where
  | https
  | http
  | aboutBlank
  | other
  deriving DecidableEq, Repr

/-- Parsed host classification (`loopbackLiteral` is strictly IPv4 `127.0.0.1` / IPv6 `::1`, never DNS `"localhost"`). -/
inductive HostClass where
  | allowlistedOrigin
  | loopbackLiteral
  | dnsLocalhost
  | untrustedOrigin
  deriving DecidableEq, Repr

/-- Port allowlist status (`allow_loopback_any_port = false`; every non-default port must be explicitly allowlisted). -/
inductive PortStatus where
  | standardOrAllowlisted
  | unlistedPort
  deriving DecidableEq, Repr

/-- Approval / receipt evidence attached to an action envelope. -/
inductive ApprovalKind where
  | none
  | selfHitl
  | nonSelfHitl
  | publishReceiptValid
  | publishReceiptReplayed
  deriving DecidableEq, Repr

/-- Total, fail-closed policy decision. -/
inductive Decision where
  | allow
  | requireHitl
  | deny
  deriving DecidableEq, Repr

/-- Complete discrete input context to `BrowserPolicy::evaluate`. -/
structure ActionCtx where
  profile : ProfileClass
  action : ActionKind
  scheme : UrlScheme
  host : HostClass
  port : PortStatus
  approval : ApprovalKind
  deriving DecidableEq, Repr

/-- Origin egress predicate: HTTPS on allowlisted origin with allowlisted port, or HTTP/HTTPS on strict literal loopback with explicit allowlisted port (`allow_loopback_any_port = false`). -/
def originAllowed : UrlScheme → HostClass → PortStatus → Bool
  | .https, .allowlistedOrigin, .standardOrAllowlisted => true
  | .http, .loopbackLiteral, .standardOrAllowlisted => true
  | .https, .loopbackLiteral, .standardOrAllowlisted => true
  | _, _, _ => false

/-- Total, deterministic, fail-closed `BrowserPolicy::evaluate` kernel. -/
def evaluate (ctx : ActionCtx) : Decision :=
  match ctx.scheme with
  | .other => .deny
  | .aboutBlank =>
    match ctx.action with
    | .webMcpUnknown => .deny
    | .evalJs =>
      match ctx.profile with
      | .authenticated => .deny
      | .dev => .allow
    | .read | .navigate => .allow
    | .subresourceEgress | .mutateDom | .publish => .deny
  | .https | .http =>
    match ctx.action with
    | .webMcpUnknown => .deny
    | .evalJs =>
      match ctx.profile with
      | .authenticated => .deny
      | .dev =>
        if originAllowed ctx.scheme ctx.host ctx.port then .allow else .deny
    | .read | .navigate | .subresourceEgress =>
      if originAllowed ctx.scheme ctx.host ctx.port then .allow else .deny
    | .mutateDom =>
      if !originAllowed ctx.scheme ctx.host ctx.port then .deny
      else
        match ctx.profile with
        | .dev => .allow
        | .authenticated =>
          match ctx.approval with
          | .nonSelfHitl => .allow
          | .publishReceiptValid | .publishReceiptReplayed => .deny
          | .none | .selfHitl => .requireHitl
    | .publish =>
      if !originAllowed ctx.scheme ctx.host ctx.port then .deny
      else
        match ctx.approval with
        | .publishReceiptReplayed => .deny
        | .publishReceiptValid | .nonSelfHitl => .allow
        | .none | .selfHitl => .requireHitl

/-- BR-POL-001: Any non-allowlisted URL scheme (`file:`, `javascript:`, `data:`, `chrome:`, etc.) is unconditionally denied. -/
theorem other_scheme_always_denied (ctx : ActionCtx) (h : ctx.scheme = .other) :
    evaluate ctx = .deny := by
  cases ctx
  simp only at h
  subst h
  rfl

/-- BR-POL-002: `browser_eval` is structurally impossible on authenticated profiles under every scheme, host, port, and approval. -/
theorem eval_js_impossible_on_authenticated (ctx : ActionCtx)
    (hp : ctx.profile = .authenticated) (ha : ctx.action = .evalJs) :
    evaluate ctx = .deny := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at hp ha
    subst hp; subst ha
    cases scheme <;> rfl

/-- BR-POL-003: Zero `allow_loopback_any_port` gap — loopback literals on unlisted ports are always denied for non-`about:blank` schemes. -/
theorem unlisted_loopback_port_denied (ctx : ActionCtx)
    (hh : ctx.host = .loopbackLiteral) (hp : ctx.port = .unlistedPort)
    (hs : ctx.scheme ≠ .aboutBlank) :
    evaluate ctx = .deny := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at hh hp hs
    subst hh; subst hp
    cases scheme with
    | aboutBlank => exact absurd rfl hs
    | other => rfl
    | https => cases action <;> cases profile <;> rfl
    | http => cases action <;> cases profile <;> rfl

/-- BR-POL-004: DNS `"localhost"` never receives loopback exemption on non-`about:blank` schemes. -/
theorem dns_localhost_not_loopback_exempt (ctx : ActionCtx)
    (hh : ctx.host = .dnsLocalhost) (hs : ctx.scheme ≠ .aboutBlank) :
    evaluate ctx = .deny := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at hh hs
    subst hh
    cases scheme with
    | aboutBlank => exact absurd rfl hs
    | other => rfl
    | https => cases action <;> cases profile <;> cases port <;> rfl
    | http => cases action <;> cases profile <;> cases port <;> rfl

/-- BR-POL-005: Untrusted origins (including 302 redirects, subresources, SW, and OOPIF requests) are always denied on non-`about:blank` schemes. -/
theorem untrusted_origin_egress_denied (ctx : ActionCtx)
    (hh : ctx.host = .untrustedOrigin) (hs : ctx.scheme ≠ .aboutBlank) :
    evaluate ctx = .deny := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at hh hs
    subst hh
    cases scheme with
    | aboutBlank => exact absurd rfl hs
    | other => rfl
    | https => cases action <;> cases profile <;> cases port <;> rfl
    | http => cases action <;> cases profile <;> cases port <;> rfl

/-- BR-POL-006: Self-HITL (`approver.uid == requester.uid`) never elevates `publish` or authenticated `mutateDom` to `allow`. -/
theorem self_hitl_never_allows_privileged (ctx : ActionCtx)
    (ha : ctx.approval = .selfHitl)
    (hpriv : ctx.action = .publish ∨ (ctx.profile = .authenticated ∧ ctx.action = .mutateDom)) :
    evaluate ctx ≠ .allow := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at ha hpriv
    subst ha
    rcases hpriv with rfl | ⟨rfl, rfl⟩
    · cases profile <;> cases scheme <;> cases host <;> cases port <;> decide
    · cases scheme <;> cases host <;> cases port <;> decide

/-- BR-POL-007: Replayed `PUBLISH FREE` receipts (`E_RECEIPT_REPLAY`) are always hard-denied for privileged actions. -/
theorem replayed_receipt_always_denied (ctx : ActionCtx)
    (ha : ctx.approval = .publishReceiptReplayed)
    (hpriv : ctx.action = .publish ∨ (ctx.profile = .authenticated ∧ ctx.action = .mutateDom)) :
    evaluate ctx = .deny := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at ha hpriv
    subst ha
    rcases hpriv with rfl | ⟨rfl, rfl⟩
    · cases scheme <;> cases host <;> cases port <;> rfl
    · cases scheme <;> cases host <;> cases port <;> rfl

/-- BR-POL-008: Valid `PUBLISH FREE` receipts are strictly narrower than HITL — they never authorize `mutateDom` on authenticated profiles. -/
theorem publish_receipt_narrower_than_hitl (ctx : ActionCtx)
    (hp : ctx.profile = .authenticated) (ha : ctx.action = .mutateDom)
    (hr : ctx.approval = .publishReceiptValid) :
    evaluate ctx = .deny := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at hp ha hr
    subst hp; subst ha; subst hr
    cases scheme <;> cases host <;> cases port <;> rfl

/-- BR-POL-009: Page-advertised WebMCP tools absent from the static operator map are unconditionally denied. -/
theorem web_mcp_unknown_always_denied (ctx : ActionCtx) (ha : ctx.action = .webMcpUnknown) :
    evaluate ctx = .deny := by
  cases ctx with
  | mk profile action scheme host port approval =>
    simp only at ha
    subst ha
    cases scheme <;> rfl

/-! ### Exhaustive Differential Conformance Vector Generator (`BR-008`) -/

def allProfiles : List ProfileClass := [.dev, .authenticated]
def allActions : List ActionKind :=
  [.navigate, .read, .subresourceEgress, .mutateDom, .evalJs, .publish, .webMcpUnknown]
def allSchemes : List UrlScheme := [.https, .http, .aboutBlank, .other]
def allHosts : List HostClass :=
  [.allowlistedOrigin, .loopbackLiteral, .dnsLocalhost, .untrustedOrigin]
def allPorts : List PortStatus := [.standardOrAllowlisted, .unlistedPort]
def allApprovals : List ApprovalKind :=
  [.none, .selfHitl, .nonSelfHitl, .publishReceiptValid, .publishReceiptReplayed]

/-- Complete 2,240-element Cartesian product of `ActionCtx`. -/
def allContexts : List ActionCtx :=
  allProfiles.flatMap fun p =>
    allActions.flatMap fun a =>
      allSchemes.flatMap fun s =>
        allHosts.flatMap fun h =>
          allPorts.flatMap fun pt =>
            allApprovals.map fun ap =>
              { profile := p, action := a, scheme := s, host := h, port := pt, approval := ap }

private theorem length_flatMap_const {α β : Type} (xs : List α) (f : α → List β) (k : Nat)
    (h : ∀ x, (f x).length = k) : (xs.flatMap f).length = xs.length * k := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp [List.flatMap_cons, List.length_append, h x, ih, Nat.succ_mul, Nat.add_comm]

theorem allContexts_length : allContexts.length = 2240 := by
  unfold allContexts
  rw [length_flatMap_const _ _ 1120]
  · rfl
  · intro p
    rw [length_flatMap_const _ _ 160]
    · rfl
    · intro a
      rw [length_flatMap_const _ _ 40]
      · rfl
      · intro s
        rw [length_flatMap_const _ _ 10]
        · rfl
        · intro h
          rw [length_flatMap_const _ _ 5]
          · rfl
          · intro pt
            simp [allApprovals]

def profileStr : ProfileClass → String
  | .dev => "dev"
  | .authenticated => "authenticated"

def actionStr : ActionKind → String
  | .navigate => "navigate"
  | .read => "read"
  | .subresourceEgress => "subresource_egress"
  | .mutateDom => "mutate_dom"
  | .evalJs => "eval_js"
  | .publish => "publish"
  | .webMcpUnknown => "web_mcp_unknown"

def schemeStr : UrlScheme → String
  | .https => "https"
  | .http => "http"
  | .aboutBlank => "about_blank"
  | .other => "other"

def hostStr : HostClass → String
  | .allowlistedOrigin => "allowlisted_origin"
  | .loopbackLiteral => "loopback_literal"
  | .dnsLocalhost => "dns_localhost"
  | .untrustedOrigin => "untrusted_origin"

def portStr : PortStatus → String
  | .standardOrAllowlisted => "standard_or_allowlisted"
  | .unlistedPort => "unlisted_port"

def approvalStr : ApprovalKind → String
  | .none => "none"
  | .selfHitl => "self_hitl"
  | .nonSelfHitl => "non_self_hitl"
  | .publishReceiptValid => "publish_receipt_valid"
  | .publishReceiptReplayed => "publish_receipt_replayed"

def decisionStr : Decision → String
  | .allow => "allow"
  | .requireHitl => "require_hitl"
  | .deny => "deny"

/-- Canonical single-line JSON encoding for one `(ActionCtx, Decision)` conformance row. -/
def renderRow (ctx : ActionCtx) : String :=
  "{\"profile\":\"" ++ profileStr ctx.profile ++
  "\",\"action\":\"" ++ actionStr ctx.action ++
  "\",\"scheme\":\"" ++ schemeStr ctx.scheme ++
  "\",\"host\":\"" ++ hostStr ctx.host ++
  "\",\"port\":\"" ++ portStr ctx.port ++
  "\",\"approval\":\"" ++ approvalStr ctx.approval ++
  "\",\"decision\":\"" ++ decisionStr (evaluate ctx) ++ "\"}"

/-- Render all 2,240 exhaustive conformance rows as newline-delimited JSON (JSONL). -/
def renderVectorJsonl : String :=
  String.intercalate "\n" (allContexts.map renderRow)

end ProvableContracts.Theorems.Security.BrowserPolicy
