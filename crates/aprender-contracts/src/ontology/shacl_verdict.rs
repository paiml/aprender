//! PVSHACL-001 §5.1 — fail-closed SHACL validation verdict join-semilattice.
//!
//! ```text
//!   Refused (3)    ← top; absorbing (declaration / unsupported feature refusal)
//!      |
//!  Malformed (2)   ← unreadable input / syntax error
//!      |
//!  Violation (1)   ← sh:conforms false
//!      |
//!  Conforms (0)    ← bottom; identity element
//! ```
//!
//! `merge` is the join (`max`) on this total order, matching `VerdictLattice.lean`:
//! `Refused > Malformed > Violation > Conforms`. A less-severe verdict can never
//! mask a more-severe one.

use crate::ontology::verdict::{Reason, Verdict};

/// Outcome of a SHACL validation run, ordered from least severe (`Conforms`)
/// to most severe (`Refused`) so the derived `Ord` is the fail-closed join-semilattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaclVerdict {
    /// Graph conforms to all shapes (`sh:conforms true`).
    Conforms = 0,
    /// Graph violates at least one shape (`sh:conforms false`).
    Violation = 1,
    /// Input graph or shapes graph is syntactically malformed / unreadable.
    Malformed = 2,
    /// Validation refused (unsupported feature, malformed query, or zero focus nodes).
    Refused = 3,
}

impl ShaclVerdict {
    /// All four lattice elements in ascending severity order.
    pub const ALL: [Self; 4] = [
        Self::Conforms,
        Self::Violation,
        Self::Malformed,
        Self::Refused,
    ];

    /// Process exit code: `Conforms => 0`, `Violation => 1`, `Malformed => 2`, `Refused => 3`.
    #[must_use]
    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Conforms => 0,
            Self::Violation => 1,
            Self::Malformed => 2,
            Self::Refused => 3,
        }
    }

    /// Fail-closed join (`Refused > Malformed > Violation > Conforms`).
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        if self.exit_code() >= other.exit_code() {
            self
        } else {
            other
        }
    }
}

impl From<ShaclVerdict> for Verdict {
    fn from(v: ShaclVerdict) -> Self {
        match v {
            ShaclVerdict::Conforms => Self::Pass,
            ShaclVerdict::Violation => Self::Fail,
            ShaclVerdict::Malformed => Self::Unknown(Reason::Differential),
            ShaclVerdict::Refused => Self::Unknown(Reason::NotRun),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_match_lattice_order() {
        assert_eq!(ShaclVerdict::Conforms.exit_code(), 0);
        assert_eq!(ShaclVerdict::Violation.exit_code(), 1);
        assert_eq!(ShaclVerdict::Malformed.exit_code(), 2);
        assert_eq!(ShaclVerdict::Refused.exit_code(), 3);
        assert!(ShaclVerdict::ALL.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn merge_commutative_all_16_pairs() {
        for &a in &ShaclVerdict::ALL {
            for &b in &ShaclVerdict::ALL {
                assert_eq!(a.merge(b), b.merge(a), "commutative: {a:?}, {b:?}");
            }
        }
    }

    #[test]
    fn merge_associative_all_64_triples() {
        for &a in &ShaclVerdict::ALL {
            for &b in &ShaclVerdict::ALL {
                for &c in &ShaclVerdict::ALL {
                    assert_eq!(
                        a.merge(b).merge(c),
                        a.merge(b.merge(c)),
                        "associative: {a:?}, {b:?}, {c:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn merge_idempotent_and_identity() {
        for &a in &ShaclVerdict::ALL {
            assert_eq!(a.merge(a), a, "idempotent: {a:?}");
            assert_eq!(a.merge(ShaclVerdict::Conforms), a, "right identity: {a:?}");
            assert_eq!(ShaclVerdict::Conforms.merge(a), a, "left identity: {a:?}");
        }
    }

    #[test]
    fn merge_refused_absorption() {
        for &a in &ShaclVerdict::ALL {
            assert_eq!(a.merge(ShaclVerdict::Refused), ShaclVerdict::Refused);
            assert_eq!(ShaclVerdict::Refused.merge(a), ShaclVerdict::Refused);
        }
    }

    #[test]
    fn merge_exit_code_monotone() {
        for &a in &ShaclVerdict::ALL {
            for &b in &ShaclVerdict::ALL {
                let m = a.merge(b);
                assert!(m >= a && m >= b);
                assert!(m.exit_code() >= a.exit_code());
                assert!(m.exit_code() >= b.exit_code());
                assert_eq!(m.exit_code(), a.exit_code().max(b.exit_code()));
            }
        }
    }

    #[test]
    fn fail_closed_no_masking() {
        for &a in &ShaclVerdict::ALL {
            for &b in &ShaclVerdict::ALL {
                let m = a.merge(b);
                let any_non_conforms = a != ShaclVerdict::Conforms || b != ShaclVerdict::Conforms;
                assert_eq!(m != ShaclVerdict::Conforms, any_non_conforms);
            }
        }
    }

    #[test]
    fn converts_into_ontology_verdict() {
        assert_eq!(Verdict::from(ShaclVerdict::Conforms), Verdict::Pass);
        assert_eq!(Verdict::from(ShaclVerdict::Violation), Verdict::Fail);
        assert_eq!(
            Verdict::from(ShaclVerdict::Malformed),
            Verdict::Unknown(Reason::Differential)
        );
        assert_eq!(
            Verdict::from(ShaclVerdict::Refused),
            Verdict::Unknown(Reason::NotRun)
        );
    }
}
