use super::*;

fn read(after: &str) -> String {
    statement(&symbols(after))
}

#[test]
fn a_statement_ends_where_its_proof_starts() {
    for (after, want) in [
        (
            "(n : Nat) : n + 0 = n := by simp",
            "( n : Nat ) : n + 0 = n",
        ),
        (
            "(f : F := d) : f.run = 1 :=\n  rfl",
            "( f : F : = d ) : f.run = 1",
        ),
        (": ∀ n, P n\n  | 0 => rfl", ": ∀ n , P n"),
        (": |x| = 0 := rfl", ": | x | = 0"),
        (": Inhabited T where\n  default := t", ": Inhabited T"),
        (": let y := 1; y = 1 := rfl", ": let y"),
    ] {
        assert_eq!(read(after), want, "{after}");
    }
}

#[test]
fn a_statement_that_says_nothing_is_seen() {
    for statement in [
        ": True",
        "(h : False) : 1 = 2",
        ": False → 1 = 2",
        "(n : Nat) : n = n",
        "(n : Nat) : n ≤ n",
        ": ∀ n : Nat, f n ↔ f n",
        ": forall n : Nat, n <= n",
        ": False -> 1 = 2",
        "(n : Nat) : n = 0 <-> n = 0",
        "(n : Nat) : n > 0 → (n = n)",
    ] {
        assert!(says_nothing(statement), "{statement}");
    }
    for statement in [
        "(n : Nat) : n + 0 = n",
        "(a b : Nat) (h : a = b) : b = a",
        "(n : Nat) (h : n ≠ 0) : n / n = 1",
        ": ∀ n : Nat, n ≤ n + 1",
        "(p : Prop) : p → p ∨ False",
        ": (a) = (b)",
    ] {
        assert!(!says_nothing(statement), "{statement}");
    }
}
