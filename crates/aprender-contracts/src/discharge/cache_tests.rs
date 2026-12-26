use super::*;

/// A built Lean tree with one file of every class the key covers, and one contract that names a theorem.
struct Fx {
    dir: tempfile::TempDir,
}

const FILES: &[(&str, &str, &str)] = &[
    (
        "tree",
        "lean/ProvableContracts.lean",
        "import ProvableContracts.A\n",
    ),
    (
        "tree",
        "lean/ProvableContracts/A.lean",
        "theorem t : True := trivial\n",
    ),
    ("tree", "lean/Axioms.lean", "import ProvableContracts\n"),
    (
        "tree",
        "lean/Challenge/a-v1.lean",
        "theorem c : True := sorry\n",
    ),
    ("tree", "lean/scripts/Comparator.lean", "import Lean\n"),
    ("tree", "lean/escape-allowlist.yaml", "# none\n"),
    ("tree", "lean/orphan-allowlist.yaml", "# none\n"),
    ("tree", "lean/unresolved-labels.json", "{}\n"),
    ("tree", "lean/formalization.yaml", "sorry_count: 0\n"),
    ("tree", "lean/lakefile.lean", "package p\n"),
    (
        "toolchain",
        "lean/lean-toolchain",
        "leanprover/lean4:v4.29.0-rc4\n",
    ),
    (
        "mathlib revision",
        "lean/lake-manifest.json",
        "{\"rev\": \"1d04\"}\n",
    ),
    (
        "built",
        "lean/.lake/build/lib/lean/ProvableContracts/A.olean",
        "olean A",
    ),
    (
        "package revision",
        "lean/.lake/packages/mathlib/.git/HEAD",
        "1d042d3e\n",
    ),
    ("contract", "contracts/a-v1.yaml", "lean_theorem: A\n"),
];
const PACKAGE_OLEAN: &str = "lean/.lake/packages/mathlib/.lake/build/lib/lean/Mathlib/X.olean";

impl Fx {
    fn new() -> Self {
        let fx = Self {
            dir: tempfile::tempdir().expect("tempdir"),
        };
        for (_, rel, text) in FILES {
            fx.put(rel, text);
        }
        fx.put(PACKAGE_OLEAN, "olean X");
        fx
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.dir.path().join(rel)
    }

    fn put(&self, rel: &str, text: &str) {
        let p = self.path(rel);
        std::fs::create_dir_all(p.parent().expect("parent")).expect("mkdir");
        std::fs::write(p, text).expect("write");
    }

    fn try_key(&self, edit: impl FnOnce(&mut Inputs<'_>)) -> Result<String, String> {
        self.key_in(&[("LEAN_PATH".to_string(), "/x".to_string())], edit)
    }

    fn key_in(
        &self,
        env: &[(String, String)],
        edit: impl FnOnce(&mut Inputs<'_>),
    ) -> Result<String, String> {
        let lean_dir = self.path("lean");
        let contracts = [self.path("contracts/a-v1.yaml")].into();
        let mut i = Inputs {
            lean_dir: &lean_dir,
            contracts: &contracts,
            flags: "strict: true",
            tool: "Lake version 5.0.0 (Lean version 4.29.0-rc4)",
            command_source: "fn main() {}",
            env,
        };
        edit(&mut i);
        key(&i)
    }

    fn key(&self) -> String {
        self.try_key(|_| {}).expect("key")
    }
}

/// `text` with one bit of one byte changed: as long as before.
fn one_byte(text: &str) -> String {
    let mut b = text.as_bytes().to_vec();
    b[0] ^= 1;
    String::from_utf8(b).expect("ascii")
}

#[test]
fn one_altered_byte_of_any_file_misses_and_its_restoration_hits() {
    let fx = Fx::new();
    let k = fx.key();
    for (class, rel, text) in FILES {
        fx.put(rel, &one_byte(text));
        assert_ne!(fx.key(), k, "{class}: {rel}");
        fx.put(rel, text);
        assert_eq!(fx.key(), k, "{class}: {rel} restored");
    }
}

#[test]
fn an_added_a_removed_and_a_renamed_file_miss() {
    let fx = Fx::new();
    let k = fx.key();
    fx.put("lean/ProvableContracts/B.lean", "");
    assert_ne!(fx.key(), k, "added");
    std::fs::remove_file(fx.path("lean/ProvableContracts/B.lean")).expect("rm");
    assert_eq!(fx.key(), k);
    for rel in [
        "lean/ProvableContracts/A.lean",
        "lean/.lake/build/lib/lean/ProvableContracts/A.olean",
    ] {
        let (p, q) = (fx.path(rel), fx.path(&format!("{rel}x")));
        std::fs::rename(&p, &q).expect("mv");
        assert_ne!(fx.key(), k, "renamed {rel}");
        std::fs::rename(&q, &p).expect("mv");
    }
    std::fs::remove_file(fx.path("lean/Axioms.lean")).expect("rm");
    assert_ne!(fx.key(), k, "removed");
}

/// The `.olean` files of a package are pinned by size and mtime, not by content.
#[test]
fn a_package_olean_of_another_size_or_mtime_misses() {
    let fx = Fx::new();
    let set = |text: &str, t: std::time::SystemTime| {
        fx.put(PACKAGE_OLEAN, text);
        let f = std::fs::File::options()
            .write(true)
            .open(fx.path(PACKAGE_OLEAN))
            .expect("open");
        f.set_modified(t).expect("mtime");
        fx.key()
    };
    let t = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
    let k = set("olean X", t);
    assert_eq!(set("olean X", t), k);
    assert_ne!(set("olean XY", t), k, "size");
    let later = t + std::time::Duration::from_nanos(1000);
    assert_ne!(set("olean X", later), k, "mtime");
}

#[test]
fn each_input_the_caller_passes_is_in_the_key() {
    let fx = Fx::new();
    let k = fx.key();
    let env = |name: &str, v: &str| {
        let e = [(name.to_string(), v.to_string())];
        fx.key_in(&e, |_| {}).expect("key")
    };
    assert_ne!(fx.try_key(|i| i.flags = "strict: talse").expect("key"), k);
    assert_ne!(
        fx.try_key(|i| i.command_source = "fn main() []")
            .expect("key"),
        k
    );
    let tool = "Lake version 5.0.0 (Lean version 4.29.0-rc5)";
    assert_ne!(fx.try_key(|i| i.tool = tool).expect("key"), k);
    assert_eq!(env("LEAN_PATH", "/x"), k);
    for (name, v) in [
        ("LEAN_PATH", "/y"),
        ("LEAN_SYSROOT", "/x"),
        ("LAKE_HOME", "/x"),
        ("ELAN_TOOLCHAIN", "stable"),
    ] {
        assert_ne!(env(name, v), k, "{name}={v}");
    }
    let none = env("PATH", "/x");
    assert_eq!(
        env("LEAN_NUM_THREADS", "4"),
        none,
        "the thread count is not"
    );
}

#[test]
fn outputs_and_lakes_own_records_are_not_in_the_key() {
    let fx = Fx::new();
    let k = fx.key();
    for rel in [
        "lean/discharge.json",
        "lean/.lake/build.log",
        "lean/.lake/pv-discharge-cache/x.json",
        "lean/.lake/build/lib/lean/ProvableContracts/A.trace",
        "lean/.lake/build/lib/lean/ProvableContracts/A.olean.hash",
        "lean/.lake/build/lib/lean/ProvableContracts/A.ilean",
    ] {
        fx.put(rel, "x");
        assert_eq!(fx.key(), k, "{rel}");
    }
    // Only at the top: the same names deeper in the tree are sources like any other.
    fx.put("lean/fixtures/discharge.json", "x");
    assert_ne!(fx.key(), k);
}

#[test]
fn a_package_override_is_in_the_key() {
    let fx = Fx::new();
    let k = fx.key();
    fx.put("lean/.lake/package-overrides.json", "{}");
    let with = fx.key();
    assert_ne!(with, k);
    fx.put("lean/.lake/package-overrides.json", "[]");
    assert_ne!(fx.key(), with);
}

#[test]
fn an_input_that_cannot_be_read_gives_no_key() {
    let fx = Fx::new();
    std::fs::remove_file(fx.path("contracts/a-v1.yaml")).expect("rm");
    assert!(fx.try_key(|_| {}).is_err(), "a contract");
    let fx = Fx::new();
    std::fs::remove_file(fx.path("lean/.lake/packages/mathlib/.git/HEAD")).expect("rm");
    assert!(fx.try_key(|_| {}).is_err(), "a package's revision");
    let fx = Fx::new();
    std::os::unix::fs::symlink(fx.path("lean"), fx.path("lean/loop")).expect("ln");
    assert!(fx.try_key(|_| {}).is_err(), "a link to a directory");
}

/// A package on a branch is keyed by the commit the branch is at, loose or packed.
#[test]
fn a_branch_checkout_is_keyed_by_its_commit() {
    let git = "lean/.lake/packages/mathlib/.git";
    let fx = Fx::new();
    let k = fx.key();
    fx.put(&format!("{git}/HEAD"), "ref: refs/heads/main\n");
    assert!(fx.try_key(|_| {}).is_err(), "it names no commit");
    fx.put(
        &format!("{git}/packed-refs"),
        "# pack-refs with: peeled\nffff xrefs/heads/main\n1d042d3e refs/heads/main\n",
    );
    assert_eq!(fx.key(), k, "packed");
    fx.put(&format!("{git}/refs/heads/main"), "2222\n");
    assert_ne!(fx.key(), k, "a loose ref wins");
}

fn measured() -> Measured {
    Measured {
        self_test: Some("ok    sha256\n".to_string()),
        rows: Some("{\"name\": \"A\"}\n".to_string()),
    }
}

#[test]
fn an_entry_is_read_back_and_leaves_no_temporary_file() {
    let d = tempfile::tempdir().expect("tempdir");
    let (k, m) = ("a".repeat(64), measured());
    assert_eq!(lookup(d.path(), &k), Ok(None));
    let p = store(d.path(), &k, &m).expect("store");
    assert_eq!(lookup(d.path(), &k), Ok(Some(m)));
    store(d.path(), &k, &Measured::default()).expect("overwrite");
    assert_eq!(lookup(d.path(), &k), Ok(Some(Measured::default())));
    let names: Vec<_> = std::fs::read_dir(p.parent().expect("dir"))
        .expect("ls")
        .flatten()
        .map(|e| e.path())
        .collect();
    assert_eq!(names, vec![p]);
}

/// Every altered byte and every truncation of an entry, and the entry of another key, is a miss.
#[test]
fn a_corrupt_or_foreign_entry_is_a_miss() {
    let d = tempfile::tempdir().expect("tempdir");
    let k = "a".repeat(64);
    let p = store(d.path(), &k, &measured()).expect("store");
    let good = std::fs::read(&p).expect("read");
    let meaning: serde_json::Value = serde_json::from_slice(&good).expect("json");
    for i in 0..good.len() {
        let mut bad = good.clone();
        bad[i] ^= 1;
        // A flip inside the layout (a space between tokens) can leave the same document.
        if serde_json::from_slice::<serde_json::Value>(&bad).ok() == Some(meaning.clone()) {
            continue;
        }
        std::fs::write(&p, &bad).expect("w");
        assert!(lookup(d.path(), &k).is_err(), "byte {i}");
        std::fs::write(&p, &good[..i]).expect("w");
        if i + 1 < good.len() {
            assert!(lookup(d.path(), &k).is_err(), "cut at {i}");
        }
    }
    let other = "b".repeat(64);
    std::fs::write(entry_path(d.path(), &other), &good).expect("w");
    let e = lookup(d.path(), &other).expect_err("foreign");
    assert!(e.contains("another key"), "{e}");
}

#[test]
fn only_the_newest_entries_are_kept() {
    let d = tempfile::tempdir().expect("tempdir");
    let name = |i: usize| format!("{i:064}");
    for i in 0..KEEP + 3 {
        let p = store(d.path(), &name(i), &measured()).expect("store");
        let t = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(i as u64);
        let f = std::fs::File::options().write(true).open(p).expect("open");
        f.set_modified(t).expect("mtime");
    }
    store(d.path(), &name(KEEP + 3), &measured()).expect("store");
    let kept = std::fs::read_dir(d.path().join(CACHE_DIR)).expect("ls");
    assert_eq!(kept.count(), KEEP);
    assert_eq!(lookup(d.path(), &name(3)), Ok(None), "the oldest went");
    assert!(lookup(d.path(), &name(KEEP + 3)).expect("read").is_some());
}

/// A source file of this module that is not in [`SOURCES`] would change the checker without changing the key.
#[test]
fn every_source_of_this_module_is_in_the_key() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/discharge");
    let mut on_disk: Vec<String> = std::fs::read_dir(dir)
        .expect("ls")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".rs") && !n.ends_with("tests.rs"))
        .collect();
    on_disk.sort();
    let listed: Vec<String> = SOURCES.iter().map(|(n, _)| (*n).to_string()).collect();
    assert_eq!(listed, on_disk);
}
