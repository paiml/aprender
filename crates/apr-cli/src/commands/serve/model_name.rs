//! What `apr serve run <MODEL>` means when `<MODEL>` is not a file on disk.
//!
//! `apr run` and `apr chat` download a model they are given by name. `apr serve run` only looked
//! the name up among models already downloaded, so a fresh machine or container answered
//! "File not found" for a name the other two verbs accept.

use crate::error::{CliError, Result};
use std::path::{Path, PathBuf};

/// Whether `arg` names a model to fetch, as opposed to a local path that does not exist.
///
/// A mistyped path (`models/tiny.gguf`) has to stay a "File not found": treating every argument
/// with a slash as a HuggingFace repo would turn the typo into a network request. `models/tiny`
/// cannot be told from `org/repo`, so it counts as a name, as it does for `apr run`.
pub(crate) fn names_a_model(arg: &str) -> bool {
    arg.starts_with("hf://")
        || arg.starts_with("https://")
        || arg.starts_with("http://")
        || crate::commands::serve_plan::is_bare_repo(arg)
        || crate::commands::aliases::resolve_short_name(arg).is_some()
}

/// Turn the `serve run` argument into a file to serve and the name to publish it under.
///
/// In order: a path on disk, a model already in the store, then a download through the resolver
/// `apr run` uses. With `offline` set the last step reports a cache miss instead.
pub(crate) fn resolve(file: &Path, offline: bool) -> Result<(PathBuf, Option<String>)> {
    let arg = file.to_string_lossy();
    if !file.exists() {
        if let Some(found) = in_store(&arg)? {
            return Ok(found);
        }
        if !names_a_model(&arg) {
            return Err(CliError::FileNotFound(file.to_path_buf()));
        }
        let source = crate::commands::run::resolve_model_source(&arg, offline, true)?;
        let fetched = crate::commands::run::resolve_model(&source, false, offline)?;
        // Same published name on the first start (download) as on the next one (store hit).
        if let Some(found) = in_store(&arg)? {
            return Ok(found);
        }
        return with_store_name(&fetched);
    }
    with_store_name(file)
}

fn in_store(arg: &str) -> Result<Option<(PathBuf, Option<String>)>> {
    crate::commands::pull::store_path_for_name(arg)
        .map(|p| crate::error::resolve_model_path(&p).map(|p| (p, Some(arg.to_string()))))
        .transpose()
}

fn with_store_name(path: &Path) -> Result<(PathBuf, Option<String>)> {
    let path = crate::error::resolve_model_path(path)?;
    let name = crate::commands::pull::store_name_for_path(&path);
    Ok((path, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_that_can_be_fetched() {
        for arg in [
            "hf://org/repo",
            "hf://org/repo/model.gguf",
            "https://example.com/model.gguf",
            "http://example.com/model.gguf",
            "org/repo",
            "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        ] {
            assert!(names_a_model(arg), "{arg} names a model");
        }
    }

    #[test]
    fn missing_paths_are_not_names() {
        for arg in [
            "model.gguf",
            "models/tiny.gguf",
            "./tiny",
            "./org/repo",
            "../org/repo",
            "/org/repo",
            "a/b/c",
            "/no/such/dir",
        ] {
            assert!(!names_a_model(arg), "{arg} is a path");
        }
    }

    #[test]
    fn a_missing_path_is_file_not_found_without_the_network() {
        let missing = Path::new("no-such-dir/tiny.gguf");
        match resolve(missing, false) {
            Err(CliError::FileNotFound(p)) => assert_eq!(p, missing),
            other => panic!("expected FileNotFound, got {other:?}"),
        }
    }

    #[test]
    fn an_uncached_name_reaches_the_resolver_and_offline_refuses_it() {
        for arg in [
            "hf://no-such-org-9744/no-such-repo",
            "no-such-org-9744/no-such-repo",
            "https://no-such-host-9744.invalid/model.gguf",
        ] {
            let err = resolve(Path::new(arg), true).expect_err("not cached");
            assert!(err.to_string().contains("OFFLINE MODE"), "{arg}: {err}");
        }
    }

    #[test]
    fn a_file_on_disk_wins() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("tiny.gguf");
        std::fs::write(&file, b"GGUF").expect("write");
        let (path, name) = resolve(&file, true).expect("local file");
        assert_eq!(path, file);
        assert_eq!(name, None);
    }
}
