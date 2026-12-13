//! `apr project`: base-layer `org.paiml.project` commands via `aprender_simbake`.

use std::path::Path;

use crate::error::{CliError, Result};
use crate::ProjectCommands;

/// Execute an `apr project` subcommand.
pub(crate) fn run(command: &ProjectCommands, json: bool) -> Result<()> {
    match command {
        ProjectCommands::Digest { path } => {
            let line = digest_output(path.as_path(), json)?;
            println!("{line}");
            Ok(())
        }
    }
}

/// Read `path` as FCPXML, validate it, and format its OPBD1 base digest as text or JSON.
fn digest_output(path: &Path, json: bool) -> Result<String> {
    if !path.exists() {
        return Err(CliError::FileNotFound(path.to_path_buf()));
    }
    if !path.is_file() {
        return Err(CliError::NotAFile(path.to_path_buf()));
    }
    let xml = std::fs::read_to_string(path)?;
    let project =
        aprender_simbake::fcpxml::read(&xml).map_err(|e| CliError::InvalidInput(e.to_string()))?;
    let digest = project.base_digest();
    if json {
        Ok(serde_json::json!({ "digest": digest }).to_string())
    } else {
        Ok(digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_output_matches_fixture_in_text_and_json() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../aprender-simbake/tests/fixtures/media-blob/project.fcpxml");
        let want = "b6aeefdf70e41f22b386e894744b79f073692c10b7dfbf25e09aafd7cc8852b8";
        assert_eq!(digest_output(&fixture, false).expect("text digest"), want);
        let json_str = digest_output(&fixture, true).expect("json digest");
        let v: serde_json::Value = serde_json::from_str(&json_str).expect("valid JSON");
        assert_eq!(v, serde_json::json!({ "digest": want }));
    }

    #[test]
    fn digest_output_refuses_missing_directory_and_invalid_xml() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = digest_output(&dir.path().join("missing.fcpxml"), false).expect_err("missing");
        assert_eq!(err.exit_code_value(), 3);

        let err = digest_output(dir.path(), false).expect_err("directory");
        assert_eq!(err.exit_code_value(), 3);

        let bad = dir.path().join("bad.fcpxml");
        std::fs::write(&bad, "<fcpxml/>").expect("write");
        let err = digest_output(&bad, false).expect_err("invalid fcpxml");
        assert_eq!(err.exit_code_value(), 4);
    }
}
