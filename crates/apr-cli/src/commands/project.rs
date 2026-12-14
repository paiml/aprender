//! `apr project`: base-layer `org.paiml.project` commands via `aprender_simbake`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::{CliError, Result};
use crate::{FreeText, InputFile, ProjectCommands, ProjectTransformArgs};

/// Execute an `apr project` subcommand.
pub(crate) fn run(command: &ProjectCommands, json: bool) -> Result<()> {
    match command {
        ProjectCommands::Digest { path } => {
            println!("{}", digest_output(path.as_path(), json)?);
            Ok(())
        }
        ProjectCommands::Materialize(args) => transform_cmd(args, true, json),
        ProjectCommands::Dematerialize(args) => transform_cmd(args, false, json),
    }
}

/// Verify `path` is an existing regular file and read it as UTF-8.
fn read_existing_file(path: &Path) -> Result<String> {
    if !path.exists() {
        return Err(CliError::FileNotFound(path.to_path_buf()));
    }
    if !path.is_file() {
        return Err(CliError::NotAFile(path.to_path_buf()));
    }
    Ok(std::fs::read_to_string(path)?)
}

/// Read `path` as FCPXML, validate it, and format its OPBD1 base digest as text or JSON.
fn digest_output(path: &Path, json: bool) -> Result<String> {
    let xml = read_existing_file(path)?;
    let project =
        aprender_simbake::fcpxml::read(&xml).map_err(|e| CliError::InvalidInput(e.to_string()))?;
    let digest = project.base_digest();
    if json {
        Ok(serde_json::json!({ "digest": digest }).to_string())
    } else {
        Ok(digest)
    }
}

/// Load root mappings from an optional TOML file and repeatable `ID=DIR` flags.
fn load_roots(
    roots_file: Option<&InputFile>,
    inline: &[FreeText],
) -> Result<BTreeMap<String, PathBuf>> {
    let mut map = BTreeMap::new();
    if let Some(file) = roots_file {
        let raw = read_existing_file(file.as_path())?;
        let doc: toml::Table = raw
            .parse()
            .map_err(|e: toml::de::Error| CliError::InvalidInput(e.to_string()))?;
        let table = match doc.get("roots").and_then(toml::Value::as_table) {
            Some(sub) if doc.len() == 1 => sub,
            _ => &doc,
        };
        for (id, val) in table {
            let dir = val
                .as_str()
                .ok_or_else(|| CliError::InvalidInput(format!("root `{id}` must be a string")))?;
            map.insert(id.clone(), PathBuf::from(dir));
        }
    }
    for entry in inline {
        let (id, dir) = entry.as_str().split_once('=').ok_or_else(|| {
            CliError::InvalidInput(format!("--root `{}` must be ID=DIR", entry.as_str()))
        })?;
        map.insert(id.to_string(), PathBuf::from(dir));
    }
    if map.is_empty() {
        return Err(CliError::InvalidInput("no roots provided".to_string()));
    }
    Ok(map)
}

/// Run `materialize` or `dematerialize` and write the output to `-o` or stdout.
fn transform_cmd(args: &ProjectTransformArgs, is_materialize: bool, json: bool) -> Result<()> {
    let xml = read_existing_file(args.path.as_path())?;
    let roots = load_roots(args.roots.as_ref(), &args.root)?;
    let out_xml = if is_materialize {
        aprender_simbake::materialize(&xml, &roots)
    } else {
        aprender_simbake::dematerialize(&xml, &roots)
    }
    .map_err(|e| CliError::InvalidInput(e.to_string()))?;

    if let Some(out_path) = &args.output {
        let path = out_path.as_path();
        std::fs::write(path, out_xml.as_bytes())?;
        if json {
            let v =
                serde_json::json!({"output": path.display().to_string(), "bytes": out_xml.len()});
            println!("{v}");
        } else {
            println!("wrote {} ({} bytes)", path.display(), out_xml.len());
        }
        return Ok(());
    }
    if json {
        println!("{}", serde_json::json!({ "fcpxml": out_xml }));
    } else {
        std::io::stdout().write_all(out_xml.as_bytes())?;
    }
    Ok(())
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

    #[test]
    fn load_roots_parses_toml_and_inline_and_rejects_invalid() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sec = dir.path().join("sec.toml");
        std::fs::write(&sec, "[roots]\nr0 = \"/tmp/m\"\n").expect("write");
        let s_in = InputFile::from(sec);
        let inline = [FreeText::from("r1=/tmp/o".to_string())];
        let roots = load_roots(Some(&s_in), &inline).expect("roots");
        assert_eq!(roots.get("r0"), Some(&PathBuf::from("/tmp/m")));
        assert_eq!(roots.get("r1"), Some(&PathBuf::from("/tmp/o")));

        let bad = [FreeText::from("no-equals".to_string())];
        assert_eq!(
            load_roots(None, &bad).expect_err("bad").exit_code_value(),
            4
        );
        assert_eq!(
            load_roots(None, &[]).expect_err("empty").exit_code_value(),
            4
        );

        let bad_toml = dir.path().join("bad.toml");
        std::fs::write(&bad_toml, "r0 = 42\n").expect("write");
        let b_in = InputFile::from(bad_toml);
        assert_eq!(
            load_roots(Some(&b_in), &[])
                .expect_err("int")
                .exit_code_value(),
            4
        );
    }
}
