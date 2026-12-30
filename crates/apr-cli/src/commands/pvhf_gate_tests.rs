//! Unit & regression tests for the PVHF-001 H6 fail-closed pre-upload SHACL gate (#10101).

use super::*;
use std::os::unix::fs::PermissionsExt;

fn write_stub_pv(dir: &Path, exit_code: i32, msg: &str) -> PathBuf {
    let p = dir.join("pv-stub.sh");
    let body = format!("#!/bin/sh\necho '{msg}'\nexit {exit_code}\n");
    std::fs::write(&p, body).expect("write stub");
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    p
}

#[test]
fn gate_passes_when_pv_shape_validate_exits_zero() {
    let dir = tempfile::tempdir().expect("tempdir");
    let card = dir.path().join("model_card.nt");
    let shapes = dir.path().join("hf-model-card-v1.ttl");
    std::fs::write(&card, "<urn:ex:1> <urn:ex:p> \"ok\" .\n").expect("card");
    std::fs::write(&shapes, "# shapes\n").expect("shapes");
    let pv = write_stub_pv(dir.path(), 0, "CONFORMS");

    let cfg = PreUploadGateConfig {
        model_card_nt: card,
        shapes_ttl: shapes,
        pv_bin: pv,
    };
    let verdict = run_pre_upload_shacl_gate(&cfg).expect("exit 0 passes");
    assert_eq!(verdict.exit_code, 0);
    assert!(verdict.stdout.contains("CONFORMS"));
}

#[test]
fn gate_refuses_on_shacl_violation_exit_1() {
    let dir = tempfile::tempdir().expect("tempdir");
    let card = dir.path().join("model_card.nt");
    let shapes = dir.path().join("hf-model-card-v1.ttl");
    std::fs::write(&card, "<urn:ex:1> <urn:ex:p> \"bad\" .\n").expect("card");
    std::fs::write(&shapes, "# shapes\n").expect("shapes");
    let pv = write_stub_pv(dir.path(), 1, "VIOLATION: missing parityPassed");

    let cfg = PreUploadGateConfig {
        model_card_nt: card,
        shapes_ttl: shapes,
        pv_bin: pv,
    };
    let err = run_pre_upload_shacl_gate(&cfg).expect_err("exit 1 must refuse upload");
    assert!(err.to_string().contains("exit 1"));
    assert!(err.to_string().contains("VIOLATION"));
}

#[test]
fn gate_refuses_missing_card_or_missing_shapes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let shapes = dir.path().join("hf-model-card-v1.ttl");
    std::fs::write(&shapes, "# shapes\n").expect("shapes");
    let pv = write_stub_pv(dir.path(), 0, "CONFORMS");

    let missing_card = PreUploadGateConfig {
        model_card_nt: dir.path().join("absent.nt"),
        shapes_ttl: shapes,
        pv_bin: pv.clone(),
    };
    assert!(run_pre_upload_shacl_gate(&missing_card)
        .expect_err("missing card refused")
        .to_string()
        .contains("missing"));

    let card = dir.path().join("model_card.nt");
    std::fs::write(&card, "<urn:ex:1> <urn:ex:p> \"ok\" .\n").expect("card");
    let missing_shapes = PreUploadGateConfig {
        model_card_nt: card,
        shapes_ttl: dir.path().join("absent.ttl"),
        pv_bin: pv,
    };
    assert!(run_pre_upload_shacl_gate(&missing_shapes)
        .expect_err("missing shapes refused")
        .to_string()
        .contains("missing shapes"));
}
