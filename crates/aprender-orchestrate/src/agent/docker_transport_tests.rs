use super::*;
use crate::agent::file_tracker::{FileCreatePolicy, FileTracker, FileTrackerError};
use std::collections::BTreeMap;
use std::sync::Mutex;
use tempfile::TempDir;

/// Helper to craft a raw 512-byte POSIX ustar header with a valid checksum.
fn craft_raw_tar(name: &str, typeflag: u8, mode: u32, payload: &[u8]) -> Vec<u8> {
    let mut header = [0u8; 512];
    let name_bytes = name.as_bytes();
    header[..name_bytes.len()].copy_from_slice(name_bytes);
    write_octal_field(&mut header[100..108], u64::from(mode)).unwrap();
    write_octal_field(&mut header[108..116], 0).unwrap();
    write_octal_field(&mut header[116..124], 0).unwrap();
    write_octal_field(&mut header[124..136], payload.len() as u64).unwrap();
    write_octal_field(&mut header[136..148], 0).unwrap();
    header[148..156].fill(b' ');
    header[156] = typeflag;
    header[257..263].copy_from_slice(b"ustar\0");
    header[263..265].copy_from_slice(b"00");

    let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
    header[148..156].copy_from_slice(format!("{sum:06o}\0 ").as_bytes());

    let padded = round_up_tar_block(payload.len());
    let mut out = Vec::with_capacity(512 + padded + 1024);
    out.extend_from_slice(&header);
    out.extend_from_slice(payload);
    out.resize(512 + padded + 1024, 0);
    out
}

#[derive(Debug, Clone)]
enum FakeFsEntry {
    File { content: Vec<u8>, mode: u32 },
    Symlink,
    Fifo,
}

#[derive(Debug, Default)]
struct FakeDockerState {
    invocations: Vec<DockerCliInvocation>,
    containers: BTreeMap<String, BTreeMap<String, FakeFsEntry>>,
    next_id: u32,
    exec_handler: Option<ExecStub>,
    force_cp_stdout_truncated: bool,
    ps_override_stdout: Option<String>,
}

#[derive(Debug, Clone)]
struct ExecStub {
    exit_code: Option<i32>,
    timed_out: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    stdout_truncated: bool,
    stderr_truncated: bool,
}

/// Deterministic in-memory [`DockerCliRunner`] that simulates `run`, `cp`, `exec`, `rm`, and `ps`.
struct FakeDockerRunner {
    state: Mutex<FakeDockerState>,
}

impl FakeDockerRunner {
    fn new() -> Self {
        Self { state: Mutex::new(FakeDockerState::default()) }
    }

    fn set_entry(&self, cid: &str, path: &str, entry: FakeFsEntry) {
        let mut st = self.state.lock().unwrap();
        st.containers.entry(cid.to_string()).or_default().insert(path.to_string(), entry);
    }

    fn set_exec_stub(&self, stub: ExecStub) {
        self.state.lock().unwrap().exec_handler = Some(stub);
    }

    fn invocations(&self) -> Vec<DockerCliInvocation> {
        self.state.lock().unwrap().invocations.clone()
    }
}

fn ok_output(stdout: Vec<u8>) -> DockerCliOutput {
    DockerCliOutput {
        exit_code: Some(0),
        timed_out: false,
        stdout,
        stderr: Vec::new(),
        stdout_truncated: false,
        stderr_truncated: false,
        duration_ms: 1,
    }
}

fn err_output(code: i32, stderr: &str) -> DockerCliOutput {
    DockerCliOutput {
        exit_code: Some(code),
        timed_out: false,
        stdout: Vec::new(),
        stderr: stderr.as_bytes().to_vec(),
        stdout_truncated: false,
        stderr_truncated: false,
        duration_ms: 1,
    }
}

fn handle_fake_cp_from(st: &FakeDockerState, src: &str) -> DockerCliOutput {
    let Some((cid, cpath)) = src.split_once(':') else {
        return err_output(1, "invalid cp source");
    };
    let rel = cpath.strip_prefix(&format!("{CONTAINER_WORKSPACE_ROOT}/")).unwrap_or(cpath);
    let Some(fs_map) = st.containers.get(cid) else {
        return err_output(1, "Error response from daemon: No such container");
    };
    if st.force_cp_stdout_truncated {
        return DockerCliOutput {
            exit_code: Some(0),
            timed_out: false,
            stdout: vec![0u8; 512],
            stderr: Vec::new(),
            stdout_truncated: true,
            stderr_truncated: false,
            duration_ms: 1,
        };
    }
    let Some(entry) = fs_map.get(rel) else {
        return err_output(1, &format!("Could not find the file {cpath} in container {cid}"));
    };
    let basename = rel.rsplit('/').next().unwrap_or(rel);
    let tar = match entry {
        FakeFsEntry::File { content, mode } => craft_raw_tar(basename, b'0', *mode, content),
        FakeFsEntry::Symlink => craft_raw_tar(basename, b'2', 0o777, &[]),
        FakeFsEntry::Fifo => craft_raw_tar(basename, b'6', 0o600, &[]),
    };
    ok_output(tar)
}

fn handle_fake_cp_to(
    st: &mut FakeDockerState,
    dst: &str,
    stdin: Option<&[u8]>,
) -> Result<DockerCliOutput, TransportError> {
    let Some((cid, _)) = dst.split_once(':') else {
        return Ok(err_output(1, "invalid cp destination"));
    };
    let Some(tar_in) = stdin else {
        return Ok(err_output(1, "missing tar stdin"));
    };
    let raw_name = extract_ustar_full_name(&tar_in[..512])?;
    let wp = WorkspacePath::parse(&raw_name)?;
    let decoded = decode_ustar_single_file(tar_in, &wp, MAX_READ_BYTES)?;
    let Some(fs_map) = st.containers.get_mut(cid) else {
        return Ok(err_output(1, "Error response from daemon: No such container"));
    };
    fs_map.insert(
        decoded.path.as_str().to_string(),
        FakeFsEntry::File { content: decoded.content, mode: decoded.mode },
    );
    Ok(ok_output(Vec::new()))
}

#[async_trait]
impl DockerCliRunner for FakeDockerRunner {
    async fn run(
        &self,
        invocation: DockerCliInvocation,
    ) -> Result<DockerCliOutput, TransportError> {
        let mut st = self.state.lock().unwrap();
        st.invocations.push(invocation.clone());

        let sub = invocation.args.first().map(String::as_str).unwrap_or("");
        match sub {
            "run" => {
                st.next_id += 1;
                let cid = format!("deadbeef{:04x}", st.next_id);
                st.containers.insert(cid.clone(), BTreeMap::new());
                Ok(ok_output(format!("{cid}\n").into_bytes()))
            }
            "cp" => {
                if invocation.args[2] == "-" {
                    Ok(handle_fake_cp_from(&st, &invocation.args[1]))
                } else {
                    handle_fake_cp_to(&mut st, &invocation.args[2], invocation.stdin.as_deref())
                }
            }
            "exec" => {
                let out = st.exec_handler.clone().map_or_else(
                    || ok_output(b"ok\n".to_vec()),
                    |stub| DockerCliOutput {
                        exit_code: stub.exit_code,
                        timed_out: stub.timed_out,
                        stdout: stub.stdout,
                        stderr: stub.stderr,
                        stdout_truncated: stub.stdout_truncated,
                        stderr_truncated: stub.stderr_truncated,
                        duration_ms: 5,
                    },
                );
                Ok(out)
            }
            "rm" => {
                let cid = invocation.args.last().map(String::as_str).unwrap_or("");
                if st.containers.remove(cid).is_some() {
                    Ok(ok_output(format!("{cid}\n").into_bytes()))
                } else {
                    Ok(err_output(
                        1,
                        &format!("Error response from daemon: No such container: {cid}"),
                    ))
                }
            }
            "ps" => {
                if let Some(ref custom) = st.ps_override_stdout {
                    return Ok(ok_output(custom.as_bytes().to_vec()));
                }
                let ids: Vec<String> = st.containers.keys().cloned().collect();
                Ok(ok_output(ids.join("\n").into_bytes()))
            }
            other => Ok(err_output(1, &format!("unsupported mock docker subcommand: {other}"))),
        }
    }
}

#[test]
fn docker_user_validation_enforces_non_root_numeric() {
    assert_eq!(DockerUser::default(), DockerUser { uid: 1000, gid: 1000 });
    assert_eq!(DockerUser::parse("65532:65532").unwrap(), DockerUser { uid: 65532, gid: 65532 });
    assert_eq!(DockerUser::new(1001, 1002).unwrap().as_flag_value(), "1001:1002");

    assert!(matches!(DockerUser::new(0, 1000), Err(TransportError::PolicyDenied(_))));
    assert!(matches!(DockerUser::new(1000, 0), Err(TransportError::PolicyDenied(_))));
    assert!(matches!(DockerUser::parse("0:0"), Err(TransportError::PolicyDenied(_))));
    assert!(matches!(DockerUser::parse("root:root"), Err(TransportError::InvalidRequest(_))));
    assert!(matches!(DockerUser::parse("1000"), Err(TransportError::InvalidRequest(_))));
    assert!(matches!(DockerUser::parse("1000:"), Err(TransportError::InvalidRequest(_))));
    assert!(matches!(DockerUser::parse(":1000"), Err(TransportError::InvalidRequest(_))));
}

#[test]
fn network_policy_validation_defaults_to_none_and_checks_opt_ins() {
    assert_eq!(DockerNetworkPolicy::default(), DockerNetworkPolicy::None);
    assert!(DockerNetworkPolicy::None.validate().is_ok());
    assert!(DockerNetworkPolicy::Named("agent_net-1.0".into()).validate().is_ok());
    assert!(DockerNetworkPolicy::Named("-bad".into()).validate().is_err());
    assert!(DockerNetworkPolicy::Named("bad net".into()).validate().is_err());
    for reserved in ["host", "HOST", "default", "none"] {
        assert!(matches!(
            DockerNetworkPolicy::Named(reserved.into()).validate(),
            Err(TransportError::PolicyDenied(_))
        ));
        assert!(matches!(
            DockerNetworkPolicy::HostMcpBridge {
                network_name: reserved.into(),
                allowed_ports: vec![3000],
            }
            .validate(),
            Err(TransportError::PolicyDenied(_))
        ));
    }

    let valid_bridge = DockerNetworkPolicy::HostMcpBridge {
        network_name: "mcp-bridge".into(),
        allowed_ports: vec![3000, 8080],
    };
    assert!(valid_bridge.validate().is_ok());

    let empty_ports = DockerNetworkPolicy::HostMcpBridge {
        network_name: "mcp-bridge".into(),
        allowed_ports: vec![],
    };
    assert!(empty_ports.validate().is_err());

    let zero_port = DockerNetworkPolicy::HostMcpBridge {
        network_name: "mcp-bridge".into(),
        allowed_ports: vec![0],
    };
    assert!(zero_port.validate().is_err());
}

#[test]
fn image_ref_and_host_mount_validation_reject_injection() {
    assert!(validate_image_ref("debian:bookworm-slim").is_ok());
    assert!(validate_image_ref("ghcr.io/paiml/aprender@sha256:abcdef012345").is_ok());
    assert!(validate_image_ref("").is_err());
    assert!(validate_image_ref("--privileged").is_err());
    assert!(validate_image_ref("debian:latest --privileged").is_err());
    assert!(validate_image_ref("debian:latest\n--cap-add=ALL").is_err());
    assert!(validate_image_ref("debian:latest\0").is_err());

    assert!(validate_host_mount_path_str("/home/user/workspace").is_ok());
    assert!(validate_host_mount_path_str("/tmp/bad,dst=/etc").is_err());
    assert!(validate_host_mount_path_str("/tmp/bad\"quote").is_err());
    assert!(validate_host_mount_path_str("/tmp/bad\x07bell").is_err());
    assert!(validate_host_mount_path_str("/tmp/bad\x7fdel").is_err());
    assert!(validate_host_mount_path_str("/tmp/bad\npath").is_err());
    assert!(validate_host_mount_path_str("/tmp/bad\0path").is_err());
}

#[test]
fn build_run_args_includes_all_hardening_flags_and_zero_shell() {
    let dir = TempDir::new().unwrap();
    let cfg = DockerTransportConfig::new("debian:bookworm-slim", dir.path(), "sess-42");
    let args = build_run_args(&cfg, "/srv/workspace").unwrap();

    assert_eq!(args[0], "run");
    assert_eq!(args[1], "-d");
    assert!(args.contains(&"--init".to_string()));
    assert!(args.contains(&"--read-only".to_string()));
    assert!(args.windows(2).any(|w| w == ["--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=64m"]));
    assert!(args.contains(&"--cap-drop=ALL".to_string()));
    assert!(args.contains(&"--security-opt=no-new-privileges:true".to_string()));
    assert!(args.contains(&"--pids-limit=256".to_string()));
    assert!(args.contains(&"--memory=1024m".to_string()));
    assert!(args.contains(&"--memory-swap=1024m".to_string()));
    assert!(args.windows(2).any(|w| w == ["--user", "1000:1000"]));
    assert!(args.contains(&"--network=none".to_string()));
    assert!(args
        .windows(2)
        .any(|w| w == ["--mount", "type=bind,src=/srv/workspace,dst=/workspace"]));
    assert!(args.windows(2).any(|w| w == ["--workdir", "/workspace"]));
    assert!(args.windows(2).any(|w| w == ["--label", "aprender.agent.owner=aprender-orchestrate"]));
    assert!(args.windows(2).any(|w| w == ["--label", "aprender.agent.session=sess-42"]));
    assert!(args.windows(2).any(|w| w == ["--entrypoint", "sleep"]));
    assert_eq!(args[args.len() - 2], "debian:bookworm-slim");
    assert_eq!(args[args.len() - 1], "infinity");
    // No shell invocation anywhere.
    assert!(!args.iter().any(|a| a == "/bin/sh" || a == "sh" || a == "-c"));
}

#[test]
fn build_run_args_supports_host_mcp_bridge_opt_in() {
    let dir = TempDir::new().unwrap();
    let mut cfg = DockerTransportConfig::new("alpine:3.20", dir.path(), "sess-mcp");
    cfg.network = DockerNetworkPolicy::HostMcpBridge {
        network_name: "mcp-net".into(),
        allowed_ports: vec![3000, 9000],
    };
    let args = build_run_args(&cfg, "/srv/ws").unwrap();
    assert!(args.contains(&"--network=mcp-net".to_string()));
    assert!(args.contains(&"--add-host=host.docker.internal:host-gateway".to_string()));
    assert!(args.windows(2).any(|w| w == ["--label", "aprender.agent.mcp_ports=3000,9000"]));
}

#[test]
fn build_exec_cp_rm_reap_args_are_fixed_argv() {
    let cwd = WorkspacePath::parse("crates/core").unwrap();
    let req = ExecRequest::new("cargo", vec!["test".into(), "; rm -rf /".into()])
        .with_cwd(cwd)
        .with_env("RUST_BACKTRACE", "1");
    let exec_args = build_exec_args("cid1234", &req).unwrap();
    assert_eq!(
        exec_args,
        vec![
            "exec",
            "-w",
            "/workspace/crates/core",
            "-e",
            "RUST_BACKTRACE=1",
            "cid1234",
            "cargo",
            "test",
            "; rm -rf /",
        ]
    );

    let file = WorkspacePath::parse("src/main.rs").unwrap();
    let cp_from = build_cp_from_args("cid1234", &file).unwrap();
    assert_eq!(cp_from, vec!["cp", "cid1234:/workspace/src/main.rs", "-"]);
    assert!(!cp_from.contains(&"-L".to_string()));

    let cp_to = build_cp_to_args("cid1234", None).unwrap();
    assert_eq!(cp_to, vec!["cp", "-", "cid1234:/workspace"]);

    let rm_args = build_rm_args("cid1234").unwrap();
    assert_eq!(rm_args, vec!["rm", "-f", "cid1234"]);

    let reap_all = build_reap_list_args(None).unwrap();
    assert_eq!(
        reap_all,
        vec!["ps", "-a", "-q", "--filter", "label=aprender.agent.owner=aprender-orchestrate"]
    );
    let reap_one = build_reap_list_args(Some("sess-9")).unwrap();
    assert_eq!(
        reap_one,
        vec![
            "ps",
            "-a",
            "-q",
            "--filter",
            "label=aprender.agent.owner=aprender-orchestrate",
            "--filter",
            "label=aprender.agent.session=sess-9",
        ]
    );
}

#[test]
fn ustar_roundtrip_handles_empty_small_multiblock_and_long_prefix_paths() {
    let cases = [
        ("empty.txt".to_string(), b"".to_vec(), 0o644u32, false),
        ("src/lib.rs".to_string(), b"pub fn hi() {}\n".to_vec(), 0o444u32, true),
        ("big.bin".to_string(), vec![0xAB; 2049], 0o600u32, false),
        (
            format!("{}/{}/leaf.rs", "a".repeat(60), "b".repeat(60)),
            b"long path ok".to_vec(),
            0o644u32,
            false,
        ),
    ];

    for (raw_path, content, mode, expected_ro) in cases {
        let wp = WorkspacePath::parse(&raw_path).unwrap();
        let tar = encode_ustar_file(&wp, &content, mode).unwrap();
        assert_eq!(tar.len() % 512, 0);
        let decoded = decode_ustar_single_file(&tar, &wp, MAX_READ_BYTES).unwrap();
        assert_eq!(decoded.path, wp);
        assert_eq!(decoded.content, content);
        assert_eq!(decoded.mode, mode);
        assert_eq!(decoded.readonly, expected_ro);
    }
}

#[test]
fn ustar_decoder_rejects_bad_checksum_symlinks_hardlinks_devices_traversal_and_smuggling() {
    let wp = WorkspacePath::parse("src/file.txt").unwrap();

    // 1. Bad checksum
    let mut bad_cksum = encode_ustar_file(&wp, b"hello", 0o644).unwrap();
    bad_cksum[0] ^= 0x01;
    assert!(matches!(
        decode_ustar_single_file(&bad_cksum, &wp, MAX_READ_BYTES),
        Err(TransportError::Io(_))
    ));

    // 2. Symlink ('2') and Hardlink ('1')
    let symlink_tar = craft_raw_tar("file.txt", b'2', 0o777, &[]);
    assert!(matches!(
        decode_ustar_single_file(&symlink_tar, &wp, MAX_READ_BYTES),
        Err(TransportError::SymlinkBlocked(_))
    ));
    let hardlink_tar = craft_raw_tar("file.txt", b'1', 0o644, &[]);
    assert!(matches!(
        decode_ustar_single_file(&hardlink_tar, &wp, MAX_READ_BYTES),
        Err(TransportError::SymlinkBlocked(_))
    ));

    // 3. Devices ('3', '4'), FIFO ('6'), directory ('5')
    for tf in [b'3', b'4', b'5', b'6'] {
        let dev_tar = craft_raw_tar("file.txt", tf, 0o600, &[]);
        assert!(matches!(
            decode_ustar_single_file(&dev_tar, &wp, MAX_READ_BYTES),
            Err(TransportError::NotRegularFile(_))
        ));
    }

    // 4. PAX/unknown typeflag ('x')
    let pax_tar = craft_raw_tar("file.txt", b'x', 0o644, &[]);
    assert!(matches!(
        decode_ustar_single_file(&pax_tar, &wp, MAX_READ_BYTES),
        Err(TransportError::PolicyDenied(_))
    ));

    // 5. Path traversal ('..' and leading '/')
    let trav_tar = craft_raw_tar("../etc/passwd", b'0', 0o644, b"root:x:0:0");
    assert!(matches!(
        decode_ustar_single_file(&trav_tar, &wp, MAX_READ_BYTES),
        Err(TransportError::EscapeAttempt(_))
    ));
    let abs_tar = craft_raw_tar("/etc/passwd", b'0', 0o644, b"root:x:0:0");
    assert!(matches!(
        decode_ustar_single_file(&abs_tar, &wp, MAX_READ_BYTES),
        Err(TransportError::EscapeAttempt(_))
    ));

    // 6. Entry name mismatch
    let wrong_name = craft_raw_tar("other.txt", b'0', 0o644, b"hijack");
    assert!(matches!(
        decode_ustar_single_file(&wrong_name, &wp, MAX_READ_BYTES),
        Err(TransportError::PolicyDenied(_))
    ));

    // 7. Oversized entry
    let big = craft_raw_tar("file.txt", b'0', 0o644, &[0u8; 64]);
    assert!(matches!(
        decode_ustar_single_file(&big, &wp, 32),
        Err(TransportError::SizeLimitExceeded { limit: 32, .. })
    ));

    // 8. Multi-entry smuggling
    let mut smuggled = craft_raw_tar("file.txt", b'0', 0o644, b"ok");
    let second = craft_raw_tar("evil.txt", b'0', 0o644, b"evil");
    smuggled.truncate(1024); // header + 1 data block
    smuggled.extend_from_slice(&second);
    assert!(matches!(
        decode_ustar_single_file(&smuggled, &wp, MAX_READ_BYTES),
        Err(TransportError::PolicyDenied(_))
    ));

    // 9. Empty EOF archive -> NotFound
    let eof_only = vec![0u8; 1024];
    assert!(matches!(
        decode_ustar_single_file(&eof_only, &wp, MAX_READ_BYTES),
        Err(TransportError::NotFound(_))
    ));

    // 10. Unaligned / truncated archive -> Io
    assert!(matches!(
        decode_ustar_single_file(&[0u8; 100], &wp, MAX_READ_BYTES),
        Err(TransportError::Io(_))
    ));
}

#[tokio::test]
async fn docker_transport_full_lifecycle_read_write_stat_exec_close() {
    let dir = TempDir::new().unwrap();
    let runner = Arc::new(FakeDockerRunner::new());
    let cfg = DockerTransportConfig::new("debian:bookworm-slim", dir.path(), "sess-lifecycle");

    let transport = DockerTransport::start_with_runner(cfg, runner.clone()).await.unwrap();
    assert_eq!(transport.workspace_root(), fs::canonicalize(dir.path()).unwrap());
    assert!(transport.container_id().starts_with("deadbeef"));

    let path = WorkspacePath::parse("src/hello.txt").unwrap();

    // Missing file: stat -> None, read -> NotFound, write(create_if_missing=false) -> NotFound
    assert_eq!(transport.stat_file(&path).await.unwrap(), None);
    assert!(matches!(transport.read_file(&path, 1024).await, Err(TransportError::NotFound(_))));
    assert!(matches!(
        transport.write_file(&path, b"nope", false).await,
        Err(TransportError::NotFound(_))
    ));

    // Create file via write_file(create_if_missing=true)
    let stat = transport.write_file(&path, b"hello docker", true).await.unwrap();
    assert_eq!(stat.len, 12);
    assert_eq!(stat.content_blake3, *blake3::hash(b"hello docker").as_bytes());
    assert!(!stat.readonly);

    // Read back and stat
    let bytes = transport.read_file(&path, 1024).await.unwrap();
    assert_eq!(bytes, b"hello docker");
    let stat2 = transport.stat_file(&path).await.unwrap().unwrap();
    assert_eq!(stat2.content_blake3, stat.content_blake3);

    // Overwrite existing with create_if_missing=false
    let stat3 = transport.write_file(&path, b"updated!", false).await.unwrap();
    assert_eq!(stat3.len, 8);
    assert_eq!(transport.read_file(&path, 1024).await.unwrap(), b"updated!");

    // Size limit enforcement on read and write
    assert!(matches!(
        transport.read_file(&path, 4).await,
        Err(TransportError::SizeLimitExceeded { limit: 4, .. })
    ));
    let oversized = vec![b'x'; MAX_READ_BYTES + 1];
    assert!(matches!(
        transport.write_file(&path, &oversized, true).await,
        Err(TransportError::SizeLimitExceeded { .. })
    ));

    // Symlink & FIFO entries inside container are blocked
    let sym = WorkspacePath::parse("link.txt").unwrap();
    runner.set_entry(transport.container_id(), "link.txt", FakeFsEntry::Symlink);
    assert!(matches!(
        transport.read_file(&sym, 1024).await,
        Err(TransportError::SymlinkBlocked(_))
    ));
    assert!(matches!(
        transport.write_file(&sym, b"clobber", true).await,
        Err(TransportError::SymlinkBlocked(_))
    ));

    let fifo = WorkspacePath::parse("pipe.fifo").unwrap();
    runner.set_entry(transport.container_id(), "pipe.fifo", FakeFsEntry::Fifo);
    assert!(matches!(transport.stat_file(&fifo).await, Err(TransportError::NotRegularFile(_))));

    // Exec inside container
    runner.set_exec_stub(ExecStub {
        exit_code: Some(0),
        timed_out: false,
        stdout: b"cargo ok\n".to_vec(),
        stderr: Vec::new(),
        stdout_truncated: false,
        stderr_truncated: false,
    });
    let exec_res = transport
        .exec(ExecRequest::new("cargo", vec!["check".into()]).with_env("CI", "1"))
        .await
        .unwrap();
    assert_eq!(exec_res.exit_code, Some(0));
    assert!(!exec_res.timed_out);
    assert_eq!(exec_res.stdout, b"cargo ok\n");

    // Close removes container, is idempotent, and rejects subsequent ops with Cancelled
    transport.close().await.unwrap();
    transport.close().await.unwrap();
    assert!(matches!(transport.read_file(&path, 1024).await, Err(TransportError::Cancelled)));
    assert!(matches!(
        transport.write_file(&path, b"x", true).await,
        Err(TransportError::Cancelled)
    ));
    assert!(matches!(transport.stat_file(&path).await, Err(TransportError::Cancelled)));
    assert!(matches!(
        transport.exec(ExecRequest::new("true", vec![])).await,
        Err(TransportError::Cancelled)
    ));

    // Verify `docker rm -f <cid>` was invoked exactly once
    let rm_calls: Vec<_> = runner
        .invocations()
        .into_iter()
        .filter(|inv| inv.args.first().map(String::as_str) == Some("rm"))
        .collect();
    assert_eq!(rm_calls.len(), 1);
    assert_eq!(rm_calls[0].args, vec!["rm", "-f", transport.container_id()]);
}

#[tokio::test]
async fn docker_transport_cp_truncation_returns_size_limit_exceeded() {
    let dir = TempDir::new().unwrap();
    let runner = Arc::new(FakeDockerRunner::new());
    let cfg = DockerTransportConfig::new("debian:bookworm-slim", dir.path(), "sess-trunc");
    let transport = DockerTransport::start_with_runner(cfg, runner.clone()).await.unwrap();

    runner.state.lock().unwrap().force_cp_stdout_truncated = true;
    let path = WorkspacePath::parse("huge.bin").unwrap();
    assert!(matches!(
        transport.read_file(&path, 128).await,
        Err(TransportError::SizeLimitExceeded { limit: 128, .. })
    ));
}

#[tokio::test]
async fn reap_orphaned_containers_removes_all_labeled_and_rejects_bad_ids() {
    let dir = TempDir::new().unwrap();
    let runner = Arc::new(FakeDockerRunner::new());

    // Start two leaked containers without calling close()
    let t1 = DockerTransport::start_with_runner(
        DockerTransportConfig::new("alpine:3.20", dir.path(), "sess-a"),
        runner.clone(),
    )
    .await
    .unwrap();
    let t2 = DockerTransport::start_with_runner(
        DockerTransportConfig::new("alpine:3.20", dir.path(), "sess-b"),
        runner.clone(),
    )
    .await
    .unwrap();

    let reaped = reap_orphaned_containers(runner.as_ref(), "docker", None, Duration::from_secs(10))
        .await
        .unwrap();
    assert_eq!(reaped.len(), 2);
    assert!(reaped.contains(&t1.container_id().to_string()));
    assert!(reaped.contains(&t2.container_id().to_string()));

    // Second reap finds zero remaining containers
    let reaped2 = reap_orphaned_containers(
        runner.as_ref(),
        "docker",
        Some("sess-a"),
        Duration::from_secs(10),
    )
    .await
    .unwrap();
    assert!(reaped2.is_empty());

    // Malicious docker ps output with flag-like ID is rejected
    runner.state.lock().unwrap().ps_override_stdout = Some("--all\n".to_string());
    assert!(matches!(
        reap_orphaned_containers(runner.as_ref(), "docker", None, Duration::from_secs(10)).await,
        Err(TransportError::InvalidRequest(_))
    ));
}

#[tokio::test]
async fn file_tracker_integrates_cleanly_over_docker_transport() {
    let dir = TempDir::new().unwrap();
    let runner = Arc::new(FakeDockerRunner::new());
    let cfg = DockerTransportConfig::new("debian:bookworm-slim", dir.path(), "sess-ft");
    let transport =
        Arc::new(DockerTransport::start_with_runner(cfg, runner.clone()).await.unwrap());

    let path = WorkspacePath::parse("src/app.rs").unwrap();
    runner.set_entry(
        transport.container_id(),
        "src/app.rs",
        FakeFsEntry::File { content: b"fn main() {}".to_vec(), mode: 0o644 },
    );

    let mut tracker = FileTracker::new(transport.clone(), FileCreatePolicy::Deny);

    // Unread existing file cannot be overwritten
    assert!(matches!(
        tracker.write(&path, b"fn main() { 1 }").await,
        Err(FileTrackerError::UnreadExistingFile(_))
    ));

    // Read then write succeeds
    let data = tracker.read(&path, 1024).await.unwrap();
    assert_eq!(data, b"fn main() {}");
    tracker.write(&path, b"fn main() { 2 }").await.unwrap();

    // Exec advances shell_generation and invalidates observation
    tracker.exec_shell(ExecRequest::new("true", vec![])).await.unwrap();
    assert!(matches!(
        tracker.write(&path, b"fn main() { 3 }").await,
        Err(FileTrackerError::StaleAfterShell { .. })
    ));

    // Re-read then external modification is detected
    tracker.read(&path, 1024).await.unwrap();
    runner.set_entry(
        transport.container_id(),
        "src/app.rs",
        FakeFsEntry::File { content: b"external edit".to_vec(), mode: 0o644 },
    );
    assert!(matches!(
        tracker.write(&path, b"clobber").await,
        Err(FileTrackerError::ExternalModification(_))
    ));

    transport.close().await.unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn intermediate_host_directory_symlink_is_blocked_before_docker_cp() {
    use std::os::unix::fs::symlink;

    let dir = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();
    symlink(outside.path(), dir.path().join("escape_dir")).unwrap();

    let runner = Arc::new(FakeDockerRunner::new());
    let cfg = DockerTransportConfig::new("debian:bookworm-slim", dir.path(), "sess-symdir");
    let transport = DockerTransport::start_with_runner(cfg, runner.clone()).await.unwrap();
    let calls_before = runner.invocations().len();

    let escaped = WorkspacePath::parse("escape_dir/secret.txt").unwrap();
    assert!(matches!(
        transport.read_file(&escaped, 1024).await,
        Err(TransportError::SymlinkBlocked(_))
    ));
    assert!(matches!(transport.stat_file(&escaped).await, Err(TransportError::SymlinkBlocked(_))));
    assert!(matches!(
        transport.write_file(&escaped, b"pwn", true).await,
        Err(TransportError::SymlinkBlocked(_))
    ));
    // Blocked on the host before any `docker cp` invocation occurred.
    assert_eq!(runner.invocations().len(), calls_before);
}

#[tokio::test]
async fn write_file_preserves_mode_and_blocks_readonly_overwrite() {
    let dir = TempDir::new().unwrap();
    let runner = Arc::new(FakeDockerRunner::new());
    let cfg = DockerTransportConfig::new("debian:bookworm-slim", dir.path(), "sess-mode");
    let transport = DockerTransport::start_with_runner(cfg, runner.clone()).await.unwrap();

    let exec_path = WorkspacePath::parse("bin/run.sh").unwrap();
    runner.set_entry(
        transport.container_id(),
        "bin/run.sh",
        FakeFsEntry::File { content: b"#!/bin/sh\n".to_vec(), mode: 0o755 },
    );
    transport.write_file(&exec_path, b"#!/bin/sh\necho hi\n", false).await.unwrap();
    let tar_calls: Vec<_> = runner
        .invocations()
        .into_iter()
        .filter(|inv| inv.args.first().map(String::as_str) == Some("cp") && inv.stdin.is_some())
        .collect();
    let decoded = decode_ustar_single_file(
        tar_calls.last().unwrap().stdin.as_deref().unwrap(),
        &exec_path,
        MAX_READ_BYTES,
    )
    .unwrap();
    assert_eq!(decoded.mode, 0o755);

    let ro_path = WorkspacePath::parse("locked.txt").unwrap();
    runner.set_entry(
        transport.container_id(),
        "locked.txt",
        FakeFsEntry::File { content: b"immutable".to_vec(), mode: 0o444 },
    );
    assert!(matches!(
        transport.write_file(&ro_path, b"overwrite", false).await,
        Err(TransportError::PermissionDenied(_))
    ));
}

#[test]
fn ustar_strict_magic_and_octal_parsing() {
    // GNU oldgnu magic ("ustar  \0") must not interpret bytes 345..369 as ustar prefix.
    let mut header = [0u8; 512];
    header[..8].copy_from_slice(b"file.txt");
    header[257..265].copy_from_slice(b"ustar  \0");
    header[345..357].copy_from_slice(b"12345678901\0");
    assert_eq!(extract_ustar_full_name(&header).unwrap(), "file.txt");

    // Strict octal parser rejects leading '+' and non-octal digits.
    assert!(parse_octal_field(b"+000644\0", "mode").is_err());
    assert!(parse_octal_field(b"000899\0", "mode").is_err());
    assert_eq!(parse_octal_field(b" 000644 \0", "mode").unwrap(), 0o644);
}
