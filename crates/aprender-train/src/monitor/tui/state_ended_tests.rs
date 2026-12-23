use super::*;
use crate::monitor::tui::color::{ColorMode, TrainingPalette};
use crate::monitor::tui::dashboard::TrainingDashboard;
use crate::monitor::tui::headless::HeadlessOutput;
use crate::monitor::tui::render::render_layout_colored;
use tempfile::TempDir;

#[test]
fn resolve_status_pure_decision_table() {
    for live in [TrainingStatus::Initializing, TrainingStatus::Running, TrainingStatus::Paused] {
        assert_eq!(resolve_status(live.clone(), false, 0), live);
        assert_eq!(resolve_status(live.clone(), false, STALE_AFTER_MS), live);
        assert_eq!(resolve_status(live.clone(), false, STALE_AFTER_MS + 1), TrainingStatus::Stale);
        assert_eq!(resolve_status(live, true, 0), TrainingStatus::Stale);
    }
    for ended in [
        TrainingStatus::Completed,
        TrainingStatus::Failed("oom".into()),
        TrainingStatus::Interrupted,
        TrainingStatus::Stale,
    ] {
        assert_eq!(resolve_status(ended.clone(), true, u64::MAX), ended);
    }
}

fn write_raw_json(dir: &Path, snap: &TrainingSnapshot, pid: Option<u32>) {
    let mut val = serde_json::to_value(snap).expect("to_value");
    if let (Some(p), Some(obj)) = (pid, val.as_object_mut()) {
        obj.insert("pid".into(), serde_json::json!(p));
    }
    fs::write(dir.join("training_state.json"), serde_json::to_string_pretty(&val).expect("str"))
        .expect("write raw");
}

#[test]
fn dead_pid_reads_stale() {
    if !Path::new("/proc").is_dir() {
        return;
    }
    let dir = TempDir::new().expect("tempdir");
    let snap = TrainingSnapshot { status: TrainingStatus::Running, ..Default::default() };
    write_raw_json(dir.path(), &snap, Some(4_294_967));

    let mut state = TrainingState::new(dir.path());
    let read = state.read().expect("read").expect("some");
    assert_eq!(read.status, TrainingStatus::Stale);
}

#[test]
fn old_timestamp_without_pid_reads_stale_after_mtime_cache() {
    let dir = TempDir::new().expect("tempdir");
    let old = TrainingSnapshot {
        timestamp_ms: now_ms().saturating_sub(STALE_AFTER_MS + 60_000),
        status: TrainingStatus::Running,
        ..Default::default()
    };
    write_raw_json(dir.path(), &old, None);

    let mut state = TrainingState::new(dir.path());
    assert_eq!(state.read().expect("read").expect("some").status, TrainingStatus::Stale);

    // Fresh file without pid reads Running, then becomes Stale on cached read if timestamp ages out.
    let dir2 = TempDir::new().expect("tempdir");
    let fresh = TrainingSnapshot { status: TrainingStatus::Running, ..Default::default() };
    write_raw_json(dir2.path(), &fresh, None);
    let mut state2 = TrainingState::new(dir2.path());
    assert_eq!(state2.read().expect("read").expect("some").status, TrainingStatus::Running);
    state2.last_snapshot.as_mut().expect("cached").timestamp_ms = 0;
    assert_eq!(state2.read().expect("read").expect("some").status, TrainingStatus::Stale);
}

#[test]
fn completed_old_file_stays_completed() {
    let dir = TempDir::new().expect("tempdir");
    let done = TrainingSnapshot {
        timestamp_ms: 1,
        status: TrainingStatus::Completed,
        ..Default::default()
    };
    write_raw_json(dir.path(), &done, Some(4_294_967));

    let mut state = TrainingState::new(dir.path());
    assert_eq!(state.read().expect("read").expect("some").status, TrainingStatus::Completed);
}

#[test]
fn mark_interrupted_writes_interrupted_and_reads_back() {
    let dir = TempDir::new().expect("tempdir");
    let state = TrainingState::new(dir.path());
    let snap = TrainingSnapshot {
        epoch: 1,
        total_epochs: 2,
        step: 4,
        steps_per_epoch: 10,
        loss: 1.2,
        learning_rate: 1e-4,
        status: TrainingStatus::Running,
        ..Default::default()
    };
    state.write(&snap).expect("write");
    mark_interrupted(dir.path()).expect("mark_interrupted");

    let mut reader = TrainingState::new(dir.path());
    let read = reader.read().expect("read").expect("some");
    assert_eq!(read.status, TrainingStatus::Interrupted);
    assert_eq!(read.step, 4);
}

#[test]
fn new_statuses_are_shown_by_every_view() {
    for (status, expected) in
        [(TrainingStatus::Interrupted, "Interrupted"), (TrainingStatus::Stale, "Stale")]
    {
        let s = TrainingSnapshot { status: status.clone(), ..Default::default() };
        assert_eq!(HeadlessOutput::from(&s).status, expected);
        let _ = TrainingPalette::status_color(&status);
        let rendered = render_layout_colored(&s, 80, ColorMode::Mono);
        assert!(rendered.contains(expected), "expected {expected} in {rendered}");

        let dir = TempDir::new().expect("tempdir");
        let st = TrainingState::new(dir.path());
        st.write(&s).expect("write");
        let mut dash = TrainingDashboard::new(dir.path().to_path_buf());
        dash.refresh();
        assert_eq!(dash.is_finished(), status == TrainingStatus::Interrupted, "{status:?}");
    }
}

/// The child half of `ctrl_c_writes_interrupted`: a no-op unless that test started it.
#[test]
fn ctrl_c_child_waits_for_the_signal() {
    let Ok(dir) = std::env::var("APR_CTRL_C_DIR") else { return };
    let snap = TrainingSnapshot { status: TrainingStatus::Running, ..Default::default() };
    TrainingState::new(&dir).write(&snap).expect("write");
    std::thread::sleep(Duration::from_secs(30));
}

#[cfg(unix)]
#[test]
fn ctrl_c_writes_interrupted() {
    let dir = TempDir::new().expect("tempdir");
    let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args(["ctrl_c_child_waits_for_the_signal", "--test-threads=1"])
        .env("APR_CTRL_C_DIR", dir.path())
        .stdout(std::process::Stdio::null())
        .spawn()
        .expect("spawn child");
    let mut state = TrainingState::new(dir.path());
    assert!(state.wait_for_state(Duration::from_secs(20)).expect("wait"), "child wrote no state");
    // The handler is installed right after the first write returns its file.
    std::thread::sleep(Duration::from_millis(300));
    let pid = child.id().to_string();
    let sent = std::process::Command::new("kill").args(["-INT", &pid]).status().expect("kill");
    assert!(sent.success());

    assert_eq!(child.wait().expect("child ends").code(), Some(130));
    let mut reader = TrainingState::new(dir.path());
    assert_eq!(reader.read().expect("read").expect("some").status, TrainingStatus::Interrupted);
}

#[test]
fn a_stale_run_is_still_watched() {
    assert!(!TrainingStatus::Stale.is_ended());
}
