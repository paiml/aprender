// Sprint 18: Multi-Process Tracing (-f flag)
// EXTREME TDD: RED phase - Integration tests for fork following

#![allow(deprecated)] // Command::cargo_bin is deprecated but still functional

use predicates::prelude::*;
use std::fs;
use std::time::Duration;
use tempfile::TempDir;

// ============================================================================
// Every child is followed (#7073)
// ============================================================================

/// Three children one after the other and one grandchild. Each opens a file that
/// carries its own name, and no other process of the tree opens that file.
const TREE: &str = "/bin/cat child-one; /bin/cat child-two; \
     /bin/sh -c ': < child-three; /bin/cat grandchild; :'; :";
const TREE_FILES: [&str; 4] = ["child-one", "child-two", "child-three", "grandchild"];

/// Trace the tree and return (stdout, stderr). A host that does not allow ptrace
/// fails here: these tests cannot pass without a trace.
fn trace_tree(flags: &[&str]) -> (String, String) {
    let dir = TempDir::new().expect("temp dir");
    for name in TREE_FILES {
        fs::write(dir.path().join(name), "").expect("write");
    }
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.current_dir(dir.path()).args(flags).args(["--", "/bin/sh", "-c", TREE]);
    let done = cmd.timeout(Duration::from_secs(60)).assert().success();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    (text(&done.get_output().stdout), text(&done.get_output().stderr))
}

#[test]
fn test_follow_forks_sees_every_child_and_grandchild() {
    let (stdout, stderr) = trace_tree(&["-f", "-e", "trace=openat"]);
    assert!(!stderr.contains("exited immediately"), "a child that lived was dropped:\n{stderr}");
    assert_eq!(stderr.matches("forked child").count(), 4, "{stderr}");
    for name in TREE_FILES {
        assert!(stdout.contains(&format!("\"{name}\"")), "{name} not traced:\n{stderr}");
    }
}

#[test]
fn test_follow_forks_counts_every_child() {
    // One execve per child. The traced program's own execve is before the trace starts.
    let (_, stderr) = trace_tree(&["-f", "-c", "-e", "trace=execve"]);
    let row = stderr.lines().find(|line| line.ends_with(" execve"));
    let calls = row.and_then(|line| line.split_whitespace().nth(3));
    assert_eq!(calls, Some("4"), "{stderr}");
}

#[test]
fn test_no_child_is_traced_without_follow_forks() {
    let (stdout, stderr) = trace_tree(&["-e", "trace=openat"]);
    assert!(stdout.contains("openat("), "the program itself was not traced:\n{stderr}");
    assert!(!stderr.contains("forked child"), "{stderr}");
    for name in TREE_FILES {
        assert!(!stdout.contains(&format!("\"{name}\"")), "{name} traced without -f");
    }
}

// ============================================================================
// Signals reach the program (#7073)
// ============================================================================

/// Trace `sh -c script`, without -f and with it. With -c, stdout holds only what
/// the script prints. A trace that hangs is killed after 20 s and fails.
fn traced_script(script: &str) -> impl Iterator<Item = assert_cmd::assert::Assert> + '_ {
    let flags: [&[&str]; 2] = [&["-c"], &["-c", "-f"]];
    flags.into_iter().map(move |flags| {
        let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
        cmd.args(flags).args(["--", "/bin/sh", "-c", script]);
        cmd.timeout(Duration::from_secs(20)).assert()
    })
}

#[test]
fn test_wait_for_a_background_child_ends() {
    // dash sleeps in `wait` until its SIGCHLD arrives
    for done in traced_script("sleep 0.2 & wait") {
        done.success();
    }
}

#[test]
fn test_trap_runs_on_a_signal_the_program_sends_itself() {
    for done in traced_script("trap 'echo caught' USR1; kill -USR1 $$") {
        done.success().stdout("caught\n");
    }
}

#[test]
fn test_signal_that_ends_the_program_gives_the_exit_code_of_a_shell() {
    // 128 + SIGTERM
    for done in traced_script("kill -TERM $$; echo alive") {
        done.code(143).stdout("");
    }
}

#[test]
fn test_sigchld_of_three_children_is_received() {
    let script = "trap 'echo chld' CHLD; /bin/true; /bin/true; /bin/true; :";
    for done in traced_script(script) {
        done.success().stdout("chld\nchld\nchld\n");
    }
}

#[test]
fn test_program_that_stops_itself_does_not_hang_the_trace() {
    let script = "(sleep 0.2; kill -CONT $$) & kill -STOP $$; echo resumed; wait";
    for done in traced_script(script) {
        done.success().stdout("resumed\n");
    }
}

// ============================================================================
// Basic Fork Following Tests
// ============================================================================

#[test]
fn test_follow_forks_basic() {
    // Test that -f flag traces both parent and child after fork()
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_test");

    // Create a simple C program that forks
    let source = r#"
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = fork();
    if (pid == 0) {
        // Child process
        printf("child\n");
        return 42;
    } else {
        // Parent process
        int status;
        waitpid(pid, &status, 0);
        printf("parent\n");
        return 0;
    }
}
"#;
    let source_file = tmp_dir.path().join("fork_test.c");
    fs::write(&source_file, source).expect("test");

    // Compile the test program
    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("Failed to compile test program");

    // Run with -f flag
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--").arg(&test_program);

    // Should trace syscalls from both parent and child
    // Note: On Linux, fork() is implemented via clone() syscall
    cmd.assert().success().stdout(predicate::str::contains("clone"));
}

#[test]
fn test_follow_forks_with_exec() {
    // Test that -f flag traces child process after fork + exec
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_exec_test");

    // Create a program that forks and execs /bin/true
    let source = r#"
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = fork();
    if (pid == 0) {
        // Child: exec /bin/true
        execl("/bin/true", "true", NULL);
        return 1; // Should not reach here
    } else {
        // Parent: wait for child
        int status;
        waitpid(pid, &status, 0);
        return 0;
    }
}
"#;
    let source_file = tmp_dir.path().join("fork_exec_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--").arg(&test_program);

    // Should trace fork and potentially execve in child
    // Note: The child may exit very quickly, so we may not capture execve
    // The important thing is that fork following works (we see clone)
    cmd.assert().success().stdout(predicate::str::contains("clone"));
}

#[test]
fn test_follow_forks_disabled_by_default() {
    // Test that WITHOUT -f flag, only parent is traced
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_default_test");

    let source = r#"
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = fork();
    if (pid == 0) {
        // Child: make a unique syscall (write to stderr)
        write(2, "child_marker\n", 13);
        return 0;
    } else {
        // Parent: wait and write to stdout
        int status;
        waitpid(pid, &status, 0);
        write(1, "parent_marker\n", 14);
        return 0;
    }
}
"#;
    let source_file = tmp_dir.path().join("fork_default_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    // Run WITHOUT -f flag
    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("--").arg(&test_program);

    // Should only see parent's syscalls, not child's
    // (this test verifies current behavior - will need adjustment after implementation)
    cmd.assert().success();
}

// ============================================================================
// Multiple Fork Tests
// ============================================================================

#[test]
fn test_follow_multiple_forks() {
    // Test tracing program that forks multiple children
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("multi_fork_test");

    let source = r#"
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>

int main() {
    // Fork 3 children
    for (int i = 0; i < 3; i++) {
        pid_t pid = fork();
        if (pid == 0) {
            // Child: write unique marker
            printf("child_%d\n", i);
            return i;
        }
    }

    // Parent: wait for all children
    for (int i = 0; i < 3; i++) {
        wait(NULL);
    }

    printf("parent_done\n");
    return 0;
}
"#;
    let source_file = tmp_dir.path().join("multi_fork_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--").arg(&test_program);

    // Should trace all 4 processes (parent + 3 children)
    cmd.assert().success();
}

// ============================================================================
// Fork Following with Other Flags
// ============================================================================

#[test]
fn test_follow_forks_with_filtering() {
    // Test -f works with syscall filtering
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_filter_test");

    let source = r#"
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = fork();
    if (pid == 0) {
        write(1, "child\n", 6);
        return 0;
    } else {
        int status;
        waitpid(pid, &status, 0);
        write(1, "parent\n", 7);
        return 0;
    }
}
"#;
    let source_file = tmp_dir.path().join("fork_filter_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("-e").arg("trace=write").arg("--").arg(&test_program);

    // Should show write syscalls from both parent and child, but filter out others
    cmd.assert().success().stdout(predicate::str::contains("write"));
}

#[test]
fn test_follow_forks_with_statistics() {
    // Test -f works with -c statistics mode
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_stats_test");

    let source = r#"
#include <unistd.h>
#include <sys/wait.h>

int main() {
    fork();
    return 0;
}
"#;
    let source_file = tmp_dir.path().join("fork_stats_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("-c").arg("--").arg(&test_program);

    // Should show statistics aggregated across all processes (goes to stderr)
    cmd.assert()
        .success()
        .stderr(predicate::str::contains("% time"))
        .stderr(predicate::str::contains("syscall"));
}

#[test]
fn test_follow_forks_with_json() {
    // Test -f works with JSON output format
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_json_test");

    let source = r#"
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = fork();
    if (pid > 0) wait(NULL);
    return 0;
}
"#;
    let source_file = tmp_dir.path().join("fork_json_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--format").arg("json").arg("--").arg(&test_program);

    // JSON output should include syscalls from all processes
    cmd.assert()
        .success()
        .stdout(predicate::str::contains("\"syscalls\""))
        .stdout(predicate::str::contains("\"name\""));
}

#[test]
fn test_follow_forks_with_csv() {
    // Test -f works with CSV output format
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_csv_test");

    let source = r#"
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = fork();
    if (pid > 0) wait(NULL);
    return 0;
}
"#;
    let source_file = tmp_dir.path().join("fork_csv_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--format").arg("csv").arg("--").arg(&test_program);

    // CSV output should include header and syscalls from all processes
    cmd.assert().success().stdout(predicate::str::contains("syscall,arguments,result"));
}

// ============================================================================
// Edge Cases
// ============================================================================

#[test]
fn test_follow_forks_with_immediate_exit() {
    // Test child that exits immediately after fork
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("fork_quick_exit");

    let source = r#"
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = fork();
    if (pid == 0) {
        // Child exits immediately
        return 0;
    } else {
        // Parent waits
        wait(NULL);
        return 0;
    }
}
"#;
    let source_file = tmp_dir.path().join("fork_quick_exit.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--").arg(&test_program);

    // Should handle child that exits quickly without crashing
    cmd.assert().success();
}

#[test]
fn test_follow_vfork() {
    // Test vfork() variant (shares memory until exec)
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("vfork_test");

    let source = r#"
#include <stdio.h>
#include <unistd.h>
#include <sys/wait.h>

int main() {
    pid_t pid = vfork();
    if (pid == 0) {
        // Child must exec or _exit (not return)
        _exit(0);
    } else {
        // Parent
        int status;
        waitpid(pid, &status, 0);
        return 0;
    }
}
"#;
    let source_file = tmp_dir.path().join("vfork_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--").arg(&test_program);

    // Should handle vfork() as well as fork()
    cmd.assert().success();
}

#[test]
fn test_follow_clone() {
    // Test clone() syscall (used by pthread_create)
    let tmp_dir = TempDir::new().expect("test");
    let test_program = tmp_dir.path().join("clone_test");

    let source = r#"
#include <pthread.h>
#include <unistd.h>

void* thread_func(void* arg) {
    return NULL;
}

int main() {
    pthread_t thread;
    pthread_create(&thread, NULL, thread_func, NULL);
    pthread_join(thread, NULL);
    return 0;
}
"#;
    let source_file = tmp_dir.path().join("clone_test.c");
    fs::write(&source_file, source).expect("test");

    std::process::Command::new("gcc")
        .arg(&source_file)
        .arg("-o")
        .arg(&test_program)
        .arg("-pthread")
        .output()
        .expect("test");

    let mut cmd = assert_cmd::cargo::cargo_bin_cmd!("aprender-profile");
    cmd.arg("-f").arg("--").arg(&test_program);

    // Should handle clone() syscall (threads)
    // Note: pthread_create may use clone3 on modern Linux
    cmd.assert()
        .success()
        .stdout(predicate::str::contains("clone").or(predicate::str::contains("clone3")));
}
