#![cfg(feature = "python")]
use std::io::Write;
use std::process::{Command, Stdio};

fn wisp() -> Command {
    Command::new(env!("CARGO_BIN_EXE_wisp"))
}

#[test]
fn rejects_bad_arguments_and_oversize_source() {
    let result = wisp().args(["python"]).output().unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("usage:"));
    let result = wisp()
        .args(["python", "example.py", "--worker", "/obsolete"])
        .output()
        .unwrap();
    assert!(!result.status.success());
    let mut source = tempfile::NamedTempFile::new().unwrap();
    source
        .write_all(&vec![b' '; wisp_python::MAX_SOURCE_BYTES + 1])
        .unwrap();
    let result = wisp()
        .args(["python", source.path().to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("source limit exceeded"));
}

#[test]
fn self_contained_example_and_persistent_kernel() {
    let example = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/restricted_python.py"
    );
    for args in [vec!["python", example], vec![example]] {
        // No PATH, Python home, external runtime, or library installation.
        let result = wisp()
            .args(args)
            .env_clear()
            .current_dir("/")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&result.stdout),
            "[14.0, 20.0, 30.0, 44.0]\n"
        );
    }
    let mut child = wisp()
        .arg("python-kernel")
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for code in ["a = tensor([2], 1, 1)", "print((a @ a).values())"] {
        writeln!(stdin, "{}", serde_json::to_string(code).unwrap()).unwrap();
    }
    drop(stdin);
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let responses = String::from_utf8(result.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0]["ok"], true);
    assert_eq!(responses[1]["output"], "[4.0]\n");
}

#[test]
fn scripts_cannot_read_or_modify_host_files() {
    let directory = tempfile::tempdir().unwrap();
    let secret = directory.path().join("secret.txt");
    std::fs::write(&secret, "host-only-secret").unwrap();
    let path = serde_json::to_string(secret.to_str().unwrap()).unwrap();
    for code in [format!("print(open({path}))"), format!("open({path}, 'w')")] {
        let source = directory.path().join("script.py");
        std::fs::write(&source, code).unwrap();
        let result = wisp()
            .args(["python", source.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(!String::from_utf8_lossy(&result.stdout).contains("host-only-secret"));
        assert_eq!(
            std::fs::read_to_string(&secret).unwrap(),
            "host-only-secret"
        );
    }
}

#[test]
fn python_test_and_check_commands() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("suite.py");
    std::fs::write(&path,"error('top level must not run')\ndef test_ok(t):\n t.fprintf('hello\\n')\n assert budget() == 0\ndef test_skip(t):\n t.skip('optional')\n").unwrap();
    for args in [
        vec!["check", path.to_str().unwrap()],
        vec!["test", path.to_str().unwrap()],
    ] {
        let result = wisp().args(args).output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let result = wisp()
        .args(["test", path.to_str().unwrap()])
        .output()
        .unwrap();
    let output = String::from_utf8_lossy(&result.stdout);
    assert!(output.contains("PASS test_ok"));
    assert!(output.contains("SKIP test_skip"));
}

#[test]
fn trusted_policy_kernel_transcripts_replay_and_audit_logs() {
    let dir = tempfile::tempdir().unwrap();
    let setup = dir.path().join("setup.py");
    let policy = dir.path().join("policy.json");
    let transcript = dir.path().join("transcript.jsonl");
    let log = dir.path().join("observations.jsonl");
    std::fs::write(&setup, "m=mlp([1,1]); m.W1[:]=2; m.b1[:]=0").unwrap();
    std::fs::write(&policy, r#"{"observation_budget":1}"#).unwrap();
    let mut child = wisp()
        .args([
            "kernel",
            setup.to_str().unwrap(),
            "--policy",
            policy.to_str().unwrap(),
            "--budget",
            "9",
            "--transcript",
            transcript.to_str().unwrap(),
            "--log",
            log.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        serde_json::to_string("assert budget() == 1; print(run(m,tensor([[3]])).values())")
            .unwrap()
    )
    .unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains("[6.0]"));
    assert!(std::fs::read_to_string(&log).unwrap().contains("run"));
    let mut child = wisp()
        .args([
            "wispy-kernel",
            "--policy",
            policy.to_str().unwrap(),
            "--resume",
            transcript.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for source in [
        "print(m.W1.values()); assert budget() == 0",
        "run(m,tensor([[3]]))",
    ] {
        writeln!(stdin, "{}", serde_json::to_string(source).unwrap()).unwrap();
    }
    drop(stdin);
    let result = child.wait_with_output().unwrap();
    assert!(!result.status.success());
    let output = String::from_utf8_lossy(&result.stdout);
    assert!(output.contains("[2.0]"));
    assert!(output.contains("E-BUDGET"));
}
