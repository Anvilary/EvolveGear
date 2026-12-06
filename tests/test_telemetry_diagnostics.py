"""Tests for side-call audit accounting and `te status` diagnostics."""
import json
import os
import subprocess

from tokeneconomizer.plugin import accounting, cli, fold, hook, hosts
from tokeneconomizer.plugin.context import LiveContext
from tokeneconomizer.plugin.store import Store


def test_summarize_sidecall_audit_aggregates_statuses_and_tokens(tmp_path):
    root = str(tmp_path / "te")
    st = Store(root)
    st.append("sidecall-audit.jsonl", {
        "host": "codex", "role": "judge", "status": "ok", "effective_tokens": 120.5})
    st.append("sidecall-audit.jsonl", {
        "host": "codex", "role": "proposer", "status": "timeout", "effective_tokens": None})
    st.append("sidecall-audit.jsonl", {
        "host": "claude", "role": "nudge", "status": "rejected", "effective_tokens": None})
    s = accounting.summarize_sidecall_audit(root)
    assert s["total_calls"] == 3
    assert s["ok_calls"] == 1
    assert s["timeout_calls"] == 1
    assert s["rejected_calls"] == 1
    assert s["effective_tokens"] == 120.5
    assert s["by_host"] == {"codex": 2, "claude": 1}
    assert s["by_role"] == {"judge": 1, "proposer": 1, "nudge": 1}


def test_status_json_includes_shared_and_sidecall_diagnostics(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    runner = repo / ".venv/bin/pytest"
    runner.parent.mkdir(parents=True)
    runner.write_text("#!/bin/sh\nexit 0\n")
    runner.chmod(0o755)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    te_home = str(tmp_path / "te")
    shared_dir = str(tmp_path / "shared")
    Store(te_home).append("sidecall-audit.jsonl", {
        "host": "codex", "role": "judge", "status": "ok", "effective_tokens": 42.0})

    monkeypatch.setenv("TOKENECONOMIZER_HOME", te_home)
    monkeypatch.setenv("TE_MICROSKILLS", "envfacts")
    monkeypatch.setenv("TE_SHARED_KNOWLEDGE_DIR", shared_dir)

    ctx = LiveContext.build(hosts.Codex(), str(repo))
    for i in range(3):
        tr = tmp_path / f"r{i}.jsonl"
        tr.write_text("\n".join([
            json.dumps({"type": "session_meta", "payload": {"id": f"s-{i}", "cwd": str(repo)}}),
            json.dumps({"type": "event_msg", "payload": {"type": "item_completed", "item": {
                "type": "CommandExecution", "id": "c1", "command": ["pytest"],
                "aggregated_output": "ModuleNotFoundError: No module named 'pytest'",
                "exit_code": 1, "status": "completed"}}}),
            json.dumps({"type": "event_msg", "payload": {"type": "item_completed", "item": {
                "type": "CommandExecution", "id": "c2", "command": [".venv/bin/pytest"],
                "aggregated_output": "1 passed", "exit_code": 0, "status": "completed"}}}),
        ]) + "\n")
        fold.fold_session(ctx, f"s-{i}", str(tr))

    hook.run({"hook_event_name": "SessionStart", "session_id": "s-next",
              "cwd": str(repo), "source": "startup", "turn_id": "t1"},
             dict(os.environ), host_hint="codex")

    assert cli.main(["--host", "codex", "--cwd", str(repo), "status", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["shared"]["validated"] == 1
    assert out["shared"]["distinct_hosts"] == ["codex"]
    assert out["shared"]["injected_sessions"] == 1
    assert out["sidecall_audit"]["total_calls"] == 1
    assert out["sidecall_audit"]["effective_tokens"] == 42.0
