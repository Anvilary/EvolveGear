import hashlib
import json

import pytest

from tests.test_cross_profile_learning import _git_repo
from tokeneconomizer.diagnostics.agentrx_ir import validate_ir
from tokeneconomizer.diagnostics.trajectory import diagnose, export_ir
from tokeneconomizer.plugin import cli, sidecall
from tokeneconomizer.trace.codex_diagnostics import DiagnosticCall, diagnostic_calls


def _call(num, tool, args, output, turn=1, cwd="/canary-private"):
    return DiagnosticCall(num, turn, cwd, tool, args, output)


def _findings(calls):
    return diagnose([calls])[0]["findings"]


def _code_result(body, status="completed"):
    return f"Script {status}\nWall time 0.1 seconds\nOutput:\n{body}"


def _wait(i, *, handle="38", result=None, delay=1000, turn=1):
    return _call(i, "wait", {"cell_id": handle, "yield_time_ms": delay},
                 f"Script running with cell ID {handle}\nWall time 1.0 seconds\nOutput:\n"
                 if result is None else result, turn=turn)


def test_selects_quiet_poll_streak_but_not_completion_or_interleaving():
    final = _wait(5, result=_code_result("passed"))
    findings = _findings([_wait(1), _wait(2), _wait(3), _wait(4), final])
    assert [(f["kind"], f["lines"]) for f in findings] == [("short_poll_streak", [1, 2, 3, 4])]
    for breaker in (
        _wait(3, handle="9"), _wait(3, delay=30000), _wait(3, turn=2),
        _wait(3, result="Script running with cell ID 38\nWall time 1.0 seconds\nOutput:\n" + "é" * 100),
        _wait(3, result="Script running with cell ID 52\nWall time 1.0 seconds\nOutput:\n"),
        _call(3, "exec_command", {"cmd": "git status"}, "exit code 0"),
        final,
    ):
        assert not _findings([_wait(1), _wait(2), breaker, _wait(4), final])


def test_literal_js_process_poll_is_not_a_completed_test():
    source = 'text(await tools.write_stdin({session_id:123,chars:"",yield_time_ms:1000,max_output_tokens:4200}))'
    output = _code_result('{"session_id":123,"output":""}')
    calls = [_call(i, "exec", source, output) for i in range(1, 4)]
    assert _findings(calls)[0]["kind"] == "short_poll_streak"
    for variant, result in (
        (source + '; doSomething()', output),
        (source.replace('chars:""', 'chars:"\x20"'), output),
        (source.replace("123", "session.id"), output),
        (source, _code_result('{"session_id":123,"exit_code":0,"output":""}')),
    ):
        assert not _findings([_call(i, "exec", variant, result) for i in range(1, 4)])


def test_truncation_requires_adjacent_overlapping_read_of_same_file_and_cwd():
    first = _call(1, "exec_command", {"cmd": "sed -n '1,150p' src/file.py"},
                  "Warning: truncated output\ncanary-private text")
    second = _call(2, "exec_command", {"cmd": "sed -n '130,140p' src/file.py"}, "some output")
    assert _findings([first, second])[0]["kind"] == "truncated_read_retry"
    for command in ("sed -n '151,160p' src/file.py", "sed -n '130,140p' src/other.py",
                    "sed -n '130,140p' src/file.py; pytest", "cat src/file.py"):
        assert not _findings([first, _call(2, "exec_command", {"cmd": command}, "")])
    assert not _findings([first, _call(2, "exec_command", dict(second.args, workdir="/other"), "")])
    assert not _findings([first, _call(2, "exec", "unclassified_action()", "ok"), second])


def test_patch_retries_require_explicit_context_failure_for_the_same_target():
    def patch(i, path="private.py", status="failed"):
        return _call(i, "exec", f"text(await tools.apply_patch(`*** Begin Patch\n*** Update File: {path}\n`))",
                     _code_result("Script error:\napply_patch verification failed: Failed to find expected lines",
                                  status=status))

    assert _findings([patch(1), patch(2)])[0]["kind"] == "patch_context_retries"
    assert not _findings([patch(1), patch(2, "other.py")])
    assert not _findings([patch(1), patch(2, status="completed")])


def test_recurring_failure_is_selective_and_resolved_test_cycles_are_not_waste():
    def check(i, result="Exit code 1\nfailed", cmd="pytest -q"):
        return _call(i, "exec_command", {"cmd": cmd}, result)

    assert _findings([check(1), check(2)])[0]["kind"] == "recurring_failure"
    assert not _findings([check(1), check(2), check(3, "Exit code 0\npassed")])
    assert not _findings([check(1), check(2, cmd="pytest -k small")])
    edit = _call(3, "apply_patch", "private diff", "Success")
    assert not _findings([check(1), check(2), edit, check(4, "passed")])
    assert not _findings([check(i, "statusless error-looking text") for i in range(1, 4)])
    assert not _findings([_call(i, "exec", "program()", _code_result("SyntaxError: from file"))
                          for i in range(1, 4)])
    bad = _call(1, "exec_command", {"cmd": "canary-private"}, "Error: invalid arguments: canary-secret")
    assert not _findings([bad])
    reports = diagnose([[bad], [bad]])
    assert all(r["findings"][0]["sessions"] == 2 for r in reports)
    ir = export_ir(reports)
    for case in ir:
        validate_ir(case)
        content = json.loads(case["steps"][0]["substeps"][0]["content"])
        assert content["agentrx_category"]["id"] == 3
    assert "canary" not in json.dumps(ir)
    assert export_ir(diagnose([[bad]])) == []



def test_native_process_poll_and_bounded_evidence():
    running = ("Chunk ID: ab12\nWall time: 1.0 seconds\nProcess running with session ID 23\n"
               "Original token count: 0\nOutput:\n")
    args = {"session_id": 23, "chars": "", "yield_time_ms": 1000}
    calls = [_call(i, "write_stdin", args, running) for i in range(1, 21)]
    finding, = _findings(calls)
    assert finding["kind"] == "short_poll_streak" and finding["occurrences"] == 20
    assert len(finding["lines"]) == 12
    calls[0].result_line = 4  # parallel collection, not an observed sequential retry
    assert not _findings(calls[:4])


def test_recurring_mcp_failure_requires_underlying_exit():
    args = {"language": "shell", "code": "pytest"}
    tool = "mcp__context_mode__ctx_execute"
    calls = [_call(i, tool, args, "exit 1 · 4 B\nfail") for i in (1, 2)]
    finding, = _findings(calls)
    assert finding["kind"] == "recurring_failure" and "agentrx_category" not in finding
    assert not _findings([_call(i, tool, args, "statusless error-looking text") for i in (1, 2)])
    assert not _findings([_call(i, "exec_command", {"cmd": "pytest"},
                                "Process exited with code 0\nOutput:\nExit code 1") for i in (1, 2)])


def _rollout(path, repo, sid="local-id", *, finished=True, calls=(), src="cli"):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"type": "session_meta", "payload": {"cwd": str(repo), "source": src, "id": sid}},
            {"type": "event_msg", "payload": {"type": "task_started"}}]
    for i, (tool, args, output) in enumerate(calls):
        rows += [
            {"type": "response_item", "payload": {"type": "function_call", "name": tool,
                                                 "call_id": str(i), "arguments": json.dumps(args)}},
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": str(i),
                                                 "output": [{"type": "input_text", "text": output}]}},
        ]
    if finished:
        rows.append({"type": "event_msg", "payload": {"type": "task_complete"}})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def isolated_cli(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    root = tmp_path / "unused-state"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TOKENECONOMIZER_HOME", str(root))
    monkeypatch.delenv("TE_EXPERIMENTAL", raising=False)

    def no_provider(*_args, **_kwargs):
        pytest.fail("diagnosis tried to run inference")

    monkeypatch.setattr(sidecall, "runner_for", no_provider)
    return _git_repo(tmp_path), root


def test_cli_exports_only_corroborated_cases_without_writes_or_replay(tmp_path, isolated_cli, capsys):
    repo, root = isolated_cli
    call = ("exec_command", {"cmd": "CANARY_SECRET"}, "Error: invalid arguments: CANARY_SECRET")
    a = _rollout(tmp_path / "a.jsonl", repo, sid="private-id-a", calls=[call])
    b = _rollout(tmp_path / "b.jsonl", repo, sid="private-id-b", calls=[call])
    snapshot = [p.read_bytes() for p in (a, b)]
    assert cli.main(["--cwd", repo, "diagnose", str(a), str(a), "--agentrx-ir"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert cli.main(["diagnose", "--cwd", repo, str(a), str(b), "--agentrx-ir"]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert len(report) == 2
    assert "CANARY_SECRET" not in captured.out and "private-id" not in captured.out
    assert "canary" not in captured.out and repo not in captured.out and not captured.err
    assert all(case["steps"][0]["index"] == 3 for case in report)
    assert [p.read_bytes() for p in (a, b)] == snapshot and not root.exists()


def test_cli_exclusion_guards(tmp_path, isolated_cli, capsys, monkeypatch):
    from tokeneconomizer.plugin import diagnose as command

    repo, root = isolated_cli
    trace = _rollout(tmp_path / "trace.jsonl", repo)
    reserved = tmp_path / ".held-out-restricted" / "dummy.jsonl"
    reserved.parent.mkdir()
    reserved.write_bytes(b"not a transcript")
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(reserved)
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    mode_before = root.stat().st_mode
    policy = root / "history-exclusions.json"

    def rejected(path, reason):
        assert cli.main(["diagnose", "--cwd", repo, str(path)]) == 2
        captured = capsys.readouterr()
        assert captured.out == "" and reason in captured.err

    rejected(alias, "excluded_path")
    policy.write_text('{"version":1,"session_ids":["local-id"]}')
    rejected(trace, "excluded_session_id")
    policy.write_text(json.dumps({"version": 1, "sha256": [hashlib.sha256(trace.read_bytes()).hexdigest()]}))
    rejected(trace, "excluded_content_hash")
    policy.write_text("broken policy")
    rejected(trace, "invalid_exclusion_manifest")
    policy.unlink()
    monkeypatch.setenv("TE_EXPERIMENTAL", "on")
    rejected(trace, "experimental_session")
    monkeypatch.delenv("TE_EXPERIMENTAL")
    other = _git_repo(tmp_path, "unrelated", remote="git@github.com:org/unrelated.git")
    rejected(_rollout(tmp_path / "other.jsonl", other), "other_repository")
    rejected(_rollout(tmp_path / "child.jsonl", repo, src={"subagent": "child"}), "unattributed_or_child")
    rejected(_rollout(tmp_path / "live.jsonl", repo, finished=False), "unfinished_or_incomplete")
    monkeypatch.setattr(command, "MAX_TRACE_BYTES", 4)
    rejected(trace, "trace_too_large")
    assert root.stat().st_mode == mode_before  # even CLI's normal permission helper did not run


def test_native_pairing_uses_call_ids_not_output_order(tmp_path):
    path = _rollout(tmp_path / "trace.jsonl", tmp_path,
                    calls=[("wait", {"cell_id": "1"}, "first"), ("wait", {"cell_id": "2"}, "second")])
    rows = path.read_text().splitlines()
    rows[3], rows[4], rows[5] = rows[4], rows[5], rows[3]
    path.write_text("\n".join(rows) + "\n")
    pairs = diagnostic_calls(path)
    assert [(c.args["cell_id"], c.output) for c in pairs] == [("1", "first"), ("2", "second")]
    path.write_text("\n".join(rows[:-2] + rows[-1:]) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        diagnostic_calls(path)


def test_code_mode_native_events_establish_overlap_and_truncation(tmp_path):
    p = tmp_path / "batch.jsonl"
    cwd = tmp_path.as_uri()
    rows = [{"type": "event_msg", "payload": {"type": "task_started"}}]
    for i, (rg, trunc) in enumerate((("50,160p", True), ("65,115p", False), ("68,110p", False))):
        rows += [
            {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec",
                "call_id": str(i), "input": "opaque_source()"}},
            {"type": "event_msg", "payload": {"type": "item_completed", "item": {
                "type": "CommandExecution", "source": "unified_exec_startup", "cwd": cwd,
                "command": ["/usr/bin/zsh", "-lc", f"sed -n '{rg}' src/a.py; rg -n something src/b.py"],
                "exit_code": 0}}},
            {"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": str(i),
                "output": _code_result("Warning: truncated output\n…" if trunc else "lines")}},
        ]
    rows += [{"type": "event_msg", "payload": {"type": "task_complete"}}]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    findings = diagnose([diagnostic_calls(p)])[0]["findings"]
    assert [(f["kind"], f["lines"]) for f in findings] == [
        ("truncated_read_retry", [3, 6]), ("overlapping_read_batches", [6, 9])]
    # A mutating command between reads and a JS-only guess do not qualify.
    rows[5]["payload"]["item"]["command"][2] += "; rm dest"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not diagnose([diagnostic_calls(p)])[0]["findings"]


def test_native_claude_and_antigravity_keep_source_lines_and_exclude_running(tmp_path, isolated_cli, capsys):
    from tests.test_cross_profile_learning import _claude_log
    repo, _root = isolated_cli
    arg = "CANARY_SECRET"
    path = _claude_log(tmp_path / "local.jsonl", "cl-fixture", repo, [
        (arg, "Exit code 127\nCANARY_SECRET: command not found", 127)] * 2)
    opts = ["--cwd", repo, "diagnose", "--host", "claude", str(path)]
    assert cli.main(opts) == 0
    out = capsys.readouterr().out
    assert arg not in out and json.loads(out)["sessions"][0]["findings"][0]["lines"] == [2, 4]
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    assert cli.main(opts) == 2
    assert "unfinished_or_incomplete" in capsys.readouterr().err

    path = tmp_path / "brain" / "agy-fixture" / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True)
    rows = [{"type": "USER_INPUT", "source": "USER_EXPLICIT", "status": "DONE"}]
    for i in range(2):
        rows += [{"type": "PLANNER_RESPONSE", "source": "MODEL", "status": "DONE", "tool_calls": [
            {"id": f"tool-{i}", "name": "run_command", "args": {"CommandLine": arg, "Cwd": repo}}]},
                 {"type": "GENERIC", "source": "MODEL", "status": "ERROR", "exit_code": 127,
                  "tool_call_id": f"tool-{i}", "content": "failure"}]
    rows += [{"type": "FINISH", "source": "MODEL", "status": "DONE"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    opts = ["diagnose", "--cwd", repo, "--host", "antigravity", str(path)]
    assert cli.main(opts) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["sessions"][0]["findings"][0]["lines"] == [2, 4]
    rows[-1]["status"] = "RUNNING"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert cli.main(opts) == 2
    assert "unfinished_or_incomplete" in capsys.readouterr().err


def test_freehand_native_journal_ignores_output_sidecars(tmp_path, isolated_cli, capsys):
    repo, state = isolated_cli
    root = tmp_path / "freehand"
    (root / "log").mkdir(parents=True)
    (root / ".state").mkdir()
    (root / "session.json").write_text(json.dumps({"id": "fh-fixture", "cwd": repo}))
    (root / "config.json").write_text(json.dumps({"workdir": repo}))
    (root / ".state/meta.json").write_text('{"status":"idle"}')
    rows = [{"kind": "user", "turn": 1}]
    for i in range(2):
        rows += [{"kind": "tool_call", "tool": "bash", "args": '{"command":"SECRET"}', "turn": 1},
                 {"kind": "tool_result", "tool": "bash", "exit_code": 127, "killed": False,
                  "output": "/nonexistent/SECRET", "turn": 1}]
    rows += [{"kind": "assistant", "text": "done", "turn": 1}]
    (root / "log/journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    opts = ["--cwd", repo, "diagnose", "--freehand", str(root)]
    assert cli.main(opts) == 0
    report = capsys.readouterr().out
    assert "SECRET" not in report and not state.exists()
    assert json.loads(report)["sessions"][0]["findings"][0]["lines"] == [2, 4]
    (root / ".state/meta.json").write_text('{"status":"running"}')
    assert cli.main(opts) == 2
    assert "unfinished_or_incomplete" in capsys.readouterr().err
