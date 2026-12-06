"""Historical session ingestion for Codex and Antigravity, plus chronological reconciliation."""
import json
import os
from pathlib import Path
import subprocess
import time

import pytest

from tokeneconomizer.plugin import fold, history, hosts
from tokeneconomizer.plugin.config import load_config
from tokeneconomizer.plugin.context import LiveContext
from tokeneconomizer.plugin.paths import repo_identity, repo_state_dir
from tokeneconomizer.plugin.store import Store


def _git_repo(tmp_path, name="repo", remote=""):
    r = tmp_path / name
    r.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    if remote:
        subprocess.run(["git", "-C", str(r), "remote", "add", "origin", remote], check=True)
    return str(r)


def _write_codex_rollout(path, sid, cwd, *, source="cli", originator="codex-tui",
                         git_remote="", ts="2026-10-01T10:00:00Z", legacy=False,
                         aborted=False, failed_cmd="pytest", ok_cmd=".venv/bin/pytest",
                         age_s=3600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = {"id": sid, "cwd": cwd, "timestamp": ts, "source": source, "originator": originator}
    if git_remote:
        meta["git"] = {"repository_url": git_remote, "branch": "main"}
    recs = [{"type": "session_meta", "timestamp": ts, "payload": meta},
            {"type": "turn_context", "payload": {"turn_id": "t1", "cwd": cwd, "model": "gpt-6.2-sol"}},
            {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "t1"}}]
    if legacy:
        recs += [
            {"type": "response_item", "payload": {
                "type": "function_call", "name": "exec_command", "call_id": "c1",
                "arguments": json.dumps({"command": failed_cmd})}},
            {"type": "response_item", "payload": {
                "type": "function_call_output", "call_id": "c1",
                "output": "Exit code 1\nModuleNotFoundError: No module named 'pytest'"}},
            {"type": "response_item", "payload": {
                "type": "function_call", "name": "exec_command", "call_id": "c2",
                "arguments": json.dumps({"command": ok_cmd})}},
            {"type": "response_item", "payload": {
                "type": "function_call_output", "call_id": "c2",
                "output": "Exit code 0\n1 passed"}},
        ]
    else:
        recs += [
            {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": "t1", "item": {
                "type": "CommandExecution", "id": "c1", "command": ["bash", "-lc", failed_cmd],
                "aggregated_output": "ModuleNotFoundError: No module named 'pytest'",
                "exit_code": 1, "status": "completed"}}},
            {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": "t1", "item": {
                "type": "CommandExecution", "id": "c2", "command": ["bash", "-lc", ok_cmd],
                "aggregated_output": "1 passed", "exit_code": 0, "status": "completed"}}},
        ]
    if aborted:
        recs.append({"type": "event_msg", "payload": {"type": "turn_aborted", "turn_id": "t1"}})
    else:
        recs.append({"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "t1"}})
    recs.append({"type": "event_msg", "payload": {"type": "token_count", "info": {
        "total_token_usage": {"input_tokens": 500, "cached_input_tokens": 200,
                              "cache_write_input_tokens": 0, "output_tokens": 50,
                              "reasoning_output_tokens": 10, "total_tokens": 550}}}})
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    mt = time.time() - age_s
    os.utime(path, (mt, mt))
    return path


def _write_agy_log(brain_dir, cid, repo_file, *, full=True, ts="2026-10-01T10:00:00Z",
                   failed_cmd="pytest", ok_cmd=".venv/bin/pytest", age_s=3600):
    logs_dir = os.path.join(brain_dir, cid, ".system_generated", "logs")
    os.makedirs(logs_dir, exist_ok=True)
    fname = "transcript_full.jsonl" if full else "transcript.jsonl"
    path = os.path.join(logs_dir, fname)
    rows = [
        {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "status": "DONE",
         "created_at": ts, "content": "<USER_REQUEST>\nrun tests\n</USER_REQUEST>"},
        {"step_index": 1, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
         "created_at": ts, "input_tokens": 100, "cache_read_tokens": 20, "output_tokens": 10,
         "tool_calls": [
             {"name": "view_file", "args": {"TargetFile": repo_file}},
             {"name": "run_command", "args": {"CommandLine": failed_cmd}},
         ]},
        {"step_index": 2, "source": "MODEL", "type": "GENERIC", "status": "DONE",
         "created_at": ts, "content": "ok"},
        {"step_index": 3, "source": "MODEL", "type": "GENERIC", "status": "ERROR",
         "created_at": ts, "content": "Command exited with code 1.\nModuleNotFoundError: No module named 'pytest'"},
        {"step_index": 4, "source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
         "created_at": ts, "input_tokens": 120, "cache_read_tokens": 30, "output_tokens": 15,
         "tool_calls": [
             {"name": "run_command", "args": {"CommandLine": ok_cmd}},
         ]},
        {"step_index": 5, "source": "MODEL", "type": "GENERIC", "status": "DONE",
         "created_at": ts, "content": "Command exited with code 0.\n1 passed"},
    ]
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    mt = time.time() - age_s
    os.utime(path, (mt, mt))
    return path


def test_codex_history_discovery_filters_dedup_legacy_and_remote(tmp_path):
    repo = _git_repo(tmp_path, "proj", remote="git@github.com:org/proj.git")
    ch1 = tmp_path / "codex00"
    ch2 = tmp_path / "codex01"
    te = tmp_path / "te"

    sid1 = "01a20000-0000-7000-8000-000000000001"
    sid2 = "01a20000-0000-7000-8000-000000000002"
    sid_sub = "01a20000-0000-7000-8000-000000000003"
    sid_exec = "01a20000-0000-7000-8000-000000000004"
    sid_bench = "01a20000-0000-7000-8000-000000000005"

    # Active session + duplicate in archived_sessions -> duplicate counted once
    _write_codex_rollout(str(ch1 / "sessions/2026/10/01" / f"rollout-1-{sid1}.jsonl"),
                         sid1, repo, ts="2026-10-01T10:00:00Z")
    _write_codex_rollout(str(ch1 / "archived_sessions" / f"rollout-1-{sid1}.jsonl"),
                         sid1, repo, ts="2026-10-01T10:00:00Z")
    # Legacy response_item rollout from deleted checkout matching by git.repository_url
    _write_codex_rollout(str(ch2 / "sessions/2026/10/02" / f"rollout-2-{sid2}.jsonl"),
                         sid2, "/nonexistent/deleted-clone",
                         git_remote="https://github.com/org/proj.git",
                         ts="2026-10-02T10:00:00Z", legacy=True)
    # Subagent rollout -> skipped as subagent
    _write_codex_rollout(str(ch2 / "sessions/2026/10/02" / f"rollout-3-{sid_sub}.jsonl"),
                         sid_sub, repo, source={"subagent": {"thread_spawn": {"depth": 1}}})
    # One-prompt headless codex exec -> skipped as headless
    _write_codex_rollout(str(ch2 / "sessions/2026/10/02" / f"rollout-4-{sid_exec}.jsonl"),
                         sid_exec, repo, source="exec", originator="codex_exec")
    # Compressed .zst -> skipped as compressed
    zst = ch1 / "sessions/2026/10/01/rollout-old.jsonl.zst"
    zst.parent.mkdir(parents=True, exist_ok=True)
    zst.write_bytes(b"\x28\xb5\x2f\xfd")
    # Benchmark path -> excluded_path
    _write_codex_rollout(str(ch1 / "sessions/benchmarks/run1" / f"rollout-5-{sid_bench}.jsonl"),
                         sid_bench, repo)

    env = {"CODEX_HOME": str(ch1), "TOKENECONOMIZER_HOME": str(te),
           "TE_HISTORY_DIRS": str(ch2), "TE_MICROSKILLS": "envfacts"}
    ctx = LiveContext.build(hosts.Codex(), repo, env=env)
    p = history.plan(ctx)
    assert [s["id"] for s in p["sessions"]] == [sid1, sid2]
    assert p["skipped"]["duplicate"] == 1
    assert p["skipped"]["subagent"] == 1
    assert p["skipped"]["headless"] == 1
    assert p["skipped"]["compressed"] == 1
    assert p["skipped"]["excluded_path"] == 1

    res = history.run(ctx)
    assert res["state"] == "done" and res["imported"] == 2
    # Idempotent re-run is refused when reconcile=False, or imports 0 if reconciled
    res2 = history.run(ctx)
    assert res2["state"] == "refused"


def test_antigravity_history_discovery_and_import(tmp_path):
    repo = _git_repo(tmp_path, "agyrepo")
    target = os.path.join(repo, "app.py")
    open(target, "w").write("print(1)\n")
    other = str(tmp_path / "other_unrelated_file.txt")
    open(other, "w").write("x\n")

    h1 = tmp_path / "agy00" / ".gemini" / "antigravity-cli"
    h2 = tmp_path / "agypro1" / "home"
    b1 = str(h1 / "brain")
    b2 = str(h2 / ".gemini" / "antigravity-cli" / "brain")

    _write_agy_log(b1, "conv-001", target, full=True, ts="2026-10-01T10:00:00Z")
    # Also write compact transcript.jsonl beside transcript_full.jsonl -> full preferred
    _write_agy_log(b1, "conv-001", target, full=False, ts="2026-10-01T10:00:00Z")
    _write_agy_log(b2, "conv-002", target, full=False, ts="2026-10-02T10:00:00Z")
    # Unrelated conversation outside repo -> not matched
    _write_agy_log(b2, "conv-other", other, full=True, ts="2026-10-03T10:00:00Z")

    te = tmp_path / "te"
    env = {"ANTIGRAVITY_HOME": str(h1), "TOKENECONOMIZER_HOME": str(te),
           "TE_HISTORY_DIRS": str(h2), "TE_MICROSKILLS": "envfacts"}
    ctx = LiveContext.build(hosts.Antigravity(), repo, env=env)
    p = history.plan(ctx)
    assert [s["id"] for s in p["sessions"]] == ["conv-001", "conv-002"]
    assert p["sessions"][0]["path"].endswith("transcript_full.jsonl")
    res = history.run(ctx)
    assert res["state"] == "done" and res["imported"] == 2
    assert (ctx.store.read("folded.json") or {}).keys() >= {"conv-001", "conv-002"}


def test_chronological_reconciliation_preserves_live_forgotten_and_missing_transcripts(tmp_path):
    repo = _git_repo(tmp_path, "recon")
    executable = Path(repo) / ".venv/bin/pytest"
    executable.parent.mkdir(parents=True)
    executable.touch(mode=0o755)

    ch = tmp_path / "codex01"
    te = tmp_path / "te"

    # First fold 2 newer live sessions (with loopguard=off/envfacts so no LLM calls)
    live1 = _write_codex_rollout(
        str(tmp_path / "live1.jsonl"), "live-001", repo,
        ts="2026-10-10T10:00:00Z", age_s=1200)
    live2 = _write_codex_rollout(
        str(tmp_path / "live2.jsonl"), "live-002", repo,
        ts="2026-10-11T10:00:00Z", age_s=1100)
    env = {"CODEX_HOME": str(ch), "TOKENECONOMIZER_HOME": str(te), "TE_MICROSKILLS": "envfacts"}
    ctx = LiveContext.build(hosts.Codex(), repo, env=env)
    fold.fold_session(ctx, "live-001", live1)
    fold.fold_session(ctx, "live-002", live2)

    # Delete live2 transcript to verify missing-transcript preservation during reconciliation
    os.remove(live2)

    # Add 3 older historical sessions
    for i in range(3):
        sid = f"01a20000-0000-7000-8000-00000000010{i}"
        _write_codex_rollout(
            str(ch / f"sessions/2026/09/0{i+1}/rollout-{sid}.jsonl"),
            sid, repo, ts=f"2026-09-0{i+1}T10:00:00Z", age_s=86400)

    # Default run refuses
    assert history.run(ctx)["state"] == "refused"

    # Reconcile succeeds, backs up, replays oldest-first, preserves live-001 & live-002
    res = history.run(ctx, reconcile=True)
    assert res["state"] == "done" and res["reconciled"] is True
    assert res["imported"] == 3
    assert res["replayed_live"] == 1
    assert res["preserved_without_transcript"] == 1
    assert os.path.isdir(res["backup_dir"])

    folded = ctx.store.read("folded.json")
    assert len(folded) == 5
    ledger_sids = [r["session_id"] for r in ctx.store.read_lines("ledger.jsonl")
                   if r.get("kind") == "session"]
    # Chronological order: 3 historical (Sept) -> live-001 (Oct 10) -> live-002 (preserved)
    assert ledger_sids[:3] == [
        "01a20000-0000-7000-8000-000000000100",
        "01a20000-0000-7000-8000-000000000101",
        "01a20000-0000-7000-8000-000000000102",
    ]
    assert "live-001" in ledger_sids and "live-002" in ledger_sids
    assert ctx.store.read("injection.json")["rendered"] != ""

    # Second reconcile is idempotent (0 new imports)
    res2 = history.run(ctx, reconcile=True)
    assert res2["state"] == "done" and res2["imported"] == 0


def test_dead_pid_history_lock_recovers_immediately(tmp_path):
    repo = _git_repo(tmp_path, "deadpid")
    ch = tmp_path / "codex"
    te = tmp_path / "te"
    sid = "01a20000-0000-7000-8000-000000000201"
    _write_codex_rollout(str(ch / f"sessions/2026/10/01/rollout-{sid}.jsonl"), sid, repo)
    env = {"CODEX_HOME": str(ch), "TOKENECONOMIZER_HOME": str(te), "TE_HISTORY_IMPORT": "1",
           "TE_FOLD_SYNC": "1"}
    ctx = LiveContext.build(hosts.Codex(), repo, env=env)
    # Simulate crashed import with fresh heartbeat but dead PID
    ctx.store.write("history.json", {
        "state": "running", "pid": 99999999, "heartbeat": time.time(), "started": time.time(),
    })
    assert history._stale(ctx.store.read("history.json"), time.time()) is True
    res = history.maybe_start(ctx)
    assert res is not None and res["state"] == "done" and res["imported"] == 1


def test_te_q_03_agy_attribution_weighted_deleted_empty_git_and_summaries(tmp_path):
    """TE-Q-03: weighted exec beats reads, deleted checkout & empty .git rejected, summary DB honored."""
    import sqlite3
    from tokeneconomizer.trace import antigravity

    repo_a = _git_repo(tmp_path, "repo_a", remote="git@github.com:org/a.git")
    repo_b = _git_repo(tmp_path, "repo_b", remote="git@github.com:org/b.git")
    file_a = os.path.join(repo_a, "a.py")
    open(file_a, "w", encoding="utf-8").write("a = 1\n")

    # 1. 6 view_file reads in repo_a + 3 run_command in repo_b -> repo_b
    log1 = tmp_path / "agy_weighted.jsonl"
    log1.write_text(json.dumps({
        "type": "PLANNER_RESPONSE",
        "tool_calls": (
            [{"name": "view_file", "args": {"AbsolutePath": file_a}} for _ in range(6)]
            + [{"name": "run_command", "args": {"CommandLine": "pytest", "Cwd": repo_b}} for _ in range(3)]
        ),
    }) + "\n", encoding="utf-8")
    head1 = antigravity.antigravity_log_head(str(log1))
    assert head1["cwd"] == repo_b
    assert head1["attribution_status"] == "weighted_exec"

    # 2. 10 deleted checkout commands + 1 stray read in repo_a -> deleted_checkout, cwd=None
    log2 = tmp_path / "agy_deleted.jsonl"
    log2.write_text(json.dumps({
        "type": "PLANNER_RESPONSE",
        "tool_calls": (
            [{"name": "run_command", "args": {"CommandLine": "pytest", "Cwd": str(tmp_path / "gone")}}
             for _ in range(10)]
            + [{"name": "view_file", "args": {"AbsolutePath": file_a}}]
        ),
    }) + "\n", encoding="utf-8")
    head2 = antigravity.antigravity_log_head(str(log2))
    assert head2["cwd"] is None
    assert head2["attribution_status"] == "deleted_checkout"

    # 3. Empty .git/ directory (no HEAD) is not treated as a valid git root
    empty_git = tmp_path / "empty_git"
    (empty_git / ".git").mkdir(parents=True)
    f_empty = empty_git / "f.py"
    f_empty.write_text("x = 1\n", encoding="utf-8")
    assert antigravity._find_git_root(str(f_empty), home=str(tmp_path)) is None

    # 4. Ambiguous multi-repo execution -> cwd=None, attribution_status="ambiguous"
    log4 = tmp_path / "agy_ambig.jsonl"
    log4.write_text(json.dumps({
        "type": "PLANNER_RESPONSE",
        "tool_calls": [
            {"name": "run_command", "args": {"CommandLine": "pytest", "Cwd": repo_a}},
            {"name": "run_command", "args": {"CommandLine": "pytest", "Cwd": repo_a}},
            {"name": "run_command", "args": {"CommandLine": "pytest", "Cwd": repo_b}},
            {"name": "run_command", "args": {"CommandLine": "pytest", "Cwd": repo_b}},
        ],
    }) + "\n", encoding="utf-8")
    head4 = antigravity.antigravity_log_head(str(log4))
    assert head4["cwd"] is None
    assert head4["attribution_status"] == "ambiguous"

    # 5. conversation_summaries.db authoritative workspace, subagent, and active detection
    agy_root = tmp_path / "agy_home"
    conv_id = "conv-summary-1"
    log5 = agy_root / "brain" / conv_id / ".system_generated" / "logs" / "transcript_full.jsonl"
    log5.parent.mkdir(parents=True)
    log5.write_text(json.dumps({
        "type": "USER_INPUT", "source": "USER_EXPLICIT", "created_at": "2026-10-01T10:00:00Z",
        "content": "<USER_REQUEST>\nhi\n</USER_REQUEST>",
    }) + "\n", encoding="utf-8")
    con = sqlite3.connect(str(agy_root / "conversation_summaries.db"))
    con.execute(
        "CREATE TABLE conversation_summaries ("
        "conversation_id TEXT PRIMARY KEY, workspace_uris TEXT, status TEXT, "
        "parent_conversation_id TEXT, nesting_depth INTEGER, not_fully_idle INTEGER)"
    )
    con.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?)",
        (conv_id, json.dumps([f"file://{repo_b}"]), "CASCADE_RUN_STATUS_RUNNING", "parent-1", 1, 1),
    )
    con.commit()
    con.close()
    head5 = antigravity.antigravity_log_head(str(log5))
    assert head5["cwd"] == repo_b
    assert head5["attribution_status"] == "workspace_metadata"
    assert head5["is_subagent"] is True
    assert head5["is_active"] is True


def test_te_q_07_codex_hybrid_exit_codes_sid_and_exclusions(tmp_path):
    """TE-Q-07: hybrid rollout, late/script-failed exit codes, incomplete call, sid, exclusions."""
    from tokeneconomizer.trace import codex

    sid = "01a20000-0000-7000-8000-000000000301"
    rollout = tmp_path / f"rollout-2026-10-01-{sid}.jsonl"
    long_prefix = "x" * 600 + "\n"
    lines = [
        json.dumps({"type": "session_meta", "payload": {"id": sid, "cwd": str(tmp_path)}}),
        json.dumps({"type": "event_msg", "payload": {
            "type": "item_completed", "item": {"type": "AgentMessage", "text": "thinking"},
        }}),
        json.dumps({"type": "response_item", "payload": {
            "type": "function_call", "call_id": "c1", "name": "exec_command",
            "arguments": json.dumps({"cmd": "pytest", "workdir": str(tmp_path / "sub")}),
        }}),
        json.dumps({"type": "response_item", "payload": {
            "type": "function_call_output", "call_id": "c1",
            "output": long_prefix + "Exit code 2",
        }}),
        # Duplicate output for c1 must be ignored
        json.dumps({"type": "response_item", "payload": {
            "type": "function_call_output", "call_id": "c1",
            "output": "Exit code 0",
        }}),
        json.dumps({"type": "response_item", "payload": {
            "type": "custom_tool_call", "call_id": "c2", "name": "exec_command",
            "input": json.dumps({"cmd": "ruff check ."}),
        }}),
        json.dumps({"type": "response_item", "payload": {
            "type": "custom_tool_call_output", "call_id": "c2",
            "output": "Script failed",
        }}),
        # Unfinished call (no output) must not be treated as successful execution
        json.dumps({"type": "response_item", "payload": {
            "type": "function_call", "call_id": "c3", "name": "exec_command",
            "arguments": json.dumps({"cmd": "echo unfinished"}),
        }}),
    ]
    rollout.write_text("\n".join(lines) + "\n", encoding="utf-8")

    exec_out = tmp_path / "exec.jsonl"
    n = codex.codex_rollout_to_exec(str(rollout), str(exec_out))
    assert n == 3  # 1 AgentMessage + 2 completed tool calls (c3 skipped)
    calls = codex.codex_exec_calls(exec_out.read_text(encoding="utf-8").splitlines())
    assert len(calls) == 2
    assert calls[0][0] == "shell" and calls[0][3] is False and calls[0][1]["cwd"] == str(tmp_path / "sub")
    assert calls[1][0] == "shell" and calls[1][3] is False

    # Codex.path_matches_id validates sid
    cx = hosts.Codex()
    assert cx.path_matches_id(str(rollout), sid) is True
    assert cx.path_matches_id(str(rollout), "01a20000-0000-7000-8000-000000000999") is False

    # Benchmark / holdout exclusions
    for excluded in (
        "/a/benchmarks",
        "/a/benchmarks/run1/r.jsonl",
        "/a/v2-benchmarks/run1/r.jsonl",
        "/a/live-benchmarks/run1/r.jsonl",
        "/a/Harness2/run1/r.jsonl",
        "/a/holdout/task.jsonl",
    ):
        assert history._is_excluded_path(excluded, None, ()) is True, excluded
    assert history._is_excluded_path("/work/app/src/main.py", None, ()) is False


def test_a_store_context_without_a_remote_does_not_hide_deleted_worktrees_from_catchup(tmp_path):
    """Found populating the benchmark state: `reconcile --all-repos` builds a store's context from
    its repo.json; a store without one has no remote, so a session from a deleted worktree
    (matched only by its recorded remote) was checkpointed `other_repo`, and the live catchup
    that does know the remote then skipped it under the same checkpoint."""
    from tokeneconomizer.plugin.paths import RepoId
    repo = _git_repo(tmp_path, "proj", remote="git@github.com:org/proj.git")
    ch = tmp_path / "codex00"
    te = tmp_path / "te"
    sid = "01a20000-0000-7000-8000-0000000000aa"
    _write_codex_rollout(str(ch / "sessions/2026/10/02" / f"rollout-{sid}.jsonl"), sid,
                         "/nonexistent/deleted-worktree",
                         git_remote="https://github.com/org/proj.git", ts="2026-10-02T10:00:00Z")
    env = {"CODEX_HOME": str(ch), "TOKENECONOMIZER_HOME": str(te), "TE_MICROSKILLS": "envfacts"}
    live = LiveContext.build(hosts.Codex(), repo, env=env)
    # The store's context as reconcile builds it when no repo.json names a remote.
    bare = LiveContext(host=live.host, repo=RepoId(root=live.repo.root, key=live.repo.key,
                                                   label=live.repo.label, remote=""),
                       root=live.root, store=live.store, config=live.config, env=env)
    p, ckpt = history._plan_with_checkpoints(bare, use_checkpoints=True)
    assert p["sessions"] == []
    history._save_checkpoints(live.store, ckpt)
    p, _ = history._plan_with_checkpoints(live, use_checkpoints=True)
    assert [s["id"] for s in p["sessions"]] == [sid]
