"""Regression tests for TE-Q-04 reconciliation integrity and incremental checkpointed catch-up."""
import json
import os
import subprocess
import time

from tokeneconomizer.plugin import fold, history, hosts, shared
from tokeneconomizer.plugin.context import LiveContext


def _git_repo(tmp_path, name="repo"):
    r = tmp_path / name
    r.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(r), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(r), check=True)
    (r / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(r), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(r), check=True)
    return str(r)


def _write_claude_session(path, sid, cwd, cmds, ts="2026-10-05T10:00:00Z", age_s=3600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    recs = [{"type": "user", "cwd": cwd, "sessionId": sid, "timestamp": ts,
             "message": {"role": "user", "content": [{"type": "text", "text": "run"}]}}]
    for i, (cmd, out, code) in enumerate(cmds):
        tid = f"tu-{i}"
        recs.append({"type": "assistant", "cwd": cwd, "sessionId": sid, "message": {
            "id": f"m-{i}", "model": "claude-sonnet-4-5", "role": "assistant",
            "usage": {"input_tokens": 50, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "output_tokens": 10},
            "content": [{"type": "tool_use", "id": tid, "name": "Bash",
                         "input": {"command": cmd}}]}})
        recs.append({"type": "user", "cwd": cwd, "sessionId": sid, "message": {
            "role": "user", "content": [{
                "type": "tool_result", "tool_use_id": tid, "content": out,
                "is_error": code != 0}]}})
    recs.append({"type": "assistant", "cwd": cwd, "sessionId": sid, "message": {
        "id": "m-end", "model": "claude-sonnet-4-5", "role": "assistant",
        "content": [{"type": "text", "text": "done"}]}})
    with open(path, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    mt = time.time() - age_s
    os.utime(path, (mt, mt))
    return path


def test_te_q_04_reconcile_preserves_overhead_aborts_on_budget_and_defers_shared(tmp_path):
    repo = _git_repo(tmp_path, "recon-int")
    claude_dir = tmp_path / "claude_cfg"
    shared_dir = tmp_path / "shared"
    env = {
        "HOME": str(tmp_path / "home"),
        "CLAUDE_CONFIG_DIR": str(claude_dir),
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_dir),
        "TE_HISTORY_IMPORT": "1",
        "TE_FOLD_SYNC": "1",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)

    # Seed one live session and an overhead record.
    live_tr = _write_claude_session(
        str(tmp_path / "live.jsonl"), "live-1", repo,
        [("echo live", "live", 0)], ts="2026-10-10T10:00:00Z",
    )
    fold.fold_session(ctx, "live-1", live_tr)
    ctx.store.append("ledger.jsonl", {
        "kind": "overhead", "session_id": "live-1", "host": "claude",
        "at": time.time(), "overhead": {"spiral_judge_tokens": 42.0},
    })

    # Add two historical sessions under CLAUDE_CONFIG_DIR/projects/proj.
    proj_dir = claude_dir / "projects" / "proj"
    _write_claude_session(
        str(proj_dir / "hist-1.jsonl"), "hist-1", repo,
        [("pytest", "Exit code 127\npytest: command not found", 127), (".venv/bin/pytest", "1 passed", 0)],
        ts="2026-10-01T10:00:00Z",
    )
    _write_claude_session(
        str(proj_dir / "hist-2.jsonl"), "hist-2", repo,
        [("echo unrelated", "unrelated", 0)],
        ts="2026-10-02T10:00:00Z",
    )

    # 1. budget_s=0.0 must NOT promote incomplete staging, must return state="partial",
    #    must preserve live-1 and overhead, and must NOT mutate shared_facts.json.
    res0 = history.run(ctx, reconcile=True, budget_s=0.0)
    assert res0["state"] == "partial"
    assert res0["reconciled"] is False
    assert "live-1" in (ctx.store.read("folded.json") or {})
    assert any(r.get("kind") == "overhead" for r in ctx.store.read_lines("ledger.jsonl"))
    assert shared.list_facts(ctx) == []

    # 2. Full reconcile succeeds, preserves overhead, and publishes only genuine hist-1 confirmation.
    res1 = history.run(ctx, reconcile=True)
    assert res1["state"] == "done" and res1["reconciled"] is True
    assert res1["imported"] == 2
    ledger = ctx.store.read_lines("ledger.jsonl")
    assert any(r.get("kind") == "overhead" and r["overhead"]["spiral_judge_tokens"] == 42.0 for r in ledger)
    facts = shared.list_facts(ctx)
    assert len(facts) == 1
    assert facts[0]["state"] == "CANDIDATE"
    assert facts[0]["evidence"]["confirm_count"] == 1


def test_incremental_checkpoints_and_catchup(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path, "catchup-repo")
    claude_dir = tmp_path / "claude_cfg"
    env = {
        "HOME": str(tmp_path / "home"),
        "CLAUDE_CONFIG_DIR": str(claude_dir),
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_MICROSKILLS": "envfacts",
        "TE_FOLD_SYNC": "1",
    }
    proj_dir = claude_dir / "projects" / "proj"
    _write_claude_session(
        str(proj_dir / "h1.jsonl"), "h-1", repo,
        [("echo one", "one", 0)], ts="2026-10-01T10:00:00Z",
    )
    # Duplicate file with identical content under another folder -> deduplicated by content hash.
    dup_path = claude_dir / "projects" / "proj-copy" / "h1-copy.jsonl"
    dup_path.parent.mkdir(parents=True, exist_ok=True)
    dup_path.write_bytes((proj_dir / "h1.jsonl").read_bytes())
    os.utime(dup_path, (time.time() - 3600, time.time() - 3600))

    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    res1 = history.catchup(ctx)
    assert res1["state"] == "done" and res1["imported"] == 1
    assert res1["skipped"].get("duplicate") == 1
    assert (ctx.store.path("history_checkpoints.json"))

    # Second catchup must not call log_head on unchanged files.
    calls = []
    orig_head = ctx.host.log_head

    def counted_head(p):
        calls.append(p)
        return orig_head(p)

    monkeypatch.setattr(ctx.host, "log_head", counted_head)
    res2 = history.catchup(ctx)
    assert res2["state"] == "done" and res2["imported"] == 0
    assert calls == []

    # Add a newer session -> fast incremental catchup (mode == "catchup").
    future_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 60))
    _write_claude_session(
        str(proj_dir / "h2.jsonl"), "h-2", repo,
        [("echo two", "two", 0)], ts=future_ts, age_s=1800,
    )
    res3 = history.catchup(ctx)
    assert res3["state"] == "done" and res3["mode"] == "catchup" and res3["imported"] == 1
    # The newly discovered file is read once for planning and again before folding.
    assert calls == [str(proj_dir / "h2.jsonl")] * 2

    # Add an older backfilled session -> triggers chronological reconciliation (mode == "reconcile").
    _write_claude_session(
        str(proj_dir / "h0.jsonl"), "h-0", repo,
        [("echo zero", "zero", 0)], ts="2026-09-20T10:00:00Z",
    )
    res4 = history.catchup(ctx)
    assert res4["state"] == "done" and res4["mode"] == "reconcile" and res4["imported"] == 3
    assert [r["session_id"] for r in ctx.store.read_lines("ledger.jsonl") if r.get("kind") == "session"] == [
        "h-0", "h-1", "h-2",
    ]
