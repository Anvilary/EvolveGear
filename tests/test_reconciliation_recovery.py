"""Regression tests for reconciliation journal recovery, failed replay, and resumable budget progress."""
import json
import os
import shutil
import subprocess
import time

from tokeneconomizer.plugin import fold, history, hosts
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


def _claude_session(path, sid, cwd, cmds, ts="2026-10-01T10:00:00Z", age_s=3600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    recs = [{"type": "user", "cwd": cwd, "sessionId": sid, "timestamp": ts,
             "message": {"role": "user", "content": [{"type": "text", "text": "task"}]}}]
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


def _env(tmp_path):
    return {
        "HOME": str(tmp_path / "home"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_MICROSKILLS": "envfacts",
        "TE_FOLD_SYNC": "1",
    }


def test_recover_reconcile_journal_after_partial_file_replacement_and_mech_swap(tmp_path):
    repo = _git_repo(tmp_path, "r-rec")
    env = _env(tmp_path)
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    tr1 = _claude_session(str(tmp_path / "claude/projects/p/s1.jsonl"), "s-1", repo, [("echo 1", "1", 0)])
    fold.fold_session(ctx, "s-1", tr1)

    bdir = history._backup_store(ctx.store)
    orig_folded = ctx.store.read("folded.json")
    assert "s-1" in orig_folded

    # Simulate crash mid-publication: journal exists, folded.json overwritten, mechanisms moved to .mechanisms-old.
    ctx.store.write(history.RECONCILE_JOURNAL, {"phase": "publishing", "backup_dir": bdir, "at": time.time()})
    ctx.store.write("folded.json", {"corrupted": {"at": 1}})
    mech = ctx.store.path("mechanisms")
    old_mech = ctx.store.path(".mechanisms-old-99999")
    if os.path.isdir(mech):
        os.replace(mech, old_mech)
    else:
        os.makedirs(old_mech, exist_ok=True)
    # Create stray .reconcile.tmp file as well.
    with open(ctx.store.path("ledger.jsonl.99999.reconcile.tmp"), "w", encoding="utf-8") as fh:
        fh.write("partial\n")

    # Subsequent fold_session triggers journal recovery before folding s-2.
    tr2 = _claude_session(str(tmp_path / "claude/projects/p/s2.jsonl"), "s-2", repo, [("echo 2", "2", 0)], age_s=100)
    fold.fold_session(ctx, "s-2", tr2)

    restored_folded = ctx.store.read("folded.json") or {}
    assert "s-1" in restored_folded
    assert "s-2" in restored_folded
    assert "corrupted" not in restored_folded
    assert not os.path.exists(ctx.store.path(history.RECONCILE_JOURNAL))
    assert not os.path.exists(old_mech)
    assert not os.path.exists(ctx.store.path("ledger.jsonl.99999.reconcile.tmp"))


def test_reconcile_failed_replay_preserves_prior_and_keeps_new_retryable(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path, "r-fail")
    env = _env(tmp_path)
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)

    # Fold s-prior normally first.
    tr_prior = _claude_session(
        str(tmp_path / "claude/projects/p/s_prior.jsonl"), "s-prior", repo,
        [("echo prior", "prior", 0)], ts="2026-10-05T10:00:00Z",
    )
    fold.fold_session(ctx, "s-prior", tr_prior)
    assert "s-prior" in (ctx.store.read("folded.json") or {})

    # Backfill two older sessions: s-bad-new (will fail replay) and s-ok-new (succeeds).
    tr_bad_new = _claude_session(
        str(tmp_path / "claude/projects/p/s_bad.jsonl"), "s-bad-new", repo,
        [("echo bad", "bad", 0)], ts="2026-09-01T10:00:00Z",
    )
    _claude_session(
        str(tmp_path / "claude/projects/p/s_ok.jsonl"), "s-ok-new", repo,
        [("echo ok", "ok", 0)], ts="2026-09-02T10:00:00Z",
    )

    orig_fold_locked = fold.fold_locked

    def flaky_fold_locked(c, sid, transcript_path=None, **kw):
        if sid in ("s-prior", "s-bad-new"):
            return {"error": "simulated_replay_failure"}
        return orig_fold_locked(c, sid, transcript_path, **kw)

    monkeypatch.setattr(fold, "fold_locked", flaky_fold_locked)
    res = history.catchup(ctx)
    assert res["state"] == "partial"
    assert res["reason"] == "replay_failed"
    assert res["reconciled"] is False
    assert set(res["failed_sessions"]) == {"s-prior", "s-bad-new"}

    # Prior folded session must NEVER be discarded.
    folded_after = ctx.store.read("folded.json") or {}
    assert "s-prior" in folded_after
    assert "s-ok-new" in folded_after
    assert "s-bad-new" not in folded_after

    # Checkpoints: s-ok-new is already_folded, s-bad-new is failed (not already_folded).
    ckpt = history._load_checkpoints(ctx.store)
    assert ckpt["files"][os.path.realpath(tr_bad_new)]["status"] == "failed"


def test_reconcile_bounded_budget_resumes_and_completes(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path, "r-budget")
    env = _env(tmp_path)
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)

    # Fold one recent session first so backfill triggers reconcile.
    tr_late = _claude_session(
        str(tmp_path / "claude/projects/p/s_late.jsonl"), "s-late", repo,
        [("echo late", "late", 0)], ts="2026-10-10T10:00:00Z",
    )
    fold.fold_session(ctx, "s-late", tr_late)

    # Add two older sessions -> total replay = 3 items.
    for i in range(2):
        _claude_session(
            str(tmp_path / f"claude/projects/p/s_old_{i}.jsonl"), f"s-old-{i}", repo,
            [(f"echo {i}", str(i), 0)], ts=f"2026-09-0{i+1}T10:00:00Z",
        )

    folded_calls = []
    elapsed = [0.0]
    orig_fold_locked = fold.fold_locked

    def tracked_fold_locked(c, sid, transcript_path=None, **kw):
        folded_calls.append(sid)
        result = orig_fold_locked(c, sid, transcript_path, **kw)
        elapsed[0] += 2.0
        return result

    monkeypatch.setattr(fold, "fold_locked", tracked_fold_locked)

    # First run: allow 1 item before clock hits deadline.
    monkeypatch.setattr(history, "_clock", lambda: elapsed[0])
    res1 = history.catchup(ctx, budget_s=1.0)
    assert res1["state"] == "partial"
    assert res1["reason"] == "budget_expired"
    assert res1["resumable"] is True
    assert res1["replayed"] == 1
    assert res1["left"] == 2
    assert os.path.isfile(ctx.store.path(".reconcile-staging", "reconcile_state.json"))
    first_round = list(folded_calls)
    assert len(first_round) == 1

    # Second run: enough budget to finish the remaining 2 items without repeating the 1st.
    t_vals = [100.0 + i * 0.01 for i in range(50)]
    it = iter(t_vals)
    monkeypatch.setattr(history, "_clock", lambda: next(it, 105.0))
    res2 = history.catchup(ctx, budget_s=10.0)
    assert res2["state"] == "done"
    assert res2["reconciled"] is True
    assert len(folded_calls) == 3
    assert set(folded_calls) == {"s-old-0", "s-old-1", "s-late"}
    assert not os.path.exists(ctx.store.path(".reconcile-staging"))
