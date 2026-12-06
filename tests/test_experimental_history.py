"""Experimental native hooks durably exclude their session from later learning."""
import io
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from tests.test_cross_profile_learning import _claude_log, _codex_rollout, _env, _git_repo
from tests.test_history_codex_agy import _write_agy_log
from tokeneconomizer.plugin import fold, history, hook, hosts, provenance, shared
from tokeneconomizer.plugin.context import LiveContext

REPAIR = [("pytest", "Exit code 127\npytest: command not found", 127),
          (".venv/bin/pytest", "1 passed", 0)]


def _send(host, env, event, sid, repo, path=""):
    payload = ({"conversationId": sid, "workspacePaths": [repo], "transcriptPath": str(path)}
               if host == "antigravity" else
               {"session_id": sid, "cwd": repo, "transcript_path": str(path), "source": "resume"})
    out = io.StringIO()
    assert hook.main(["--host", host, "--event", event], io.StringIO(json.dumps(payload)), out, env) == 0
    return json.loads(out.getvalue())


@pytest.mark.parametrize("host", ["claude", "codex", "antigravity"])
def test_experimental_native_lifecycle(tmp_path, host):
    repo = _git_repo(tmp_path)
    native = tmp_path / "native"
    native.mkdir()
    target = Path(repo, "ordinary-research.py")
    target.touch()
    env = dict(_env(tmp_path, host, tmp_path / "shared"),
               CLAUDE_CONFIG_DIR=str(native), CODEX_HOME=str(native), ANTIGRAVITY_HOME=str(native),
               TE_HISTORY_IMPORT="off")
    exp = dict(env, TE_DISABLE="1", TE_EXPERIMENTAL="1")
    ctx = LiveContext.build(hosts.HOSTS[host](), repo, env=env)

    def transcript(n):
        sid = f"01a00000-0000-7000-8000-0000000000{n:02}"
        if host == "claude":
            path = native / "projects" / "workspace" / f"{sid}.jsonl"
            _claude_log(path, sid, repo, REPAIR, assistant_text=f"done {n}")
        elif host == "codex":
            path = native / "sessions" / f"rollout-2026-10-01T10-00-00-{sid}.jsonl"
            _codex_rollout(path, sid, repo, REPAIR)
        else:
            path = Path(_write_agy_log(str(native / "brain"), sid, str(target),
                                       ts=f"2026-10-01T10:00:{n:02}Z"))
        age = time.time() - 7600 + n
        os.utime(path, (age, age))
        return sid, path

    interrupted = "01a00000-0000-7000-8000-000000000001"
    # A start hook can precede the transcript and there may be no terminal hook.
    assert _send(host, exp, "SessionStart", interrupted, repo) == {}
    interrupted, interrupted_path = transcript(1)
    resumed, resumed_path = transcript(2)
    assert _send(host, exp, "SessionStart", resumed, repo, resumed_path) == {}
    final_event = "Stop" if host == "antigravity" else "SessionEnd"
    assert _send(host, exp, final_event, resumed, repo, resumed_path) == {}
    assert _send(host, env, "SessionStart", resumed, repo, resumed_path) == {}
    excluded = history.plan(ctx, use_checkpoints=False)
    assert excluded["sessions"] == []
    assert excluded["skipped"] == {"excluded_session_id": 2}
    assert ctx.store.read(f"sessions/{resumed}.json") is None
    assert fold.fold_session(ctx, interrupted, str(interrupted_path))["error"] == "excluded_session_id"
    assert provenance.exclusions(ctx.root)["session_ids"] == sorted([interrupted, resumed])

    if host == "antigravity":
        _, copy_path = transcript(5)
        shutil.copyfile(resumed_path, copy_path)
        os.utime(copy_path, (time.time() - 7200,) * 2)
        assert history.plan(ctx, use_checkpoints=False)["skipped"]["excluded_content_hash"] == 1

    # An isolated active benchmark still learns when TE_EXPERIMENTAL is absent.
    benchmark_dir = tmp_path / "benchmark-state"
    benchmark_env = dict(env, TE_BENCHMARK_MODE="1", TOKENECONOMIZER_HOME=str(benchmark_dir),
                         TE_SHARED_KNOWLEDGE_DIR="")
    bench = LiveContext.build(hosts.HOSTS[host](), repo, env=benchmark_env)
    assert fold.fold_session(bench, resumed, str(resumed_path)).get("injection")
    assert not (benchmark_dir / provenance.MANIFEST).exists()

    ordinary, _ = transcript(3)
    assert history.catchup(ctx)["imported"] == 1
    assert set(ctx.store.read("folded.json")) == {ordinary}
    manifest = Path(ctx.root) / provenance.MANIFEST
    registry = json.loads(manifest.read_text())
    assert len(registry["sha256"]) == 1
    # Reconciliation must recheck the same exclusion on previously planned sources.
    state = ctx.store.read("injection.json")
    state["extraction_version"] -= 1
    ctx.store.write("injection.json", state)
    assert history.catchup(ctx)["state"] == "done"
    assert set(ctx.store.read("folded.json")) == {ordinary}
    events = [event for fact in shared.list_facts(ctx) for event in fact["confirm_events"]]
    assert events and {event["logical_session_id"] for event in events} == {ordinary}


def test_existing_exclusions_and_plain_disable_are_preserved(tmp_path):
    root = tmp_path / "state"
    root.mkdir()
    manifest = root / provenance.MANIFEST
    previous = {"version": 1, "session_ids": ["explicit-allowlist-exclusion"], "sha256": ["a" * 64],
                "repository_keys": ["repo"], "paths": ["only-this-path/*"], "custom": {"kept": True}}
    manifest.write_text(json.dumps(previous))
    env = {"HOME": str(tmp_path), "TOKENECONOMIZER_HOME": str(root), "TE_DISABLE": "1"}
    _send("claude", env, "SessionStart", "disabled-ordinary", str(tmp_path))
    assert json.loads(manifest.read_text()) == previous
    _send("claude", dict(env, TE_EXPERIMENTAL="true"), "SessionStart", "experimental", str(tmp_path))
    assert json.loads(manifest.read_text()) == dict(
        previous, session_ids=["experimental", "explicit-allowlist-exclusion"])


def test_reconcile_discards_staging_if_a_planned_session_becomes_experimental(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path)
    env = dict(_env(tmp_path, "claude", tmp_path / "shared"),
               CLAUDE_CONFIG_DIR=str(tmp_path / "claude"), TE_HISTORY_IMPORT="off")
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    projects = Path(env["CLAUDE_CONFIG_DIR"]) / "projects" / "ordinary"
    _claude_log(projects / "ordinary.jsonl", "ordinary", repo, REPAIR)
    assert history.catchup(ctx)["imported"] == 1
    original = ctx.store.read("injection.json")
    _claude_log(projects / "later-experimental.jsonl", "later-experimental", repo, REPAIR)
    orig_fold = fold.fold_locked

    def fold_then_resume(*args, **kwargs):
        result = orig_fold(*args, **kwargs)
        if args[1] == "later-experimental":
            _send("claude", dict(env, TE_EXPERIMENTAL="1", TE_DISABLE="1"),
                  "SessionStart", args[1], repo)
        return result

    monkeypatch.setattr(fold, "fold_locked", fold_then_resume)
    outcome = history.run(ctx, reconcile=True)
    assert outcome["reason"] == "exclusion_policy_changed"
    assert ctx.store.read("injection.json") == original
    assert set(ctx.store.read("folded.json")) == {"ordinary"}
    assert history.catchup(ctx)["imported"] == 0
    assert all(event["logical_session_id"] == "ordinary"
               for fact in shared.list_facts(ctx) for event in fact["confirm_events"])
