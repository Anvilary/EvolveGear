"""Release regressions for shared repair identity and historical admission."""
import json
import os
from pathlib import Path

from tokeneconomizer.microskills import envfacts
from tokeneconomizer.plugin import fold, history, hook, hosts, shared
from tokeneconomizer.plugin.context import LiveContext

from tests.test_cross_profile_learning import _claude_log, _env, _git_repo


def _repair(path, sid, repo, runner=".venv/bin/pytest"):
    return _claude_log(str(path), sid, repo, [
        ("pytest", "Exit code 127\npytest: command not found", 127),
        (runner, "1 passed", 0),
    ])


def test_missing_repair_constraint_survives_publication_and_migration(tmp_path):
    repo = _git_repo(tmp_path)
    state = _env(tmp_path, "claude", tmp_path / "shared")
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=state)
    executable = Path(repo, ".venv/bin/pytest")
    executable.unlink()
    fact = envfacts.EnvFact("repair", "form_repair", False,
                           {"a": "pytest", "b_counts": {"./.venv/bin/pytest": 3}})
    fact.life.confirms = [(0, []), (1, []), (2, [])]
    dist = envfacts.EnvFactsDistiller("repo")
    dist.facts[fact.id] = fact
    shared.publish_from_local(ctx, dist, "migration", source_type="migrated")
    entry = shared.list_facts(ctx)[0]
    assert entry["scope"]["requires_path"] == ".venv/bin/pytest"
    assert entry["state"] == "CANDIDATE" and entry["confirm_events"] == []
    entry["state"] = "VALIDATED"
    assert not shared.is_applicable(entry, repo_root=repo)
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o644)
    assert not shared.is_applicable(entry, repo_root=repo)
    executable.chmod(0o755)
    assert shared.is_applicable(entry, repo_root=repo)
    executable.write_text("#!/home/another-profile/.venv/bin/python\n")
    assert not shared.is_applicable(entry, repo_root=repo)


def test_repair_forms_cannot_borrow_each_others_confirmations(tmp_path):
    repo = _git_repo(tmp_path)
    shared_root = tmp_path / "shared"
    for i, runner in enumerate((".venv/bin/pytest", "tools/pytest", "ci/pytest")):
        owner = LiveContext.build(hosts.ClaudeCode(), repo, env=_env(tmp_path, f"profile-{i}", shared_root))
        sid = f"s-{i}"
        fold.fold_session(owner, sid, _repair(tmp_path / f"{sid}.jsonl", sid, repo, runner))
    facts = shared.list_facts(owner)
    assert len(facts) == 3
    assert {e["scope"]["requires_path"] for e in facts} == {
        ".venv/bin/pytest", "tools/pytest", "ci/pytest"}
    assert all(f["state"] == "CANDIDATE" and len(f["confirm_events"]) == 1 for f in facts)
    for i in range(3, 5):
        owner = LiveContext.build(hosts.ClaudeCode(), repo, env=_env(tmp_path, f"profile-{i}", shared_root))
        sid = f"s-{i}"
        fold.fold_session(owner, sid, _repair(tmp_path / f"{sid}.jsonl", sid, repo))
    assert ".venv/bin/pytest" in shared.select_for_injection(owner)[0]
    assert not shared.select_for_injection(owner, cwd=str(Path(repo, "nested")))[0]
    Path(repo, ".venv/bin/pytest").unlink()
    assert not shared.select_for_injection(owner)[0]


def test_candidate_and_late_tool_provenance_never_fold(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path)
    root = tmp_path / "state"
    env = {"TOKENECONOMIZER_HOME": str(root), "TE_MICROSKILLS": "envfacts",
           "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "shared")}
    host = hosts.Antigravity()
    under_holdout = str(tmp_path / "holdout" / "reference")
    sid = "ag-1"
    path = tmp_path / sid / ".system_generated/logs/transcript_full.jsonl"
    path.parent.mkdir(parents=True)
    metadata = {"cwd": repo, "session_id": sid, "attribution_status": "workspace_metadata",
                "candidate_paths": [under_holdout]}
    monkeypatch.setattr(host, "log_head", lambda _: metadata)
    monkeypatch.setattr(host, "history", lambda *_: [{
        "path": str(path), "session_id": sid, "folder": sid,
        "mtime": path.stat().st_mtime, "size": path.stat().st_size}])
    ctx = LiveContext.build(host, repo, env=env)
    prompt = {"type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "test"}
    path.write_text(json.dumps(prompt) + "\n")
    os.utime(path, (1_798_000_000, 1_798_000_000))
    now = path.stat().st_mtime + history.fold.STALE_S + 1
    assert history.plan(ctx, now=now)["skipped"] == {"excluded_path": 1}

    metadata["candidate_paths"] = []
    prior = history.plan(ctx, now=now)["sessions"][0]
    late = {"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "call_mcp_tool", "args": {
        "ServerName": "agy-fast", "ToolName": "run_checks",
        "Arguments": json.dumps({"commands": [{"command": "pytest", "cwd": under_holdout}]})}}]}
    path.write_text((json.dumps(prompt) + "\n") * 60 + json.dumps(late) + "\n")
    assert history._still_eligible(ctx, prior) == "excluded_path"
    assert history.source_exclusion(ctx, str(path), sid, historical=True) == "excluded_path"
    result = fold.fold_locked(ctx, sid, str(path), imported=True)
    assert result["error"] == "excluded_path"
    assert not ctx.store.read("folded.json")
    assert not shared.list_facts(ctx)
    assert not shared.select_for_injection(ctx)[0]


def test_exclusion_manifest_changes_cache_and_blocks_copy_and_hook(tmp_path):
    repo = _git_repo(tmp_path)
    home, root = tmp_path / "claude", tmp_path / "state"
    file = home / "projects/p/ordinary.jsonl"
    _repair(file, "private-benchmark", repo)
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env={
        "TOKENECONOMIZER_HOME": str(root), "CLAUDE_CONFIG_DIR": str(home),
        "TE_MICROSKILLS": "envfacts",
    })
    plan, checkpoints = history._plan_with_checkpoints(ctx)
    history._save_checkpoints(ctx.store, checkpoints)
    assert len(plan["sessions"]) == 1
    manifest = root / "history-exclusions.json"
    manifest.write_text(json.dumps({"version": 1, "session_ids": ["private-benchmark"],
                                    "sha256": [history.file_content_hash(str(file))]}))
    assert history.plan(ctx)["skipped"] == {"excluded_session_id": 1}
    assert hook.run({"hook_event_name": "SessionStart", "session_id": "private-benchmark",
                     "cwd": repo, "transcript_path": str(file)}, ctx.env) == {}
    assert history.source_exclusion(ctx, str(file), "renamed-copy", head={"cwd": repo}) == (
        "excluded_content_hash")
    manifest.write_text('{"version": 1, "session_ids": null}')
    assert history.plan(ctx)["skipped"] == {"invalid_exclusion_manifest": 1}


def test_group_v_failed_batch_is_not_a_successful_shell_observation(tmp_path):
    from tokeneconomizer.microskills.observe import GENERIC, observe_task
    from tokeneconomizer.trace.antigravity import antigravity_read, antigravity_session_to_claude

    path = tmp_path / "transcript_full.jsonl"
    rows = [
        {"type": "PLANNER_RESPONSE", "source": "MODEL", "tool_calls": [
            {"name": "call_mcp_tool", "args": {"ServerName": "agy-fast", "ToolName": "run_checks",
              "cwd": str(tmp_path), "Arguments": '{"commands":[{"command":"pytest"}]}'}}]},
        {"type": "GENERIC", "source": "MODEL", "status": "DONE", "content": "## [FAIL (exit 1) check]"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    items, _, _ = antigravity_read(str(path))
    # The wrapper completed and the incomplete result cannot establish an outcome.
    assert not items[0]["is_error"] and items[0]["cwd"] == str(tmp_path)
    normalized = str(tmp_path / "normalized.jsonl")
    antigravity_session_to_claude(str(path), normalized)
    assert not observe_task(normalized, GENERIC)["obs"]


def test_budgeted_planning_resumes_before_selecting_a_cap(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path)
    root, home = tmp_path / "state", tmp_path / "claude"
    for sid in ("a", "b"):
        _repair(home / f"projects/p/{sid}.jsonl", sid, repo)
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env={
        "TOKENECONOMIZER_HOME": str(root), "CLAUDE_CONFIG_DIR": str(home),
        "TE_MICROSKILLS": "envfacts", "TE_HISTORY_MAX_SESSIONS": "1",
    })
    tick = [0]
    real = ctx.host.log_head
    def advance(path):
        tick[0] += 2
        return real(path)
    monkeypatch.setattr(history, "_clock", lambda: tick[0])
    monkeypatch.setattr(ctx.host, "log_head", advance)
    first = history.catchup(ctx, budget_s=1)
    assert first["state"] == "partial" and first["reason"] == "planning_budget_expired"
    assert not ctx.store.read("folded.json")
    assert len(ctx.store.read(history.CHECKPOINTS)["files"]) == 1
    second = history.catchup(ctx, budget_s=10)
    assert second["state"] == "done" and second["imported"] == 1
    assert second["over_limit"] == 1
    assert set(ctx.store.read("folded.json")) == {"b"}


def test_positive_scope_applies_to_history_and_sharing_only(tmp_path):
    repo = _git_repo(tmp_path)
    ctx = LiveContext.build(hosts.ClaudeCode(), repo,
                            env=_env(tmp_path, "claude", tmp_path / "shared"))
    Path(ctx.root, "history-exclusions.json").write_text(json.dumps({
        "version": 1, "repository_keys": ["different-checkout"],
    }))
    assert history.plan(ctx)["skipped"] == {"repository_outside_history_scope": 1}
    assert shared.shared_store_for(ctx) is None
    sid = "ordinary-local"
    assert fold.fold_session(ctx, sid, _repair(tmp_path / f"{sid}.jsonl", sid, repo))
    assert sid in ctx.store.read("folded.json")


def test_shared_repair_contradiction_worktree_and_no_cross_repo_leakage(tmp_path):
    import subprocess
    repo_a = _git_repo(tmp_path, "repo_a")
    repo_b = _git_repo(tmp_path, "repo_b")
    subprocess.run(["git", "-C", repo_b, "remote", "set-url", "origin", "https://example.com/org/repo-b.git"], check=True)
    shared_root = tmp_path / "shared"

    # Transfer across compatible profiles in repo_a -> VALIDATED.
    for idx in range(3):
        ctx_i = LiveContext.build(hosts.ClaudeCode(), repo_a, env=_env(tmp_path, f"p{idx}", shared_root))
        fold.fold_session(ctx_i, f"s-{idx}", _repair(tmp_path / f"s-{idx}.jsonl", f"s-{idx}", repo_a))

    # Compatible worktree with .venv/bin/pytest renders; incompatible worktree without it rejects.
    wt_ok = tmp_path / "wt_ok"
    wt_no = tmp_path / "wt_no"
    subprocess.run(["git", "-C", repo_a, "worktree", "add", "-q", str(wt_ok), "-b", "wt-ok"], check=True)
    subprocess.run(["git", "-C", repo_a, "worktree", "add", "-q", str(wt_no), "-b", "wt-no"], check=True)
    ok_runner = wt_ok / ".venv/bin/pytest"
    ok_runner.parent.mkdir(parents=True)
    ok_runner.write_text("#!/bin/sh\nexit 0\n")
    ok_runner.chmod(0o755)

    ctx_wt_ok = LiveContext.build(hosts.ClaudeCode(), str(wt_ok), env=_env(tmp_path, "wt-ok-prof", shared_root))
    ctx_wt_no = LiveContext.build(hosts.ClaudeCode(), str(wt_no), env=_env(tmp_path, "wt-no-prof", shared_root))
    assert ".venv/bin/pytest" in shared.select_for_injection(ctx_wt_ok)[0]
    assert not shared.select_for_injection(ctx_wt_no)[0]

    # Distinct repo_b with its own .venv/bin/pytest does not receive repo_a's shared repair.
    ctx_b = LiveContext.build(hosts.ClaudeCode(), repo_b, env=_env(tmp_path, "pb", shared_root))
    assert not shared.select_for_injection(ctx_b)[0]

    # Contradiction in wt_ok: bare `pytest` succeeds directly, invalidating the shared repair.
    for idx in range(2):
        contra = _claude_log(str(tmp_path / f"contra-{idx}.jsonl"), f"c-{idx}", str(wt_ok), [
            ("pytest", "1 passed", 0),
        ])
        fold.fold_session(ctx_wt_ok, f"c-{idx}", contra)
    entries = shared.list_facts(ctx_wt_ok)
    assert entries and entries[0]["state"] == "INVALIDATED"
    assert not shared.select_for_injection(ctx_wt_ok)[0]


def test_provenance_mixed_repo_compressed_deleted_and_experimental_optout(tmp_path):
    import subprocess
    repo_a = _git_repo(tmp_path, "repo_a")
    repo_b = _git_repo(tmp_path, "repo_b")
    subprocess.run(["git", "-C", repo_b, "remote", "set-url", "origin", "https://example.com/org/repo-b.git"], check=True)
    root = tmp_path / "state"
    shared_root = tmp_path / "shared"
    env = {"TOKENECONOMIZER_HOME": str(root), "TE_MICROSKILLS": "envfacts",
           "TE_SHARED_KNOWLEDGE_DIR": str(shared_root)}
    ctx = LiveContext.build(hosts.ClaudeCode(), repo_a, env=env)

    # Mixed repository inside one conversation -> mixed_repository.
    mixed = tmp_path / "mixed.jsonl"
    _claude_log(str(mixed), "mixed-1", repo_a, [("pytest", "1 passed", 0)])
    with open(mixed, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "type": "assistant", "sessionId": "mixed-1", "cwd": repo_b,
            "message": {"content": [{"type": "tool_use", "id": "t2", "name": "Bash",
                                     "input": {"command": "pytest"}}]},
        }) + "\n")
    assert history.source_exclusion(ctx, str(mixed), "mixed-1", head={"cwd": repo_a}, historical=True) == "mixed_repository"

    # Compressed transcript -> compressed.
    assert history.source_exclusion(ctx, str(mixed), "comp-1", head={"cwd": repo_a, "compressed": True}, historical=True) == "compressed"

    # Deleted workspace -> deleted_workspace.
    assert history.source_exclusion(
        ctx, str(mixed), "del-1",
        head={"cwd": str(tmp_path / "gone"), "attribution_status": "deleted_workspace"},
        historical=True,
    ) == "deleted_workspace"

    # TE_EXPERIMENTAL=1 blocks both live hook and historical/live fold.
    exp_env = dict(env, TE_EXPERIMENTAL="1")
    exp_ctx = LiveContext.build(hosts.ClaudeCode(), repo_a, env=exp_env)
    assert hook.run({"hook_event_name": "SessionStart", "session_id": "exp-1", "cwd": repo_a}, exp_env) == {}
    assert history.source_exclusion(exp_ctx, str(mixed), "exp-1", historical=False) == "experimental_session"
    assert fold.fold_locked(exp_ctx, "exp-1", str(mixed))["error"] == "experimental_session"
    assert not shared.list_facts(ctx)
