"""Regression tests for Findings C (explicit feature activation), E (observation identity), and F (continuous catch-up)."""
import json
import os
import shutil
import subprocess
import time

from tokeneconomizer.plugin import config as te_config, fold, history, hosts, shared
from tokeneconomizer.plugin.context import LiveContext
from scripts import te_profile_manager as pm


def _git_repo(tmp_path, name="repo", remote="git@github.com:org/final-acc.git"):
    r = tmp_path / name
    r.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(r), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(r), check=True)
    (r / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(r), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(r), check=True)
    subprocess.run(["git", "-C", str(r), "remote", "add", "origin", remote], check=True)
    venv_pytest = r / ".venv" / "bin" / "pytest"
    venv_pytest.parent.mkdir(parents=True, exist_ok=True)
    venv_pytest.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    venv_pytest.chmod(0o755)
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


def test_finding_c_explicit_feature_activation_and_effective_env_override(tmp_path):
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("profiles:\n  codex00:\n    kind: codex\n    enabled: true\n", encoding="utf-8")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    state_base = tmp_path / "state"

    # Default enable must NOT supply shared_knowledge_dir, history_import, or paid inference.
    rc = pm.main([
        "--manifest", str(manifest),
        "--runtime-root", str(runtime),
        "--state-base", str(state_base),
        "enable", "codex00",
    ])
    assert rc == 0
    cfg_path = state_base / "codex00" / "config.json"
    written = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert written["shared_knowledge_dir"] == ""
    assert written["history_import"] is False
    assert written["microskills"] == "envfacts"
    assert written["loopguard"] == "off"
    assert not (state_base / "shared").exists()

    # Explicit enable-shared + enable-history + enable-paid, then explicit disable-shared.
    assert pm.main([
        "--manifest", str(manifest), "--runtime-root", str(runtime), "--state-base", str(state_base),
        "enable", "codex00", "--enable-shared", "--enable-history", "--enable-paid",
    ]) == 0
    written2 = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert written2["shared_knowledge_dir"] == str(state_base / "shared")
    assert written2["history_import"] is True
    assert written2["microskills"] == "envfacts+distiller"
    assert written2["loopguard"] == "nudge"

    # Environment override TE_SHARED_KNOWLEDGE_DIR="" disables shared even when config.json sets it.
    eff = te_config.load_config(str(state_base / "codex00"), env={"TE_SHARED_KNOWLEDGE_DIR": ""})
    assert eff.shared_knowledge_dir == ""
    assert eff.warnings == []

    # Explicit disable-shared + disable-history + disable-paid clears them cleanly.
    assert pm.main([
        "--manifest", str(manifest), "--runtime-root", str(runtime), "--state-base", str(state_base),
        "enable", "codex00", "--disable-shared", "--disable-history", "--disable-paid",
    ]) == 0
    written3 = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert written3["shared_knowledge_dir"] == ""
    assert written3["history_import"] is False
    assert written3["microskills"] == "envfacts"
    assert written3["loopguard"] == "off"


def test_finding_e_independent_identical_historical_sessions_promote_while_copy_deduped(tmp_path):
    repo = _git_repo(tmp_path, "r-obs")
    shared_dir = tmp_path / "shared"
    repair = [
        ("pytest", "Exit code 127\npytest: command not found", 127),
        (".venv/bin/pytest", "1 passed", 0),
    ]
    env = {
        "HOME": str(tmp_path / "home"),
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_PROFILE": "claude",
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_dir),
        "TE_FOLD_SYNC": "1",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)

    # Three genuinely independent historical sessions executing identical commands.
    for idx in range(3):
        tr = _claude_session(
            str(tmp_path / f"hist_{idx}.jsonl"), f"h-{idx}", repo, repair,
            ts=f"2026-10-0{idx+1}T10:00:00Z",
        )
        fold.fold_locked(ctx, f"h-{idx}", tr, imported=True, span=(1000.0 + idx, 1001.0 + idx))

    facts = shared.list_facts(ctx)
    assert len(facts) == 1
    assert facts[0]["state"] == "VALIDATED"
    assert facts[0]["evidence"]["confirm_count"] == 3

    # An exact byte-for-byte copy of hist_0 under another session id must be deduplicated.
    copy_path = str(tmp_path / "hist_0_copy.jsonl")
    shutil.copy2(str(tmp_path / "hist_0.jsonl"), copy_path)
    assert shared.observation_hash(copy_path) == shared.observation_hash(str(tmp_path / "hist_0.jsonl"))


def test_finding_f_continuous_catchup_interval_and_off_safety(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path, "r-cu")
    claude_dir = tmp_path / "claude_cfg"
    env_off = {
        "HOME": str(tmp_path / "home"),
        "CLAUDE_CONFIG_DIR": str(claude_dir),
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_MICROSKILLS": "envfacts",
        "TE_HISTORY_IMPORT": "off",
        "TE_FOLD_SYNC": "1",
    }
    proj = claude_dir / "projects" / "p"
    _claude_session(str(proj / "h-1.jsonl"), "h-1", repo, [("echo 1", "1", 0)], ts="2026-10-01T10:00:00Z")

    t0 = time.time()
    # history_import=off -> maybe_start does nothing.
    ctx_off = LiveContext.build(hosts.ClaudeCode(), repo, env=env_off)
    assert history.maybe_start(ctx_off, now=t0) is None

    # Turn history_import on: first start runs initial import -> done.
    env_on = dict(env_off, TE_HISTORY_IMPORT="on")
    ctx_on = LiveContext.build(hosts.ClaudeCode(), repo, env=env_on)
    res1 = history.maybe_start(ctx_on, now=t0)
    assert res1["state"] == "done" and res1["imported"] == 1

    # Add a new session shortly after; before CATCHUP_INTERVAL_S, maybe_start does not scan history.
    _claude_session(
        str(proj / "h-2.jsonl"), "h-2", repo, [("echo 2", "2", 0)],
        ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + 60)), age_s=1800,
    )
    called = []
    orig_history = ctx_on.host.history
    monkeypatch.setattr(ctx_on.host, "history", lambda *a, **k: (called.append(1), orig_history(*a, **k))[1])
    assert history.maybe_start(ctx_on, now=t0 + 60.0) is None
    assert called == []

    # After CATCHUP_INTERVAL_S, maybe_start triggers bounded catchup and imports h-2.
    res2 = history.maybe_start(ctx_on, now=t0 + history.CATCHUP_INTERVAL_S + 10.0)
    assert res2 is not None and res2["mode"] == "catchup" and res2["imported"] == 1
    assert len(called) == 1


def test_over_limit_sessions_are_checkpointed_so_second_catchup_is_noop(tmp_path):
    repo = _git_repo(tmp_path, "r-over")
    claude_dir = tmp_path / "claude_over"
    proj = claude_dir / "projects" / "p"
    for i in range(4):
        _claude_session(
            str(proj / f"ov-{i}.jsonl"), f"ov-{i}", repo,
            [(f"echo {i}", str(i), 0)], ts=f"2026-10-0{i+1}T10:00:00Z",
        )
    env = {
        "HOME": str(tmp_path / "home"),
        "CLAUDE_CONFIG_DIR": str(claude_dir),
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_MICROSKILLS": "envfacts",
        "TE_HISTORY_MAX_SESSIONS": "2",
        "TE_FOLD_SYNC": "1",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    r1 = history.catchup(ctx)
    assert r1["state"] == "done" and r1["imported"] == 2 and r1["over_limit"] == 2
    r2 = history.catchup(ctx)
    assert r2["state"] == "done" and r2["mode"] == "catchup" and r2["imported"] == 0
