"""Regression tests for explicit safe historical reconciliation CLI (Item 5)."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys

from tests.test_shared_knowledge import _agy_log, _claude_log, _git_repo
from tokeneconomizer.microskills import envfacts, observe
from tokeneconomizer.plugin import cli, fold, history, hosts, shared
from tokeneconomizer.plugin.context import LiveContext

VENV_PY = "apps/api/.venv/bin/python"


def _make_venv_python(repo_root):
    exe = Path(repo_root) / VENV_PY
    exe.parent.mkdir(parents=True, exist_ok=True)
    interp = Path(sys.executable).resolve()
    if exe.exists() or exe.is_symlink():
        exe.unlink()
    exe.symlink_to(interp)
    (exe.parent.parent / "pyvenv.cfg").write_text(f"home = {interp.parent}\n", encoding="utf-8")
    return exe


def _tree_digest(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def _downgrade_store_to_legacy(ctx, version=1, schema=1):
    """Simulate a pre-V1.1a store at an older extraction_version / evidence_schema."""
    inj = ctx.store.read("injection.json") or {}
    inj["extraction_version"] = version
    inj.pop("evidence_schema", None)
    if schema != 1:
        inj["evidence_schema"] = schema
    ctx.store.write("injection.json", inj)

    ef_path = history._envfacts_state_path_readonly(ctx)
    if ef_path:
        doc = json.loads(Path(ef_path).read_text(encoding="utf-8"))
        doc["extraction_version"] = version
        doc.pop("evidence_schema", None)
        for rec in (doc.get("facts") or {}).values():
            rec.get("params", {}).pop("evidence", None)
            rec.get("params", {}).pop("b_witnesses", None)
        Path(ef_path).write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _run_cli(argv, env, capsys, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    rc = cli.main(argv)
    captured = capsys.readouterr()
    return rc, captured.out, captured.err


def test_reconcile_dry_run_is_read_only_and_reports_versions(tmp_path, capsys, monkeypatch):
    repo = _git_repo(tmp_path, "rec-dry")
    _make_venv_python(repo)
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"s-{i}.jsonl"), f"s-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx, f"s-{i}", tr)
    _downgrade_store_to_legacy(ctx, version=1, schema=1)

    digest_before = _tree_digest(tmp_path / "te")
    rc, out, _ = _run_cli(
        ["--host", "claude", "--cwd", repo, "history", "reconcile", "--dry-run", "--json"],
        env, capsys, monkeypatch,
    )
    assert rc == 0
    doc = json.loads(out)
    assert doc["state"] == "dry_run" and doc["dry_run"] is True
    assert doc["needs_reconcile"] is True
    assert doc["source_extraction_version"] == 1
    assert doc["target_extraction_version"] == envfacts.EXTRACTION_VERSION
    assert doc["source_evidence_schema"] == 1
    assert doc["target_evidence_schema"] == envfacts.EVIDENCE_SCHEMA_VERSION
    assert doc["folded_sessions"] == 4 and doc["replayable_sessions"] == 4
    assert doc["before_facts"]["local_total"] >= 1
    # Strictly read-only: zero bytes modified anywhere under TOKENECONOMIZER_HOME.
    assert _tree_digest(tmp_path / "te") == digest_before


def test_reconcile_apply_upgrades_is_idempotent_and_supports_rollback(tmp_path, capsys, monkeypatch):
    repo = _git_repo(tmp_path, "rec-apply")
    _make_venv_python(repo)
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(12):
        cmds = (
            [("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
             (f"{VENV_PY} -c 'import fastapi'", "ok", 0)]
            if i < 4 else [(f"{VENV_PY} -c 'import fastapi'", "ok", 0)]
        )
        tr = _claude_log(str(tmp_path / f"s-{i:02}.jsonl"), f"s-{i:02}", repo, cmds)
        fold.fold_session(ctx, f"s-{i:02}", tr)

    # Simulate legacy RC1 state where hysteresis left fire_num=4, fire_den=12 (non-injectable).
    _downgrade_store_to_legacy(ctx, version=3, schema=1)
    ef_path = history._envfacts_state_path_readonly(ctx)
    legacy_doc = json.loads(Path(ef_path).read_text(encoding="utf-8"))
    legacy_doc["facts"]["form_repair:run_interpreter:python3"]["life"]["fire_num"] = 4
    legacy_doc["facts"]["form_repair:run_interpreter:python3"]["life"]["fire_den"] = 12
    Path(ef_path).write_text(json.dumps(legacy_doc, indent=2), encoding="utf-8")

    # Apply reconciliation -> upgrades to schema 2 and recovers injectability!
    rc, out, _ = _run_cli(
        ["--host", "claude", "--cwd", repo, "history", "reconcile", "--json"],
        env, capsys, monkeypatch,
    )
    assert rc == 0
    res1 = json.loads(out)
    assert res1["state"] == "done" and res1["reconciled"] is True
    assert res1["before_facts"]["local_injectable"] == 0
    assert res1["after_facts"]["local_injectable"] == 1
    assert res1["after_extraction_version"] == envfacts.EXTRACTION_VERSION
    assert res1["after_evidence_schema"] == envfacts.EVIDENCE_SCHEMA_VERSION
    assert res1["backup_dir"] and os.path.isdir(res1["backup_dir"])

    # Repeat invocation is idempotent: zero rewrite, no new backup.
    digest_after = _tree_digest(tmp_path / "te")
    rc2, out2, _ = _run_cli(
        ["--host", "claude", "--cwd", repo, "history", "reconcile", "--json"],
        env, capsys, monkeypatch,
    )
    assert rc2 == 0
    res2 = json.loads(out2)
    assert res2["state"] == "done" and res2["idempotent"] is True and res2["backup_dir"] is None
    assert _tree_digest(tmp_path / "te") == digest_after

    # Path traversal rollback is rejected.
    bad_rb = history.restore_backup(ctx, str(tmp_path))
    assert bad_rb["state"] == "error"

    # Valid rollback restores exact prior schema-1 state.
    rc3, out3, _ = _run_cli(
        ["--host", "claude", "--cwd", repo, "history", "reconcile",
         "--rollback", res1["backup_dir"], "--json"],
        env, capsys, monkeypatch,
    )
    assert rc3 == 0
    rb = json.loads(out3)
    assert rb["state"] == "done" and rb["restored"] is True
    assert rb["after_evidence_schema"] == 1
    assert rb["after_facts"]["local_injectable"] == 0


def test_reconcile_preserves_forgotten_rejected_and_invalidates_loopback(tmp_path):
    repo = _git_repo(tmp_path, "rec-preserve")
    _make_venv_python(repo)
    shared_dir = str(tmp_path / "shared")
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": shared_dir,
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"p-{i}.jsonl"), f"p-{i}", repo, [
            ("pytest", "ModuleNotFoundError: No module named 'pytest'", 1),
            (".venv/bin/pytest", "1 passed", 0),
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx, f"p-{i}", tr)

    # Forget local pytest fact; manually reject shared pytest fact; inject invalid loopback boundary.
    fold.forget_microskills(ctx, ["form_repair:run_tests:pytest"])
    pytest_shared = next(f["id"] for f in shared.list_facts(ctx) if "pytest" in f["id"])
    shared.reject_fact(ctx, pytest_shared, reason="operator rejected")
    sstore = shared.shared_store_for(ctx)
    sdoc = sstore.read("shared_facts.json")
    sdoc["facts"]["boundary:fetch_remote"] = {
        "id": "boundary:fetch_remote", "family": "boundary",
        "claim": "Outbound connections to 127.0.0.1:8000 are refused here.",
        "params": {"hosts": {"127.0.0.1:8000": 4}},
        "high": True, "state": "VALIDATED",
        "scope": {"os": shared.current_os(), "repo_key": ctx.repo.key, "remote": ctx.repo.remote,
                  "branch": "", "requires_path": ""},
        "confirm_events": [{"key": f"x:{i}", "seq": i} for i in range(1, 5)],
        "contradict_events": [], "contra_streak": 0, "last_seq": 4,
    }
    sstore.write("shared_facts.json", sdoc)

    _downgrade_store_to_legacy(ctx, version=1, schema=1)
    res = history.reconcile(ctx)
    assert res["state"] == "done" and res["reconciled"] is True

    # Forgotten local fact stays forgotten.
    dist = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, vocab=observe.GENERIC)
    assert "form_repair:run_tests:pytest" in dist.forgotten
    assert "form_repair:run_tests:pytest" not in dist.facts
    assert "form_repair:run_interpreter:python3" in dist.facts

    # REJECTED shared fact stays REJECTED; loopback boundary is INVALIDATED.
    by_id = {f["id"]: f for f in shared.list_facts(ctx)}
    assert by_id[pytest_shared]["state"] == "REJECTED"
    assert by_id["boundary:fetch_remote"]["state"] == "INVALIDATED"


def test_reconcile_missing_transcripts_refuse_default_and_preserve_when_allowed(tmp_path):
    repo = _git_repo(tmp_path, "rec-missing")
    _make_venv_python(repo)
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    trs = []
    for i in range(5):
        tr = _claude_log(str(tmp_path / f"m-{i}.jsonl"), f"m-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        trs.append(tr)
        fold.fold_session(ctx, f"m-{i}", tr)
    _downgrade_store_to_legacy(ctx, version=1, schema=1)

    # Delete 1 transcript; default reconcile refuses without modifying state.
    os.remove(trs[0])
    digest_before = _tree_digest(tmp_path / "te")
    res_refuse = history.reconcile(ctx)
    assert res_refuse["state"] == "partial"
    assert res_refuse["reason"] == "upgrade_transcripts_unavailable"
    assert res_refuse["preserved_without_transcript"] == 1
    assert res_refuse["missing_transcripts"][0]["session_id"] == "m-0"
    assert _tree_digest(tmp_path / "te") == digest_before

    # With allow_missing_transcripts=True, replays available 4 and preserves m-0's folded & ledger records.
    res_ok = history.reconcile(ctx, allow_missing_transcripts=True)
    assert res_ok["state"] == "done" and res_ok["reconciled"] is True
    assert res_ok["preserved_without_transcript"] == 1
    folded = ctx.store.read("folded.json")
    assert set(folded) == {f"m-{i}" for i in range(5)}
    ledger_sids = {r.get("session_id") for r in ctx.store.read_lines("ledger.jsonl")
                   if isinstance(r, dict) and r.get("kind") == "session"}
    assert "m-0" in ledger_sids

    # If ALL transcripts are missing, never overwrite existing bank with empty state.
    for tr in trs[1:]:
        os.remove(tr)
    _downgrade_store_to_legacy(ctx, version=1, schema=1)
    res_none = history.reconcile(ctx, allow_missing_transcripts=True)
    assert res_none["state"] == "partial" and res_none["reason"] == "no_replayable_transcripts"
    assert history._fact_accounting(ctx)["local_total"] >= 1


def test_reconcile_handles_lock_contention_and_interrupted_journal(tmp_path):
    repo = _git_repo(tmp_path, "rec-lock")
    env = {"TOKENECONOMIZER_HOME": str(tmp_path / "te"), "TE_MICROSKILLS": "envfacts", "TE_LOOPGUARD": "off"}
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    tr = _claude_log(str(tmp_path / "l-0.jsonl"), "l-0", repo, [("echo 1", "1", 0)])
    fold.fold_session(ctx, "l-0", tr)

    # Lock contention returns busy cleanly.
    with ctx.store.locked("fold", timeout=1.0) as got:
        assert got
        busy = history.reconcile(ctx, budget_s=0.05)
        assert busy["state"] == "busy"

    # Interrupted journal is recovered cleanly before reconcile proceeds.
    bdir = history._backup_store(ctx.store)
    ctx.store.write(history.RECONCILE_JOURNAL, {"phase": "publishing", "backup_dir": bdir, "at": 1})
    ctx.store.write("folded.json", {"corrupted": {"at": 1}})
    res = history.reconcile(ctx)
    assert res["state"] == "done" and res["recovered_journal"] is True
    assert "l-0" in (ctx.store.read("folded.json") or {})
    assert "corrupted" not in (ctx.store.read("folded.json") or {})


def test_reconcile_all_repos_supports_antigravity_and_multi_host(tmp_path, capsys, monkeypatch):
    repo = _git_repo(tmp_path, "rec-multi")
    repo_file = os.path.join(repo, "app.py")
    Path(repo_file).write_text("x = 1\n", encoding="utf-8")
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_LOOPGUARD": "off",
    }
    repair = [("pytest", "ModuleNotFoundError: No module named 'pytest'", 1),
              (".venv/bin/pytest", "1 passed", 0)]

    # Populate both Claude AND Antigravity stores for the same repo under TOKENECONOMIZER_HOME.
    ctx_cl = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    ctx_ag = LiveContext.build(hosts.Antigravity(), repo, env=env)
    for i in range(4):
        tr_cl = _claude_log(str(tmp_path / f"cl-{i}.jsonl"), f"cl-{i}", repo, repair)
        fold.fold_session(ctx_cl, f"cl-{i}", tr_cl)
        tr_ag = _agy_log(str(tmp_path / f"ag-{i}" / "transcript_full.jsonl"), repo_file, repair,
                         session_tag=f"ag-{i}")
        fold.fold_session(ctx_ag, f"ag-{i}", tr_ag)

    _downgrade_store_to_legacy(ctx_cl, version=1, schema=1)
    _downgrade_store_to_legacy(ctx_ag, version=1, schema=1)

    rc, out, _ = _run_cli(["history", "reconcile", "--all-repos", "--json"], env, capsys, monkeypatch)
    assert rc == 0
    doc = json.loads(out)
    assert doc["summary"]["total_stores"] == 2
    assert doc["summary"]["reconciled"] == 2
    hosts_seen = {s["host"] for s in doc["stores"]}
    assert hosts_seen == {"claude", "antigravity"}
    assert all(s["after_evidence_schema"] == envfacts.EVIDENCE_SCHEMA_VERSION for s in doc["stores"])


def test_reconcile_succeeds_when_checkpoint_lacks_provenance_policy_or_repo_outside_import_scope(tmp_path):
    from tokeneconomizer.plugin import provenance
    repo = _git_repo(tmp_path, "rec-scope")
    _make_venv_python(repo)
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"sc-{i}.jsonl"), f"sc-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx, f"sc-{i}", tr)
    # Write a provenance manifest restricting history import to a different repo key.
    Path(ctx.root).mkdir(parents=True, exist_ok=True)
    (Path(ctx.root) / provenance.MANIFEST).write_text(json.dumps({
        "version": 1, "repository_keys": ["other-repo-only"],
    }), encoding="utf-8")
    _downgrade_store_to_legacy(ctx, version=1, schema=1)
    res = history.reconcile(ctx)
    assert res["state"] == "done" and res["reconciled"] is True
    assert res["after_evidence_schema"] == envfacts.EVIDENCE_SCHEMA_VERSION


# --------------------------------------------------------------------------------------
# Phase E Corrective Regressions (Queue durability, concurrency, exclusions, outcomes,
# unsafe rollback refusal, and whole-root snapshot + quarantine recovery)
# --------------------------------------------------------------------------------------
def test_reconcile_shared_lock_contention_retains_queue_and_retries_cleanly(tmp_path, capsys, monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import patch
    from tokeneconomizer.plugin.store import Store

    repo = _git_repo(tmp_path, "rec-queue")
    _make_venv_python(repo)
    shared_dir = str(tmp_path / "shared")
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": shared_dir,
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"q-{i}.jsonl"), f"q-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx, f"q-{i}", tr)
    _downgrade_store_to_legacy(ctx, version=1, schema=1)
    sh_store = shared.shared_store_for(ctx)
    os.remove(sh_store.path("shared_facts.json"))

    orig_locked = Store.locked
    @contextmanager
    def busy_shared(store, key, *args, **kwargs):
        if store.base == sh_store.base and key == "shared_facts":
            yield False
        else:
            with orig_locked(store, key, *args, **kwargs) as got:
                yield got

    with patch.object(Store, "locked", busy_shared):
        rc1, out1, _ = _run_cli(
            ["--host", "claude", "--cwd", repo, "history", "reconcile", "--json"],
            env, capsys, monkeypatch,
        )
    assert rc1 == 1
    res1 = json.loads(out1)
    assert res1["state"] == "partial" and res1["outcome"] == "pending_shared"
    assert res1["pending_shared_count"] == 4
    assert ctx.store.read(history.PENDING_SHARED_FILE)

    # Retry once lock is released: drains pending_shared cleanly and exits 0.
    rc2, out2, _ = _run_cli(
        ["--host", "claude", "--cwd", repo, "history", "reconcile", "--json"],
        env, capsys, monkeypatch,
    )
    assert rc2 == 0
    res2 = json.loads(out2)
    assert res2["state"] == "done" and res2["outcome"] == "reconciled"
    assert res2["pending_shared_count"] == 0
    assert not os.path.exists(ctx.store.path(history.PENDING_SHARED_FILE))
    assert shared.list_facts(ctx)[0]["state"] == "VALIDATED"

    # Third run is strictly up-to-date and idempotent.
    rc3, out3, _ = _run_cli(
        ["--host", "claude", "--cwd", repo, "history", "reconcile", "--json"],
        env, capsys, monkeypatch,
    )
    assert rc3 == 0
    res3 = json.loads(out3)
    assert res3["outcome"] == "up_to_date" and res3["idempotent"] is True


def test_reconcile_preserves_concurrent_forget_decision(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from unittest.mock import patch

    repo = _git_repo(tmp_path, "rec-forget-race")
    _make_venv_python(repo)
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"f-{i}.jsonl"), f"f-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx, f"f-{i}", tr)
    _downgrade_store_to_legacy(ctx, version=1, schema=1)

    fid = "form_repair:run_interpreter:python3"
    snap_taken = Event()
    curate_done = Event()
    real_collect = history._collect_forgotten_records
    def intercept(c):
        recs = real_collect(c)
        if not snap_taken.is_set():
            snap_taken.set()
            assert curate_done.wait(10)
        return recs

    with patch.object(history, "_collect_forgotten_records", intercept):
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(history.reconcile, ctx, include_new_history=False)
            assert snap_taken.wait(10)
            forgot = fold.forget_microskills(ctx, [fid])
            curate_done.set()
            res = fut.result()
    assert forgot[0][1] is True
    assert res["state"] == "done" and res["outcome"] == "reconciled"
    assert fid in history._collect_forgotten_records(ctx)
    assert fid not in ((ctx.store.read("injection.json") or {}).get("rendered_ids") or ())


def test_reconcile_refuses_rewritten_prior_transcript_and_handles_excluded_prior_sessions(
    tmp_path, capsys, monkeypatch
):
    from tokeneconomizer.plugin import provenance

    repo = _git_repo(tmp_path, "rec-hash-excl")
    _make_venv_python(repo)
    shared_dir = str(tmp_path / "shared")
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": shared_dir,
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    paths = []
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"m-{i}.jsonl"), f"m-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        paths.append(tr)
        fold.fold_session(ctx, f"m-{i}", tr)
    _downgrade_store_to_legacy(ctx, version=1, schema=1)

    # 1. Rewriting prior transcript bytes under recorded content_hash must fail strict reconcile.
    orig_bytes = Path(paths[0]).read_bytes()
    _claude_log(paths[0], "m-0", repo, [(f"{VENV_PY} -c 'import fastapi'", "ok", 0)])
    rc_mod, out_mod, _ = _run_cli(
        ["--host", "claude", "--cwd", repo, "history", "reconcile", "--json"],
        env, capsys, monkeypatch,
    )
    assert rc_mod == 1
    res_mod = json.loads(out_mod)
    assert res_mod["reason"] == "replay_source_modified"
    assert res_mod["outcome"] == "missing_source"

    # Restore original transcript bytes and add m-0 to history-exclusions.json.
    Path(paths[0]).write_bytes(orig_bytes)
    (Path(ctx.root) / provenance.MANIFEST).write_text(
        json.dumps({"version": 1, "session_ids": ["m-0"]}), encoding="utf-8"
    )
    rc_ex, out_ex, _ = _run_cli(
        ["history", "reconcile", "--all-repos", "--json"], env, capsys, monkeypatch,
    )
    assert rc_ex == 0
    res_ex = json.loads(out_ex)
    assert res_ex["summary"]["reconciled"] == 1
    assert res_ex["summary"]["incomplete_stores"] == 0
    assert ctx.store.read("folded.json")["m-0"].get("excluded") is True
    # Excluded session's shared confirmation event was pruned from shared_facts.json.
    sh_events = shared.list_facts(ctx)[0]["confirm_events"]
    assert all(ev.get("session_id") != "m-0" and ev.get("logical_session_id") != "m-0" for ev in sh_events)


def test_per_store_rollback_refuses_unsafe_states_and_whole_root_snapshot_recovers(
    tmp_path, capsys, monkeypatch
):
    repo = _git_repo(tmp_path, "rec-snap")
    _make_venv_python(repo)
    state_root = tmp_path / "state"
    shared_dir = tmp_path / "external_shared"
    env = {
        "TOKENECONOMIZER_HOME": str(state_root),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_dir),
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"s-{i}.jsonl"), f"s-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx, f"s-{i}", tr)
    _downgrade_store_to_legacy(ctx, version=1, schema=1)

    # Create a custom mode file and symlink inside state_root to verify exact preservation.
    custom_file = state_root / "custom.txt"
    custom_file.write_text("pin\n", encoding="utf-8")
    custom_file.chmod(0o640)
    custom_link = state_root / "pin-link"
    custom_link.symlink_to("custom.txt")

    snap_dir = tmp_path / "snapshot"
    rc_s, out_s, _ = _run_cli(
        ["history", "snapshot", "--state-root", str(state_root),
         "--shared-dir", str(shared_dir), "--out", str(snap_dir), "--json"],
        env, capsys, monkeypatch,
    )
    assert rc_s == 0
    assert json.loads(out_s)["verified"] is True

    # Reconcile modifies both local store and external shared store.
    res = history.reconcile(ctx, include_new_history=False)
    assert res["state"] == "done" and res["backup_dir"]

    # Fold a post-migration session and verify per-store rollback refuses!
    tr_post = _claude_log(str(tmp_path / "post.jsonl"), "post-1", repo, [
        (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
    ])
    fold.fold_session(ctx, "post-1", tr_post)
    rb = history.restore_backup(ctx, res["backup_dir"])
    assert rb["state"] == "refused" and rb["restored"] is False
    assert rb["reason"] == "post_migration_learning_present"
    assert "post-1" in ctx.store.read("folded.json")

    # Active lock must block restore-snapshot.
    quar_busy = tmp_path / "quar-busy"
    with ctx.store.locked("fold") as got:
        assert got
        busy_res = history.restore_root_snapshot(
            str(state_root), str(snap_dir), str(quar_busy), shared_dir=str(shared_dir)
        )
    assert busy_res["state"] == "busy" and busy_res["reason"] == "active_locks_present"

    # Whole-root restore succeeds when quiescent, verifies modes/symlinks, and quarantines post-1.
    quar_dir = tmp_path / "quarantine"
    rc_r, out_r, _ = _run_cli(
        ["history", "restore-snapshot", "--state-root", str(state_root),
         "--shared-dir", str(shared_dir), "--snapshot", str(snap_dir),
         "--quarantine", str(quar_dir), "--json"],
        env, capsys, monkeypatch,
    )
    assert rc_r == 0
    rdoc = json.loads(out_r)
    assert rdoc["restored"] is True and rdoc["verified"] is True
    assert any(s["session_id"] == "post-1" for s in rdoc["post_snapshot_sessions"])
    assert "post-1" not in (ctx.store.read("folded.json") or {})
    assert (custom_file.stat().st_mode & 0o777) == 0o640
    assert custom_link.is_symlink() and os.readlink(custom_link) == "custom.txt"
