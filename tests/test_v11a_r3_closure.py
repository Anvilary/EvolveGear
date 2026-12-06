"""V1.1a-r3: closure of the independent r2 requalification findings.

Each test pins one finding of the r2 report (resumed conversations, evidence identity, durable
shared publication, exclusions on current banks, rollback serialization, quarantine inventory,
exposure boundaries) and the maintenance window that makes whole-root recovery safe.
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.test_shared_knowledge import _agy_log, _claude_log, _git_repo
from tests.test_v11a_reconciliation import _downgrade_store_to_legacy, _make_venv_python
from tokeneconomizer.microskills import envfacts, observe
from tokeneconomizer.plugin import fold, history, hook, hosts, shared
from tokeneconomizer.plugin import store as store_mod
from tokeneconomizer.plugin.context import LiveContext
from tokeneconomizer.plugin.store import Store

A = "python3 -c 'import fictional_dep'"
B = "apps/api/.venv/bin/python -c 'import fictional_dep'"
X = ("ruff", "ruff: command not found", 127)
Y = ("npm", "npm: command not found", 127)
OK = (B, "ok", 0)
FAIL = (A, "ModuleNotFoundError: No module named 'fictional_dep'", 1)
RECOVERY = (A, "ok", 0)
PAIR = [FAIL, OK]
FID = "form_repair:run_interpreter:python3"


@pytest.fixture
def lab(tmp_path):
    repo = _git_repo(tmp_path)
    _make_venv_python(repo)
    ref = Path(repo) / "app.py"
    ref.write_text("answer = 1\n")

    class Lab:
        root = tmp_path

        def ctx(self, name, host=None, share=True, share_name=None, root=None):
            env = {"HOME": str(tmp_path / "home"),
                   "TOKENECONOMIZER_HOME": str(root or tmp_path / name),
                   "TE_PROFILE": name, "TE_MICROSKILLS": "envfacts", "TE_LOOPGUARD": "off",
                   "TE_TOOLPRUNE": "off", "TE_HISTORY_IMPORT": "off", "TE_MODE": "interactive"}
            if share:
                env["TE_SHARED_KNOWLEDGE_DIR"] = str(tmp_path / (share_name or f"shared-{name}"))
            return LiveContext.build(host or hosts.ClaudeCode(), repo, env=env)

        def transcript(self, ctx, name, sid, commands):
            path = tmp_path / "trace" / name
            if ctx.host.name == "antigravity":
                return _agy_log(str(path / ".system_generated/logs/transcript.jsonl"), str(ref),
                                commands)
            return _claude_log(str(path / "trajectory.jsonl"), sid, repo, commands)

        def bank(self, ctx):
            return envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir,
                                                   vocab=observe.GENERIC)

        def train(self, ctx, tag, cmds=PAIR, n=4):
            for i in range(n):
                sid = f"{tag}-{i}"
                rec = fold.fold_session(ctx, sid, self.transcript(ctx, sid, sid, cmds))
                assert rec and not rec.get("error")

    l = Lab()
    l.repo = repo
    l.ref = ref
    return l


# ---- 1. resumed conversations lose no new observations --------------------------------------
def test_repair_split_across_fold_boundary_is_learned(lab):
    ctx = lab.ctx("split")
    assert fold.fold_session(ctx, "first", lab.transcript(ctx, "split", "native", [FAIL]))
    assert fold.fold_session(ctx, "resumed", lab.transcript(ctx, "split", "native", PAIR))
    f = lab.bank(ctx).facts[FID]
    assert f.params["evidence"]["witness_sessions"] == 1


def test_same_fold_id_resumed_with_new_bytes_is_folded_again(lab):
    ctx = lab.ctx("same-id")
    path = lab.transcript(ctx, "same-id", "native", PAIR)
    assert fold.fold_session(ctx, "native", path)
    assert fold.fold_session(ctx, "native", path) is None          # unchanged: nothing to do
    path = lab.transcript(ctx, "same-id", "native", [*PAIR, X])
    rec = fold.fold_session(ctx, "native", path)
    assert rec and rec.get("resumed")
    assert "absent_tool:ruff" in lab.bank(ctx).facts
    folded = ctx.store.read("folded.json")["native"]
    assert folded["folds"] == 2
    # One ledger row per session, however often it is resumed.
    rows = [r for r in ctx.store.read_lines("ledger.jsonl") if r.get("session_id") == "native"]
    assert len(rows) == 1


def test_resumed_pi_session_updates_its_authoritative_usage_record(lab, tmp_path):
    ctx = lab.ctx("pi-resume", hosts.Pi())
    path = tmp_path / "pi-session.jsonl"
    entries = [{"type": "session", "version": 3, "id": "pi-resume", "cwd": lab.repo}]
    parent = None

    def add(role, usage=None):
        nonlocal parent
        entry = {"type": "message", "id": f"e{len(entries)}", "parentId": parent,
                 "message": {"role": role, "content": "continue"}}
        if usage:
            entry["message"].update(model="flint-local", usage={
                "input": 32, "cacheRead": 8, "cacheWrite": 0, "output": 5,
                "cacheWrite1h": 0, "cost": {"total": 0},
            })
        entries.append(entry)
        parent = entry["id"]

    add("user")
    add("assistant", usage=True)
    add("assistant", usage=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")
    ctx.store.append("ledger.jsonl", {"kind": "overhead", "session_id": "pi-resume", "at": 1})
    assert fold.fold_session(ctx, "pi-resume", str(path))

    add("user")
    add("assistant", usage=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")
    replace = store_mod._replace

    def interrupted_replace(src, dst):
        if dst == ctx.store.path("ledger.jsonl"):
            raise OSError("interrupted ledger update")
        return replace(src, dst)

    with patch.object(store_mod, "_replace", side_effect=interrupted_replace):
        with pytest.raises(OSError, match="interrupted ledger update"):
            fold.fold_session(ctx, "pi-resume", str(path))

    before_retry = [r for r in ctx.store.read_lines("ledger.jsonl") if r.get("kind") == "session"]
    assert len(before_retry) == 1
    assert (before_retry[0]["requests"], before_retry[0]["input_tokens"],
            before_retry[0]["cache_read_input_tokens"], before_retry[0]["output_tokens"],
            before_retry[0]["prompts"]) == (2, 64, 16, 10, 1)
    assert fold.fold_session(ctx, "pi-resume", str(path))
    rows = ctx.store.read_lines("ledger.jsonl")
    sessions = [r for r in rows if r.get("kind") == "session" and r.get("session_id") == "pi-resume"]
    assert len(sessions) == 1
    assert (sessions[0]["requests"], sessions[0]["input_tokens"],
            sessions[0]["cache_read_input_tokens"], sessions[0]["output_tokens"],
            sessions[0]["prompts"]) == (3, 96, 24, 15, 2)
    assert [r["kind"] for r in rows] == ["overhead", "session"]
    assert fold.fold_session(ctx, "pi-resume", str(path)) is None
    assert ctx.store.read_lines("ledger.jsonl") == rows


def test_rewritten_and_truncated_trace_still_learns_new_commands(lab):
    ctx = lab.ctx("rewrite")
    for alias, commands in (("initial", PAIR), ("truncated", [X]), ("extended", [X, Y])):
        assert fold.fold_session(ctx, alias, lab.transcript(ctx, "rewrite", "rw", commands))
    d = lab.bank(ctx)
    assert {"absent_tool:ruff", "absent_tool:npm"} <= set(d.facts)
    assert d.ingested["rw"]["rewritten"] == 1


def test_call_moved_into_full_representation_prefix_is_learned(lab):
    ctx = lab.ctx("agy-alt", hosts.Antigravity())
    native = "10000000-0000-4000-8000-000000000001"
    agy_path = lab.transcript(ctx, native, native, PAIR)
    assert fold.fold_session(ctx, "short", agy_path)
    full = _agy_log(str(Path(agy_path).with_name("transcript_full.jsonl")), str(lab.ref),
                    [X, *PAIR])
    assert fold.fold_session(ctx, "full", full)
    assert any(f.family == "absent_tool" for f in lab.bank(ctx).facts.values())
    # The repair was not counted twice by the second representation.
    assert lab.bank(ctx).facts[FID].params["evidence"]["witness_sessions"] == 1


# ---- 2. one native conversation is one session witness -------------------------------------
def test_extensions_of_one_conversation_confirm_once(lab):
    ctx = lab.ctx("chunks")
    for count in range(1, 5):
        assert fold.fold_session(ctx, f"chunk-{count}",
                                 lab.transcript(ctx, "chunks", "one-native", [X] * count))
    f = lab.bank(ctx).facts["absent_tool:ruff"]
    assert (len(f.life.confirms), f.life.fire_den, f.injectable()) == (1, 1, False)


def test_repeated_contradictions_in_one_conversation_do_not_retire(lab):
    ctx = lab.ctx("contra")
    lab.train(ctx, "train")
    for i, commands in enumerate(([RECOVERY], [RECOVERY, RECOVERY], [RECOVERY] * 3)):
        assert fold.fold_session(ctx, f"rev-{i}",
                                 lab.transcript(ctx, "contra", "one-contradicting", commands))
    f = lab.bank(ctx).facts[FID]
    assert f.state != "RETIRED"
    assert len(f.life.contradicts) <= 1
    assert f.params["evidence"]["contradict_sessions"] == 1
    entry = next(e for e in shared.list_facts(ctx) if e["family"] == "form_repair")
    assert len(entry["contradict_events"]) <= 1


def test_two_distinct_conversations_still_contradict(lab):
    ctx = lab.ctx("contra2")
    lab.train(ctx, "train")
    for sid in ("c-1", "c-2"):
        fold.fold_session(ctx, sid, lab.transcript(ctx, sid, sid, [RECOVERY]))
    assert lab.bank(ctx).facts[FID].params["evidence"]["contradict_sessions"] == 2


def test_independent_sessions_still_accumulate(lab):
    ctx = lab.ctx("independent")
    lab.train(ctx, "ind")
    ev = lab.bank(ctx).facts[FID].params["evidence"]
    assert ev["witness_sessions"] == 4
    assert lab.bank(ctx).facts[FID].injectable()


# ---- 3. authoritative identity beats raw-byte equality --------------------------------------
def test_distinct_antigravity_ids_with_identical_bytes_are_distinct(lab):
    ctx = lab.ctx("agy-exact", hosts.Antigravity())
    for i in range(4):
        sid = f"00000000-0000-4000-8000-00000000000{i}"
        path = lab.transcript(ctx, sid, sid, PAIR)
        assert fold.native_identity(ctx.host, path, "x") == (sid, True)
        assert fold.fold_session(ctx, sid, path)
    assert lab.bank(ctx).facts[FID].params["evidence"]["witness_sessions"] == 4


def test_non_authoritative_copies_still_deduplicate(lab, tmp_path):
    ctx = lab.ctx("copies")
    path = lab.transcript(ctx, "copies", "orig", PAIR)
    assert fold.fold_session(ctx, "orig", path)
    rec = fold.fold_session(ctx, "alias", path)            # same bytes, same native id
    assert rec.get("deduplicated")
    assert lab.bank(ctx).facts[FID].params["evidence"]["witness_sessions"] == 1


# ---- 4. durable shared publication ----------------------------------------------------------
def test_publication_failure_is_owed_and_settled_by_next_fold(lab):
    ctx = lab.ctx("publish")
    path = lab.transcript(ctx, "publish", "pub-native", PAIR)
    with patch.object(shared, "publish_from_local", side_effect=OSError("injected")):
        rec = fold.fold_session(ctx, "pub-native", path)
    assert rec["injection"]["shared_pending"]
    assert len(lab.bank(ctx).shared_obligations) == 1
    assert not shared.list_facts(ctx)
    # The pending reason makes reconciliation incomplete, never "up to date".
    assert "pending_shared" in history.reconcile_plan(ctx, include_new_history=False)["reasons"]
    fold.fold_session(ctx, "next", lab.transcript(ctx, "next", "next", [("pwd", lab.repo, 0)]))
    assert not lab.bank(ctx).shared_obligations
    assert len(shared.list_facts(ctx)) == 1


def test_publication_lock_busy_keeps_obligation_until_reconcile(lab):
    ctx = lab.ctx("busy")
    path = lab.transcript(ctx, "busy", "busy-native", PAIR)
    busy = {"committed": False, "reason": "shared_lock_busy"}
    with patch.object(shared, "publish_from_local", return_value=busy):
        fold.fold_session(ctx, "busy-native", path)
    assert len(lab.bank(ctx).shared_obligations) == 1
    res = history.reconcile(ctx, include_new_history=False)
    assert res["outcome"] in ("reconciled", "up_to_date")
    assert not lab.bank(ctx).shared_obligations
    assert len(shared.list_facts(ctx)) == 1


def test_republishing_an_acknowledged_fold_adds_nothing(lab):
    ctx = lab.ctx("idempotent")
    lab.train(ctx, "idem", n=2)
    before = json.dumps(shared.list_facts(ctx), sort_keys=True, default=str)
    d = lab.bank(ctx)
    d.shared_obligations["idem-0|x"] = {"session_id": "idem-0", "logical_session_id": "idem-0",
                                        "content_hash": "x", "digest": {"verdicts": {
                                            FID: ["confirm", True, True]}}}
    with ctx.store.locked("mechanisms"):
        assert fold.settle_shared_obligations(ctx, d)["complete"]
    after = shared.list_facts(ctx)
    assert sum(len(e["confirm_events"]) for e in after) == \
        sum(len(e["confirm_events"]) for e in json.loads(before))


def test_queue_exception_keeps_failing_item_and_tail(lab):
    ctx = lab.ctx("tail")
    queue = []
    for i in range(3):
        sid = f"publish-{i}"
        path = lab.transcript(ctx, sid, sid, PAIR)
        queue.append([{"id": sid, "logical_session_id": sid, "path": path,
                       "content_hash": history.file_content_hash(path)}, {}])
    ctx.store.write(history.PENDING_SHARED_FILE, queue)
    with patch.object(shared, "publish_from_local", side_effect=[
            {"committed": False, "reason": "shared_lock_busy"}, OSError("interrupted")]):
        ack = history._drain_pending_shared(ctx)
    assert ack["complete"] is False
    kept = ctx.store.read(history.PENDING_SHARED_FILE)
    assert [p[0]["id"] for p in kept] == ["publish-0", "publish-1", "publish-2"]
    ack = history._drain_pending_shared(ctx)
    assert ack["complete"] and ack["drained"] == 3
    assert ctx.store.read(history.PENDING_SHARED_FILE) is None


# ---- 5. exclusions on an already-current bank ----------------------------------------------
def test_new_exclusion_on_current_bank_requires_and_applies_reconcile(lab):
    ctx = lab.ctx("excl")
    lab.train(ctx, "ex")
    lab.train(ctx, "keep", n=1)
    assert lab.bank(ctx).facts[FID].injectable()
    Store(ctx.root).write("history-exclusions.json", {
        "version": 1, "session_ids": ["ex-0", "ex-1", "ex-2"]})
    plan = history.reconcile_plan(ctx, include_new_history=False)
    assert plan["needs_reconcile"] and "exclusion_policy:3" in plan["reasons"]
    res = history.reconcile(ctx, include_new_history=False)
    assert res["outcome"] == "reconciled"
    assert not lab.bank(ctx).facts[FID].injectable()
    folded = ctx.store.read("folded.json")
    assert all(folded[f"ex-{i}"].get("excluded") for i in range(3))
    assert not folded["keep-0"].get("excluded")
    # Converged: the next plan finds nothing to do.
    assert not history.reconcile_plan(ctx, include_new_history=False)["needs_reconcile"]


def test_exclusion_reconcile_preserves_manual_forget(lab):
    ctx = lab.ctx("excl-forget")
    lab.train(ctx, "ex")
    lab.train(ctx, "other", cmds=[X], n=3)
    fold.forget_microskills(ctx, ["absent_tool:ruff"])
    Store(ctx.root).write("history-exclusions.json", {"version": 1, "session_ids": ["ex-0"]})
    history.reconcile(ctx, include_new_history=False)
    d = lab.bank(ctx)
    assert "absent_tool:ruff" in d.forgotten and "absent_tool:ruff" not in d.facts


# ---- 6. rollback is serialized with curation -------------------------------------------------
def test_forget_cannot_land_between_rollback_checks_and_swap(lab):
    ctx = lab.ctx("rollback", share=False)
    lab.train(ctx, "rb")
    _downgrade_store_to_legacy(ctx)
    migration = history.reconcile(ctx, include_new_history=False)
    entered, resume = threading.Event(), threading.Event()
    accounting = history._fact_accounting

    def paused(candidate):
        if candidate is ctx and not entered.is_set():
            entered.set()
            assert resume.wait(10)
        return accounting(candidate)

    with patch.object(history, "_fact_accounting", paused):
        with ThreadPoolExecutor(max_workers=2) as pool:
            rollback = pool.submit(history.restore_backup, ctx, migration["backup_dir"])
            assert entered.wait(10)
            forget = pool.submit(fold.forget_microskills, ctx, [FID])
            time.sleep(0.5)
            assert not forget.done()                # waits for the rollback's lock
            resume.set()
            assert rollback.result()["state"] == "done"
            forget.result()
    assert FID in lab.bank(ctx).forgotten


# ---- 7. recovery inventory and the maintenance window ---------------------------------------
def test_quarantine_inventory_lists_only_active_new_or_changed_sessions(lab):
    ctx = lab.ctx("roots", root=lab.root / "active" / "profile")
    lab.train(ctx, "root-train")
    active, external = lab.root / "active", Path(ctx.config.shared_knowledge_dir)
    snap, quar = lab.root / "snapshot", lab.root / "quarantine"
    assert history.create_root_snapshot(str(active), str(snap), shared_dir=str(external))["verified"]
    assert not (snap / "state_root" / store_mod.FENCE).exists()
    assert fold.fold_session(ctx, "post", lab.transcript(ctx, "post", "post", PAIR))
    resumed = lab.transcript(ctx, "root-train-0", "root-train-0", [*PAIR, X])
    assert fold.fold_session(ctx, "root-train-0", resumed)
    backup = Path(ctx.store.path("backups", "sample"))
    backup.mkdir(parents=True)
    (backup / "folded.json").write_text(json.dumps(
        {"root-train-1": ctx.store.read("folded.json")["root-train-1"]}))
    res = history.restore_root_snapshot(str(active), str(snap), str(quar), shared_dir=str(external))
    assert res["verified"]
    changes = {s["session_id"]: s["change"] for s in res["post_snapshot_sessions"]}
    assert changes == {"post": "new", "root-train-0": "changed"}
    assert (quar / "state_root" / backup.relative_to(active) / "folded.json").is_file()
    assert store_mod.fence_of(str(active)) is None          # window closed after restore


def test_maintenance_window_turns_writers_away_until_closed(lab, monkeypatch):
    ctx = lab.ctx("fence", share=False)
    root = ctx.root
    path = lab.transcript(ctx, "fence", "fenced", PAIR)
    doc = {"token": "operator", "pid": 0, "at": 0, "explicit": True}
    Store(root).write(store_mod.FENCE, doc)
    assert fold.fold_session(ctx, "fenced", path) is None   # left for later, not lost
    with pytest.raises(fold.Busy):
        fold.forget_microskills(ctx, [FID])
    # The window's holder may write.
    monkeypatch.setenv("TE_MAINTENANCE_TOKEN", "operator")
    with ctx.store.locked("fold") as got:
        assert got
    monkeypatch.delenv("TE_MAINTENANCE_TOKEN")
    store_mod.end_maintenance([root], "operator", operator=True)
    assert fold.fold_session(ctx, "fenced", path)


def test_command_fence_lapses_when_its_process_is_gone(lab):
    ctx = lab.ctx("stale", share=False)
    Store(ctx.root).write(store_mod.FENCE, {"token": "t", "pid": 2 ** 22 + 12345, "explicit": False})
    with ctx.store.locked("fold") as got:
        assert got


def test_snapshot_refuses_while_another_command_holds_the_window(lab, tmp_path):
    ctx = lab.ctx("held", share=False)
    lab.train(ctx, "h", n=1)
    import os
    Store(ctx.root).write(store_mod.FENCE, {"token": "other", "pid": os.getppid(),
                                            "explicit": False})
    res = history.create_root_snapshot(ctx.root, str(tmp_path / "snap"))
    assert res["state"] == "busy" and res["reason"] == "maintenance_window_held"


# ---- exposure boundary -----------------------------------------------------------------------
def test_working_form_used_before_compaction_delivery_is_not_adoption(lab):
    ctx = lab.ctx("exposure")
    lab.train(ctx, "deliver")
    sid = "compact-after-use"
    path = lab.transcript(ctx, "compact", sid, [OK])
    out = hook.run({"hook_event_name": "SessionStart", "source": "compact", "session_id": sid,
                    "cwd": lab.repo, "transcript_path": path}, ctx.env, host_hint="claude")
    assert out.get("hookSpecificOutput")
    path = lab.transcript(ctx, "compact", sid, [OK, ("pwd", lab.repo, 0)])
    assert fold.fold_session(ctx, sid, path)
    ev = lab.bank(ctx).facts[FID].params["evidence"]
    assert (ev["exposed_sessions"], ev["adopted_sessions"]) == (1, 0)


def test_working_form_used_after_delivery_is_adoption(lab):
    ctx = lab.ctx("exposure2")
    lab.train(ctx, "deliver")
    sid = "fresh-start"
    path = lab.transcript(ctx, "fresh", sid, [("pwd", lab.repo, 0)])
    hook.run({"hook_event_name": "SessionStart", "source": "compact", "session_id": sid,
              "cwd": lab.repo, "transcript_path": path}, ctx.env, host_hint="claude")
    path = lab.transcript(ctx, "fresh", sid, [("pwd", lab.repo, 0), OK])
    assert fold.fold_session(ctx, sid, path)
    ev = lab.bank(ctx).facts[FID].params["evidence"]
    assert (ev["exposed_sessions"], ev["adopted_sessions"]) == (1, 1)


def test_a_hash_backfilled_after_the_snapshot_is_not_queued_as_changed():
    from tokeneconomizer.plugin.history import _post_snapshot_sessions
    snap = {"a": {"session_id": "a", "native_session_id": "n1"},
            "b": {"session_id": "b", "native_session_id": "n2", "content_hash": "h1"}}
    quar = {"a": {"session_id": "a", "native_session_id": "n1", "content_hash": "h0"},
            "b": {"session_id": "b", "native_session_id": "n2", "content_hash": "h2"},
            "c": {"session_id": "c", "native_session_id": "n3", "content_hash": "h3"}}
    got = {r["session_id"]: r["change"] for r in _post_snapshot_sessions(snap, quar)}
    assert got == {"a": "rehashed", "b": "changed", "c": "new"}


def _venv(root, rel=".venv"):
    """A virtualenv at `root/rel` whose interpreter links to this test's Python."""
    from pathlib import Path
    import sys as _sys
    exe = Path(root) / rel / "bin/python"
    exe.parent.mkdir(parents=True, exist_ok=True)
    interp = Path(_sys.executable).resolve()
    exe.symlink_to(interp)
    (exe.parent.parent / "pyvenv.cfg").write_text(f"home = {interp.parent}\n", encoding="utf-8")
    return str(exe)


def test_another_checkouts_virtualenv_is_not_available_here(tmp_path):
    from tests.test_shared_knowledge import _git_repo
    from tokeneconomizer.microskills import envfacts as ef
    here = _git_repo(tmp_path / "here")
    other = _git_repo(tmp_path / "other")
    own = _venv(here, "apps/api/.venv")
    foreign = _venv(other, "apps/api/.venv")
    assert ef.form_available(here, "apps/api/.venv/bin/python -m pytest")
    assert ef.form_available(here, f"{own} -m pytest")
    assert not ef.form_available(here, f"{foreign} -m pytest")
    activate = os.path.join(os.path.dirname(foreign), "activate")
    open(activate, "w").close()
    assert not ef.form_available(here, f"source {activate} && python -m pytest")
    # A system interpreter (no virtualenv around it) stays available everywhere.
    import sys as _sys
    assert ef.form_available(here, f"{os.path.realpath(_sys.executable)} -m pytest")


@pytest.fixture
def non_tmp_dir():
    """A temporary directory outside /tmp/ (beside this file; HOME is redirected into /tmp/ by
    conftest): the safety policy refuses any form or claim naming /tmp/, while the real
    checkouts this case is about live under a home directory."""
    import shutil
    import tempfile
    from pathlib import Path
    base = Path(__file__).resolve().parent
    if any(p in str(base) + "/" for p in ("/tmp/", "/var/tmp/")):
        pytest.skip("this checkout itself lives under /tmp/")
    try:
        d = tempfile.mkdtemp(prefix=".nontmp-", dir=base)
    except OSError:
        pytest.skip("the test directory is not writable")
    try:
        yield Path(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_repair_witnessed_in_another_checkout_is_not_rendered_in_a_fresh_one(non_tmp_dir):
    """Preflight finding: a benchmark copy without a venv was told to run the original
    checkout's interpreter by absolute path, which lacks pytest there."""
    from tests.test_shared_knowledge import _git_repo
    from tokeneconomizer.microskills import envfacts as ef, observe
    origin = _git_repo(non_tmp_dir / "origin")
    fresh = _git_repo(non_tmp_dir / "fresh")
    foreign = _venv(origin, "apps/api/.venv")
    fid = "form_repair:run_interpreter:python3"
    fact = ef.EnvFact(fid, "form_repair", False, {
        "intent": "run_interpreter", "a": "python3",
        "b_counts": {"apps/api/.venv/bin/python": 14, foreign: 4},
        "b_witnesses": {"apps/api/.venv/bin/python": 5, foreign: 1},
        "error_counts": {"module_missing": 10}})
    fact.life.state = "ACTIVE"
    fact.life.fire_num = fact.life.fire_den = 4
    dist = ef.EnvFactsDistiller("test/repo", vocab=observe.GENERIC)
    dist.facts[fid] = fact
    assert "apps/api/.venv/bin/python" in dist.render(repo_root=origin)
    assert dist.render(repo_root=fresh) == ""
    # The same witnessed form is still available where its virtualenv lives.
    assert ef.form_available(origin, foreign)
