"""Contract checks for an indexed conversation whose later SessionEnd is lost."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import pytest

from tokeneconomizer.plugin import fold, hook, hosts
from tokeneconomizer.plugin.context import LiveContext


def write_turn(path, turn):
    previous = f"a{turn - 1}" if turn > 1 else None
    payloads = (
        {"type": "message", "id": f"u{turn}", "parentId": previous,
         "message": {"role": "user", "content": "Check the local test."}},
        {"type": "message", "id": f"a{turn}", "parentId": f"u{turn}",
         "message": {"role": "assistant", "content": "Done.", "model": "flint-local",
                     "usage": {"input": 32, "cacheRead": 8, "output": 5}}},
    )
    with path.open("a", encoding="utf-8") as handle:
        for record in payloads:
            handle.write(json.dumps(record) + "\n")


@pytest.fixture
def folded_session(tmp_path):
    repo = tmp_path / "workspace"
    repo.mkdir()
    path = repo / "session.jsonl"
    sid = "pi-interrupted"
    path.write_text(json.dumps({"type": "session", "version": 3, "id": sid,
                                "cwd": str(repo)}) + "\n")
    env = {"HOME": str(tmp_path / "home"), "TOKENECONOMIZER_HOME": str(tmp_path / "state"),
           "TE_PROFILE": "pi", "TE_FOLD_SYNC": "1", "TE_HISTORY_IMPORT": "off",
           "TE_MICROSKILLS": "envfacts", "TE_LOOPGUARD": "off", "TE_TOOLPRUNE": "off",
           "TE_LOCAL_MODEL": "off", "TE_REPOMAP": "off"}
    base = {"session_id": sid, "cwd": str(repo), "transcript_path": str(path)}
    hook.run(dict(base, hook_event_name="SessionStart", source="startup"), env, "pi")
    write_turn(path, 1)
    hook.run(dict(base, hook_event_name="SessionEnd", reason="shutdown"), env, "pi")
    ctx = LiveContext.build(hosts.Pi(), str(repo), env)
    prior = ctx.store.read("folded.json")[sid]
    assert len(ctx.store.read_lines("ledger.jsonl")) == 1
    return env, ctx, base, path, prior


def next_start(env, base):
    event = dict(base, session_id="new-session", transcript_path="",
                 hook_event_name="SessionStart", source="startup")
    hook.run(event, env, "pi")


def test_lost_resume_end_recovers_once_at_next_start(folded_session):
    env, ctx, base, path, prior = folded_session
    sid = base["session_id"]
    hook.run(dict(base, hook_event_name="SessionStart", source="resume"), env, "pi")
    write_turn(path, 2)
    assert sid not in fold.pending_sessions(ctx, now=time.time())
    quiet_at = time.time() - fold.STALE_S - 1
    os.utime(path, (quiet_at, quiet_at))

    next_start(env, base)
    new = ctx.store.read("folded.json")[sid]
    rows = ctx.store.read_lines("ledger.jsonl")
    assert len(rows) == 1
    assert (rows[0]["prompts"], rows[0]["requests"], rows[0]["input_tokens"]) == (2, 2, 64)
    assert rows[0]["ended"] is None
    assert new["folds"] == 2 and new["content_hash"] != prior["content_hash"]
    next_start(env, base)
    assert ctx.store.read("folded.json")[sid] == new
    assert ctx.store.read_lines("ledger.jsonl") == rows


def test_async_fold_publication_preserves_a_concurrent_resume(folded_session, monkeypatch):
    env, ctx, base, path, _ = folded_session
    async_env = dict(env, TE_FOLD_SYNC="0")
    ctx = LiveContext.build(hosts.Pi(), base["cwd"], async_env)
    sid = base["session_id"]
    session_file = os.path.join("sessions", f"{sid}.json")
    write_turn(path, 2)
    published = Event()
    allow_resume = Event()
    resumed = Event()
    read, write = type(ctx.store).read, type(ctx.store).write

    def observe_publication(store, name, value):
        write(store, name, value)
        if store is ctx.store and name == "folded.json":
            published.set()

    def pause_after_advisory_read(store, name):
        value = read(store, name)
        if store is ctx.store and name == session_file and published.is_set():
            allow_resume.set()
            assert resumed.wait(5)
        return value

    def background_fold():
        try:
            return fold.fold_session(ctx, sid)
        finally:
            allow_resume.set()

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(type(ctx.store), "read", pause_after_advisory_read)
        patch.setattr(type(ctx.store), "write", observe_publication)
        folding = pool.submit(background_fold)
        try:
            assert allow_resume.wait(5) and published.is_set()
            hook.run(dict(base, hook_event_name="SessionStart", source="resume"), async_env, "pi")
        finally:
            resumed.set()
        assert folding.result(timeout=5)["requests"] == 2

    session = ctx.store.read(session_file)
    assert session["source"] == "resume" and "ended" not in session
    write_turn(path, 3)
    quiet_at = time.time() - fold.STALE_S - 1
    os.utime(path, (quiet_at, quiet_at))
    assert fold.fold_session(ctx, sid, pending=True)["requests"] == 3
    assert fold.fold_session(ctx, sid, pending=True) is None


def test_append_after_end_without_new_hook_does_not_trigger_replay(folded_session):
    env, ctx, base, path, prior = folded_session
    with path.open("a") as handle:
        handle.write('{"type":"session_info"}\n')
    quiet_at = time.time() - fold.STALE_S - 1
    os.utime(path, (quiet_at, quiet_at))

    next_start(env, base)
    assert ctx.store.read("folded.json")[base["session_id"]] == prior


def test_rewritten_prefix_is_not_replayed_as_continuation(folded_session):
    env, ctx, base, path, prior = folded_session
    hook.run(dict(base, hook_event_name="SessionStart", source="resume"), env, "pi")
    original = path.read_text()
    path.write_text(original.replace("Check the local test.", "Replaced earlier prompt."))
    write_turn(path, 2)
    quiet_at = time.time() - fold.STALE_S - 1
    os.utime(path, (quiet_at, quiet_at))

    next_start(env, base)
    assert ctx.store.read("folded.json")[base["session_id"]] == prior


def test_ended_resume_deferred_by_lock_recovers_before_quiet_period(folded_session, monkeypatch):
    env, ctx, base, path, prior = folded_session
    sid = base["session_id"]
    hook.run(dict(base, hook_event_name="SessionStart", source="resume"), env, "pi")
    write_turn(path, 2)
    monkeypatch.setattr(fold, "FOLD_LOCK_WAIT_S", 0.02)

    with ctx.store.locked("fold", timeout=0.1) as held:
        assert held
        hook.run(dict(base, hook_event_name="SessionEnd", reason="shutdown"), env, "pi")
        assert ctx.store.read("folded.json")[sid] == prior
    assert sid in fold.pending_sessions(ctx, now=time.time())
    next_start(env, base)
    record, = ctx.store.read_lines("ledger.jsonl")
    assert record["requests"] == 2 and record["ended"] > prior["at"]
    assert ctx.store.read("folded.json")[sid]["folds"] == 2


def test_recovery_understands_legacy_resume_with_prior_end(folded_session):
    env, ctx, base, path, prior = folded_session
    sid = base["session_id"]
    session_file = f"sessions/{sid}.json"
    legacy = ctx.store.read(session_file)
    assert legacy["ended"] < prior["at"]
    legacy.update(source="resume", updated=time.time())
    ctx.store.write(session_file, legacy)
    write_turn(path, 2)
    quiet_at = time.time() - fold.STALE_S - 1
    os.utime(path, (quiet_at, quiet_at))

    next_start(env, base)
    record, = ctx.store.read_lines("ledger.jsonl")
    assert record["requests"] == 2 and record["ended"] is None


def test_recovery_rechecks_transcript_after_pending_selection(folded_session, monkeypatch):
    env, ctx, base, path, prior = folded_session
    sid = base["session_id"]
    hook.run(dict(base, hook_event_name="SessionStart", source="resume"), env, "pi")
    write_turn(path, 2)
    quiet_at = time.time() - fold.STALE_S - 1
    os.utime(path, (quiet_at, quiet_at))
    original = fold.fold_session

    def replace_before_lock(context, session_id, *args, **kwargs):
        assert session_id == sid
        path.write_text(path.read_text().replace("Check the local test.", "Rewritten prompt."))
        os.utime(path, (quiet_at, quiet_at))
        return original(context, session_id, *args, **kwargs)

    monkeypatch.setattr(fold, "fold_session", replace_before_lock)
    next_start(env, base)
    assert ctx.store.read("folded.json")[sid] == prior
    row, = ctx.store.read_lines("ledger.jsonl")
    assert row["requests"] == 1


def test_repeated_interruptions_after_interrupted_index_write(folded_session, monkeypatch):
    env, ctx, base, path, prior = folded_session
    sid = base["session_id"]
    start = dict(base, hook_event_name="SessionStart", source="resume")
    original_write = type(ctx.store).write

    def interrupt_index(store, name, value):
        if name == "folded.json":
            raise OSError("simulated interruption after ledger replacement")
        return original_write(store, name, value)

    for turn in (2, 3, 4):
        hook.run(start, env, "pi")
        write_turn(path, turn)
        quiet_at = time.time() - fold.STALE_S - 1
        os.utime(path, (quiet_at, quiet_at))
        if turn == 2:
            with monkeypatch.context() as patch:
                patch.setattr(type(ctx.store), "write", interrupt_index)
                with pytest.raises(OSError, match="simulated interruption"):
                    fold.fold_session(ctx, sid, pending=True)
            assert ctx.store.read("folded.json")[sid] == prior
            row, = ctx.store.read_lines("ledger.jsonl")
            assert row["requests"] == 2

        next_start(env, base)
        entry = ctx.store.read("folded.json")[sid]
        rows = ctx.store.read_lines("ledger.jsonl")
        row, = rows
        assert (row["requests"], row["input_tokens"], row["cache_read_input_tokens"],
                row["output_tokens"], row["prompts"]) == (turn, 32 * turn, 8 * turn, 5 * turn, turn)
        assert entry["folds"] == turn and entry["native_session_id"] == sid
        assert entry["first_at"] == prior["at"]
        next_start(env, base)
        assert ctx.store.read("folded.json")[sid] == entry
        assert ctx.store.read_lines("ledger.jsonl") == rows
