"""Multi-process concurrency, locking, atomic writes, and crash-recovery tests."""
import json
import os
import subprocess
import sys
import time

from tokeneconomizer.plugin import fold, hosts
from tokeneconomizer.plugin.context import LiveContext
from tokeneconomizer.plugin.store import Store

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_concurrent_processes_store_append_and_locked_counter(tmp_path):
    """Real competing OS processes appending 8 KiB JSONL lines and updating locked JSON state."""
    base = str(tmp_path / "store")
    n_procs = 6
    n_iters = 20
    worker = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from tokeneconomizer.plugin.store import Store; "
        "st = Store(sys.argv[2]); pid = int(sys.argv[3]); n = int(sys.argv[4]); "
        "pad = 'x' * 8192\n"
        "for i in range(n):\n"
        "    st.append('log.jsonl', {'pid': pid, 'i': i, 'pad': pad})\n"
        "    with st.locked('ctr', timeout=15.0) as got:\n"
        "        assert got\n"
        "        d = st.read('counter.json') or {'count': 0}\n"
        "        d['count'] += 1\n"
        "        st.write('counter.json', d)\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", worker, REPO, base, str(p), str(n_iters)])
             for p in range(n_procs)]
    for p in procs:
        assert p.wait(timeout=30) == 0

    st = Store(base)
    lines = open(st.path("log.jsonl"), encoding="utf-8").read().splitlines()
    assert len(lines) == n_procs * n_iters
    for line in lines:
        rec = json.loads(line)
        assert len(rec["pad"]) == 8192
    assert st.read("counter.json")["count"] == n_procs * n_iters


def test_concurrent_fold_and_shared_updates_across_processes(tmp_path):
    """4 competing processes folding distinct sessions on the same repo into shared knowledge."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    shared_dir = str(tmp_path / "shared")
    te_home = str(tmp_path / "te")

    traces = []
    for i in range(4):
        tr = tmp_path / f"tr_{i}.jsonl"
        with open(tr, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"type": "user", "cwd": str(repo), "sessionId": f"s-{i}",
                                 "message": {"role": "user", "content": [{"type": "text", "text": "t"}]}}) + "\n")
            fh.write(json.dumps({"type": "assistant", "cwd": str(repo), "sessionId": f"s-{i}",
                                 "message": {"id": f"m{i}a", "model": "claude-sonnet-4-5",
                                             "role": "assistant",
                                             "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                                                          "input": {"command": "pytest"}}]}}) + "\n")
            fh.write(json.dumps({"type": "user", "cwd": str(repo), "sessionId": f"s-{i}",
                                 "message": {"role": "user",
                                             "content": [{"type": "tool_result", "tool_use_id": "t1",
                                                          "content": "ModuleNotFoundError: No module named 'pytest'",
                                                          "is_error": True}]}}) + "\n")
            fh.write(json.dumps({"type": "assistant", "cwd": str(repo), "sessionId": f"s-{i}",
                                 "message": {"id": f"m{i}b", "model": "claude-sonnet-4-5",
                                             "role": "assistant",
                                             "content": [{"type": "tool_use", "id": "t2", "name": "Bash",
                                                          "input": {"command": ".venv/bin/pytest"}}]}}) + "\n")
            fh.write(json.dumps({"type": "user", "cwd": str(repo), "sessionId": f"s-{i}",
                                 "message": {"role": "user",
                                             "content": [{"type": "tool_result", "tool_use_id": "t2",
                                                          "content": "1 passed",
                                                          "is_error": False}]}}) + "\n")
        traces.append(str(tr))

    worker = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from tokeneconomizer.plugin import fold, hosts; "
        "from tokeneconomizer.plugin.context import LiveContext; "
        "env = {'TOKENECONOMIZER_HOME': sys.argv[2], 'TE_MICROSKILLS': 'envfacts', "
        "       'TE_SHARED_KNOWLEDGE_DIR': sys.argv[3]}; "
        "ctx = LiveContext.build(hosts.ClaudeCode(), sys.argv[4], env=env); "
        "fold.fold_session(ctx, sys.argv[5], sys.argv[6])\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", worker, REPO, te_home, shared_dir,
                               str(repo), f"s-{i}", traces[i]])
             for i in range(4)]
    for p in procs:
        assert p.wait(timeout=30) == 0

    ctx = LiveContext.build(hosts.ClaudeCode(), str(repo), env={
        "TOKENECONOMIZER_HOME": te_home, "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": shared_dir})
    assert len(ctx.store.read("folded.json")) == 4
    from tokeneconomizer.plugin import shared
    facts = shared.list_facts(ctx)
    assert len(facts) == 1 and facts[0]["state"] == "VALIDATED"
    assert facts[0]["evidence"]["confirm_count"] >= 3


def test_stale_temp_cleanup_removes_dead_pid_temps_only(tmp_path):
    st = Store(str(tmp_path / "st"))
    st.ensure()
    dead = st.path("state.json.99999999.1.tmp")
    live = st.path(f"state.json.{os.getpid()}.1.tmp")
    fresh_dead = st.path("state.json.99999998.1.tmp")
    for p in (dead, live, fresh_dead):
        open(p, "w").write("{}")
    old = time.time() - 7200
    os.utime(dead, (old, old))
    os.utime(live, (old, old))
    assert st.cleanup_stale_temps(max_age_s=3600) == 1
    assert not os.path.exists(dead)
    assert os.path.exists(live)
    assert os.path.exists(fresh_dead)


def test_te_q_06_mechanisms_lock_contention_aborts_cleanly_and_recovers(tmp_path):
    """TE-Q-06: competing process holding .mechanisms.lock prevents unlocked apply_pending & fold_locked."""
    from tokeneconomizer.plugin import fold, hosts
    from tokeneconomizer.plugin.context import LiveContext

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    te_home = tmp_path / "te"
    env = {"HOME": str(tmp_path / "home"), "TOKENECONOMIZER_HOME": str(te_home),
           "TE_MICROSKILLS": "envfacts", "TE_TOOLPRUNE": "auto"}
    ctx = LiveContext.build(hosts.ClaudeCode(), str(repo), env=env, session_id="s-lock")
    ctx.store.write("untool.json", {"auto_pending": {"root": str(repo), "items": ["WebFetch"], "since": 1.0}})

    tr = tmp_path / "s-lock.jsonl"
    tr.write_text(
        json.dumps({"type": "user", "cwd": str(repo), "sessionId": "s-lock",
                    "message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}) + "\n"
        + json.dumps({"type": "assistant", "cwd": str(repo), "sessionId": "s-lock",
                      "message": {"id": "m1", "model": "claude-sonnet-4-5", "role": "assistant",
                                  "usage": {"input_tokens": 10, "output_tokens": 5},
                                  "content": [{"type": "text", "text": "ok"}]}}) + "\n",
        encoding="utf-8",
    )

    lock_path = ctx.store.path(".mechanisms.lock")
    holder_code = (
        "import fcntl, sys, time; "
        "fh = open(sys.argv[1], 'a+', encoding='utf-8'); "
        "fcntl.flock(fh.fileno(), fcntl.LOCK_EX); "
        "print('LOCKED', flush=True); "
        "time.sleep(float(sys.argv[2]))"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, lock_path, "3.0"],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "LOCKED"
        orig_locked = ctx.store.locked
        ctx.store.locked = lambda name="state", timeout=10.0: orig_locked(name, timeout=0.05)
        # apply_pending must return a positive retry delay and NOT clear auto_pending
        wait = fold.apply_pending(ctx)
        assert wait is not None and wait > 0
        assert "auto_pending" in (ctx.store.read("untool.json") or {})
        # fold_locked must return None and leave session unfolded and ledger clean
        assert fold.fold_locked(ctx, "s-lock", str(tr)) is None
        assert "s-lock" not in (ctx.store.read("folded.json") or {})
        assert ctx.store.read_lines("ledger.jsonl") == []
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        ctx.store.locked = orig_locked

    # Once lock is released, recovery folds cleanly once.
    rec = fold.fold_locked(ctx, "s-lock", str(tr))
    assert rec is not None
    assert "s-lock" in (ctx.store.read("folded.json") or {})
    assert len(ctx.store.read_lines("ledger.jsonl")) == 1


def test_te_q_06_missing_pid_history_recovers_after_grace_period(tmp_path):
    """TE-Q-06: running history.json without pid blocks only for NO_PID_STALE_S (30s), not 900s."""
    from tokeneconomizer.plugin import fold, history, hosts
    from tokeneconomizer.plugin.context import LiveContext

    repo = tmp_path / "repo_nopid"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    ctx = LiveContext.build(hosts.ClaudeCode(), str(repo),
                            env={"HOME": str(tmp_path / "h"), "TOKENECONOMIZER_HOME": str(tmp_path / "te")})
    now = time.time()
    ctx.store.write("history.json", {"state": "running", "heartbeat": now - 5})
    assert fold.import_blocks(ctx, now=now) is True
    ctx.store.write("history.json", {"state": "running", "heartbeat": now - 60})
    assert history._stale(ctx.store.read("history.json"), now) is True
    assert fold.import_blocks(ctx, now=now) is False
