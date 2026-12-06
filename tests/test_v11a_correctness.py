"""Regression tests for TokenEconomizer V1.1a correctness fixes (Items 1-4)."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.test_shared_knowledge import _agy_log, _claude_log, _git_repo
from tokeneconomizer.microskills import envfacts, observe, safety
from tokeneconomizer.plugin import fold, history, hook, hosts, shared
from tokeneconomizer.plugin.context import LiveContext

VENV_PY = "apps/api/.venv/bin/python"


def _make_venv_python(repo_root, rel_path=VENV_PY):
    exe = Path(repo_root) / rel_path
    exe.parent.mkdir(parents=True, exist_ok=True)
    interp = Path(sys.executable).resolve()
    if exe.exists() or exe.is_symlink():
        exe.unlink()
    exe.symlink_to(interp)
    (exe.parent.parent / "pyvenv.cfg").write_text(f"home = {interp.parent}\n", encoding="utf-8")
    return exe


def _make_exec_script(repo_root, rel_path):
    p = Path(repo_root) / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    p.chmod(0o755)
    return p


# --------------------------------------------------------------------------------------
# Item 1: Shared safety & contradiction semantics
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("host", [
    "localhost", "localhost.", "LOCALHOST:3000", "api.localhost", "api.localhost:8080",
    "ip6-localhost", "ip6-loopback", "127.0.0.1", "127.0.0.1:8000", "127.0.1.1:5173",
    "0.0.0.0", "0.0.0.0:3000", "::1", "[::1]", "[::1]:8000", "::", "[::]",
    "0:0:0:0:0:0:0:1", "[0:0:0:0:0:0:0:1]:8000", "::ffff:127.0.0.1",
    "[::ffff:127.0.0.1]:8000", "::ffff:0.0.0.0",
])
def test_loopback_boundary_hosts_rejected_across_representations(host):
    assert safety.is_loopback_host(host)
    assert observe.is_loopback_host(host)
    ok, why = safety.validate_fact_policy(
        "boundary", {"hosts": {host: 3}},
        f"Outbound connections to {host} are refused here; nothing can be fetched from them.",
        for_shared=True,
    )
    assert not ok, f"expected rejection for {host!r}"
    assert "loopback" in why or "invalid" in why


@pytest.mark.parametrize("host", [
    "api.example.org", "registry.npmjs.org:443", "10.0.0.5:8080",
    "192.0.2.10", "[2001:db8::1]:443",
])
def test_non_loopback_boundary_hosts_allowed(host):
    assert not safety.is_loopback_host(host)
    ok, why = safety.validate_fact_policy(
        "boundary", {"hosts": {host: 3}},
        f"Outbound connections to {host} are refused here; nothing can be fetched from them.",
        for_shared=True,
    )
    assert ok, why


def test_persisted_invalid_loopback_boundary_never_injected_local_or_shared(tmp_path):
    repo = _git_repo(tmp_path, "loopback-repo")
    shared_dir = str(tmp_path / "shared")
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": shared_dir,
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)

    # Persist an invalid loopback boundary fact in local state (simulating legacy pre-V1.1a bank).
    dist = envfacts.EnvFactsDistiller(ctx.repo.label, vocab=observe.GENERIC, retrieval="conservative")
    bf = envfacts.EnvFact("boundary:fetch_remote", "boundary", True,
                          {"hosts": {"127.0.0.1:8000": 4, "localhost:3000": 2}})
    bf.life.state = "ACTIVE"
    bf.life.fire_num = bf.life.fire_den = 6
    bf.life.confirms = [(i, []) for i in range(6)]
    dist.facts[bf.id] = bf
    dist.save(ctx.mech_dir)
    assert dist.render(repo_root=repo) == ""

    # Persist an invalid loopback boundary fact directly into shared_facts.json as VALIDATED,
    # alongside a manually REJECTED fact that must stay REJECTED.
    sstore = shared.shared_store_for(ctx)
    sstore.write("shared_facts.json", {
        "schema_version": shared.SCHEMA_VERSION,
        "repo_key": ctx.repo.key,
        "repo_label": ctx.repo.label,
        "remote": ctx.repo.remote,
        "seq": 5,
        "facts": {
            "boundary:fetch_remote": {
                "id": "boundary:fetch_remote",
                "family": "boundary",
                "claim": "Outbound connections to 127.0.0.1:8000 are refused here; nothing can be fetched from them.",
                "params": {"hosts": {"127.0.0.1:8000": 4}},
                "high": True,
                "state": "VALIDATED",
                "scope": {"os": shared.current_os(), "repo_key": ctx.repo.key, "remote": ctx.repo.remote,
                          "branch": "", "requires_path": ""},
                "confirm_events": [{"key": f"c:{i}", "seq": i} for i in range(1, 5)],
                "contradict_events": [],
                "contra_streak": 0,
                "last_seq": 4,
            },
            "boundary:rejected_manual": {
                "id": "boundary:rejected_manual",
                "family": "boundary",
                "claim": "Outbound connections to api.example.org are refused here.",
                "params": {"hosts": {"api.example.org": 4}},
                "high": True,
                "state": "REJECTED",
                "scope": {"os": shared.current_os(), "repo_key": ctx.repo.key, "remote": ctx.repo.remote,
                          "branch": "", "requires_path": ""},
                "confirm_events": [],
                "contradict_events": [],
                "contra_streak": 0,
                "last_seq": 5,
            },
        },
    })
    assert shared.select_for_injection(ctx) == ("", [])
    out = hook.run({"hook_event_name": "SessionStart", "session_id": "s-1",
                    "cwd": repo, "source": "startup"}, env, "claude")
    assert "127.0.0.1" not in json.dumps(out)

    # Revalidation transitions the persisted loopback fact to INVALIDATED and preserves REJECTED.
    reval = shared.revalidate_stored_facts(ctx)
    assert reval["invalidated"] == 1
    by_id = {f["id"]: f for f in shared.list_facts(ctx)}
    assert by_id["boundary:fetch_remote"]["state"] == "INVALIDATED"
    assert by_id["boundary:rejected_manual"]["state"] == "REJECTED"


def test_shared_bare_one_liner_does_not_contradict_interpreter_repair(tmp_path):
    repo = _git_repo(tmp_path, "py-interp")
    _make_venv_python(repo)
    shared_dir = str(tmp_path / "shared")
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": shared_dir,
        "TE_LOOPGUARD": "off",
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    repair_cmds = [
        ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
        (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
    ]
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"rep-{i}.jsonl"), f"rep-{i}", repo, repair_cmds)
        fold.fold_session(ctx, f"rep-{i}", tr)

    facts = shared.list_facts(ctx)
    assert len(facts) == 1 and facts[0]["state"] == "VALIDATED"

    # Unrelated bare python3 one-liners must NOT contradict the fastapi/venv repair.
    for i in range(5):
        tr = _claude_log(str(tmp_path / f"oneliner-{i}.jsonl"), f"oneliner-{i}", repo, [
            ("python3 -c 'print(1 + 1)'", "2", 0),
            ("python3 -c 'import json; print(json.dumps({}))'", "{}", 0),
        ])
        fold.fold_session(ctx, f"oneliner-{i}", tr)

    facts_after = shared.list_facts(ctx)
    assert facts_after[0]["state"] == "VALIDATED"
    assert facts_after[0]["contradict_events"] == []
    assert VENV_PY in shared.select_for_injection(ctx)[0]


def test_shared_genuine_contradictions_invalidate_interpreter_repair(tmp_path):
    # Case A: bare python3 imports the previously missing module -> genuine contradiction.
    repo_a = _git_repo(tmp_path, "contra-mod", remote="git@github.com:org/contra-mod.git")
    _make_venv_python(repo_a)
    env_a = {"TOKENECONOMIZER_HOME": str(tmp_path / "te_a"), "TE_MICROSKILLS": "envfacts",
             "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "sh_a"), "TE_LOOPGUARD": "off"}
    ctx_a = LiveContext.build(hosts.ClaudeCode(), repo_a, env=env_a)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"a-{i}.jsonl"), f"a-{i}", repo_a, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx_a, f"a-{i}", tr)
    assert shared.list_facts(ctx_a)[0]["state"] == "VALIDATED"
    for i in range(2):
        tr = _claude_log(str(tmp_path / f"ac-{i}.jsonl"), f"ac-{i}", repo_a, [
            ("python3 -c 'import fastapi'", "ok", 0),
        ])
        fold.fold_session(ctx_a, f"ac-{i}", tr)
    assert shared.list_facts(ctx_a)[0]["state"] == "INVALIDATED"

    # Case B: bare python3 runs the previously missing module via `-m` -> genuine contradiction,
    # whereas unrelated `python3 -m unittest` / `python3 -m pytest` do NOT contradict `fastapi`.
    repo_b = _git_repo(tmp_path, "contra-test", remote="git@github.com:org/contra-test.git")
    _make_venv_python(repo_b)
    env_b = {"TOKENECONOMIZER_HOME": str(tmp_path / "te_b"), "TE_MICROSKILLS": "envfacts",
             "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "sh_b"), "TE_LOOPGUARD": "off"}
    ctx_b = LiveContext.build(hosts.ClaudeCode(), repo_b, env=env_b)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"b-{i}.jsonl"), f"b-{i}", repo_b, [
            ("python3 -m pytest -q", "ModuleNotFoundError: No module named 'pytest'", 1),
            (f"{VENV_PY} -m pytest -q", "1 passed", 0),
        ])
        fold.fold_session(ctx_b, f"b-{i}", tr)
    assert shared.list_facts(ctx_b)[0]["state"] == "VALIDATED"
    # Unrelated `python3 -m unittest` must NOT contradict missing `pytest`.
    for i in range(2):
        tr = _claude_log(str(tmp_path / f"bu-{i}.jsonl"), f"bu-{i}", repo_b, [
            ("python3 -m unittest", "Ran 1 test in 0.001s\nOK", 0),
        ])
        fold.fold_session(ctx_b, f"bu-{i}", tr)
    assert shared.list_facts(ctx_b)[0]["state"] == "VALIDATED"
    # Running bare `python3 -m pytest -q` cleanly DOES contradict missing `pytest`.
    for i in range(2):
        tr = _claude_log(str(tmp_path / f"bc-{i}.jsonl"), f"bc-{i}", repo_b, [
            ("python3 -m pytest -q", "1 passed", 0),
        ])
        fold.fold_session(ctx_b, f"bc-{i}", tr)
    assert shared.list_facts(ctx_b)[0]["state"] == "INVALIDATED"

    # Case C: command_missing (python: command not found) -> bare python running cleanly contradicts.
    repo_c = _git_repo(tmp_path, "contra-cmd", remote="git@github.com:org/contra-cmd.git")
    _make_venv_python(repo_c)
    env_c = {"TOKENECONOMIZER_HOME": str(tmp_path / "te_c"), "TE_MICROSKILLS": "envfacts",
             "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "sh_c"), "TE_LOOPGUARD": "off"}
    ctx_c = LiveContext.build(hosts.ClaudeCode(), repo_c, env=env_c)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"c-{i}.jsonl"), f"c-{i}", repo_c, [
            ("python -c 'print(1)'", "bash: python: command not found", 127),
            (f"{VENV_PY} -c 'print(1)'", "1", 0),
        ])
        fold.fold_session(ctx_c, f"c-{i}", tr)
    assert shared.list_facts(ctx_c)[0]["state"] == "VALIDATED"
    for i in range(2):
        tr = _claude_log(str(tmp_path / f"cc-{i}.jsonl"), f"cc-{i}", repo_c, [
            ("python -c 'print(1)'", "1", 0),
        ])
        fold.fold_session(ctx_c, f"cc-{i}", tr)
    assert shared.list_facts(ctx_c)[0]["state"] == "INVALIDATED"


# --------------------------------------------------------------------------------------
# Item 2: FIRE_GATE hysteresis & historical import semantics
# --------------------------------------------------------------------------------------
def test_hysteresis_30_session_repro_imported_equals_incremental(tmp_path):
    """Exact Phase B 30-session hysteresis repro: 10 fail+repair + 20 clean working-form runs."""
    repo = _git_repo(tmp_path, "hyst-repo")
    _make_venv_python(repo)
    fail_cmds = [
        ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
        (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
    ]
    clean_cmds = [(f"{VENV_PY} -c 'import fastapi'", "ok", 0)]
    paths = [
        _claude_log(str(tmp_path / f"s-{i:02}.jsonl"), f"s-{i:02}", repo,
                    fail_cmds if i < 10 else clean_cmds)
        for i in range(30)
    ]

    # Mode 1: historical import (never calls render(); injected is always empty).
    d_imp = envfacts.EnvFactsDistiller("hyst", vocab=observe.GENERIC, retrieval="conservative")
    for i, p in enumerate(paths):
        d_imp.update(p, iid=f"s-{i:02}")

    # Mode 2: incremental live (delivers rendered facts via seed_injected before each session).
    d_live = envfacts.EnvFactsDistiller("hyst", vocab=observe.GENERIC, retrieval="conservative")
    for i, p in enumerate(paths):
        d_live.render(repo_root=repo)
        d_live.seed_injected(d_live.injected_ids(), rendered_forms=d_live.rendered_forms())
        d_live.update(p, iid=f"s-{i:02}")

    # Mode 3: preview-only render() must NEVER increment exposed_sessions or adopted_sessions.
    d_prev = envfacts.EnvFactsDistiller("hyst", vocab=observe.GENERIC, retrieval="conservative")
    for i, p in enumerate(paths):
        d_prev.render(repo_root=repo)
        d_prev.update(p, iid=f"s-{i:02}")

    fid = "form_repair:run_interpreter:python3"
    f_imp, f_live, f_prev = d_imp.facts[fid], d_live.facts[fid], d_prev.facts[fid]
    assert f_imp.state == "ACTIVE" and f_live.state == "ACTIVE" and f_prev.state == "ACTIVE"
    assert f_imp.injectable() and f_live.injectable() and f_prev.injectable()
    assert (f_imp.life.fire_num, f_imp.life.fire_den) == (30, 30)
    assert (f_live.life.fire_num, f_live.life.fire_den) == (30, 30)
    assert d_imp.render(repo_root=repo) == d_live.render(repo_root=repo)
    assert VENV_PY in d_imp.render(repo_root=repo)

    # Exposure & adoption telemetry are tracked only on actual delivery, never preview render().
    ev_imp = f_imp.params["evidence"]
    ev_live = f_live.params["evidence"]
    ev_prev = f_prev.params["evidence"]
    assert ev_imp["exposed_sessions"] == 0 and ev_imp["adopted_sessions"] == 0
    assert ev_prev["exposed_sessions"] == 0 and ev_prev["adopted_sessions"] == 0
    assert ev_live["exposed_sessions"] > 0 and ev_live["adopted_sessions"] == 20
    assert ev_imp["witness_sessions"] == 10 and ev_imp["working_form_sessions"] == 20


def test_order_independence_for_independent_sessions(tmp_path):
    repo = _git_repo(tmp_path, "order-repo")
    _make_venv_python(repo)
    fail_cmds = [
        ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
        (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
    ]
    clean_cmds = [(f"{VENV_PY} -c 'import fastapi'", "ok", 0)]
    fails = [_claude_log(str(tmp_path / f"f-{i}.jsonl"), f"f-{i}", repo, fail_cmds) for i in range(10)]
    cleans = [_claude_log(str(tmp_path / f"c-{i}.jsonl"), f"c-{i}", repo, clean_cmds) for i in range(20)]

    orderings = [
        fails + cleans,
        cleans + fails,
        fails[:5] + cleans + fails[5:],
        [p for pair in zip(fails, cleans[:10]) for p in pair] + cleans[10:],
    ]
    for idx, seq in enumerate(orderings):
        d = envfacts.EnvFactsDistiller(f"ord-{idx}", vocab=observe.GENERIC, retrieval="conservative")
        for j, p in enumerate(seq):
            d.update(p, iid=f"ord-{idx}-{j}")
        f = d.facts["form_repair:run_interpreter:python3"]
        assert f.state == "ACTIVE" and f.injectable(), f"ordering {idx} failed"
        assert VENV_PY in d.render(repo_root=repo)


def test_contradictions_preserve_recency_order_dependence(tmp_path):
    repo = _git_repo(tmp_path, "contra-order")
    _make_venv_python(repo)
    fail_cmds = [
        ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
        (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
    ]
    contra_cmds = [("python3 -c 'import fastapi'", "ok", 0)]

    # Recent contradictions after confirms -> RETIRED.
    d1 = envfacts.EnvFactsDistiller("c1", vocab=observe.GENERIC, retrieval="conservative")
    for i in range(6):
        d1.update(_claude_log(str(tmp_path / f"c1f-{i}.jsonl"), f"c1f-{i}", repo, fail_cmds))
    for i in range(3):
        d1.update(_claude_log(str(tmp_path / f"c1x-{i}.jsonl"), f"c1x-{i}", repo, contra_cmds))
    assert d1.facts["form_repair:run_interpreter:python3"].state == "RETIRED"
    assert d1.render(repo_root=repo) == ""

    # Single old contradiction interleaved early, followed by many confirms -> stays ACTIVE.
    d2 = envfacts.EnvFactsDistiller("c2", vocab=observe.GENERIC, retrieval="conservative")
    for i in range(3):
        d2.update(_claude_log(str(tmp_path / f"c2f-{i}.jsonl"), f"c2f-{i}", repo, fail_cmds))
    d2.update(_claude_log(str(tmp_path / "c2x-0.jsonl"), "c2x-0", repo, contra_cmds))
    for i in range(3, 10):
        d2.update(_claude_log(str(tmp_path / f"c2f-{i}.jsonl"), f"c2f-{i}", repo, fail_cmds))
    assert d2.facts["form_repair:run_interpreter:python3"].state == "ACTIVE"
    assert d2.facts["form_repair:run_interpreter:python3"].injectable()


def test_low_frequency_niche_tool_and_single_glitch_suppressed(tmp_path):
    repo = _git_repo(tmp_path, "niche-repo")
    _make_exec_script(repo, ".venv/bin/ruff")
    _make_venv_python(repo)

    # 4 ruff fail+repair + 26 make build -> 4/30 (13.3%) < 40% -> suppressed at SessionStart.
    d_niche = envfacts.EnvFactsDistiller("niche", vocab=observe.GENERIC, retrieval="conservative")
    for i in range(4):
        d_niche.update(_claude_log(str(tmp_path / f"rf-{i}.jsonl"), f"rf-{i}", repo, [
            ("ruff check .", "bash: ruff: command not found", 127),
            ("uv run ruff check .", "All checks passed!", 0),
        ]))
    for i in range(26):
        d_niche.update(_claude_log(str(tmp_path / f"mb-{i}.jsonl"), f"mb-{i}", repo, [
            ("make build", "build ok", 0),
        ]))
    rf = d_niche.facts["form_repair:run_build:ruff"]
    assert rf.state == "ACTIVE"
    assert (rf.life.fire_num, rf.life.fire_den) == (4, 30)
    assert not rf.injectable()
    assert d_niche.render(repo_root=repo) == ""

    # Single transient failure + 10 clean working-form runs -> witness_sessions == 1 < 2 -> suppressed.
    d_glitch = envfacts.EnvFactsDistiller("glitch", vocab=observe.GENERIC, retrieval="conservative")
    d_glitch.update(_claude_log(str(tmp_path / "g-0.jsonl"), "g-0", repo, [
        ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
        (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
    ]))
    for i in range(1, 11):
        d_glitch.update(_claude_log(str(tmp_path / f"g-{i}.jsonl"), f"g-{i}", repo, [
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ]))
    gf = d_glitch.facts["form_repair:run_interpreter:python3"]
    assert gf.params["evidence"]["witness_sessions"] == 1
    assert not gf.injectable()
    assert d_glitch.render(repo_root=repo) == ""


def test_irrelevant_sessions_and_exposure_without_adoption_do_not_distort(tmp_path):
    repo = _git_repo(tmp_path, "irrel-repo")
    _make_venv_python(repo)
    d = envfacts.EnvFactsDistiller("irrel", vocab=observe.GENERIC, retrieval="conservative")
    for i in range(4):
        d.update(_claude_log(str(tmp_path / f"p-{i}.jsonl"), f"p-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ]))
    fid = "form_repair:run_interpreter:python3"
    # 15 irrelevant sessions (git/echo only) must NOT count as negative evidence.
    for i in range(15):
        d.seed_injected([fid])
        d.update(_claude_log(str(tmp_path / f"git-{i}.jsonl"), f"git-{i}", repo, [
            ("git status", "On branch main", 0),
        ]))
    f = d.facts[fid]
    assert (f.life.fire_num, f.life.fire_den) == (4, 4)
    assert f.injectable()
    assert f.params["evidence"]["exposed_sessions"] == 15
    assert f.params["evidence"]["adopted_sessions"] == 0


def test_legacy_schema1_bank_not_blindly_reinterpreted(tmp_path):
    repo = _git_repo(tmp_path, "legacy-s1")
    _make_venv_python(repo)
    d = envfacts.EnvFactsDistiller("legacy", vocab=observe.GENERIC, retrieval="conservative")
    f = envfacts.EnvFact("form_repair:run_interpreter:python3", "form_repair", False, {
        "intent": "run_interpreter", "a": "python3",
        "b_counts": {VENV_PY: 10}, "error_counts": {"module_missing": 10},
    })
    f.life.state = "ACTIVE"
    f.life.fire_num = 10
    f.life.fire_den = 30
    f.life.confirms = [(i, []) for i in range(10)]
    d.facts[f.id] = f
    d.evidence_schema = 1
    d.save(str(tmp_path))

    loaded = envfacts.EnvFactsDistiller.load("legacy", str(tmp_path), vocab=observe.GENERIC,
                                             retrieval="conservative")
    assert loaded.evidence_schema == 1
    lf = loaded.facts[f.id]
    assert "evidence" not in lf.params
    assert not lf.injectable()
    assert loaded.render(repo_root=repo) == ""


# --------------------------------------------------------------------------------------
# Item 3: Remove unwitnessed executable fallbacks in _renderable_repair()
# --------------------------------------------------------------------------------------
def test_unwitnessed_system_interpreter_never_becomes_fallback(tmp_path):
    repo = _git_repo(tmp_path, "fallback-repo")
    exe = _make_venv_python(repo)
    sys_py = sys.executable

    d = envfacts.EnvFactsDistiller("fb", vocab=observe.GENERIC, retrieval="conservative")
    for i in range(4):
        d.update(_claude_log(str(tmp_path / f"fb-{i}.jsonl"), f"fb-{i}", repo, [
            ("python3 -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
            (f"{VENV_PY} -c 'import fastapi'", "ok", 0),
        ]))
    # Unrelated sessions invoke system python cleanly; must NOT enter b_witnesses or b_counts.
    for i in range(3):
        d.update(_claude_log(str(tmp_path / f"sys-{i}.jsonl"), f"sys-{i}", repo, [
            (f"{sys_py} -c 'print(1)'", "1", 0),
        ]))
    fid = "form_repair:run_interpreter:python3"
    f = d.facts[fid]
    assert VENV_PY in f.params["b_witnesses"]
    assert sys_py not in f.params["b_witnesses"]
    assert sys_py not in f.params["b_counts"]
    assert VENV_PY in d.render(repo_root=repo)

    # Delete the witnessed venv -> must abstain rather than falling back to system python.
    exe.unlink()
    assert d.render(repo_root=repo) == ""


def test_legacy_bank_with_unwitnessed_secondary_abstains_when_primary_deleted(tmp_path):
    repo = _git_repo(tmp_path, "legacy-fb")
    exe = _make_venv_python(repo)
    sys_py = sys.executable
    d = envfacts.EnvFactsDistiller("lfb", vocab=observe.GENERIC, retrieval="conservative")
    f = envfacts.EnvFact("form_repair:run_interpreter:python3", "form_repair", False, {
        "intent": "run_interpreter", "a": "python3",
        "b_counts": {VENV_PY: 10, sys_py: 3},
        "error_counts": {"module_missing": 10},
    })
    f.life.state = "ACTIVE"
    f.life.fire_num = f.life.fire_den = 10
    f.life.confirms = [(i, []) for i in range(10)]
    d.facts[f.id] = f
    assert VENV_PY in d.render(repo_root=repo)

    # Once primary is removed, legacy fact lacking b_witnesses MUST abstain.
    exe.unlink()
    assert d.render(repo_root=repo) == ""


def test_two_independently_witnessed_forms_allow_applicable_fallback(tmp_path):
    repo = _git_repo(tmp_path, "two-witness")
    alt = _make_exec_script(repo, "tools/bin/pytest")
    d = envfacts.EnvFactsDistiller("tw", vocab=observe.GENERIC, retrieval="conservative")
    for i in range(3):
        d.update(_claude_log(str(tmp_path / f"w1-{i}.jsonl"), f"w1-{i}", repo, [
            ("pytest -q", "bash: pytest: command not found", 127),
            (".venv/bin/pytest -q", "1 passed", 0),
        ]))
    for i in range(2):
        d.update(_claude_log(str(tmp_path / f"w2-{i}.jsonl"), f"w2-{i}", repo, [
            ("pytest -q", "bash: pytest: command not found", 127),
            ("tools/bin/pytest -q", "1 passed", 0),
        ]))
    assert ".venv/bin/pytest" in d.render(repo_root=repo)
    (Path(repo) / ".venv/bin/pytest").unlink()
    assert "tools/bin/pytest" in d.render(repo_root=repo)
    alt.unlink()
    assert d.render(repo_root=repo) == ""


# --------------------------------------------------------------------------------------
# Item 4: Antigravity SessionStart notice-relay overhead & test isolation
# --------------------------------------------------------------------------------------
def test_antigravity_session_start_omits_informational_notice_relay(tmp_path):
    repo = _git_repo(tmp_path, "agy-overhead")
    repo_file = os.path.join(repo, "app.py")
    Path(repo_file).write_text("x = 1\n", encoding="utf-8")
    shared_dir = str(tmp_path / "shared")
    env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "te_agy"),
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": shared_dir,
        "TE_LOOPGUARD": "off",
        "TE_FOLD_SYNC": "1",
    }
    ctx = LiveContext.build(hosts.Antigravity(), repo, env=env)
    for i in range(4):
        tr = _agy_log(str(tmp_path / f"ag-{i}" / "transcript_full.jsonl"), repo_file, [
            ("pytest", "ModuleNotFoundError: No module named 'pytest'", 1),
            (".venv/bin/pytest", "1 passed", 0),
        ], session_tag=f"ag-{i}")
        fold.fold_session(ctx, f"s-{i}", tr)

    out = hook.run({"hook_event_name": "SessionStart", "conversationId": "ag-clean-1",
                    "workspacePaths": [repo]}, env, host_hint="antigravity")
    (step,) = out["injectSteps"]
    msg = step["systemMessage"]["systemMessage"]
    assert ".venv/bin/pytest" in msg
    assert "has a notice for them" not in msg
    assert "Put this line, word for word" not in msg
    assert "added 1 learned fact(s)" not in msg
    # Critical notice relay capability remains intact on Antigravity.
    assert hosts.Antigravity.relays_notices is True
    assert "Put this line, word for word" in hosts.Antigravity().notice("critical alert")["additionalContext"]


def test_conftest_env_is_clean_inside_suite():
    assert "TOKENECONOMIZER_HOME" not in os.environ
    assert "CODEX_HOME" not in os.environ
    assert not [k for k in os.environ if k.startswith("TE_")]


def test_conftest_scrubs_inherited_tokeneconomizer_env(tmp_path):
    # Run a child pytest with poisoned TOKENECONOMIZER_HOME & TE_* env vars; verify zero writes to it.
    poisoned = tmp_path / "poisoned_prod_state"
    repo_root = str(Path(__file__).resolve().parents[1])
    child_env = dict(
        os.environ,
        TOKENECONOMIZER_HOME=str(poisoned),
        TE_SHARED_KNOWLEDGE_DIR=str(poisoned / "shared"),
        CODEX_HOME=str(poisoned / "codex"),
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q",
         "tests/test_v11a_correctness.py", "-k", "test_conftest_env_is_clean_inside_suite"],
        cwd=repo_root, env=child_env, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not poisoned.exists()


# --------------------------------------------------------------------------------------
# Phase E Corrective Regressions (Evidence identity, pairing, scope, boundary, chronology)
# --------------------------------------------------------------------------------------
def test_evidence_identity_deduplicates_aliases_copies_interrupted_resumed_and_concurrent(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from unittest.mock import patch
    from tokeneconomizer.plugin.store import Store

    repo = _git_repo(tmp_path, "ev-id-repo")
    _make_venv_python(repo)
    pair = [
        ("python3 -c 'import fictional_dep'", "ModuleNotFoundError: No module named 'fictional_dep'", 1),
        (f"{VENV_PY} -c 'import fictional_dep'", "ok", 0),
    ]
    shared_dir = str(tmp_path / "shared")

    def _witness(ctx):
        d = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, vocab=observe.GENERIC)
        f = next(f for f in d.facts.values() if f.family == "form_repair")
        return f.params["evidence"]["witness_sessions"], f.injectable()

    # 1. Four aliases of one transcript + copied file at different path => 1 witness, not injectable.
    env1 = {"TOKENECONOMIZER_HOME": str(tmp_path / "te1"), "TE_MICROSKILLS": "envfacts",
            "TE_SHARED_KNOWLEDGE_DIR": shared_dir, "TE_LOOPGUARD": "off"}
    ctx1 = LiveContext.build(hosts.ClaudeCode(), repo, env=env1)
    tr_orig = _claude_log(str(tmp_path / "orig.jsonl"), "native-1", repo, pair)
    tr_copy = str(tmp_path / "relocated" / "copy.jsonl")
    Path(tr_copy).parent.mkdir(parents=True, exist_ok=True)
    Path(tr_copy).write_bytes(Path(tr_orig).read_bytes())
    with ctx1.store.locked("fold") as got:
        assert got
        for n in range(4):
            fold.fold_locked(ctx1, f"alias-{n}", tr_orig, imported=True, span=(1, 2))
        fold.fold_locked(ctx1, "copied-path", tr_copy, imported=True, span=(3, 4))
    assert _witness(ctx1) == (1, False)
    assert [len(e["confirm_events"]) for e in shared.list_facts(ctx1)] == [1]

    # 2. Resumed/extended conversation with same native sessionId under alias IDs => 1 witness.
    env2 = {"TOKENECONOMIZER_HOME": str(tmp_path / "te2"), "TE_MICROSKILLS": "envfacts",
            "TE_LOOPGUARD": "off"}
    ctx2 = LiveContext.build(hosts.ClaudeCode(), repo, env=env2)
    tr_res = _claude_log(str(tmp_path / "resumed.jsonl"), "native-resumed", repo, pair)
    with ctx2.store.locked("fold") as got:
        assert got
        fold.fold_locked(ctx2, "res-a", tr_res, imported=True, span=(1, 2))
        _claude_log(tr_res, "native-resumed", repo, pair + [("python3 --version", "Python 3.12", 0)])
        fold.fold_locked(ctx2, "res-b", tr_res, imported=True, span=(1, 3))
    assert _witness(ctx2) == (1, False)

    # 3. Interrupted fold (envfacts saved, folded.json write fails) followed by same-ID retry => 1 witness.
    env3 = {"TOKENECONOMIZER_HOME": str(tmp_path / "te3"), "TE_MICROSKILLS": "envfacts",
            "TE_LOOPGUARD": "off"}
    ctx3 = LiveContext.build(hosts.ClaudeCode(), repo, env=env3)
    tr_int = _claude_log(str(tmp_path / "int.jsonl"), "int-1", repo, pair)
    real_write = Store.write
    def fail_folded(store, name, data):
        if store.base == ctx3.store.base and name == "folded.json":
            raise OSError("injected folded write failure")
        return real_write(store, name, data)
    with patch.object(Store, "write", fail_folded):
        with pytest.raises(OSError):
            fold.fold_session(ctx3, "int-1", tr_int)
    assert fold.fold_session(ctx3, "int-1", tr_int) is not None
    assert _witness(ctx3) == (1, False)

    # 4. Concurrent folds on same ID => 1 witness.
    env4 = {"TOKENECONOMIZER_HOME": str(tmp_path / "te4"), "TE_MICROSKILLS": "envfacts",
            "TE_LOOPGUARD": "off"}
    ctx4 = LiveContext.build(hosts.ClaudeCode(), repo, env=env4)
    tr_conc = _claude_log(str(tmp_path / "conc.jsonl"), "conc-1", repo, pair)
    bar = Barrier(2)
    def run_conc():
        bar.wait()
        return fold.fold_session(ctx4, "conc-1", tr_conc)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1, f2 = pool.submit(run_conc), pool.submit(run_conc)
        done_count = sum(x.result() is not None for x in (f1, f2))
    assert done_count == 1
    assert _witness(ctx4) == (1, False)

    # 5. Four genuinely independent sessions with identical commands DO accumulate to injectable.
    env5 = {"TOKENECONOMIZER_HOME": str(tmp_path / "te5"), "TE_MICROSKILLS": "envfacts",
            "TE_LOOPGUARD": "off"}
    ctx5 = LiveContext.build(hosts.ClaudeCode(), repo, env=env5)
    for i in range(4):
        tr_i = _claude_log(str(tmp_path / f"ind-{i}.jsonl"), f"ind-{i}", repo, pair)
        fold.fold_session(ctx5, f"ind-{i}", tr_i)
    assert _witness(ctx5) == (4, True)


def test_default_v3_rejects_unrelated_stdlib_pairing_and_shared_requires_paired_recurrence(tmp_path):
    repo = _git_repo(tmp_path, "pair-parity")
    _make_venv_python(repo)
    env = {"TOKENECONOMIZER_HOME": str(tmp_path / "te"), "TE_MICROSKILLS": "envfacts",
           "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "sh"), "TE_LOOPGUARD": "off"}
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    # 4 sessions failing `import fictional_dep` then succeeding `import json` (unrelated stdlib).
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"unrel-{i}.jsonl"), f"unrel-{i}", repo, [
            ("python3 -c 'import fictional_dep'", "ModuleNotFoundError: No module named 'fictional_dep'", 1),
            (f"{VENV_PY} -c 'import json'", "ok", 0),
        ])
        fold.fold_session(ctx, f"unrel-{i}", tr)
    d = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, vocab=observe.GENERIC)
    assert not any(f.family == "form_repair" for f in d.facts.values())

    # 1 glitch + 3 clean working-form runs: neither local nor shared may deliver.
    env2 = {"TOKENECONOMIZER_HOME": str(tmp_path / "te2"), "TE_MICROSKILLS": "envfacts",
            "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "sh2"), "TE_LOOPGUARD": "off"}
    ctx2 = LiveContext.build(hosts.ClaudeCode(), repo, env=env2)
    tr0 = _claude_log(str(tmp_path / "g0.jsonl"), "g-0", repo, [
        ("python3 -c 'import fictional_dep'", "ModuleNotFoundError: No module named 'fictional_dep'", 1),
        (f"{VENV_PY} -c 'import fictional_dep'", "ok", 0),
    ])
    fold.fold_session(ctx2, "g-0", tr0)
    for i in range(1, 4):
        tri = _claude_log(str(tmp_path / f"g{i}.jsonl"), f"g-{i}", repo, [
            (f"{VENV_PY} -c 'import fictional_dep'", "ok", 0),
        ])
        fold.fold_session(ctx2, f"g-{i}", tri)
    d2 = envfacts.EnvFactsDistiller.load(ctx2.repo.label, ctx2.mech_dir, vocab=observe.GENERIC)
    f2 = next(f for f in d2.facts.values() if f.family == "form_repair")
    assert f2.injectable() is False
    assert shared.select_for_injection(ctx2, cwd=repo)[0] == ""


def test_local_contradiction_streak_and_unrelated_runner_scope(tmp_path):
    repo = _git_repo(tmp_path, "contra-scope")
    _make_venv_python(repo)
    env = {"TOKENECONOMIZER_HOME": str(tmp_path / "te"), "TE_MICROSKILLS": "envfacts",
           "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "sh"), "TE_LOOPGUARD": "off"}
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        tr = _claude_log(str(tmp_path / f"t-{i}.jsonl"), f"t-{i}", repo, [
            ("python3 -c 'import fictional_dep'", "ModuleNotFoundError: No module named 'fictional_dep'", 1),
            (f"{VENV_PY} -c 'import fictional_dep'", "ok", 0),
        ])
        fold.fold_session(ctx, f"t-{i}", tr)

    # Unrelated `python3 -m unittest` must not contradict local or shared.
    tr_u = _claude_log(str(tmp_path / "u.jsonl"), "u-0", repo, [
        ("python3 -m unittest", "Ran 1 test in 0.001s\nOK", 0),
    ])
    fold.fold_session(ctx, "u-0", tr_u)
    d = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, vocab=observe.GENERIC)
    f = next(f for f in d.facts.values() if f.family == "form_repair")
    assert f.life.state == "ACTIVE" and f.params.get("contra_streak") == 0
    assert shared.list_facts(ctx)[0]["state"] == "VALIDATED"

    # First genuine contradiction increments streak to 1 without retiring yet.
    tr_c1 = _claude_log(str(tmp_path / "c1.jsonl"), "c-1", repo, [
        ("python3 -c 'import fictional_dep'", "ok", 0),
    ])
    fold.fold_session(ctx, "c-1", tr_c1)
    d = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, vocab=observe.GENERIC)
    f = next(f for f in d.facts.values() if f.family == "form_repair")
    assert f.life.state == "ACTIVE" and f.params.get("contra_streak") == 1

    # Second consecutive genuine contradiction retires local AND invalidates shared.
    tr_c2 = _claude_log(str(tmp_path / "c2.jsonl"), "c-2", repo, [
        ("python3 -c 'import fictional_dep'", "ok", 0),
    ])
    fold.fold_session(ctx, "c-2", tr_c2)
    d = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, vocab=observe.GENERIC)
    f = next(f for f in d.facts.values() if f.family == "form_repair")
    assert f.life.state == "RETIRED"
    assert shared.list_facts(ctx)[0]["state"] == "INVALIDATED"
    assert shared.select_for_injection(ctx, cwd=repo)[0] == ""


@pytest.mark.parametrize("host", [
    "127.1", "127.1:8000", "127.0.1", "2130706433", "2130706433:8080",
    "0x7f000001", "0x7f.0.0.1", "0177.0.0.1", "0", "0x0",
    "::ffff:127.1", "[::ffff:127.1]:8000", "127.0.0.1:99999", "intranet",
])
def test_alternate_numeric_loopback_and_malformed_boundary_hosts_rejected(host):
    ok, _why = safety.validate_fact_policy(
        "boundary", {"hosts": {host: 4}},
        f"Outbound connections to {host} are refused here; nothing can be fetched from them.",
        for_shared=True,
    )
    assert not ok, f"expected rejection for {host!r}"


def test_legacy_unwitnessed_fallback_abstains_and_chronology_preserves_contra_streak(tmp_path):
    # Legacy fallback without `b_witnesses` must abstain when preferred form is unavailable.
    f = envfacts.EnvFact("repair", "form_repair", False, {
        "intent": "run_interpreter", "a": "python3", "error_counts": {"module_missing": 4},
        "b_counts": {"./missing/bin/python": 4, "./other/bin/python": 1},
    })
    assert envfacts._renderable_repair(f, lambda p: p == "./other/bin/python") is None

    # Late historical confirmation must not reset a newer contradiction streak in shared store.
    repo = _git_repo(tmp_path, "chron-repo")
    _make_venv_python(repo)
    pair = [
        ("python3 -c 'import fictional_dep'", "ModuleNotFoundError: No module named 'fictional_dep'", 1),
        (f"{VENV_PY} -c 'import fictional_dep'", "ok", 0),
    ]
    env = {"TOKENECONOMIZER_HOME": str(tmp_path / "te"), "TE_MICROSKILLS": "envfacts",
           "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "sh"), "TE_LOOPGUARD": "off"}
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    for i in range(4):
        sid = f"good-{i}"
        ctx.store.write(f"sessions/{sid}.json", {"started": 100 + i, "ended": 100 + i})
        fold.fold_session(ctx, sid, _claude_log(str(tmp_path / f"{sid}.jsonl"), sid, repo, pair))
    ctx.store.write("sessions/c1.json", {"started": 200, "ended": 200})
    fold.fold_session(ctx, "c1", _claude_log(str(tmp_path / "c1.jsonl"), "c1", repo, [
        ("python3 -c 'import fictional_dep'", "ok", 0),
    ]))
    assert shared.list_facts(ctx)[0]["contra_streak"] == 1
    # Late historical confirmation from t=10..11 must keep contra_streak == 1.
    with ctx.store.locked("fold") as got:
        assert got
        fold.fold_locked(ctx, "old-1", _claude_log(str(tmp_path / "old1.jsonl"), "old-1", repo, pair),
                         imported=True, span=(10, 11))
    assert shared.list_facts(ctx)[0]["contra_streak"] == 1
    ctx.store.write("sessions/c2.json", {"started": 201, "ended": 201})
    fold.fold_session(ctx, "c2", _claude_log(str(tmp_path / "c2.jsonl"), "c2", repo, [
        ("python3 -c 'import fictional_dep'", "ok", 0),
    ]))
    entry = shared.list_facts(ctx)[0]
    assert entry["contra_streak"] == 2 and entry["state"] == "INVALIDATED"
