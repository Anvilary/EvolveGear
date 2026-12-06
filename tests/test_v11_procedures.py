"""Verified execution procedures, provisional delivery and failure-triggered recovery.

A procedure is a form repair whose working command needed safe settings typed before it
(`PYTHONPATH=src .venv/bin/python -m unittest`), alongside the directory, executable and runner
the form already carries. Provisional delivery names a repair verified in fewer sessions than
confirmation needs, under its own label. Recovery gives a deliverable repair right after the
command it repairs fails. Each is independently switchable.
"""
from pathlib import Path

import pytest

from tests.test_shared_knowledge import _codex_rollout, _claude_log, _git_repo
from tests.test_v11a_reconciliation import _make_venv_python
from tokeneconomizer.microskills import envfacts, observe
from tokeneconomizer.plugin import fold, hook, hosts, shared
from tokeneconomizer.plugin.context import LiveContext

BARE = "python3 -m pytest"
PROC = "PYTHONPATH=src apps/api/.venv/bin/python -m unittest"
FAIL = (BARE + " -q", "/usr/bin/python3: No module named pytest", 1)
OK = (PROC + " -q", "Ran 4 tests in 0.01s\n\nOK", 0)
OK_BARE_FORM = ("apps/api/.venv/bin/python -m unittest -q",
                "ModuleNotFoundError: No module named 'app'", 1)
FID = "form_repair:run_tests:python3 -m pytest"


@pytest.fixture
def lab(tmp_path):
    repo = _git_repo(tmp_path)
    _make_venv_python(repo)
    (Path(repo) / "src").mkdir()

    class Lab:
        def ctx(self, name, host=None, share="shared", **extra):
            env = {"HOME": str(tmp_path / "home"), "TOKENECONOMIZER_HOME": str(tmp_path / name),
                   "TE_PROFILE": name, "TE_MICROSKILLS": "envfacts", "TE_LOOPGUARD": "off",
                   "TE_TOOLPRUNE": "off", "TE_HISTORY_IMPORT": "off", "TE_MODE": "interactive",
                   "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / share), **extra}
            return LiveContext.build(host or hosts.ClaudeCode(), repo, env=env)

        def fold(self, ctx, sid, commands):
            path = tmp_path / "trace" / ctx.host.name / sid
            if ctx.host.name == "codex":
                tp = _codex_rollout(str(path / "rollout.jsonl"), sid, repo, commands)
            else:
                tp = _claude_log(str(path / "t.jsonl"), sid, repo, commands)
            rec = fold.fold_session(ctx, sid, tp)
            assert rec and not rec.get("error")
            return tp

        def bank(self, ctx):
            return envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir,
                                                   vocab=observe.GENERIC)

    lab = Lab()
    lab.repo = repo
    return lab


def test_observation_keeps_the_settings_typed_before_a_command():
    (o,) = observe.classify_command(PROC, 0, observe.GENERIC)
    assert o.form == "apps/api/.venv/bin/python -m unittest" and o.env
    assert envfacts.procedure_settings(o) == {"PYTHONPATH": "src"}
    (o,) = observe.classify_command("SECRET_TOKEN=abc pytest", 0, observe.GENERIC)
    assert envfacts.procedure_settings(o) is None           # not a safe operational setting
    (o,) = observe.classify_command("env -i pytest", 0, observe.GENERIC)
    assert envfacts.procedure_settings(o) is None


def test_procedure_with_settings_is_learned_and_rendered_whole(lab):
    ctx = lab.ctx("learn")
    for i in range(4):
        lab.fold(ctx, f"s{i}", [FAIL, OK])
    f = lab.bank(ctx).facts[FID]
    form = "apps/api/.venv/bin/python -m unittest"
    assert f.working_form() == form
    assert f.params["b_env"][form] == {"PYTHONPATH": "src"}
    assert f"`{PROC} …` works" in f.claim()
    assert f.injectable()
    assert PROC in (ctx.store.read("injection.json") or {}).get("rendered", "")


def test_unsafe_settings_never_make_a_procedure(lab):
    ctx = lab.ctx("unsafe")
    for i in range(3):
        lab.fold(ctx, f"s{i}", [FAIL, ("API_TOKEN=xyz apps/api/.venv/bin/python -m unittest -q",
                                       "OK", 0)])
    f = lab.bank(ctx).facts.get(FID)
    assert f is None or f.working_form() is None


def test_bare_run_of_a_procedure_does_not_count_against_it(lab):
    ctx = lab.ctx("bare")
    for i in range(4):
        lab.fold(ctx, f"s{i}", [FAIL, OK, OK_BARE_FORM])
    f = lab.bank(ctx).facts[FID]
    assert not f.params.get("b_fails", {}).get("apps/api/.venv/bin/python -m unittest")
    assert f.injectable()


def test_procedures_off_keeps_the_v3_contract(lab):
    ctx = lab.ctx("off", TE_MICROSKILLS_PROCEDURES="off")
    for i in range(4):
        lab.fold(ctx, f"s{i}", [FAIL, OK])
    f = lab.bank(ctx).facts.get(FID)
    assert f is None or f.working_form() is None


def test_procedure_is_shared_with_its_settings_and_confirmed_only_with_them(lab):
    claude = lab.ctx("claude-profile", hosts.ClaudeCode(), share="team")
    for i in range(3):
        lab.fold(claude, f"c{i}", [FAIL, OK])
    entry = next(e for e in shared.list_facts(claude) if e["family"] == "form_repair")
    assert entry["params"]["repair_env"] == {"PYTHONPATH": "src"}
    assert PROC in entry["claim"] and entry["state"] == "VALIDATED"
    codex = lab.ctx("codex-profile", hosts.Codex(), share="team")
    before = len(entry["confirm_events"])
    lab.fold(codex, "x-bare", [OK_BARE_FORM])            # without the settings: no verdict
    entry = next(e for e in shared.list_facts(codex) if e["family"] == "form_repair")
    assert len(entry["confirm_events"]) == before and not entry["contradict_events"]
    lab.fold(codex, "x-proc", [OK])                      # with them: a cross-agent confirmation
    entry = next(e for e in shared.list_facts(codex) if e["family"] == "form_repair")
    assert len(entry["confirm_events"]) == before + 1
    assert entry["state"] == "VALIDATED"


def test_provisional_repair_is_offered_labelled_only_when_enabled(lab):
    off = lab.ctx("prov-off")
    lab.fold(off, "s0", [FAIL, OK])
    assert "not yet confirmed" not in (off.store.read("injection.json") or {}).get("rendered", "")
    on = lab.ctx("prov-on", TE_MICROSKILLS_PROVISIONAL="on")
    lab.fold(on, "s0", [FAIL, OK])
    rendered = (on.store.read("injection.json") or {}).get("rendered", "")
    assert envfacts.PROVISIONAL_HEADER in rendered
    assert PROC in rendered and "repaired this way in 1 earlier session" in rendered
    assert not lab.bank(on).facts[FID].injectable()       # still not a confirmed fact


def test_provisional_repair_is_withdrawn_once_contradicted(lab):
    ctx = lab.ctx("prov-contra", TE_MICROSKILLS_PROVISIONAL="on")
    lab.fold(ctx, "s0", [FAIL, OK])
    lab.fold(ctx, "s1", [(BARE + " -q", "4 passed", 0)])
    assert "not yet confirmed" not in (ctx.store.read("injection.json") or {}).get("rendered", "")


def _failure_payload(lab, sid, command, err):
    return {"hook_event_name": "PostToolUseFailure", "session_id": sid, "cwd": lab.repo,
            "tool_name": "Bash", "tool_input": {"command": command}, "tool_use_id": "t1",
            "error": err}


def test_recovery_hint_follows_the_failure_once_per_session(lab):
    ctx = lab.ctx("recovery", TE_MICROSKILLS_RECOVERY="on")
    for i in range(4):
        lab.fold(ctx, f"s{i}", [FAIL, OK])
    hook.run({"hook_event_name": "SessionStart", "session_id": "live", "cwd": lab.repo},
             ctx.env, host_hint="claude")
    out = hook.run(_failure_payload(lab, "live", FAIL[0], FAIL[1]), ctx.env, host_hint="claude")
    text = str(out)
    assert "repaired here before" in text and PROC in text
    again = hook.run(_failure_payload(lab, "live", FAIL[0], FAIL[1]), ctx.env, host_hint="claude")
    assert "repaired here before" not in str(again)
    other = hook.run(_failure_payload(lab, "live", "ruff check", "ruff: command not found"),
                     ctx.env, host_hint="claude")
    assert "repaired here before" not in str(other)


def test_recovery_is_off_by_default(lab):
    ctx = lab.ctx("recovery-off")
    for i in range(4):
        lab.fold(ctx, f"s{i}", [FAIL, OK])
    out = hook.run(_failure_payload(lab, "live", FAIL[0], FAIL[1]), ctx.env, host_hint="claude")
    assert "repaired here before" not in str(out)
