"""Release retrieval policy, including the W2 firing-gate decision."""
import json
from pathlib import Path
import sys

from tests.test_cross_profile_learning import _claude_log, _env, _git_repo
from tokeneconomizer.microskills import envfacts, observe
from tokeneconomizer.plugin import fold, hook, hosts, shared
from tokeneconomizer.plugin.context import LiveContext

FORM_ID = "form_repair:run_interpreter:python"
WORKING_FORM = "apps/api/.venv/bin/python"
DOC_ID = "anchor_doc:apps/api:apps/api/AGENTS.md"


def test_release_delivers_operational_facts_and_keeps_expanded_banks(tmp_path):
    repo = _git_repo(tmp_path)
    root = Path(repo)
    executable = root / WORKING_FORM
    executable.parent.mkdir(parents=True)
    interpreter = Path(sys.executable).resolve()
    executable.symlink_to(interpreter)
    (executable.parent.parent / "pyvenv.cfg").write_text(f"home = {interpreter.parent}\n")
    (root / "AGENTS.md").write_text("Read the nearest applicable AGENTS.md before changing files.\n")
    document = root / "apps/api/AGENTS.md"
    document.write_text("Use the existing test lane.\n")
    env = dict(_env(tmp_path, "claude", tmp_path / "shared"), TE_LOOPGUARD="off")
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    dist = envfacts.EnvFactsDistiller(ctx.repo.label, vocab=observe.GENERIC)
    dist.extraction_version = 3  # pin the original W2 conservative baseline
    for i in range(54):
        calls = [("python -m pip --version", "pip 25", 0)]
        if i < 14:
            calls = [("python -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1),
                     (f"{WORKING_FORM} -c 'import fastapi'", "ok", 0)]
        path = _claude_log(tmp_path / f"fixture-{i}.jsonl", f"fixture-{i}", repo, calls)
        dist.update(path, iid=f"fixture-{i}")
    fact = dist.facts[FORM_ID]
    assert fact.state == "ACTIVE"
    assert fact.working_form() == WORKING_FORM
    assert (fact.life.fire_num, fact.life.fire_den) == (14, 54)
    assert envfacts.form_available(repo, WORKING_FORM)
    assert not fact.injectable()

    doc = envfacts.EnvFact(DOC_ID, "anchor_doc", False,
                           {"doc": "apps/api/AGENTS.md", "subtree": "apps/api"})
    doc.life.state = "ACTIVE"
    doc.life.fire_num = doc.life.fire_den = 6
    doc.life.confirms = [(i, []) for i in range(6)]
    dist.facts[doc.id] = doc
    dist.save(ctx.mech_dir)
    for i in range(6):
        dist.last_digest = {"verdicts": {DOC_ID: ("confirm", True, True)}}
        shared.publish_from_local(ctx, dist, f"manual-{i}")
    assert any(f["id"] == DOC_ID and f["state"] == "VALIDATED" for f in shared.list_facts(ctx))

    def event(name, sid, opts=env):
        return json.dumps(hook.run({"hook_event_name": name, "session_id": sid, "cwd": repo,
                                    "prompt": "Run API tests in apps/api."}, opts, "claude"))

    assert event("SessionStart", "conservative") == "{}"
    assert event("UserPromptSubmit", "conservative") == "{}"
    assert shared.select_for_injection(ctx) == ("", [])
    expanded = dict(env, TE_MICROSKILLS_RETRIEVAL="expanded")
    assert "apps/api/AGENTS.md" in event("SessionStart", "expanded", expanded)
    assert WORKING_FORM not in event("SessionStart", "expanded-alt", expanded)

    # A release fold can still inject a qualified repair and revalidate it on later starts.
    fact.life.fire_num = 22
    dist.save(ctx.mech_dir)
    first = event("SessionStart", "qualified")
    assert WORKING_FORM in first and "apps/api/AGENTS.md" not in first
    executable.unlink()
    assert WORKING_FORM not in event("SessionStart", "removed")
    saved = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir)
    assert DOC_ID in saved.facts and saved.facts[FORM_ID].life.fire_num == 22


def test_startup_uses_one_applicable_launcher_per_failed_form(tmp_path):
    repo = _git_repo(tmp_path)
    env = dict(_env(tmp_path, "claude", tmp_path / "shared"), TE_LOOPGUARD="off")
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    rival_env = dict(env, TOKENECONOMIZER_HOME=str(tmp_path / "rival-state"))
    rival_ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=rival_env)
    rival = Path(repo) / "tools/bin/pytest"
    rival.parent.mkdir(parents=True)
    rival.write_text("#!/bin/sh\nexit 0\n")
    rival.chmod(0o755)
    # Both repairs are independently proven, but the local launcher wins for this profile.
    for scope, target, n, bank in (
        ("local", ".venv/bin/pytest", 5, ctx), ("other", "tools/bin/pytest", 6, rival_ctx),
    ):
        for i in range(n):
            sid = f"{scope}-{i}"
            trace = _claude_log(tmp_path / f"{sid}.jsonl", sid, repo, [
                ("pytest", "pytest: command not found", 127), (target, "1 passed", 0),
            ])
            fold.fold_session(bank, sid, str(trace))
    assert [entry["state"] for entry in shared.list_facts(ctx)] == ["VALIDATED", "VALIDATED"]

    def start(sid, cwd=repo, opts=env):
        out = hook.run({"hook_event_name": "SessionStart", "session_id": sid, "cwd": cwd},
                       opts, "claude")
        return out.get("hookSpecificOutput", {}).get("additionalContext", "")

    local = start("root")
    assert ".venv/bin/pytest" in local and "tools/bin/pytest" not in local
    assert start("nested", cwd=str(rival.parent)) == ""
    # A host without local evidence gets one (the stronger shared repair), not both.
    other = start("shared-only", opts=dict(env, TOKENECONOMIZER_HOME=str(tmp_path / "fresh")))
    assert "tools/bin/pytest" in other and ".venv/bin/pytest" not in other
    (Path(repo) / ".venv/bin/pytest").unlink()
    assert "tools/bin/pytest" in start("stale-local")


def test_opportunities_use_the_exact_launcher_and_comparable_contradictions(tmp_path):
    repo = _git_repo(tmp_path)
    dist = envfacts.EnvFactsDistiller("fixture", vocab=observe.GENERIC,
                                     extraction_version=envfacts.FORM_EVIDENCE_VERSION)
    fail = ("python -c 'import fastapi'", "ModuleNotFoundError: No module named 'fastapi'", 1)
    success = (f"{WORKING_FORM} -c 'import fastapi'", "ok", 0)

    def session(*calls):
        sid = f"opportunity-{dist.now}"
        dist.update(_claude_log(tmp_path / f"{sid}.jsonl", sid, repo, calls), iid=sid)

    session(fail, (f"{WORKING_FORM} -c 'print(1)'", "1", 0))
    assert FORM_ID not in dist.facts  # not a repair witness
    for _ in range(4):
        session(fail, success)
    fact = dist.facts[FORM_ID]
    for _ in range(20):
        session(("python3 -c 'print(1)'", "1", 0), success)
    assert (fact.life.fire_num, fact.life.fire_den) == (4, 4)
    assert fact.injectable()
    dist.seed_injected([FORM_ID])
    session(success)
    assert (fact.life.fire_num, fact.life.fire_den) == (5, 5)
    session(("python -c 'import json'", "ok", 0))
    assert (fact.life.fire_num, fact.life.fire_den) == (5, 5)
    assert dist.last_digest["verdicts"][FORM_ID] == (None, False, False)
    session(("python -c 'from fastapi import FastAPI'", "ok", 0))
    assert dist.last_digest["verdicts"][FORM_ID] == ("contradict", False, True)
    for _ in range(10):
        session(("python -c 'import fastapi'", "ok", 0))
    assert not fact.injectable()  # the 40% gate is unchanged
    assert "For dependency imports" in fact.claim()


def test_source_text_relation_requires_repeated_passing_target_and_precise_prompt(tmp_path):
    repo = Path(_git_repo(tmp_path))
    src, dst = "routes/session_routes.py", "server/tests/test_contract.py"
    for path in (repo / src, repo / dst):
        path.parent.mkdir(parents=True, exist_ok=True)
    (repo / src).write_text("flag = True\n")
    body = ("from pathlib import Path\nROOT = Path(__file__).parents[2]\n"
            "def test_contract():\n    assert 'flag' in (ROOT / 'routes/session_routes.py').read_text()\n")
    (repo / dst).write_text(body)
    assert envfacts.static_link_kind(repo, src, dst, kind="source_to_test") == "source_text"
    env = dict(_env(tmp_path, "claude", tmp_path / "shared"), TE_LOOPGUARD="off")
    ctx = LiveContext.build(hosts.ClaudeCode(), str(repo), env=env)
    fid = f"file_relation:source_to_test:{src}->{dst}"
    for i in range(5):
        sid = f"source-text-{i}"
        path = _claude_log(tmp_path / f"{sid}.jsonl", sid, str(repo), [
            (f"pytest {dst}", "1 passed" if i else "1 failed", 0 if i else 1)])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[1:1] = [{"type": "assistant", "sessionId": sid, "cwd": str(repo), "message": {
            "role": "assistant", "content": [{"type": "tool_use", "name": "Edit", "id": "edit",
                                               "input": {"file_path": str(repo / src)}}]}},
                     {"type": "user", "sessionId": sid, "cwd": str(repo), "message": {
                         "role": "user", "content": [{"type": "tool_result", "tool_use_id": "edit",
                                                          "content": "ok"}]}}]
        path.write_text("\n".join(map(json.dumps, rows)) + "\n")
        fold.fold_session(ctx, sid, str(path))
    dist = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, retrieval="conservative")
    assert dist.facts[fid].params["text_verifications"] == 3

    def submit(sid, prompt, enabled="1", host="claude"):
        return json.dumps(hook.run({"hook_event_name": "UserPromptSubmit", "session_id": sid,
                                    "cwd": str(repo), "prompt": prompt},
                                   dict(env, TE_RENDER_FILE_RELATIONS=enabled), host))

    prompt = f"Change {src} to report completion."
    assert dst in submit("matched", prompt)
    assert dst not in submit("default", prompt, "0")
    assert dst not in submit("negative", f"Do not edit {src}.")
    assert dst not in submit("ambiguous", "Fix session_routes.py.")
    assert dst not in submit("other", "Change legacy/routes/session_routes.py.")
    assert dst not in submit("codex", prompt, host="codex")
    (repo / dst).write_text(f"def test_contract():\n    assert {src!r}\n")
    assert dst not in submit("stale", prompt)


def test_v3_catchup_recalculates_opportunities_and_keeps_exclusions(tmp_path):
    from tokeneconomizer.plugin import history, provenance
    repo = _git_repo(tmp_path)
    env = dict(_env(tmp_path, "claude", tmp_path / "shared"), TE_LOOPGUARD="off")
    env["CLAUDE_CONFIG_DIR"] = str(tmp_path / "claude")
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    project = Path(env["CLAUDE_CONFIG_DIR"]) / "projects" / "repo"
    Path(ctx.root).mkdir(exist_ok=True, parents=True)
    (Path(ctx.root) / provenance.MANIFEST).write_text(json.dumps({
        "version": 1, "session_ids": ["experiment"]}))
    for i in range(10):
        sid = f"migration-{i:02}"
        paired = [("python -c 'print(1)'", "python: command not found", 127),
                  (f"{WORKING_FORM} -c 'print(1)'", "1", 0)]
        _claude_log(project / f"{sid}.jsonl", sid, repo,
                    paired if i < 3 else [("python3 -c 'print(1)'", "1", 0)])
    _claude_log(project / "experiment.jsonl", "experiment", repo, paired)
    assert history.catchup(ctx)["imported"] == 10
    assert history.catchup(ctx)["imported"] == 0  # default never forces a v4 migration
    before = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir)
    assert before.extraction_version == 3
    assert before.facts[FORM_ID].life.fire_den > 3
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=dict(env, TE_FORM_REPAIR_EVIDENCE="opportunity"))
    assert history.catchup(ctx, budget_s=0)["state"] == "partial"
    assert envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir).extraction_version == 3
    assert history.catchup(ctx)["state"] == "done"
    after = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir)
    assert after.extraction_version == envfacts.FORM_EVIDENCE_VERSION
    life = after.facts[FORM_ID].life
    assert (life.fire_num, life.fire_den) == (3, 3)
    assert "experiment" not in ctx.store.read("folded.json", {})
    for fact in shared.list_facts(ctx):
        events = fact.get("confirm_events", [])
        assert len({ev.get("logical_session_id") for ev in events}) == len(events)


def test_v4_policy_never_feeds_v3_state_and_reverting_rebuilds(tmp_path):
    """An opt-in v4 replay over a shared namespace and bank built by v3 keeps the two apart,
    and switching the setting back delivers no v4 advice until a reconcile rebuilds v3."""
    from tokeneconomizer.plugin import history
    repo = _git_repo(tmp_path)
    executable = Path(repo) / WORKING_FORM
    executable.parent.mkdir(parents=True)
    interpreter = Path(sys.executable).resolve()
    executable.symlink_to(interpreter)
    (executable.parent.parent / "pyvenv.cfg").write_text(f"home = {interpreter.parent}\n")
    env = dict(_env(tmp_path, "claude", tmp_path / "shared"), TE_LOOPGUARD="off")
    env["CLAUDE_CONFIG_DIR"] = str(tmp_path / "claude")
    opportunity = dict(env, TE_FORM_REPAIR_EVIDENCE="opportunity")
    project = Path(env["CLAUDE_CONFIG_DIR"]) / "projects" / "repo"
    paired = [("python -c 'print(1)'", "python: command not found", 127),
              (f"{WORKING_FORM} -c 'print(1)'", "1", 0)]
    for i in range(10):
        _claude_log(project / f"s-{i:02}.jsonl", f"s-{i:02}", repo,
                    paired if i < 6 else [("python3 -c 'print(1)'", "1", 0)])

    def build(opts):
        return LiveContext.build(hosts.ClaudeCode(), repo, env=opts)

    def start(opts, sid):
        return json.dumps(hook.run({"hook_event_name": "SessionStart", "session_id": sid,
                                    "cwd": repo, "source": "startup"}, opts, "claude"))

    ctx = build(env)
    assert history.catchup(ctx)["state"] == "done"
    (v3_entry,) = shared.list_facts(ctx)
    v3_before = json.dumps(v3_entry, sort_keys=True)
    assert not v3_entry["id"].endswith(":v4")
    assert WORKING_FORM in start(env, "v3")

    assert history.catchup(build(opportunity))["state"] == "done"
    entries = {e["id"]: e for e in shared.list_facts(ctx)}
    assert json.dumps(entries[v3_entry["id"]], sort_keys=True) == v3_before  # untouched by v4
    v4_ids = [fid for fid in entries if fid.endswith(":v4")]
    assert v4_ids and all(envfacts.opportunity_evidence(entries[f]["params"]) for f in v4_ids)
    # Each policy selects only its own shared repairs.
    assert not set(v4_ids) & set(shared.select_for_injection(ctx, max_facts=5)[1])
    assert v3_entry["id"] not in shared.select_for_injection(build(opportunity), max_facts=5)[1]

    # Back to the default on the same state: the v4 bank abstains, then reconcile rebuilds v3.
    assert envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir).extraction_version == 4
    v4_text = start(opportunity, "v4")
    assert "has failed here" in v4_text and "fails here" not in v4_text
    reverted = start(env, "reverted")  # only the untouched v3 shared entry remains eligible
    assert "fails here" in reverted and "has failed here" not in reverted
    assert history.catchup(build(env))["state"] == "done"
    rebuilt = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir)
    assert rebuilt.extraction_version == envfacts.EXTRACTION_VERSION
    assert not any(envfacts.opportunity_evidence(f.params) for f in rebuilt.facts.values())
    assert WORKING_FORM in start(env, "rebuilt")
    assert history.catchup(build(env))["imported"] == 0  # stable once rebuilt
