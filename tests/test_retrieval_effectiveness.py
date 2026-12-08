"""Regression tests for prompt-conditioned retrieval precision, shared delivery telemetry, and explainability."""
import json
import subprocess
from pathlib import Path

from tokeneconomizer.microskills import envfacts
from tokeneconomizer.plugin import cli, fold, hook, hosts, shared
from tokeneconomizer.plugin.context import LiveContext


def _git_repo(tmp_path, name="repo"):
    repo = tmp_path / name
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", "https://example.invalid/org/demo.git"], check=True)
    return repo


def _seed_shared_cmd_and_anchor(repo, tmp_path):
    script = repo / "tests/helpers/test_settings_shell_coordinator.mjs"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("import vm from 'node:vm';\n")
    (repo / "tests/README.md").write_text("Run helper tests with Node VM modules.\n")
    (repo / "apps/api").mkdir(parents=True, exist_ok=True)
    (repo / "apps/web").mkdir(parents=True, exist_ok=True)
    (repo / "apps/api/AGENTS.md").write_text("Backend rules.\n")
    (repo / "apps/web/AGENTS.md").write_text("Frontend rules.\n")

    shared_dir = tmp_path / "shared"
    donor_env = {
        "TOKENECONOMIZER_HOME": str(tmp_path / "donor"),
        "TE_PROFILE": "donor",
        "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_dir),
        "TE_SHARED_NAMESPACE": "ns1",
        "TE_LOOPGUARD": "off",
        "TE_TOOLPRUNE": "off",
        "TE_HISTORY_IMPORT": "off",
    }
    ctx = LiveContext.build(hosts.Antigravity(), str(repo), env=donor_env)
    dist = envfacts.EnvFactsDistiller(ctx.repo.label)

    cmd_id = (
        "cmd_repair:node_esm_flag:node tests/helpers/test_settings_shell_coordinator.mjs"
        "->node --experimental-vm-modules tests/helpers/test_settings_shell_coordinator.mjs"
    )
    cmd_fact = envfacts.EnvFact(cmd_id, "cmd_repair", False, {
        "sig": "node_esm_flag",
        "a_form": "node tests/helpers/test_settings_shell_coordinator.mjs",
        "b_form": "node --experimental-vm-modules tests/helpers/test_settings_shell_coordinator.mjs",
        "kind": "flag_repair",
        "requires_path": "tests/helpers/test_settings_shell_coordinator.mjs",
        "detail": "ESM/VM module error",
    })
    web_doc = envfacts.EnvFact("anchor_doc:apps/web:apps/web/AGENTS.md", "anchor_doc", False, {
        "doc": "apps/web/AGENTS.md", "subtree": "apps/web",
    })
    tests_doc = envfacts.EnvFact("anchor_doc:tests:tests/README.md", "anchor_doc", False, {
        "doc": "tests/README.md", "subtree": "tests",
    })
    for f in (cmd_fact, web_doc, tests_doc):
        f.life.state = "ACTIVE"
        f.life.fire_num = f.life.fire_den = 4
        dist.facts[f.id] = f

    for i in range(4):
        dist.last_digest = {"verdicts": {
            cmd_id: ("confirm", True, True),
            web_doc.id: ("confirm", True, True),
            tests_doc.id: ("confirm", True, True),
        }}
        shared.publish_from_local(ctx, dist, f"donor-{i}")

    return shared_dir


def test_anchor_doc_relevance_does_not_leak_across_sibling_subtrees():
    api_signals = envfacts._task_signals("Run backend tests under apps/api/tests/test_orders.py")
    web_params = {"doc": "apps/web/AGENTS.md", "subtree": "apps/web"}
    api_params = {"doc": "apps/api/AGENTS.md", "subtree": "apps/api"}
    assert envfacts.relevance_score("anchor_doc", api_params, "", api_signals) == 7.0
    assert envfacts.relevance_score("anchor_doc", web_params, "", api_signals) == 0.0

    # Multi-segment prefix must not match hyphen-extended sibling directories
    api_v2_signals = envfacts._task_signals("Update apps/api-v2/routes.py")
    assert envfacts.relevance_score("anchor_doc", api_params, "", api_v2_signals) == 0.0

    # Single-segment subtree must not match unrelated words containing it as a substring
    contest_signals = envfacts._task_signals("Refactor contests.py scoring logic")
    tests_params = {"doc": "tests/README.md", "subtree": "tests"}
    assert envfacts.relevance_score("anchor_doc", tests_params, "", contest_signals) == 0.0
    tests_signals = envfacts._task_signals("Add a fixture under tests/unit")
    assert envfacts.relevance_score("anchor_doc", tests_params, "", tests_signals) == 7.0


def test_stem_matching_handles_snake_case_without_generic_false_positives():
    cmd_params = {
        "sig": "node_esm_flag",
        "a_form": "node tests/helpers/test_settings_shell_coordinator.mjs",
        "b_form": "node --experimental-vm-modules tests/helpers/test_settings_shell_coordinator.mjs",
        "requires_path": "tests/helpers/test_settings_shell_coordinator.mjs",
    }
    stem_sig = envfacts._task_signals("Debug settings_shell_coordinator for empty profiles")
    assert envfacts.relevance_score("cmd_repair", cmd_params, "", stem_sig) == 8.0

    rel_params = {
        "src": "src/agent_runtime/canonical_engine.py",
        "dst": "src/agent_runtime/canonical_adapter.py",
        "kind": "source_to_source",
    }
    rel_sig = envfacts._task_signals("Refactor canonical_engine provider selection")
    assert envfacts.relevance_score("file_relation", rel_params, "", rel_sig) == 6.0

    # Generic stems like `main` or `config` must not trigger stem matches
    generic_rel = {"src": "src/config.py", "dst": "tests/test_config.py", "kind": "source_to_test"}
    generic_sig = envfacts._task_signals("Check config documentation")
    assert envfacts.relevance_score("file_relation", generic_rel, "", generic_sig) == 0.0


def test_prompt_conditioned_shared_delivery_updates_status_telemetry_and_explain(tmp_path, monkeypatch, capsys):
    repo = _git_repo(tmp_path)
    shared_dir = _seed_shared_cmd_and_anchor(repo, tmp_path)
    recipient_state = tmp_path / "recipient"

    base_env = {
        "TOKENECONOMIZER_HOME": str(recipient_state),
        "TE_PROFILE": "agypro2",
        "TE_MICROSKILLS": "envfacts",
        "TE_MICROSKILLS_RETRIEVAL": "conservative",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_dir),
        "TE_SHARED_NAMESPACE": "ns1",
        "TE_LOOPGUARD": "off",
        "TE_TOOLPRUNE": "off",
        "TE_HISTORY_IMPORT": "off",
        "TE_RENDER_FILE_RELATIONS": "0",
    }

    # 1. Under conservative retrieval, status --explain clearly reports why 0 are eligible without mutating state
    for k, v in base_env.items():
        monkeypatch.setenv(k, v)
    assert cli.main(["--host", "antigravity", "--cwd", str(repo), "status", "--json", "--explain"]) == 0
    cons_out = json.loads(capsys.readouterr().out)
    assert cons_out["shared"]["validated"] == 3
    assert cons_out["shared"]["injected_sessions"] == 0
    assert "conservative retrieval" in cons_out["explanations"]["shared"]
    assert "need expanded retrieval" in cons_out["explanations"]["shared"]

    # 2. Under expanded retrieval on Antigravity, PreInvocation delivers the repair and updates telemetry
    exp_env = dict(base_env, TE_MICROSKILLS_RETRIEVAL="expanded")
    for k, v in exp_env.items():
        monkeypatch.setenv(k, v)

    start_out = hook.run(
        {"hook_event_name": "SessionStart", "conversationId": "conv-1", "workspacePaths": [str(repo)]},
        exp_env,
        host_hint="antigravity",
    )
    assert start_out == {}  # cmd_repair and <5-confirm anchor_doc wait for matching prompt

    prompt_out = hook.run(
        {
            "hook_event_name": "PreInvocation",
            "conversationId": "conv-1",
            "workspacePaths": [str(repo)],
            "lastUserInput": "Debug settings_shell_coordinator when config is empty.",
        },
        exp_env,
        host_hint="antigravity",
    )
    steps = prompt_out.get("injectSteps") or []
    assert len(steps) == 1
    assert "--experimental-vm-modules" in steps[0]["ephemeralMessage"]
    assert "apps/web/AGENTS.md" not in steps[0]["ephemeralMessage"]

    assert cli.main(["--host", "antigravity", "--cwd", str(repo), "status", "--json", "--explain"]) == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["shared"]["injected_sessions"] == 1
    assert exp_out["shared"]["startup_injected_sessions"] == 0
    assert exp_out["shared"]["prompt_injected_sessions"] == 1
    assert "prompt-conditioned on antigravity" in exp_out["explanations"]["shared"]

    # 2b. Verify deduplication when one session receives both startup + multiple prompt injections,
    # and verify shadow dry-run events do not inflate delivered session counts.
    r_ctx = LiveContext.build(hosts.Antigravity(), str(repo), env=exp_env)
    r_ctx.store.append("events.jsonl", {"kind": "inject", "session_id": "conv-1", "shared_facts": 1, "shadow": False})
    r_ctx.store.append("events.jsonl", {"kind": "inject_prompt", "session_id": "conv-1", "shared_facts": 1, "shadow": False})
    r_ctx.store.append("events.jsonl", {"kind": "inject_prompt", "session_id": "conv-shadow", "shared_facts": 1, "shadow": True})
    assert cli.main(["--host", "antigravity", "--cwd", str(repo), "status", "--json"]) == 0
    dedup_out = json.loads(capsys.readouterr().out)
    assert dedup_out["shared"]["injected_sessions"] == 1
    assert dedup_out["shared"]["startup_injected_sessions"] == 1
    assert dedup_out["shared"]["prompt_injected_sessions"] == 1

    # 3. On Codex under expanded retrieval, explain accurately reports lack of prompt context channel
    assert cli.main(["--host", "codex", "--cwd", str(repo), "status", "--json", "--explain"]) == 0
    codex_out = json.loads(capsys.readouterr().out)
    assert "codex has no prompt context" in codex_out["explanations"]["shared"]
