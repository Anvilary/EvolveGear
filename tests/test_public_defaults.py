"""Fresh and legacy profile policy at the native controller and detached judge boundaries."""
import json

import pytest

from pathlib import Path

from tokeneconomizer.plugin import denylist, hosts, judge, sidecall
from tokeneconomizer.plugin.context import LiveContext
from tests.test_live_hooks import _catalog, _turn, _warm, call, run_session, stuck_calls, write_session
from tests.test_live_hooks import env, repo  # noqa: F401


@pytest.mark.parametrize("host", sorted(hosts.HOSTS))
def test_public_policy_is_shared_by_all_host_contexts(host, tmp_path):
    root = tmp_path / "state"
    root.mkdir()
    # These settings alone neither authorize side calls nor opt into sharing.
    (root / "config.json").write_text(json.dumps({"paid_model": "fixture",
                                                "spiral_thresholds": {"min_turns": 2}}))
    ctx = LiveContext.build(hosts.HOSTS[host](), str(tmp_path),
                            {"TOKENECONOMIZER_HOME": str(root)}, settle=False)
    cfg = ctx.config
    assert (cfg.microskills, cfg.toolprune, cfg.loopguard, cfg.local_model) == (
        "off", "propose", "off", "off")
    assert (cfg.microskills_retrieval, cfg.form_repair_evidence,
            cfg.microskills_provisional, cfg.microskills_recovery) == (
        "conservative", "conservative", "off", "off")
    assert not cfg.history_import and not cfg.shared_knowledge_dir
    assert cfg.loopguard_thresholds == {"min_turns": 2}


def test_default_warm_resume_neither_calls_a_model_nor_applies_pruning(env, repo, tmp_path,
                                                                      monkeypatch):
    attempted = []

    def unexpected(*args, **kwargs):
        attempted.append(args)

    monkeypatch.setattr(sidecall, "runner_for", unexpected)
    monkeypatch.setattr(sidecall, "local_runner", unexpected)
    _warm(env, repo)
    default = {k: v for k, v in env.items()
               if k not in ("TE_MICROSKILLS", "TE_LOOPGUARD", "TE_TOOLPRUNE")}
    transcript = write_session(str(tmp_path / "resume.jsonl"), [("first pass", [])])
    run_session(default, repo, "resume", transcript)
    call(default, {"hook_event_name": "SessionStart", "session_id": "resume",
                   "cwd": repo, "transcript_path": transcript, "source": "resume"})
    _catalog(default, ["Bash", "Read", "Workflow"])
    # The envelope exists from explicit opt-in and a matching stale request is still on disk.
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, default)
    ctx.store.write(judge.REQUEST.format(sid="resume"), {"id": "stale", "digest": "fixture"})
    assert judge.run_job(ctx, "resume", "stale") is None
    assert not any(_turn(default, repo, "resume", "k", stuck_calls(34)))
    for index in range(5):
        path = write_session(str(tmp_path / f"clean{index}.jsonl"), [
            ("inspect", [("Read", {"file_path": "README.md"}, "text", False)]),
        ])
        run_session(default, repo, f"clean{index}", path)
    assert ctx.store.read("untool.json")["proposal"] == ["Workflow"]
    assert not Path(denylist.settings_path(repo)).exists()
    assert not attempted
