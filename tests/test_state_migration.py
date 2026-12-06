"""Tests for upstream state migration: dry-run, apply, idempotency, validation, rollback."""
import json
import os
import subprocess

from tokeneconomizer.plugin import fold, hosts, migrate, shared
from tokeneconomizer.plugin.context import LiveContext


def _seed_upstream_state(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    src = tmp_path / "src_te"
    tr = tmp_path / "rollout.jsonl"
    recs = [
        {"type": "session_meta", "timestamp": "2026-10-01T10:00:00Z",
         "payload": {"id": "s-up-1", "cwd": str(repo), "source": "cli", "originator": "codex-tui"}},
        {"type": "turn_context", "payload": {"turn_id": "t1", "cwd": str(repo), "model": "gpt-6.2-sol"}},
        {"type": "event_msg", "payload": {"type": "task_started", "turn_id": "t1"}},
        {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": "t1", "item": {
            "type": "CommandExecution", "id": "c1", "command": ["bash", "-lc", "pytest"],
            "aggregated_output": "ModuleNotFoundError: No module named 'pytest'",
            "exit_code": 1, "status": "completed"}}},
        {"type": "event_msg", "payload": {"type": "item_completed", "turn_id": "t1", "item": {
            "type": "CommandExecution", "id": "c2", "command": ["bash", "-lc", ".venv/bin/pytest"],
            "aggregated_output": "1 passed", "exit_code": 0, "status": "completed"}}},
        {"type": "event_msg", "payload": {"type": "task_complete", "turn_id": "t1"}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {
            "total_token_usage": {"input_tokens": 500, "cached_input_tokens": 100,
                                  "cache_write_input_tokens": 0, "output_tokens": 50,
                                  "reasoning_output_tokens": 10, "total_tokens": 550}}}},
    ]
    tr.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    env = {"TOKENECONOMIZER_HOME": str(src), "TE_MICROSKILLS": "envfacts", "TE_TOOLPRUNE": "propose"}
    ctx = LiveContext.build(hosts.Codex(), str(repo), env=env)
    fold.fold_session(ctx, "s-up-1", str(tr))
    return str(src), ctx


def test_dry_run_migration_leaves_destination_untouched(tmp_path):
    src, _ = _seed_upstream_state(tmp_path)
    dst = tmp_path / "dst_te"
    res = migrate.migrate_state(src, str(dst), dry_run=True)
    assert res["dry_run"] is True and res["ok"] is True
    assert res["source"]["totals"]["folded_sessions"] == 1
    assert not dst.exists()


def test_migration_preserves_state_is_idempotent_and_seeds_shared(tmp_path):
    src, _ = _seed_upstream_state(tmp_path)
    dst = tmp_path / "dst_te"
    shared_dir = tmp_path / "shared"
    res1 = migrate.migrate_state(src, str(dst), shared_dir=str(shared_dir), profile="codex01")
    assert res1["ok"] is True and res1["stats"]["folded_added"] == 1
    assert res1["stats"]["ledger_added"] == 1
    assert res1["stats"]["shared_published"] >= 1

    # Repeated migration must not duplicate folded sessions or ledger records
    res2 = migrate.migrate_state(src, str(dst), shared_dir=str(shared_dir), profile="codex01")
    assert res2["ok"] is True and res2["stats"]["folded_added"] == 0
    assert res2["stats"]["ledger_added"] == 0
    assert migrate.validate_migrated_state(src, str(dst))["ok"] is True


def test_validation_detects_missing_folded_session_and_rollback_restores_prior(tmp_path):
    src, _ = _seed_upstream_state(tmp_path)
    dst = tmp_path / "dst_te"
    dst.mkdir(mode=0o700)
    (dst / "config.json").write_text('{"marker": "before"}\n')
    res = migrate.migrate_state(src, str(dst))
    assert res["ok"] is True and res["backup_dir"]

    # Corrupt destination folded.json -> validation catches it
    for top, _, files in os.walk(dst):
        if "folded.json" in files:
            open(os.path.join(top, "folded.json"), "w").write("{}")
    val = migrate.validate_migrated_state(src, str(dst))
    assert val["ok"] is False and val["errors"]

    # Rollback restores pre-migration state cleanly
    rb = migrate.rollback_migration(str(dst), res["backup_dir"])
    assert rb["ok"] is True and rb["restored_files"] == 1
    assert json.loads((dst / "config.json").read_text()) == {"marker": "before"}
    assert not (dst / "repos").exists()


def test_te_q_05_rich_migration_nonempty_merge_and_fresh_rollback(tmp_path):
    """TE-Q-05: preserve and merge all artifacts across empty/non-empty dst and support fresh rollback."""
    src = tmp_path / "src_rich"
    dst = tmp_path / "dst_rich"
    shared_dir = tmp_path / "shared"
    rkey = "app-1234567890"
    src_h = src / "repos" / rkey / "claude"
    (src_h / "mechanisms" / "envfacts_state").mkdir(parents=True)
    (src / "sessions" / "claude").mkdir(parents=True)
    (src / "repos" / rkey / "repo.json").write_text(json.dumps({"key": rkey, "label": "org/app", "remote": "github.com/org/app"}))
    (src / "sidecall-audit.jsonl").write_text('{"host":"claude","status":"ok","at":1}\n', encoding="utf-8")
    (src / "sessions" / "claude" / "s1.json").write_text('{"key":"app-1234567890","root":"/tmp/app","at":10}\n', encoding="utf-8")
    (src_h / "folded.json").write_text(json.dumps({"s1": {"at": 10}}), encoding="utf-8")
    (src_h / "ledger.jsonl").write_text(
        '{"kind":"session","session_id":"s1","folded_at":10}\n'
        '{"kind":"overhead","session_id":"s1","at":11,"overhead":{"spiral_judge_tokens":5.0}}\n',
        encoding="utf-8",
    )
    (src_h / "untool_applied.json").write_text(json.dumps({"by_path": {"/tmp/app": ["WebFetch"]}}), encoding="utf-8")
    (src_h / "notices.json").write_text(json.dumps({"injection": "abc"}), encoding="utf-8")
    (src_h / "events.jsonl").write_text('{"kind":"inject","session_id":"s1","at":10}\n', encoding="utf-8")
    (src_h / "untool.json").write_text(json.dumps({"rules": ["r1"], "used_tools": ["Bash"], "sessions": 2}), encoding="utf-8")
    (src_h / "envelope.json").write_text(json.dumps({"resolved_turns": [4, 5], "resolved_snaps": []}), encoding="utf-8")
    (src_h / "mechanisms" / "envfacts_state" / "org__app.json").write_text(json.dumps({
        "repo": "org/app", "now": 4,
        "facts": {
            "absent_tool:retiredtool": {
                "id": "absent_tool:retiredtool", "family": "absent_tool",
                "params": {"tool": "retiredtool", "intent": "run_tests"},
                "life": {"key": "absent_tool:retiredtool", "high": True, "drift": False,
                         "state": "RETIRED", "confirms": [[0, []], [1, []], [2, []]],
                         "contradicts": [3], "fire_num": 3, "fire_den": 4,
                         "promoted_at": 2, "retired_at": 3},
            },
            "form_repair:run_tests:pytest": {
                "id": "form_repair:run_tests:pytest", "family": "form_repair",
                "params": {"intent": "run_tests", "a": "pytest",
                           "b_counts": {".venv/bin/pytest": 3}, "error_counts": {"module_missing": 3}},
                "life": {"key": "form_repair:run_tests:pytest", "high": False, "drift": False,
                         "state": "ACTIVE", "confirms": [[0, []], [1, []], [2, []]],
                         "contradicts": [], "fire_num": 3, "fire_den": 4,
                         "promoted_at": 2, "retired_at": None},
            },
        },
        "forgotten": {"absent_tool:manual": {"claim": "forgotten"}},
    }), encoding="utf-8")

    # 1. Fresh migration creates a usable backup_dir and preserves every artifact.
    res_fresh = migrate.migrate_state(str(src), str(dst), shared_dir=str(shared_dir), profile="claude")
    assert res_fresh["ok"] is True
    assert res_fresh["backup_dir"]
    dst_h = dst / "repos" / rkey / "claude"
    for rel in ("untool_applied.json", "notices.json", "events.jsonl", "untool.json", "envelope.json"):
        assert (dst_h / rel).is_file(), rel
    assert (dst / "sidecall-audit.jsonl").is_file()
    assert (dst / "sessions" / "claude" / "s1.json").is_file()

    # Retired fact must be INVALIDATED in shared store, never resurrected to VALIDATED.
    sf = json.loads((shared_dir / "default" / "repos" / rkey / "shared_facts.json").read_text(encoding="utf-8"))
    assert sf["facts"]["absent_tool:retiredtool"]["state"] == "INVALIDATED"
    repair = next(f for f in sf["facts"].values() if f["family"] == "form_repair")
    assert repair["state"] == "CANDIDATE"
    assert repair["scope"]["requires_path"] == ".venv/bin/pytest"
    assert repair["confirm_events"] == []

    # Rollback on fresh destination cleans up migrated files.
    rb_fresh = migrate.rollback_migration(str(dst), res_fresh["backup_dir"])
    assert rb_fresh["ok"] is True and rb_fresh["restored_files"] == 0
    assert not (dst / "repos").exists()

    # 2. Non-empty destination merge preserves both sides' untool, envelope, envfacts, and applied rules.
    dst_h.mkdir(parents=True, exist_ok=True)
    (dst_h / "untool.json").write_text(json.dumps({"rules": ["r0"], "used_tools": ["Read"], "sessions": 1}), encoding="utf-8")
    (dst_h / "envelope.json").write_text(json.dumps({"resolved_turns": [2, 3], "resolved_snaps": []}), encoding="utf-8")
    (dst_h / "untool_applied.json").write_text(json.dumps({"by_path": {"/tmp/app": ["Grep"]}}), encoding="utf-8")
    (dst_h / "mechanisms" / "envfacts_state").mkdir(parents=True, exist_ok=True)
    (dst_h / "mechanisms" / "envfacts_state" / "org__app.json").write_text(json.dumps({
        "repo": "org/app", "now": 1, "facts": {}, "forgotten": {},
    }), encoding="utf-8")

    res_merge = migrate.migrate_state(str(src), str(dst), shared_dir=str(shared_dir), profile="claude")
    assert res_merge["ok"] is True
    assert set(json.loads((dst_h / "untool.json").read_text(encoding="utf-8"))["rules"]) == {"r0", "r1"}
    assert json.loads((dst_h / "envelope.json").read_text(encoding="utf-8"))["resolved_turns"] == [2, 3, 4, 5]
    assert set(json.loads((dst_h / "untool_applied.json").read_text(encoding="utf-8"))["by_path"]["/tmp/app"]) == {"Grep", "WebFetch"}
    merged_ef = json.loads((dst_h / "mechanisms" / "envfacts_state" / "org__app.json").read_text(encoding="utf-8"))
    assert "form_repair:run_tests:pytest" in merged_ef["facts"]
    assert "absent_tool:manual" in merged_ef["forgotten"]

    # Idempotent re-run adds 0 duplicates.
    res_idem = migrate.migrate_state(str(src), str(dst), shared_dir=str(shared_dir), profile="claude")
    assert res_idem["ok"] is True
    assert res_idem["stats"]["folded_added"] == 0
    assert res_idem["stats"]["ledger_added"] == 0
    assert res_idem["stats"]["events_added"] == 0
    assert res_idem["stats"]["audit_added"] == 0
