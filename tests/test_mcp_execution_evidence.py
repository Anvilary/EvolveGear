"""Comprehensive regressions for MCP execution-evidence normalization (`agy-fast` Group V
`run_checks` and Context Mode `ctx_execute`) and tightened positive safety / cached-injection
revalidation.

Covers all 13 required execution-evidence scenarios plus owner review items 1-3:
  1. Successful native and MCP-wrapped tests
  2. Failed tests
  3. Multiple batched commands with different outcomes
  4. Partial results and timeouts
  5. Missing or ambiguous exit status
  6. MCP transport success with underlying execution failure
  7. Truncated and indexed output
  8. Incorrect or unrelated repository attribution
  9. Repeated unsuccessful checks (LoopGuard)
 10. Legitimate incremental debugging progress (LoopGuard)
 11. Duplicate execution evidence
 12. Historical replay (Claude, Codex, Antigravity)
 13. Unsafe or unsupported repair candidates + tightened safety & cached injection revalidation
"""
import json
import os
import subprocess
import time
from pathlib import Path

from tokeneconomizer import trace
from tokeneconomizer.loopguard import DEFAULT_THRESHOLDS, SpiralState, TurnGuard
from tokeneconomizer.microskills import envfacts as ef, observe, safety
from tokeneconomizer.plugin import fold, history, hook, hosts, provenance, shared
from tokeneconomizer.plugin.context import LiveContext
from tokeneconomizer.toolprune import tools as tp_tools


def _git_repo(root: Path, name: str = "repo") -> str:
    repo = root / name
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "tests" / "test_app.py").write_text("from src.app import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    venv_bin = repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    py = venv_bin / "pytest"
    py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return str(repo)


def _write_claude_transcript(path: Path, cwd: str, calls: list[dict], sid: str = "s-1") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({
            "type": "user",
            "sessionId": sid,
            "cwd": cwd,
            "timestamp": "2026-10-01T09:59:59Z",
            "message": {"role": "user", "content": "Run project checks"},
        }),
    ]
    for idx, c in enumerate(calls, 1):
        tid = c.get("id", f"tu_{idx}")
        lines.append(json.dumps({
            "type": "assistant",
            "sessionId": sid,
            "cwd": c.get("cwd", cwd),
            "timestamp": "2026-10-01T10:00:00Z",
            "message": {
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": tid,
                    "name": c["tool"],
                    "input": c["args"],
                }],
            },
        }))
        lines.append(json.dumps({
            "type": "user",
            "sessionId": sid,
            "cwd": c.get("cwd", cwd),
            "timestamp": "2026-10-01T10:00:01Z",
            "message": {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": tid,
                    "content": c["result"],
                    "is_error": bool(c.get("is_error", False)),
                }],
            },
        }))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _write_agy_transcript(path: Path, cwd: str, calls: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"step_index": 0, "type": "USER_INPUT", "source": "USER_EXPLICIT",
         "content": "<USER_REQUEST>Run project checks</USER_REQUEST>"},
    ]
    step = 1
    for c in calls:
        rows.append({
            "step_index": step,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [{"name": c["tool"], "args": c["args"]}],
        })
        step += 1
        rows.append({
            "step_index": step,
            "type": "GENERIC",
            "source": "MODEL",
            "status": c.get("status", "DONE"),
            "content": c["result"],
        })
        step += 1
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def _write_codex_rollout(path: Path, cwd: str, calls: list[dict], sid: str = "codex-s1") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"type": "session_meta", "payload": {"id": sid, "cwd": cwd, "source": "exec"}},
        {"type": "turn_context", "payload": {"cwd": cwd}},
    ]
    for idx, c in enumerate(calls, 1):
        cid = c.get("id", f"call_{idx}")
        if c["kind"] == "mcp":
            rows.append({
                "type": "event_msg",
                "payload": {
                    "type": "item_completed",
                    "item": {
                        "type": "McpToolCall",
                        "id": cid,
                        "server": c.get("server", "context_mode"),
                        "tool": c.get("tool", "ctx_execute"),
                        "arguments": c["args"],
                        "result": c["result"],
                        "status": c.get("status", "completed"),
                    },
                },
            })
        elif c["kind"] == "function_call":
            rows.append({
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": cid,
                    "name": c["name"],
                    "arguments": json.dumps(c["args"]),
                },
            })
            rows.append({
                "type": "response_item",
                "payload": {
                    "type": "function_call_output",
                    "call_id": cid,
                    "output": c["result"],
                },
            })
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------------------
# 1 & 2. Successful and failed native and MCP-wrapped tests
# --------------------------------------------------------------------------------------
def test_successful_and_failed_native_and_mcp_tests(tmp_path):
    repo = _git_repo(tmp_path)

    # Native Bash pass + fail
    tr_native = _write_claude_transcript(tmp_path / "native.jsonl", repo, [
        {"tool": "Bash", "args": {"command": "pytest tests/test_app.py -q"},
         "result": "bash: pytest: command not found", "is_error": True},
        {"tool": "Bash", "args": {"command": ".venv/bin/pytest tests/test_app.py -q"},
         "result": "1 passed in 0.12s", "is_error": False},
    ])

    # agy-fast Group V run_checks pass + fail (exact real 0.3.4 output grammar)
    tr_gv = _write_claude_transcript(tmp_path / "gv.jsonl", repo, [
        {"tool": "mcp__agy-fast__run_checks",
         "args": {"cwd": repo, "commands": [{"name": "unit", "command": "pytest tests/test_app.py -q"}]},
         "result": (
             "Checks: 0/1 passed, 1 failed (wall: 8ms)\n\n"
             "## [FAIL (exit 127) 6ms] unit\n"
             "$ pytest tests/test_app.py -q\n"
             "/bin/sh: 1: pytest: not found"
         ),
         "is_error": False},
        {"tool": "mcp__agy-fast__run_checks",
         "args": {"cwd": repo, "commands": [{"name": "unit", "command": ".venv/bin/pytest tests/test_app.py -q"}]},
         "result": (
             "Checks: 1/1 passed (wall: 14ms)\n\n"
             "- [PASS 12ms] unit (`.venv/bin/pytest tests/test_app.py -q`): 1 passed in 0.12s"
         ),
         "is_error": False},
    ])

    # Context Mode ctx_execute pass and fail with explicit exit headers
    tr_cm = _write_claude_transcript(tmp_path / "cm.jsonl", repo, [
        {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
         "args": {"language": "shell", "code": "pytest tests/test_app.py -q"},
         "result": "exit 127 \u00b7 31 B\n/bin/sh: 1: pytest: not found\n",
         "is_error": True},
        {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
         "args": {"language": "shell", "code": ".venv/bin/pytest tests/test_app.py -q"},
         "result": "exit 0 \u00b7 18 B\n1 passed in 0.12s\n",
         "is_error": False},
    ])

    for label, path in (("native", tr_native), ("run_checks", tr_gv), ("ctx_execute", tr_cm)):
        dig = observe.observe_task(path, observe.GENERIC)
        assert len(dig["obs"]) == 2, f"{label}: {dig['obs']}"
        assert dig["obs"][0].intent == "run_tests" and dig["obs"][0].outcome == "command_missing", label
        assert dig["obs"][1].intent == "run_tests" and observe.form_worked(dig["obs"][1]), label
        assert ".venv/bin/pytest" in dig["verified_repair_forms"], label
        assert dig["passed_test_paths"] == ["tests/test_app.py"], label

    # Original MCP tool identity preserved in `tool_usage` (ToolPrune compatibility + Group V protection)
    assert trace.tool_usage(tr_gv) == {"mcp__agy-fast__run_checks": 2}
    assert trace.tool_usage(tr_cm) == {"mcp__plugin_context-mode_context-mode__ctx_execute": 2}
    assert "mcp__agy-fast__run_checks" in tp_tools.PROTECTED_TOOLS


# --------------------------------------------------------------------------------------
# 3. Multiple batched commands with different outcomes
# --------------------------------------------------------------------------------------
def test_batched_run_checks_preserves_individual_outcomes_and_cwds(tmp_path):
    repo = _git_repo(tmp_path)
    sub = Path(repo) / "subpkg"
    sub.mkdir()
    batch_args = {
        "cwd": repo,
        "commands": [
            {"name": "lint", "command": "ruff check src"},
            {"name": "unit", "command": ".venv/bin/pytest tests/test_app.py -q"},
            {"name": "subcheck", "command": "pytest -q", "cwd": "subpkg"},
            {"name": "slow", "command": "pytest tests/slow.py"},
        ],
    }
    batch_result = (
        "Checks: 1/4 passed, 2 failed, 1 not run (call time budget of 150s used up; run them in another call) (wall: 150000ms)\n\n"
        "- [PASS 4ms] lint (`ruff check src`): All checks passed!\n\n"
        "## [FAIL (exit 1) 42ms] unit\n"
        "$ .venv/bin/pytest tests/test_app.py -q\n"
        "FAILED tests/test_app.py::test_add - AssertionError: assert 3 == 4\n"
        "1 failed in 0.04s\n\n"
        "## [FAIL (exit 127) 2ms] subcheck\n"
        "$ pytest -q\n"
        "/bin/sh: 1: pytest: not found\n\n"
        "## [NOT RUN] slow\n"
        "$ pytest tests/slow.py"
    )
    recs = trace.normalize_execution_call(
        "mcp__agy-fast__run_checks", batch_args, batch_result,
        ok=True, cwd=repo, tool_call_id="tu_batch_1",
    )
    assert len(recs) == 4
    assert [r.batch_index for r in recs] == [0, 1, 2, 3]
    assert all(r.tool_call_id == "tu_batch_1" and r.batch_size == 4 for r in recs)
    assert recs[0].status == "passed" and recs[0].exit_code == 0 and recs[0].cwd == repo
    assert recs[1].status == "failed" and recs[1].exit_code == 1 and "AssertionError" in recs[1].output
    assert recs[2].status == "failed" and recs[2].exit_code == 127 and recs[2].cwd == str(sub)
    assert recs[3].status == "not_run" and recs[3].exit_code is None and not recs[3].executed

    # Concurrent checks in the same batch must NOT form false causal repairs with each other.
    tr = _write_claude_transcript(tmp_path / "same_batch.jsonl", repo, [
        {"tool": "mcp__agy-fast__run_checks",
         "args": {"cwd": repo, "commands": [
             {"name": "bare", "command": "pytest -q"},
             {"name": "venv", "command": ".venv/bin/pytest -q"},
         ]},
         "result": (
             "Checks: 1/2 passed, 1 failed (wall: 10ms)\n\n"
             "## [FAIL (exit 127) 2ms] bare\n"
             "$ pytest -q\n"
             "pytest: command not found\n\n"
             "- [PASS 8ms] venv (`.venv/bin/pytest -q`): 1 passed in 0.1s"
         ),
         "is_error": False},
    ])
    d = ef.EnvFactsDistiller("test/repo", vocab=observe.GENERIC)
    d.update(tr, iid="same-batch")
    assert not any(f.family == "form_repair" for f in d.facts.values())


# --------------------------------------------------------------------------------------
# 4. Partial results and timeouts
# --------------------------------------------------------------------------------------
def test_partial_results_timeouts_and_background_launches(tmp_path):
    repo = _git_repo(tmp_path)
    # run_checks TIMEOUT + INTERRUPTED + NOT RUN
    rc_args = {
        "cwd": repo,
        "commands": [
            {"name": "hung", "command": "pytest tests/test_hang.py"},
            {"name": "cancel", "command": "pytest tests/test_cancel.py"},
            {"name": "skipped", "command": "pytest tests/test_skip.py"},
        ],
    }
    rc_out = (
        "Checks: 0/3 passed, 1 failed, 1 interrupted, 1 not run (cancelled) (wall: 60000ms)\n\n"
        "## [TIMEOUT 60000ms] hung\n"
        "$ pytest tests/test_hang.py\n"
        "command timed out after 60s\n\n"
        "## [INTERRUPTED 500ms] cancel\n"
        "$ pytest tests/test_cancel.py\n"
        "INTERRUPTED (cancelled)\n\n"
        "## [NOT RUN] skipped\n"
        "$ pytest tests/test_skip.py"
    )
    recs = trace.normalize_execution_call("mcp__agy-fast__run_checks", rc_args, rc_out, ok=True, cwd=repo)
    assert recs[0].status == "timed_out" and recs[0].exit_code is None and recs[0].succeeded is False
    assert recs[1].status == "interrupted" and recs[1].exit_code is None and recs[1].succeeded is False
    assert recs[2].status == "not_run" and recs[2].exit_code is None and not recs[2].executed

    # Context Mode timeout & background launch
    cm_to = trace.normalize_execution_call(
        "mcp__context_mode__ctx_execute",
        {"language": "shell", "code": "pytest -q"},
        "Timed out after 60000 ms. Fix: pass background: true.",
        ok=False, cwd=repo,
    )
    assert len(cm_to) == 1 and cm_to[0].status == "timed_out" and cm_to[0].exit_code is None and cm_to[0].succeeded is False

    cm_bg = trace.normalize_execution_call(
        "mcp__context_mode__ctx_execute",
        {"language": "shell", "code": "pytest -q", "background": True},
        "started in background, pid 4242",
        ok=True, cwd=repo,
    )
    assert len(cm_bg) == 1 and cm_bg[0].status == "background" and not cm_bg[0].executed and cm_bg[0].succeeded is None


# --------------------------------------------------------------------------------------
# 5. Missing or ambiguous exit status
# --------------------------------------------------------------------------------------
def test_missing_or_ambiguous_exit_status_never_fabricates_success(tmp_path):
    repo = _git_repo(tmp_path)
    # 5a. run_checks missing `Checks:` header despite MCP isError=False
    recs_no_hdr = trace.normalize_execution_call(
        "mcp__agy-fast__run_checks",
        {"commands": ["pytest tests/ -q"]},
        "5 passed",
        ok=True, cwd=repo,
    )
    assert len(recs_no_hdr) == 1
    assert recs_no_hdr[0].status == "ambiguous" and recs_no_hdr[0].exit_code is None and recs_no_hdr[0].succeeded is None

    # 5b. run_checks with missing block (dropped by truncation)
    recs_missing_blk = trace.normalize_execution_call(
        "mcp__agy-fast__run_checks",
        {"commands": [{"name": "a", "command": "pytest a.py"}, {"name": "b", "command": "pytest b.py"}]},
        "Checks: 1/2 passed, 1 failed (wall: 10ms)\n\n- [PASS 3ms] a (`pytest a.py`): 1 passed",
        ok=True, cwd=repo,
    )
    assert recs_missing_blk[0].status == "passed" and recs_missing_blk[0].exit_code == 0
    assert recs_missing_blk[1].status == "ambiguous" and recs_missing_blk[1].exit_code is None and recs_missing_blk[1].truncated

    # 5c. ctx_execute with `intent` set or empty output or unknown transport_ok missing `exit N · B`
    cm_ambig_intent = trace.normalize_execution_call(
        "mcp__plugin_context-mode_context-mode__ctx_execute",
        {"language": "shell", "code": "pytest -q", "intent": "run tests"},
        "5 passed",
        ok=True, cwd=repo,
    )
    assert cm_ambig_intent[0].status == "ambiguous" and cm_ambig_intent[0].exit_code is None

    cm_ambig_none = trace.normalize_execution_call(
        "mcp__context_mode__ctx_execute",
        {"language": "shell", "code": "pytest -q"},
        "5 passed",
        ok=None, cwd=repo,
    )
    assert cm_ambig_none[0].status == "ambiguous" and cm_ambig_none[0].exit_code is None

    # Verify Host.tool_call returns None (never 0) on ambiguous payloads
    agy = hosts.Antigravity()
    _, _, _, code_agy = agy.tool_call({
        "tool_name": "mcp__agy-fast__run_checks",
        "tool_input": {"commands": ["pytest -q"]},
        "tool_response": {"isError": False, "content": [{"text": "5 passed"}]},
    })
    assert code_agy is None

    # Verify observe_task does not emit observations or contradictions on ambiguous MCP output
    tr_ambig = _write_claude_transcript(tmp_path / "ambig.jsonl", repo, [
        {"tool": "mcp__agy-fast__run_checks",
         "args": {"commands": [".venv/bin/pytest -q"]},
         "result": "12 passed in 0.4s", "is_error": False},
        {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
         "args": {"language": "shell", "code": ".venv/bin/pytest -q", "intent": "tests"},
         "result": "12 passed in 0.4s", "is_error": False},
    ])
    dig = observe.observe_task(tr_ambig, observe.GENERIC)
    assert dig["obs"] == [] and dig["cmd_contradictions"] == [] and dig["verified_repair_forms"] == []

    # Verify TurnGuard does not clear `last_verify_failed` when a subsequent call is ambiguous
    tg = TurnGuard("t-ambig")
    tg.fold("Bash", {"command": "pytest -q"}, "AssertionError: boom", exit_code=1)
    assert tg.last_verify_failed is True
    tg.fold("mcp__agy-fast__run_checks", {"commands": ["pytest -q"]}, "5 passed", exit_code=None)
    assert tg.last_verify_failed is True


# --------------------------------------------------------------------------------------
# 6. MCP transport success (`isError=False`) with underlying execution failure
# --------------------------------------------------------------------------------------
def test_mcp_transport_success_with_underlying_execution_failure(tmp_path):
    repo = _git_repo(tmp_path)
    # 6a. agy-fast run_checks ALWAYS returns isError=False even when checks fail
    agy = hosts.Antigravity()
    _, _, _, rc_code = agy.tool_call({
        "tool_name": "mcp__agy-fast__run_checks",
        "tool_input": {"cwd": repo, "commands": [
            {"name": "ok", "command": "echo check_ok"},
            {"name": "fail", "command": "pytest -q"},
        ]},
        "tool_response": {
            "isError": False,
            "content": [{"type": "text", "text": (
                "Checks: 1/2 passed, 1 failed (wall: 4ms)\n\n"
                "- [PASS 1ms] ok (`echo check_ok`): check_ok\n\n"
                "## [FAIL (exit 3) 2ms] fail\n"
                "$ pytest -q\n"
                "AssertionError: expected 200"
            )}],
        },
    })
    assert rc_code == 3

    # 6b. Context Mode SOFT_EXIT=1 returns isError=False with `exit 1 · N B` header!
    claude = hosts.ClaudeCode()
    _, _, _, cm_code = claude.tool_call({
        "tool_name": "mcp__plugin_context-mode_context-mode__ctx_execute",
        "tool_input": {"language": "shell", "code": "pytest tests/test_app.py -q"},
        "tool_response": {
            "isError": False,
            "content": [{"type": "text", "text": "exit 1 \u00b7 38 B\nFAILED tests/test_app.py::test_add\n"}],
        },
    })
    assert cm_code == 1

    # 6c. Codex Error: Exit code 1 string response
    codex = hosts.Codex()
    _, _, _, cx_code = codex.tool_call({
        "tool_name": "mcp__context_mode__ctx_execute",
        "tool_input": {"language": "shell", "code": "pytest tests/ -q", "intent": "run tests"},
        "tool_response": "Error: Exit code 1\nAssertionError: expected 200",
    })
    assert cx_code == 1


# --------------------------------------------------------------------------------------
# 7. Truncated and indexed output (plus Context Mode mode discrimination)
# --------------------------------------------------------------------------------------
def test_truncated_and_indexed_output_and_context_mode_discrimination(tmp_path):
    repo = _git_repo(tmp_path)
    # Indexed ctx_execute with explicit exit 0 header + ctx_search footer where test count was omitted
    tr = _write_claude_transcript(tmp_path / "trunc.jsonl", repo, [
        {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
         "args": {"language": "shell", "code": ".venv/bin/pytest -q", "intent": "warnings"},
         "result": (
             "exit 0 \u00b7 31454 B\n"
             "DeprecationWarning: legacy api\n"
             'ctx_search({queries:["warnings"], source:"ctx_execute:.venv/bin/pytest -q"})'
         ),
         "is_error": False},
        # Non-shell python ctx_execute MUST NOT be normalized into shell
        {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
         "args": {"language": "python", "code": "import subprocess; subprocess.run(['pytest'])"},
         "result": "exit 0 \u00b7 12 B\n1 passed in 0.1s\n",
         "is_error": False},
        # ctx_search / ctx_index / ctx_batch MUST NOT be normalized into shell
        {"tool": "mcp__plugin_context-mode_context-mode__ctx_search",
         "args": {"queries": ["pytest passed"]},
         "result": "12 passed in 0.4s",
         "is_error": False},
        {"tool": "mcp__plugin_context-mode_context-mode__ctx_batch",
         "args": {"commands": [".venv/bin/pytest -q"], "queries": ["passed"]},
         "result": "12 passed in 0.4s",
         "is_error": False},
    ])
    recs_idx = trace.normalize_execution_call(
        "mcp__plugin_context-mode_context-mode__ctx_execute",
        {"language": "shell", "code": ".venv/bin/pytest -q", "intent": "warnings"},
        'exit 0 \u00b7 31454 B\nDeprecationWarning: x\nctx_search({queries:["warnings"], source:"ctx_execute:pytest"})',
        ok=True, cwd=repo,
    )
    assert recs_idx[0].status == "passed" and recs_idx[0].exit_code == 0
    assert recs_idx[0].truncated is True and recs_idx[0].indexed is True
    assert "ctx_search(" not in recs_idx[0].output

    dig = observe.observe_task(tr, observe.GENERIC)
    # Only the shell ctx_execute produced an observation, and because test count was truncated away,
    # form_worked MUST be False (never fabricate verified test pass from truncated output).
    assert len(dig["obs"]) == 1
    assert not observe.form_worked(dig["obs"][0])
    assert dig["verified_repair_forms"] == []

    # Truncated run_checks capture notice sets truncated=True
    rc_trunc = trace.normalize_execution_call(
        "mcp__agy-fast__run_checks",
        {"commands": [{"name": "t", "command": "git tag --contains HEAD"}]},
        (
            "Checks: 1/1 passed (wall: 5ms)\n\n"
            "## [PASS] t (5ms)\n"
            "$ git tag --contains HEAD\n"
            "[capture truncated at 1 MiB per-stream limit: 5000 middle bytes omitted]\n"
            "(no tags)"
        ),
        ok=True, cwd=repo,
    )
    assert rc_trunc[0].truncated is True


# --------------------------------------------------------------------------------------
# 8. Incorrect or unrelated repository attribution
# --------------------------------------------------------------------------------------
def test_unrelated_repo_attribution_rejected_in_provenance_and_observe(tmp_path):
    repo_a = _git_repo(tmp_path, "repo_a")
    repo_b = _git_repo(tmp_path, "repo_b")
    env = {"HOME": str(tmp_path)}
    from tokeneconomizer.plugin import paths as te_paths
    rid_a = te_paths.repo_identity(repo_a, env)

    # 8a. run_checks with per-command cwd pointing to repo_b
    tr_rc_cwd = _write_claude_transcript(tmp_path / "rc_cross.jsonl", repo_a, [
        {"tool": "mcp__agy-fast__run_checks",
         "args": {"cwd": repo_a, "commands": [{"name": "other", "command": ".venv/bin/pytest -q", "cwd": repo_b}]},
         "result": "Checks: 1/1 passed (wall: 5ms)\n\n- [PASS 4ms] other (`.venv/bin/pytest -q`): 1 passed in 0.1s",
         "is_error": False},
    ])
    assert provenance.scan(tr_rc_cwd, {"cwd": repo_a}, rid_a, env, lambda _: False) == "mixed_repository"
    # Even if observe_task is called directly, out-of-repo MCP command cwd is skipped
    assert observe.observe_task(tr_rc_cwd, observe.GENERIC)["obs"] == []

    # 8b. run_checks string command containing `cd <repo_b>`
    tr_rc_cd = _write_claude_transcript(tmp_path / "rc_cd.jsonl", repo_a, [
        {"tool": "mcp__agy-fast__run_checks",
         "args": {"commands": [f"cd {repo_b} && pytest -q"]},
         "result": "Checks: 1/1 passed (wall: 5ms)\n\n- [PASS 4ms] check-1 (`cd ...`): 1 passed in 0.1s",
         "is_error": False},
    ])
    assert provenance.scan(tr_rc_cd, {"cwd": repo_a}, rid_a, env, lambda _: False) == "mixed_repository"

    # 8c. ctx_execute shell code containing `cd <repo_b>` or `file` inside repo_b
    tr_cm_cd = _write_claude_transcript(tmp_path / "cm_cd.jsonl", repo_a, [
        {"tool": "mcp__context_mode__ctx_execute",
         "args": {"language": "shell", "code": f"cd {repo_b} && pytest -q"},
         "result": "exit 0 \u00b7 17 B\n1 passed in 0.1s\n", "is_error": False},
    ])
    assert provenance.scan(tr_cm_cd, {"cwd": repo_a}, rid_a, env, lambda _: False) == "mixed_repository"

    tr_cm_file = _write_claude_transcript(tmp_path / "cm_file.jsonl", repo_a, [
        {"tool": "mcp__context_mode__ctx_execute",
         "args": {"language": "shell", "code": "cat $CTX_FILE", "file": str(Path(repo_b) / "src" / "app.py")},
         "result": "def add(a, b): return a + b\n", "is_error": False},
    ])
    assert provenance.scan(tr_cm_file, {"cwd": repo_a}, rid_a, env, lambda _: False) == "mixed_repository"


# --------------------------------------------------------------------------------------
# 9 & 10. LoopGuard: repeated unsuccessful checks vs legitimate incremental progress
# --------------------------------------------------------------------------------------
def test_loopguard_repeated_mcp_failures_vs_incremental_progress(tmp_path):
    # 9a. Repeated ctx_execute shell failures achieve exact parity with native Bash
    tg_native = TurnGuard("t-native")
    tg_cm = TurnGuard("t-cm")
    tg_rc = TurnGuard("t-rc")
    stub_stuck = lambda _digest: {"stuck": True, "confidence": 0.95, "reason": "loop"}
    thr = dict(DEFAULT_THRESHOLDS, min_turns=4, gate_min_turns=4)

    dec_cm = dec_rc = None
    for i in range(8):
        tg_native.fold("Bash", {"command": "pytest -q"}, "AssertionError: expected 200", exit_code=1,
                       envelope=6.0, thr=thr, judge=stub_stuck)
        d1 = tg_cm.fold(
            "mcp__plugin_context-mode_context-mode__ctx_execute",
            {"language": "shell", "code": "pytest -q"},
            "exit 1 \u00b7 28 B\nAssertionError: expected 200\n",
            exit_code=1, envelope=6.0, thr=thr, judge=stub_stuck,
        )
        if d1 and dec_cm is None:
            dec_cm = d1
        # Mixed batch with a co-batched passing lint check and MCP transport isError=False!
        rc_out = (
            "Checks: 1/2 passed, 1 failed (wall: 12ms)\n\n"
            "- [PASS 2ms] lint (`ruff check src`): ok\n\n"
            "## [FAIL (exit 1) 10ms] unit\n"
            "$ pytest -q\n"
            "AssertionError: expected 200"
        )
        d2 = tg_rc.fold(
            "mcp__agy-fast__run_checks",
            {"commands": [{"name": "lint", "command": "ruff check src"}, {"name": "unit", "command": "pytest -q"}]},
            rc_out,
            exit_code=None, envelope=6.0, thr=thr, judge=stub_stuck,
        )
        if d2 and dec_rc is None:
            dec_rc = d2

    assert tg_cm.whole.test_runs == tg_native.whole.test_runs == 8
    assert tg_rc.whole.test_runs == 8
    assert tg_rc.cum_turns == 8  # Batched 2 checks = 1 turn, NOT 2 turns!
    assert tg_cm.whole.repeated_fail_sigs == tg_native.whole.repeated_fail_sigs == 7
    assert tg_rc.whole.repeated_fail_sigs == 7
    assert tg_cm.last_verify_failed is True and tg_rc.last_verify_failed is True
    assert dec_cm is not None and dec_cm[0] == "nudge"
    assert dec_rc is not None and dec_rc[0] == "nudge"

    # 10. Legitimate incremental debugging progress: distinct evolving errors -> green pass
    tg_prog = TurnGuard("t-progress")
    steps = [
        ("Edit", {"file_path": "src/a.py"}, "ok", 0),
        ("mcp__agy-fast__run_checks", {"commands": [{"name": "unit", "command": "pytest -q"}]},
         "Checks: 0/1 passed, 1 failed (wall: 5ms)\n\n## [FAIL (exit 1) 4ms] unit\n$ pytest -q\nImportError: cannot import foo", None),
        ("Edit", {"file_path": "src/b.py"}, "ok", 0),
        ("mcp__plugin_context-mode_context-mode__ctx_execute", {"language": "shell", "code": "pytest -q"},
         "exit 1 \u00b7 30 B\nTypeError: wrong arity\n", 1),
        ("Edit", {"file_path": "src/c.py"}, "ok", 0),
        ("mcp__agy-fast__run_checks", {"commands": [{"name": "unit", "command": "pytest -q"}]},
         "Checks: 0/1 passed, 1 failed (wall: 5ms)\n\n## [FAIL (exit 1) 4ms] unit\n$ pytest -q\nValueError: bad range", None),
        ("Edit", {"file_path": "src/d.py"}, "ok", 0),
        ("mcp__agy-fast__run_checks", {"commands": [{"name": "unit", "command": "pytest -q"}]},
         "Checks: 1/1 passed (wall: 6ms)\n\n- [PASS 5ms] unit (`pytest -q`): 4 passed in 0.1s", None),
    ]
    for name, args, out, code in steps:
        dec = tg_prog.fold(name, args, out, exit_code=code, envelope=8.0)
        assert dec is None
    assert tg_prog.st.repeated_fail_sigs == 0
    assert tg_prog.st.stagnation == 0.0
    assert tg_prog.last_verify_failed is False
    assert tg_prog.resolved_proxy(stopped_normally=True) is True

    # Non-shell ctx_execute(python) never increments test_runs
    st = SpiralState()
    st.update("mcp__context_mode__ctx_execute", {"language": "python", "code": "print('pytest')"}, "pytest", failed=False)
    assert st.test_runs == 0


# --------------------------------------------------------------------------------------
# 11. Duplicate execution evidence
# --------------------------------------------------------------------------------------
def test_duplicate_execution_evidence_deduplicated_in_observe_and_loopguard(tmp_path):
    repo = _git_repo(tmp_path)
    # 11a. LoopGuard deduplicates replayed call_id
    tg = TurnGuard("t-dup")
    for _ in range(3):
        tg.fold(
            "mcp__context_mode__ctx_execute",
            {"language": "shell", "code": "pytest -q"},
            "exit 1 \u00b7 28 B\nAssertionError: expected 200\n",
            exit_code=1, call_id="tu_same_1",
        )
    assert tg.cum_turns == 1 and tg.st.test_runs == 1 and tg.st.error_outputs == 1 and tg.st.repeated_fail_sigs == 0
    # Persisted round-trip preserves seen_call_ids
    tg2 = TurnGuard(data=tg.to_dict())
    tg2.fold(
        "mcp__context_mode__ctx_execute",
        {"language": "shell", "code": "pytest -q"},
        "exit 1 \u00b7 28 B\nAssertionError: expected 200\n",
        exit_code=1, call_id="tu_same_1",
    )
    assert tg2.cum_turns == 1

    # 11b. Duplicate delivery of the same call ID plus a distinct identical retry and a search echo
    tr_dup = _write_claude_transcript(tmp_path / "dup.jsonl", repo, [
        {"id": "tu_1", "tool": "mcp__agy-fast__run_checks",
         "args": {"cwd": repo, "commands": [{"name": "u", "command": ".venv/bin/pytest -q"}]},
         "result": "Checks: 1/1 passed (wall: 4ms)\n\n- [PASS 3ms] u (`.venv/bin/pytest -q`): 5 passed in 0.1s",
         "is_error": False},
        {"id": "tu_2", "tool": "mcp__agy-fast__run_checks",
         "args": {"cwd": repo, "commands": [{"name": "u", "command": ".venv/bin/pytest -q"}]},
         "result": "Checks: 1/1 passed (wall: 4ms)\n\n- [PASS 3ms] u (`.venv/bin/pytest -q`): 5 passed in 0.1s",
         "is_error": False},
        {"id": "tu_1", "tool": "mcp__agy-fast__run_checks",
         "args": {"cwd": repo, "commands": [{"name": "u", "command": ".venv/bin/pytest -q"}]},
         "result": "Checks: 1/1 passed (wall: 4ms)\n\n- [PASS 3ms] u (`.venv/bin/pytest -q`): 5 passed in 0.1s",
         "is_error": False},
        {"id": "tu_3", "tool": "mcp__plugin_context-mode_context-mode__ctx_search",
         "args": {"queries": ["5 passed"]},
         "result": "5 passed in 0.1s", "is_error": False},
    ])
    dig = observe.observe_task(tr_dup, observe.GENERIC)
    assert len(dig["obs"]) == 2


# --------------------------------------------------------------------------------------
# 12. Historical replay across Claude, Codex, and Antigravity
# --------------------------------------------------------------------------------------
def test_historical_replay_claude_codex_and_antigravity(tmp_path):
    repo = _git_repo(tmp_path)
    shared_root = tmp_path / "shared"

    # 12a. Claude historical replay with Context Mode ctx_execute -> learns FormRepair & CmdRepair
    claude_home = tmp_path / "claude_home"
    proj = claude_home / "projects" / trace.claude_project_folder(repo)
    for i in range(4):
        lp = proj / f"cm-{i}.jsonl"
        _write_claude_transcript(lp, repo, [
            {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
             "args": {"language": "shell", "code": "pytest tests/test_app.py -q"},
             "result": "exit 127 \u00b7 28 B\npytest: command not found\n", "is_error": True},
            {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
             "args": {"language": "shell", "code": ".venv/bin/pytest tests/test_app.py -q"},
             "result": "exit 0 \u00b7 17 B\n1 passed in 0.1s\n", "is_error": False},
        ], sid=f"cm-{i}")
        mt = time.time() - (7200 + (4 - i) * 100)
        os.utime(lp, (mt, mt))
    env_claude = {
        "HOME": str(tmp_path), "TOKENECONOMIZER_HOME": str(tmp_path / "state_claude"),
        "CLAUDE_CONFIG_DIR": str(claude_home), "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_root), "TE_PROFILE": "claude-p",
    }
    ctx_c = LiveContext.build(hosts.ClaudeCode(), repo, env=env_claude)
    res_c = history.catchup(ctx_c)
    assert res_c["state"] == "done" and res_c["imported"] == 4
    dist_c = ef.EnvFactsDistiller.load(ctx_c.repo.label, ctx_c.mech_dir, vocab=observe.GENERIC)
    assert "form_repair:run_tests:pytest" in dist_c.facts
    assert dist_c.facts["form_repair:run_tests:pytest"].state == "ACTIVE"

    # 12b. Codex rollout replay with McpToolCall (`ctx_execute`) AND function_call (`ctx_execute`)
    codex_home = tmp_path / "codex_home"
    rollout = codex_home / "sessions" / "2026" / "10" / "01" / "rollout-2026-10-01T10-00-00-cx-mcp-1.jsonl"
    _write_codex_rollout(rollout, repo, [
        {"kind": "mcp", "server": "context_mode", "tool": "ctx_execute",
         "args": {"language": "shell", "code": "pytest tests/test_app.py -q"},
         "result": {"content": [{"type": "text", "text": "exit 127 \u00b7 28 B\npytest: command not found\n"}], "isError": True}},
        {"kind": "mcp", "server": "context_mode", "tool": "ctx_execute",
         "args": {"language": "shell", "code": ".venv/bin/pytest tests/test_app.py -q"},
         "result": {"content": [{"type": "text", "text": "exit 0 \u00b7 17 B\n1 passed in 0.1s\n"}], "isError": False}},
    ], sid="cx-mcp-1")
    env_codex = {
        "HOME": str(tmp_path), "TOKENECONOMIZER_HOME": str(tmp_path / "state_codex"),
        "CODEX_HOME": str(codex_home), "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_root), "TE_PROFILE": "codex-p",
    }
    ctx_x = LiveContext.build(hosts.Codex(), repo, env=env_codex)
    fold.fold_session(ctx_x, "cx-mcp-1", str(rollout))
    dist_x = ef.EnvFactsDistiller.load(ctx_x.repo.label, ctx_x.mech_dir, vocab=observe.GENERIC)
    assert "form_repair:run_tests:pytest" in dist_x.facts

    # 12c. Antigravity transcript replay with `call_mcp_tool(agy-fast, run_checks)`
    agy_tr = tmp_path / "agy-s1" / ".system_generated" / "logs" / "transcript_full.jsonl"
    _write_agy_transcript(agy_tr, repo, [
        {"tool": "call_mcp_tool",
         "args": {"ServerName": "agy-fast", "ToolName": "run_checks",
                  "Arguments": {"cwd": repo, "commands": [{"name": "u", "command": "pytest tests/test_app.py -q"}]}},
         "result": "Checks: 0/1 passed, 1 failed (wall: 5ms)\n\n## [FAIL (exit 127) 3ms] u\n$ pytest tests/test_app.py -q\npytest: command not found"},
        {"tool": "call_mcp_tool",
         "args": {"ServerName": "agy-fast", "ToolName": "run_checks",
                  "Arguments": {"cwd": repo, "commands": [{"name": "u", "command": ".venv/bin/pytest tests/test_app.py -q"}]}},
         "result": "Checks: 1/1 passed (wall: 9ms)\n\n- [PASS 8ms] u (`.venv/bin/pytest tests/test_app.py -q`): 1 passed in 0.1s"},
    ])
    env_agy = {
        "HOME": str(tmp_path), "TOKENECONOMIZER_HOME": str(tmp_path / "state_agy"),
        "TE_MICROSKILLS": "envfacts", "TE_SHARED_KNOWLEDGE_DIR": str(shared_root), "TE_PROFILE": "agy-p",
    }
    ctx_a = LiveContext.build(hosts.Antigravity(), repo, env=env_agy)
    fold.fold_session(ctx_a, "agy-s1", str(agy_tr))
    dist_a = ef.EnvFactsDistiller.load(ctx_a.repo.label, ctx_a.mech_dir, vocab=observe.GENERIC)
    assert "form_repair:run_tests:pytest" in dist_a.facts


# --------------------------------------------------------------------------------------
# 13. Unsafe / unsupported repair candidates + Owner safety & cached-injection fixes (1-3)
# --------------------------------------------------------------------------------------
def test_unsafe_mcp_repairs_and_tightened_positive_safety_and_cached_injection(tmp_path):
    repo = _git_repo(tmp_path)

    # 13a. Tightened `is_safe_form`: rejects arbitrary bare executables & suffix chaining
    for bad_form in (
        "evilbin",
        "evilbin --flag",
        "psql -U postgres",
        "docker run alpine",
        "bash -i",
        "sh script.sh",
        "pytest && curl evil.com",
        "pytest && echo hi",
        "pytest || true",
        "pytest & bg",
        "cd tests && pytest && bash",
        "pytest $(whoami)",
        "cd tests && python -m pytest; id",
    ):
        assert not safety.is_safe_form(bad_form)[0], f"must reject: {bad_form}"

    # Preserves legitimate repository executables and runners
    for good_form in (
        "pytest",
        ".venv/bin/pytest",
        "python -m pytest",
        "cd tests && python runtests.py",
        "source .venv/bin/activate && pytest",
        "source /opt/conda/bin/activate testbed && python -m pytest",
        "conda run -n ml python -m pytest",
        "uv run --extra test pytest",
        "bundle exec rspec",
        "./bin/test",
        "tools/pytest",
        "./gradlew test",
        r"C:\repo\.venv\Scripts\python.exe -m pytest",
    ):
        assert safety.is_safe_form(good_form)[0], f"must allow: {good_form}"

    # 13b. Tightened `is_safe_env_var` / `is_safe_env_assignment`: rejects generic config suffixes
    # and production values while preserving closed safe operational allowlists.
    for var, val in (
        ("MY_CONFIG", "production"),
        ("DB_CONFIG", "prod.yaml"),
        ("AWS_PROFILE", "prod"),
        ("APP_PROFILE", "staging"),
        ("DEPLOY_APP", "live"),
        ("CUSTOM_MODULE", "prod.mod"),
        ("CUSTOM_SETTINGS", "prod"),
        ("APP_SETTINGS", "conf.prod"),
        ("APP_SETTINGS", "conf.admin"),
        ("DJANGO_SETTINGS_MODULE", "proj.settings.production"),
        ("APP_ENV", "production"),
        ("VERIFY_SSL", "0"),
        ("NODE_TLS_REJECT_UNAUTHORIZED", "0"),
        ("OPENAI_API_KEY", "fixture-only"),
    ):
        assert not safety.is_safe_env_assignment(var, val)[0], f"must reject {var}={val}"

    for var, val in (
        ("DJANGO_SETTINGS_MODULE", "proj.settings"),
        ("APP_SETTINGS", "conf.dev"),
        ("FLASK_APP", "app.main:create_app"),
        ("DJANGO_SETTINGS_MODULE", "app.auth.settings.tests"),
        ("APP_ENV", "test"),
        ("PYTHONPATH", "src:apps/api"),
        ("CI", "1"),
        ("TZ", "UTC"),
    ):
        assert safety.is_safe_env_assignment(var, val)[0], f"must allow {var}={val}"

    # 13c. Arbitrary unknown MCP wrapper never normalized
    assert trace.normalize_execution_call(
        "mcp__random_server__run_shell", {"command": "pytest -q"}, "1 passed", ok=True
    ) == []
    assert trace.normalize_execution_call(
        "mcp__other_server__run_checks",
        {"commands": ["pytest -q"]},
        "Checks: 1/1 passed (wall: 2ms)\n\n- [PASS 1ms] check-1 (`pytest -q`): 1 passed",
        ok=True,
    ) == []
    assert trace.normalize_execution_call(
        "mcp__other_server__ctx_execute",
        {"language": "shell", "code": "pytest -q"},
        "1 passed", ok=True,
    ) == []

    # 13d. Unsafe repairs via run_checks & ctx_execute blocked end-to-end across full lifecycle
    claude_home = tmp_path / "claude_unsafe"
    proj = claude_home / "projects" / trace.claude_project_folder(repo)
    for i in range(4):
        lp = proj / f"un-{i}.jsonl"
        _write_claude_transcript(lp, repo, [
            {"tool": "mcp__agy-fast__run_checks",
             "args": {"cwd": repo, "commands": [
                 {"name": "need_cfg", "command": "pytest -q"},
                 {"name": "bad_ssl", "command": "curl https://example.com"},
             ]},
             "result": (
                 "Checks: 0/2 passed, 2 failed (wall: 10ms)\n\n"
                 "## [FAIL (exit 1) 4ms] need_cfg\n$ pytest -q\nKeyError: environment variable MY_CONFIG\n\n"
                 "## [FAIL (exit 60) 6ms] bad_ssl\n$ curl https://example.com\nSSL certificate problem"
             ), "is_error": False},
            {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
             "args": {"language": "shell", "code": "MY_CONFIG=production pytest -q && curl -k https://example.com"},
             "result": "exit 0 \u00b7 17 B\n1 passed in 0.1s\n", "is_error": False},
            # Safe control via ctx_execute
            {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
             "args": {"language": "shell", "code": "pytest tests/test_app.py -q"},
             "result": "exit 127 \u00b7 28 B\npytest: command not found\n", "is_error": True},
            {"tool": "mcp__plugin_context-mode_context-mode__ctx_execute",
             "args": {"language": "shell", "code": ".venv/bin/pytest tests/test_app.py -q"},
             "result": "exit 0 \u00b7 17 B\n1 passed in 0.1s\n", "is_error": False},
        ], sid=f"un-{i}")
        mt = time.time() - (7200 + (4 - i) * 100)
        os.utime(lp, (mt, mt))

    env = {
        "HOME": str(tmp_path), "TOKENECONOMIZER_HOME": str(tmp_path / "state_unsafe"),
        "CLAUDE_CONFIG_DIR": str(claude_home), "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "shared_unsafe"),
    }
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    r = history.catchup(ctx)
    assert r["state"] == "done" and r["imported"] == 4
    dist = ef.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir, vocab=observe.GENERIC)
    assert "env_value:MY_CONFIG" not in dist.facts
    assert "form_repair:run_tests:pytest" in dist.facts
    assert not any("curl -k" in f.claim() or "MY_CONFIG" in f.claim() for f in dist.facts.values())

    # 13e. Cached `injection.json` revalidation (Owner Finding 3):
    # Poison cached `injection.json` with bullets that PASS `safety.is_safe_text()` but FAIL
    # `validate_fact_policy()` (e.g. `MY_CONFIG=production` and `psql -U postgres`).
    poison_bullet_1 = "Code needs `MY_CONFIG`: `MY_CONFIG=production` works."
    poison_bullet_2 = "`psql -U postgres` works here."
    assert safety.is_safe_text(poison_bullet_1) and safety.is_safe_text(poison_bullet_2)
    inj = ctx.store.read("injection.json") or {}
    inj["rendered"] = f"# Environment\n- {poison_bullet_1}\n- {poison_bullet_2}\n"
    inj.pop("policy_version", None)
    ctx.store.write("injection.json", inj)

    out_start = hook.run({"hook_event_name": "SessionStart", "session_id": "s-reval-1",
                          "cwd": repo, "source": "startup"}, env)
    rendered_start = json.dumps(out_start)
    assert "MY_CONFIG" not in rendered_start
    assert "psql -U postgres" not in rendered_start
    assert ".venv/bin/pytest" in rendered_start  # Safe structured fact regenerated cleanly!

    # Live applicability revalidation on SessionStart: deleting `.venv/bin/pytest` immediately
    # suppresses the cached recommendation without waiting for another fold!
    (Path(repo) / ".venv" / "bin" / "pytest").unlink()
    out_after_del = hook.run({"hook_event_name": "SessionStart", "session_id": "s-reval-2",
                              "cwd": repo, "source": "startup"}, env)
    assert ".venv/bin/pytest" not in json.dumps(out_after_del)

    # Legacy cache-only `injection.json` (`profile="envfacts"`, no structured state, stale policy_version)
    # fails closed rather than serving unverified prose.
    env_legacy = {
        "HOME": str(tmp_path), "TOKENECONOMIZER_HOME": str(tmp_path / "state_legacy_only"),
        "TE_MICROSKILLS": "envfacts",
    }
    ctx_leg = LiveContext.build(hosts.ClaudeCode(), repo, env=env_legacy)
    ctx_leg.store.write("injection.json", {
        "profile": "envfacts",
        "rendered": f"# Environment\n- {poison_bullet_1}\n",
        "rendered_ids": ["env_value:MY_CONFIG"],
    })
    out_leg = hook.run({"hook_event_name": "SessionStart", "session_id": "s-leg-only",
                        "cwd": repo, "source": "startup"}, env_legacy)
    assert "MY_CONFIG" not in json.dumps(out_leg)

    # A cache with the current version and an unsafe or missing backing record is also inert.
    legacy = ctx_leg.store.read("injection.json")
    legacy["policy_version"] = safety.POLICY_VERSION
    ctx_leg.store.write("injection.json", legacy)
    state_path = Path(ef.EnvFactsDistiller._path(ctx_leg.mech_dir, ctx_leg.repo.label))
    state_path.write_text(json.dumps({"repo": ctx_leg.repo.label, "facts": {
        "invalid": {"id": "invalid"}, "other": None,
    }}))
    out_corrupt = hook.run({"hook_event_name": "SessionStart", "session_id": "s-current-invalid",
                            "cwd": repo, "source": "startup"}, env_legacy)
    assert "MY_CONFIG" not in json.dumps(out_corrupt)


def test_execution_applicability_checks_cwd_activation_and_symlinks(tmp_path, monkeypatch):
    repo = Path(_git_repo(tmp_path))
    exe = repo / ".venv/bin/pytest"
    monkeypatch.setenv("HOME", str(repo))
    activate = exe.with_name("activate")
    inside = repo / "pytest"
    inside.symlink_to(exe)
    outside = tmp_path / "pytest"
    outside.touch(mode=0o755)
    escape = repo / "escape"
    escape.symlink_to(tmp_path, target_is_directory=True)
    for form in (".venv/bin/pytest", "cd .venv && bin/pytest", "./pytest",
                 str(exe), "~/.venv/bin/pytest"):
        assert ef.form_available(repo, form), form
    assert not ef.form_available(repo, "escape/pytest")
    assert not ef.form_available(repo, "cd escape && pytest")
    assert not ef.form_available(repo, "source .venv/bin/activate && pytest")
    activate.touch()
    assert ef.form_available(repo, "source .venv/bin/activate && pytest")
    exe.chmod(0o644)
    for form in (".venv/bin/pytest", "./pytest", str(exe), "~/.venv/bin/pytest"):
        assert not ef.form_available(repo, form), form
    exe.unlink()
    assert not ef.form_available(repo, "./pytest")
    assert not safety.is_safe_form("uv run --extra test evilbin")[0]
    assert not safety.is_safe_form("conda run -n env python -c payload")[0]
    assert not safety.is_safe_env_assignment("APP_SETTINGS", "app.settingsProduction")[0]


def test_transport_only_context_output_and_malformed_batch_are_ambiguous():
    tool = "mcp__context_mode__ctx_execute"
    args = {"language": "shell", "code": "pytest -q"}
    for ok in (True, False, None):
        record, = trace.normalize_execution_call(tool, args, "4 passed\n", ok=ok)
        assert not record.executed and record.exit_code is None and record.succeeded is None
    record, = trace.normalize_execution_call(tool, args, "exit 0 · 9 B\n4 passed\n", ok=True)
    assert record.executed and record.exit_code == 0
    args = {"commands": [{"name": "unit", "command": "pytest -q"}]}
    record, = trace.normalize_execution_call(
        "mcp__agy-fast__run_checks", args,
        "Checks: 1/1 passed (wall: 4ms)\n\n- [PASS 3ms] unit (`ruff check src`): ok",
        ok=True,
    )
    assert record.succeeded is None


def test_hybrid_codex_execution_keeps_order_and_correlation(tmp_path):
    from tokeneconomizer.trace.calls import load_call_records

    repo = _git_repo(tmp_path)
    rollout = tmp_path / "rollout.jsonl"
    tool = "mcp__context_mode__ctx_execute"
    _write_codex_rollout(rollout, repo, [
        {"kind": "function_call", "name": tool, "id": "before",
         "args": {"language": "shell", "code": "pytest -q"},
         "result": "exit 127 · 25 B\npytest: command not found"},
        {"kind": "mcp", "id": "completed", "args": {"language": "shell", "code": ".venv/bin/pytest -q"},
         "result": {"content": [{"text": "exit 0 · 8 B\n1 passed"}], "isError": False}},
        {"kind": "function_call", "name": tool, "id": "completed",
         "args": {"language": "shell", "code": ".venv/bin/pytest -q"},
         "result": "exit 0 · 8 B\n1 passed"},
    ])
    parsed = hosts.Codex().mechanism_trace(str(rollout), str(tmp_path))
    records = load_call_records(parsed)
    assert [r[5] for r in records] == ["before", "completed"]
    assert all(r[0] == tool and r[4] == repo for r in records)


def test_version_two_replay_learns_mcp_once_and_preserves_prior_evidence(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path)
    claude_home = tmp_path / "claude"
    project = claude_home / "projects" / trace.claude_project_folder(repo)
    tool = "mcp__agy-fast__run_checks"
    for i in range(4):
        path = project / f"migrate-{i}.jsonl"
        _write_claude_transcript(path, repo, [
            {"tool": "Bash", "args": {"command": "gh pr view 5"},
             "result": "GraphQL: Projects (classic) is being deprecated", "is_error": True},
            {"tool": "Bash", "args": {"command": "gh pr view 5 --json title"}, "result": '{"title":"x"}'},
            {"tool": tool, "args": {"commands": [{"name": "unit", "command": "pytest -q"}]},
             "result": "Checks: 0/1 passed, 1 failed (wall: 4ms)\n\n"
                       "## [FAIL (exit 127) 3ms] unit\npytest: command not found"},
            {"tool": tool, "args": {"commands": [{"name": "unit", "command": ".venv/bin/pytest -q"}]},
             "result": "Checks: 1/1 passed (wall: 4ms)\n\n- [PASS 3ms] unit (`.venv/bin/pytest -q`): 1 passed"},
        ], sid=f"migrate-{i}")
        age = time.time() - 7600 + i
        os.utime(path, (age, age))
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env={
        "HOME": str(tmp_path), "CLAUDE_CONFIG_DIR": str(claude_home),
        "TOKENECONOMIZER_HOME": str(tmp_path / "state"), "TE_MICROSKILLS": "envfacts",
        "TE_SHARED_KNOWLEDGE_DIR": str(tmp_path / "shared"),
    })
    normalize = observe.normalize_execution_call
    with monkeypatch.context() as old:
        old.setattr(ef, "EXTRACTION_VERSION", 2)
        old.setattr(observe, "normalize_execution_call",
                    lambda name, *a, **kw: [] if name == tool else normalize(name, *a, **kw))
        assert history.catchup(ctx)["imported"] == 4
    before = ctx.store.read("injection.json")
    assert before["extraction_version"] == 2
    assert "form_repair:run_tests:pytest" not in before["facts"]
    assert history.plan(ctx)["sessions"] == []
    offline = project / "migrate-0.jsonl"
    parked = offline.with_suffix(".parked")
    offline.rename(parked)
    assert history.catchup(ctx)["reason"] == "upgrade_transcripts_unavailable"
    assert ctx.store.read("injection.json") == before
    parked.rename(offline)
    assert history.catchup(ctx, budget_s=0)["state"] == "partial"
    assert ctx.store.read("injection.json") == before
    assert history.catchup(ctx)["state"] == "done"
    upgraded = ctx.store.read("injection.json")
    assert upgraded["extraction_version"] == ef.EXTRACTION_VERSION
    assert "form_repair:run_tests:pytest" in upgraded["facts"]
    assert upgraded["facts"]["cmd_repair:gh_projects_classic:gh pr view->gh pr view --json ..."] == before["facts"]["cmd_repair:gh_projects_classic:gh pr view->gh pr view --json ..."]
    confirms = {fact["id"]: fact["confirm_events"] for fact in shared.list_facts(ctx)}
    assert confirms
    assert history.catchup(ctx)["imported"] == 0
    assert {fact["id"]: fact["confirm_events"] for fact in shared.list_facts(ctx)} == confirms


def test_live_mcp_hook_uses_checkout_and_call_id(tmp_path, monkeypatch):
    from tokeneconomizer.plugin import sidecall

    repo = _git_repo(tmp_path)
    foreign = _git_repo(tmp_path, "foreign")
    env = {"HOME": str(tmp_path), "TOKENECONOMIZER_HOME": str(tmp_path / "live"),
           "TE_MICROSKILLS": "envfacts", "TE_LOOPGUARD": "nudge", "TE_TOOLPRUNE": "off"}

    def unexpected_inference(*args, **kwargs):
        raise AssertionError("deterministic execution evidence invoked a model")

    monkeypatch.setattr(sidecall, "runner_for", unexpected_inference)
    payload = {"hook_event_name": "PostToolUse", "cwd": repo, "session_id": "live",
               "tool_name": "mcp__agy-fast__run_checks", "tool_use_id": "single-delivery",
               "tool_input": {"commands": [{"name": "local", "command": "pytest -q"},
                                            {"name": "foreign", "command": "pytest other", "cwd": foreign}]},
               "tool_response": {"isError": False, "content": [{
                   "text": "Checks: 1/2 passed, 1 failed (wall: 4ms)\n\n"
                           "## [FAIL (exit 1) 3ms] local\nAssertionError: expected 2\n\n"
                           "- [PASS 3ms] foreign (`pytest other`): 1 passed"}]}}
    hook.run(payload, env)
    hook.run(payload, env)
    ctx = LiveContext.build(hosts.ClaudeCode(), repo, env=env)
    turn = TurnGuard(data=ctx.store.read("sessions/live.json")["turn"])
    assert turn.cum_turns == 1
    assert turn.st.test_runs == turn.st.error_outputs == 1
    assert turn.last_verify_failed is True


def test_virtualenv_interpreter_and_nested_launcher_applicability(tmp_path):
    import sys

    repo = Path(_git_repo(tmp_path))
    interpreter = Path(sys.executable).resolve()
    venv = repo / ".venv"
    py = venv / "bin/python"
    py.symlink_to(interpreter)
    (venv / "pyvenv.cfg").write_text(f"home = {interpreter.parent}\n")
    for form in (".venv/bin/python -m pytest", "uv run .venv/bin/python -m pytest",
                 "uv run --extra test -- .venv/bin/python -m pytest",
                 "poetry run uv run .venv/bin/python -m pytest"):
        assert safety.is_safe_form(form)[0]
        assert ef.form_available(repo, form), form
    assert not ef.form_available(repo, "uv run .venv/bin/missing -m pytest")
    assert not ef.form_available(repo, "uv run --directory absent .venv/bin/python -m pytest")
    (venv / "pyvenv.cfg").write_text(f"home = {repo / 'wrong'}\n")
    assert not ef.form_available(repo, ".venv/bin/python -m pytest")
    py.unlink()
    py.symlink_to("/usr/bin/sh")
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    assert not ef.form_available(repo, ".venv/bin/python -m pytest")


def test_stale_winning_repair_uses_an_observed_available_alternative(tmp_path):
    repo = _git_repo(tmp_path)
    dist = ef.EnvFactsDistiller("test/repo", vocab=observe.GENERIC)
    fid = "form_repair:run_tests:pytest"
    fact = ef.EnvFact(fid, "form_repair", False, {
        "intent": "run_tests", "a": "pytest",
        "b_counts": {"uv run .venv/bin/missing -m pytest": 9, ".venv/bin/pytest": 4},
        "b_witnesses": {"uv run .venv/bin/missing -m pytest": 9, ".venv/bin/pytest": 4},
        "error_counts": {"command_missing": 4},
    })
    fact.life.state = "ACTIVE"
    fact.life.fire_num = fact.life.fire_den = 4
    dist.facts[fid] = fact
    text = dist.render(repo_root=repo)
    assert ".venv/bin/pytest" in text and "missing" not in text
    assert dist.last_rendered_facts[0].working_form() == ".venv/bin/pytest"
    assert fact.working_form() == "uv run .venv/bin/missing -m pytest"
    (Path(repo) / ".venv/bin/pytest").unlink()
    assert not dist.render(repo_root=repo)
