"""Tooling: generic evidence untooling + Codex-native capability untooling."""
import os

from tokeneconomizer.toolprune import ToolingStage
from tokeneconomizer.toolprune import codex as cu
from tokeneconomizer.config import ToolingConfig
from te_bench.adapters import SwebenchAdapter
from fixtures import write_codex_transcript


# ---- Codex-native capability untool controller ----

def test_codex_profile_task1_full_contract(tmp_path):
    p = cu.CodexUntoolProfile("pydata/xarray", str(tmp_path), fresh=True)
    sel = p.begin_task("x-1", problem_statement="fix concat")
    assert sel["audit"] is True                 # task 1 observes the complete contract
    assert sel["relay_capabilities"] == []       # nothing pruned yet
    assert "deferred_wait" in sel["core_capabilities"]


def test_codex_profile_never_prunes_core(tmp_path):
    p = cu.CodexUntoolProfile("pydata/xarray", str(tmp_path), fresh=True)
    # drive several tasks where nothing completes; deferred_wait must never be demoted.
    for i in range(6):
        sel = p.begin_task(f"x-{i}")
        assert "deferred_wait" not in sel["relay_capabilities"]
        usage = {"attempted": {}, "completed": {}, "failed": {}}
        p.observe(usage, resolved=True)
    assert "deferred_wait" not in p.state["current_pruned"]


def test_codex_profile_demotes_unused_web(tmp_path):
    p = cu.CodexUntoolProfile("pydata/xarray", str(tmp_path), fresh=True)
    # task 1 (audit) with web loaded-and-unused -> after observe, web becomes eligible.
    p.begin_task("x-1")
    p.observe({"attempted": {}, "completed": {}, "failed": {}}, resolved=True)
    sel2 = p.begin_task("x-2")
    # web needs only 1 unused exposure; it should now be in the pruned relay mask.
    assert "web" in sel2["relay_capabilities"]


def test_codex_profile_completed_use_protects(tmp_path):
    p = cu.CodexUntoolProfile("pydata/xarray", str(tmp_path), fresh=True)
    p.begin_task("x-1")
    # a completed web use permanently protects it.
    p.observe({"attempted": {"web": 1}, "completed": {"web": 1}, "failed": {}},
              resolved=True)
    assert "web" in p.state["ever_completed"]
    sel2 = p.begin_task("x-2")
    assert "web" not in sel2["relay_capabilities"]


def test_inspect_usage_counts_web(tmp_path):
    tr = str(tmp_path / "t.jsonl")
    write_codex_transcript(tr, [
        {"type": "web_search", "name": "web_search", "status": "failed"},
        {"type": "command_execution", "command": "pytest"}])
    usage = cu.inspect_usage(tr)
    assert usage["attempted"]["web"] >= 1
    assert usage["completed"]["web"] == 0        # failed status is not a completed use


# ---- Codex ToolingStage wiring ----

def test_tooling_stage_codex_mask(tmp_path):
    cfg = ToolingConfig(codex_untool=True)
    stage = ToolingStage(cfg, "codex", "agent",
                         adapter=SwebenchAdapter(), repo="pydata/xarray",
                         results_root=str(tmp_path), fresh=True)
    task = {"instance_id": "x-1", "problem_statement": "fix"}
    mask = stage.build_tools(task, 0)
    assert mask == []                            # task 1 = full contract
    rd = str(tmp_path / "run"); os.makedirs(rd)
    write_codex_transcript(os.path.join(rd, "transcript.jsonl"),
                           [{"type": "command_execution", "command": "pytest"}])
    srow = {"resolved": True}
    stage.after_task(task, {}, rd, srow)
    assert srow["codex_untool_active"] is True
    assert srow["codex_untool_profile"] == cu.PROFILE_VERSION


# ---- generic evidence untooling ----

class _StubAdapter:
    """Minimal adapter: fixed catalog, no tool used, protects nothing."""
    name = "stub"
    def tool_usage(self, path):
        return {}
    def protected_tools(self):
        return frozenset()
    def parse_catalog(self, run_dir_path, agent):
        return {"web_fetch": "fetch a url", "ask_user": "ask the human"}


def test_evidence_untool_drops_after_streak(tmp_path):
    cfg = ToolingConfig(evidence=2)
    stage = ToolingStage(cfg, "claude", "agent", adapter=_StubAdapter())
    rd = str(tmp_path / "run"); os.makedirs(rd)
    open(os.path.join(rd, "transcript.jsonl"), "w").write("")
    task = {"instance_id": "w-1"}
    # task 0: catalog gets learned, streaks start
    stage.build_tools(task, 0)
    stage.after_task(task, {}, rd, {"resolved": True})
    # after 2 unused tasks, the tools cross the evidence threshold
    stage.after_task(task, {}, rd, {"resolved": True})
    excl = stage.build_tools(task, 3)
    assert "web_fetch" in excl and "ask_user" in excl


# ---- the mask must be EARNED, never a prior ---------------------------------
# The mask comes only from observed disuse: none before the first task has completed, and
# never one drawn from the adapters' static `untool_exclusions()` / INAPPLICABLE_TOOLS
# surface, which is still exported but not reachable from the stage. A static prior would be
# live from the first rollout, cost zero LLM tokens (so the honest ledger would charge nothing
# for it) and give a byte-identical keep-set in every cell -- an unpaid, unlearned saving
# rather than the evidence-gated mechanism. These tests pin that in BOTH domains, because the
# difference is invisible in aggregate numbers and shows up only as a suspiciously large cost
# win.
from te_bench.adapters import WebBenchAdapter                    # noqa: E402
from tokeneconomizer.toolprune import tools as reflect                  # noqa: E402
from fixtures import write_claude_transcript_with_catalog               # noqa: E402

_CATALOG = ["Bash", "Edit", "Read", "Write", "WebFetch", "WebSearch", "Workflow",
            "Skill", "NotebookEdit", "CronCreate", "TaskCreate"]


def _stage(tmp_path, adapter, evidence=3):
    return ToolingStage(ToolingConfig(evidence=evidence, judge=False), "claude", "agent",
                        adapter=adapter, repo="acme/widget",
                        results_root=str(tmp_path), fresh=True)


def _finish(stage, tmp_path, i, used, catalog=_CATALOG):
    """Run one task to completion so the stage can learn from its transcript."""
    rd = os.path.join(str(tmp_path), f"run{i}")
    os.makedirs(rd, exist_ok=True)
    write_claude_transcript_with_catalog(
        os.path.join(rd, "transcript.jsonl"), catalog,
        [(t, {"command": "x"} if t == "Bash" else {"file_path": "a.py"}, "ok")
         for t in used])
    stage.after_task({"instance_id": f"w-{i}"}, {}, rd, {})


def test_first_task_of_a_stream_is_never_masked_swebench(tmp_path):
    """No evidence can exist before the first task, so the agent must see the full catalog."""
    stage = _stage(tmp_path, SwebenchAdapter(tasks_path=None))
    assert stage.build_tools({"instance_id": "w-0"}, 0) == []


def test_first_task_of_a_stream_is_never_masked_webbench(tmp_path):
    """Same guarantee on the Web-Bench adapter."""
    stage = _stage(tmp_path, WebBenchAdapter("zustand"))
    assert stage.build_tools({"instance_id": "task-1"}, 0) == []


def test_mask_appears_only_after_the_catalog_is_learned(tmp_path):
    """The trim must come from observed disuse: full catalog on task 0, then a mask."""
    stage = _stage(tmp_path, WebBenchAdapter("zustand"))
    assert stage.build_tools({"instance_id": "task-1"}, 0) == []
    for i in range(3):                       # three tasks using only Bash/Edit/Read/Write
        _finish(stage, tmp_path, i, ["Bash", "Edit", "Read", "Write"])
    mask = stage.build_tools({"instance_id": "task-4"}, 3)
    assert mask, "after 3 tasks of disuse the unused tools should be dropped"
    assert not (set(mask) & reflect.PROTECTED_TOOLS), "protected tools must survive"
    for t in ("WebFetch", "Workflow", "CronCreate"):
        assert t in mask, f"{t} was loaded and unused for 3 tasks; expected it dropped"


def test_static_inapplicable_prior_is_not_applied(tmp_path):
    """An adapter that declares EVERYTHING inapplicable must not change the mask.

    The stage must consult observed usage, never the adapter's static
    `inapplicable_tools` / `hardcoded_exclusions` surface.
    """
    class _GreedyPrior(WebBenchAdapter):
        def inapplicable_tools(self):
            return tuple(_CATALOG)
        def hardcoded_exclusions(self, used_tools):
            return list(_CATALOG)

    stage = _stage(tmp_path, _GreedyPrior("zustand"))
    assert stage.build_tools({"instance_id": "task-1"}, 0) == []      # still unmasked
    _finish(stage, tmp_path, 0, ["Bash", "Edit", "Read", "Write"])
    mask = stage.build_tools({"instance_id": "task-2"}, 1)
    assert not (set(mask) & reflect.PROTECTED_TOOLS)
    # one task of disuse is below the evidence threshold of 3 -> nothing earned yet
    assert mask == [], f"a static prior leaked into the mask: {mask}"


def test_untooling_is_off_entirely_without_an_evidence_threshold(tmp_path):
    """`evidence=0` must mean NO mask, not a static one."""
    stage = _stage(tmp_path, WebBenchAdapter("zustand"), evidence=0)
    _finish(stage, tmp_path, 0, ["Bash"])
    assert stage.build_tools({"instance_id": "task-2"}, 1) is None


def test_network_tools_are_not_protected():
    """PROTECTED_TOOLS survive every mask, so a network tool must never be listed there."""
    from tokeneconomizer.toolprune import tools as reflect
    assert not ({"WebSearch", "WebFetch"} & set(reflect.PROTECTED_TOOLS))


# ---------------------------------------------------------------------------------------
# `goals` as a config-prunable package: the product-goal tool docs in the code-mode exec
# description, removable with `[features] goals = false`.
# ---------------------------------------------------------------------------------------
def test_codex_profile_demotes_unused_goals_after_one_exposure(tmp_path):
    p = cu.CodexUntoolProfile("sympy/sympy", str(tmp_path), fresh=True)
    sel1 = p.begin_task("s-1")
    assert "goals" not in sel1["config_capabilities"]          # task 1: complete contract
    p.observe({"attempted": {}, "completed": {}, "failed": {}}, resolved=True)
    sel2 = p.begin_task("s-2")
    # One unused exposure makes goals eligible, but at most two packages demote per task
    # and collaboration + web go first; goals follows on the next fold.
    assert sel2["config_capabilities"] == ["collaboration", "web"]
    p.observe({"attempted": {}, "completed": {}, "failed": {}}, resolved=True)
    sel3 = p.begin_task("s-3")
    assert "goals" in sel3["config_capabilities"]
    assert "goals" in sel3["logical_capabilities"]
    assert "goals" not in sel3["relay_capabilities"]           # config-only, no relay id


def test_codex_profile_completed_goal_use_protects(tmp_path):
    p = cu.CodexUntoolProfile("sympy/sympy", str(tmp_path), fresh=True)
    p.begin_task("s-1")
    p.observe({"attempted": {"goals": 1}, "completed": {"goals": 1}, "failed": {}},
              resolved=True)
    assert "goals" in p.state["ever_completed"]
    for i in range(2, 6):
        sel = p.begin_task(f"s-{i}")
        assert "goals" not in sel["config_capabilities"]
        p.observe({"attempted": {}, "completed": {}, "failed": {}}, resolved=True)


def test_inspect_usage_counts_goal_items(tmp_path):
    path = str(tmp_path / "t.jsonl")
    write_codex_transcript(path, [
        {"type": "create_goal", "id": "g1", "status": "completed", "name": "create_goal"},
        {"type": "custom_tool_call", "id": "c1", "status": "completed", "name": "exec",
         "input": "await tools.update_goal({id: 1});"},
        {"type": "command_execution", "command": "ls", "aggregated_output": "", "exit_code": 0},
    ])
    u = cu.inspect_usage(path)
    assert u["attempted"]["goals"] == 2 and u["completed"]["goals"] == 2


def test_codex_profile_demotes_interactive_guidance_after_one_exposure(tmp_path):
    p = cu.CodexUntoolProfile("sympy/sympy", str(tmp_path), fresh=True)
    seen = []
    for i in range(4):
        sel = p.begin_task(f"s-{i}")
        seen.append(tuple(sel["config_capabilities"]))
        p.observe({"attempted": {}, "completed": {}, "failed": {}}, resolved=True)
    assert seen[0] == ()                                          # complete contract first
    assert "interactive_guidance" in seen[2]                      # second demotion round
    assert "interactive_guidance" not in sel["relay_capabilities"]  # config-only package
