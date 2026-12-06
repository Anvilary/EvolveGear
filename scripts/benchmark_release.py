#!/usr/bin/env python3
"""Measure three packaged revisions on the same disposable fixture (no agent or provider)."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def measure(releases, n):
    sys.path.insert(0, str(ROOT))
    from tokeneconomizer.microskills import envfacts, observe
    from tokeneconomizer.plugin.context import LiveContext
    from tokeneconomizer.plugin.hosts import ClaudeCode

    with tempfile.TemporaryDirectory(prefix="te-release-timing-") as temp:
        base = Path(temp)
        repo = base / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        probe = repo / ".venv/bin/pytest"
        probe.parent.mkdir(parents=True)
        probe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        probe.chmod(0o755)
        (repo / "apps/api").mkdir(parents=True)
        (repo / "apps/api/AGENTS.md").write_text("Use the usual test lane.\n", encoding="utf-8")
        (base / "tmp").mkdir()
        arms = []
        for index, release in enumerate(releases):
            info = json.loads((release / "RELEASE.json").read_text(encoding="utf-8"))
            label = info["commit"][:12]
            scripts = release / "marketplace/tokeneconomizer/scripts"
            dest = base / str(index)
            dest.mkdir()
            env = {"HOME": str(dest), "TMPDIR": str(base / "tmp"), "PATH": "/usr/bin:/bin",
                   "LANG": "C.UTF-8", "TOKENECONOMIZER_HOME": str(dest / "state"),
                   "TE_PYTHON": sys.executable, "TE_MICROSKILLS": "envfacts",
                   "TE_LOOPGUARD": "off", "TE_TOOLPRUNE": "off", "TE_REPOMAP": "off",
                   "TE_HISTORY_IMPORT": "off", "TE_SHARED_KNOWLEDGE_DIR": "off"}
            context = LiveContext.build(ClaudeCode(), str(repo), env=env)
            bank = envfacts.EnvFactsDistiller(context.repo.label, vocab=observe.GENERIC)
            for family, fid, params in (
                ("form_repair", "form_repair:run_tests:pytest", {
                    "a": "pytest", "intent": "run_tests", "b_counts": {".venv/bin/pytest": 8},
                    "error_counts": {"command_missing": 8}}),
                ("anchor_doc", "anchor_doc:apps/api:apps/api/AGENTS.md", {
                    "doc": "apps/api/AGENTS.md", "subtree": "apps/api"}),
            ):
                fact = envfacts.EnvFact(fid, family, False, params)
                fact.life.state = "ACTIVE"
                fact.life.fire_num = fact.life.fire_den = 8
                fact.life.confirms = [(i, []) for i in range(8)]
                bank.facts[fid] = fact
            bank.save(context.mech_dir)
            # d37024a delivers its last folded text from this compatibility record;
            # newer revisions render the same operational fact from the structured bank.
            launcher = bank.facts["form_repair:run_tests:pytest"]
            context.store.write("injection.json", {
                "profile": "envfacts", "rendered_ids": [launcher.id],
                "rendered": bank.header + "\n- " + launcher.claim() + "\n",
            })
            arms.append((label, str(scripts / "te-hook"), env))
        series = {}
        for i in range(n + 3):
            j = i % len(arms)
            for label, script, env in arms[j:] + arms[:j]:
                for event in ("SessionStart", "UserPromptSubmit"):
                    payload = json.dumps({"hook_event_name": event, "session_id": f"fixture-{i}",
                                          "cwd": str(repo), "prompt": "Run tests in apps/api."})
                    before = time.perf_counter_ns()
                    result = subprocess.run([script, "--host", "claude", "--event", event],
                                            input=payload, encoding="utf-8", capture_output=True, env=env,
                                            cwd=repo, timeout=15, check=True)
                    millis = (time.perf_counter_ns() - before) / 1e6
                    context = json.loads(result.stdout).get("hookSpecificOutput", {}).get("additionalContext", "")
                    if event == "SessionStart" and ".venv/bin/pytest" not in context:
                        raise ValueError(f"{label}: fixture repair was not injected")
                    if i >= 3:
                        series.setdefault((label, event), []).append((millis, len(context)))
        return [{"commit": rev, "event": event, "n": len(data),
                 "median_ms": round(statistics.median(x for x, _ in data), 2),
                 "p95_ms": round(sorted(x for x, _ in data)[-(-95 * len(data) // 100) - 1], 2),
                 "context_chars": sorted({c for _, c in data})}
                for (rev, event), data in series.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("releases", metavar="INSTALLED_RELEASE", type=Path, nargs="+")
    parser.add_argument("-n", type=int, default=30)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("-n must be positive")
    print(json.dumps(measure(args.releases, args.n), indent=2))


if __name__ == "__main__":
    main()
