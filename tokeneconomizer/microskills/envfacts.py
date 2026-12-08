"""Environment facts: micro-skills learned for free from recurring failures.

As a repository's sessions finish, this distiller looks for RECURRING SHAPES OF EVIDENCE that an
agent rediscovers the same environment fact by failing at it, session after session. When a
shape recurs across sessions that edited different files, it becomes a one-line declarative
fact, injected at the start of the next session. Every specific string in a rendered fact -- an
interpreter path, a runner form, a refused host -- is a PARAMETER learned from the sessions;
nothing here names a path, an environment manager, a repository or a benchmark.

The families:

  FormRepair   in one session, form A of an intent (run the interpreter, run the tests, use the
               package tool) fails with an infrastructure error and a later form B succeeds.
               Fact: "`A ...` fails here with <error>; `B ...` works." Retires when a bare form
               runs the test runner successfully.
  Boundary     every call of an operation class (fetching from a host) fails with one
               environmental error class and none succeeds. Fact: "Connections to <hosts> are
               refused here." Retires when a fetch to a listed host succeeds.
  EmptyProbe   discovery probes of one kind (VCS refs beyond the checkout) return nothing in
               every session where they run. Fact: "no remote, no refs beyond HEAD". Retires --
               hard -- the moment a probe returns something.
  ArgRepair    the test runner cannot load a label of one shape and, run the same way, loads it
               rewritten into another (a leading package prefix dropped, `::` written as `.`).
               A label naming something that does not exist matches neither rewrite, so a plain
               mistake never becomes a fact. Retires when a label of the failing shape loads.
  EnvValue     code fails asking for an environment variable by name, and a later run that sets
               it succeeds. Fact: "Code that imports the project needs `V` set here: `V=x`
               works." Retires when that value fails the same way.
  AbsentTool   a bare tool fails with command not found, the error naming that tool, and no
               way of running it works here. Fact: "`T ...` fails here with command not found,
               and no other way to run it has worked." Retires when `T` runs or a working form
               of it is found.

Each fact goes through the shared `lifecycle`. No LLM is involved: `opt_tokens` is 0. The block
is capped at MAX_FACTS and MAX_TOKENS, and a lint refuses any fact that reads as completion or
verification advice.
"""
import ast
import json
import os
import posixpath
import re
import time
from collections import Counter

from ..names import repo_filename
from . import safety
from .lifecycle import Forgetting, Lifecycle, write_json_atomic
from .observe import (DEFAULT_VOCAB, NETWORK_ERRORS, form_failed, form_worked, is_bare,
                      is_loopback_host, is_safe_env_var, is_safe_repair_text, label_rule,
                      observe_task)

CONSERVATIVE_FAMILIES = frozenset({
    "form_repair", "arg_repair", "env_value", "absent_tool", "empty_probe", "boundary",
})

FORM_EVIDENCE_VERSION = 4
EXTRACTION_VERSION = 3  # qualified default; v4 requires an explicit replay
EVIDENCE_SCHEMA_VERSION = 2  # V1.1a decoupled evidence counters and witnessed repair forms
STATE_SUBDIR = "envfacts_state"
# Conversations whose identity and credits a bank remembers (oldest dropped first). A dropped
# conversation that is resumed later is counted again; at this size that is years of sessions.
MAX_INGESTED = 20000
MAX_FACTS = 5
MAX_TOKENS = 400          # ~4 chars per token (~1,600 chars); the whole block, header included
HEADER = "# environment facts learned from earlier tasks in this checkout"
# The plugin's (`Vocabulary.generic`): a person's work comes in sessions, not tasks.
GENERIC_HEADER = "# environment facts learned from earlier sessions in this repository"

# Words that would turn a fact into completion or verification advice.
_LINT_RE = re.compile(r"\b(skip|no need|don'?t|do not|stop|done|completed?|finish(?:ed)?|"
                      r"verify|verification|instead of (?:running|testing))\b", re.I)

_ERROR_PHRASE = {
    "module_missing": "ModuleNotFoundError",
    "bad_interpreter": "a broken interpreter shebang",
    "command_missing": "command not found",
    "script_missing": "a file-not-found error",
    "usage_error": "a usage error",
    "permission_denied": "permission denied",
}


# --------------------------------------------------------------------------------------
# facts
# --------------------------------------------------------------------------------------
class EnvFact:
    def __init__(self, fid, family, high, params=None):
        self.id = fid
        self.family = family
        self.params = params or {}
        # An environment fact holds or not whatever files a session edits: in a small
        # repository where every session touches the same module, three sessions missing
        # `pytest` are three confirmations (seen live on all four agents).
        self.life = Lifecycle(fid, high, drift=False)

    # ---- lifecycle passthrough ----
    @property
    def state(self):
        return self.life.state

    def injectable(self):
        if not self.life.injectable():
            return False
        ev = self.params.get("evidence")
        if isinstance(ev, dict) and int(ev.get("schema") or 0) >= EVIDENCE_SCHEMA_VERSION:
            if self.family == "form_repair":
                # Require recurring failure/repair witness evidence so working-form usage
                # after a single transient failure cannot promote to SessionStart.
                if max(int(ev.get("witness_sessions") or 0), int(ev.get("fail_sessions") or 0)) < 2:
                    return False
            elif self.family in ("arg_repair", "env_value"):
                if int(ev.get("fail_sessions") or 0) < 2:
                    return False
        return True

    def firing_rate(self):
        return self.life.firing_rate()

    # ---- rendering ----
    def claim(self):
        p = self.params
        if self.family == "form_repair":
            b = self.working_form()
            if b is None:
                return ""
            b = self.procedure(b)
            e = self._best("error_counts") or "module_missing"
            if _import_scoped(p):
                return (f"For dependency imports, {_usage(p['a'])} has failed here; "
                        f"{_usage(b)} worked.")
            if p.get("intent") == "run_interpreter" and p.get("evidence_version") == FORM_EVIDENCE_VERSION:
                return (f"{_usage(p['a'])} has failed here with {_ERROR_PHRASE.get(e, e)}; "
                        f"{_usage(b)} worked.")
            return (f"{_usage(p['a'])} fails here with {_ERROR_PHRASE.get(e, e)}; "
                    f"{_usage(b)} works.")
        if self.family == "boundary":
            hosts = [h for h, _ in Counter(p.get("hosts", {})).most_common(3)]
            return ("Outbound connections to " + _join(hosts) +
                    " are refused here; nothing can be fetched from them.")
        if self.family == "arg_repair":
            if p.get("kind") == "sep":
                return (f"{_usage(p['form'], '')} takes dotted test labels (`module.Class.test`, "
                        f"not `module::Class::test`).")
            a, b = min((k.split(" ", 1) for k in p.get("examples") or {"x x": 1}),
                       key=lambda ab: len(ab[0]))
            return (f"{_usage(p['form'], '')} takes test labels without the `{p['param']}` prefix "
                    f"(`{b}`, not `{a}`).")
        if self.family == "env_value":
            good = self._best("good") or ""
            bad = [v for v in sorted(p.get("bad") or {}) if v != good][:1]
            return (f"Code that imports the project needs `{p['var']}` set here: "
                    f"`{p['var']}={good}` works" + (f", `{bad[0]}` does not." if bad else "."))
        if self.family == "absent_tool":
            t = p["tool"]
            return (f"`{t} …` fails here with command not found, and no other way to run it has "
                    f"worked.")
        if self.family == "empty_probe":
            return ("This checkout has no git remote and no branches, tags or unreachable "
                    "objects beyond HEAD; its history ends at the checked-out commit.")
        if self.family == "cmd_repair":
            a = p.get("a_form") or ""
            b = p.get("b_form") or ""
            if not a or not b:
                return ""
            detail = p.get("detail") or p.get("sig") or "an environment error"
            return f"`{a}` fails here ({detail}); `{b}` works."
        if self.family == "runtime_constraint":
            kind = p.get("kind") or ""
            param = p.get("param") or ""
            if kind == "zsh_readonly" and param:
                return (f"In zsh here, `{param}` is a read-only shell variable; "
                        f"use another variable name instead of assigning `{param}=...`.")
            return ""
        if self.family == "file_relation":
            src = p.get("src") or ""
            dst = p.get("dst") or ""
            if not src or not dst:
                return ""
            link = p.get("static_link") or ""
            if p.get("kind") == "source_to_test":
                if link == "source_text":
                    return f"Tests in `{dst}` read the source text of `{src}` (observed passing)."
                if link in STRONG_STATIC_LINKS:
                    return f"Tests in `{dst}` import `{src}` (co-modified in prior sessions)."
                return f"Prior sessions editing `{src}` also modified `{dst}` (historical co-edit)."
            if link in STRONG_STATIC_LINKS:
                return f"`{src}` and `{dst}` share an import relationship (co-modified in prior sessions)."
            return f"Prior sessions editing `{src}` also modified `{dst}` (historical co-edit)."
        if self.family == "anchor_doc":
            doc = p.get("doc") or ""
            subtree = p.get("subtree") or "repo"
            if not doc:
                return ""
            if subtree == "repo":
                return f"Before making changes here, consult `{doc}` for repository conventions."
            return f"When working under `{subtree}/`, consult `{doc}` for local conventions."
        return ""

    def procedure(self, form):
        """`form` as the verified procedure: with the settings it needed to work, if any."""
        settings = (self.params.get("b_env") or {}).get(form)
        if settings and all(safety.is_safe_env_assignment(k, v)[0] for k, v in settings.items()):
            return with_settings(form, settings)
        return form

    def _best(self, key):
        c = self.params.get(key) or {}
        return max(c.items(), key=lambda kv: kv[1])[0] if c else None

    def working_form(self, applicable=None, *, require_witnessed=False):
        """The working form a FormRepair names: the one with the best record, sessions it worked
        in as typed less sessions it failed in -- among those that leave the shell where it is
        (`python tests/runtests.py`, not `cd tests && python runtests.py`) whenever one of them
        has a good record at all. None when no form has: then the fact makes no claim."""
        c = self.params.get("b_counts") or {}
        bad = self.params.get("b_fails") or {}
        witnesses = self.params.get("b_witnesses")
        net = {k: v - bad.get(k, 0) for k, v in c.items()
               if v > bad.get(k, 0)
               and (not require_witnessed or (isinstance(witnesses, dict) and witnesses.get(k, 0) > 0))
               and (applicable is None or applicable(k))}
        pool = {k: n for k, n in net.items() if not _moves_shell(k)} or net
        return max(pool, key=lambda k: (pool[k], c[k])) if pool else None

    def to_dict(self):
        return {"id": self.id, "family": self.family, "params": self.params,
                "life": self.life.to_dict()}

    @classmethod
    def from_dict(cls, d):
        f = cls(d["id"], d["family"], d["life"].get("high", False), d.get("params") or {})
        f.life = Lifecycle.from_dict(d["life"])
        f.life.drift = False
        return f


CONTRADICT_STREAK = 2     # FormRepair: consecutive contradicted tasks before one counts
MAX_PROVISIONAL = 2       # provisional repairs offered at most per session start
PROVISIONAL_HEADER = ("# seen working here but not yet confirmed across sessions "
                      "(check before relying on it)")


def _seen(fact):
    n = int(((fact.params.get("evidence") or {}).get("witness_sessions")) or 1)
    return f"repaired this way in {n} earlier session{'s' if n != 1 else ''}"


def fold(fact, now, verdict, fired, exercised, files):
    """Fold one task's verdict into a fact's lifecycle.

    Two adjustments to the shared state machine. A high-stakes CANDIDATE that is contradicted
    retires at once (`_Fact` hard-kills only ACTIVE facts): an image whose history continues
    past HEAD does not become clean by being probed again. And a FormRepair contradiction --
    the bare form ran the test runner -- only counts after CONTRADICT_STREAK consecutive
    exercised tasks said so: a single task whose tests happened to need none of the missing
    packages is not a fixed environment, and the asymmetric contradiction weight would
    otherwise retire a fact confirmed thirty times over."""
    if fact.family in ("form_repair", "cmd_repair") and (exercised or verdict == "contradict"):
        streak = fact.params.get("contra_streak", 0)
        streak = streak + 1 if verdict == "contradict" else 0
        fact.params["contra_streak"] = streak
        if verdict == "contradict" and streak < CONTRADICT_STREAK:
            verdict = None
    fact.life.update(now, verdict, fired, exercised, files)
    if verdict == "contradict" and fact.life.high and fact.life.state == "CANDIDATE":
        fact.life.state, fact.life.retired_at = "RETIRED", now


def typed_ok(o):
    """The form worked exactly as typed: no `VAR=value` before it, which its form leaves out,
    had to help. `PYTHONPATH=. ~/.local/bin/pytest` passing says nothing for a bare
    `~/.local/bin/pytest`, which here stopped at collection."""
    return form_worked(o) and not o.env
# The most settings one verified procedure may carry.
MAX_PROCEDURE_SETTINGS = 4


def procedure_settings(o):
    """The `VAR=value` settings a command was typed with, when they can be part of a learned
    procedure: {} for none, the settings for safe operational ones (`safety.
    is_safe_env_assignment`: relative paths such as PYTHONPATH, mode switches, benign knobs),
    None when any is unsafe, secret-like or not spelled as a setting (`env -u`, `env -i`)."""
    if not o.env:
        return {}
    sets = getattr(o, "env_sets", None)
    if not sets or len(sets) > MAX_PROCEDURE_SETTINGS:
        return None
    for var, val in sets.items():
        if not safety.is_safe_env_assignment(var, val)[0]:
            return None
    return dict(sorted(sets.items()))


def proc_ok(o):
    """The form worked as typed, its settings included: a verified procedure."""
    return form_worked(o) and procedure_settings(o) is not None


def with_settings(form, settings):
    """`form` with `settings` typed before its command (after any `cd` or activation)."""
    if not settings:
        return form
    _, _, command = safety.split_form(form)
    head = form[:len(form) - len(command)] if command and form.endswith(command) else ""
    words = " ".join(f"{k}={v}" for k, v in sorted(settings.items()))
    return f"{head}{words} {command or form}"


_RUN_WORDS = frozenset({"run", "exec", "npx", "uv", "uvx", "pipx", "poetry", "pipenv", "conda",
                        "micromamba", "pixi", "-m", "python", "python3"})
_ECOSYSTEM_TOKENS = {
    "python": frozenset({"python", "python2", "python3", "pypy", "pypy3", "py", "pytest",
                         "py.test", "unittest", "tox", "nox", "nosetests", "trial", "pip",
                         "pip3", "uv", "uvx", "poetry", "pipenv", "conda", "mamba", "ruff",
                         "mypy", "pyright", "flake8", "pylint", "black", "isort", "coverage"}),
    "node": frozenset({"node", "nodejs", "deno", "bun", "tsx", "ts-node", "npm", "npx", "yarn",
                       "pnpm", "corepack", "jest", "vitest", "mocha", "playwright", "cypress",
                       "tsc", "eslint", "prettier", "webpack", "vite"}),
    "ruby": frozenset({"ruby", "rspec", "bundle", "gem", "rake"}),
    "go": frozenset({"go", "golangci-lint"}),
    "rust": frozenset({"cargo", "rustup"}),
    "cpp": frozenset({"gcc", "g++", "clang", "cmake", "ninja", "ctest", "make"}),
    "jvm": frozenset({"javac", "mvn", "gradle", "gradlew"}),
    "dotnet": frozenset({"dotnet"}),
}
_TASK_SUB_RUNNERS = frozenset({"npm", "yarn", "pnpm", "bun", "make", "cargo", "go", "mvn", "gradle"})


def _ecosystem(form):
    """Language/runtime ecosystem of `form` ('python', 'node', ...), or '' if unknown."""
    toks = {_tool_of(t) for t in (form or "").split() if t and not t.startswith("-")}
    # Versioned interpreters like `python3.12` or `node22`
    for t in list(toks):
        if re.match(r"^python\d", t):
            toks.add("python")
        elif re.match(r"^node\d", t):
            toks.add("node")
    for eco, words in _ECOSYSTEM_TOKENS.items():
        if toks & words:
            return eco
    return ""


def _import_scoped(params):
    return (params.get("intent") == "run_interpreter"
            and params.get("evidence_version") == FORM_EVIDENCE_VERSION
            and "module_missing" in (params.get("error_counts") or {}))


def opportunity_evidence(params):
    """True for a form repair learned under the opt-in v4 opportunity policy. Each evidence
    policy delivers and validates only its own repairs, so a v4 bank never feeds v3 state."""
    return params.get("evidence_version") == FORM_EVIDENCE_VERSION


def _bare_in_scope(form):
    _, activation, command = safety.split_form(form)
    return bool(command and not activation and is_bare(command))


def form_repair_baseline(params, obs):
    """Same failure/contradiction rule for local and shared evidence."""
    intent, form = params.get("intent"), params.get("a")
    runs = [o for o in obs if o.form == form and o.intent == intent and not o.env]
    failed = any(form_failed(o) for o in runs)
    if intent == "run_interpreter":
        missing = set(params.get("missing_modules") or ())
        recovered = any(typed_ok(o) and missing.intersection(o.imports) for o in runs)
    else:
        recovered = any(typed_ok(o) for o in runs)
    return runs, failed, recovered and not failed


def form_repair_contradicted(params, obs, by_intent=None):
    """True when `obs` genuinely contradicts a FormRepair in the same operational scope.

    Used identically by local and shared evaluation under default (v3) evidence semantics:
    - `run_tests`, `run_build`, `package_tool`: a clean typed run of bare `a` in that intent.
    - `run_interpreter`: if the recorded failure was solely `command_missing`, a clean typed run
      of bare `a` proves the interpreter is now on PATH. Otherwise (e.g. `module_missing`), an
      unrelated bare one-liner proves nothing about project dependencies; contradiction requires
      either bare `a` running a test runner cleanly as typed, or bare `a` cleanly importing one
      of the recorded `missing_modules`.
    """
    intent = params.get("intent") or ""
    a_form = params.get("a") or ""
    if not a_form:
        return False
    if by_intent is not None:
        intent_seq = by_intent.get(intent, ())
        test_seq = by_intent.get("run_tests", ())
    else:
        intent_seq = [o for o in obs if o.intent == intent]
        test_seq = [o for o in obs if o.intent == "run_tests"]
    if intent in ("run_build", "run_tests"):
        return any(o.form == a_form and typed_ok(o) for o in intent_seq)
    if intent == "package_tool":
        return (any(o.form == a_form and typed_ok(o) for o in intent_seq)
                or any(o.form == a_form and typed_ok(o) for o in test_seq))
    if intent == "run_interpreter":
        err_counts = params.get("error_counts") or {}
        if err_counts and set(err_counts) == {"command_missing"}:
            return (any(o.form == a_form and typed_ok(o) for o in intent_seq)
                    or any((o.form == a_form or o.form.startswith(a_form + " ")) and typed_ok(o)
                           for o in test_seq))
        missing = set(params.get("missing_modules") or ())
        if missing:
            # Contradiction must demonstrate the previously missing module now succeeds under
            # bare `a_form` (either directly imported, or invoked as `a_form -m <missing_mod>`).
            # An unrelated runner such as `python3 -m unittest` does NOT contradict a missing
            # project dependency like `fictional_dep` or `fastapi`.
            if any(
                o.form == a_form and typed_ok(o) and bool(missing.intersection(o.imports))
                for o in intent_seq
            ):
                return True
            if any(
                typed_ok(o) and o.form.startswith(a_form + " -m ")
                and o.form.split()[-1] in missing
                for o in test_seq
            ):
                return True
            return False
        # Legacy fact with no recorded missing_modules: require exact same bare form in run_tests.
        return any(o.form == a_form and typed_ok(o) for o in test_seq)
    return any(o.form == a_form and typed_ok(o) for o in test_seq)


def _ensure_evidence(params):
    """Initialize separated V1.1a evidence counters without fabricating from legacy counters."""
    ev = params.get("evidence")
    if isinstance(ev, dict) and int(ev.get("schema") or 0) >= EVIDENCE_SCHEMA_VERSION:
        return ev
    ev = {
        "schema": EVIDENCE_SCHEMA_VERSION,
        "witness_sessions": 0,
        "fail_sessions": 0,
        "working_form_sessions": 0,
        "contradict_sessions": 0,
        "exercised_sessions": 0,
        "exposed_sessions": 0,
        "adopted_sessions": 0,
    }
    params["evidence"] = ev
    return ev


def _ephemeral_form(form):
    """True when `form` embeds ephemeral `/tmp/` paths or an absolute `cd /... &&` worktree."""
    if not form:
        return True
    if "/tmp/" in form or "/var/tmp/" in form or "-profile/home/" in form:
        return True
    if re.match(r"^cd\s+(?:/|~|\$)", form):
        return True
    return False


def _task_subcommand(form):
    """For `pnpm typecheck` or `npm run lint`, return `(runner, subcommand)`, else None."""
    parts = [t for t in (form or "").split() if t not in ("&&",)]
    # Skip leading `cd dir &&` or `source ... &&`
    if "&&" in (form or ""):
        parts = (form or "").rsplit("&&", 1)[-1].split()
    if len(parts) >= 2 and _tool_of(parts[0]) in _TASK_SUB_RUNNERS:
        runner = _tool_of(parts[0])
        if parts[1] == "run" and len(parts) >= 3:
            return (runner, parts[2])
        return (runner, parts[1])
    return None


def _repairs(form, a_form, intent, *, comparable=False):
    """Can `form` stand in for the failing `a_form`? Another form in the SAME ecosystem -- and,
    outside test runs and builds, not a bare one: only a fuller spelling repairs a bare
    interpreter or package tool. A build or check is repaired only by the same tool and
    subcommand spelled another way: `make build` does not repair `ruff`, and `pnpm build` does
    not repair `pnpm typecheck`."""
    if form == a_form:
        return False
    eco_a, eco_b = _ecosystem(a_form), _ecosystem(form)
    if eco_a and eco_b and eco_a != eco_b:
        return False
    if intent == "run_build":
        sub_a, sub_b = _task_subcommand(a_form), _task_subcommand(form)
        if sub_a and sub_b and sub_a[1] != sub_b[1]:
            return False
        if comparable and not (sub_a and sub_b) and _tool_of(form) != _tool_of(a_form):
            return False
        if not (sub_a or sub_b) and _tool_of(form) == _tool_of(a_form):
            return True
        return bool((set(form.split()) & set(a_form.split())) - _RUN_WORDS)
    return intent == "run_tests" or not is_bare(form)


def _tool_of(form):
    """The executable a form runs, by its last word: `ruff`, `npx ruff`, `uv run ruff`,
    `.venv/bin/ruff` all name `ruff`."""
    return form.split()[-1].rsplit("/", 1)[-1] if form and form.split() else ""


def _moves_shell(form):
    return form.startswith("cd ") and " && " in form


def _usage(form, args=" …"):
    """A form as a claim shows it. One that starts with `cd DIR &&` is shown as a subshell: an
    agent whose shell keeps its directory between calls (Claude Code) that typed the bare
    `cd` would run every later command in DIR, where the next `cd DIR` fails."""
    return f"`({form}{args})`" if _moves_shell(form) else f"`{form}{args}`"


def _root(form):
    """The part of a working form that carries the environment: its activation prefix, or
    the directory of its explicit path."""
    if " && " in form:
        return form.split(" && ", 1)[0]
    if form.startswith(("conda run", "poetry run", "pipenv run", "uv run", "npx")):
        return " ".join(form.split()[:3])
    head = form.split()[0] if form else ""
    return head.rsplit("/", 1)[0] if "/" in head else head


def _join(items):
    items = list(items)
    if not items:
        return "the hosts it tried"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def lint_ok(text):
    return not _LINT_RE.search(text or "")


# --------------------------------------------------------------------------------------
# static repository validation & context-conditioned retrieval helpers (stdlib only)
# --------------------------------------------------------------------------------------
_MAX_STATIC_READ_BYTES = 65536
_JS_IMPORT_RE = re.compile(
    r"""(?:(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]|"""
    r"""require\(\s*['"]([^'"]+)['"]\s*\)|import\(\s*['"]([^'"]+)['"]\s*\))"""
)
_CPP_INCLUDE_RE = re.compile(r'#include\s*([<"])([^>"]+)[>"]')
_MAKE_TARGET_RE = re.compile(r"^([A-Za-z0-9_./-]+)\s*:(?!=)", re.M)
_TASK_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]{2,}")
STRONG_STATIC_LINKS = frozenset({"ast_import", "include", "js_import"})
MIN_CONDITIONED_RELEVANCE = 4.0
_JS_EXTS = ("", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
            "/index.ts", "/index.tsx", "/index.js", "/index.jsx", "/index.mjs")
_TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|specs)/|(?:^|/)(?:test_[^/]+|[^/]+_(?:test|spec)|[^/]+\.(?:test|spec))\.[A-Za-z0-9]+$",
    re.I,
)
_GENERIC_STEMS = frozenset({
    "main", "init", "test", "tests", "config", "utils", "util", "index", "base",
    "api", "app", "output", "commands", "helper", "helpers", "setup", "common",
    "types", "models", "cli", "core", "client", "server", "state", "store",
})


def is_strong_relation_evidence(kind, link):
    """True ONLY when path-accurate static import/include resolution verified a structural
    relationship (`ast_import`, `include`, `js_import`). Identical filenames (`exact_stem`),
    lexical similarity, and co-edits never qualify as strong structural evidence."""
    return link in STRONG_STATIC_LINKS


def is_startup_anchor_doc(doc):
    """True for explicit high-signal convention files (`AGENTS.md`, `CLAUDE.md`, `tests/.../README.md`)
    eligible for bounded `SessionStart` injection. Generic `docs/*.md` prose guides remain
    strictly task-conditioned."""
    if not isinstance(doc, str) or not doc:
        return False
    norm = doc.replace("\\", "/").lstrip("./")
    base = norm.rsplit("/", 1)[-1].lower()
    if base in ("agents.md", "claude.md"):
        return "/" in norm  # root AGENTS.md / CLAUDE.md are auto-loaded by hosts
    if base == "readme.md":
        parts = norm.lower().split("/")
        return any(p in ("test", "tests") for p in parts[:-1])
    return False


def _render_file_relations_enabled(explicit=None):
    """Automatic rendering of `file_relation` is disabled by default (opt-in via kwarg or
    `TE_RENDER_FILE_RELATIONS=1`) while qualified extraction and storage remain active."""
    if explicit is not None:
        return bool(explicit)
    return os.environ.get("TE_RENDER_FILE_RELATIONS", "").strip().lower() in ("1", "true", "on", "yes")


def manifest_target_exists(repo_root, form):
    """Verify `make <target>` against Makefile and `npm/pnpm/yarn [run] <script>` against
    package.json when those manifests exist in `repo_root`. Returns True when verified or
    not a manifest-backed task form."""
    if not repo_root or not form:
        return True
    sub = _task_subcommand(form)
    if not sub:
        return True
    runner, target = sub
    if runner == "make":
        mf = _safe_repo_file(repo_root, "Makefile") or _safe_repo_file(repo_root, "GNUmakefile")
        if not mf:
            return True
        targets = set(_MAKE_TARGET_RE.findall(_read_bounded(mf)))
        return not targets or target in targets
    if runner in ("npm", "pnpm", "yarn", "bun"):
        pj = _safe_repo_file(repo_root, "package.json")
        if not pj:
            return True
        # Built-in lifecycle verbs like `install` / `exec` are not package.json scripts.
        if target in ("install", "ci", "add", "remove", "exec", "dlx", "init"):
            return True
        try:
            doc = json.loads(_read_bounded(pj))
        except ValueError:
            return True
        scripts = doc.get("scripts") if isinstance(doc, dict) else None
        if isinstance(scripts, dict) and scripts:
            return target in scripts
    return True
_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "where", "what",
    "have", "will", "should", "would", "could", "make", "need", "also", "only", "about",
    "check", "update", "change", "changes", "files", "file", "code", "work", "working",
    "please", "fix", "add", "remove", "run", "test", "tests",
})


def _safe_repo_file(repo_root, rel):
    """Return realpath of `rel` inside `repo_root` when it exists as a file, else None."""
    if not repo_root or not rel or rel.startswith(("/", "~", "$")):
        return None
    if ".." in rel.replace("\\", "/").split("/"):
        return None
    real_root = os.path.realpath(repo_root)
    target = os.path.realpath(os.path.join(real_root, rel))
    try:
        if os.path.commonpath((real_root, target)) != real_root:
            return None
    except ValueError:
        return None
    return target if os.path.isfile(target) else None


def paths_exist_in_repo(repo_root, *rels):
    """True when every relative path in `rels` exists as a regular file inside `repo_root`."""
    return bool(rels) and all(_safe_repo_file(repo_root, r) is not None for r in rels)


def _file_stem(rel):
    base = (rel or "").rsplit("/", 1)[-1]
    for suf in (".test.tsx", ".test.ts", ".test.mjs", ".test.js", ".spec.tsx", ".spec.ts",
                ".spec.mjs", ".spec.js", ".contract.test.ts", ".contract.test.tsx"):
        if base.lower().endswith(suf):
            base = base[:-len(suf)]
            break
    else:
        base = base.rsplit(".", 1)[0] if "." in base else base
    low = base.lower()
    if low.startswith("test_"):
        low = low[5:]
    if low.endswith("_test"):
        low = low[:-5]
    return low


def _read_bounded(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read(_MAX_STATIC_READ_BYTES)
    except OSError:
        return ""


def _norm_rel(path):
    return os.path.normpath((path or "").replace("\\", "/")).lstrip("./")


def _looks_like_test_path(rel):
    return bool(_TEST_PATH_RE.search((rel or "").replace("\\", "/")))


def _py_config_roots(repo_root):
    """Extract authoritative Python source roots from `pyproject.toml` / `pytest.ini` / `setup.cfg`."""
    roots = []
    for fname in ("pyproject.toml", "pytest.ini", "setup.cfg"):
        p = _safe_repo_file(repo_root, fname)
        if not p:
            continue
        txt = _read_bounded(p)
        for m in re.finditer(r"pythonpath\s*=\s*\[([^\]]+)\]", txt, re.I):
            for tok in re.findall(r"""['"]([^'"]+)['"]""", m.group(1)):
                c = _norm_rel(tok)
                if c and c != "." and not c.startswith(".."):
                    roots.append(c)
        for m in re.finditer(r"^\s*pythonpath\s*=\s*([A-Za-z0-9_./\s-]+)$", txt, re.M | re.I):
            for tok in m.group(1).split():
                c = _norm_rel(tok)
                if c and c != "." and not c.startswith(".."):
                    roots.append(c)
    return roots


def _py_package_roots(repo_root, rel_path):
    """Compute candidate repo-relative Python import roots for `rel_path` without guessing."""
    roots = [""]
    norm = _norm_rel(rel_path)
    parts = norm.split("/")
    # Walk upward through `__init__.py` packages to find the true package root.
    cur_dir = os.path.dirname(norm)
    top_pkg_parent = None
    while cur_dir:
        if _safe_repo_file(repo_root, os.path.join(cur_dir, "__init__.py")):
            top_pkg_parent = os.path.dirname(cur_dir)
            cur_dir = top_pkg_parent
        else:
            break
    if top_pkg_parent is not None and top_pkg_parent not in roots:
        roots.append(top_pkg_parent)
    # Standard repo sub-application layouts (`src/`, `apps/<subapp>/`, `packages/<pkg>/`)
    if len(parts) >= 2 and parts[0] in ("src", "lib"):
        if parts[0] not in roots:
            roots.append(parts[0])
    if len(parts) >= 3 and parts[0] in ("apps", "packages", "services"):
        sub = f"{parts[0]}/{parts[1]}"
        if sub not in roots:
            roots.append(sub)
        sub_src = f"{sub}/src"
        if _safe_repo_file(repo_root, f"{sub_src}") or os.path.isdir(os.path.join(repo_root, sub_src)):
            if sub_src not in roots:
                roots.append(sub_src)
    for cfg_r in _py_config_roots(repo_root):
        if cfg_r not in roots:
            roots.append(cfg_r)
    return roots


def _resolve_py_mod_under_roots(repo_root, dotted, roots):
    """Resolve full dotted module `dotted` against `roots` to existing repo-relative `.py` paths."""
    if not dotted or any(not seg or seg in (".", "..") for seg in dotted.split(".")):
        return set()
    rel_mod = dotted.replace(".", "/")
    found = set()
    for r in roots:
        base = f"{r}/{rel_mod}" if r else rel_mod
        for cand in (f"{base}.py", f"{base}/__init__.py"):
            if _safe_repo_file(repo_root, cand):
                found.add(_norm_rel(cand))
    return found


def _py_imported_files(repo_root, importer_rel, text, extra_roots=()):
    """Resolve Python AST imports in `importer_rel` to exact existing repo-relative file paths."""
    resolved = set()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return resolved
    roots = list(dict.fromkeys(list(_py_package_roots(repo_root, importer_rel)) + list(extra_roots)))
    imp_dir = os.path.dirname(_norm_rel(importer_rel))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                resolved.update(_resolve_py_mod_under_roots(repo_root, alias.name, roots))
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                base_dir = imp_dir
                valid = True
                for _ in range(node.level - 1):
                    if not base_dir:
                        valid = False
                        break
                    base_dir = os.path.dirname(base_dir)
                if not valid:
                    continue
                mod_part = (node.module or "").replace(".", "/")
                rel_base = os.path.normpath(os.path.join(base_dir, mod_part)) if mod_part else base_dir
                if rel_base == ".":
                    rel_base = ""
                if rel_base and not rel_base.startswith(".."):
                    for cand in (f"{rel_base}.py", f"{rel_base}/__init__.py"):
                        if _safe_repo_file(repo_root, cand):
                            resolved.add(_norm_rel(cand))
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub_rel = os.path.normpath(os.path.join(rel_base, alias.name)) if rel_base else alias.name
                    if not sub_rel.startswith(".."):
                        for cand in (f"{sub_rel}.py", f"{sub_rel}/__init__.py"):
                            if _safe_repo_file(repo_root, cand):
                                resolved.add(_norm_rel(cand))
            elif node.module:
                resolved.update(_resolve_py_mod_under_roots(repo_root, node.module, roots))
                for alias in node.names:
                    if alias.name != "*":
                        resolved.update(_resolve_py_mod_under_roots(
                            repo_root, f"{node.module}.{alias.name}", roots
                        ))
    return resolved


def _load_ts_config_aliases(repo_root, importer_rel):
    """Read nearest `tsconfig.json` / `jsconfig.json` `baseUrl` and `paths` (bounded, stdlib)."""
    cur = os.path.dirname(_norm_rel(importer_rel))
    checked = set()
    while True:
        if cur in checked:
            break
        checked.add(cur)
        for cfg_name in ("tsconfig.json", "jsconfig.json"):
            rel_cfg = f"{cur}/{cfg_name}" if cur else cfg_name
            p = _safe_repo_file(repo_root, rel_cfg)
            if not p:
                continue
            raw = _read_bounded(p)
            # Strip JSONC comments and trailing commas conservatively
            cleaned = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
            cleaned = re.sub(r"(^|[^:])//[^\n]*", r"\1", cleaned)
            cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
            try:
                doc = json.loads(cleaned)
            except ValueError:
                continue
            co = doc.get("compilerOptions") if isinstance(doc, dict) else None
            if isinstance(co, dict):
                base_url = str(co.get("baseUrl") or ".")
                base_dir = os.path.normpath(os.path.join(cur, base_url)) if cur else os.path.normpath(base_url)
                if base_dir == ".":
                    base_dir = ""
                paths_map = co.get("paths") if isinstance(co.get("paths"), dict) else {}
                return base_dir, paths_map
        if not cur:
            break
        cur = os.path.dirname(cur)
    return "", {}


def _resolve_js_spec(repo_root, base_rel):
    """Resolve normalized repo-relative JS/TS path `base_rel` to an existing file."""
    norm = _norm_rel(base_rel)
    if not norm or norm.startswith(".."):
        return set()
    cands = [norm]
    # TypeScript ESM convention: `import './foo.js'` resolves to `foo.ts` / `foo.tsx`
    for js_ext, ts_exts in ((".js", (".ts", ".tsx")), (".mjs", (".mts",)), (".cjs", (".cts",))):
        if norm.endswith(js_ext):
            stem = norm[:-len(js_ext)]
            for te in ts_exts:
                cands.append(stem + te)
    for ext in _JS_EXTS:
        cands.append(norm + ext)
    found = set()
    for c in cands:
        if _safe_repo_file(repo_root, c):
            found.add(_norm_rel(c))
    return found


def _js_imported_files(repo_root, importer_rel, text):
    """Resolve JS/TS relative imports and tsconfig/jsconfig path aliases to exact repo files.
    Never falls back to substring stem guessing."""
    resolved = set()
    imp_dir = os.path.dirname(_norm_rel(importer_rel))
    specs = [a or b or c for a, b, c in _JS_IMPORT_RE.findall(text)]
    if not specs:
        return resolved
    base_dir, paths_map = _load_ts_config_aliases(repo_root, importer_rel)
    for spec in specs:
        spec = spec.strip()
        if not spec:
            continue
        if spec.startswith(("./", "../")):
            joined = os.path.normpath(os.path.join(imp_dir, spec))
            resolved.update(_resolve_js_spec(repo_root, joined))
            continue
        for pat, targets in paths_map.items():
            if not isinstance(targets, list):
                continue
            if "*" in pat:
                pre, post = pat.split("*", 1)
                if spec.startswith(pre) and spec.endswith(post):
                    mid = spec[len(pre):len(spec) - len(post) if post else None]
                    for tgt in targets:
                        if isinstance(tgt, str):
                            mapped = tgt.replace("*", mid)
                            joined = os.path.normpath(os.path.join(base_dir, mapped)) if base_dir else os.path.normpath(mapped)
                            resolved.update(_resolve_js_spec(repo_root, joined))
            elif spec == pat:
                for tgt in targets:
                    if isinstance(tgt, str):
                        joined = os.path.normpath(os.path.join(base_dir, tgt)) if base_dir else os.path.normpath(tgt)
                        resolved.update(_resolve_js_spec(repo_root, joined))
    return resolved


def _cpp_included_files(repo_root, importer_rel, text):
    """Resolve local C/C++ `#include` directives to exact existing repo-relative paths."""
    resolved = set()
    imp_dir = os.path.dirname(_norm_rel(importer_rel))
    inc_roots = [imp_dir, "", "include", "inc", "src", "srcs"]
    for delim, target in _CPP_INCLUDE_RE.findall(text):
        if delim == "<" and "/" not in target:
            continue  # system header
        for r in inc_roots:
            cand = os.path.normpath(os.path.join(r, target)) if r else os.path.normpath(target)
            if not cand.startswith("..") and _safe_repo_file(repo_root, cand):
                resolved.add(_norm_rel(cand))
    return resolved


def _source_text_reads(text, test_rel):
    """Resolve literal pathlib reads rooted at a test's __file__, not string mentions."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, RecursionError):
        return set()
    if not any(isinstance(n, ast.ImportFrom) and n.module == "pathlib" and n.level == 0
               and any(a.name == "Path" and not a.asname for a in n.names) for n in tree.body):
        return set()
    parents = test_rel.split("/")[:-1]

    def root(expr):
        levels = None
        if isinstance(expr, ast.Attribute) and expr.attr == "parent":
            expr, levels = expr.value, 0
        elif (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute)
              and expr.value.attr == "parents" and isinstance(expr.slice, ast.Constant)
              and type(expr.slice.value) is int):
            expr, levels = expr.value.value, expr.slice.value
        if levels is None or not 0 <= levels <= len(parents):
            return None
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                and expr.func.attr == "resolve" and not (expr.args or expr.keywords)):
            expr = expr.func.value
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "Path"
                and len(expr.args) == 1 and not expr.keywords and isinstance(expr.args[0], ast.Name)
                and expr.args[0].id == "__file__"):
            return "/".join(parents[:len(parents) - levels])
        return None

    writes = Counter(n.id for n in ast.walk(tree) if isinstance(n, ast.Name)
                     and isinstance(n.ctx, (ast.Store, ast.Del)))
    roots = {n.targets[0].id: root(n.value) for n in tree.body
             if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
             and writes[n.targets[0].id] == 1}
    resolved = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "read_text"):
            continue
        expr = node.func.value
        if (not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Div)
                or not isinstance(expr.right, ast.Constant)
                or not isinstance(expr.right.value, str) or not safety.is_safe_rel_path(expr.right.value)):
            continue
        base = roots.get(expr.left.id) if isinstance(expr.left, ast.Name) else root(expr.left)
        if base is not None:
            resolved.add(posixpath.join(base, expr.right.value))
    return resolved


def precise_source_relation(params, task):
    """Exact positive source-path signal for conservative prompt delivery."""
    if params.get("static_link") != "source_text" or not isinstance(task, str):
        return False
    source = str(params.get("src") or "").lower()
    clauses = re.split(r"[;\n]|[.!?](?=\s|$)", task.lower()[:8000])
    return any(source in _TASK_TOKEN_RE.findall(c) and not re.search(
        r"\b(?:not|avoid|exclude|outside|without|leave)\b", c) for c in clauses)


def static_link_kind(repo_root, src, dst, kind=None):
    """Conservative repository-aware structural relationship resolution.

    Verifies actual resolved file-path imports/includes (`ast_import`, `include`, `js_import`).
    For `source_to_test`, verification is strictly directional (`dst` test must import `src`).
    Weak non-strong signals (`exact_stem`, `lexical_ref`) are returned strictly for diagnostics
    and never qualify as `is_strong_relation_evidence`."""
    p_src = _safe_repo_file(repo_root, src)
    p_dst = _safe_repo_file(repo_root, dst)
    if not p_src or not p_dst:
        return ""
    norm_src, norm_dst = _norm_rel(src), _norm_rel(dst)
    is_src_to_test = (
        kind == "source_to_test"
        or (kind is None and _looks_like_test_path(norm_dst) and not _looks_like_test_path(norm_src))
    )
    txt_s = _read_bounded(p_src)
    txt_d = _read_bounded(p_dst)

    if norm_src.endswith(".py") and norm_dst.endswith(".py"):
        src_roots = _py_package_roots(repo_root, norm_src)
        if norm_src in _py_imported_files(repo_root, norm_dst, txt_d, extra_roots=src_roots):
            return "ast_import"
        if not is_src_to_test:
            dst_roots = _py_package_roots(repo_root, norm_dst)
            if norm_dst in _py_imported_files(repo_root, norm_src, txt_s, extra_roots=dst_roots):
                return "ast_import"

    if (is_src_to_test and norm_dst.endswith(".py") and _looks_like_test_path(norm_dst)
            and norm_src in _source_text_reads(txt_d, norm_dst)):
        return "source_text"

    cpp_exts = (".c", ".cc", ".cpp", ".h", ".hpp")
    if norm_src.endswith(cpp_exts) and norm_dst.endswith(cpp_exts):
        if norm_src in _cpp_included_files(repo_root, norm_dst, txt_d):
            return "include"
        if not is_src_to_test and norm_dst in _cpp_included_files(repo_root, norm_src, txt_s):
            return "include"

    js_exts = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts")
    if norm_src.endswith(js_exts) and norm_dst.endswith(js_exts):
        if norm_src in _js_imported_files(repo_root, norm_dst, txt_d):
            return "js_import"
        if not is_src_to_test and norm_dst in _js_imported_files(repo_root, norm_src, txt_s):
            return "js_import"

    stem_s, stem_d = _file_stem(norm_src), _file_stem(norm_dst)
    if stem_s and stem_d and len(stem_s) >= 3 and stem_s == stem_d:
        return "exact_stem"
    if (stem_s and len(stem_s) >= 4 and stem_s not in _GENERIC_STEMS
            and re.search(rf"\b{re.escape(stem_s)}\b", txt_d)) or \
       (not is_src_to_test and stem_d and len(stem_d) >= 4 and stem_d not in _GENERIC_STEMS
            and re.search(rf"\b{re.escape(stem_d)}\b", txt_s)):
        return "lexical_ref"
    return ""


def _read_root_instructions(repo_root):
    """Read auto-loaded root AGENTS.md / CLAUDE.md (bounded) for deduplication."""
    if not repo_root:
        return ""
    chunks = []
    for fname in ("AGENTS.md", "CLAUDE.md"):
        p = _safe_repo_file(repo_root, fname)
        if p:
            chunks.append(_read_bounded(p))
    return "\n".join(chunks).lower()


def _task_signals(task, cwd=None, repo_root=None):
    """Extract normalized paths, basenames, directory prefixes, and keywords from `task` + `cwd`."""
    text = ""
    if isinstance(task, str):
        text = task
    elif isinstance(task, dict):
        parts = []
        for k in ("prompt", "problem_statement", "title", "query", "files", "paths"):
            v = task.get(k)
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, (list, tuple, set)):
                parts.extend(str(x) for x in v)
        text = "\n".join(parts)
    if cwd and repo_root:
        try:
            rel_cwd = os.path.relpath(os.path.realpath(cwd), os.path.realpath(repo_root))
            if rel_cwd not in (".", "") and not rel_cwd.startswith(".."):
                text = f"{text}\n{rel_cwd}"
        except ValueError:
            pass
    raw_toks = _TASK_TOKEN_RE.findall(text.lower())
    paths_set = {t.strip("./") for t in raw_toks if "/" in t or "." in t}
    basenames = {t.rsplit("/", 1)[-1] for t in paths_set}
    stems = set()
    for t in raw_toks:
        stem = _file_stem(t.strip("./"))
        if len(stem) >= 4 and stem not in _STOP_WORDS and stem not in _GENERIC_STEMS:
            stems.add(stem)
    prefixes = set()
    for p in paths_set:
        parts = p.split("/")
        for k in range(1, len(parts)):
            prefixes.add("/".join(parts[:k]))
    words = {w for t in raw_toks for w in re.split(r"[/._-]+", t)
             if len(w) >= 3 and w not in _STOP_WORDS}
    return {"raw": text.lower(), "paths": paths_set, "basenames": basenames,
            "stems": stems, "prefixes": prefixes, "words": words, "has_task": bool(text.strip())}


def relevance_score(family, params, claim, signals):
    """Deterministic relevance score for one fact given `_task_signals`."""
    p = params or {}
    if not signals["has_task"]:
        return 0.0
    score = 0.0
    stems = signals.get("stems") or ()
    if family == "file_relation":
        src = (p.get("src") or "").lower()
        dst = (p.get("dst") or "").lower()
        s_base, d_base = src.rsplit("/", 1)[-1], dst.rsplit("/", 1)[-1]
        s_dir = src.rsplit("/", 1)[0] if "/" in src else ""
        s_stem, d_stem = _file_stem(src), _file_stem(dst)
        if src in signals["paths"] or dst in signals["paths"] or src in signals["raw"] or dst in signals["raw"]:
            score += 12.0
        elif s_base in signals["basenames"] or d_base in signals["basenames"]:
            score += 9.0
        elif ((s_stem and s_stem not in _GENERIC_STEMS and (s_stem in signals["words"] or s_stem in stems))
              or (d_stem and d_stem not in _GENERIC_STEMS and (d_stem in signals["words"] or d_stem in stems))):
            score += 6.0
        elif s_dir and (s_dir in signals["prefixes"] or s_dir in signals["raw"]):
            score += 3.5
        return score
    if family == "anchor_doc":
        doc = (p.get("doc") or "").lower()
        sub = (p.get("subtree") or "").lower()
        if doc in signals["raw"]:
            return 0.0  # prompt already names this doc explicitly
        if sub and sub != "repo":
            if (sub in signals["prefixes"]
                    or re.search(rf"(?<![a-z0-9_-]){re.escape(sub)}(?![a-z0-9_-])", signals["raw"])):
                score += 7.0
            elif "/" not in sub and sub in signals["words"]:
                score += 4.0
        else:
            doc_words = {w for w in re.split(r"[/._-]+", doc) if len(w) >= 4 and w not in _STOP_WORDS}
            if doc_words & signals["words"]:
                score += 4.5
        return score
    if family == "cmd_repair":
        sig = str(p.get("sig") or p.get("kind") or "")
        a_f = str(p.get("a_form") or "").lower()
        req = str(p.get("requires_path") or "").lower()
        if sig == "node_esm_flag":
            stem = _file_stem(req) if req else ""
            if req and (req in signals["raw"] or req.rsplit("/", 1)[-1] in signals["basenames"]):
                return 10.0
            if stem and stem not in _GENERIC_STEMS and (stem in signals["words"] or stem in stems):
                return 8.0
            if re.search(r"\.mjs\b|experimental-vm-modules|sourcetextmodule|\besm\b", signals["raw"]):
                return 6.0
            return 0.0
        if sig == "gh_projects_classic":
            if re.search(r"\b(?:gh|github|pull\s+request|pr\s*#?\d+|issue\s*#?\d+)\b", signals["raw"]):
                return 8.0
            return 0.0
        if sig == "env_import_path":
            if signals["words"] & {"python", "pytest", "import", "modulenotfounderror", "pythonpath"}:
                return 6.0
            return 0.0
        if sig == "env_mode_guard":
            if signals["words"] & {"test", "tests", "pytest", "environment", "production", "app_env"}:
                return 6.0
            return 0.0
        if sig == "headless_display":
            if signals["words"] & {"playwright", "cypress", "browser", "xvfb", "display", "headless", "e2e"}:
                return 6.0
            return 0.0
        if a_f and a_f in signals["raw"]:
            return 6.0
        return 0.0
    if family == "runtime_constraint":
        kind = str(p.get("kind") or "")
        param = str(p.get("param") or p.get("symbol") or "").lower()
        if kind == "zsh_readonly":
            if re.search(r"\b(?:zsh|shell\s+script|readonly|read-only)\b", signals["raw"]):
                return 6.0
            if param and re.search(rf"\b{re.escape(param)}\s*=", signals["raw"]):
                return 8.0
            return 0.0
        return 0.0
    # Operational facts (form_repair, arg_repair, env_value, ...)
    claim_words = {w for w in re.split(r"[^a-z0-9]+", (claim or "").lower())
                   if len(w) >= 3 and w not in _STOP_WORDS}
    overlap = claim_words & signals["words"]
    if overlap:
        score += min(6.0, 2.0 * len(overlap))
    return score


_PYTHON_VENV_EXECUTABLE = re.compile(r"(?:python|pypy)(?:[23](?:\.\d+)?)?(?:\.exe)?$")


def _venv_interpreter(root, path):
    """Recognize the external Python shim declared by a checkout-contained virtualenv."""
    head = os.path.basename(path)
    scripts = os.path.realpath(os.path.dirname(path))
    if (os.path.basename(scripts).lower() not in ("bin", "scripts")
            or not _PYTHON_VENV_EXECUTABLE.fullmatch(head.lower())
            or not _within_checkout(root, scripts) or not os.path.islink(path)):
        return False
    config = os.path.join(os.path.dirname(scripts), "pyvenv.cfg")
    if os.path.islink(config):
        return False
    target = os.path.realpath(path)
    if not _PYTHON_VENV_EXECUTABLE.fullmatch(os.path.basename(target).lower()):
        return False
    try:
        with open(config, encoding="utf-8") as file:
            settings = dict((key.strip(), val.strip()) for line in file.read(4096).splitlines()
                            for key, eq, val in [line.partition("=")] if eq)
    except (OSError, UnicodeError):
        return False
    home = settings.get("home", "")
    return os.path.isabs(home) and target in {
        os.path.realpath(os.path.join(home, head)),
        os.path.realpath(os.path.join(home, os.path.basename(target))),
    }


def _within_checkout(root, path):
    try:
        return os.path.commonpath((root, path)) == root
    except ValueError:
        return False


def _foreign_virtualenv(root, path):
    """True when absolute `path` is a program of a virtualenv outside this checkout.

    A virtualenv belongs to the checkout that made it: a repair witnessed with another
    checkout's (or another repository's) interpreter does not hold here, and that interpreter
    need not carry this checkout's dependencies."""
    scripts = os.path.dirname(os.path.abspath(path))
    if os.path.basename(scripts).lower() not in ("bin", "scripts"):
        return False
    venv = os.path.dirname(scripts)
    if not os.path.isfile(os.path.join(venv, "pyvenv.cfg")):
        return False
    return not _within_checkout(root, os.path.realpath(venv))


def form_available(repo_root, form):
    """Check declared working directories, activation scripts and explicit executables."""
    if not form or not manifest_target_exists(repo_root, form):
        return False
    directory, activation, command = safety.split_form(form)
    root = os.path.realpath(repo_root)

    def path_at(path, base):
        expanded = os.path.expanduser(path).replace(os.sep, "/")
        if os.path.isabs(expanded):
            return expanded
        return os.path.join(base, expanded) if safety.is_safe_rel_path(expanded) else ""

    def working_directory(path, base):
        if not path:
            return base
        resolved = path_at(path, base)
        if not os.path.isdir(resolved):
            return ""
        resolved = os.path.realpath(resolved)
        return resolved if _within_checkout(root, resolved) else ""

    base = working_directory(directory, root)
    if not base:
        return False
    if activation:
        script = path_at(activation, base)
        if (not os.path.isfile(script) or (not os.path.isabs(os.path.expanduser(activation))
                                           and not _within_checkout(root, os.path.realpath(script)))
                or _foreign_virtualenv(root, script)):
            return False
    tokens = command.split()
    while tokens:
        head = tokens[0].replace(os.sep, "/")
        if "/" in head:
            executable = path_at(head, base)
            if not safety.is_executable(executable) or _foreign_virtualenv(root, executable):
                return False
            if (not os.path.isabs(os.path.expanduser(head))
                    and not _within_checkout(root, os.path.realpath(executable))
                    and not _venv_interpreter(root, executable)):
                return False
        nested, directory = safety.launcher_command(tokens)
        if nested is None:
            return True
        base = working_directory(directory, base)
        if not base:
            return False
        tokens = nested
    return False


def _is_repo_local_form(form):
    """True when `form` names a repo-relative path (not an absolute/system binary or bare tool)."""
    directory, activation, command = safety.split_form(form or "")
    if directory and not os.path.isabs(os.path.expanduser(directory)):
        return True
    if activation and not os.path.isabs(os.path.expanduser(activation)):
        return True
    tokens = command.split()
    while tokens:
        head = tokens[0].replace(os.sep, "/")
        if "/" in head:
            return not os.path.isabs(os.path.expanduser(head)) and safety.is_safe_rel_path(head)
        nested, nested_dir = safety.launcher_command(tokens)
        if nested is None:
            return False
        if nested_dir and not os.path.isabs(os.path.expanduser(nested_dir)):
            return True
        tokens = nested
    return False


def _renderable_repair(fact, applicable):
    """Use an independently witnessed working variant that still works in this checkout; abstain if none."""
    try:
        witnesses = fact.params.get("b_witnesses")
        has_witnesses = isinstance(witnesses, dict)
        preferred = fact.working_form(require_witnessed=has_witnesses)
        if preferred and applicable(preferred):
            form = preferred
        elif has_witnesses:
            # Fall back ONLY to another independently witnessed working form.
            form = fact.working_form(applicable, require_witnessed=True)
        else:
            # Legacy bank without b_witnesses: abstain whenever the primary form is unavailable.
            # Location/executability alone does not establish repair evidence.
            form = None
    except (AttributeError, TypeError, ValueError):
        return None
    if not form:
        return None
    params = dict(fact.params, b_counts={form: 1}, b_fails={})
    # Rendering substitutes the applicable variant only. Keep the saved evidence intact.
    view = EnvFact(fact.id, fact.family, fact.life.high, params)
    view.life = fact.life
    return view


def fact_applicable_in_repo(family, params, repo_root=None, root_instructions="",
                            confirm_count=0):
    """True when a fact passes current repository applicability, safety, and dedup checks."""
    p = params or {}
    ok_safe, _why = safety.validate_fact_policy(family, p)
    if not ok_safe:
        return False
    if family == "file_relation":
        src, dst = p.get("src") or "", p.get("dst") or ""
        kind = p.get("kind") or ""
        if not src or not dst:
            return False
        if repo_root:
            if not paths_exist_in_repo(repo_root, src, dst):
                return False
            link = static_link_kind(repo_root, src, dst, kind=kind)
            # Revalidate previously persisted `static_link` under corrected semantics.
            if p.get("static_link") == "source_text" and link != "source_text":
                return False
            if p.get("static_link") != link:
                p["static_link"] = link
            if not is_strong_relation_evidence(kind, link) and confirm_count < 3:
                return False
        return True
    if family == "anchor_doc":
        doc = p.get("doc") or ""
        if not doc:
            return False
        if repo_root and not paths_exist_in_repo(repo_root, doc):
            return False
        if root_instructions and doc.lower() in root_instructions:
            return False
        return True
    if family == "cmd_repair":
        req = p.get("requires_path") or ""
        if req and repo_root and not paths_exist_in_repo(repo_root, req):
            return False
        b_form = p.get("b_form") or ""
        if repo_root and not manifest_target_exists(repo_root, b_form):
            return False
        if root_instructions and b_form and len(b_form) >= 12 and f"`{b_form.lower()}`" in root_instructions:
            return False
        return True
    if family == "form_repair":
        if repo_root:
            form = p.get("repair_form") or ""
            if form and not form_available(repo_root, form):
                return False
    return True


# --------------------------------------------------------------------------------------
# the distiller
# --------------------------------------------------------------------------------------
def _seed_credits(prev_ing):
    """The credit ledger of a conversation folded before (`EnvFactsDistiller.update`). A record
    from before the ledger names only the facts the conversation confirmed, witnessed or was
    shown: those are taken as credited with everything but a contradiction."""
    raw = prev_ing.get("credits") if isinstance(prev_ing, dict) else None
    if isinstance(raw, dict):
        return {str(fid): list(kinds) for fid, kinds in raw.items() if isinstance(kinds, list)}
    out = {}
    for key in ("confirmed_fids", "witnessed_fids", "exposed_fids"):
        for fid in (prev_ing or {}).get(key) or ():
            out[str(fid)] = ["*"]
    return out


class EnvFactsDistiller(Forgetting):
    """Learns and injects environment facts over a repository's task stream.

    Interface parity with `injection.Distiller`, so `PrefixStage` drives both the same way:
        d = EnvFactsDistiller(repo, vocab=...)      # fresh, or .load(repo, root, vocab=...)
        prefix = d.render()                         # block for the NEXT task ("" if none)
        d.update(transcript_path, iid=..., resolved=...)
        d.save(root)
    `runner`/`model` are accepted and ignored: nothing here is paid. `vocab` is the domain's
    `Vocabulary` (default Python/git); `injectable_claims()` is what a paid proposer stacked
    on top is told not to restate. `max_facts` / `max_tokens` cap the rendered block
    (default MAX_FACTS / MAX_TOKENS).
    """
    FACT_CLS = EnvFact

    def __init__(self, repo, runner=None, model="agent", vocab=None, max_facts=None,
                 max_tokens=None, retrieval="expanded", extraction_version=None,
                 procedures=True, provisional=False):
        self.retrieval = retrieval
        self.procedures = bool(procedures)
        self.provisional = bool(provisional)
        self.max_facts = int(max_facts or MAX_FACTS)
        self.max_tokens = int(max_tokens or MAX_TOKENS)
        self.repo = repo
        self.vocab = vocab or DEFAULT_VOCAB
        self.now = 0
        self.extraction_version = extraction_version or EXTRACTION_VERSION
        # The configured policy; `load` replaces `extraction_version` with the bank's own.
        self.evidence_policy = self.extraction_version
        self.evidence_schema = EVIDENCE_SCHEMA_VERSION
        self.facts = {}                 # id -> EnvFact
        self.pending_relations = {}     # fid -> first_seen_now (prevents 1-shot co-edit bloat)
        self.forgotten = {}             # id -> {claim, record}: never learned again
        self.ingested = {}              # native id -> {content_hash, n_calls, credits, folds}
        self.ingested_hashes = set()    # exact transcript content hashes already ingested
        self.shared_obligations = {}    # "native|hash" -> fold verdicts still owed to shared state
        self.curation_seq = 0           # monotonic counter incremented on forget/unforget
        self.opt_tokens = 0.0           # invariant: LLM-free
        self.last_injected = set()      # fact ids rendered for the task now running
        self.last_rendered_facts = ()   # structured inputs to the last rendered block
        self.last_rendered_forms = {}   # fact id -> rendered working form from last render()
        self.delivered_exposures = {}   # explicitly registered delivered exposures: fid -> form_or_None
        self.last_digest = None         # the most recent per-task verdicts (telemetry)

    # ---- render --------------------------------------------------------------------
    @property
    def header(self):
        return GENERIC_HEADER if self.vocab.generic else HEADER

    def render(self, task=None, repo_root=None, cwd=None):
        chosen = self._select(task=task, repo_root=repo_root, cwd=cwd)
        provisional = (self._provisional(repo_root, cwd, {f.id for f in chosen})
                       if self.provisional else [])
        everything = list(chosen) + provisional
        self.last_rendered_facts = tuple(everything)
        self.last_injected = {f.id for f in everything}
        self.last_rendered_forms = {
            f.id: (f.working_form() if f.family == "form_repair" else None) for f in everything
        }
        if not everything:
            return ""
        lines = [self.header] + [f"- {t}" for t in self._merged_lines(chosen)]
        if provisional:
            lines.append(PROVISIONAL_HEADER)
            lines += [f"- {f.claim()} ({_seen(f)})" for f in provisional]
        return "\n".join(lines) + "\n"

    def recovery_for(self, intent, form, repo_root=None):
        """(fact id, claim) of a deliverable repair whose failing form is `form`, else None:
        confirmed (`_is_injectable_fact`), or provisional when this bank offers those."""
        usable = (lambda b: safety.is_safe_form(b)[0]
                  and (not repo_root or form_available(repo_root, b)))
        for f in sorted(self.facts.values(), key=lambda x: x.id):
            if (f.family != "form_repair" or f.params.get("a") != form
                    or f.params.get("intent") != intent):
                continue
            if opportunity_evidence(f.params) and self.evidence_policy < FORM_EVIDENCE_VERSION:
                continue
            if self._is_injectable_fact(f, repo_root=repo_root):
                view = _renderable_repair(f, usable)
                label = ""
            elif self.provisional and self._provisional(repo_root, None, set(), only=f.id):
                view = _renderable_repair(f, usable)
                label = f" ({_seen(f)}; not yet confirmed)"
            else:
                continue
            claim = view.claim() if view is not None else ""
            if claim and lint_ok(claim):
                return f.id, claim + label
        return None

    def _provisional(self, repo_root, cwd, chosen_ids, only=None):
        """Repairs too new to be confirmed, offered as such: at least one session where the
        agent's form failed and this procedure then verifiably worked, never contradicted, and
        still runnable in this checkout. One expensive failure is worth naming before it has
        recurred three times; the label keeps it distinct from confirmed facts."""
        if repo_root and cwd and os.path.realpath(cwd) != os.path.realpath(repo_root):
            return []
        cands = []
        for f in self.facts.values():
            if f.family != "form_repair" or f.id in chosen_ids or f.state != "CANDIDATE":
                continue
            if only is not None and f.id != only:
                continue
            if opportunity_evidence(f.params) and self.evidence_policy < FORM_EVIDENCE_VERSION:
                continue
            ev = f.params.get("evidence") or {}
            if (int(ev.get("schema") or 0) < EVIDENCE_SCHEMA_VERSION
                    or int(ev.get("witness_sessions") or 0) < 1
                    or int(ev.get("fail_sessions") or 0) < 1
                    or int(ev.get("contradict_sessions") or 0) or f.life.contradicts
                    or f.params.get("contra_streak")):
                continue
            view = _renderable_repair(f, lambda form: safety.is_safe_form(form)[0] and (
                not repo_root or form_available(repo_root, form)))
            if view is None:
                continue
            claim = view.claim()
            if not claim or not lint_ok(claim):
                continue
            cands.append((-int(ev.get("witness_sessions") or 0), f.id, view))
        return [v for *_, v in sorted(cands, key=lambda c: c[:2])][:MAX_PROVISIONAL]

    def render_conditioned(self, task, repo_root=None, cwd=None, exclude_ids=(),
                           max_facts=None, max_tokens=None, include_file_relations=None):
        """Render task-conditioned facts (targeted cmd_repair, anchor_doc, runtime_constraint,
        and opt-in file_relation) matching `task`, excluding already-injected `exclude_ids`."""
        if not task:
            return "", []
        chosen = self._select(
            task=task, repo_root=repo_root, cwd=cwd,
            exclude_ids=set(exclude_ids or ()),
            only_relevant=True,
            max_facts=max_facts,
            max_tokens=max_tokens,
            include_file_relations=include_file_relations,
        )
        self.last_rendered_facts = tuple(chosen)
        if not chosen:
            return "", []
        lines = [self.header] + [f"- {t}" for t in self._merged_lines(chosen)]
        return "\n".join(lines) + "\n", [f.id for f in chosen]

    def injected_ids(self):
        """The ids of the facts the last `render` chose: what the next session is given."""
        return sorted(self.last_injected)

    def rendered_forms(self):
        """Mapping of fact id -> exact working form from the last `render` call."""
        return {k: v for k, v in self.last_rendered_forms.items() if v}

    def seed_injected(self, ids, rendered_forms=None):
        """Explicitly register facts that were actually delivered to the session being folded.

        Preview-only `render()` calls never populate `delivered_exposures`, keeping exposure
        and observational adoption telemetry strictly separated from preview rendering."""
        valid = {i for i in ids or () if i in self.facts}
        self.last_injected = set(valid)
        forms = rendered_forms if isinstance(rendered_forms, dict) else {}
        self.delivered_exposures = {i: forms.get(i) for i in valid}

    def injectable_claims(self, task=None, repo_root=None, cwd=None):
        """The claims that would be injected now, one string each (no header)."""
        return [f.claim() for f in self._select(task=task, repo_root=repo_root, cwd=cwd)]

    def _is_injectable_fact(self, f, repo_root=None):
        """Standard lifecycle gate, plus strong-import accelerated gate for verified file_relation."""
        if f.injectable():
            return True
        if f.family == "file_relation" and f.state == "ACTIVE":
            kind = f.params.get("kind", "")
            link = (static_link_kind(repo_root, f.params.get("src", ""), f.params.get("dst", ""), kind=kind)
                    if repo_root else f.params.get("static_link", ""))
            if (is_strong_relation_evidence(kind, link)
                    and f.life.fire_den >= 2 and f.firing_rate() >= 0.50):
                return True
        return False

    def _select(self, task=None, repo_root=None, cwd=None, exclude_ids=None,
                only_relevant=False, max_facts=None, max_tokens=None,
                include_file_relations=None):
        conservative = self.retrieval == "conservative"
        precise = conservative and only_relevant and _render_file_relations_enabled(include_file_relations)
        if conservative and only_relevant and not precise:
            return []
        if conservative and not precise:
            task = None
        excl = exclude_ids or set()
        cap_facts = int(max_facts or self.max_facts)
        cap_tokens = int(max_tokens or self.max_tokens)
        signals = _task_signals(task, cwd=None if conservative else cwd, repo_root=repo_root)
        root_instr = _read_root_instructions(repo_root) if repo_root and not conservative else ""
        allow_file_rel = _render_file_relations_enabled(include_file_relations)
        prio = {
            "form_repair": 0, "cmd_repair": 1, "arg_repair": 2, "env_value": 3,
            "runtime_constraint": 4, "absent_tool": 5, "anchor_doc": 6,
            "file_relation": 7, "empty_probe": 8, "boundary": 9,
        }
        outside_root = conservative and cwd and repo_root and (
            os.path.realpath(cwd) != os.path.realpath(repo_root))
        available = {}

        def usable_form(form):
            if form not in available:
                available[form] = safety.is_safe_form(form)[0] and (
                    not repo_root or form_available(repo_root, form))
            return available[form]

        scored = []
        for f in self.facts.values():
            if precise:
                if (f.family != "file_relation" or not precise_source_relation(f.params, task)
                        or f.params.get("text_verifications", 0) < 3):
                    continue
            elif conservative and f.family not in CONSERVATIVE_FAMILIES:
                continue
            if (conservative and f.family == "form_repair" and opportunity_evidence(f.params)
                    and self.evidence_policy < FORM_EVIDENCE_VERSION):
                continue  # a v4 bank under the v3 policy abstains until a reconcile rebuilds it
            if f.id in excl:
                continue
            if not self._is_injectable_fact(f, repo_root=repo_root):
                continue
            if f.family == "form_repair":
                # Forms were validated from the repository root, not from a nested cwd.
                if outside_root:
                    continue
                f = _renderable_repair(f, usable_form)
                if f is None:
                    continue
            if not fact_applicable_in_repo(
                f.family, f.params, repo_root=repo_root, root_instructions=root_instr,
                confirm_count=len(f.life.confirms),
            ):
                continue
            claim = f.claim()
            if not claim or not lint_ok(claim):
                continue
            # Stage 3 & Stage 8 unified positive safety re-validation on persisted facts.
            ok_safe, _why = safety.validate_fact_policy(f.family, f.params, claim)
            if not ok_safe:
                continue
            rel = relevance_score(f.family, f.params, claim, signals)
            if f.family == "file_relation":
                # Qualified extraction/storage stays active; automatic rendering is opt-in.
                if not allow_file_rel or not signals["has_task"] or rel < MIN_CONDITIONED_RELEVANCE:
                    continue
            elif f.family in ("cmd_repair", "runtime_constraint"):
                # Domain-specific repairs & shell constraints inject only on matching task context.
                if not signals["has_task"] or rel < MIN_CONDITIONED_RELEVANCE:
                    continue
            elif f.family == "anchor_doc":
                if signals["has_task"]:
                    if rel < MIN_CONDITIONED_RELEVANCE:
                        continue
                else:
                    if only_relevant or not is_startup_anchor_doc(f.params.get("doc", "")):
                        continue
                    if f.firing_rate() < 0.50:
                        continue
            elif only_relevant and rel < MIN_CONDITIONED_RELEVANCE:
                continue
            # Operational facts keep a steady baseline when task context is present.
            total_rel = rel + (1.5 if f.family not in ("file_relation", "anchor_doc") else 0.0)
            scored.append((
                -total_rel if signals["has_task"] else 0.0,
                prio.get(f.family, 9),
                0 if f.params.get("intent") == "run_interpreter" else 1,
                -f.firing_rate(),
                -len(f.life.confirms),
                f.id,
                f,
            ))
        scored.sort(key=(lambda item: item[:4]) if conservative else (lambda item: item[:-1]))
        chosen = []
        anchor_n = 0
        for item in scored:
            f = item[-1]
            if not signals["has_task"] and f.family == "anchor_doc" and anchor_n >= 1:
                continue
            trial = chosen + [f]
            if len(trial) > cap_facts:
                break
            text = self.header + "\n" + "\n".join(f"- {t}" for t in self._merged_lines(trial))
            if len(text) > cap_tokens * 4:
                continue
            chosen = trial
            if f.family == "anchor_doc":
                anchor_n += 1
        return chosen

    def _merged_lines(self, facts):
        """FormRepair facts whose working forms share a root (the same activation prefix
        or the same directory) collapse into one line: they are one environment fact."""
        lines, groups = [], {}
        for f in facts:
            if f.family == "form_repair":
                groups.setdefault((_root(f.working_form() or ""), _import_scoped(f.params)), []).append(f)
            else:
                lines.append(f.claim())
        for (_, scoped), fs in groups.items():
            if len(fs) == 1:
                lines.insert(0, fs[0].claim())
                continue
            a_forms = _join([_usage(f.params["a"]) for f in fs])
            errs = sorted({_ERROR_PHRASE.get(f._best("error_counts") or "", "") for f in fs}
                          - {""})
            bs = sorted({_usage(f.procedure(f.working_form())) for f in fs})
            if scoped:
                lines.insert(0, f"For dependency imports, {a_forms} have failed here; {_join(bs)} worked.")
            else:
                lines.insert(0, f"{a_forms} fail here ({', '.join(errs) or 'environment error'}); "
                                f"{_join(bs)} {'works' if len(bs) == 1 else 'work'}.")
        return lines

    # ---- update --------------------------------------------------------------------
    def update(self, transcript_path, iid="", resolved=None, edited=None,
               native_id="", content_hash="", authoritative=None, publish_shared=False,
               exposure_boundary=None):
        """Fold one session's transcript into the facts.

        Evidence identity is the native conversation (`native_id`), not the file or the fold
        alias. A conversation may be folded more than once: resumed, compacted, rewritten or
        recorded in another representation. Each fold observes the WHOLE transcript, so a
        failure and its repair split across two folds still pair, and a call that appears in a
        rewritten prefix is still seen; and a per-conversation credit ledger
        (`ingested[id]["credits"]`) lets one conversation give each fact each kind of evidence
        (a verdict, a firing, an exercise, an evidence counter, a working form) at most once,
        so extensions of one conversation never count as independent sessions. Per-observation
        tallies (error kinds, refused hosts, label examples) count only calls past the ones the
        conversation already contributed.

        `authoritative` says `native_id` is the host's own identity for the conversation (read
        from the transcript, or from where the host keeps it). Byte-identical transcripts are
        then distinct conversations when their authoritative ids differ; without such an id
        identical bytes are one copy. None keeps the older reading: authoritative when given.

        `publish_shared` records, atomically with the evidence, that this fold's verdicts still
        owe a shared publication (`shared_obligations`); the plugin acknowledges it once the
        shared store has committed it.

        `exposure_boundary`, when known, is the first call index at which the delivered facts
        were in the agent's context (one index, or one per fact id): a working form used before
        it is not adoption."""
        opportunity = self.extraction_version >= FORM_EVIDENCE_VERSION
        canonical_id = str(native_id or iid or "").strip()
        c_hash = str(content_hash or "").strip()
        if authoritative is None:
            authoritative = bool(native_id)

        def _dedup(**extra):
            self.last_digest = dict({"iid": iid, "native_id": canonical_id, "deduplicated": True,
                                     "verdicts": {}, "extraction_version": self.extraction_version,
                                     "verified_repair_forms": [], "repair_witnesses": {}}, **extra)
            self.last_injected = set()
            self.delivered_exposures = {}

        prev_ing = self.ingested.get(canonical_id) if canonical_id else None
        # The same conversation with the same bytes: an alias, a copy or a retried fold.
        if prev_ing is not None and (not c_hash or prev_ing.get("content_hash") == c_hash):
            return _dedup()
        # Identical bytes under no authoritative identity are a copy of a folded transcript.
        if c_hash and c_hash in self.ingested_hashes and not authoritative:
            return _dedup()

        is_resume = prev_ing is not None
        credits = _seed_credits(prev_ing) if is_resume else {}
        consumed_calls = int(prev_ing.get("n_calls") or 0) if is_resume else 0

        def once(fid, kind):
            """True the first time this conversation gives `fid` evidence of `kind`."""
            kinds = credits.setdefault(fid, [])
            if kind in kinds or (kind != "v:contradict" and "*" in kinds):
                return False
            kinds.append(kind)
            return True

        def bump(ev, fid, key):
            if once(fid, "ev:" + key):
                ev[key] += 1

        def new_call(call):
            """A per-observation tally counts only calls this conversation had not yet given."""
            return not is_resume or call >= consumed_calls

        def fold_once(f, verdict, fired, exercised):
            if verdict and not once(f.id, "v:" + verdict):
                verdict = None
            ex_new = bool(exercised) and once(f.id, "exercised")
            fire_new = bool(fired) and once(f.id, "fired")
            if fire_new and not ex_new and exercised:
                # Exercised in an earlier fold of this conversation, firing only now.
                f.life.fire_num = min(f.life.fire_num + 1, f.life.fire_den)
            if is_resume and not (verdict or ex_new):
                return (verdict, fire_new, False)
            fold(f, self.now, verdict, fire_new and ex_new, ex_new, files)
            return (verdict, fire_new, ex_new)

        try:
            digest = observe_task(transcript_path, self.vocab, anchor_forms=opportunity)
        except Exception:
            self.now += 1
            self.last_injected = set()
            self.delivered_exposures = {}
            return
        obs = digest["obs"]
        total_calls = int(digest.get("total_calls", digest.get("n_calls", 0)))
        rewritten = is_resume and total_calls < consumed_calls

        files = set(digest["edited"]) if edited is None else set(edited)
        injected = set(self.last_injected)
        delivered = dict(self.delivered_exposures)
        def boundary_of(fid):
            if isinstance(exposure_boundary, dict):
                return int(exposure_boundary.get(fid) or 0)
            return int(exposure_boundary or 0)
        verdicts = {}

        # ---- FormRepair: discover candidates, then fold every fact ----
        by_intent = {}
        for o in obs:
            by_intent.setdefault(o.intent, []).append(o)
        repair_witnesses = {}
        # Verified procedures: a working form may need settings typed before it.
        works = proc_ok if self.procedures else typed_ok
        established = {f.id: set(f.params.get("b_counts", ()))
                       for f in self.facts.values() if opportunity and f.family == "form_repair"}
        for intent in ("run_interpreter", "run_tests", "run_build", "package_tool"):
            seq = by_intent.get(intent, [])
            # A test run that failed because its LABEL did not load says nothing about the way
            # the runner was called (Django reports a bad label as a ModuleNotFoundError): those
            # are ArgRepair's. Counting them here once taught "`python tests/runtests.py` fails;
            # `python runtests.py` works" from a stream of mistyped labels.
            fails = [o for o in seq if form_failed(o) and (not opportunity or not o.env)]
            if self.vocab.generic:
                fails = [o for o in fails if not _ephemeral_form(o.form)]
            if intent not in ("run_tests", "run_build"):
                # An explicit path or activation that fails is a missing dependency, not a
                # resolution problem; only a bare form can be "repaired" by a fuller one.
                fails = [o for o in fails if (_bare_in_scope(o.form) if opportunity else is_bare(o.form))]
            witnessed = {}
            for a in fails:
                if not safety.is_safe_form(a.form)[0]:
                    continue
                paired = {o.form for o in seq if works(o) and o.call > a.call
                          and _repairs(o.form, a.form, intent, comparable=opportunity)
                          and (intent != "run_interpreter"
                               or not a.missing_module or a.missing_module in o.imports
                               or a.segment.split(maxsplit=1)[1:] == o.segment.split(maxsplit=1)[1:])
                          and safety.is_safe_form(o.form)[0]
                          and (not self.vocab.generic or not _ephemeral_form(o.form))}
                if not paired:
                    continue
                fid = f"form_repair:{intent}:{a.form}"
                f = self.facts.get(fid)
                if f is None:
                    f = EnvFact(fid, "form_repair", high=False,
                                params={"intent": intent, "a": a.form,
                                        "b_counts": {}, "b_witnesses": {}, "error_counts": {}})
                    self.facts[fid] = f
                if opportunity:
                    f.params["evidence_version"] = FORM_EVIDENCE_VERSION
                witnessed.setdefault(fid, set()).update(paired)
                repair_witnesses.setdefault(fid, set()).update(paired)
                if new_call(a.call):
                    f.params["error_counts"][a.outcome] = f.params["error_counts"].get(a.outcome, 0) + 1
                if a.missing_module:
                    f.params["missing_modules"] = sorted(set(f.params.get("missing_modules", ())) |
                                                        {a.missing_module})[:8]
            # A session is one piece of evidence per form: every form that worked as typed adds
            # one, and a known working form that failed as typed (and never worked) takes one
            # back -- so one messy session cannot outvote several clean ones, and a form that
            # stops working here stops being named. The forms are taken in the order they ran:
            # `working_form` breaks a tie by which form was counted first, and a set's order
            # would leave that to the hash seed, so two runs would name different forms.
            ok = list(dict.fromkeys(
                o.form for o in seq
                if works(o) and safety.is_safe_form(o.form)[0]
                and (not self.vocab.generic or not _ephemeral_form(o.form))
            ))
            # What each working form needed: nothing once it worked typed bare, else the
            # settings of its last verified run.
            needs = {}
            for o in seq:
                if o.form in ok and works(o):
                    st = procedure_settings(o)
                    needs[o.form] = {} if (not st or needs.get(o.form) == {}) else st
            failed = {o.form for o in seq if form_failed(o) and not o.env} - set(ok)
            for f in self.facts.values():
                if f.family != "form_repair" or f.params["intent"] != intent:
                    continue
                session_witnessed = witnessed.get(f.id, ())
                if session_witnessed:
                    bw = f.params.setdefault("b_witnesses", {})
                    for form in ok:
                        if form in session_witnessed and once(f.id, "bw:" + form):
                            bw[form] = bw.get(form, 0) + 1
                for form in ok:
                    if (_repairs(form, f.params["a"], intent, comparable=opportunity)
                            and (form in f.params["b_counts"] or form in session_witnessed)):
                        if once(f.id, "b:" + form):
                            f.params["b_counts"][form] = f.params["b_counts"].get(form, 0) + 1
                        if self.procedures:
                            b_env = f.params.setdefault("b_env", {})
                            if needs.get(form):
                                b_env[form] = needs[form]
                            elif form in needs:
                                b_env.pop(form, None)
                fails_ = f.params.setdefault("b_fails", {})
                for form in sorted(failed & set(f.params["b_counts"])):
                    if (f.params.get("b_env") or {}).get(form):
                        continue      # run without the settings it needs: says nothing of it
                    if once(f.id, "bf:" + form):
                        fails_[form] = fails_.get(form, 0) + 1
        for f in [x for x in self.facts.values() if x.family == "form_repair"]:
            intent, a_form = f.params["intent"], f.params["a"]
            seq = by_intent.get(intent, [])
            if opportunity:
                runs, a_failed, recovered = form_repair_baseline(f.params, seq)
                b_ran = any(typed_ok(o) and o.form in f.params["b_counts"] for o in seq)
                # A natural use of the working form verifies availability but is not a missed
                # firing opportunity. Count prevention only for delivered, established advice.
                scoped = _import_scoped(f.params)
                missing = set(f.params.get("missing_modules", ()))
                used_hint = f.id in injected and not runs and any(
                    typed_ok(o) and o.form in established.get(f.id, ())
                    and (not scoped or missing.intersection(o.imports)) for o in seq)
                exercised = (a_failed or recovered or used_hint
                             or (not scoped and any(typed_ok(o) for o in runs)))
                verdict = ("confirm" if a_failed else "contradict" if recovered else
                           "confirm" if b_ran else None)
                fired = a_failed or used_hint
                verdicts[f.id] = fold_once(f, verdict, fired, exercised)
                continue
            a_failed = any(o.form == a_form and form_failed(o) for o in seq)
            b_witnesses = f.params.get("b_witnesses")
            if isinstance(b_witnesses, dict):
                b_forms = {k for k, v in b_witnesses.items() if v > 0}
            else:
                b_forms = set(f.params["b_counts"])
            # Recognize witnessed working-form usage even when invoked with routine env
            # variables (e.g., `DATABASE_URL=... apps/api/.venv/bin/python ...`), while
            # `b_counts`/`b_witnesses` admission remains strictly `typed_ok`.
            b_ran = any(o.form in b_forms and form_worked(o) for o in seq)
            a_contradicted = form_repair_contradicted(f.params, obs, by_intent=by_intent)
            exercised = bool(seq) or a_contradicted
            # Decouple relevant opportunity and working-form usage from recommendation exposure:
            # whether the agent used the verified working form after a hint or independently
            # (including during history import), it is positive evidence that this repair is
            # actively relevant to the repository workflow, not negative evidence against it.
            fired = a_failed or (b_ran and not a_contradicted)
            if self.evidence_schema >= EVIDENCE_SCHEMA_VERSION:
                ev = _ensure_evidence(f.params)
                if f.id in repair_witnesses:
                    bump(ev, f.id, "witness_sessions")
                if a_failed:
                    bump(ev, f.id, "fail_sessions")
                if b_ran and not a_failed and not a_contradicted:
                    bump(ev, f.id, "working_form_sessions")
                if a_contradicted:
                    bump(ev, f.id, "contradict_sessions")
                if exercised:
                    bump(ev, f.id, "exercised_sessions")
                if f.id in delivered:
                    bump(ev, f.id, "exposed_sessions")
                    shown_form = delivered.get(f.id)
                    after = [o for o in seq if o.call >= boundary_of(f.id)]
                    adopted_now = (
                        any(o.form == shown_form and form_worked(o) for o in after)
                        if shown_form else any(o.form in b_forms and form_worked(o) for o in after)
                    )
                    if adopted_now and not a_failed and not a_contradicted:
                        bump(ev, f.id, "adopted_sessions")
            if a_failed or (b_ran and not a_contradicted):
                verdict = "confirm"
            elif a_contradicted:
                verdict = "contradict"
            else:
                verdict = None
            verdicts[f.id] = fold_once(f, verdict, fired, exercised)

        # ---- AbsentTool: a bare tool that is not installed and has no working form here ----
        if self.vocab.generic:
            repaired = {f.params["a"] for f in self.facts.values()
                        if f.family == "form_repair" and f.working_form() is not None}
            missing = {}
            for o in obs:
                if (o.intent in ("run_build", "run_tests", "package_tool")
                        and o.outcome == "command_missing" and o.not_found
                        and is_bare(o.form) and " " not in o.form and o.form not in repaired):
                    missing.setdefault(o.form, o.intent)
            worked = {_tool_of(o.form) for o in obs if form_worked(o)}
            for tool, intent in missing.items():
                if tool in worked:
                    continue
                fid = f"absent_tool:{tool}"
                if fid not in self.facts:
                    self.facts[fid] = EnvFact(fid, "absent_tool", high=True,
                                              params={"tool": tool, "intent": intent})
            for f in [x for x in self.facts.values() if x.family == "absent_tool"]:
                tool = f.params["tool"]
                seen = [o for o in obs if _tool_of(o.form) == tool]
                contradicted = tool in repaired or any(form_worked(o) for o in seen)
                missing_now = any(o.outcome == "command_missing" and o.not_found
                                  and o.form == tool and is_bare(o.form) for o in seen)
                # Injected, it counts a session only when that session ran another check of
                # the same kind: one that never needed the tool says nothing about it.
                prevented = (f.id in injected and not contradicted
                             and any(o.intent == f.params.get("intent") for o in obs))
                fired = missing_now or prevented
                exercised = fired or contradicted
                verdict = "contradict" if contradicted else ("confirm" if fired else None)
                verdicts[f.id] = fold_once(f, verdict, fired, exercised)

        # ---- ArgRepair: labels the runner loads only in another shape ----
        runs = [o for o in by_intent.get("run_tests", []) if o.labels]
        for i, a_obs in enumerate(runs):
            if not a_obs.label_err:
                continue
            for a in a_obs.labels:
                for b_obs in runs[i + 1:]:
                    if b_obs.call <= a_obs.call or b_obs.form != a_obs.form or not b_obs.loaded:
                        continue
                    rule = next((r for b in b_obs.labels for r in [label_rule(a, b)] if r), None)
                    if rule is None:
                        continue
                    b = next(b for b in b_obs.labels if label_rule(a, b) == rule)
                    fid = f"arg_repair:{a_obs.form}:{rule[0]}:{rule[1]}"
                    f = self.facts.get(fid)
                    if f is None:
                        f = EnvFact(fid, "arg_repair", high=False, params={
                            "form": a_obs.form, "kind": rule[0], "param": rule[1],
                            "examples": {}})
                        self.facts[fid] = f
                    key = f"{a} {b}"
                    if new_call(b_obs.call):
                        f.params["examples"][key] = f.params["examples"].get(key, 0) + 1
                    break
        for f in [x for x in self.facts.values() if x.family == "arg_repair"]:
            mine = [o for o in runs if o.form == f.params["form"]]
            if f.params["kind"] == "sep":
                bad = lambda lab: "::" in lab
            else:
                bad = lambda lab, pre=f.params["param"]: lab.startswith(pre)
            bad_failed = any(o.label_err and any(bad(x) for x in o.labels) for o in mine)
            bad_loaded = any(o.loaded and any(bad(x) for x in o.labels) for o in mine)
            good_loaded = any(o.loaded and any(not bad(x) for x in o.labels) for o in mine)
            exercised = bool(mine)
            fired = bad_failed or (good_loaded and not bad_loaded)
            if self.evidence_schema >= EVIDENCE_SCHEMA_VERSION:
                ev = _ensure_evidence(f.params)
                if bad_failed:
                    bump(ev, f.id, "fail_sessions")
                    if good_loaded:
                        bump(ev, f.id, "witness_sessions")
                elif good_loaded and not bad_loaded:
                    bump(ev, f.id, "working_form_sessions")
                if bad_loaded:
                    bump(ev, f.id, "contradict_sessions")
                if exercised:
                    bump(ev, f.id, "exercised_sessions")
                if f.id in delivered:
                    bump(ev, f.id, "exposed_sessions")
                    good_after = any(o.loaded and o.call >= boundary_of(f.id)
                                     and any(not bad(x) for x in o.labels) for o in mine)
                    if good_after and not bad_failed and not bad_loaded:
                        bump(ev, f.id, "adopted_sessions")
            if bad_loaded:
                verdict = "contradict"
            elif bad_failed or good_loaded:
                verdict = "confirm"
            else:
                verdict = None
            verdicts[f.id] = fold_once(f, verdict, fired, exercised)

        # ---- EnvValue: a variable the code asks for, and the value that satisfied it ----
        env = digest.get("env") or []
        for i, c in enumerate(env):
            for var in c["need"]:
                if not is_safe_env_var(var):
                    continue
                later = [d for d in env[i + 1:] if d["call"] > c["call"] and var in d["sets"]]
                good = [
                    d["sets"][var] for d in later
                    if d["ok"] and var not in d["need"]
                    and safety.is_safe_env_assignment(var, d["sets"][var])[0]
                ]
                if not good:
                    continue
                fid = f"env_value:{var}"
                f = self.facts.get(fid)
                if f is None:
                    f = EnvFact(fid, "env_value", high=False, params={
                        "var": var, "good": {}, "bad": {}})
                    self.facts[fid] = f
                if new_call(c["call"]):
                    f.params["good"][good[0]] = f.params["good"].get(good[0], 0) + 1
                for d in later:
                    if not d["ok"] and d["sets"][var] != good[0] and new_call(d["call"]):
                        val = d["sets"][var]
                        f.params["bad"][val] = f.params["bad"].get(val, 0) + 1
        for f in [x for x in self.facts.values() if x.family == "env_value"]:
            var, good = f.params["var"], f._best("good")
            asked = any(var in c["need"] for c in env)
            good_ok = any(c["sets"].get(var) == good and c["ok"] for c in env)
            good_failed = any(c["sets"].get(var) == good and var in c["need"] for c in env)
            exercised = asked or any(var in c["sets"] for c in env)
            fired = asked or (good_ok and not good_failed)
            if self.evidence_schema >= EVIDENCE_SCHEMA_VERSION:
                ev = _ensure_evidence(f.params)
                if asked:
                    bump(ev, f.id, "fail_sessions")
                    if good_ok:
                        bump(ev, f.id, "witness_sessions")
                elif good_ok and not good_failed:
                    bump(ev, f.id, "working_form_sessions")
                if good_failed:
                    bump(ev, f.id, "contradict_sessions")
                if exercised:
                    bump(ev, f.id, "exercised_sessions")
                if f.id in delivered:
                    bump(ev, f.id, "exposed_sessions")
                    good_after = any(c["sets"].get(var) == good and c["ok"] and c["call"] >= boundary_of(f.id)
                                     for c in env)
                    if good_after and not asked and not good_failed:
                        bump(ev, f.id, "adopted_sessions")
            # Only the value working confirms the fact: code asking for the variable again
            # shows the waste recurs (it fires), not that the learned value is right.
            if good_failed:
                verdict = "contradict"
            elif good_ok:
                verdict = "confirm"
            else:
                verdict = None
            verdicts[f.id] = fold_once(f, verdict, fired, exercised)

        # ---- Boundary: hosts refused ----
        fetches = by_intent.get("fetch_remote", [])
        failed_hosts = Counter(
            h for o in fetches if o.outcome in NETWORK_ERRORS
            for h in o.hosts if not is_loopback_host(h)
        )
        new_failed_hosts = Counter(
            h for o in fetches if o.outcome in NETWORK_ERRORS and new_call(o.call)
            for h in o.hosts if not is_loopback_host(h)
        )
        ok_hosts = {
            h for o in fetches if o.outcome == "ran"
            for h in o.hosts if not is_loopback_host(h)
        }
        fid = "boundary:fetch_remote"
        f = self.facts.get(fid)
        if f is None and failed_hosts:
            f = EnvFact(fid, "boundary", high=True, params={"hosts": {}})
            self.facts[fid] = f
        if f is not None:
            for h, n in new_failed_hosts.items():
                f.params["hosts"][h] = f.params["hosts"].get(h, 0) + n
            known = set(f.params["hosts"])
            exercised = any(o.hosts for o in fetches)
            fired = bool(failed_hosts)
            if ok_hosts & known:
                verdict = "contradict"
            elif failed_hosts:
                verdict = "confirm"
            else:
                verdict = None
            verdicts[fid] = fold_once(f, verdict, fired, exercised)

        # ---- EmptyProbe: refs beyond the checkout ----
        probes = [o for o in by_intent.get("probe_vcs_refs", []) if o.outcome in ("hit", "empty")]
        fid = "empty_probe:vcs_refs"
        f = self.facts.get(fid)
        if f is None and probes:
            f = EnvFact(fid, "empty_probe", high=True, params={"kinds": {}})
            self.facts[fid] = f
        if f is not None:
            for o in probes:
                if new_call(o.call):
                    f.params["kinds"][o.probe] = f.params["kinds"].get(o.probe, 0) + 1
            exercised = bool(probes)
            fired = exercised
            if any(o.outcome == "hit" for o in probes):
                verdict = "contradict"
            elif probes:
                verdict = "confirm"
            else:
                verdict = None
            verdicts[fid] = fold_once(f, verdict, fired, exercised)

        # ---- Generic plugin-wide deterministic families (D2/D3) ----
        cmd_repairs = digest.get("cmd_repairs") or []
        cmd_contras = digest.get("cmd_contradictions") or []
        constraints = digest.get("runtime_constraints") or []
        edited_paths = set(digest.get("edited_paths") or ())
        coedit_pairs = digest.get("coedit_pairs") or []
        read_docs = digest.get("read_docs") or []
        repo_top = digest.get("top") or digest.get("root")

        if self.vocab.generic:
            # 1. CmdRepair: causally linked failure-to-repair patterns
            repaired_keys = set()
            for r in cmd_repairs:
                a_f, b_f, sig = r.get("a_form", ""), r.get("b_form", ""), r.get("sig", "")
                if not (a_f and b_f and sig):
                    continue
                if not safety.is_safe_cmd_repair(sig, a_f, b_f)[0]:
                    continue
                if "~" in a_f or "~" in b_f:
                    continue
                fid = f"cmd_repair:{sig}:{a_f}->{b_f}"
                repaired_keys.add(fid)
                if fid not in self.facts:
                    self.facts[fid] = EnvFact(fid, "cmd_repair", high=False, params={
                        "sig": sig, "a_form": a_f, "b_form": b_f,
                        "kind": r.get("kind", ""), "requires_path": r.get("requires_path", ""),
                        "detail": r.get("detail", ""),
                    })
            contra_pairs = {(c.get("sig", ""), c.get("a_form", "")) for c in cmd_contras}
            for f in [x for x in self.facts.values() if x.family == "cmd_repair"]:
                repaired_now = f.id in repaired_keys
                sig_a = (f.params.get("sig", ""), f.params.get("a_form", ""))
                contradicted = (not repaired_now) and (sig_a in contra_pairs)
                prevented = (f.id in injected and not contradicted and not repaired_now
                             and bool(obs))
                fired = repaired_now or prevented
                exercised = repaired_now or contradicted or prevented
                if repaired_now:
                    verdict = "confirm"
                elif contradicted:
                    verdict = "contradict"
                else:
                    verdict = None
                verdicts[f.id] = fold_once(f, verdict, fired, exercised)

            # 2. RuntimeConstraint: non-overridable shell/runtime constraints (high stakes)
            seen_cids = set()
            for c in constraints:
                kind, param = c.get("kind", ""), c.get("param", "")
                if not kind or not param:
                    continue
                fid = f"runtime_constraint:{kind}:{param}"
                seen_cids.add(fid)
                if fid not in self.facts:
                    self.facts[fid] = EnvFact(fid, "runtime_constraint", high=True,
                                              params={"kind": kind, "param": param})
            for f in [x for x in self.facts.values() if x.family == "runtime_constraint"]:
                hit = f.id in seen_cids
                prevented = f.id in injected and not hit and bool(obs)
                fired = hit or prevented
                exercised = fired
                verdict = "confirm" if hit else None
                verdicts[f.id] = fold_once(f, verdict, fired, exercised)

            # 3. FileRelation: statically verifiable source <-> test / companion associations
            # Keep 1-shot unverified pairs in lightweight `pending_relations` so state stays compact.
            pair_ids = set()
            passed_tests = set(digest.get("passed_test_paths", ()))
            for ce in coedit_pairs:
                src, dst, kind = ce.get("src", ""), ce.get("dst", ""), ce.get("kind", "")
                if not (src and dst and kind):
                    continue
                fid = f"file_relation:{kind}:{src}->{dst}"
                if fid in pair_ids:
                    continue
                link = static_link_kind(repo_top, src, dst, kind=kind) if repo_top else ""
                if link == "source_text" and dst not in passed_tests:
                    continue
                pair_ids.add(fid)
                if not once(fid, "pair"):
                    continue          # an earlier fold of this conversation counted the pair
                if fid not in self.facts:
                    strong = is_strong_relation_evidence(kind, link)
                    first_now = self.pending_relations.get(fid)
                    if not strong and first_now is None:
                        if len(self.pending_relations) < 2000:
                            self.pending_relations[fid] = self.now
                        continue
                    f_new = EnvFact(fid, "file_relation", high=False, params={
                        "src": src, "dst": dst, "kind": kind, "static_link": link,
                    })
                    if first_now is not None:
                        f_new.life.confirms.append((first_now, []))
                        f_new.life.fire_num = 1
                        f_new.life.fire_den = 1
                        self.pending_relations.pop(fid, None)
                    self.facts[fid] = f_new
                elif repo_top:
                    self.facts[fid].params["static_link"] = link
                if link == "source_text":
                    p = self.facts[fid].params
                    p["text_verifications"] = min(3, p.get("text_verifications", 0) + 1)
            for f in [x for x in self.facts.values() if x.family == "file_relation"]:
                src, dst = f.params.get("src", ""), f.params.get("dst", "")
                hit = f.id in pair_ids
                # Exercised whenever this session edited the source file.
                exercised = hit or (src in edited_paths)
                fired = hit
                verdict = "confirm" if hit else None
                verdict, fired, exercised = fold_once(f, verdict, fired, exercised)
                # Strong-import accelerated promotion: 2 independent sessions with AST/include/JS
                # import (or exact test stem for source_to_test). Weak lexical/coedit stays K_PROMOTE=3.
                if (f.state == "CANDIDATE"
                        and is_strong_relation_evidence(
                            f.params.get("kind", ""), f.params.get("static_link", "")
                        )
                        and len(f.life.confirms) >= 2 and f.life.fire_den >= 2
                        and f.firing_rate() >= 0.50):
                    f.life.state, f.life.promoted_at = "ACTIVE", self.now
                verdicts[f.id] = (verdict, fired, exercised)

            # 4. AnchorDoc: recurring non-root subdirectory guides read before editing
            doc_ids = set()
            for rd in read_docs:
                doc, subtree = rd.get("doc", ""), rd.get("subtree", "repo")
                if not doc:
                    continue
                fid = f"anchor_doc:{subtree}:{doc}"
                doc_ids.add(fid)
                if fid not in self.facts:
                    self.facts[fid] = EnvFact(fid, "anchor_doc", high=False, params={
                        "doc": doc, "subtree": subtree,
                    })
            for f in [x for x in self.facts.values() if x.family == "anchor_doc"]:
                subtree = f.params.get("subtree", "repo")
                hit = f.id in doc_ids
                if subtree == "repo":
                    in_sub = bool(edited_paths)
                else:
                    in_sub = any(ep == subtree or ep.startswith(subtree + "/") for ep in edited_paths)
                exercised = hit or in_sub
                fired = hit or (f.id in injected and in_sub)
                verdict = "confirm" if hit else None
                verdicts[f.id] = fold_once(f, verdict, fired, exercised)

        if canonical_id:
            entry = {"content_hash": c_hash, "n_calls": total_calls,
                     "credits": {fid: kinds for fid, kinds in credits.items() if kinds}}
            if is_resume:
                entry["folds"] = int(prev_ing.get("folds") or 1) + 1
                if rewritten or int(prev_ing.get("rewritten") or 0):
                    entry["rewritten"] = int(prev_ing.get("rewritten") or 0) + bool(rewritten)
            # Re-inserted, so eviction (oldest first) keeps recently extended conversations.
            self.ingested.pop(canonical_id, None)
            self.ingested[canonical_id] = entry
            while len(self.ingested) > MAX_INGESTED:
                self.ingested.pop(next(iter(self.ingested)), None)
        if c_hash:
            self.ingested_hashes.add(c_hash)
            if len(self.ingested_hashes) > MAX_INGESTED:
                self.ingested_hashes = set(sorted(self.ingested_hashes)[-MAX_INGESTED:])
        self.last_digest = {"iid": iid, "native_id": canonical_id, "resolved": resolved,
                            "injected": sorted(delivered), "verdicts": verdicts,
                            "n_calls": digest["n_calls"], "total_calls": total_calls,
                            "n_obs": len(obs), "n_env": len(env), "n_edited": len(files),
                            "n_cmd_repairs": len(cmd_repairs), "n_coedits": len(coedit_pairs),
                            "n_constraints": len(constraints), "n_anchors": len(read_docs),
                            "extraction_version": self.extraction_version,
                            "observation_root": digest.get("root"),
                            "verified_repair_forms": digest.get("verified_repair_forms", []),
                            "repair_witnesses": {fid: sorted(forms) for fid, forms
                                                 in repair_witnesses.items()}}
        if is_resume:
            self.last_digest["resumed"] = True
            self.last_digest["rewritten"] = bool(rewritten)
        if publish_shared:
            meta = publish_shared if isinstance(publish_shared, dict) else {}
            key = f"{canonical_id or iid}|{c_hash}"
            self.shared_obligations.pop(key, None)
            self.shared_obligations[key] = dict(meta, **{
                "session_id": iid, "logical_session_id": canonical_id or iid,
                "content_hash": c_hash, "at": time.time(),
                "digest": {k: self.last_digest[k] for k in (
                    "verdicts", "verified_repair_forms", "observation_root", "repair_witnesses")}})
            while len(self.shared_obligations) > MAX_INGESTED:
                self.shared_obligations.pop(next(iter(self.shared_obligations)), None)
        self.drop_forgotten()
        self.last_injected = set()
        self.delivered_exposures = {}
        self.now += 1

    # ---- persistence -------------------------------------------------------------
    @staticmethod
    def _path(root, repo):
        d = os.path.join(root, STATE_SUBDIR)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, repo_filename(repo) + ".json")

    def save(self, root):
        write_json_atomic(self._path(root, self.repo), {
            "repo": self.repo, "now": self.now, "opt_tokens": 0.0, "vocab": self.vocab.name,
            "extraction_version": self.extraction_version,
            "evidence_schema": self.evidence_schema,
            "curation_seq": self.curation_seq,
            "facts": {k: f.to_dict() for k, f in self.facts.items()},
            "pending_relations": self.pending_relations,
            "forgotten": self.forgotten,
            "ingested": self.ingested,
            "ingested_hashes": sorted(self.ingested_hashes),
            "shared_obligations": self.shared_obligations})

    @classmethod
    def load(cls, repo, root, runner=None, model="agent", vocab=None, max_facts=None,
             max_tokens=None, retrieval="expanded", extraction_version=None, procedures=True,
             provisional=False):
        self = cls(repo, vocab=vocab, max_facts=max_facts, max_tokens=max_tokens,
                   retrieval=retrieval, extraction_version=extraction_version,
                   procedures=procedures, provisional=provisional)
        p = self._path(root, repo)
        if not os.path.exists(p):
            return self
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        self.now = d.get("now", 0)
        self.extraction_version = int(d.get("extraction_version", 1))
        self.evidence_schema = int(d.get("evidence_schema", 1))
        self.curation_seq = int(d.get("curation_seq", 0))
        for key, record in d.get("facts", {}).items():
            try:
                fact = EnvFact.from_dict(record)
                if fact.id == key and isinstance(fact.params, dict):
                    self.facts[key] = fact
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
        self.pending_relations = dict(d.get("pending_relations") or {})
        self.forgotten = dict(d.get("forgotten") or {})
        self.ingested = dict(d.get("ingested") or {}) if isinstance(d.get("ingested"), dict) else {}
        raw_hashes = d.get("ingested_hashes")
        self.ingested_hashes = set(raw_hashes) if isinstance(raw_hashes, list) else set()
        obl = d.get("shared_obligations")
        self.shared_obligations = dict(obl) if isinstance(obl, dict) else {}
        self.drop_forgotten()
        return self

    # ---- telemetry ---------------------------------------------------------------
    def debug_row(self):
        row = {}
        for k, f in self.facts.items():
            row[k] = {"state": f.state, "fire": f"{f.life.fire_num}/{f.life.fire_den}",
                      "rate": round(f.firing_rate(), 2), "inject": f.injectable(),
                      "claim": f.claim()[:120], "family": f.family}
        row["_profile"] = "envfacts"
        row["_vocab"] = self.vocab.name
        if self.last_digest:
            row["_task"] = self.last_digest
        return row
