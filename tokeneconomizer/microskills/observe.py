"""What a finished session shows about its environment: classified commands and outcomes.

Each shell command is split into segments, and each segment is classified by INTENT (run the
interpreter, run the tests, use the package tool, fetch from a host, probe the VCS) and FORM
(how it was spelled: `python -m pytest`, `/opt/env/bin/python -m pytest`, `cd tests && python
runtests.py`). Its outcome is read off the output as an environmental error class
(`module_missing`, `command_missing`, `connection_refused`, ...) or a sign that tests ran.
Nothing here names a path, a repository or a harness: the words that name intents are a
`Vocabulary` the domain supplies, so the same reader handles a Python/git and a Node/npm
repository. `observe_task` returns everything the environment-fact families need from one
session.
"""
import ast
import os
import posixpath
import re
import shlex
from dataclasses import dataclass

from ..trace import (normalize_execution_call,
                     strip_rtk_prefix, tool_kind)
from ..trace.calls import load_call_records
from . import safety
from .lifecycle import edited_files, edited_pyfiles
from .safety import is_loopback_host


# --------------------------------------------------------------------------------------
# vocabulary -- the domain-supplied words that name intents (never harness constants)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Vocabulary:
    """What the families recognise as an interpreter, a test runner, a package tool, a
    fetcher, an environment probe. A domain adapter supplies one (`env_vocabulary()`); the
    families themselves are the same for every vocabulary."""
    name: str
    interpreters: frozenset       # executables that run the language
    canonical_interpreter: str    # how a shebang-run script is spelled as a form
    runner_heads: frozenset       # bare test-runner executables
    runner_scripts: tuple         # scripts that ARE the runner when an interpreter runs them
    runner_modules: frozenset     # `<interpreter> -m <module>` runners
    package_tools: frozenset
    fetch_heads: frozenset = frozenset({"curl", "wget"})
    env_probe_heads: frozenset = frozenset({"which", "command", "type", "whereis"})
    # Tools whose `<tool> test` runs the tests.
    task_heads: frozenset = frozenset({"make", "npm", "yarn", "pnpm", "cargo", "go"})
    # Executables that build, compile, lint or type-check (the `run_build` intent).
    build_heads: frozenset = frozenset()
    # The language-neutral reading the plugin uses: builds and checks are an intent of their
    # own, every edited file counts, and the proposer reads the generic digest
    # (`distiller.build_generic_digest`). The experiments' vocabularies keep their narrower one.
    generic: bool = False


PYTHON_GIT = Vocabulary(
    name="python-git",
    interpreters=frozenset({"python", "python2", "python3", "pypy", "pypy3", "py"}),
    canonical_interpreter="python",
    runner_heads=frozenset({"pytest", "py.test", "tox", "nox", "nosetests", "trial"}),
    runner_scripts=("runtests.py", "bin/test", "bin/doctest", "manage.py"),
    runner_modules=frozenset({"pytest", "unittest", "nose", "django", "tox", "nox"}),
    package_tools=frozenset({"pip", "pip3", "conda", "mamba", "poetry", "pipenv", "uv",
                             "apt", "apt-get"}),
)

NODE_WEB = Vocabulary(
    name="node-web",
    interpreters=frozenset({"node", "nodejs", "deno", "bun", "tsx", "ts-node"}),
    canonical_interpreter="node",
    runner_heads=frozenset({"jest", "vitest", "mocha", "playwright", "cypress", "ava",
                            "karma"}),
    runner_scripts=(),
    runner_modules=frozenset(),
    package_tools=frozenset({"npm", "yarn", "pnpm", "corepack", "apt", "apt-get"}),
)

# The plugin's: every ecosystem at once, since a repository a person works in may mix them.
GENERIC = Vocabulary(
    name="generic",
    interpreters=PYTHON_GIT.interpreters | NODE_WEB.interpreters
    | frozenset({"ruby", "perl", "php", "Rscript", "julia", "lua", "elixir"}),
    canonical_interpreter="python",
    runner_heads=PYTHON_GIT.runner_heads | NODE_WEB.runner_heads
    | frozenset({"rspec", "phpunit", "ctest", "bats"}),
    runner_scripts=PYTHON_GIT.runner_scripts,
    runner_modules=PYTHON_GIT.runner_modules,
    package_tools=PYTHON_GIT.package_tools | NODE_WEB.package_tools
    | frozenset({"gem", "bundle", "composer", "cargo", "go", "mvn", "gradle", "dotnet", "brew",
                 "rustup", "pyenv", "nvm", "asdf"}),
    task_heads=frozenset({"make", "npm", "yarn", "pnpm", "cargo", "go", "mvn", "gradle",
                          "gradlew", "dotnet", "mix", "swift", "rake"}),
    build_heads=frozenset({"make", "cmake", "ninja", "bazel", "tsc", "eslint", "prettier",
                           "ruff", "flake8", "pylint", "mypy", "pyright", "black", "isort",
                           "golangci-lint", "gcc", "g++", "clang", "javac", "webpack", "vite",
                           "pre-commit", "shellcheck"}),
    generic=True,
)
# `<tool> build`, `npm run lint`, ...: what a generic reading counts as building or checking.
BUILD_SUBS = frozenset({"build", "check", "compile", "lint", "vet", "typecheck", "type-check",
                        "clippy", "package", "verify", "fmt", "format"})
_RUN_SCRIPT_HEADS = frozenset({"npm", "yarn", "pnpm", "bun"})

DEFAULT_VOCAB = PYTHON_GIT
GIT_FETCH_SUBS = frozenset({"fetch", "clone", "pull", "ls-remote"})
GIT_PROBE_SUBS = frozenset({"remote", "branch", "tag", "fsck", "stash", "show-ref",
                            "for-each-ref"})
# Wrappers a command can be typed behind, each with its options that take a value: `sudo -u bob
# pytest` and `nice -n 10 pytest` are pytest runs, not a command named `-u` or `-n`.
# loopguard/shell_edits.py keeps the same table for the edits it reads (`_WRAPPERS`).
PREFIX_HEADS = {
    "sudo": frozenset({"-u", "-g", "-p", "-C", "-D", "-R", "-r", "-t", "-T", "-U", "--user",
                       "--group", "--prompt", "--close-from", "--chdir", "--chroot", "--role",
                       "--type", "--command-timeout", "--other-user"}),
    "env": frozenset({"-u", "-C", "-S", "--unset", "--chdir", "--split-string"}),
    "time": frozenset({"-f", "-o", "--format", "--output"}),
    "exec": frozenset({"-a"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "nohup": frozenset(),
    "timeout": frozenset({"-s", "-k", "--signal", "--kill-after"}),
}
# `env` options that change the environment or the directory the command runs in, which the
# command's form leaves out, as it leaves out a `VAR=value`.
_ENV_CHANGES_RE = re.compile(r"^(?:-$|-[a-zA-Z0-9]*[iuCS]|"
                             r"--(?:ignore-environment|unset|chdir|split-string)\b)")
_PASSTHROUGH = frozenset({"cd", "echo", "head", "tail", "cat", "sort", "uniq", "tee", "true",
                          "printf", "less", "more"})

_ACTIVATE_RE = re.compile(r"^(?:source|\.)\s+\S*activate\s+([\w.-]+)\s*$")
_VENV_ACTIVATE_RE = re.compile(r"^(?:source|\.)\s+(['\"]?)([^\s;&|'\"]*bin/activate)\1\s*$")
_CD_RE = re.compile(r"^cd\s+(['\"]?)([^\s;&|'\"]+)\1\s*$")
_CD_FAILED_RE = re.compile(r"\bcd: [^\n]*: (?:No such file or directory|Not a directory)")
_CONDA_ACTIVATE_RE = re.compile(r"^(?:conda|mamba)\s+activate\s+([\w.-]+)\s*$")
# The environment by name (`-n ml`) or by path (`-p ./env`); micromamba takes the same options.
_CONDA_RUN_RE = re.compile(r"^(conda|mamba|micromamba)\s+run\s+"
                           r"(?:--no-capture-output\s+|--live-stream\s+)*"
                           r"(?:(?:-n|--name)(?:\s+|=)([\w.-]+)|"
                           r"(?:-p|--prefix)(?:\s+|=)([^\s;&|'\"]+))\s+")
# The verb stays as typed in the form: `bundle exec rspec` is not `bundle run rspec`, which Bundler
# has no command for, and `pnpm run jest` runs a `package.json` script named `jest`, not the
# binary `pnpm exec jest` runs.
_TOOL_RUN_RE = re.compile(r"^(poetry|pipenv|uv|pdm|hatch|rye|npx|bundle|yarn|pnpm)\s+(run|exec)\s+")
# A Python launcher's own options before the command (`uv run --frozen --extra test pytest`), of
# which these take a value; a bare `--` ends them. They stay in the form: an extra, a group or a
# `--with` is often what makes the command work.
_PY_LAUNCHERS = frozenset({"poetry", "pipenv", "uv", "pdm", "hatch", "rye"})
_RUN_OPTION_RE = re.compile(r"^(?:((?:--with(?:-editable|-requirements)?|--extra|"
                            r"--(?:only-|no-)?group|--python|-p|--package|--project|--directory|"
                            r"--env-file|--index|--pyproject)(?:=|\s+)[^\s-]\S*|"
                            r"--?[A-Za-z][\w-]*(?:=\S+)?)|--)\s+")
# `pixi run`'s own options (pixi's CLI reference), of which these take a value; its `-m` is the
# manifest path, not a module. Its dry run (`-n`, `--dry-run`) only prints the command.
_PIXI_RUN_RE = re.compile(r"^pixi\s+run\s+")
_PIXI_OPTION_RE = re.compile(r"^(?:((?:-[epmws]|--(?:environment|platform|manifest-path|workspace|"
                             r"script|config-file|auth-file|concurrent-downloads|"
                             r"concurrent-solves|pinning-strategy|pypi-keyring-provider|"
                             r"tls-root-certs))(?:=|\s+)[^\s-]\S*|"
                             r"--?[A-Za-z][\w-]*(?:=\S+)?)|--)\s+")
# A dry run: `--dry-run`, or `-n`, alone or among short flags (`-xn`).
_DRY_RUN_RE = re.compile(r"--dry-run|-[A-Za-z]*n[A-Za-z]*")


def _past_options(body, option_re):
    """`body` past a launcher's own options, and those options as typed; a bare `--` ends them."""
    opts = []
    while o := option_re.match(body):
        body = body[o.end():]
        if o.group(1) is None:                   # `--`: the command follows
            break
        opts.append(" ".join(o.group(1).split()))
    return body, opts
_NPX_RE = re.compile(r"^npx\s+(?:(?:--yes|-y|--no-install|--no)\s+)*")
# Launchers that fetch and run a Python tool in a throwaway environment (generic reading only).
_TOOL_LAUNCH_RE = re.compile(r"^(uvx|uv\s+tool\s+run|pipx\s+run)\s+")
_INTERP_VERSIONED_RE = re.compile(r"^(?:python|node)\d(?:\.\d+)?$")
_ENV_ASSIGN_RE = re.compile(r"^(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"[^\"]*\"|'[^']*'|\S+)\s+)+")
_ASSIGN_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAP_RE = re.compile(r"^/bin/(?:ba)?sh\s+-l?c\s+(.*)$", re.S)
# The shells a command can come wrapped in. Codex records each call as `<shell> -lc '<script>'`,
# the shell by name or by path: `bash`, `/bin/bash`, and the user's `/bin/zsh` on macOS.
# loopguard/turn.py reads the same wrappers (`_SHELLS`).
_WRAP_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
_WRAP_OPTION_RE = re.compile(r"-[a-z]*c")
_HEREDOC_RE = re.compile(r"(?<!<)<<(?!<)-?\s*['\"]?(\w+)['\"]?[^\n]*\n.*?\n\s*\1\b", re.S)
_URL_HOST_RE = re.compile(r"https?://([^/\s'\"`]+)")

# Error classes an ENVIRONMENT produces (as opposed to the code under test). Order matters:
# the first match names the class.
ERROR_CLASSES = (
    ("module_missing", re.compile(r"ModuleNotFoundError|No module named|Cannot find module|"
                                  r"ERR_MODULE_NOT_FOUND", re.I)),
    ("bad_interpreter", re.compile(r"bad interpreter:\s*No such file or directory", re.I)),
    ("command_missing", re.compile(r"command not found|: not found\b|is not recognized", re.I)),
    # The interpreter started, but the script it was told to run is not where it looked:
    # `python runtests.py` outside the directory that has it.
    ("script_missing", re.compile(r"can't open file .*No such file or directory", re.I)),
    ("permission_denied", re.compile(r"Permission denied|EACCES", re.I)),
    ("usage_error", re.compile(r"(?m)^usage:|unrecognized arguments|no such option|"
                               r"error: argument|unknown option", re.I)),
    ("connection_refused", re.compile(r"Connection refused|Failed to connect to|"
                                      r"couldn't connect to|Could not connect|ECONNREFUSED", re.I)),
    ("name_resolution", re.compile(r"Could not resolve host|Temporary failure in name "
                                   r"resolution|Name or service not known|getaddrinfo|"
                                   r"nodename nor servname|ENOTFOUND", re.I)),
    ("unreachable", re.compile(r"Network is unreachable|No route to host|Connection timed out|"
                               r"Operation timed out|timed out after|ETIMEDOUT", re.I)),
)
NETWORK_ERRORS = frozenset({"connection_refused", "name_resolution", "unreachable"})
# The command a "not found" line names: `bash: ruff: command not found`, `/bin/sh: 1: ruff: not
# found`, `zsh: command not found: ruff`, `'ruff' is not recognized ...`.
_NOT_FOUND_NAME_RE = re.compile(r"([^\s:'\"]+):\s+(?:command\s+)?not found\b(?!:)|"
                                r"command not found:\s+(\S+)|'([^']+)' is not recognized", re.I)
FORM_ERRORS = frozenset({"module_missing", "bad_interpreter", "command_missing",
                         "script_missing", "usage_error", "permission_denied"})

# What "the probe returned something" looks like, per VCS probe kind. Deliberately narrow
# patterns so the output of an unrelated segment in a compound command cannot masquerade
# as a hit.
_PROBE_HIT = {
    "remote": re.compile(r"(?m)^\S+\s+\S+\s+\((?:fetch|push)\)\s*$"),
    "branch": re.compile(r"(?m)^\s*remotes/\S+"),
    "tag": re.compile(r"(?m)^v?\d+(?:\.\d+)+(?:[a-z]+\d*|\.post\d+|-\S+)?\s*$"),
    "fsck": re.compile(r"(?m)^(?:unreachable|dangling)\s+(?:commit|tree|blob|tag)\s+[0-9a-f]{7,}"),
    "stash": re.compile(r"(?m)^stash@\{\d+\}"),
    "refs": re.compile(r"(?m)^[0-9a-f]{7,}\s+refs/"),
}


# --------------------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------------------
def unwrap(cmd):
    """Strip an agent's `/bin/bash -lc "<cmd>"` wrapper, if present: any of `_WRAP_SHELLS`, by
    name or by path, with `-c` among its options."""
    cmd = cmd or ""
    try:
        parts = shlex.split(cmd)
    except ValueError:
        parts = []
    if (len(parts) == 3 and posixpath.basename(parts[0]) in _WRAP_SHELLS
            and _WRAP_OPTION_RE.fullmatch(parts[1])):
        return parts[2]
    m = _WRAP_RE.match(cmd.strip())
    if not m:
        return cmd
    inner = m.group(1).strip()
    if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in "\"'":
        q = inner[0]
        inner = inner[1:-1]
        if q == '"':
            inner = inner.replace('\\"', '"').replace("\\$", "$").replace("\\\\", "\\")
    return inner


def segments(cmd):
    """Split a shell command into simple segments on && || ; | and newlines, outside quotes.
    Heredoc bodies are elided first so their contents are never mistaken for commands."""
    cmd = _HEREDOC_RE.sub(lambda m: m.group(0).split("\n", 1)[0] + " <heredoc>", cmd or "")
    out, buf, q, i = [], [], None, 0
    while i < len(cmd):
        c = cmd[i]
        if q:
            buf.append(c)
            if c == q:
                q = None
            elif c == "\\" and i + 1 < len(cmd):
                buf.append(cmd[i + 1]); i += 1
        elif c in "\"'":
            q = c; buf.append(c)
        elif c == "\n" or c == ";" or c == "|" or (c == "&" and cmd[i:i + 2] == "&&"):
            out.append("".join(buf)); buf = []
            if cmd[i:i + 2] in ("&&", "||"):
                i += 1
        else:
            buf.append(c)
        i += 1
    out.append("".join(buf))
    return [s.strip().strip("()").strip() for s in out if s.strip().strip("()").strip()]


def _tokens(seg):
    return seg.split()


class Observation:
    """One classified command segment."""
    __slots__ = ("call", "intent", "form", "head", "prefix", "hosts", "probe", "outcome",
                 "segment", "labels", "label_err", "loaded", "tests_ran", "env", "env_sets",
                 "not_found", "imports", "missing_module")

    def __init__(self, call, intent, form, head, prefix, segment, hosts=(), probe=None):
        self.call, self.intent, self.form, self.head, self.prefix = call, intent, form, head, prefix
        self.segment, self.hosts, self.probe, self.outcome = segment, tuple(hosts), probe, None
        self.labels, self.label_err, self.loaded = (), False, False
        self.tests_ran = False
        self.env = False          # typed with `VAR=value` before it, which its form leaves out
        # Those `VAR=value` settings, {var: value}; None when the environment was changed in a
        # way no setting spells (`env -u VAR`, `env -i`).
        self.env_sets = {}
        # The "command not found" line names this command, not one it started (`make` running
        # a recipe whose `cc` is missing prints `/bin/sh: 1: cc: not found`).
        self.not_found = False
        self.imports, self.missing_module = (), ""

    def __repr__(self):
        return f"Obs({self.intent},{self.form!r},{self.outcome})"


def repository_top(start):
    """The repository a directory belongs to: the nearest directory at or above `start` that
    holds a `.git` (a directory, or a worktree's file); None when there is none on disk, or
    `start` itself is gone (a removed checkout must not borrow an enclosing repository)."""
    if not start or not os.path.isabs(start) or not os.path.isdir(start):
        return None
    d = os.path.normpath(start)
    while True:
        if os.path.exists(os.path.join(d, ".git")):
            return d
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up


def _cd_target(cur, target, root=None, top=None):
    """Where `cd target` from `cur` lands, relative to the directory the session started in
    ("" for that directory itself); None when it leaves it or cannot be told (`~`, `$VAR`,
    `-`, an absolute path with no known start).

    A session started in a subdirectory of its repository (`top`) that changes up to the
    repository's top runs what a session started there runs: `cd <top> && pytest` is the plain
    `pytest`, not a form of its own spelled with one machine's path. Any other directory above
    the start is taken as typed: relative to `top` it would hold only for sessions that start
    there."""
    if not target or target[0] in "~$-":
        return None
    # The command is shell text (Git Bash on Windows too), so its paths are compared in one
    # POSIX spelling: `C:\r`, `C:/r` and `/c/r` are the same directory.
    target, cur = _shell_path(target), _shell_path(cur or ".")
    if _shell_isabs(target):
        if not root:
            return None
        rel = posixpath.relpath(posixpath.normpath(target), posixpath.normpath(_shell_path(root)))
    else:
        rel = posixpath.normpath(posixpath.join(cur, target))
    if rel == ".":
        return ""
    if rel == ".." or rel.startswith("../"):
        if not (top and root):
            return None
        at = posixpath.normpath(posixpath.join(_shell_path(root), rel))
        return "" if at == posixpath.normpath(_shell_path(top)) else None
    return rel


_DRIVE_RE = re.compile(r"^/([A-Za-z])(?=/|$)|^([A-Za-z]):(?=/|$)")


def _shell_path(p):
    """`p` with forward slashes and a Windows drive spelled `c:` (from a backslashed `C:`, `C:/`
    or `/c/`); a POSIX path is returned as it is."""
    p = p.replace("\\", "/") if os.sep == "\\" else p
    m = _DRIVE_RE.match(p)
    if m and os.sep == "\\":
        p = (m.group(1) or m.group(2)).lower() + ":" + p[m.end():]
    return p


def _shell_isabs(p):
    return p.startswith("/") or (os.sep == "\\" and bool(re.match(r"^[a-z]:(/|$)", p)))


def classify_command(cmd, call_index=0, vocab=None, cwd="", root=None, top=None):
    """Observations for one shell command (possibly compound). Activation prefixes carry
    across the segments of one command, which is how `source activate X && python ...`
    becomes a single form. `vocab` names the domain's intents (default Python/git).

    `cwd` is the directory the command started in, relative to the one the session started
    in (`root`, an absolute path when known): a shell that keeps its directory between calls
    runs a bare `python runtests.py` in `tests/` after an earlier `cd tests`, and that is the
    same form as `cd tests && python runtests.py` typed at the start. `top` is the repository
    `root` lies in (`repository_top`), for a `cd` up to it from a subdirectory (`_cd_target`)."""
    vocab = vocab or DEFAULT_VOCAB
    obs = []
    carried = ""
    here = cwd or ""
    cd = f"cd {here} &&" if here else ""
    for seg in segments(unwrap(cmd)):
        # Transparent wrappers first: `K=V rtk pytest`, `rtk K=V pytest` and `rtk proxy pytest`
        # are all a pytest run. rtk's Codex mode puts that prefix on every command the agent
        # types (trace.strip_rtk_prefix), and a first-token vocabulary that did not remove it
        # would form no fact at all on the very arm that stacks injection on rtk.
        typed = seg.strip()
        settings = _assignments(_ENV_ASSIGN_RE.match(typed))
        seg = _ENV_ASSIGN_RE.sub("", typed).strip()
        assigned = seg != typed
        unwrapped = strip_rtk_prefix(seg).strip()
        settings.update(_assignments(_ENV_ASSIGN_RE.match(unwrapped)))
        seg = _ENV_ASSIGN_RE.sub("", unwrapped).strip()
        assigned = assigned or seg != unwrapped
        if not seg:
            continue
        # A directory change is part of how the rest of the command runs: `cd tests && python
        # runtests.py` works where a bare `python runtests.py` does not, so it is carried into
        # the forms that follow, as an activation is.
        m = _CD_RE.match(seg)
        if m:
            there = _cd_target(here, m.group(2), root, top) if here is not None else None
            if there is None:
                here, cd = None, f"cd {m.group(2)} &&"
            else:
                here, cd = there, (f"cd {there} &&" if there else "")
            continue
        m = _ACTIVATE_RE.match(seg) or _CONDA_ACTIVATE_RE.match(seg)
        if m:
            carried = f"{seg.split()[0] if seg.startswith(('conda', 'mamba')) else 'source'} activate {m.group(1)} &&"
            if carried.startswith("conda") or carried.startswith("mamba"):
                carried = f"conda activate {m.group(1)} &&"
            continue
        m = _VENV_ACTIVATE_RE.match(seg)
        if m:
            vpath = m.group(2)
            if not vpath.startswith(("/", "~", "$", "..")) and "/tmp/" not in vpath:
                clean_vpath = vpath[2:] if vpath.startswith("./") else vpath
                carried = f"source {clean_vpath} &&"
            continue
        prefix = " ".join(x for x in (cd, carried) if x)
        body = seg
        m = _CONDA_RUN_RE.match(body)
        if m:
            launcher = "micromamba" if m.group(1) == "micromamba" else "conda"
            env = f"-n {m.group(2)}" if m.group(2) else f"-p {m.group(3)}"
            prefix = (prefix + " " if prefix else "") + f"{launcher} run {env}"
            body = body[m.end():]
        m = _PIXI_RUN_RE.match(body)
        if m:
            body, opts = _past_options(body[m.end():], _PIXI_OPTION_RE)
            if any(_DRY_RUN_RE.fullmatch(opt) for opt in opts):
                continue
            prefix = (prefix + " " if prefix else "") + " ".join(["pixi run", *opts])
        m = _TOOL_RUN_RE.match(body)
        if m:
            launcher = [f"{m.group(1)} {m.group(2)}"]
            body = body[m.end():]
            if m.group(1) in _PY_LAUNCHERS:
                body, opts = _past_options(body, _RUN_OPTION_RE)
                launcher += opts
            prefix = (prefix + " " if prefix else "") + " ".join(launcher)
        else:
            m = _NPX_RE.match(body)
            if m and m.end() > 0:
                prefix = (prefix + " " if prefix else "") + "npx"
                body = body[m.end():]
            elif vocab.generic and (m := _TOOL_LAUNCH_RE.match(body)):
                launcher = "pipx run" if m.group(1).startswith("pipx") else "uvx"
                prefix = (prefix + " " if prefix else "") + launcher
                body = body[m.end():]
        toks = _tokens(body)
        while toks and (toks[0] in PREFIX_HEADS or _ASSIGN_TOKEN_RE.match(toks[0])):
            if _ASSIGN_TOKEN_RE.match(toks[0]):          # `env VAR=value cmd`
                var, _, val = toks[0].partition("=")
                if settings is not None:
                    settings[var] = val.strip("'\"")
                assigned, toks = True, toks[1:]
            else:
                rest = _past_prefix(toks)
                if toks[0] == "env" and any(_ENV_CHANGES_RE.match(t)
                                            for t in toks[1:len(toks) - len(rest)]):
                    assigned = True                      # `env -u VAR cmd`, `env -i cmd`
                    settings = None
                toks = rest
        if not toks:
            continue
        head = toks[0]
        base = _command_base(head)
        rest = toks[1:]
        o = _classify(head, base, rest, body, prefix, seg, call_index, vocab)
        if o is not None:
            o.env = assigned
            o.env_sets = dict(settings) if (assigned and settings is not None) else (
                {} if not assigned else None)
            obs.append(o)
    return obs


_ASSIGNMENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(\"[^\"]*\"|'[^']*'|\S+)")


def _safe_settings(sets):
    return bool(sets) and all(safety.is_safe_env_assignment(k, v)[0] for k, v in sets.items())


def _assignments(match):
    """{var: value} of a run of leading `VAR=value` words (quotes removed)."""
    if not match:
        return {}
    return {m.group(1): m.group(2).strip("'\"") for m in _ASSIGNMENT_RE.finditer(match.group(0))}


def _past_prefix(toks):
    """The words after a wrapper such as `sudo` or `timeout`: past its own options (`-u bob`,
    `-Eu bob`, `-n10`, `--signal KILL`, `--`) and, for `timeout`, the duration."""
    takes_value = PREFIX_HEADS[toks[0]]
    i = 1
    while i < len(toks) and toks[i].startswith("-"):
        t = toks[i]
        i += 1
        if t == "--":
            break
        if t.startswith("--"):
            if t in takes_value:                          # `--user bob`, not `--user=bob`
                i += 1
            continue
        for n, letter in enumerate(t[1:], 2):             # `-Eu bob`, `-ubob`, `-n10`, `-10`
            if "-" + letter in takes_value:
                if n == len(t):                           # the value is the next word
                    i += 1
                break
    if toks[0] == "timeout":
        i += 1
    return toks[i:]


def _runner_script(rest, vocab):
    for t in rest:
        if t.startswith("-"):
            continue
        for s in vocab.runner_scripts:
            if t == s or t.endswith("/" + s) or t.endswith(s):
                return t.lstrip("./") if t.startswith("./") else t
        return None
    return None


# coverage.py's `run` options that take a value (`--source pkg`); the others are flags.
_COVERAGE_VALUE_OPTS = frozenset({"--rcfile", "--source", "--omit", "--include", "--data-file",
                                  "--context", "--concurrency", "--debug", "--save-signal"})


def _coverage_target(args, vocab):
    """What `coverage run <args>` runs, when it is a test runner: `-m pytest`, `manage.py`
    (given `test`) or a runner script; None for anything else."""
    i = 0
    while i < len(args) and args[i].startswith("-") and args[i] != "-m":
        i += 2 if args[i] in _COVERAGE_VALUE_OPTS else 1
    if args[i:i + 1] == ["-m"]:
        mod = args[i + 1] if i + 1 < len(args) else ""
        return f"-m {mod}" if mod in vocab.runner_modules else None
    script = _runner_script(args[i:i + 1], vocab)
    if script and (script != "manage.py" or "test" in args[i + 1:]):
        return script
    return None


# The Windows `py` launcher's choice of Python, before any other option: `-V:3.12`, or `-3.12`.
_PY_TAG_RE = re.compile(r"^-(?:V:\S+|3\S*)$")


def _classify(head, base, rest, body, prefix, seg, call, vocab):
    def form(expr):
        return (prefix + " " + expr).strip() if prefix else expr

    if base == "py" and rest and _PY_TAG_RE.match(rest[0]):     # `py -3.12 -m pytest`
        head, rest = f"{head} {rest[0]}", rest[1:]

    if base == "coverage" and rest[:1] == ["run"]:          # `coverage run -m pytest`
        target = _coverage_target(rest[1:], vocab)
        if target:
            return Observation(call, "run_tests", form(f"{head} run {target}"), head, prefix, seg)
    if base in vocab.interpreters or _INTERP_VERSIONED_RE.match(base):
        if rest and all(t in ("--version", "-V", "-VV", "-v") for t in rest):
            return Observation(call, "probe_env", form(head), head, prefix, seg)
        if "-m" in rest:
            mod = rest[rest.index("-m") + 1] if rest.index("-m") + 1 < len(rest) else ""
            after = rest[rest.index("-m") + 2:]
            if mod == "coverage" and after[:1] == ["run"]:   # `python -m coverage run -m pytest`
                target = _coverage_target(after[1:], vocab)
                if target:
                    return Observation(call, "run_tests", form(f"{head} -m coverage run {target}"),
                                       head, prefix, seg)
            if mod in vocab.runner_modules:
                return Observation(call, "run_tests", form(f"{head} -m {mod}"), head, prefix, seg)
            # `python -m mypy` runs the checker itself, not the interpreter.
            if vocab.generic and mod in vocab.build_heads:
                return Observation(call, "run_build", form(f"{head} -m {mod}"), head, prefix, seg)
        script = _runner_script(rest, vocab)
        if script and (script != "manage.py" or "test" in rest):
            return Observation(call, "run_tests", form(f"{head} {script}"), head, prefix, seg)
        return Observation(call, "run_interpreter", form(head), head, prefix, seg)
    if base in vocab.runner_heads:
        return Observation(call, "run_tests", form(head), head, prefix, seg)
    for s in vocab.runner_scripts:
        if head == s or head.endswith("/" + s) or head == "./" + s:
            if s == "manage.py" and "test" not in rest:
                break
            # A script run through its shebang is the interpreter running it; spell the
            # form that way so `./tests/runtests.py` and `python tests/runtests.py` pool.
            return Observation(call, "run_tests",
                               form(f"{vocab.canonical_interpreter} " + head.lstrip("./")),
                               head, prefix, seg)
    if base in vocab.task_heads and rest and rest[0] == "test":
        return Observation(call, "run_tests", form(f"{base} test"), head, prefix, seg)
    if vocab.generic:
        if base in _RUN_SCRIPT_HEADS and len(rest) > 1 and rest[0] == "run":
            script = rest[1]
            kind = script.split(":", 1)[0]
            if kind == "test":
                return Observation(call, "run_tests", form(f"{base} run {script}"), head, prefix,
                                   seg)
            if kind in BUILD_SUBS:
                return Observation(call, "run_build", form(f"{base} run {script}"), head, prefix,
                                   seg)
        if base in vocab.task_heads and rest and rest[0] in BUILD_SUBS:
            return Observation(call, "run_build", form(f"{base} {rest[0]}"), head, prefix, seg)
        if base in vocab.build_heads:
            return Observation(call, "run_build", form(base), head, prefix, seg)
    if base in vocab.env_probe_heads:
        return Observation(call, "probe_env", form(base), head, prefix, seg)
    if base in vocab.fetch_heads:
        hosts = [h for h in _URL_HOST_RE.findall(body) if safety.is_valid_boundary_host(h)[0]]
        return Observation(call, "fetch_remote", form(base), head, prefix, seg,
                           hosts=hosts)
    if base == "git" and rest:
        sub = rest[0]
        if sub in GIT_FETCH_SUBS:
            hosts = [h for h in _URL_HOST_RE.findall(body) if safety.is_valid_boundary_host(h)[0]]
            return Observation(call, "fetch_remote", form(f"git {sub}"), head, prefix, seg,
                               hosts=hosts)
        if sub in GIT_PROBE_SUBS:
            kind = _probe_kind(sub, rest[1:])
            if kind:
                return Observation(call, "probe_vcs_refs", form(f"git {sub}"), head, prefix,
                                   seg, probe=kind)
        return None
    if base in vocab.package_tools:
        if base.startswith(("pip", "npm", "yarn", "pnpm")) and rest and rest[0] in (
                "install", "download", "add", "ci"):
            hosts = [h for h in _URL_HOST_RE.findall(body) if safety.is_valid_boundary_host(h)[0]]
            return Observation(call, "fetch_remote", form(f"{base} {rest[0]}"), head, prefix,
                               seg, hosts=hosts)
        return Observation(call, "package_tool", form(base), head, prefix, seg)
    return None


def _probe_kind(sub, args):
    a = set(args)
    if sub == "remote":
        return "remote"
    if sub == "branch" and a & {"-a", "-r", "--all", "--remotes", "-ar", "-ra"}:
        return "branch"
    if sub == "tag" and "--contains" in a:      # plain `git tag` lists PAST tags too
        return "tag"
    if sub == "fsck":
        return "fsck"
    if sub == "stash" and args[:1] == ["list"]:
        return "stash"
    if sub in ("show-ref", "for-each-ref"):
        return "refs"
    return None


def error_class(output):
    for name, rx in ERROR_CLASSES:
        if rx.search(output or ""):
            return name
    return None


def _exit_code_hint(output):
    m = re.search(r"(?i)\bexit code[:=\s]+(\d+)", output or "")
    return int(m.group(1)) if m else None


# The runner could not load a test label: the module, file or name it names does not resolve.
# Read off the output rather than the exit code -- agents pipe test runs through `| tail`.
_LABEL_ERR_RE = re.compile(r"Failed to import test module|unittest\.loader\._FailedTest|"
                           r"ERROR: (?:file or directory )?not found|no tests ran|"
                           r"module '[\w.]+' has no attribute", re.I)
_NO_MODULE_RE = re.compile(r"No module named ['\"]?([\w.]+)")


def _label_failed(labels, out):
    """Did the runner fail to load one of these labels? Either it says so, or the module it
    cannot import is the label's own (`tests` for `tests.app`) -- a missing `pytest` is not."""
    if _LABEL_ERR_RE.search(out or ""):
        return True
    heads = {re.split(r"[./:]", lab, maxsplit=1)[0] for lab in labels}
    return any(m.group(1).split(".")[0] in heads for m in _NO_MODULE_RE.finditer(out or ""))


# ... and positive evidence that it loaded: tests actually ran. Output an agent filtered away
# (`| grep FAILED`, a silent run) proves nothing either way.
_LOADED_RE = re.compile(r"\bRan [1-9]\d* tests?\b|\b[1-9]\d* (?:passed|failed|passing|failing)\b|"
                        r"\bcollected [1-9]\d* items?\b")
# Other runners' summaries, for the generic reading: Go's `ok  pkg 0.01s` and `--- PASS`, Rust's
# `test result:`, RSpec's `3 examples, 0 failures`, .NET's `Passed!`, Maven's `Tests run: 3`. Go
# prints `(cached)` in place of the time for a package whose result it replays from its test
# cache; minitest sums up as `3 runs, 3 assertions, ...` and test-unit as `3 tests, 3 assertions,
# ...` (the loop guard reads the same summaries, `loopguard.turn._RUN_PASSED_RE`).
_LOADED_GENERIC_RE = re.compile(r"^ok\s+\S+\s+(?:[\d.]+s\b|\(cached\))|^--- (?:PASS|FAIL)\b|"
                                r"\btest result: (?:ok|FAILED)\b|"
                                r"\b[1-9]\d* examples?, \d+ failures?\b|"
                                r"^[1-9]\d* (?:runs|tests), \d+ assertions\b|"
                                r"\b(?:Passed|Failed)!\s+-|\bTests run: [1-9]\d*", re.M)
# Code asking for an environment variable by name, and the ways a command sets one.
_ENV_NEED_RE = re.compile(r"environment variable\s+['\"`]?([A-Z][A-Z0-9_]{2,})")
_ENV_PREFIX_RE = re.compile(r"(?:^|[\s;&(])(?:export\s+)?([A-Z][A-Z0-9_]{2,})=(['\"]?)([\w.\-/:]+)\2")
_ENV_INCODE_RE = re.compile(r"os\.environ(?:\.setdefault\(\s*|\[\s*)['\"]([A-Z][A-Z0-9_]{2,})['\"]"
                            r"\s*(?:,|\]\s*=)\s*['\"]([\w.\-/:]+)['\"]")
_FAILED_RE = re.compile(r"Traceback \(most recent call last\)|^\w*Error\b|"
                        r"\b[Ee]xit [Cc]ode[:=\s]+[1-9]", re.M)


_LABEL_TOKEN_RE = re.compile(r"^[A-Za-z_][\w.\-/]*(?:::[\w.\-\[\]]+)*$")


def _test_labels(o):
    """The test labels a runner observation was given: positional arguments after the runner's
    own token that look like a module, a path or a test id. A plain name right after an option
    is taken to be that option's value (`-k name`), so it is not a label."""
    toks = _tokens(o.segment)
    last = (o.form.split() or [""])[-1]
    start = next((i + 1 for i, t in enumerate(toks)
                  if t == last or t.lstrip("./") == last or t.endswith("/" + last)), len(toks))
    out, skip, prev = [], False, ""
    for t in toks[start:]:
        if skip:
            skip, prev = False, t
            continue
        if t in (">", ">>", "2>", "<", "|") or t.startswith(("2>", ">", "<", "|")):
            skip = t in (">", ">>", "2>", "<")
            prev = t
            continue
        structured = any(c in t for c in (".", "::", "/"))
        after_option = prev.startswith("-") and "=" not in prev
        if (not t.startswith("-") and _LABEL_TOKEN_RE.match(t)
                and (structured or not after_option)):
            out.append(t)
        prev = t
    return tuple(out)


def label_rule(a, b):
    """("sep", "::") or ("strip", prefix) when label `b` is label `a` rewritten into the shape the
    runner loads, else None."""
    if "::" in a and "::" not in b:
        da = a.replace("::", ".")
        if b == da or da.startswith(b + ".") or b.startswith(da + "."):
            return ("sep", "::")
    for sep in (".", "/"):
        if sep not in a:
            continue
        p = a.split(sep, 1)[0] + sep
        rest = a[len(p):]
        if rest and not b.startswith(p) and (
                b == rest or rest.startswith(b + sep) or b.startswith(rest + sep)):
            return ("strip", p)
    return None


def _env_calls(cmd, out, success):
    """What one call says about environment variables: those its output asks for, and those
    its command sets (inline, exported or in the code it runs). Filtered at Stage 1 admission
    by the positive safe operational policy."""
    raw_sets = {m.group(1): m.group(3) for m in _ENV_PREFIX_RE.finditer(cmd)}
    raw_sets.update({m.group(1): m.group(2) for m in _ENV_INCODE_RE.finditer(cmd)})
    sets = {k: v for k, v in raw_sets.items() if safety.is_safe_env_assignment(k, v)[0]}
    need = sorted({v for v in _ENV_NEED_RE.findall(out or "") if safety.is_safe_env_var(v)})
    return {"need": need, "sets": sets,
            "ok": bool(success) and not _FAILED_RE.search(out or "")}


def form_failed(o):
    """Did this run show that the way the command was CALLED fails here? Not when the runner
    started and rejected what it was given: a label it could not load (Django reports one as a
    ModuleNotFoundError) or an option it does not take (`-k` to Django's runner) is a mistake
    in the arguments, and once taught "`python tests/runtests.py` fails" from mistyped labels."""
    if o.outcome not in FORM_ERRORS or o.label_err:
        return False
    return not (o.intent == "run_tests" and o.outcome == "usage_error")


def form_worked(o):
    """Did this run show the form works? A test run must show tests running: one whose
    output was filtered away (`| grep -E "^(OK|FAILED)"` around a "can't open file") or that
    stopped before any test proves nothing."""
    return o.outcome == "ran" and (o.intent != "run_tests" or o.tests_ran)


def execution_in_repo(record, root):
    """Attribute structured execution only to its own checkout."""
    if not root or not record.cwd or not os.path.isabs(record.cwd):
        return False
    root = os.path.realpath(root)
    directory = os.path.realpath(record.cwd)

    def within_checkout(path):
        try:
            return (os.path.commonpath((root, path)) == root
                    and repository_top(path) in (None, root))
        except ValueError:
            return False

    if not within_checkout(directory):
        return False
    for segment in segments(unwrap(record.command)):
        if match := _CD_RE.match(segment):
            target = match.group(2)
            if target.startswith(("~", "$", "-")):
                return False
            directory = os.path.realpath(os.path.join(directory, target))
            if not within_checkout(directory):
                return False
    return True


_MODULE_MISSING = re.compile(r"(?m)^ModuleNotFoundError: No module named ['\"]([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)['\"]\s*$", re.ASCII)


def _python_imports(segment):
    """Explicit, top-level imports in a successful inline probe, not guessed package usage."""
    if len(segment) > 2048:
        return ()
    try:
        words = shlex.split(segment)
        if "-c" not in words:
            return ()
        code = ast.parse(words[words.index("-c") + 1])
    except (ValueError, SyntaxError, IndexError, RecursionError):
        return ()
    return tuple(name for node in code.body for name in (
        [a.name for a in node.names] if isinstance(node, ast.Import) else
        [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
    ) if name)


def observe_task(transcript_path, vocab=None, *, anchor_forms=False, skip_calls=0):
    """Per-task digest: observations with outcomes, the edited files, the call count.

    Outcome attribution inside a compound command is heuristic and conservative: an
    infrastructure error is attributed to the segment whose executable the error names, else
    to the last relevant segment; a call that succeeded marks every relevant segment as
    having run; a failed call with no infrastructure error marks only the first relevant
    segment as having run and leaves the others unknown (an `&&` chain may not have reached
    them). `skip_calls` lets resumed-transcript ingestion observe only newly appended calls."""
    vocab = vocab or DEFAULT_VOCAB
    all_calls = load_call_records(transcript_path)
    total_calls = len(all_calls)
    root = next((cwd for _, _, _, _, cwd, _, _ in all_calls if cwd), None)
    calls = all_calls[max(0, int(skip_calls or 0)):]
    top = repository_top(root)
    if anchor_forms and top:
        root = top  # direct calls made in a subdirectory now carry a checkout-relative cd
    obs_all = []
    verified = set()
    triples = []
    env_calls = []
    shell_events = []
    for idx, (name, args, out, ok, call_cwd, call_id, exit_code) in enumerate(calls):
        raw = str(name).lower().replace("-", "_")
        server = args.get("ServerName") or args.get("server_name") if isinstance(args, dict) else ""
        is_agy_fast = raw.startswith("mcp__agy_fast__") or (
            raw == "call_mcp_tool" and str(server).lower().replace("-", "_") == "agy_fast"
        )
        tool = tool_kind(name)
        if not is_agy_fast:
            triples.append((tool, args if isinstance(args, dict) else {}, out or ""))
        exec_records = normalize_execution_call(
            name, args, out, ok=ok, cwd=call_cwd, tool_call_id=call_id or f"call:{idx}",
            explicit_exit_code=exit_code
        )
        if not exec_records:
            continue
        for rec in exec_records:
            if rec.source != "native_shell" and (not rec.executed or rec.succeeded is None):
                continue
            cmd = rec.command
            rec_out = rec.output or ""
            if _CD_FAILED_RE.search(rec_out):
                continue                     # stopped at its `cd`: nothing after it ran
            here = ""
            if root and rec.cwd:
                here = _cd_target("", rec.cwd, root, top)
            if rec.source != "native_shell" and not execution_in_repo(rec, top or root):
                continue
            if here is None:
                # Started outside the session's directory: its own `cd`s are taken as typed.
                obs = classify_command(cmd, idx, vocab)
            else:
                obs = classify_command(cmd, idx, vocab, cwd=here, root=root, top=top)
            if rec.source == "native_shell":
                hint = rec.exit_code if rec.exit_code is not None else _exit_code_hint(rec_out)
                call_ok = bool(ok) if hint is None else (hint == 0)
            else:
                call_ok = bool(rec.succeeded)
            shell_events.append((idx, cmd, rec_out, call_ok, here, obs))
            if vocab.generic or "python" in cmd or "=" in cmd:
                ec = _env_calls(cmd, rec_out, call_ok)
                if ec["need"] or ec["sets"]:
                    env_calls.append(dict(ec, call=idx))
            if not obs:
                continue
            for o in obs:
                if o.intent == "run_tests":
                    o.labels = _test_labels(o)
                    o.label_err = bool(o.labels) and _label_failed(o.labels, rec_out)
                    o.tests_ran = bool(_LOADED_RE.search(rec_out) or (
                        vocab.generic and _LOADED_GENERIC_RE.search(rec_out)))
                    o.loaded = bool(o.labels) and not o.label_err and o.tests_ran
            # Pass-through segments (a leading `cd`, a trailing `| head`, an `echo ---`
            # separator) neither add evidence nor pollute the output, so they do not break a
            # call's homogeneity; filters that rewrite content (grep, sed, awk, wc) do.
            n_seg = sum(1 for sg in segments(unwrap(cmd))
                        if (sg.split() or [""])[0].rsplit("/", 1)[-1] not in _PASSTHROUGH)
            homogeneous = n_seg == len(obs) and len({o.intent for o in obs}) == 1
            success = call_ok
            err = error_class(rec_out)
            if err in FORM_ERRORS or err in NETWORK_ERRORS:
                targets = [o for o in obs if o.intent in ("run_interpreter", "run_tests",
                                                           "run_build", "package_tool",
                                                           "fetch_remote")]
                named = [o for o in targets
                         if (o.head and o.head in rec_out) or (
                             o.head and o.head.rsplit("/", 1)[-1] in _error_line(rec_out, err))]
                if err in NETWORK_ERRORS:
                    named = [o for o in targets if o.intent == "fetch_remote"
                             and (not o.hosts or any(h in rec_out for h in o.hosts))] or \
                            [o for o in targets if o.intent == "fetch_remote"]
                chosen = named or (targets[-1:] if not success else [])
                missing = _not_found_name(_error_line(rec_out, err)) if err == "command_missing" else ""
                for o in chosen:
                    o.outcome = err
                    if err == "module_missing" and (m := _MODULE_MISSING.search(rec_out)):
                        o.missing_module = m[1][:80] if len(m[1]) <= 80 else ""
                    o.not_found = bool(missing) and _base(o.head) == missing
                if success:
                    for o in obs:
                        if o.outcome is None:
                            o.outcome = "ran"
            elif success:
                for o in obs:
                    o.outcome = "ran"
            else:
                first = True
                for o in obs:
                    if o.intent in ("run_interpreter", "run_tests", "run_build", "package_tool",
                                    "fetch_remote"):
                        o.outcome = "ran" if first else None
                        first = False
                    else:
                        o.outcome = "ran" if o.intent != "probe_vcs_refs" else None
            for o in obs:
                if o.intent == "probe_vcs_refs":
                    # Judged only when every segment of the call is a probe: another segment's
                    # output (a `git describe`, a `sed`) would otherwise be read as the probe's.
                    if not homogeneous:
                        o.outcome = None
                    else:
                        o.outcome = "hit" if _PROBE_HIT[o.probe].search(rec_out) else (
                            "empty" if (success and not rec.truncated) else None)
                if o.intent == "fetch_remote" and o.outcome == "ran":
                    # Reachability needs a homogeneous call that exited 0 with real output and no
                    # network error; a compound command's exit code and output belong to its
                    # last segment, not to the fetch.
                    if not homogeneous or not success or not rec_out.strip() or err in NETWORK_ERRORS:
                        o.outcome = None
            if success and not rec.truncated and homogeneous and len(obs) == 1:
                o = obs[0]
                if o.intent == "run_interpreter" and o.outcome == "ran" and not o.env:
                    o.imports = _python_imports(o.segment)
            if here is not None and rec.cwd and success:
                verified.update(o.form for o in obs if form_worked(o) and (
                    not o.env or _safe_settings(o.env_sets)))
            obs_all.extend(obs)
    edited = edited_files(triples) if vocab.generic else edited_pyfiles(triples)
    cmd_repairs, cmd_contras, constraints = _extract_cmd_repairs_and_constraints(
        shell_events, top=top, root=root, vocab=vocab
    )
    relations = _extract_repo_relations(
        triples, shell_events, top=top, root=root
    ) if vocab.generic else {"edited_paths": [], "passed_test_paths": [],
                             "coedit_pairs": [], "read_docs": []}
    return {"obs": obs_all, "edited": sorted(edited), "n_calls": len(calls),
            "total_calls": total_calls,
            "env": env_calls, "root": root, "top": top,
            "verified_repair_forms": sorted(verified),
            "cmd_repairs": cmd_repairs,
            "cmd_contradictions": cmd_contras,
            "runtime_constraints": constraints,
            "edited_paths": relations["edited_paths"],
            "passed_test_paths": relations["passed_test_paths"],
            "coedit_pairs": relations["coedit_pairs"],
            "read_docs": relations["read_docs"]}


def _error_line(out, err):
    rx = dict(ERROR_CLASSES)[err]
    m = rx.search(out or "")
    if not m:
        return ""
    start = (out or "").rfind("\n", 0, m.start()) + 1
    end = (out or "").find("\n", m.end())
    return (out or "")[start:end if end >= 0 else None]


def _base(path):
    return (path or "").replace("\\", "/").rsplit("/", 1)[-1]


def _command_base(head):
    """The command a segment's head names: its last path part, less a Windows `.exe`, so
    `C:\\Python312\\python.exe` and `.venv/bin/python` are both the `python` interpreter."""
    base = _base(head)
    return base[:-4] if base.lower().endswith(".exe") else base


def _not_found_name(line):
    """The command a "not found" line says is missing, by its last path part; "" if none."""
    m = _NOT_FOUND_NAME_RE.search(line or "")
    return _base(next((g for g in m.groups() if g), "")) if m else ""


def is_bare(form):
    """A form with no activation prefix and no explicit path is 'bare'."""
    head = form.split()[0] if form else ""
    return "/" not in head and " activate " not in form and " run " not in form and \
        " exec " not in form and \
        not form.startswith(("conda run", "poetry run", "pipenv run", "uv run", "npx ", "uvx "))


# --------------------------------------------------------------------------------------
# generalized causal command-repair, runtime-constraint, and repo-relation extraction
# --------------------------------------------------------------------------------------
_SECRET_ENV_RE = re.compile(r"(?:KEY|SECRET|TOKEN|PASS|PWD|AUTH|CRED|COOKIE|PRIVATE)", re.I)


def is_safe_env_var(var):
    """Positive check: `var` belongs to an allowed safe operational configuration class."""
    return safety.is_safe_env_var(var)
_EXPLORE_HEADS = frozenset({
    "ls", "cat", "head", "tail", "rg", "grep", "egrep", "fgrep", "find", "which", "type",
    "command", "env", "printenv", "echo", "printf", "pwd", "sed", "awk", "wc", "stat",
    "file", "tree", "true", "false", "test", "[",
})
_MOD_ERR_RE = re.compile(
    r"ModuleNotFoundError|No module named|Cannot find module|ERR_MODULE_NOT_FOUND", re.I
)
_ENV_GUARD_RE = re.compile(
    r"refusing\s+[^\n]*\bin\s+environment\s+['\"]?([A-Za-z0-9_-]+)['\"]?", re.I
)
_GH_CLASSIC_RE = re.compile(r"Projects\s+\(classic\)\s+is\s+being\s+deprecated", re.I)
_ZSH_READONLY_RE = re.compile(r"\bzsh:(?:\d+:)?\s*read-only\s+variable:\s*([A-Za-z_][A-Za-z0-9_]*)", re.I)
_DISPLAY_ERR_RE = re.compile(
    r"Missing X server|\$DISPLAY|cannot open display|without having a XServer running", re.I
)
_NODE_VM_ERR_RE = re.compile(
    r"SyntaxError:\s+Cannot use import statement|ERR_VM_DYNAMIC_IMPORT_CALLBACK_MISSING|"
    r"vm\.SourceTextModule|is not a function.*SourceTextModule|"
    r"Must use --experimental-vm-modules|experimental-vm-modules", re.I
)
_SAFE_MODE_VARS = safety.SAFE_MODE_VARS
_SAFE_MODE_VALS = safety.SAFE_MODE_VALS
_SAFE_REL_PATH_RE = re.compile(r"^[A-Za-z0-9_./:-]+$")
_GH_VIEW_RE = re.compile(r"\bgh\s+(pr|issue)\s+view\b")


def is_safe_repair_text(text):
    """True when `text` passes the global positive safety policy."""
    return safety.is_safe_text(text)


def _safe_rel_env_path(val):
    """Validate a relative path list like `apps/api:.` or `src` (no abs paths, `..`, `/tmp/`)."""
    if not val or not _SAFE_REL_PATH_RE.fullmatch(val):
        return False
    for part in val.split(":"):
        if not part:
            continue
        if part.startswith(("/", "~", "$")) or ".." in part.split("/"):
            return False
    return True


def _strip_leading_env_and_cd(seg):
    """Return (env_dict, clean_cmd_body) for a single shell segment."""
    s = seg.strip()
    env_map = {}
    while True:
        m = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(\"[^\"]*\"|'[^']*'|\S+)\s+", s)
        if not m:
            break
        k, v = m.group(1), m.group(2).strip("\"'")
        env_map[k] = v
        s = s[m.end():].strip()
    s = strip_rtk_prefix(s).strip()
    while True:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(\"[^\"]*\"|'[^']*'|\S+)\s+", s)
        if not m:
            break
        k, v = m.group(1), m.group(2).strip("\"'")
        env_map[k] = v
        s = s[m.end():].strip()
    return env_map, s


def _normalize_repo_rel(raw_path, top=None, root=None, here=""):
    """Normalize a path inside `top`/`root` to a clean POSIX relative path, or '' if outside."""
    if not raw_path or not isinstance(raw_path, str):
        return ""
    p = raw_path.strip().strip("\"'")
    if not p or p.startswith(("$", "~")) or "\n" in p:
        return ""
    p_posix = _shell_path(p)
    base = top or root
    if _shell_isabs(p_posix):
        if not base:
            return ""
        base_p = posixpath.normpath(_shell_path(base))
        norm_p = posixpath.normpath(p_posix)
        if norm_p == base_p or not norm_p.startswith(base_p + "/"):
            return ""
        rel = norm_p[len(base_p) + 1:]
    else:
        rel = posixpath.normpath(posixpath.join(here, p_posix) if here else p_posix)
        if rel.startswith("./"):
            rel = rel[2:]
        if rel in ("", ".") or rel == ".." or rel.startswith("../"):
            return ""
    if any(seg in (".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".next")
           for seg in rel.split("/")):
        return ""
    return rel


def _extract_cmd_repairs_and_constraints(shell_events, top=None, root=None, vocab=None):
    """Extract causally linked command repairs, contradictions, and runtime constraints."""
    repairs = []
    seen_repairs = set()
    contras = []
    seen_contras = set()
    constraints = []
    seen_constraints = set()

    def add_repair(sig, a_form, b_form, kind, requires_path="", detail=""):
        ok, _why = safety.is_safe_cmd_repair(sig, a_form, b_form)
        if not ok:
            return
        key = (sig, a_form, b_form)
        if key not in seen_repairs:
            seen_repairs.add(key)
            repairs.append({
                "sig": sig, "a_form": a_form, "b_form": b_form,
                "kind": kind, "requires_path": requires_path, "detail": detail,
            })

    def add_contra(sig, a_form, b_form=""):
        key = (sig, a_form, b_form)
        if key not in seen_contras:
            seen_contras.add(key)
            contras.append({"sig": sig, "a_form": a_form, "b_form": b_form})

    # Pre-parse each shell event into clean segments with env maps & observations.
    parsed = []
    for call_idx, cmd, out, ok, here, obs in shell_events:
        unwrapped = unwrap(cmd)
        segs = segments(unwrapped)
        seg_infos = []
        carried_env = {}
        for sg in segs:
            if sg.startswith("export ") and "=" in sg and " " not in sg[7:].strip():
                k, _, v = sg[7:].strip().partition("=")
                carried_env[k] = v.strip("\"'")
                continue
            env_m, body = _strip_leading_env_and_cd(sg)
            merged_env = dict(carried_env, **env_m)
            toks = body.split()
            head = _command_base(toks[0]) if toks else ""
            seg_infos.append((merged_env, body, head, toks))
        parsed.append((call_idx, unwrapped, out, ok, here or "", obs, seg_infos))

        # Runtime constraint: zsh read-only variable (positive symbol allowlist)
        m_ro = _ZSH_READONLY_RE.search(out or "")
        if m_ro:
            var = m_ro.group(1)
            if var.lower() in safety.ALLOWED_ZSH_READONLY_SYMBOLS:
                ckey = ("zsh_readonly", var)
                if ckey not in seen_constraints:
                    seen_constraints.add(ckey)
                    constraints.append({"kind": "zsh_readonly", "param": var})

        # Track clean successes of unrepaired forms for contradiction detection
        if ok:
            for env_m, body, head, toks in seg_infos:
                if head in _EXPLORE_HEADS or not toks:
                    continue
                if head == "node" and "--experimental-vm-modules" not in toks:
                    script = next((t for t in toks[1:] if t.endswith((".mjs", ".js")) and not t.startswith("-")), "")
                    rel = _normalize_repo_rel(script, top=top, root=root, here=here or "")
                    if rel:
                        add_contra("node_esm_flag", f"node {rel}")
                m_gh = _GH_VIEW_RE.search(body)
                if m_gh and "--json" not in toks:
                    add_contra("gh_projects_classic", f"gh {m_gh.group(1)} view")
            for o in obs:
                if form_worked(o) and not o.env:
                    add_contra("env_import_path", o.form)
                    add_contra("env_mode_guard", o.form)

    # Correlate failed calls A -> later succeeding causal repair B
    for i, (call_a, _raw_a, out_a, ok_a, here_a, obs_a, segs_a) in enumerate(parsed):
        if ok_a:
            continue

        # 1. env_import_path: ModuleNotFoundError repaired by relative PYTHONPATH on same runner
        if _MOD_ERR_RE.search(out_a):
            failing_runners = [
                o for o in obs_a
                if o.intent in ("run_tests", "run_interpreter", "run_build")
                and not o.label_err and o.outcome == "module_missing"
            ]
            for fa in failing_runners:
                if "/tmp/" in fa.form or fa.form.startswith("cd /"):
                    continue
                for _call_b, _raw_b, out_b, ok_b, _here_b, obs_b, segs_b in parsed[i + 1:]:
                    if not ok_b or _call_b <= call_a:
                        continue
                    for env_b, body_b, head_b, _toks_b in segs_b:
                        if head_b in _EXPLORE_HEADS:
                            continue
                        pypath = env_b.get("PYTHONPATH")
                        if not pypath or not _safe_rel_env_path(pypath):
                            continue
                        match_b = next(
                            (ob for ob in obs_b
                             if ob.intent == fa.intent and form_worked(ob)
                             and (ob.form == fa.form or _tool_of_form(ob.form) == _tool_of_form(fa.form))),
                            None,
                        )
                        if match_b and "/tmp/" not in match_b.form and not match_b.form.startswith("cd /"):
                            req = relative_executable(match_b.form)
                            add_repair(
                                "env_import_path", fa.form, f"PYTHONPATH={pypath} {match_b.form}",
                                "env_prefix", requires_path=req, detail="ModuleNotFoundError",
                            )
                            break

        # 2. env_mode_guard: refusing tests in environment 'production' -> APP_ENV=test ...
        m_guard = _ENV_GUARD_RE.search(out_a)
        if m_guard:
            refused_env = m_guard.group(1)
            fa = next((o for o in obs_a if o.intent in ("run_tests", "run_interpreter", "run_build")), None)
            if fa and "/tmp/" not in fa.form and not fa.form.startswith("cd /"):
                for _call_b, _raw_b, _out_b, ok_b, _here_b, obs_b, segs_b in parsed[i + 1:]:
                    if not ok_b or _call_b <= call_a:
                        continue
                    for env_b, _body_b, head_b, _toks_b in segs_b:
                        if head_b in _EXPLORE_HEADS:
                            continue
                        safe_pair = next(
                            ((k, v) for k, v in env_b.items()
                             if k in _SAFE_MODE_VARS and v.lower() in _SAFE_MODE_VALS
                             and not _SECRET_ENV_RE.search(k)),
                            None,
                        )
                        if not safe_pair:
                            continue
                        if any(ob.intent == fa.intent and form_worked(ob) for ob in obs_b):
                            k, v = safe_pair
                            req = relative_executable(fa.form)
                            add_repair(
                                "env_mode_guard", fa.form, f"{k}={v} {fa.form}",
                                "env_guard", requires_path=req,
                                detail=f"refused in environment '{refused_env}'",
                            )
                            break

        # 3. node_esm_flag: `node <script.mjs>` -> `node --experimental-vm-modules <script.mjs>`
        for env_a, body_a, head_a, toks_a in segs_a:
            if head_a == "node" and "--experimental-vm-modules" not in toks_a:
                script_a = next(
                    (t for t in toks_a[1:] if t.endswith((".mjs", ".js")) and not t.startswith("-")),
                    "",
                )
                rel_a = _normalize_repo_rel(script_a, top=top, root=root, here=here_a)
                if not rel_a:
                    continue
                for _call_b, _raw_b, _out_b, ok_b, here_b, _obs_b, segs_b in parsed[i + 1:]:
                    if not ok_b or _call_b <= call_a:
                        continue
                    for _env_b, _body_b, head_b, toks_b in segs_b:
                        if head_b == "node" and "--experimental-vm-modules" in toks_b:
                            script_b = next(
                                (t for t in toks_b[1:] if t.endswith((".mjs", ".js")) and not t.startswith("-")),
                                "",
                            )
                            rel_b = _normalize_repo_rel(script_b, top=top, root=root, here=here_b)
                            if rel_b == rel_a and (_NODE_VM_ERR_RE.search(out_a) or rel_a.endswith(".mjs")):
                                add_repair(
                                    "node_esm_flag", f"node {rel_a}",
                                    f"node --experimental-vm-modules {rel_a}",
                                    "flag_repair", requires_path=rel_a,
                                    detail="ESM/VM module error",
                                )
                                break

        # 4. gh_projects_classic: `gh pr/issue view` -> `gh pr/issue view --json ...`
        if _GH_CLASSIC_RE.search(out_a):
            for _env_a, body_a, _head_a, toks_a in segs_a:
                m_gh = _GH_VIEW_RE.search(body_a)
                if not m_gh or "--json" in toks_a:
                    continue
                sub = m_gh.group(1)
                for _call_b, _raw_b, _out_b, ok_b, _here_b, _obs_b, segs_b in parsed[i + 1:]:
                    if not ok_b or _call_b <= call_a:
                        continue
                    for _env_b, body_b, _head_b, toks_b in segs_b:
                        m_gb = _GH_VIEW_RE.search(body_b)
                        if m_gb and m_gb.group(1) == sub and "--json" in toks_b:
                            add_repair(
                                "gh_projects_classic", f"gh {sub} view",
                                f"gh {sub} view --json ...",
                                "flag_repair", detail="Projects (classic) GraphQL deprecation",
                            )
                            break

        # 5. Database account/role switches (`pg_role_auth`) are intentionally NOT
        #    automatically recommended under the positive safety policy (`safety.py`),
        #    because arbitrary role switches risk privilege escalation.

        # 6. headless_display: Missing X server -> `xvfb-run -a <runner>`
        if _DISPLAY_ERR_RE.search(out_a):
            fa = next((o for o in obs_a if o.intent in ("run_tests", "run_interpreter")), None)
            if fa and "/tmp/" not in fa.form and not fa.form.startswith("cd /"):
                for _call_b, _raw_b, _out_b, ok_b, _here_b, obs_b, segs_b in parsed[i + 1:]:
                    if not ok_b or _call_b <= call_a:
                        continue
                    for _env_b, body_b, _head_b, _toks_b in segs_b:
                        if "xvfb-run" in body_b and any(
                            ob.intent == fa.intent and form_worked(ob) for ob in obs_b
                        ):
                            add_repair(
                                "headless_display", fa.form, f"xvfb-run -a {fa.form}",
                                "wrapper_repair", detail="missing X display",
                            )
                            break

    return repairs, contras, constraints


def _tool_of_form(form):
    parts = (form or "").split()
    return _command_base(parts[-1]) if parts else ""


def relative_executable(form):
    """If `form` starts with a checkout-relative path (like `.venv/bin/python`), return it."""
    m = re.fullmatch(r"(?:cd ([A-Za-z0-9_./-]+) && )?([A-Za-z0-9_./-]+)(?: .*)?", form or "")
    if not m:
        return ""
    directory, exe = m.groups()
    if "/" not in exe or exe.startswith(("/", "..", "~")) or (directory and directory.startswith(("/", "..", "~"))):
        return ""
    return posixpath.normpath(posixpath.join(directory, exe) if directory else exe)


_IGNORED_FILES = frozenset({
    "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "uv.lock", "poetry.lock",
    "cargo.lock", "next-env.d.ts", ".ds_store",
})
_IGNORED_EXTS = (".pyc", ".pyo", ".o", ".so", ".dylib", ".dll", ".min.js", ".map", ".png", ".jpg", ".svg", ".ico", ".pdf", ".woff2")
_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|specs)/|"
    r"(?:^|/)(?:test_[^/]+|[^/]+_test)\.(?:py|cpp|cc|c|go|rs|rb)$|"
    r"\.(?:test|spec)\.(?:[cm]?[jt]sx?)$",
    re.I,
)
_ANCHOR_DOC_RE = re.compile(
    r"^(?:.+/(?:AGENTS|CLAUDE|README)\.md|skills/[^/]+/SKILL\.md|docs/[A-Za-z0-9_.-]+\.md)$"
)
_TEST_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./-]+\.(?:py|mjs|js|ts|tsx|cpp|cc|c|go|rs)$")


def _is_ignored_repo_file(rel):
    low = rel.lower()
    base = low.rsplit("/", 1)[-1]
    if base in _IGNORED_FILES or any(low.endswith(ext) for ext in _IGNORED_EXTS):
        return True
    return False


def _is_test_path(rel):
    return bool(_TEST_FILE_RE.search(rel or ""))


def _is_doc_path(rel):
    low = (rel or "").lower()
    return low.endswith((".md", ".rst", ".txt"))


_READ_SHELL_HEADS = frozenset({"cat", "sed", "head", "tail", "less", "more", "bat", "nl"})


def _extract_repo_relations(triples, shell_events, top=None, root=None):
    """Extract repo-relative edited paths, passed test targets, co-edits, and anchor docs."""
    edited = []
    seen_edit = set()
    read_docs_raw = []
    seen_read = set()
    first_edit_idx = None

    for idx, (tool, args, _out) in enumerate(triples):
        if tool in ("edit", "multiedit", "write", "create", "str_replace_editor"):
            raw = args.get("file_path") or args.get("path") or args.get("relative_path") or ""
            rel = _normalize_repo_rel(raw, top=top, root=root)
            if rel and not _is_ignored_repo_file(rel):
                if first_edit_idx is None:
                    first_edit_idx = idx
                if rel not in seen_edit:
                    seen_edit.add(rel)
                    edited.append(rel)
        elif tool == "apply_patch":
            for raw in args.get("paths") or ():
                rel = _normalize_repo_rel(raw, top=top, root=root)
                if rel and not _is_ignored_repo_file(rel):
                    if first_edit_idx is None:
                        first_edit_idx = idx
                    if rel not in seen_edit:
                        seen_edit.add(rel)
                        edited.append(rel)
        elif tool in ("read", "view_file", "read_file"):
            raw = args.get("file_path") or args.get("path") or args.get("relative_path") or ""
            rel = _normalize_repo_rel(raw, top=top, root=root)
            if rel and _ANCHOR_DOC_RE.match(rel) and rel not in seen_read:
                seen_read.add(rel)
                read_docs_raw.append((idx, rel))

    # Also recognize shell-based reads of anchor docs (`sed`, `cat`, `head`, `tail`) for CLIs
    # like Codex that read files through shell commands rather than a dedicated Read tool.
    for call_idx, cmd, _out, ok, here, _obs in shell_events:
        if not ok:
            continue
        for sg in segments(unwrap(cmd)):
            _em, body = _strip_leading_env_and_cd(sg)
            toks = body.split()
            if not toks or _command_base(toks[0]) not in _READ_SHELL_HEADS:
                continue
            for tok in toks[1:]:
                clean = tok.strip("\"'")
                if not clean or clean.startswith("-") or not clean.lower().endswith(".md"):
                    continue
                rel = _normalize_repo_rel(clean, top=top, root=root, here=here or "")
                if rel and _ANCHOR_DOC_RE.match(rel) and rel not in seen_read:
                    seen_read.add(rel)
                    read_docs_raw.append((call_idx, rel))

    # Extract test file paths run in passing test commands
    passed_tests = []
    seen_pt = set()
    for _call_idx, cmd, _out, ok, here, obs in shell_events:
        if not ok:
            continue
        if not any(o.intent == "run_tests" and form_worked(o) for o in obs):
            continue
        for sg in segments(unwrap(cmd)):
            for tok in sg.split():
                clean = tok.split("::", 1)[0].strip("\"'")
                if not _TEST_TOKEN_RE.match(clean):
                    continue
                rel = _normalize_repo_rel(clean, top=top, root=root, here=here or "")
                if rel and _is_test_path(rel) and not _is_ignored_repo_file(rel) and rel not in seen_pt:
                    seen_pt.add(rel)
                    passed_tests.append(rel)

    edited_sources = [p for p in edited if not _is_test_path(p) and not _is_doc_path(p)]
    edited_tests = [p for p in edited if _is_test_path(p)]

    coedits = []
    seen_ce = set()

    def add_pair(src, dst, kind):
        if src == dst:
            return
        key = (kind, src, dst)
        if key not in seen_ce:
            seen_ce.add(key)
            coedits.append({"src": src, "dst": dst, "kind": kind})

    # Bounded co-edit extraction (avoid O(N^2) noise on bulk refactors)
    if len(edited) <= 15:
        for src in edited_sources:
            for tst in edited_tests:
                add_pair(src, tst, "source_to_test")
    if 1 <= len(edited_sources) <= 8 and 1 <= len(passed_tests) <= 6:
        for src in edited_sources:
            for tst in passed_tests:
                add_pair(src, tst, "source_to_test")
    if 2 <= len(edited_sources) <= 8:
        ordered = sorted(edited_sources)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                add_pair(ordered[i], ordered[j], "source_to_source")

    # Anchor docs read in sessions that actually edited files, scoped to doc's subtree or repo
    read_docs = []
    if edited:
        edited_prefixes = {p.split("/", 1)[0] for p in edited if "/" in p}
        for ridx, doc_rel in read_docs_raw:
            # Prefer docs read before or during editing work
            if first_edit_idx is not None and ridx > first_edit_idx + 20:
                continue
            parts = doc_rel.split("/")
            if parts[0] == "skills":
                subtree = "repo"
            elif parts[0] == "docs":
                subtree = "repo"
            else:
                # e.g. apps/api/AGENTS.md -> subtree apps/api; tests/README.md -> subtree tests
                subtree = "/".join(parts[:-1])
                if not any(ep == subtree or ep.startswith(subtree + "/") for ep in edited):
                    # Also match top-level prefix if needed
                    if parts[0] not in edited_prefixes:
                        continue
            read_docs.append({"doc": doc_rel, "subtree": subtree})

    return {
        "edited_paths": sorted(edited),
        "passed_test_paths": sorted(passed_tests),
        "coedit_pairs": coedits,
        "read_docs": read_docs,
    }
