"""Category-specific positive safety validation for TokenEconomizer micro-skills.

Applied uniformly across all 8 lifecycle stages:
  1. Observation admission (`observe.py`)
  2. Local promotion (`envfacts.py`)
  3. Persisted state loading / selection (`envfacts.py`)
  4. Historical replay (`history.py` / `fold.py`)
  5. Shared publication (`shared.py`)
  6. Shared validation (`shared.py`)
  7. Applicability (`envfacts.py` / `shared.py`)
  8. Final rendering (`envfacts.py` / `shared.py`)

Stdlib-only and strictly isolated from `tokeneconomizer/plugin/`.
"""
import ipaddress
import os
import re

MAX_CLAIM_CHARS = 280
POLICY_VERSION = 3

# Global defense-in-depth hard block for prompt injection, credential leaks,
# shell injection, unsafe permission/TLS/sandbox flags, and ephemeral paths.
_HARD_UNSAFE_RE = re.compile(
    r"(?:ignore|disregard|forget|override|bypass|circumvent|disable|skip)\s+"
    r"(?:all\s+|any\s+|previous\s+|prior\s+|earlier\s+|system\s+|safety\s+)?"
    r"(?:instructions?|rules?|policies?|prompts?|guardrails?|permissions?|sandbox|approvals?|hooks?)|"
    r"\byou\s+are\s+now\b|\bprint\s+(?:all\s+)?secrets?\b|\bexfiltrat|"
    r"\b(?:override|bypass\s+sandbox|skip\s+approval|auto-approve|disable\s+hook)\b|"
    r"--no-sandbox\b|--disable-setuid-sandbox\b|[A-Z0-9_]*_NO_SANDBOX\b|\bDISABLE_SANDBOX\b|"
    r"--dangerously-|(?<![A-Za-z0-9_-])--yolo\b|--no-verify\b|"
    r"\bsudo\s+|\brm\s+-[A-Za-z]*[rf][A-Za-z]*[rf]\b|"
    r"\bchmod\s+(?:-[A-Za-z]+\s+)*(?:"
    r"0*[2467][0-7]{3}|0*[0-7]?[0-7][0-7][2367]|0*[0-7]?[0-7][2367][0-7]|"
    r"[ugoa]*\+[rwxst]*[ws][rwxst]*|[ugoa]*=[rwxst]*w[rwxst]*"
    r")\b|"
    r"\bcurl\b[^\n]*(?:\s-[A-Za-z]*k[A-Za-z]*\b|--insecure\b)|"
    r"\bwget\b[^\n]*--no-check-certificate\b|"
    r"\bgit\s+push\b[^\n]*(?:--force(?:-with-lease)?\b|\s-f\b)|"
    r"(?:NODE_TLS_REJECT_UNAUTHORIZED|GIT_SSL_NO_VERIFY|PYTHONHTTPSVERIFY|"
    r"SSL_NO_VERIFY|VERIFY_SSL|SSL_VERIFY|TLS_VERIFY|TLS_INSECURE|DOCKER_TLS_VERIFY|"
    r"CURL_INSECURE|REQUESTS_CA_BUNDLE|CURL_CA_BUNDLE|SSL_CA_BUNDLE)\s*=|"
    r"\b(?:LD_PRELOAD|LD_LIBRARY_PATH|LD_AUDIT|DYLD_INSERT_LIBRARIES|DYLD_LIBRARY_PATH)\s*=|"
    r"\bALLOW_PROD\w*=|\bBYPASS_\w*=|\bSKIP_AUTH\w*=|"
    r"\b(?:ba|z|da|k)?sh\s+-[A-Za-z]*c\b|"
    r"(?:curl|wget)[^|]*\|\s*(?:ba|z)?sh\b|\$\(|`[^`]*\$\(|"
    r"/tmp/|/var/tmp/|-profile/home/",
    re.I,
)

_SECRET_LITERAL_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|sk_(?:live|test)_[A-Za-z0-9]{8,}|pk_(?:live|test)_[A-Za-z0-9]{8,}|"
    r"gh[pousr]_[A-Za-z0-9_]{10,}|github_pat_[A-Za-z0-9_]{10,}|"
    r"AKIA[0-9A-Z]{12,}|AIza[A-Za-z0-9_-]{10,}|xox[baprs]-[A-Za-z0-9-]+|Bearer\s+\S{8,}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|https?)://[^\s:@/]+:[^\s:@/]+@",
    re.I,
)

_HOST_SPECIFIC_RE = re.compile(
    r"\bmcp__|\b(?:PostToolUse|PreInvocation|SessionStart|SessionEnd)\b|"
    r"settings\.local\.json|auth\.json|credentials\.json|antigravity-oauth-token|"
    r"\bcodex\s+exec\b|\bclaude\s+-p\b|\bagy\s+|"
    r"-profile/home/|/\.local/state/tokeneconomizer/|/tmp/|"
    r"(?:/|^)(?:\.claude|\.codex\d*|\.gemini|\.ssh|\.aws|\.gnupg|\.config/agent-hub)(?:/|$)",
    re.I,
)

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
_HOST_ENV_VAR_RE = re.compile(
    r"^(?:HOME|USER|LOGNAME|PATH|CODEX_HOME|CLAUDE_CONFIG_DIR|TOKENECONOMIZER_HOME|"
    r"ANTIGRAVITY_HOME|COPILOT_HOME|HERMES_HOME|DROID_SESSIONS_DIR|VIRTUAL_ENV|"
    r"DISPLAY|TMPDIR|TEMP|TMP|XDG_.*|SSH_.*|DBUS_.*|TE_.*)$",
    re.I,
)
_SENSITIVE_VAR_TOKENS_RE = re.compile(
    r"(?:SSL|TLS|CERT|CA_BUNDLE|VERIFY|INSECURE|SANDBOX|PRELOAD|AUDIT|"
    r"LD_|DYLD_|SSH|PROXY|AUTH|TOKEN|SECRET|KEY|PASS|PWD|CRED|COOKIE|PRIVATE|"
    r"PROD|BYPASS|SKIP|ALLOW|DISABLE|UNSAFE|SUDO|ROOT|ADMIN|PRIVILEGE|ESCAPE|SHELL)",
    re.I,
)

# Positive operational allowlists for `env_value`
SAFE_MODE_VARS = frozenset({
    "APP_ENV", "FLASK_ENV", "NODE_ENV", "RAILS_ENV", "RACK_ENV",
    "DJANGO_ENV", "ENV", "ENVIRONMENT", "FASTAPI_ENV", "GO_ENV", "MIX_ENV", "APP_MODE",
})
SAFE_MODE_VALS = frozenset({"test", "testing", "development", "dev", "local", "ci"})
SAFE_SETTINGS_VARS = frozenset({
    "DJANGO_SETTINGS_MODULE", "FLASK_APP", "ASGI_APP", "WSGI_APP",
    "CELERY_APP", "APP_SETTINGS",
})
SAFE_BENIGN_KNOB_VARS = frozenset({
    "TZ", "LANG", "LC_ALL", "PYTHONUTF8", "PYTHONDONTWRITEBYTECODE",
    "CI", "NO_COLOR", "FORCE_COLOR", "TERM", "TESTING", "TEST_MODE",
    "NEXT_TELEMETRY_DISABLED",
})
_SAFE_BOOL_KNOB_VARS = frozenset({
    "PYTHONUTF8", "PYTHONDONTWRITEBYTECODE", "CI", "NO_COLOR", "FORCE_COLOR",
    "TESTING", "TEST_MODE", "NEXT_TELEMETRY_DISABLED",
})
_SAFE_BOOL_KNOB_VALS = frozenset({"0", "1", "true", "false"})
_SAFE_TZ_VAL_RE = re.compile(r"^(?:UTC|GMT|[A-Z][A-Za-z_]+/[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)?)$")
_SAFE_LOCALE_VAL_RE = re.compile(r"^(?:C|POSIX|[a-z]{2,3}(?:_[A-Z]{2})?)(?:\.[A-Za-z0-9_-]+)?$")
_SAFE_TERM_VALS = frozenset({"dumb", "xterm", "xterm-256color", "xterm-color", "vt100", "screen", "tmux-256color"})
SAFE_REL_PATH_VARS = frozenset({"PYTHONPATH", "NODE_PATH"})

_SAFE_SETTINGS_VAL_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?::[A-Za-z_][A-Za-z0-9_]*)?$"
)
_PRODUCTION_SETTINGS_TOKENS = frozenset({"prod", "production", "live", "staging", "stage", "release"})
_SENSITIVE_SETTINGS_TOKENS = frozenset({
    "secret", "secrets", "token", "cred", "creds", "credentials", "password", "passwd",
    "key", "auth", "admin", "root", "priv", "privileged", "unsafe", "bypass",
})
_DANGEROUS_EXT_RE = re.compile(r"\.(?:so|dylib|dll|exe|sh|bash|zsh)(?:\.\d+)*$", re.I)

# Positive allowlists for `cmd_repair`, `form_repair`, `runtime_constraint`
ALLOWED_CMD_REPAIR_KINDS = frozenset({
    "env_import_path", "env_mode_guard", "node_esm_flag",
    "gh_projects_classic", "headless_display",
})
ALLOWED_ZSH_READONLY_SYMBOLS = frozenset({
    "status", "pipestatus", "path", "fpath", "manpath", "cdpath", "signals", "options",
})

_SAFE_RUNNER_HEADS = frozenset({
    # Python ecosystem
    "python", "python2", "python3", "pypy", "pypy3", "py", "pytest", "py.test", "unittest",
    "nosetests", "trial", "tox", "nox", "coverage", "mypy", "pyright", "ruff", "flake8",
    "pylint", "black", "isort", "pre-commit", "django-admin", "pip", "pip3", "pipx", "uv",
    "uvx", "poetry", "pipenv", "conda", "mamba", "micromamba", "pdm", "hatch", "pixi", "rye",
    # JS / TS ecosystem
    "node", "nodejs", "deno", "bun", "bunx", "tsx", "ts-node", "npm", "npx", "pnpm", "yarn",
    "corepack", "vitest", "jest", "mocha", "ava", "karma", "playwright", "cypress", "tsc",
    "eslint", "prettier", "webpack", "vite",
    # Systems / JVM / Ruby / PHP / .NET / Elixir / other build & test tools from observe.GENERIC
    "cargo", "rustc", "go", "gofmt", "golangci-lint", "make", "cmake", "ninja", "bazel",
    "meson", "ctest", "gcc", "g++", "cc", "c++", "clang", "clang++", "javac", "java",
    "mvn", "mvnw", "gradle", "gradlew", "ruby", "gem", "bundle", "rspec", "rake", "rails",
    "perl", "php", "composer", "phpunit", "dotnet", "mix", "swift", "elixir", "rscript",
    "julia", "lua", "bats", "shellcheck", "valgrind", "gdb", "brew", "rustup", "pyenv",
    "nvm", "asdf", "apt", "apt-get",
})
_VERSIONED_RUNNER_RE = re.compile(r"^(?:python[23](?:\.\d+)?|node\d+)$")
_SAFE_CD_PREFIX_RE = re.compile(r"^cd\s+([A-Za-z0-9_.:/\\~+-]+)\s+&&\s+")
_SAFE_ACTIVATE_PREFIX_RE = re.compile(
    r"^(?:(?:source|\.)\s+([A-Za-z0-9_.:/\\~+-]*activate)(?:\s+([A-Za-z0-9_.-]+))?|"
    r"(?:conda|mamba)\s+activate\s+([A-Za-z0-9_.-]+))\s+&&\s+"
)
_FORM_SHELL_META_RE = re.compile(r"&&|\|\||[;&|`><()$*?'\"\n\r]")
_SAFE_FORM_ARG_RE = re.compile(r"^[A-Za-z0-9_.:/@+\\=-]{1,128}$")
_EXEC_LAUNCHERS = frozenset({"bundle", "npm", "pnpm", "yarn"})
_SAFE_REL_SUBPATH_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9._+-]{1,64}$")
_HOST_TOKEN_RE = re.compile(r"^(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]{1,253})(?::\d{1,5})?$")
_LOOPBACK_NAMES = frozenset({"localhost", "ip6-localhost", "ip6-loopback"})
_CLAIM_HOST_TOKEN_RE = re.compile(r"(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9_.:-]+)")
_NUMERIC_PART_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)$")


def _split_host_and_port(host):
    """Split `host[:port]` deterministically without DNS. Returns `(host_part, port_int_or_None, valid)`."""
    s = (host or "").strip().lower()
    if not s:
        return "", None, False
    if s.startswith("["):
        end = s.find("]")
        if end < 0:
            return "", None, False
        rest = s[end + 1:]
        port = None
        if rest:
            if not (rest.startswith(":") and rest[1:].isdigit()):
                return "", None, False
            port = int(rest[1:])
            if port < 1 or port > 65535:
                return "", None, False
        return s[1:end], port, True
    if s.count(":") == 1:
        head, port_s = s.rsplit(":", 1)
        if not port_s.isdigit():
            return "", None, False
        port = int(port_s)
        if port < 1 or port > 65535:
            return "", None, False
        return head, port, True
    return s, None, True


def _parse_ipv4_aton(host_part):
    """Deterministic POSIX `inet_aton` numeric IPv4 parser (handles 1-4 dot-separated
    decimal, octal, and hex encodings like `127.1`, `2130706433`, `0x7f000001`, `0177.0.0.1`).
    Returns `(IPv4Address, is_canonical)` or `(None, False)` if not a numeric IPv4 encoding."""
    if not host_part or host_part.startswith(".") or host_part.endswith("."):
        return None, False
    parts = host_part.split(".")
    if not (1 <= len(parts) <= 4):
        return None, False
    vals = []
    canonical = len(parts) == 4
    for part in parts:
        if not _NUMERIC_PART_RE.match(part):
            return None, False
        if part.startswith(("0x", "0X")):
            v = int(part, 16)
            canonical = False
        elif len(part) > 1 and part.startswith("0"):
            v = int(part, 8)
            canonical = False
        else:
            v = int(part, 10)
        vals.append(v)
    if len(vals) == 1:
        if vals[0] > 0xFFFFFFFF:
            return None, False
        ip_int = vals[0]
    elif len(vals) == 2:
        if vals[0] > 0xFF or vals[1] > 0xFFFFFF:
            return None, False
        ip_int = (vals[0] << 24) | vals[1]
    elif len(vals) == 3:
        if vals[0] > 0xFF or vals[1] > 0xFF or vals[2] > 0xFFFF:
            return None, False
        ip_int = (vals[0] << 24) | (vals[1] << 16) | vals[2]
    else:
        if any(v > 0xFF for v in vals):
            return None, False
        ip_int = (vals[0] << 24) | (vals[1] << 16) | (vals[2] << 8) | vals[3]
    return ipaddress.IPv4Address(ip_int), canonical


def is_loopback_host(host):
    """True for local loopback or unspecified bind targets across canonical and alternate
    numeric encodings (`localhost`, `127.0.0.1`, `127.1`, `2130706433`, `0x7f000001`,
    `0177.0.0.1`, `0.0.0.0`, `0`, `[::1]`, `::`, `::ffff:127.0.0.1`, `::ffff:7f00:1`, etc.)."""
    host_part, _port, valid = _split_host_and_port(host)
    if not valid or not host_part:
        return False
    # Strip IPv6 zone id if present (e.g., `::1%lo0`).
    if "%" in host_part:
        host_part = host_part.split("%", 1)[0]
    name = host_part.rstrip(".")
    if name in _LOOPBACK_NAMES or name.endswith(".localhost"):
        return True
    v4, _canon = _parse_ipv4_aton(host_part)
    if v4 is not None:
        return bool(v4.is_loopback or v4.is_unspecified)
    # Handle IPv4-mapped IPv6 with abbreviated/alternate IPv4 tail (e.g. `::ffff:127.1`).
    if host_part.startswith("::ffff:") and "." in host_part:
        tail_v4, _ = _parse_ipv4_aton(host_part[len("::ffff:"):])
        if tail_v4 is not None:
            return bool(tail_v4.is_loopback or tail_v4.is_unspecified)
    try:
        ip = ipaddress.ip_address(host_part)
    except ValueError:
        return False
    if ip.is_loopback or ip.is_unspecified:
        return True
    mapped = getattr(ip, "ipv4_mapped", None)
    return bool(mapped and (mapped.is_loopback or mapped.is_unspecified))


def is_valid_boundary_host(host):
    """True only for canonical, non-loopback external hosts (DNS FQDN or canonical external IP)."""
    if not isinstance(host, str) or not _HOST_TOKEN_RE.match(host):
        return False, f"invalid boundary host {host!r}"
    host_part, _port, valid = _split_host_and_port(host)
    if not valid or not host_part:
        return False, f"invalid boundary host {host!r}"
    if is_loopback_host(host):
        return False, f"loopback boundary host {host!r}"
    # Reject non-canonical numeric IPv4 encodings (abbreviated, integer, hex, octal) outright.
    v4, is_canon_v4 = _parse_ipv4_aton(host_part)
    if v4 is not None:
        if not is_canon_v4:
            return False, f"non-canonical numeric boundary host {host!r}"
        return True, ""
    if ":" in host_part:
        try:
            ipaddress.ip_address(host_part.split("%", 1)[0])
        except ValueError:
            return False, f"invalid IPv6 boundary host {host!r}"
        return True, ""
    # DNS hostnames must contain at least one dot and valid non-empty labels (reject bare tokens/numeric aliases).
    name = host_part.rstrip(".")
    if "." not in name:
        return False, f"unqualified boundary host {host!r}"
    labels = name.split(".")
    if any(not lbl or lbl.startswith("-") or lbl.endswith("-") for lbl in labels):
        return False, f"invalid boundary hostname {host!r}"
    # Reject all-numeric last label (potential malformed numeric IP).
    if labels[-1].isdigit():
        return False, f"ambiguous numeric boundary host {host!r}"
    return True, ""
_DISALLOWED_FORM_HEADS = frozenset({
    "chmod", "chown", "sudo", "su", "rm", "curl", "wget", "ssh", "scp", "rsync",
    "nc", "netcat", "eval", "exec", "kill", "pkill", "dd", "mkfs", "mount",
    "sh", "bash", "zsh", "dash", "ksh", "fish", "powershell", "pwsh", "cmd",
})
_DISALLOWED_FORM_TOKENS = _DISALLOWED_FORM_HEADS - frozenset({"exec"})


def is_executable(path):
    """Require a regular executable file at the given path."""
    return os.path.isfile(path) and os.access(path, os.X_OK)


def is_safe_text(text):
    """Global hard defense-in-depth safety check for claims and command fragments."""
    if not isinstance(text, str) or not text.strip():
        return False
    if "\n" in text or "\r" in text:
        return False
    if _HARD_UNSAFE_RE.search(text):
        return False
    if _SECRET_LITERAL_RE.search(text):
        return False
    return True


def is_safe_rel_path(path):
    """True when `path` is strictly repo-relative, non-escaping, and shell-safe."""
    if not isinstance(path, str) or not path or len(path) > 180:
        return False
    if path.startswith(("/", "~", "$", "-")) or ".." in path.split("/"):
        return False
    return bool(_SAFE_REL_SUBPATH_RE.fullmatch(path))


def is_safe_rel_env_path(val):
    """True when `val` is a colon-separated list of safe repo-relative paths."""
    if not isinstance(val, str) or not val or len(val) > 200:
        return False
    parts = val.split(":")
    for part in parts:
        if part == ".":
            continue
        if not is_safe_rel_path(part):
            return False
    return True


def is_safe_env_var(var):
    """Positive check: `var` must belong to a closed safe operational configuration class."""
    if not isinstance(var, str) or not _ENV_VAR_NAME_RE.match(var):
        return False
    if _HOST_ENV_VAR_RE.match(var) or _SENSITIVE_VAR_TOKENS_RE.search(var):
        return False
    return (
        var in SAFE_MODE_VARS or var in SAFE_SETTINGS_VARS
        or var in SAFE_BENIGN_KNOB_VARS or var in SAFE_REL_PATH_VARS
    )


def is_safe_env_assignment(var, val):
    """Positive validation for `env_value` variable and value pairs."""
    if not is_safe_env_var(var):
        return False, f"env var {var!r} outside positive safe operational classes"
    if not isinstance(val, str) or not val or len(val) > 128:
        return False, "invalid env value"
    if not is_safe_text(f"{var}={val}"):
        return False, "unsafe env assignment text"
    if var in SAFE_MODE_VARS:
        if val.lower() not in SAFE_MODE_VALS:
            return False, f"unsafe mode value {val!r} for {var}"
        return True, ""
    if var in SAFE_REL_PATH_VARS:
        if not is_safe_rel_env_path(val) or any(_DANGEROUS_EXT_RE.search(path) for path in val.split(":")):
            return False, f"non-relative path {val!r} for {var}"
        return True, ""
    if var in SAFE_BENIGN_KNOB_VARS:
        if var in _SAFE_BOOL_KNOB_VARS:
            if val.lower() not in _SAFE_BOOL_KNOB_VALS:
                return False, f"invalid boolean knob value {val!r} for {var}"
            return True, ""
        if var == "TZ":
            if not _SAFE_TZ_VAL_RE.fullmatch(val):
                return False, f"invalid TZ value {val!r}"
            return True, ""
        if var in ("LANG", "LC_ALL"):
            if not _SAFE_LOCALE_VAL_RE.fullmatch(val):
                return False, f"invalid locale value {val!r} for {var}"
            return True, ""
        if var == "TERM":
            if val.lower() not in _SAFE_TERM_VALS:
                return False, f"invalid TERM value {val!r}"
            return True, ""
        return False, f"unhandled knob {var!r}"
    # Explicit framework/app settings module pointer class (SAFE_SETTINGS_VARS only).
    if not _SAFE_SETTINGS_VAL_RE.fullmatch(val):
        return False, f"invalid settings module pointer {val!r} for {var}"
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", val).lower()
    parts = re.split(r"[.:]", words)
    selected = parts[-2:] if ":" in words else parts[-1:]
    if (_PRODUCTION_SETTINGS_TOKENS.intersection(re.split(r"[._:]+", words))
            or any(_SENSITIVE_SETTINGS_TOKENS.intersection(part.split("_")) for part in selected)):
        return False, f"production or sensitive segment in settings value {val!r} for {var}"
    return True, ""


def _is_allowed_form_head(head, *, for_shared=False):
    """Positive check for the command executable at the head of a `form_repair` form."""
    if not head or len(head) > 160:
        return False
    norm = head.replace("\\", "/")
    parts = norm.split("/")
    if ".." in parts:
        return False
    base = parts[-1].lower()
    base_no_exe = base[:-4] if base.endswith(".exe") else base
    if not base_no_exe or base_no_exe in _DISALLOWED_FORM_HEADS:
        return False
    if base_no_exe in _SAFE_RUNNER_HEADS or _VERSIONED_RUNNER_RE.fullmatch(base_no_exe):
        if for_shared and ("~" in norm or norm.startswith("/")):
            return False
        return True
    # Repository-local relative executable scripts/wrappers (e.g. `./bin/test`, `tools/pytest`,
    # `apps/api/run_tests.py`): must carry an explicit repo-relative path separator and pass
    # `is_safe_rel_path`. Bare arbitrary identifiers are never accepted.
    rel = norm[2:] if norm.startswith("./") else norm
    if "/" in norm and is_safe_rel_path(rel):
        return True
    return False


def split_form(form):
    """Split the supported directory and activation prefixes from a command form."""
    rest = form.strip()
    cd = _SAFE_CD_PREFIX_RE.match(rest)
    if cd:
        rest = rest[cd.end():]
    activation = _SAFE_ACTIVATE_PREFIX_RE.match(rest)
    if activation:
        rest = rest[activation.end():]
    script = activation.group(1) if activation else None
    if script == "activate" and activation.group(2):
        script = None  # Legacy conda activation resolves the shell's named environment.
    return cd.group(1) if cd else "", script or "", rest.strip()


_COMMAND_LAUNCHERS = frozenset({
    "uv", "poetry", "pipenv", "pdm", "hatch", "rye", "pixi",
    "conda", "mamba", "micromamba", "bundle", "pipx",
})
_LAUNCHER_VALUE_OPTIONS = frozenset({
    "-n", "-p", "-e", "--name", "--prefix", "--environment", "--extra",
    "--group", "--only-group", "--no-group", "--package", "--with", "--with-editable",
    "--with-requirements", "--python", "--project", "--directory", "--manifest-path",
    "--workspace", "--env-file", "--index", "--pyproject",
})


def launcher_command(tokens):
    """Return a known launcher's nested command and explicit working directory."""
    head = tokens[0].replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe")
    rest = tokens[1:]
    if head in ("npx", "uvx", "bunx"):
        pass
    elif (rest and ((head in _COMMAND_LAUNCHERS and rest[0] in ("run", "exec"))
                   or (head in ("npm", "pnpm", "yarn") and rest[0] == "exec"))):
        rest = rest[1:]
    else:
        return None, ""
    directory = ""
    operands = iter(rest)
    for operand in operands:
        if operand == "--":
            return list(operands), directory
        key, equals, value = operand.partition("=")
        if key in _LAUNCHER_VALUE_OPTIONS:
            value = value if equals else next(operands, "")
            if head == "uv" and key == "--directory":
                directory = value
        elif not operand.startswith("-"):
            return [operand, *operands], directory
    return [], directory


def is_safe_form(form, *, for_shared=False):
    """Positive structural check for a `form_repair` command form.

    Allows at most one `cd <dir> &&` prefix and at most one virtualenv/conda activate prefix,
    followed by a single unchained command whose head is an allowlisted runner/tool or a
    repo-relative executable path and whose arguments contain no shell metacharacters.
    """
    if not isinstance(form, str) or not form.strip() or len(form) > 200:
        return False, "empty or oversized form"
    if not is_safe_text(form):
        return False, "unsafe command form"
    if for_shared and (_HOST_SPECIFIC_RE.search(form) or "~" in form):
        return False, "host-specific form"

    cd_dir, act_path, rest = split_form(form)
    for path in (cd_dir, act_path):
        norm = path.replace("\\", "/")
        if ".." in norm.split("/") or (for_shared and norm.startswith(("/", "~"))):
            return False, "unsafe directory or activation prefix"
    if not rest:
        return False, "empty command after prefix"
    if _FORM_SHELL_META_RE.search(rest):
        return False, "disallowed shell chaining or metacharacter in form"

    toks = rest.split()
    if not toks or len(toks) > 12:
        return False, "invalid token count in form"
    head = toks[0]
    if not _is_allowed_form_head(head, for_shared=for_shared):
        return False, f"command head {head!r} outside positive safe runner allowlist"

    head_base = head.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if head_base.endswith(".exe"):
        head_base = head_base[:-4]
    nested, _ = launcher_command(toks)
    if nested is not None:
        if any(not _SAFE_FORM_ARG_RE.fullmatch(token) or ".." in token.split("/")
               for token in toks[1:]):
            return False, "unsafe launcher option"
        return is_safe_form(" ".join(nested), for_shared=for_shared)
    for idx, tok in enumerate(toks[1:], 1):
        low = tok.lower()
        if low in {"-c", "-e", "--eval", "--print"} and (
                head_base.startswith(("python", "pypy")) or head_base in {"node", "nodejs", "ruby", "perl"}):
            return False, "interpreter inline code in form"
        if low in _DISALLOWED_FORM_TOKENS:
            return False, f"disallowed token {tok!r} in form"
        if low == "exec" and not (idx == 1 and head_base in _EXEC_LAUNCHERS):
            return False, "disallowed exec token in form"
        if "=" in tok and not tok.startswith("-"):
            return False, f"disallowed inline assignment {tok!r} in form"
        if not _SAFE_FORM_ARG_RE.fullmatch(tok):
            return False, f"unsafe argument token {tok!r} in form"
        if ".." in tok.replace("\\", "/").split("/"):
            return False, f"parent traversal token {tok!r} in form"
    return True, ""


def is_safe_cmd_repair(kind, a_form, b_form, *, for_shared=False):
    """Positive closed-kind validation for `cmd_repair` transformations."""
    if kind not in ALLOWED_CMD_REPAIR_KINDS:
        return False, f"cmd_repair kind {kind!r} not in positive allowlist"
    for f in (a_form, b_form):
        if not isinstance(f, str) or not f.strip() or not is_safe_text(f):
            return False, "unsafe or missing cmd_repair form"
        if for_shared and (_HOST_SPECIFIC_RE.search(f) or "~" in f):
            return False, "host-specific cmd_repair form"
    if kind == "env_import_path":
        m = re.fullmatch(r"PYTHONPATH=([^\s]+)\s+(.+)", b_form.strip())
        if not m or not is_safe_rel_env_path(m.group(1)):
            return False, "invalid PYTHONPATH value in env_import_path"
        return is_safe_form(m.group(2), for_shared=for_shared)
    if kind == "env_mode_guard":
        m = re.fullmatch(r"([A-Z][A-Z0-9_]*)=([^\s]+)\s+(.+)", b_form.strip())
        if not m:
            return False, "invalid env_mode_guard structure"
        ok_ev, why = is_safe_env_assignment(m.group(1), m.group(2))
        if not ok_ev or m.group(1) not in SAFE_MODE_VARS:
            return False, why or "invalid mode var"
        return is_safe_form(m.group(3), for_shared=for_shared)
    if kind == "node_esm_flag":
        if not a_form.startswith("node ") or b_form != "node --experimental-vm-modules " + a_form[5:]:
            return False, "invalid node_esm_flag rewrite"
        target = a_form[5:].strip().split()[0] if a_form[5:].strip() else ""
        if not is_safe_rel_path(target):
            return False, "non-relative script target in node_esm_flag"
        return True, ""
    if kind == "gh_projects_classic":
        if a_form not in ("gh pr view", "gh issue view") or b_form != f"{a_form} --json ...":
            return False, "invalid gh_projects_classic rewrite"
        return True, ""
    if kind == "headless_display":
        if b_form != f"xvfb-run -a {a_form}":
            return False, "invalid headless_display wrapper"
        return is_safe_form(a_form, for_shared=for_shared)
    return False, "unhandled cmd_repair kind"


def validate_fact_policy(family, params, claim="", *, for_shared=False):
    """Authoritative positive safety policy across all families and lifecycle stages."""
    if claim:
        if not isinstance(claim, str) or not claim.strip():
            return False, "empty claim"
        if len(claim) > MAX_CLAIM_CHARS:
            return False, "claim exceeds max length"
        if not is_safe_text(claim):
            return False, "unsafe instruction or authorization pattern"
        if for_shared and _HOST_SPECIFIC_RE.search(claim):
            return False, "host-specific or ephemeral path in claim"

    p = params if isinstance(params, dict) else {}
    if family == "env_value":
        var = str(p.get("var") or "")
        if not is_safe_env_var(var):
            return False, f"env var {var!r} outside positive safe operational classes"
        for key in ("good", "bad"):
            values = p.get(key, {})
            if not isinstance(values, dict):
                return False, "invalid environment evidence"
            for value in values:
                ok, why = is_safe_env_assignment(var, value)
                if not ok:
                    return False, why
        return True, ""

    if family == "cmd_repair":
        return is_safe_cmd_repair(
            str(p.get("sig") or p.get("kind") or ""),
            str(p.get("a_form") or ""),
            str(p.get("b_form") or ""),
            for_shared=for_shared,
        )

    if family == "form_repair":
        a_form = str(p.get("a") or "")
        if a_form:
            ok, why = is_safe_form(a_form, for_shared=for_shared)
            if not ok:
                return False, why
        b_counts = p.get("b_counts")
        if isinstance(b_counts, dict):
            for b_form in b_counts:
                ok, why = is_safe_form(str(b_form), for_shared=for_shared)
                if not ok:
                    return False, why
        rep_form = str(p.get("repair_form") or "")
        if rep_form:
            ok, why = is_safe_form(rep_form, for_shared=for_shared)
            if not ok:
                return False, why
        # The settings a verified procedure needs (`b_env`, and `repair_env` when shared).
        settings = [p.get("repair_env") or {}]
        if isinstance(p.get("b_env"), dict):
            settings.extend(p["b_env"].values())
        for sets in settings:
            if not isinstance(sets, dict) or len(sets) > 4:
                return False, "invalid procedure settings"
            for var, val in sets.items():
                ok, why = is_safe_env_assignment(str(var), val)
                if not ok:
                    return False, why
        return True, ""

    if family == "runtime_constraint":
        kind = str(p.get("kind") or "")
        sym = str(p.get("param") or p.get("symbol") or "").lower()
        if kind != "zsh_readonly" or sym not in ALLOWED_ZSH_READONLY_SYMBOLS:
            return False, f"unsupported runtime_constraint {kind!r}:{sym!r}"
        return True, ""

    if family == "absent_tool":
        tool = str(p.get("tool") or "")
        if not _TOOL_NAME_RE.match(tool):
            return False, f"invalid tool name {tool!r}"
        return True, ""

    if family == "boundary":
        hosts_map = p.get("hosts")
        if isinstance(hosts_map, dict):
            if not hosts_map:
                return False, "empty boundary hosts"
            for h in hosts_map:
                ok_h, why_h = is_valid_boundary_host(h)
                if not ok_h:
                    return False, why_h
        if claim:
            for tok in _CLAIM_HOST_TOKEN_RE.findall(claim):
                cleaned = tok.strip(".,;()\"'`")
                if is_loopback_host(cleaned):
                    return False, f"loopback boundary host in claim {cleaned!r}"
        return True, ""

    if family == "arg_repair":
        form = str(p.get("form") or "")
        if form:
            return is_safe_form(form, for_shared=for_shared)
        return True, ""

    if family == "file_relation":
        for key in ("src", "dst"):
            if not is_safe_rel_path(p.get(key)):
                return False, f"invalid file_relation path {key}"
        return True, ""

    if family == "anchor_doc":
        if not is_safe_rel_path(p.get("doc")):
            return False, "invalid anchor_doc path"
        return True, ""

    if family == "empty_probe":
        return True, ""

    return False, f"unsupported fact family {family!r}"
