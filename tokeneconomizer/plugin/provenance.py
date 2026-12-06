"""Conservative admission of session sources before deterministic learning."""
import json
import os
import re
import tempfile
from urllib.parse import unquote, urlsplit

from . import paths

MANIFEST = "history-exclusions.json"
_VERSION = 1
_ABSENT = object()
_KEYS = {
    "cwd", "workdir", "workingdirectory", "workspacepaths", "workspaceuris",
    "path", "paths", "filepath", "relativepath", "targetfile", "absolutepath", "candidatepaths",
}
_CWD_KEYS = {"cwd", "workdir", "workingdirectory", "workspacepaths", "workspaceuris"}
_CD = re.compile(r"(?:^|[;&|\n])\s*cd\s+(?:--\s+)?(?:\"([^\"]+)\"|'([^']+)'|([^\s;&|]+))")
_SHELL_VAR_RE = re.compile(r"\$(?:\{[A-Za-z_][A-Za-z0-9_]*[^}]*\}|[A-Za-z_][A-Za-z0-9_]*)")


def _is_within(child, parent):
    """True when normalized `child` equals `parent` or lies strictly beneath it."""
    if not child or not parent:
        return False
    try:
        return os.path.commonpath((parent, child)) == parent
    except ValueError:
        return False


def _scratch_roots(env):
    """Non-git temporary and agent scratchpad roots that do not imply another repository."""
    roots = ["/tmp", "/var/tmp", tempfile.gettempdir()]
    home = paths.home_dir(env)
    if home:
        roots.extend([
            os.path.join(home, ".gemini", "antigravity-cli", "brain"),
            os.path.join(home, ".claude"),
        ])
    out = []
    for r in roots:
        if r:
            real = os.path.realpath(r)
            if real not in out:
                out.append(real)
    return tuple(out)


def _read_manifest(root):
    try:
        with open(os.path.join(root, MANIFEST), encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return _ABSENT
    except (OSError, ValueError):
        return None


def _exclusion_policy(doc):
    if not isinstance(doc, dict) or doc.get("version") != _VERSION:
        return None
    out = {}
    for key in ("session_ids", "sha256", "paths", "repository_keys"):
        if key == "repository_keys" and key not in doc:
            continue
        items = doc.get(key, [])
        if not isinstance(items, list) or not all(isinstance(s, str) and s.strip() for s in items):
            return None
        if key == "sha256" and any(not re.fullmatch(r"[a-fA-F0-9]{64}", s) for s in items):
            return None
        out[key] = sorted(set(s.lower() if key == "sha256" else s for s in items))
    return out


def exclusions(root):
    """Missing manifests are optional. Malformed manifests fail closed."""
    doc = _read_manifest(root)
    return {} if doc is _ABSENT else _exclusion_policy(doc)


def is_experimental(env):
    return str(env.get("TE_EXPERIMENTAL") or "").strip().lower() in ("1", "true", "yes", "on")


def excludes_session(rules, *ids, content_hash=""):
    """Match exact native identities or a known transcript fingerprint."""
    return (rules is None or any(sid in rules.get("session_ids", ()) for sid in ids)
            or bool(content_hash and content_hash in rules.get("sha256", ())))


def record_experimental_session(root, sid, content_hash=""):
    """Atomically extend the configured history exclusion manifest."""
    from .store import Store

    store = Store(root)
    policy = exclusions(root)
    if (policy is not None and sid in policy.get("session_ids", ())
            and (not content_hash or content_hash in policy.get("sha256", ()))):
        return
    with store.locked("history-exclusions", timeout=1.0) as locked:
        if not locked:
            raise TimeoutError("could not lock history exclusion manifest")
        doc = _read_manifest(root)
        if doc is _ABSENT:
            doc = {"version": _VERSION}
        policy = _exclusion_policy(doc)
        if policy is None:
            raise ValueError("invalid history exclusion manifest")
        doc["session_ids"] = sorted(set(policy["session_ids"]) | {sid})
        if content_hash:
            doc["sha256"] = sorted(set(policy["sha256"]) | {content_hash})
        store.write(MANIFEST, doc)


def allows_repository(rules, key):
    """Apply the optional positive scope to historical imports and shared learning."""
    return rules is not None and ("repository_keys" not in rules or key in rules["repository_keys"])


def _path(value):
    if not isinstance(value, str) or not value:
        return ""
    if value.startswith("file://"):
        url = urlsplit(value)
        return unquote(url.path) if url.netloc in ("", "localhost") else ""
    return value


_CTX_SHELL_LANGS = frozenset({
    "shell", "sh", "bash", "zsh", "dash", "ksh", "fish", "powershell", "pwsh",
})


def _structured(row):
    """Yield paths and their roles, without searching arbitrary transcript prose."""
    stack = [row]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
            continue
        if not isinstance(item, dict):
            continue
        lang = str(item.get("language") or "").strip().lower()
        is_ctx_shell = lang in _CTX_SHELL_LANGS and isinstance(item.get("code"), str)
        if is_ctx_shell:
            for match in _CD.finditer(item["code"]):
                yield "cd", next(v for v in match.groups() if v is not None)
            file_arg = item.get("file")
            if isinstance(file_arg, str) and (name := _path(file_arg)):
                yield "file", name
        for key, value in item.items():
            key = key.replace("_", "").lower()
            if key in _KEYS:
                for v in value if isinstance(value, list) else (value,):
                    if name := _path(v):
                        yield key, name
            elif key in ("command", "cmd", "commandline"):
                command = value if isinstance(value, str) else (
                    value[-1] if isinstance(value, list) and value and isinstance(value[-1], str)
                    else "")
                for match in _CD.finditer(command):
                    yield "cd", next(v for v in match.groups() if v is not None)
            elif key == "commands" and isinstance(value, list):
                for entry in value:
                    if isinstance(entry, str):
                        for match in _CD.finditer(entry):
                            yield "cd", next(v for v in match.groups() if v is not None)
            elif key in ("arguments", "args") and isinstance(value, str) and value.startswith("{"):
                try:
                    stack.append(json.loads(value))
                except ValueError:
                    continue
            if isinstance(value, (dict, list)):
                stack.append(value)


_CONTAINER_HELPER_DIRS = frozenset({
    "artifacts", "handoff", "handoffs", "docs", "logs", "notes",
    "worktrees", "wt", "checkouts",
})


def _is_container_helper(canonical, container):
    """True when `canonical` is the worktree container itself or an allowlisted non-git helper dir."""
    if not container or not _is_within(canonical, container):
        return False
    if canonical == container:
        return True
    rel = os.path.relpath(canonical, container)
    top = rel.split(os.sep, 1)[0].lower()
    return top in _CONTAINER_HELPER_DIRS


def _workspace_container(real_repo, env):
    """For worktree or nested-checkout layouts (e.g. `<proj>/worktrees/<wt>` or
    `<proj>/<proj>`), return the non-git container directory `<proj>` so sibling
    `artifacts/` or `handoff/` directories do not falsely reject the session."""
    if not real_repo:
        return ""
    home = paths.home_dir(env)
    parent = os.path.dirname(real_repo)
    if os.path.basename(parent).lower() in ("worktrees", "wt", "checkouts"):
        cand = os.path.dirname(parent)
    elif os.path.basename(parent).lower() == os.path.basename(real_repo).lower():
        cand = parent
    else:
        return ""
    if not cand or cand == "/" or (home and os.path.realpath(cand) == home):
        return ""
    if os.path.basename(cand).lower() in ("projects", "repos", "src", "code", "tmp", "var"):
        return ""
    return os.path.realpath(cand)


def scan(path, head, repo, env, excluded, *, relocated=False):
    """Check all structured provenance. Returns a skip reason, or None."""
    base = paths.expand_user(head.get("cwd") or repo.root, env)
    norm_base = os.path.normpath(base)
    real_repo = os.path.realpath(repo.root)
    container = _workspace_container(real_repo, env)
    scratch = _scratch_roots(env)
    cwd_cache = {}

    def check(key, value):
        if excluded(value):
            return "excluded_path"
        is_cd = key == "cd"
        if is_cd:
            # `cd -` only returns to a previously visited directory (already scanned).
            # Unexpanded shell variables (`cd "$WORKTREE"`, `cd $A/_other`) are never
            # evaluated and fail closed as `unresolved_workspace` in production Tier A so
            # cross-checkout/fork hops cannot silently bypass repository attribution.
            if value == "-":
                return None
            if _SHELL_VAR_RE.search(value):
                return "unresolved_workspace"
        expanded = paths.expand_user(value, env)
        if excluded(expanded):
            return "excluded_path"
        absolute = expanded if os.path.isabs(expanded) else os.path.join(base, expanded)
        norm_abs = os.path.normpath(absolute)
        canonical = os.path.realpath(absolute)
        if excluded(canonical):
            return "excluded_path"
        is_dir_assertion = is_cd or key in _CWD_KEYS
        if not is_dir_assertion:
            # File operations can also target another checkout. Outside files without a
            # checkout (e.g. logs) are not working-directory assertions.
            if not os.path.exists(canonical):
                return None
            if not os.path.isdir(canonical):
                canonical = os.path.dirname(canonical)
        if canonical not in cwd_cache:
            found = paths.find_repo_root(canonical, env) if os.path.isdir(canonical) else None
            cwd_cache[canonical] = (paths.repo_identity(found, env).key if found else None)
        identity = cwd_cache[canonical]
        if identity and identity != repo.key:
            return "mixed_repository"
        if is_dir_assertion and not identity:
            if relocated and _is_within(norm_abs, norm_base):
                return None
            if _is_within(canonical, real_repo):
                return None
            if is_cd and os.path.isabs(expanded) and any(_is_within(canonical, sr) for sr in scratch):
                return None
            if is_cd and container and os.path.isdir(canonical) and _is_container_helper(canonical, container):
                return None
            return "unresolved_workspace"
        return None

    for key, value in _structured(head):
        if reason := check(key, value):
            return reason
    try:
        with open(path, encoding="utf-8") as file:
            seen = False
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    return "unreadable_provenance"
                seen = True
                for key, value in _structured(row):
                    if reason := check(key, value):
                        return reason
    except (OSError, ValueError, UnicodeError):
        return "unreadable_provenance"
    return None if seen else "unreadable_provenance"
