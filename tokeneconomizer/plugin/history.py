"""Importing a repository's sessions from before the plugin, from the agent's own session logs.

The plugin learns from sessions it sees end. Claude Code keeps every session's log
(`~/.claude/projects/<folder>/<session id>.jsonl`, or under `$CLAUDE_CONFIG_DIR`), so the
sessions a repository ran before the plugin was installed can be folded too, once, and learning
starts at install rather than some sessions later. `te history import` does it; with
`history_import` on (it is off by default), the first session start in a repository starts it
by itself, in a detached process.

Which logs are this repository's: each log's recorded directory is keyed with `repo_identity`,
as a live session's is. Where that directory no longer exists (a moved checkout, a renamed
home), Claude Code has moved the log to the folder it derives from the directory's new path, so
the log's folder name is matched EXACTLY against the one Claude Code derives from the
repository's root (`trace.claude_project_folder`): never a prefix, or `widget-shell` would be
taken for `widget`. Left out: a log written in the last `fold.STALE_S` (its session may still be
running), one already folded or recorded by the plugin's own hooks, one with no prompt, one over
`MAX_BYTES`, one older than `history_days`, and a one-prompt SDK run (`claude -p`, a script),
whose restricted tools and long autonomous turns say little about the person's own sessions.
The newest `history_max_sessions` are kept, and folded oldest first.

Time order is the point of most of what follows. Folding treats each session as the newest so
far: a fact recent sessions no longer support would come back, and tools in use lately would
look long unused, if older sessions were folded after newer ones. So:

  * an import runs only into a store with nothing folded yet. A repository that already has
    folded sessions records `{"state": "skipped"}` and never tries again; `te history import`
    there refuses, with the reason;
  * the import holds the repository's one fold lock for its whole run, and while `history.json`
    says `running` or `partial` no live fold folds (`fold.import_blocks`, checked before the
    lock is taken, so a session's end never waits on the import): the session stays pending,
    and the import folds the pending sessions, oldest first, once it is done;
  * the plan -- the ordered session ids and paths -- is saved, and a run stopped by its time
    budget (`BUDGET_S`) is `partial` and resumes the same plan in the same order. The run
    refreshes a heartbeat; one gone stale (`HEARTBEAT_STALE_S`: the process died) lets the next
    session start restart it, so live folding cannot stay blocked. A session whose fold fails is
    counted as skipped and not tried again, and so is one the import's process died on
    `MAX_ATTEMPTS` times (`attempt`).

An imported session is folded to learn from and nothing else (`fold.fold_locked(imported=True)`):
scored against the tools its own log shows, never today's catalog; no model call; no deny rule
held, written or given back; its ledger record and `folded.json` entry say `imported`, and `te
status` counts it apart from the sessions the plugin ran with. Tool pruning keeps the plugin's own
sessions' evidence apart too, and `toolprune=auto` writes by itself only what that alone is
enough for (`fold._fold_toolprune`). Each imported session's prompt-turns are replayed through
the loop guard with no envelope and no judge -- it can neither redirect nor stop anything -- and
the turns that ended green seed the repository's envelope (`replay_envelope`).

`history.json` (beside `folded.json`):

    {"state": "running" | "partial" | "done" | "skipped" | "stopped", "reason",
     "plan": [{"id", "path", "started", "ended"}], "next", "imported", "skipped": {why: n},
     "over_limit", "attempt": {"id", "n"}, "started", "heartbeat", "finished", "noticed"}
"""
try:
    import fcntl
except ImportError:          # pragma: no cover - Windows
    fcntl = None

try:
    import msvcrt
except ImportError:          # pragma: no cover - POSIX
    msvcrt = None

import fnmatch
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import traceback

from .. import loopguard, trace
from ..microskills import envfacts
from ..names import repo_filename
from . import fold, paths, provenance, shared
from . import store as store_mod
from .hosts import _EXIT_RE, RESULT_CAP, claude_success_code

STATE = fold.HISTORY
CHECKPOINTS = "history_checkpoints.json"
LOG = "history.log"
BUDGET_S = 1800                    # one run's time budget; a longer import resumes next time
CATCHUP_INTERVAL_S = 600           # minimum seconds between automatic session-start catchups
CATCHUP_BUDGET_S = 30.0            # bounded budget for automatic session-start catchup
HEARTBEAT_STALE_S = 900            # a running import this quiet has died
NO_PID_STALE_S = 30                # a running entry with no pid is stale after this grace period
MAX_BYTES = 256 * 1024 * 1024      # a log larger than this is not read
HISTORY_LOCK_S = 1.0               # a session start's wait for `history.json` (then next time)
MAX_ATTEMPTS = 2                   # runs that died on one session before it is left out
_clock = time.monotonic            # the run's budget clock


def _record_error(root):
    try:
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "errors.log"), "a", encoding="utf-8") as fh:
            fh.write(f"--- {time.strftime('%Y-%m-%dT%H:%M:%S')} pid={os.getpid()} (history)\n")
            fh.write(traceback.format_exc())
    except Exception:
        pass


def read_state(ctx):
    """`history.json` as a dict; None when there is none, or it is not a JSON object."""
    doc = ctx.store.read(STATE)
    return doc if isinstance(doc, dict) else None


def _num(v, default=0):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def _pid_dead(pid):
    if os.name == "nt" or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except OSError:
        return False


def _stale(doc, now):
    pid = doc.get("pid")
    if pid is None:
        return now - _num(doc.get("heartbeat") or doc.get("started")) >= NO_PID_STALE_S
    if _pid_dead(pid):
        return True
    return now - _num(doc.get("heartbeat")) >= HEARTBEAT_STALE_S


def _ledger_size(store):
    try:
        return os.path.getsize(store.path("ledger.jsonl"))
    except OSError:
        return 0


def _session_records(store):
    """The ledger's records of folded sessions. Not the loop guard's judge's `overhead`
    records: it charges those while a session runs, before anything is folded."""
    if _ledger_size(store) == 0:
        return []
    return [r for r in store.read_lines("ledger.jsonl")
            if isinstance(r, dict) and r.get("kind") == "session"]


def _nothing_folded(store):
    """Has nothing been folded into this store: no `folded.json` entry, no session record?"""
    return not (store.read("folded.json") or {}) and not _session_records(store)


def _live_folds(store):
    """Has a session other than an imported one been folded here?"""
    folded = store.read("folded.json") or {}
    if any(not (isinstance(v, dict) and v.get("imported")) for v in folded.values()):
        return True
    return any(not r.get("imported") for r in _session_records(store))


def _folded_by_import(store, sid):
    """Is `sid` in `folded.json` as a session this repository's import folded?"""
    entry = (store.read("folded.json") or {}).get(sid)
    return isinstance(entry, dict) and bool(entry.get("imported"))


def _refusal(ctx, resuming):
    """Why an import may not run here now (one line), or None. A resumed import may go on while
    every fold so far is its own."""
    if resuming:
        if _live_folds(ctx.store):
            return (f"{ctx.repo.label} has sessions folded since this import started; its "
                    f"earlier sessions would be learned after them")
        return None
    if not _nothing_folded(ctx.store):
        return (f"{ctx.repo.label} already has folded sessions; earlier ones would be learned "
                f"after them, so its history is read only before the first session is folded")
    return None


# ---- which logs ------------------------------------------------------------------------------
def _identity(cwd, env, cache):
    if cwd not in cache:
        from .paths import repo_identity
        try:
            cache[cwd] = repo_identity(cwd, env).key
        except (OSError, ValueError):
            cache[cwd] = None
    return cache[cwd]


def is_this_repository(ctx, folder, cwd, cache=None, remote=""):
    """Is a log filed under `folder` that names `cwd` a session of this repository? Its recorded
    directory decides, keyed as a live session's is; if that directory is gone and `remote`
    matches the repository's normalized remote, it still matches; otherwise the host's own
    folder rule decides."""
    cache = {} if cache is None else cache
    if cwd and os.path.isdir(cwd):
        return _identity(cwd, ctx.env, cache) == ctx.repo.key
    if remote and ctx.repo.remote:
        from .paths import normalize_remote
        if normalize_remote(remote) == ctx.repo.remote:
            return True
    return ctx.host.folder_matches(ctx.repo.root, folder)


_DEFAULT_EXCLUDE_PATTERNS = (
    "*/benchmarks/*", "*/holdout/*", "*/holdout", "*/harness2*",
    "*/v2-benchmarks/*", "*/live-benchmarks/*",
    "benchmarks/*", "holdout/*", "harness2*", "v2-benchmarks/*", "live-benchmarks/*",
)
_EXCLUDED_COMPONENTS = frozenset({"benchmarks", "holdout", "v2-benchmarks", "live-benchmarks"})


def _is_excluded_path(path, cwd, extra_patterns=()):
    patterns = [p.lower() for p in list(_DEFAULT_EXCLUDE_PATTERNS) + list(extra_patterns or ())]
    for target in (path, cwd):
        if not target:
            continue
        norm = str(target).replace("\\", "/").lower()
        parts = [part for part in norm.split("/") if part]
        if any(part in _EXCLUDED_COMPONENTS or part.startswith("harness2") for part in parts):
            return True
        for pat in patterns:
            if fnmatch.fnmatch(norm, pat):
                return True
    return False


def _entry_policy_exclusion(ctx, sid, entry, rules):
    """Why the exclusion policy now covers a folded session, from what `folded.json` recorded
    of it (its ids, its transcript's fingerprint and path), so that the answer needs no
    transcript; None when it does not. Planning and reconciliation share it, so a rebuild
    marks exactly what the plan found."""
    if rules is None or not isinstance(entry, dict):
        return None
    if sid in rules.get("session_ids", ()) or (
            entry.get("native_session_id") and entry["native_session_id"] in rules.get("session_ids", ())):
        return "excluded_session_id"
    if entry.get("content_hash") and entry["content_hash"] in rules.get("sha256", ()):
        return "excluded_content_hash"
    patterns = [*ctx.config.history_exclude_patterns, *rules.get("paths", ())]
    if entry.get("transcript") and _is_excluded_path(entry["transcript"], None, patterns):
        return "excluded_path"
    return None


def source_exclusion(ctx, path, sid, *, head=None, policy=None, historical=False):
    """One admission check for planning, resumed imports and live folding."""
    rules = provenance.exclusions(ctx.root) if policy is None else policy
    if rules is None:
        return "invalid_exclusion_manifest"
    if historical and not provenance.allows_repository(rules, ctx.repo.key):
        return "repository_outside_history_scope"
    if provenance.is_experimental(ctx.env):
        return "experimental_session"
    if sid in rules.get("session_ids", ()):
        return "excluded_session_id"
    patterns = [*ctx.config.history_exclude_patterns, *rules.get("paths", ())]
    if _is_excluded_path(path, ctx.repo.root, patterns):
        return "excluded_path"
    # Preserve the existing live fold behavior of hosts without a native history reader.
    if not historical and not getattr(ctx.host, "keeps_history", False):
        return None
    if not path or not os.path.isfile(path):
        return "unreadable_provenance" if historical else None
    head = ctx.host.log_head(path) if head is None else head
    if head.get("compressed"):
        return "compressed"
    if _is_excluded_path(path, head.get("cwd"), patterns):
        return "excluded_path"
    if head.get("session_id") in rules.get("session_ids", ()):
        return "excluded_session_id"
    if historical and head.get("attribution_status") in (
            "ambiguous", "deleted_checkout", "deleted_workspace", "unattributed"):
        return head["attribution_status"]
    if rules.get("sha256") and file_content_hash(path) in rules["sha256"]:
        return "excluded_content_hash"
    cwd = head.get("cwd")
    # Only the already established original session root may be missing. A different
    # deleted work directory in the same transcript remains ambiguous.
    relocated = bool(historical and cwd and not os.path.isdir(cwd) and (
        (head.get("remote") and paths.normalize_remote(head["remote"]) == ctx.repo.remote)
        or ctx.host.folder_matches(ctx.repo.root, os.path.basename(os.path.dirname(path)))))
    return provenance.scan(path, head, ctx.repo, ctx.env,
                           lambda value: _is_excluded_path(value, None, patterns),
                           relocated=relocated)


def _headless(head, prompts):
    """A one-prompt SDK run: `claude -p`, `codex exec`, or a script through the SDK."""
    return prompts <= 1 and str(head.get("entrypoint") or "").lower().startswith("sdk")


def appended_since_fold(entry, path):
    """Has the transcript folded as `entry` only grown since -- its first `size` bytes still
    the bytes that were folded? A continued conversation is then folded again from its whole,
    current transcript; a rewritten one is not taken for it."""
    if not isinstance(entry, dict):
        return False
    size, saved = entry.get("size"), entry.get("content_hash")
    try:
        if not size or not saved or not path or os.path.getsize(path) <= int(size):
            return False
        h = hashlib.sha256()
        left = int(size)
        with open(path, "rb") as fh:
            while left > 0:
                chunk = fh.read(min(65536, left))
                if not chunk:
                    return False
                h.update(chunk)
                left -= len(chunk)
        return h.hexdigest() == saved
    except (OSError, ValueError, TypeError):
        return False


def file_content_hash(path):
    """SHA-256 hex digest of `path` bytes, or '' when unreadable."""
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def extraction_version(config):
    return (envfacts.FORM_EVIDENCE_VERSION if config.form_repair_evidence == "opportunity"
            else envfacts.EXTRACTION_VERSION)


def target_evidence_schema():
    return envfacts.EVIDENCE_SCHEMA_VERSION


def _envfacts_state_path_readonly(ctx):
    """Return existing `envfacts_state/*.json` path without creating directories, or None."""
    from ..names import repo_filename
    sdir = os.path.join(ctx.mech_dir, envfacts.STATE_SUBDIR)
    if not os.path.isdir(sdir):
        return None
    exact = os.path.join(sdir, repo_filename(ctx.repo.label) + ".json")
    if os.path.isfile(exact):
        return exact
    try:
        jsons = sorted(f for f in os.listdir(sdir) if f.endswith(".json"))
    except OSError:
        return None
    if len(jsons) == 1:
        return os.path.join(sdir, jsons[0])
    return None


def _stored_versions(ctx):
    """Return `(extraction_version, evidence_schema)` for saved state, or `(None, None)` if empty."""
    inj = ctx.store.read("injection.json")
    ef_path = _envfacts_state_path_readonly(ctx)
    ef_doc = None
    if ef_path:
        try:
            with open(ef_path, encoding="utf-8") as fh:
                ef_doc = json.load(fh)
        except (OSError, ValueError):
            ef_doc = None
    inj_v = int(inj.get("extraction_version") or 1) if isinstance(inj, dict) else None
    ef_v = int(ef_doc.get("extraction_version") or 1) if isinstance(ef_doc, dict) else None
    inj_s = int(inj.get("evidence_schema") or 1) if isinstance(inj, dict) else None
    ef_s = int(ef_doc.get("evidence_schema") or 1) if isinstance(ef_doc, dict) else None

    if ef_v is not None and inj_v is not None:
        saved_v = ef_v if ef_v == inj_v else min(ef_v, inj_v)
    elif ef_v is not None:
        saved_v = ef_v
    elif inj_v is not None:
        saved_v = inj_v
    elif not _nothing_folded(ctx.store):
        saved_v = 1
    else:
        return None, None

    if ef_s is not None and inj_s is not None:
        saved_s = min(ef_s, inj_s)
    elif ef_s is not None:
        saved_s = ef_s
    elif inj_s is not None:
        saved_s = inj_s
    else:
        saved_s = 1
    return saved_v, saved_s


def _load_checkpoints(store):
    doc = store.read(CHECKPOINTS)
    if isinstance(doc, dict) and isinstance(doc.get("files"), dict):
        return doc
    return {"version": 1, "extraction_version": envfacts.EXTRACTION_VERSION, "files": {}}


def _save_checkpoints(store, ckpt):
    ckpt.setdefault("extraction_version", envfacts.EXTRACTION_VERSION)
    ckpt["updated"] = time.time()
    store.write(CHECKPOINTS, ckpt)


def _needs_extraction_upgrade(ctx):
    """True when saved learning state was built by a different extractor version than the
    configured one: an older one, or the opt-in v4 policy after a switch back to v3."""
    if ctx.config.microskills == "off" or _nothing_folded(ctx.store):
        return False
    saved_v, _saved_s = _stored_versions(ctx)
    if saved_v is not None and saved_v != extraction_version(ctx.config):
        return True
    return False


def _needs_reconcile_upgrade(ctx):
    """True when saved learning state differs in extractor version OR evidence schema."""
    if ctx.config.microskills == "off" or _nothing_folded(ctx.store):
        return False
    saved_v, saved_s = _stored_versions(ctx)
    if saved_v is None:
        return False
    if saved_v != extraction_version(ctx.config):
        return True
    if saved_s is None or saved_s < target_evidence_schema():
        return True
    return False


_TERMINAL_SKIP_STATUSES = frozenset({
    "other_repo", "subagent", "excluded_path", "compressed", "no_prompt",
    "headless", "unsafe_id", "too_large", "ambiguous", "deleted_checkout",
    "deleted_workspace", "duplicate", "over_limit", "unattributed",
    "mixed_repository", "unresolved_workspace", "unreadable_provenance",
    "excluded_session_id", "excluded_content_hash", "experimental_session",
})


def _provenance_policy_key(cfg, policy, remote=""):
    return hashlib.sha256(json.dumps(
        # The limits are part of the key: changing them reclassifies what they left out.
        # So is the remote `is_this_repository` matches deleted checkouts by: a classification
        # made without it (a store reconciled with no repo.json) must not hide them later.
        [1, extraction_version(cfg), cfg.history_exclude_patterns, policy,
         cfg.history_max_sessions, cfg.history_days, remote or ""], sort_keys=True
    ).encode()).hexdigest()


def _plan_with_checkpoints(ctx, now=None, use_checkpoints=True, deadline=None):
    """Internal planner returning (plan_dict, updated_checkpoints_dict)."""
    now = time.time() if now is None else now
    cfg = ctx.config
    policy = provenance.exclusions(ctx.root)
    policy_key = _provenance_policy_key(cfg, policy, ctx.repo.remote)
    if not provenance.allows_repository(policy, ctx.repo.key):
        reason = "invalid_exclusion_manifest" if policy is None else "repository_outside_history_scope"
        return {"sessions": [], "skipped": {reason: 1}, "over_limit": 0}, _load_checkpoints(ctx.store)
    folded = ctx.store.read("folded.json") or {}
    ckpt = _load_checkpoints(ctx.store) if use_checkpoints else {"version": 1, "files": {}}
    if ckpt.get("provenance_policy") != policy_key:
        ckpt = {"version": 1, "files": {}, "provenance_policy": policy_key}
    ckpt["extraction_version"] = extraction_version(cfg)
    ckpt_files = ckpt.setdefault("files", {})
    skipped, found, cache, seen_sids = {}, [], {}, set()
    seen_hashes = {
        v.get("content_hash") for v in folded.values()
        if isinstance(v, dict) and v.get("content_hash")
    }

    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1

    for log in ctx.host.history(ctx.env, cfg.history_dirs):
        if deadline is not None and _clock() >= deadline:
            # Persist the completed classifications, but apply the age/order/cap only
            # after a complete inventory. Do not fold a partial newest-first plan.
            return {"sessions": [], "skipped": skipped, "over_limit": 0,
                    "incomplete": True}, ckpt
        path = log["path"]
        real_p = os.path.realpath(path)
        mtime, size = log["mtime"], log["size"]
        cached = ckpt_files.get(real_p) if use_checkpoints else None
        if (isinstance(cached, dict) and cached.get("mtime") == mtime
                and cached.get("size") == size):
            st = cached.get("status")
            csid = cached.get("sid")
            if st == "other_repo":
                continue
            if st in _TERMINAL_SKIP_STATUSES:
                skip(st)
                continue
            if st == "already_folded" or (csid and csid in folded
                                          and not appended_since_fold(folded[csid], path)):
                if csid:
                    seen_sids.add(csid)
                skip("already_folded")
                continue
            candidate = cached.get("candidate")
            if st == "planned" and isinstance(candidate, dict) and csid:
                c_hash = candidate.get("content_hash")
                if csid in seen_sids or (c_hash and c_hash in seen_hashes):
                    skip("duplicate")
                    continue
                seen_sids.add(csid)
                if c_hash:
                    seen_hashes.add(c_hash)
                if mtime > now - fold.STALE_S:
                    skip("recent")
                elif cfg.history_days > 0 and mtime < now - cfg.history_days * 86400:
                    skip("too_old")
                elif os.path.exists(ctx.store.path("sessions", f"{csid}.json")):
                    skip("recorded_live")
                else:
                    found.append(candidate)
                continue

        head = ctx.host.log_head(path)
        if head.get("compressed"):
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "status": "compressed"}
            skip("compressed")
            continue
        if head.get("is_active"):
            skip("active")
            continue
        if head.get("attribution_status") in ("ambiguous", "deleted_checkout", "deleted_workspace", "unattributed"):
            st = head["attribution_status"]
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "status": st}
            skip(st)
            continue
        if not is_this_repository(ctx, log["folder"], head.get("cwd"), cache,
                                  remote=head.get("remote", "")):
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "status": "other_repo"}
            continue
        if head.get("is_subagent"):
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "status": "subagent"}
            skip("subagent")
            continue
        if _is_excluded_path(path, head.get("cwd"), cfg.history_exclude_patterns):
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "status": "excluded_path"}
            skip("excluded_path")
            continue
        sid = ctx.host.safe_session_id(head.get("session_id") or log["session_id"])
        if sid is None:
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "status": "unsafe_id"}
            skip("unsafe_id")
        elif sid in seen_sids:
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "sid": sid, "status": "duplicate"}
            skip("duplicate")
        elif mtime > now - fold.STALE_S:
            seen_sids.add(sid)
            skip("recent")                         # may be running
        elif cfg.history_days > 0 and mtime < now - cfg.history_days * 86400:
            seen_sids.add(sid)
            skip("too_old")
        elif size > MAX_BYTES:
            seen_sids.add(sid)
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "sid": sid, "status": "too_large"}
            skip("too_large")
        elif sid in folded and not appended_since_fold(folded[sid], path):
            seen_sids.add(sid)
            ckpt_files[real_p] = {"mtime": mtime, "size": size, "sid": sid, "status": "already_folded"}
            skip("already_folded")
        elif sid in folded:
            # Folded before and continued since (a resumed conversation): folded again, and
            # the learning ledger credits only what the continuation adds.
            seen_sids.add(sid)
            found.append({"id": sid, "path": path, "started": head.get("started") or mtime,
                          "ended": mtime, "content_hash": file_content_hash(path),
                          "resumed": True})
        elif os.path.exists(ctx.store.path("sessions", f"{sid}.json")):
            seen_sids.add(sid)
            skip("recorded_live")
        else:
            seen_sids.add(sid)
            reason = source_exclusion(ctx, path, sid, head=head, policy=policy, historical=True)
            if reason:
                ckpt_files[real_p] = {"mtime": mtime, "size": size, "sid": sid, "status": reason}
                skip(reason)
                continue
            prompts = ctx.host.prompt_count(path) or 0
            if prompts <= 0:
                ckpt_files[real_p] = {"mtime": mtime, "size": size, "sid": sid, "status": "no_prompt"}
                skip("no_prompt")
            elif _headless(head, prompts):
                ckpt_files[real_p] = {"mtime": mtime, "size": size, "sid": sid, "status": "headless"}
                skip("headless")
            else:
                c_hash = file_content_hash(path)
                if c_hash and c_hash in seen_hashes:
                    ckpt_files[real_p] = {
                        "mtime": mtime, "size": size, "sid": sid,
                        "content_hash": c_hash, "status": "duplicate",
                    }
                    skip("duplicate")
                    continue
                if c_hash:
                    seen_hashes.add(c_hash)
                ckpt_files[real_p] = {
                    "mtime": mtime, "size": size, "sid": sid,
                    "content_hash": c_hash, "status": "planned",
                }
                found.append({"id": sid, "path": path,
                              "started": head.get("started") or mtime, "ended": mtime,
                              "content_hash": c_hash})
    found.sort(key=lambda s: (s["started"], s["ended"], s["id"]))
    if cfg.history_max_sessions > 0:
        # A total: sessions already imported count against it.
        imported = sum(1 for v in folded.values() if isinstance(v, dict) and v.get("imported"))
        over = max(0, len(found) - max(0, cfg.history_max_sessions - imported))
    else:
        over = 0
    for dropped in found[:over]:
        real_p = os.path.realpath(dropped["path"])
        if real_p in ckpt_files:
            ckpt_files[real_p]["status"] = "over_limit"
    return {"sessions": found[over:], "skipped": skipped, "over_limit": over}, ckpt


def plan(ctx, now=None, use_checkpoints=True):
    """What an import would fold here, and why the rest is left out; reads, never writes.

    Returns {"sessions": [{"id", "path", "started", "ended"}] oldest first, "skipped": {why: n},
    "over_limit": n}."""
    p, _ckpt = _plan_with_checkpoints(ctx, now=now, use_checkpoints=use_checkpoints)
    return p


def _still_eligible(ctx, item):
    """Why a planned session is no longer to be imported (a resumed plan), or None."""
    sid = ctx.host.safe_session_id(item.get("id")) if isinstance(item, dict) else None
    path = item.get("path") if isinstance(item, dict) else None
    if sid is None or not isinstance(path, str) or not ctx.host.path_matches_id(path, sid):
        return "unsafe_id"
    if reason := source_exclusion(ctx, path, sid, historical=True):
        return reason
    if item.get("content_hash") and file_content_hash(path) != item["content_hash"]:
        return "changed_source"
    if sid in (ctx.store.read("folded.json") or {}):
        return "already_folded"
    if os.path.exists(ctx.store.path("sessions", f"{sid}.json")):
        return "recorded_live"
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return "too_large"
    except OSError:
        return "gone"
    return None


# ---- the loop guard's envelope ---------------------------------------------------------------
def replay_envelope(ctx, transcript_path):
    """Seed the loop guard's envelope from an imported session, as its Stop hooks would have.

    Each prompt-turn is folded call by call into a fresh `TurnGuard` with no envelope and no
    judge, so nothing can redirect or stop it, and the result text and exit code it gets are the
    ones a live hook would have (a failed call's "Exit code N", a successful shell call's 0 where
    `claude_success_code` gives it, else none). A turn feeds the envelope, as a live one does,
    when it stopped normally: not interrupted by the person, and, for the session's last turn,
    answered (a log cut off mid-turn did not stop normally).
    Returns the number of turns recorded."""
    cfg = ctx.config
    if cfg.loopguard == "off":
        return 0
    level, overrides = cfg.loopguard_aggr, cfg.loopguard_thresholds
    thr = loopguard.base_thresholds(level, overrides)
    from .. import trace
    from ..microskills.observe import execution_in_repo

    recorded = 0
    turns = ctx.host.prompt_turns(transcript_path)
    turn = next(turns, None)
    while turn is not None:
        following = next(turns, None)
        guard = loopguard.TurnGuard()
        for name, args, result, ok, cwd in ctx.host.turn_calls(turn):
            result = result or ""
            args = args if isinstance(args, dict) else {}
            records = None
            if trace.is_supported_execution_mcp_tool(name, args):
                records = trace.normalize_execution_call(name, args, result, ok=ok, cwd=cwd or ctx.repo.root)
                records = [rec for rec in records if execution_in_repo(rec, ctx.repo.root)]
            if ok:
                code = claude_success_code(name, args)
            else:
                m = _EXIT_RE.search(result[:400])
                code = int(m.group(1)) if m else None
            guard.fold(name, args, result[:RESULT_CAP], code, envelope=None, thr=thr,
                       judge=None, execution_records=records)
        normal = not ctx.host.turn_interrupted(turn) and (
            following is not None or ctx.host.turn_answered(turn))
        if guard.cum_turns and normal:
            loopguard.record_turn(ctx.store, guard, level=level, overrides=overrides)
            recorded += 1
        turn = following
    return recorded


# ---- the run ---------------------------------------------------------------------------------
def _update(ctx, change, timeout=10.0):
    """Read-modify-write `history.json` under its own lock; returns the new doc, or None when
    the lock was busy. `change(doc)` returns False to write nothing."""
    with ctx.store.locked("history", timeout=timeout) as got:
        if not got:
            return None
        doc = read_state(ctx) or {}
        if change(doc) is False:
            return doc
        ctx.store.write(STATE, doc)
        return doc


def _save(ctx, doc):
    with ctx.store.locked("history", timeout=10.0) as got:
        if not got:
            raise RuntimeError("history lock busy")
        ctx.store.write(STATE, doc)


def _say(log, text):
    if log is not None:
        try:
            log(text)
        except Exception:
            pass


def run(ctx, auto=False, now=None, budget_s=BUDGET_S, log=None, reconcile=False):
    """Import this repository's earlier sessions, holding the fold lock throughout.

    `auto`: started by a session start, which imports only into a store with nothing folded and
    records a skip otherwise; by hand (`te history import`), a refusal changes nothing that is
    recorded but a store never imported into. With `reconcile=True` on an already-folded store,
    creates a backup and rebuilds learning state chronologically from oldest to newest without
    discarding existing sessions or user-forgotten facts."""
    now = time.time() if now is None else now
    if not getattr(ctx.host, "keeps_history", False):
        return {"state": "refused", "reason": f"{ctx.host.name} keeps no session history "
                                              f"the plugin reads"}
    with ctx.store.locked("fold", timeout=fold.FOLD_LOCK_WAIT_S) as got:
        if not got:
            return {"state": "busy", "reason": "another fold holds this repository's lock"}
        recover_reconcile_journal(ctx.store)
        doc = read_state(ctx) or {}
        state = doc.get("state")
        blocking = state in fold.HISTORY_BLOCKING
        # A plan stopped part-way resumes in order: by itself while it blocks live folds, and
        # by hand after `history_import=off` stopped it, if nothing was folded live since.
        resuming = ((blocking or (not auto and state == "stopped"))
                    and isinstance(doc.get("plan"), list))
        if auto and not blocking:
            return {"state": state or "none", "reason": "nothing to resume"}
        if auto and not ctx.config.history_import:
            doc.update(state="stopped", reason="history_import is off", at=time.time())
            _save(ctx, doc)
            return {"state": "stopped", "reason": doc["reason"]}
        if reconcile and not auto and not _nothing_folded(ctx.store):
            try:
                return _reconcile_locked(ctx, now, budget_s, log)
            except Exception:
                _record_error(ctx.root)
                doc = read_state(ctx) or {}
                doc.update(state="stopped", reason="reconciliation failed (see errors.log)",
                           at=time.time())
                _save(ctx, doc)
                return {"state": "error", "reason": doc["reason"]}
        why = _refusal(ctx, resuming)
        if why:
            if state is None or blocking:       # recorded, so that it never runs by itself
                _save(ctx, dict({k: v for k, v in doc.items() if k != "plan"},
                                state="skipped", reason=why, at=time.time()))
            return {"state": "refused" if not auto else "skipped", "reason": why}
        try:
            return _run_locked(ctx, doc, resuming, now, budget_s, log)
        except Exception:
            # Not left `running`: live folds would wait for a run that fails again each time.
            _record_error(ctx.root)
            doc = read_state(ctx) or {}
            doc.update(state="stopped", reason="the import failed (see errors.log)",
                       at=time.time())
            _save(ctx, doc)
            return {"state": "error", "reason": doc["reason"]}


_RECONCILE_FILES = ("folded.json", "ledger.jsonl", "injection.json", "untool.json",
                    "envelope.json", "history.json", CHECKPOINTS)
RECONCILE_JOURNAL = ".reconcile-journal.json"
BACKUP_MANIFEST = "backup_manifest.json"
SNAPSHOT_MANIFEST = "SNAPSHOT_MANIFEST.json"
_EXCLUDED_PRIOR_REASONS = frozenset({
    "excluded_session_id", "excluded_content_hash", "excluded_path",
    "experimental_session", "excluded_repo", "compressed",
})


def _cleanup_reconcile_remnants(store):
    cleaned = False
    base_dir = store.path()
    try:
        names = os.listdir(base_dir)
    except OSError:
        return False
    for name in names:
        p = os.path.join(base_dir, name)
        if name.startswith((".mechanisms-old-", ".mechanisms-new-", ".mechanisms-recover-stale-")):
            shutil.rmtree(p, ignore_errors=True)
            cleaned = True
        elif name.endswith((".reconcile.tmp", ".recover.tmp")):
            try:
                os.remove(p)
                cleaned = True
            except OSError:
                pass
    return cleaned


def recover_reconcile_journal(store):
    """Restore repository state from backup if a previous reconciliation failed mid-publication."""
    jpath = store.path(RECONCILE_JOURNAL)
    if not os.path.exists(jpath):
        return _cleanup_reconcile_remnants(store)
    jdoc = store.read(RECONCILE_JOURNAL) or {}
    backup_dir = jdoc.get("backup_dir") if isinstance(jdoc, dict) else None
    if isinstance(backup_dir, str) and os.path.isdir(backup_dir):
        for name in _RECONCILE_FILES:
            bfile = os.path.join(backup_dir, name)
            dst = store.path(name)
            if os.path.isfile(bfile):
                tmp = f"{dst}.{os.getpid()}.recover.tmp"
                shutil.copy2(bfile, tmp)
                os.replace(tmp, dst)
            elif name != "history.json" and os.path.isfile(dst):
                try:
                    os.remove(dst)
                except OSError:
                    pass
        bmech = os.path.join(backup_dir, "mechanisms")
        dst_mech = store.path("mechanisms")
        if os.path.isdir(bmech):
            stale_mech = store.path(f".mechanisms-recover-stale-{os.getpid()}")
            if os.path.exists(stale_mech):
                shutil.rmtree(stale_mech, ignore_errors=True)
            if os.path.isdir(dst_mech):
                os.replace(dst_mech, stale_mech)
            shutil.copytree(bmech, dst_mech)
            shutil.rmtree(stale_mech, ignore_errors=True)
    try:
        os.remove(jpath)
    except OSError:
        pass
    _cleanup_reconcile_remnants(store)
    return True


def _read_curation_seq(ctx):
    """Read `curation_seq` from `envfacts_state` without mutating or creating directories."""
    ef_path = _envfacts_state_path_readonly(ctx)
    if not ef_path:
        return 0
    try:
        with open(ef_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        return int(doc.get("curation_seq") or 0)
    except (OSError, ValueError, TypeError):
        return 0


def _shared_facts_digest(ctx):
    if ctx is None:
        return ""
    sstore = shared.shared_store_for(ctx)
    if sstore is None:
        return ""
    sfp = sstore.path("shared_facts.json")
    return file_content_hash(sfp) if os.path.isfile(sfp) else ""


def _backup_store(store, ctx=None):
    stamp = time.strftime("%Y%m%dT%H%M%S")
    bdir = store.path("backups", f"pre-reconcile-{stamp}-{os.getpid()}")
    suffix = 1
    while os.path.exists(bdir):
        suffix += 1
        bdir = store.path("backups", f"pre-reconcile-{stamp}-{os.getpid()}-{suffix}")
    os.makedirs(bdir, mode=0o700, exist_ok=True)
    for name in _RECONCILE_FILES:
        src = store.path(name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(bdir, name))
    mech = store.path("mechanisms")
    if os.path.isdir(mech):
        shutil.copytree(mech, os.path.join(bdir, "mechanisms"))
    folded_doc = store.read("folded.json") or {}
    manifest = {
        "version": 1,
        "created_at": time.time(),
        "pre_folded_ids": sorted(folded_doc.keys()) if isinstance(folded_doc, dict) else [],
        "pre_curation_seq": _read_curation_seq(ctx) if ctx is not None else 0,
        "pre_shared_digest": _shared_facts_digest(ctx),
        "shared_knowledge_dir": (ctx.config.shared_knowledge_dir if ctx is not None else ""),
        "reconcile_completed": False,
        "shared_touched": False,
    }
    mpath = os.path.join(bdir, BACKUP_MANIFEST)
    tmp = f"{mpath}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    os.replace(tmp, mpath)
    return bdir


def _update_backup_manifest(backup_dir, updates):
    if not backup_dir or not os.path.isdir(backup_dir):
        return
    mpath = os.path.join(backup_dir, BACKUP_MANIFEST)
    doc = {}
    if os.path.isfile(mpath):
        try:
            with open(mpath, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                doc = loaded
        except (OSError, ValueError):
            doc = {}
    doc.update(updates)
    tmp = f"{mpath}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
    os.replace(tmp, mpath)


def _collect_forgotten(ctx):
    from tokeneconomizer.microskills import forgotten_facts
    try:
        return list(forgotten_facts(ctx.repo.label, ctx.mech_dir).keys())
    except Exception:
        return []


def _collect_forgotten_records(ctx):
    """Read raw `forgotten` dict from `envfacts_state` without mutating or creating directories."""
    ef_path = _envfacts_state_path_readonly(ctx)
    if not ef_path:
        return {}
    try:
        with open(ef_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        f = doc.get("forgotten")
        return dict(f) if isinstance(f, dict) else {}
    except (OSError, ValueError):
        return {}


def _fact_accounting(ctx):
    """Strictly read-only snapshot of local and shared facts for before/after reporting."""
    local_total = local_active = local_injectable = local_forgotten = 0
    local_by_family = {}
    ef_path = _envfacts_state_path_readonly(ctx)
    if ef_path:
        try:
            with open(ef_path, encoding="utf-8") as fh:
                doc = json.load(fh)
            raw_facts = doc.get("facts") if isinstance(doc.get("facts"), dict) else {}
            raw_forgotten = doc.get("forgotten") if isinstance(doc.get("forgotten"), dict) else {}
            local_forgotten = len(raw_forgotten)
            for key, rec in raw_facts.items():
                try:
                    fact = envfacts.EnvFact.from_dict(rec)
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                local_total += 1
                local_by_family[fact.family] = local_by_family.get(fact.family, 0) + 1
                if fact.state == "ACTIVE":
                    local_active += 1
                if fact.injectable():
                    local_injectable += 1
        except (OSError, ValueError):
            pass

    shared_total = shared_validated = shared_invalidated = shared_rejected = shared_applicable = 0
    sstore = shared.shared_store_for(ctx)
    if sstore is not None:
        sdoc = sstore.read("shared_facts.json")
        if isinstance(sdoc, dict) and isinstance(sdoc.get("facts"), dict):
            branch = paths.repo_branch(ctx.repo.root) if os.path.isdir(ctx.repo.root) else ""
            for entry in sdoc["facts"].values():
                if not isinstance(entry, dict):
                    continue
                shared_total += 1
                st = entry.get("state") or ""
                if st == "VALIDATED":
                    shared_validated += 1
                elif st == "INVALIDATED":
                    shared_invalidated += 1
                elif st == "REJECTED":
                    shared_rejected += 1
                if os.path.isdir(ctx.repo.root) and shared.is_applicable(
                    entry, repo_root=ctx.repo.root, branch=branch, repo_key=ctx.repo.key
                ):
                    shared_applicable += 1
    return {
        "local_total": local_total,
        "local_active": local_active,
        "local_injectable": local_injectable,
        "local_forgotten": local_forgotten,
        "local_by_family": dict(sorted(local_by_family.items())),
        "shared_total": shared_total,
        "shared_validated": shared_validated,
        "shared_invalidated": shared_invalidated,
        "shared_rejected": shared_rejected,
        "shared_applicable": shared_applicable,
    }


RECONCILE_STAGING_DIR = ".reconcile-staging"
RECONCILE_PLAN_FILE = "reconcile_plan.json"
RECONCILE_PROGRESS_FILE = "reconcile_progress.jsonl"
PENDING_SHARED_FILE = "pending_shared_publish.json"


def _staging_has_reconcile(store):
    """True when authoritative staging reconciliation artifacts exist under `.reconcile-staging/`."""
    sdir = store.path(RECONCILE_STAGING_DIR)
    return (
        os.path.isfile(os.path.join(sdir, RECONCILE_PLAN_FILE))
        or os.path.isfile(os.path.join(sdir, "reconcile_state.json"))
    )


def _compact_task_digest(inj_doc):
    """Extract only the compact per-session task fields needed by `shared.publish_from_local`."""
    inj_facts = (inj_doc or {}).get("facts") or {}
    raw_task = inj_facts.get("_task") or {}
    return {
        k: raw_task[k] for k in (
            "verdicts", "verified_repair_forms", "observation_root", "repair_witnesses",
            "edited_paths", "obs_count",
        ) if k in raw_task
    }


def _append_reconcile_progress(progress_path, entry):
    """Append one completed-session record to the staging progress journal (O(1), fsynced)."""
    with open(progress_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _load_reconcile_progress(staging_dir, plan_fp, replay):
    """Reconstruct staging reconciliation state from `reconcile_plan.json` +
    `reconcile_progress.jsonl`, reconciling exact mid-session SIGKILL boundaries.

    Returns a state dict if staging is consistent or cleanly recoverable, else `None`
    (signaling the caller to discard dirty staging and restart from the untouched live store).
    """
    from .store import Store

    plan_path = os.path.join(staging_dir, RECONCILE_PLAN_FILE)
    progress_path = os.path.join(staging_dir, RECONCILE_PROGRESS_FILE)
    if not os.path.isfile(plan_path):
        return None
    try:
        with open(plan_path, encoding="utf-8") as fh:
            plan_doc = json.load(fh)
    except (OSError, ValueError):
        return None
    if (not isinstance(plan_doc, dict) or plan_doc.get("plan_fp") != plan_fp
            or not isinstance(plan_doc.get("backup_dir"), str)
            or not os.path.isdir(plan_doc["backup_dir"])):
        return None

    entries = []
    valid_bytes = 0
    if os.path.isfile(progress_path):
        try:
            with open(progress_path, "rb") as fh:
                for raw in fh:
                    if not raw.endswith(b"\n"):
                        break  # Truncated trailing write from SIGKILL; discard partial line.
                    rec = json.loads(raw.decode("utf-8"))
                    if not isinstance(rec, dict) or rec.get("idx") != len(entries):
                        return None
                    entries.append(rec)
                    valid_bytes += len(raw)
        except (OSError, ValueError, UnicodeError):
            return None
        # Truncate any partial trailing bytes so subsequent appends start on a clean line.
        try:
            if os.path.getsize(progress_path) > valid_bytes:
                with open(progress_path, "r+b") as fh:
                    fh.truncate(valid_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
        except OSError:
            pass

    next_idx = len(entries)
    imported_n = 0
    replayed_live = 0
    bytes_read = 0
    pending_shared = []
    succeeded_new_ids = set()
    failed_prior = []
    failed_new = []
    for e in entries:
        idx_e = e["idx"]
        if idx_e >= len(replay):
            return None
        item = replay[idx_e]
        bytes_read += int(e.get("bytes") or 0)
        if e.get("ok"):
            if e.get("queued_shared"):
                pending_shared.append([item, e.get("task") or {}])
            if e.get("is_new"):
                succeeded_new_ids.add(item["id"])
            if item.get("imported"):
                imported_n += 1
            else:
                replayed_live += 1
        else:
            if item.get("prior_rec") is not None:
                if item["id"] not in failed_prior:
                    failed_prior.append(item["id"])
            else:
                if item["id"] not in failed_new:
                    failed_new.append(item["id"])

    # Cross-check staging `folded.json` and `injection.json` against journal position.
    s_store = Store(staging_dir)
    s_folded = s_store.read("folded.json") or {}
    s_inj = s_store.read("injection.json") or {}
    recorded_ids = {replay[k]["id"] for k in range(next_idx)}
    extra_ids = set(s_folded.keys()) - recorded_ids
    if not extra_ids:
        # If crash happened AFTER `injection.json` wrote for `replay[next_idx]` but BEFORE
        # `folded.json` wrote, staging mechanisms are already mutated for `next_idx` while
        # `folded.json` is not. Restart cleanly from untouched live store to prevent double-fold.
        if next_idx < len(replay) and s_inj.get("last_session_id") == replay[next_idx]["id"]:
            return None
    elif (next_idx < len(replay) and extra_ids == {replay[next_idx]["id"]}
          and s_inj.get("last_session_id") == replay[next_idx]["id"]):
        # Exact boundary recovery: SIGKILL happened AFTER `fold_locked` persisted `folded.json`
        # and `injection.json` for `replay[next_idx]`, BEFORE `_append_reconcile_progress`.
        item = replay[next_idx]
        compact_task = _compact_task_digest(s_inj)
        try:
            fsize = os.path.getsize(item["path"])
        except OSError:
            fsize = 0
        upgrade_replay = bool(plan_doc.get("upgrade_replay"))
        is_new = item.get("prior_rec") is None
        queued_shared = is_new or upgrade_replay
        rec_entry = {
            "idx": next_idx, "id": item["id"], "ok": True, "bytes": fsize,
            "is_new": is_new, "queued_shared": queued_shared,
            "task": compact_task if queued_shared else {},
        }
        _append_reconcile_progress(progress_path, rec_entry)
        bytes_read += fsize
        if queued_shared:
            pending_shared.append([item, compact_task])
        if is_new:
            succeeded_new_ids.add(item["id"])
        if item.get("imported"):
            imported_n += 1
        else:
            replayed_live += 1
        next_idx += 1
    else:
        # Diverged staging state (uncommitted; live store untouched) -> restart staging cleanly.
        return None

    return {
        "backup_dir": plan_doc["backup_dir"],
        "next": next_idx,
        "imported_n": imported_n,
        "replayed_live": replayed_live,
        "bytes_read": bytes_read,
        "pending_shared": pending_shared,
        "succeeded_new_ids": succeeded_new_ids,
        "failed_prior": failed_prior,
        "failed_new": failed_new,
    }


def _merge_pending_shared(existing, additions):
    merged = []
    seen = set()
    for seq in (existing or (), additions or ()):
        if not isinstance(seq, list):
            continue
        for pair in seq:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not isinstance(pair[0], dict):
                continue
            item = pair[0]
            key = (item.get("logical_session_id") or item.get("id") or "",
                   item.get("content_hash") or "")
            if key in seen:
                continue
            seen.add(key)
            merged.append([dict(item), pair[1] if isinstance(pair[1], dict) else {}])
    return merged


def _bank_obligation_count(ctx):
    """Shared publications this store's bank still owes (read-only)."""
    path = os.path.join(ctx.mech_dir, envfacts.STATE_SUBDIR, repo_filename(ctx.repo.label) + ".json")
    try:
        with open(path, encoding="utf-8") as fh:
            obl = json.load(fh).get("shared_obligations")
    except (OSError, ValueError, AttributeError):
        return 0
    return len(obl) if isinstance(obl, dict) else 0


def _settle_bank_obligations(ctx):
    """`fold.settle_shared_obligations` for this store's bank, under the "mechanisms" lock."""
    if ctx.config.microskills == "off":
        return {"complete": True, "acknowledged": 0, "remaining": 0, "reason": None}
    from tokeneconomizer.microskills import envfacts
    if not os.path.isfile(os.path.join(ctx.mech_dir, envfacts.STATE_SUBDIR,
                                       repo_filename(ctx.repo.label) + ".json")):
        return {"complete": True, "acknowledged": 0, "remaining": 0, "reason": None}
    with ctx.store.locked("mechanisms", timeout=10.0) as got:
        if not got:
            return {"complete": False, "acknowledged": 0, "remaining": None,
                    "reason": "mechanisms_lock_busy"}
        dist = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir)
        return fold.settle_shared_obligations(ctx, dist)


def _drain_pending_shared(ctx):
    """Idempotently drain `pending_shared_publish.json` into `shared_facts.json` and remove
    the queue file ONLY after every queued session has been durably committed. Settles the
    bank's own publication obligations (`fold.settle_shared_obligations`) first."""
    settled = _settle_bank_obligations(ctx)
    res = _drain_queue(ctx)
    if settled["complete"]:
        return res
    return dict(res, complete=False, drained=res["drained"] + settled["acknowledged"],
                remaining=res["remaining"] + int(settled["remaining"] or 1),
                reason=res.get("reason") or settled["reason"] or "shared_publication_pending")


def _drain_queue(ctx):
    pending = ctx.store.read(PENDING_SHARED_FILE)
    if not isinstance(pending, list) or not pending:
        return {"complete": True, "drained": 0, "remaining": 0, "reason": None}
    if not ctx.config.shared_knowledge_dir:
        try:
            os.remove(ctx.store.path(PENDING_SHARED_FILE))
        except OSError:
            pass
        return {"complete": True, "drained": 0, "remaining": 0, "reason": None}
    remaining = []
    drained = 0
    first_reason = None
    idx_p = 0
    try:
        from tokeneconomizer.microskills import envfacts
        dist = envfacts.EnvFactsDistiller.load(ctx.repo.label, ctx.mech_dir)
        for idx_p, pair in enumerate(pending):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            item, task_digest = pair
            if not isinstance(item, dict) or not item.get("path") or not item.get("id"):
                continue
            if source_exclusion(ctx, item["path"], item["id"], historical=True):
                continue
            logical_sid = (item.get("logical_session_id")
                           or fold.native_session_id(ctx.host, item["path"], item["id"]))
            if logical_sid and logical_sid != item["id"]:
                if source_exclusion(ctx, item["path"], logical_sid, historical=True):
                    continue
            if item.get("content_hash"):
                if not os.path.isfile(item["path"]) or file_content_hash(item["path"]) != item["content_hash"]:
                    continue
            src_type = item.get("source_type") or "historical"
            ev_at = item.get("event_at") or item.get("ended") or item.get("started")
            item_state = dict(item)
            pub_ok = True
            if hasattr(dist, "facts") and not item_state.get("_published"):
                dist.last_digest = task_digest if isinstance(task_digest, dict) else {}
                pub_res = shared.publish_from_local(
                    ctx, dist, item_state["id"], source_type=src_type,
                    logical_session_id=logical_sid,
                    content_hash=item_state.get("content_hash") or "",
                    event_at=ev_at,
                )
                if not (isinstance(pub_res, dict) and pub_res.get("committed")):
                    pub_ok = False
                    first_reason = first_reason or (
                        (pub_res.get("reason") if isinstance(pub_res, dict) else None)
                        or "shared_lock_busy"
                    )
                else:
                    item_state["_published"] = True
            eval_ok = True
            if pub_ok and not item_state.get("_evaluated"):
                tr_dir = tempfile.mkdtemp(prefix="te-reconcile-tr-")
                try:
                    tr_p = ctx.host.mechanism_trace(item_state["path"], tr_dir)
                    if tr_p:
                        ev_res = shared.evaluate_session_against_shared(
                            ctx, tr_p, item_state["id"], source_type=src_type,
                            logical_session_id=logical_sid,
                            content_hash=item_state.get("content_hash") or "",
                            event_at=ev_at,
                        )
                        if not (isinstance(ev_res, dict) and ev_res.get("committed")):
                            eval_ok = False
                            first_reason = first_reason or (
                                (ev_res.get("reason") if isinstance(ev_res, dict) else None)
                                or "shared_lock_busy"
                            )
                        else:
                            item_state["_evaluated"] = True
                finally:
                    shutil.rmtree(tr_dir, ignore_errors=True)
            if pub_ok and eval_ok:
                drained += 1
            else:
                remaining.append([item_state, task_digest])
        if remaining:
            ctx.store.write(PENDING_SHARED_FILE, remaining)
            return {
                "complete": False,
                "drained": drained,
                "remaining": len(remaining),
                "reason": first_reason or "shared_publication_pending",
            }
        try:
            os.remove(ctx.store.path(PENDING_SHARED_FILE))
        except OSError:
            pass
        return {"complete": True, "drained": drained, "remaining": 0, "reason": None}
    except Exception:
        _record_error(ctx.root)
        # Keep every unacknowledged item: those already left, the one that failed (as it was,
        # with any step it had completed recorded) and the untouched tail.
        keep = _merge_pending_shared(remaining, list(pending[idx_p:]))
        try:
            ctx.store.write(PENDING_SHARED_FILE, keep)
        except OSError:
            pass
        return {
            "complete": False,
            "drained": drained,
            "remaining": len(keep),
            "reason": first_reason or "shared_drain_exception",
        }


def _classify_outcome(res):
    """Map a per-store reconciliation result to its authoritative non-overlapping outcome."""
    if res.get("dry_run") or res.get("state") == "dry_run":
        return "dry_run"
    state = res.get("state")
    reason = res.get("reason") or ""
    if state in ("busy", "error") or reason == "upgrade_replay_failed":
        return "failed"
    if (reason in ("shared_publication_pending", "shared_lock_busy",
                   "shared_revalidation_pending", "shared_drain_exception")
            or int(res.get("pending_shared_count") or 0) > 0
            or res.get("shared_complete") is False):
        return "pending_shared"
    if reason in ("upgrade_transcripts_unavailable", "no_replayable_transcripts",
                  "replay_source_modified", "repo_root_missing"):
        return "missing_source"
    if state == "skipped":
        return "skipped"
    if state == "partial":
        return "partial"
    if state == "done":
        return "reconciled" if res.get("reconciled") else "up_to_date"
    return "failed"


def _reconcile_locked(ctx, now, budget_s, log, *, force_upgrade=False,
                      allow_missing_transcripts=False, include_new_history=True):
    """Rebuild repository learning state chronologically under the fold lock."""
    from dataclasses import replace
    from .context import LiveContext
    from .store import Store

    t0 = _clock()
    recover_reconcile_journal(ctx.store)
    initial_drain = _drain_pending_shared(ctx)
    start_policy_key = _provenance_policy_key(ctx.config, provenance.exclusions(ctx.root),
                                              ctx.repo.remote)
    if include_new_history and getattr(ctx.host, "keeps_history", False):
        p, ckpt = _plan_with_checkpoints(ctx, now, use_checkpoints=True)
        new_items = p["sessions"]
    else:
        ckpt = _load_checkpoints(ctx.store)
        p = {"sessions": [], "skipped": {}, "over_limit": 0}
        new_items = []
    upgrade_replay = _needs_extraction_upgrade(ctx) or (
        force_upgrade and (_needs_reconcile_upgrade(ctx) or not _nothing_folded(ctx.store))
    )
    has_staging = _staging_has_reconcile(ctx.store)
    if not new_items and not upgrade_replay and not has_staging:
        _save_checkpoints(ctx.store, ckpt)
        if not initial_drain["complete"]:
            return {
                "state": "partial", "outcome": "pending_shared",
                "imported": 0, "replayed_live": 0,
                "preserved_without_transcript": 0, "missing_transcripts": [],
                "skipped": p["skipped"], "over_limit": p["over_limit"], "left": 0,
                "reason": initial_drain["reason"] or "shared_publication_pending",
                "pending_shared_count": initial_drain["remaining"],
                "shared_complete": False,
                "reconciled": False, "backup_dir": None,
            }
        return {"state": "done", "outcome": "up_to_date", "imported": 0, "replayed_live": 0,
                "preserved_without_transcript": 0, "missing_transcripts": [],
                "skipped": p["skipped"], "over_limit": p["over_limit"], "left": 0,
                "reason": None, "pending_shared_count": 0, "shared_complete": True,
                "reconciled": True, "backup_dir": None}

    forgotten_ids_before = _collect_forgotten(ctx)
    forgotten_before = _collect_forgotten_records(ctx)
    curation_seq_before = _read_curation_seq(ctx)
    prior_folded = ctx.store.read("folded.json") or {}
    prior_all_ledger = [r for r in ctx.store.read_lines("ledger.jsonl") if isinstance(r, dict)]
    prior_ledger = {r.get("session_id"): r for r in prior_all_ledger
                    if r.get("kind") == "session" and r.get("session_id")}
    prior_non_session = [r for r in prior_all_ledger if r.get("kind") != "session"]
    excl_rules = provenance.exclusions(ctx.root)

    # Build chronological replay list combining existing folded sessions and newly planned ones.
    replay = []
    missing_records = {}
    modified_records = {}
    excluded_prior = {}
    seen = set()
    for sid, entry in prior_folded.items():
        if not isinstance(entry, dict):
            continue
        seen.add(sid)
        tp = entry.get("transcript")
        rec = prior_ledger.get(sid) or {}
        sess = ctx.store.read(os.path.join("sessions", f"{sid}.json")) or {}
        started = rec.get("started") or sess.get("started") or entry.get("at") or 0
        ended = rec.get("ended") or sess.get("ended") or entry.get("at") or started
        if entry.get("excluded"):
            excluded_prior[sid] = (entry, rec, entry.get("excluded_reason") or "excluded")
            continue
        if policy_reason := _entry_policy_exclusion(ctx, sid, entry, excl_rules):
            excluded_prior[sid] = (entry, rec, policy_reason)
            continue
        saved_hash = entry.get("content_hash") or ""
        if tp and os.path.isfile(tp):
            excl = source_exclusion(ctx, tp, sid, historical=True)
            native_id = fold.native_session_id(ctx.host, tp, sid)
            if not excl and native_id and native_id != sid:
                excl = source_exclusion(ctx, tp, native_id, historical=True)
            if excl in _EXCLUDED_PRIOR_REASONS:
                excluded_prior[sid] = (entry, rec, excl)
                continue
            cur_hash = file_content_hash(tp)
            if (saved_hash and cur_hash and cur_hash != saved_hash
                    and not appended_since_fold(entry, tp)):
                # Rewritten, not continued: what was learned from it cannot be rebuilt.
                modified_records[sid] = {
                    "entry": entry, "rec": rec, "transcript": tp,
                    "expected_hash": saved_hash, "actual_hash": cur_hash,
                }
                continue
            replay.append({
                "id": sid, "path": tp, "started": started, "ended": ended,
                "imported": bool(entry.get("imported") or rec.get("imported")),
                "prior_rec": rec,
                "content_hash": cur_hash or saved_hash,
                "logical_session_id": native_id or entry.get("native_session_id") or sid,
            })
        else:
            missing_records[sid] = (entry, rec)
    missing_list = [
        {"session_id": sid, "transcript": (entry.get("transcript") or "")}
        for sid, (entry, _rec) in sorted(missing_records.items())
    ]
    modified_list = [
        {
            "session_id": sid, "transcript": m["transcript"],
            "expected_hash": m["expected_hash"], "actual_hash": m["actual_hash"],
        }
        for sid, m in sorted(modified_records.items())
    ]
    if modified_records and not allow_missing_transcripts:
        return {"state": "partial", "outcome": "missing_source",
                "imported": 0, "replayed_live": 0,
                "preserved_without_transcript": len(missing_records),
                "missing_transcripts": missing_list,
                "modified_transcripts": modified_list,
                "excluded_prior": len(excluded_prior),
                "skipped": p["skipped"], "over_limit": p["over_limit"], "left": len(new_items),
                "reason": "replay_source_modified", "reconciled": False,
                "backup_dir": None}
    if upgrade_replay and missing_records and not allow_missing_transcripts:
        return {"state": "partial", "outcome": "missing_source",
                "imported": 0, "replayed_live": 0,
                "preserved_without_transcript": len(missing_records),
                "missing_transcripts": missing_list,
                "excluded_prior": len(excluded_prior),
                "skipped": p["skipped"], "over_limit": p["over_limit"], "left": len(new_items),
                "reason": "upgrade_transcripts_unavailable", "reconciled": False,
                "backup_dir": None}
    for item in new_items:
        sid = item["id"]
        if sid in seen:
            continue
        seen.add(sid)
        tp = item["path"]
        replay.append({
            "id": sid, "path": tp, "started": item["started"],
            "ended": item["ended"], "imported": True, "prior_rec": None,
            "content_hash": item.get("content_hash") or file_content_hash(tp),
            "logical_session_id": fold.native_session_id(ctx.host, tp, sid),
        })
    if not replay and (missing_records or modified_records) and not excluded_prior:
        # Never overwrite an existing bank with empty state when zero transcripts are replayable.
        return {"state": "partial", "outcome": "missing_source",
                "imported": 0, "replayed_live": 0,
                "preserved_without_transcript": len(missing_records),
                "missing_transcripts": missing_list,
                "modified_transcripts": modified_list,
                "skipped": p["skipped"], "over_limit": p["over_limit"], "left": 0,
                "reason": "no_replayable_transcripts", "reconciled": False,
                "backup_dir": None}
    replay.sort(key=lambda s: (float(s["started"] or 0), float(s["ended"] or 0), s["id"]))

    plan_fp = hashlib.sha256(json.dumps(
        [ckpt.get("provenance_policy"),
         sorted(excluded_prior.keys()),
         [[it["id"], os.path.realpath(it["path"]), it["started"], it["ended"],
           it.get("content_hash")] for it in replay]],
        sort_keys=True,
    ).encode("utf-8")).hexdigest()

    staging_dir = ctx.store.path(RECONCILE_STAGING_DIR)
    plan_path = os.path.join(staging_dir, RECONCILE_PLAN_FILE)
    progress_path = os.path.join(staging_dir, RECONCILE_PROGRESS_FILE)
    resumed_state = _load_reconcile_progress(staging_dir, plan_fp, replay)

    if resumed_state is not None:
        backup_dir = resumed_state["backup_dir"]
        next_idx = int(resumed_state["next"])
        imported_n = int(resumed_state["imported_n"])
        replayed_live = int(resumed_state["replayed_live"])
        bytes_read = int(resumed_state["bytes_read"])
        pending_shared = list(resumed_state["pending_shared"])
        succeeded_new_ids = set(resumed_state["succeeded_new_ids"])
        failed_prior = list(resumed_state["failed_prior"])
        failed_new = list(resumed_state["failed_new"])
    else:
        backup_dir = _backup_store(ctx.store, ctx=ctx)
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
        os.makedirs(staging_dir, mode=0o700, exist_ok=True)
        sess_src = ctx.store.path("sessions")
        if os.path.isdir(sess_src):
            shutil.copytree(sess_src, os.path.join(staging_dir, "sessions"))
        tmp_plan = f"{plan_path}.{os.getpid()}.tmp"
        with open(tmp_plan, "w", encoding="utf-8") as fh:
            json.dump({
                "plan_fp": plan_fp, "backup_dir": backup_dir,
                "total": len(replay), "upgrade_replay": bool(upgrade_replay),
            }, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_plan, plan_path)
        next_idx = 0
        imported_n, replayed_live, bytes_read = 0, 0, 0
        pending_shared = []
        succeeded_new_ids = set()
        failed_prior = []
        failed_new = []

    cleanup_staging = True
    try:
        # Force deterministic envfacts and disable shared writes during staging rebuild.
        rebuild_cfg = replace(
            ctx.config,
            microskills=("envfacts" if ctx.config.microskills != "off" else "off"),
            toolprune=("propose" if ctx.config.toolprune != "off" else "off"),
            shared_knowledge_dir="",
        )
        sctx = LiveContext(host=ctx.host, repo=ctx.repo, root=ctx.root,
                           store=Store(staging_dir), config=rebuild_cfg, env=ctx.env)

        unreplayable_prior = []
        completed_all = True
        new_ids = {it["id"] for it in new_items}
        deadline = _clock() + max(0.0, float(budget_s))
        idx = next_idx
        while idx < len(replay):
            if _clock() >= deadline:
                completed_all = False
                break
            item = replay[idx]
            # Verify source bytes match planned content_hash before replaying.
            if item.get("content_hash"):
                live_hash = file_content_hash(item["path"])
                if not live_hash or live_hash != item["content_hash"]:
                    modified_records[item["id"]] = {
                        "entry": prior_folded.get(item["id"]) or {},
                        "rec": item.get("prior_rec") or {},
                        "transcript": item["path"],
                        "expected_hash": item["content_hash"],
                        "actual_hash": live_hash,
                    }
                    modified_list.append({
                        "session_id": item["id"], "transcript": item["path"],
                        "expected_hash": item["content_hash"], "actual_hash": live_hash,
                    })
                    if not allow_missing_transcripts:
                        return {
                            "state": "partial", "outcome": "missing_source",
                            "imported": 0, "replayed_live": 0,
                            "preserved_without_transcript": len(missing_records),
                            "missing_transcripts": missing_list,
                            "modified_transcripts": modified_list,
                            "skipped": p["skipped"], "over_limit": p["over_limit"],
                            "left": len(replay) - idx,
                            "reason": "replay_source_modified",
                            "reconciled": False, "backup_dir": backup_dir,
                        }
                    idx += 1
                    continue
            try:
                item_bytes = os.path.getsize(item["path"])
            except OSError:
                item_bytes = 0
            bytes_read += item_bytes
            try:
                rec = fold.fold_locked(
                    sctx, item["id"], item["path"], imported=item["imported"],
                    span=(item["started"], item["ended"]),
                )
            except Exception:
                _record_error(ctx.root)
                rec = {"error": "exception"}

            ok_rec = rec is not None and not rec.get("error")
            deduped = bool(isinstance(rec, dict) and rec.get("deduplicated"))
            is_new = item["id"] in new_ids
            queued_shared = ok_rec and not deduped and (is_new or upgrade_replay)
            compact_task = {}
            if ok_rec:
                if queued_shared:
                    if is_new:
                        succeeded_new_ids.add(item["id"])
                    compact_task = _compact_task_digest(sctx.store.read("injection.json"))
                    pending_shared.append([item, compact_task])
                elif is_new:
                    succeeded_new_ids.add(item["id"])
                if not deduped:
                    try:
                        replay_envelope(sctx, item["path"])
                    except Exception:
                        _record_error(ctx.root)
                if item["imported"]:
                    imported_n += 1
                    _say(log, f"read {item['id']}")
                else:
                    replayed_live += 1
            else:
                err_code = rec.get("error") if isinstance(rec, dict) else "unknown"
                if item["prior_rec"] is not None:
                    if err_code in _EXCLUDED_PRIOR_REASONS:
                        excluded_prior[item["id"]] = (
                            prior_folded.get(item["id"]) or {}, item["prior_rec"], err_code
                        )
                    elif (allow_missing_transcripts
                          and err_code in ("unresolved_workspace", "deleted_workspace",
                                           "deleted_checkout", "unattributed", "ambiguous")):
                        unreplayable_prior.append({"session_id": item["id"], "reason": err_code})
                    elif item["id"] not in failed_prior:
                        failed_prior.append(item["id"])
                else:
                    if err_code not in _EXCLUDED_PRIOR_REASONS and item["id"] not in failed_new:
                        failed_new.append(item["id"])
            # Atomic O(1) per-session append to staging progress journal (eliminates both
            # batched desync on SIGKILL and O(N^2) full-state serialization).
            _append_reconcile_progress(progress_path, {
                "idx": idx, "id": item["id"], "ok": ok_rec, "bytes": item_bytes,
                "is_new": is_new, "queued_shared": queued_shared,
                "task": compact_task if queued_shared else {},
            })
            idx += 1

        if not completed_all:
            # Write a summary snapshot alongside the authoritative per-session progress journal
            # for diagnostic visibility and backwards compatibility with staging inspection.
            state_path = os.path.join(staging_dir, "reconcile_state.json")
            tmp_state = f"{state_path}.{os.getpid()}.tmp"
            with open(tmp_state, "w", encoding="utf-8") as fh:
                json.dump({
                    "plan_fp": plan_fp, "backup_dir": backup_dir,
                    "next": idx, "total": len(replay),
                    "imported_n": imported_n, "replayed_live": replayed_live,
                    "bytes_read": bytes_read,
                }, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_state, state_path)
            cleanup_staging = False
            left = len(replay) - idx
            doc = {
                "state": "partial", "reconciled": False, "backup_dir": backup_dir,
                "pid": os.getpid(), "heartbeat": time.time(),
                "imported": 0, "replayed_live": 0,
                "replayed": idx, "total": len(replay), "resumable": True,
                "preserved_without_transcript": len(missing_records),
                "skipped": p["skipped"], "over_limit": p["over_limit"],
                "left": left, "reason": "budget_expired",
                "duration_s": round(_clock() - t0, 3), "noticed": True,
            }
            _save(ctx, doc)
            return {"state": "partial", "outcome": "partial", "imported": 0, "replayed_live": 0,
                    "replayed": idx, "total": len(replay), "resumable": True,
                    "preserved_without_transcript": len(missing_records),
                    "skipped": dict(p["skipped"]), "over_limit": p["over_limit"],
                    "left": left, "reason": "budget_expired",
                    "reconciled": False, "backup_dir": backup_dir}

        if upgrade_replay and failed_prior:
            return {"state": "partial", "outcome": "failed", "imported": 0, "replayed_live": 0,
                    "preserved_without_transcript": 0, "skipped": p["skipped"],
                    "over_limit": p["over_limit"], "left": len(new_items),
                    "failed_sessions": failed_prior, "reason": "upgrade_replay_failed",
                    "reconciled": False}

        if _provenance_policy_key(ctx.config, provenance.exclusions(ctx.root),
                                  ctx.repo.remote) != start_policy_key:
            return {"state": "partial", "outcome": "partial", "imported": 0, "replayed_live": 0,
                    "skipped": p["skipped"], "over_limit": p["over_limit"], "left": len(new_items),
                    "reason": "exclusion_policy_changed", "reconciled": False}

        # Verify source files were not modified between replay and commit.
        if not allow_missing_transcripts:
            post_mod = []
            for item in replay:
                if item.get("content_hash") and file_content_hash(item["path"]) != item["content_hash"]:
                    post_mod.append({
                        "session_id": item["id"], "transcript": item["path"],
                        "expected_hash": item["content_hash"],
                        "actual_hash": file_content_hash(item["path"]),
                    })
            if post_mod:
                return {"state": "partial", "outcome": "missing_source",
                        "imported": 0, "replayed_live": 0,
                        "modified_transcripts": post_mod,
                        "skipped": p["skipped"], "over_limit": p["over_limit"], "left": 0,
                        "reason": "replay_source_modified", "reconciled": False,
                        "backup_dir": backup_dir}

        # Preserve folded sessions whose transcripts are gone, modified (with allow_missing),
        # unreplayable, or excluded (with excluded marker so they never re-ingest),
        # plus all non-session ledger records (e.g. overhead).
        s_folded = sctx.store.read("folded.json") or {}
        preserved_prior = dict(missing_records)
        for sid, m in modified_records.items():
            if isinstance(m.get("entry"), dict) and m["entry"]:
                preserved_prior[sid] = (m["entry"], m.get("rec"))
        for u in unreplayable_prior:
            sid = u["session_id"]
            if sid in prior_folded and isinstance(prior_folded[sid], dict):
                preserved_prior[sid] = (prior_folded[sid], prior_ledger.get(sid))
        for sid in failed_prior:
            if sid in prior_folded and isinstance(prior_folded[sid], dict):
                preserved_prior[sid] = (prior_folded[sid], prior_ledger.get(sid))
        for sid, (entry, rec) in preserved_prior.items():
            s_folded[sid] = entry
            if rec:
                sctx.store.append("ledger.jsonl", rec)
        for sid, (entry, _rec, ex_reason) in excluded_prior.items():
            marked = dict(entry) if isinstance(entry, dict) else {}
            marked["excluded"] = True
            marked["excluded_reason"] = ex_reason
            s_folded[sid] = marked
        for item in replay:
            if item["id"] in s_folded and isinstance(s_folded[item["id"]], dict):
                if item.get("content_hash"):
                    s_folded[item["id"]]["content_hash"] = item["content_hash"]
                if item.get("logical_session_id"):
                    s_folded[item["id"]]["native_session_id"] = item["logical_session_id"]
        if preserved_prior or excluded_prior or any(item.get("content_hash") for item in replay):
            sctx.store.write("folded.json", s_folded)
        for oh_rec in prior_non_session:
            sctx.store.append("ledger.jsonl", oh_rec)

        # Ensure an up-to-date envfacts state file exists even when all prior sessions were excluded.
        s_dist_path = os.path.join(sctx.mech_dir, envfacts.STATE_SUBDIR)
        if sctx.config.microskills != "off" and not os.path.isdir(s_dist_path):
            empty_dist = envfacts.EnvFactsDistiller.load(
                sctx.repo.label, sctx.mech_dir,
                retrieval=sctx.config.microskills_retrieval,
                extraction_version=extraction_version(sctx.config),
            )
            empty_dist.save(sctx.mech_dir)

        # Acquire "mechanisms" lock (strict lock order: "fold" -> "mechanisms") so concurrent
        # `te microskills forget` / `unforget` mutations are merged atomically rather than lost.
        src_mech = sctx.store.path("mechanisms")
        dst_mech = ctx.store.path("mechanisms")
        new_mech = ctx.store.path(f".mechanisms-new-{os.getpid()}")
        old_mech = ctx.store.path(f".mechanisms-old-{os.getpid()}")

        with ctx.store.locked("mechanisms", timeout=10.0) as got_mech:
            if not got_mech:
                return {"state": "busy", "outcome": "failed", "imported": 0, "replayed_live": 0,
                        "skipped": p["skipped"], "over_limit": p["over_limit"], "left": 0,
                        "reason": "mechanisms_lock_busy", "reconciled": False,
                        "backup_dir": backup_dir}

            forgotten_live = _collect_forgotten_records(ctx)
            curation_seq_live = _read_curation_seq(ctx)
            # Shared publications the live bank still owes survive the rebuild.
            try:
                live_obl = envfacts.EnvFactsDistiller.load(
                    ctx.repo.label, ctx.mech_dir).shared_obligations
                if live_obl and ctx.config.shared_knowledge_dir:
                    o_dist = envfacts.EnvFactsDistiller.load(
                        sctx.repo.label, sctx.mech_dir,
                        retrieval=sctx.config.microskills_retrieval,
                        extraction_version=extraction_version(sctx.config))
                    o_dist.shared_obligations = dict(live_obl, **o_dist.shared_obligations)
                    o_dist.save(sctx.mech_dir)
            except (OSError, ValueError):
                _record_error(ctx.root)
            added_forgotten = {k: v for k, v in forgotten_live.items() if k not in forgotten_before}
            removed_forgotten = set(forgotten_before.keys()) - set(forgotten_live.keys())
            merged_forgotten = {
                k: v for k, v in forgotten_before.items() if k not in removed_forgotten
            }
            merged_forgotten.update(added_forgotten)
            for fid in forgotten_ids_before:
                if fid not in removed_forgotten and fid not in merged_forgotten:
                    merged_forgotten[fid] = {"at": time.time()}

            if merged_forgotten or curation_seq_live > 0 or curation_seq_before > 0:
                try:
                    s_dist = envfacts.EnvFactsDistiller.load(
                        sctx.repo.label, sctx.mech_dir,
                        retrieval=sctx.config.microskills_retrieval,
                        extraction_version=extraction_version(sctx.config),
                    )
                    s_dist.forgotten = dict(merged_forgotten)
                    s_dist.drop_forgotten()
                    s_dist.curation_seq = max(int(s_dist.curation_seq), int(curation_seq_live))
                    s_dist.save(sctx.mech_dir)
                    s_inj = sctx.store.read("injection.json")
                    if isinstance(s_inj, dict):
                        s_inj["rendered"] = s_dist.render(repo_root=sctx.repo.root) or ""
                        s_inj["rendered_ids"] = s_dist.injected_ids()
                        sctx.store.write("injection.json", s_inj)
                except Exception:
                    _record_error(ctx.root)

            if os.path.isdir(src_mech):
                if os.path.exists(new_mech):
                    shutil.rmtree(new_mech, ignore_errors=True)
                shutil.copytree(src_mech, new_mech)
                from ..microskills.distiller import STATE_SUBDIR as MANUAL_STATE
                prior_manual = os.path.join(dst_mech, MANUAL_STATE)
                if os.path.isdir(prior_manual):
                    shutil.copytree(prior_manual, os.path.join(new_mech, MANUAL_STATE),
                                    dirs_exist_ok=True)

            ctx.store.write(RECONCILE_JOURNAL, {
                "phase": "publishing", "backup_dir": backup_dir,
                "old_mech": os.path.basename(old_mech), "pid": os.getpid(),
                "at": time.time(),
            })
            for name in ("folded.json", "ledger.jsonl", "injection.json", "untool.json",
                         "envelope.json"):
                src = sctx.store.path(name)
                dst = ctx.store.path(name)
                if os.path.isfile(src):
                    tmp = f"{dst}.{os.getpid()}.reconcile.tmp"
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                elif os.path.isfile(dst):
                    os.remove(dst)
            if os.path.isdir(src_mech):
                if os.path.exists(old_mech):
                    shutil.rmtree(old_mech, ignore_errors=True)
                if os.path.isdir(dst_mech):
                    os.replace(dst_mech, old_mech)
                os.replace(new_mech, dst_mech)
                shutil.rmtree(old_mech, ignore_errors=True)
            if ctx.config.shared_knowledge_dir and pending_shared:
                # Merge with any previously queued items and persist BEFORE clearing RECONCILE_JOURNAL.
                existing_pending = ctx.store.read(PENDING_SHARED_FILE)
                merged_pending = _merge_pending_shared(existing_pending, pending_shared)
                ctx.store.write(PENDING_SHARED_FILE, merged_pending)
            try:
                os.remove(ctx.store.path(RECONCILE_JOURNAL))
            except OSError:
                pass

        # Update checkpoints ONLY for newly imported items that succeeded; failed ones stay retryable.
        failed_new_set = set(failed_new)
        for item in new_items:
            real_p = os.path.realpath(item["path"])
            if real_p not in ckpt.get("files", {}):
                continue
            if item["id"] in succeeded_new_ids:
                ckpt["files"][real_p]["status"] = "already_folded"
            elif item["id"] in failed_new_set:
                ckpt["files"][real_p]["status"] = "failed"
                p["skipped"]["error"] = p["skipped"].get("error", 0) + 1
        _save_checkpoints(ctx.store, ckpt)

        # Drain durable shared publication queue idempotently and revalidate stored shared facts.
        pre_shared_digest = _shared_facts_digest(ctx)
        drain_res = _drain_pending_shared(ctx)
        reval_res = {"committed": True, "invalidated": 0, "pruned_excluded_events": 0}
        if ctx.config.shared_knowledge_dir:
            try:
                reval_res = shared.revalidate_stored_facts(ctx) or reval_res
            except Exception:
                _record_error(ctx.root)
                reval_res = {"committed": False, "reason": "shared_revalidation_exception"}
        post_shared_digest = _shared_facts_digest(ctx)
        shared_touched = bool(
            ctx.config.shared_knowledge_dir and (
                drain_res.get("drained", 0) > 0
                or reval_res.get("invalidated", 0) > 0
                or reval_res.get("pruned_excluded_events", 0) > 0
                or (pre_shared_digest != post_shared_digest)
            )
        )
        post_folded = ctx.store.read("folded.json") or {}
        _update_backup_manifest(backup_dir, {
            "reconcile_completed": True,
            "completed_at": time.time(),
            "post_folded_ids": sorted(post_folded.keys()) if isinstance(post_folded, dict) else [],
            "post_curation_seq": _read_curation_seq(ctx),
            "post_shared_digest": post_shared_digest,
            "shared_touched": shared_touched,
        })

        shared_complete = bool(drain_res["complete"] and reval_res.get("committed", True))
        if not shared_complete:
            pending_reason = (
                drain_res.get("reason")
                or reval_res.get("reason")
                or "shared_publication_pending"
            )
            doc = {
                "state": "partial", "reconciled": False, "backup_dir": backup_dir,
                "imported": imported_n, "replayed_live": replayed_live,
                "preserved_without_transcript": len(missing_records),
                "excluded_prior": len(excluded_prior),
                "pending_shared_count": int(drain_res.get("remaining") or 0),
                "shared_complete": False,
                "skipped": p["skipped"], "over_limit": p["over_limit"],
                "left": int(drain_res.get("remaining") or 0),
                "reason": pending_reason,
                "bytes_read": bytes_read, "duration_s": round(_clock() - t0, 3),
                "finished": time.time(), "noticed": True,
            }
            _save(ctx, doc)
            return {
                "state": "partial", "outcome": "pending_shared",
                "imported": imported_n, "replayed_live": replayed_live,
                "preserved_without_transcript": len(missing_records),
                "missing_transcripts": missing_list,
                "preserved_modified": modified_list,
                "excluded_prior": len(excluded_prior),
                "pending_shared_count": int(drain_res.get("remaining") or 0),
                "shared_complete": False,
                "skipped": dict(p["skipped"]), "over_limit": p["over_limit"],
                "left": int(drain_res.get("remaining") or 0),
                "reason": pending_reason,
                "reconciled": False, "backup_dir": backup_dir,
            }

        if failed_prior or failed_new:
            failed_all = failed_prior + failed_new
            doc = {
                "state": "partial", "reconciled": False, "backup_dir": backup_dir,
                "imported": imported_n, "replayed_live": replayed_live,
                "preserved_without_transcript": len(missing_records),
                "excluded_prior": len(excluded_prior),
                "failed": len(failed_all), "failed_sessions": failed_all,
                "skipped": p["skipped"], "over_limit": p["over_limit"],
                "left": len(failed_new), "reason": "replay_failed",
                "bytes_read": bytes_read, "duration_s": round(_clock() - t0, 3),
                "finished": time.time(), "noticed": True,
            }
            _save(ctx, doc)
            return {"state": "partial", "outcome": "partial",
                    "imported": imported_n, "replayed_live": replayed_live,
                    "preserved_without_transcript": len(missing_records),
                    "excluded_prior": len(excluded_prior),
                    "failed": len(failed_all), "failed_sessions": failed_all,
                    "skipped": dict(p["skipped"]), "over_limit": p["over_limit"],
                    "left": len(failed_new), "reason": "replay_failed",
                    "pending_shared_count": 0, "shared_complete": True,
                    "reconciled": False, "backup_dir": backup_dir}

        doc = {
            "state": "done", "reconciled": True, "backup_dir": backup_dir,
            "imported": imported_n, "replayed_live": replayed_live,
            "preserved_without_transcript": len(missing_records),
            "excluded_prior": len(excluded_prior),
            "pending_shared_count": 0, "shared_complete": True,
            "skipped": p["skipped"], "over_limit": p["over_limit"],
            "bytes_read": bytes_read, "duration_s": round(_clock() - t0, 3),
            "finished": time.time(), "noticed": True,
        }
        _save(ctx, doc)
        return {"state": "done", "outcome": "reconciled",
                "imported": imported_n, "replayed_live": replayed_live,
                "preserved_without_transcript": len(missing_records),
                "missing_transcripts": missing_list,
                "preserved_modified": modified_list,
                "preserved_unreplayable": unreplayable_prior,
                "excluded_prior": len(excluded_prior),
                "pending_shared_count": 0, "shared_complete": True,
                "skipped": dict(p["skipped"]), "over_limit": p["over_limit"],
                "left": 0, "reason": None, "reconciled": True, "backup_dir": backup_dir}
    finally:
        if cleanup_staging:
            shutil.rmtree(staging_dir, ignore_errors=True)


def catchup(ctx, now=None, budget_s=BUDGET_S, log=None):
    """Incrementally ingest only new/changed sessions since the last checkpoint."""
    now = time.time() if now is None else now
    if not getattr(ctx.host, "keeps_history", False):
        return {"state": "refused", "mode": "catchup",
                "reason": f"{ctx.host.name} keeps no session history the plugin reads"}
    deadline = _clock() + max(0.0, float(budget_s))
    with ctx.store.locked("fold", timeout=min(fold.FOLD_LOCK_WAIT_S, max(0.0, budget_s))) as got:
        if not got:
            return {"state": "busy", "mode": "catchup",
                    "reason": "another fold holds this repository's lock"}
        recover_reconcile_journal(ctx.store)
        _drain_pending_shared(ctx)
        p, ckpt = _plan_with_checkpoints(ctx, now, use_checkpoints=True, deadline=deadline)
        if p.get("incomplete"):
            _save_checkpoints(ctx.store, ckpt)
            return {"state": "partial", "mode": "catchup", "imported": 0,
                    "skipped": p["skipped"], "over_limit": 0, "left": 0,
                    "reason": "planning_budget_expired"}
        items = p["sessions"]
        if _needs_extraction_upgrade(ctx) or _staging_has_reconcile(ctx.store):
            return dict(_reconcile_locked(ctx, now, max(0.0, deadline - _clock()), log),
                        mode="catchup")
        if not items:
            _save_checkpoints(ctx.store, ckpt)
            return {"state": "done", "mode": "catchup", "imported": 0,
                    "skipped": dict(p["skipped"]), "over_limit": p["over_limit"],
                    "left": 0, "reason": None}
        sess_recs = _session_records(ctx.store)
        latest_ts = 0.0
        for r in sess_recs:
            ts = float(r.get("ended") or r.get("started") or r.get("folded_at") or r.get("at") or 0)
            latest_ts = max(latest_ts, ts)
        if not sess_recs:
            for entry in (ctx.store.read("folded.json") or {}).values():
                if isinstance(entry, dict):
                    latest_ts = max(latest_ts, float(entry.get("at") or 0))
        if not _nothing_folded(ctx.store) and any(
            float(it.get("started") or 0) < latest_ts for it in items
        ):
            res = _reconcile_locked(ctx, now, max(0.0, deadline - _clock()), log)
            res["mode"] = "reconcile"
            return res

        imported_n = 0
        skipped = dict(p["skipped"])
        i = 0
        while i < len(items):
            if _clock() >= deadline:
                break
            item = items[i]
            if item.get("content_hash") and file_content_hash(item["path"]) != item["content_hash"]:
                skip_reason = "source_changed"
                skipped[skip_reason] = skipped.get(skip_reason, 0) + 1
                ckpt["files"].pop(os.path.realpath(item["path"]), None)
                i += 1
                continue
            rec = fold.fold_locked(ctx, item["id"], item["path"], imported=True,
                                   span=(item.get("started"), item.get("ended")))
            real_p = os.path.realpath(item["path"])
            if rec is not None and not rec.get("error"):
                imported_n += 1
                if item.get("content_hash"):
                    fdoc = ctx.store.read("folded.json") or {}
                    if item["id"] in fdoc and isinstance(fdoc[item["id"]], dict):
                        fdoc[item["id"]]["content_hash"] = item["content_hash"]
                        ctx.store.write("folded.json", fdoc)
                if real_p in ckpt.get("files", {}):
                    ckpt["files"][real_p]["status"] = "already_folded"
                try:
                    replay_envelope(ctx, item["path"])
                except Exception:
                    _record_error(ctx.root)
                _say(log, f"read {item['id']}")
            elif rec is not None:
                skipped["unreadable"] = skipped.get("unreadable", 0) + 1
            i += 1
        _save_checkpoints(ctx.store, ckpt)
        state = "partial" if i < len(items) else "done"
        _update(ctx, lambda d: d.update(last_catchup_at=now) if d else False, timeout=HISTORY_LOCK_S)
        return {"state": state, "mode": "catchup", "imported": imported_n,
                "skipped": skipped, "over_limit": p["over_limit"],
                "left": len(items) - i, "reason": None}


def _run_locked(ctx, doc, resuming, now, budget_s, log):
    """`run` once it may go on, under the fold lock: plan (or take up the saved plan), fold
    each session in order, save the place after each, then fold the sessions left pending."""
    if not resuming:
        # Live folds wait from now on, while the plan is made, not only once it is.
        _save(ctx, {k: v for k, v in dict(doc, state="running",
                                          heartbeat=time.time()).items() if k != "plan"})
        p = plan(ctx, now)
        doc = {"state": "running", "plan": p["sessions"], "next": 0, "imported": 0,
               "skipped": p["skipped"], "over_limit": p["over_limit"],
               "planned": len(p["sessions"]), "started": time.time(), "noticed": False}
        _say(log, f"{len(p['sessions'])} earlier session(s) of {ctx.repo.label} to read")
    doc.update(state="running", pid=os.getpid(), heartbeat=time.time())
    doc["runs"] = int(_num(doc.get("runs"))) + 1
    _save(ctx, doc)
    skipped = doc["skipped"] = dict(doc["skipped"] if isinstance(doc.get("skipped"), dict)
                                    else {})
    items = doc["plan"]
    deadline = _clock() + max(0.0, float(budget_s))
    i = int(_num(doc.get("next")))
    while i < len(items):
        if _clock() >= deadline:
            break
        _import_one(ctx, doc, items[i], skipped, log)
        i += 1
        doc.pop("attempt", None)
        doc.update(next=i, heartbeat=time.time())
        _save(ctx, doc)
    if i < len(items):
        doc["state"] = "partial"            # the next session start resumes the plan
    else:
        doc.update(state="done", finished=time.time())
        doc.pop("plan", None)
    _save(ctx, doc)
    if doc["state"] == "done":
        # The sessions that ended while the import ran, in the order they ran.
        for sid in fold.pending_sessions(ctx):
            try:
                fold.fold_locked(ctx, sid, pending=True)
            except Exception:
                _record_error(ctx.root)
    return {"state": doc["state"], "imported": doc.get("imported", 0),
            "skipped": dict(skipped), "over_limit": doc.get("over_limit", 0),
            "left": len(items) - i, "reason": None}


def _import_one(ctx, doc, item, skipped, log):
    """Fold one planned session, under the fold lock. `doc["attempt"]`, saved before the fold
    and dropped with the place saved after it, tells a restarted run what the last one was
    doing when its process died: a session it died on `MAX_ATTEMPTS` times is left out (an
    error), so that no log can block live folds for good; one it folded before it could save
    its place is counted, and its turns replayed into the envelope."""
    sid = item.get("id") if isinstance(item, dict) else None
    att = doc.get("attempt") if isinstance(doc.get("attempt"), dict) else {}
    tries = int(_num(att.get("n"))) if sid is not None and att.get("id") == sid else 0
    why = _still_eligible(ctx, item)
    if why == "already_folded" and _folded_by_import(ctx.store, sid):
        # This import folded it, and its process died before it saved its place.
        doc["imported"] = int(_num(doc.get("imported"))) + 1
        if tries < MAX_ATTEMPTS:
            doc["attempt"] = {"id": sid, "n": tries + 1}
            _save(ctx, doc)
            try:
                replay_envelope(ctx, item["path"])
            except Exception:
                _record_error(ctx.root)
        return
    if why:
        skipped[why] = skipped.get(why, 0) + 1
        return
    if tries >= MAX_ATTEMPTS:
        skipped["error"] = skipped.get("error", 0) + 1      # the process died on it each time
        return
    doc["attempt"] = {"id": sid, "n": tries + 1}
    _save(ctx, doc)
    try:
        rec = fold.fold_locked(ctx, sid, item["path"], imported=True,
                               span=(item.get("started"), item.get("ended")))
        if rec is not None and not rec.get("error"):
            doc["imported"] = int(_num(doc.get("imported"))) + 1
            try:
                replay_envelope(ctx, item["path"])
            except Exception:
                _record_error(ctx.root)
            _say(log, f"read {sid}")
        elif rec is not None:
            skipped["unreadable"] = skipped.get("unreadable", 0) + 1
    except Exception:
        _record_error(ctx.root)
        skipped["error"] = skipped.get("error", 0) + 1


# ---- what a session start does ---------------------------------------------------------------
def maybe_start(ctx, now=None):
    """At a session start: start the import, resume one stopped by its budget, or restart one
    whose process died -- in a detached `te history import` (inline when TE_FOLD_SYNC=1, for
    tests). Reads only `history.json`, and `folded.json` and the ledger (when it is not empty)
    when there is no `history.json` yet. A store with folded sessions records the skip, once."""
    if not getattr(ctx.host, "keeps_history", False):
        return None
    if not provenance.allows_repository(provenance.exclusions(ctx.root), ctx.repo.key):
        return None
    now = time.time() if now is None else now
    exists = os.path.exists(ctx.store.path(STATE))
    if exists and read_state(ctx) is None:
        return None                     # unreadable: left alone (and it blocks no fold)
    if not exists and not ctx.config.history_import:
        return None
    start = {}

    def decide(doc):
        state = doc.get("state")
        if not doc:
            if not ctx.config.history_import:
                return False
            if not _nothing_folded(ctx.store):
                doc.update(state="skipped", at=now,
                           reason=f"{ctx.repo.label} already had folded sessions")
                return None
            doc.update(state="running", started=now, heartbeat=now, noticed=False)
        elif state == "partial" or (state == "running" and _stale(doc, now)):
            if not ctx.config.history_import:
                doc.update(state="stopped", reason="history_import is off", at=now)
                return None
            doc["heartbeat"] = now      # so that another session start does not start one too
        elif state in ("done", "skipped") and ctx.config.history_import:
            last_cu = _num(doc.get("last_catchup_at") or doc.get("finished") or doc.get("at"))
            if now - last_cu < CATCHUP_INTERVAL_S:
                return False
            doc["last_catchup_at"] = now
            start["catchup"] = True
            return None
        else:
            return False
        start["go"] = True
        return None
    if _update(ctx, decide, timeout=HISTORY_LOCK_S) is None or not start:
        return None
    if start.get("catchup"):
        if ctx.env.get("TE_FOLD_SYNC") == "1":
            return catchup(ctx, now=now, budget_s=CATCHUP_BUDGET_S)
        return ctx.spawn(["history", "catchup", "--auto"], LOG)
    if ctx.env.get("TE_FOLD_SYNC") == "1":
        return run(ctx, auto=True)
    return ctx.spawn(["history", "import", "--auto"], LOG)


def notice(ctx):
    """Once, after an import finished: the line saying it read the repository's history."""
    doc = read_state(ctx)
    if not doc or doc.get("state") != "done" or doc.get("noticed"):
        return None
    out = {}

    def mark(d):
        if d.get("state") != "done" or d.get("noticed"):
            return False
        d["noticed"] = True
        out["n"] = int(_num(d.get("imported")))
        return None
    if _update(ctx, mark, timeout=HISTORY_LOCK_S) is None or not out.get("n"):
        return None
    return (f"EvolveGear read {out['n']} earlier session(s) of {ctx.repo.label} from "
            f"{HOST_LABEL.get(ctx.host.name, 'Claude Code')}'s history.")


def summary(ctx):
    """`history.json` without its plan, for `te status` and `te history`."""
    doc = read_state(ctx)
    if doc is None:
        return None
    out = {k: v for k, v in doc.items() if k != "plan"}
    if isinstance(doc.get("plan"), list):
        out["left"] = max(0, len(doc["plan"]) - int(_num(doc.get("next"))))
    return out


# The agent's name as a person reads it, for the lines that name whose logs were read.
HOST_LABEL = {"claude": "Claude Code", "codex": "Codex", "copilot": "Copilot CLI", "pi": "Pi",
              "opencode": "opencode", "cursor": "Cursor", "hermes": "Hermes Agent",
              "droid": "Droid", "antigravity": "Antigravity CLI"}


def describe(doc, host="claude"):
    """One line for `te status`: what the import did here."""
    if not doc:
        return None
    state = doc.get("state")
    n = int(_num(doc.get("imported")))
    who = HOST_LABEL.get(str(host or "claude"), "Claude Code")
    if state == "done":
        return f"read {n} earlier session(s) from {who}'s history"
    if state in fold.HISTORY_BLOCKING:
        return (f"reading {who}'s history: {n} session(s) so far, {doc.get('left', '?')} "
                f"to go; sessions ending meanwhile are folded after it")
    if state == "skipped":
        return f"not read ({doc.get('reason') or 'skipped'})"
    if state == "stopped":
        return f"stopped after {n} session(s) ({doc.get('reason') or 'stopped'})"
    return None


def reconcile_plan(ctx, now=None, *, include_new_history=True):
    """Read-only inspection of what `reconcile()` would do for one `(repo, host)` store."""
    now = time.time() if now is None else now
    prior_folded = ctx.store.read("folded.json") or {}
    excl_rules = provenance.exclusions(ctx.root)
    replayable = 0
    excluded_count = 0
    newly_excluded = []
    missing = []
    for sid, entry in sorted(prior_folded.items()):
        if not isinstance(entry, dict):
            continue
        if entry.get("excluded"):
            excluded_count += 1
            continue
        # Evidence the exclusion policy now covers but the bank still holds: the policy
        # changed since this session was folded, so the bank must be rebuilt without it.
        if _entry_policy_exclusion(ctx, sid, entry, excl_rules):
            excluded_count += 1
            newly_excluded.append(sid)
            continue
        tp = entry.get("transcript") or ""
        if tp and os.path.isfile(tp):
            replayable += 1
        else:
            missing.append({"session_id": sid, "transcript": tp})

    new_history = 0
    if include_new_history and getattr(ctx.host, "keeps_history", False):
        try:
            p, _ckpt = _plan_with_checkpoints(ctx, now, use_checkpoints=True)
            new_history = len(p.get("sessions") or ())
        except Exception:
            new_history = 0

    src_ev, src_schema = _stored_versions(ctx)
    tgt_ev = extraction_version(ctx.config)
    tgt_schema = target_evidence_schema()
    has_staging = _staging_has_reconcile(ctx.store)
    has_journal = os.path.exists(ctx.store.path(RECONCILE_JOURNAL))
    pending_raw = ctx.store.read(PENDING_SHARED_FILE)
    pending_shared_count = len(pending_raw) if isinstance(pending_raw, list) else 0
    if ctx.config.shared_knowledge_dir:
        pending_shared_count += _bank_obligation_count(ctx)
    has_pending_shared = pending_shared_count > 0 or os.path.exists(ctx.store.path(PENDING_SHARED_FILE))
    reasons = []
    if src_ev is not None and src_ev != tgt_ev:
        reasons.append(f"extraction_version:{src_ev}->{tgt_ev}")
    if src_schema is not None and src_schema < tgt_schema:
        reasons.append(f"evidence_schema:{src_schema}->{tgt_schema}")
    if new_history:
        reasons.append(f"new_history:{new_history}")
    if newly_excluded:
        reasons.append(f"exclusion_policy:{len(newly_excluded)}")
    if has_staging:
        reasons.append("pending_staging")
    if has_journal:
        reasons.append("pending_journal")
    if has_pending_shared:
        reasons.append("pending_shared")

    before = _fact_accounting(ctx)
    return {
        "repo_key": ctx.repo.key,
        "repo_label": ctx.repo.label,
        "repo_root": ctx.repo.root,
        "repo_root_exists": os.path.isdir(ctx.repo.root),
        "host": ctx.host.name,
        "store_dir": ctx.store.base,
        "source_extraction_version": src_ev,
        "target_extraction_version": tgt_ev,
        "source_evidence_schema": src_schema,
        "target_evidence_schema": tgt_schema,
        "needs_reconcile": bool(reasons),
        "reasons": reasons,
        "folded_sessions": len(prior_folded),
        "replayable_sessions": replayable,
        "excluded_sessions": excluded_count,
        "newly_excluded_sessions": newly_excluded,
        "missing_transcripts": missing,
        "preserved_without_transcript": len(missing),
        "new_history_sessions": new_history,
        "pending_shared_count": pending_shared_count,
        "forgotten_count": before["local_forgotten"],
        "rejected_shared_count": before["shared_rejected"],
        "before_facts": before,
    }


def reconcile(ctx, now=None, *, dry_run=False, allow_missing_transcripts=False, force=False,
              include_new_history=True, budget_s=600.0, log=None):
    """Explicitly and safely reconcile one `(repo, host)` store to the current extractor/schema."""
    now = time.time() if now is None else now
    t0 = _clock()
    if dry_run:
        info = reconcile_plan(ctx, now, include_new_history=include_new_history)
        return dict(info, state="dry_run", outcome="dry_run", dry_run=True, reconciled=False,
                    idempotent=False, changed=False, backup_dir=None,
                    after_facts=info["before_facts"], duration_s=round(_clock() - t0, 3))

    if ctx.config.microskills == "off":
        info = reconcile_plan(ctx, now, include_new_history=include_new_history)
        return dict(info, state="skipped", outcome="skipped", reason="microskills_off",
                    reconciled=False, idempotent=True, changed=False, backup_dir=None,
                    after_facts=info["before_facts"], duration_s=round(_clock() - t0, 3))

    with ctx.store.locked("fold", timeout=min(fold.FOLD_LOCK_WAIT_S, max(0.0, float(budget_s)))) as got:
        if not got:
            info = reconcile_plan(ctx, now, include_new_history=include_new_history)
            return dict(info, state="busy", outcome="failed",
                        reason="another fold holds this repository's lock",
                        reconciled=False, idempotent=False, changed=False, backup_dir=None,
                        after_facts=info["before_facts"], duration_s=round(_clock() - t0, 3))

        recovered = recover_reconcile_journal(ctx.store)
        drain_res = _drain_pending_shared(ctx)
        info = reconcile_plan(ctx, now, include_new_history=include_new_history)
        before_facts = info["before_facts"]
        if not drain_res["complete"] and info["reasons"] == ["pending_shared"] and not force:
            after_facts = _fact_accounting(ctx)
            return dict(
                info, state="partial", outcome="pending_shared",
                reason=drain_res.get("reason") or "shared_publication_pending",
                reconciled=False, idempotent=False, changed=bool(recovered or drain_res["drained"] > 0),
                recovered_journal=bool(recovered), backup_dir=None,
                imported=0, replayed_live=0,
                pending_shared_count=drain_res["remaining"],
                shared_complete=False, shared_drained=drain_res["drained"],
                after_facts=after_facts, duration_s=round(_clock() - t0, 3),
            )
        if not info["needs_reconcile"] and not force:
            reval_res = {"committed": True}
            if ctx.config.shared_knowledge_dir:
                reval_res = shared.revalidate_stored_facts(ctx) or {"committed": True}
            after_facts = _fact_accounting(ctx)
            if not reval_res.get("committed", True):
                return dict(
                    info, state="partial", outcome="pending_shared",
                    reason=reval_res.get("reason") or "shared_revalidation_pending",
                    reconciled=False, idempotent=False,
                    changed=bool(recovered or drain_res["drained"] > 0 or after_facts != before_facts),
                    recovered_journal=bool(recovered), backup_dir=None,
                    imported=0, replayed_live=0,
                    pending_shared_count=0, shared_complete=False,
                    after_facts=after_facts, duration_s=round(_clock() - t0, 3),
                )
            drained_any = drain_res["drained"] > 0
            return dict(
                info, state="done",
                outcome=("reconciled" if drained_any else "up_to_date"),
                reconciled=bool(drained_any),
                idempotent=not drained_any,
                changed=bool(recovered or drained_any or after_facts != before_facts),
                recovered_journal=bool(recovered), backup_dir=None,
                imported=0, replayed_live=0,
                pending_shared_count=0, shared_complete=True,
                shared_drained=drain_res["drained"],
                after_facts=after_facts, duration_s=round(_clock() - t0, 3),
            )

        res = _reconcile_locked(
            ctx, now, float(budget_s), log,
            force_upgrade=True,
            allow_missing_transcripts=allow_missing_transcripts,
            include_new_history=include_new_history,
        )
        after_ev, after_schema = _stored_versions(ctx)
        after_facts = _fact_accounting(ctx)
        out = dict(info)
        out.update(res)
        out.update({
            "dry_run": False,
            "idempotent": False,
            "changed": bool(res.get("reconciled")),
            "recovered_journal": bool(recovered),
            "after_extraction_version": after_ev,
            "after_evidence_schema": after_schema,
            "before_facts": before_facts,
            "after_facts": after_facts,
            "duration_s": round(_clock() - t0, 3),
        })
        out["outcome"] = _classify_outcome(out)
        if res.get("backup_dir"):
            out["rollback_command"] = (
                f"te --host {ctx.host.name} --cwd {ctx.repo.root} history reconcile "
                f"--rollback {res['backup_dir']}"
            )
        return out


def restore_backup(ctx, backup_dir):
    """Safely roll back a local-only `(repo, host)` store to a prior pre-reconcile backup.

    Explicitly refuses when post-migration local learning, post-migration curation, or shared
    state divergence is detected, because a single-store restore cannot safely preserve newer
    learning or restore shared namespaces; use `restore_root_snapshot` for full recovery."""
    if not backup_dir:
        return {"state": "error", "restored": False, "reason": "backup_dir required"}
    backups_root = os.path.realpath(ctx.store.path("backups"))
    target = os.path.realpath(backup_dir)
    if not os.path.isdir(target):
        return {"state": "error", "restored": False,
                "reason": f"backup directory not found: {backup_dir}"}
    try:
        inside = os.path.commonpath((backups_root, target)) == backups_root and target != backups_root
    except ValueError:
        inside = False
    if not inside:
        return {"state": "error", "restored": False,
                "reason": "backup_dir must be inside this store's backups directory"}
    with ctx.store.locked("fold", timeout=fold.FOLD_LOCK_WAIT_S) as got:
        if not got:
            return {"state": "busy", "restored": False,
                    "reason": "another fold holds this repository's lock"}
        # Every check below runs under the lock a curation change takes ("mechanisms"), held
        # through the swap: a forget cannot land between a check and the restore.
        with ctx.store.locked("mechanisms", timeout=10.0) as got_mech:
            if not got_mech:
                return {"state": "busy", "restored": False,
                        "reason": "mechanisms_lock_busy"}
            manifest = {}
            mpath = os.path.join(target, BACKUP_MANIFEST)
            if os.path.isfile(mpath):
                try:
                    with open(mpath, encoding="utf-8") as fh:
                        loaded = json.load(fh)
                    if isinstance(loaded, dict):
                        manifest = loaded
                except (OSError, ValueError):
                    manifest = {}

            # Refuse if newer local sessions were folded after backup/reconcile.
            live_folded = ctx.store.read("folded.json") or {}
            if isinstance(live_folded, dict):
                if manifest:
                    baseline_ids = set(
                        manifest.get("post_folded_ids")
                        if manifest.get("reconcile_completed")
                        else manifest.get("pre_folded_ids") or ()
                    )
                else:
                    bf_path = os.path.join(target, "folded.json")
                    try:
                        with open(bf_path, encoding="utf-8") as fh:
                            bf_doc = json.load(fh)
                    except (OSError, ValueError):
                        bf_doc = {}
                    baseline_ids = set(bf_doc.keys()) if isinstance(bf_doc, dict) else set()
                extra_sids = sorted(set(live_folded.keys()) - baseline_ids)
                if extra_sids:
                    return {
                        "state": "refused", "restored": False,
                        "reason": "post_migration_learning_present",
                        "new_session_ids": extra_sids,
                        "backup_dir": target,
                        "guidance": (
                            "Post-migration local sessions exist; per-store rollback would discard "
                            "them. Use whole-root snapshot recovery (`te history restore-snapshot`) "
                            "to quarantine newer state safely."
                        ),
                    }

            # Refuse if local curation occurred after backup/reconcile.
            if manifest:
                baseline_seq = int(
                    manifest.get("post_curation_seq")
                    if manifest.get("reconcile_completed")
                    else manifest.get("pre_curation_seq") or 0
                )
                live_seq = _read_curation_seq(ctx)
                if live_seq > baseline_seq:
                    return {
                        "state": "refused", "restored": False,
                        "reason": "post_migration_curation_present",
                        "baseline_curation_seq": baseline_seq,
                        "live_curation_seq": live_seq,
                        "backup_dir": target,
                        "guidance": (
                            "Post-migration curation decisions exist; per-store rollback would "
                            "discard them. Use whole-root snapshot recovery (`te history restore-snapshot`)."
                        ),
                    }

            # Refuse if shared state diverged or was touched by migration.
            if manifest.get("shared_touched"):
                return {
                    "state": "refused", "restored": False,
                    "reason": "shared_state_diverged",
                    "backup_dir": target,
                    "guidance": (
                        "Shared knowledge was modified during or after migration; per-store rollback "
                        "cannot restore shared namespaces. Use whole-root snapshot recovery "
                        "(`te history restore-snapshot`)."
                    ),
                }
            cur_shared_digest = _shared_facts_digest(ctx)
            pre_shared_digest = manifest.get("pre_shared_digest", "")
            if ctx.config.shared_knowledge_dir and cur_shared_digest and cur_shared_digest != pre_shared_digest:
                return {
                    "state": "refused", "restored": False,
                    "reason": "shared_state_diverged",
                    "backup_dir": target,
                    "guidance": (
                        "Shared knowledge diverged from the pre-reconcile snapshot; per-store "
                        "rollback cannot restore shared namespaces. Use whole-root snapshot recovery "
                        "(`te history restore-snapshot`)."
                    ),
                }

            before_facts = _fact_accounting(ctx)
            ctx.store.write(RECONCILE_JOURNAL, {
                "phase": "rollback", "backup_dir": target, "pid": os.getpid(), "at": time.time(),
            })
            recover_reconcile_journal(ctx.store)
        after_ev, after_schema = _stored_versions(ctx)
        after_facts = _fact_accounting(ctx)
        return {
            "state": "done",
            "restored": True,
            "backup_dir": target,
            "repo_key": ctx.repo.key,
            "host": ctx.host.name,
            "after_extraction_version": after_ev,
            "after_evidence_schema": after_schema,
            "before_facts": before_facts,
            "after_facts": after_facts,
        }


# ---- whole-root snapshot and quarantine recovery ---------------------------------------------
def _is_lock_held(lock_path):
    """Return True if another process currently holds an advisory flock on `lock_path`."""
    try:
        fd = os.open(lock_path, os.O_RDWR)
    except OSError:
        return False
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        elif msvcrt is not None:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return False
    except BlockingIOError:
        return True
    except OSError:
        return True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _active_locks_under(roots):
    held = []
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
            for fname in filenames:
                if fname.endswith(".lock"):
                    lp = os.path.join(dirpath, fname)
                    if _is_lock_held(lp):
                        held.append(lp)
    return sorted(held)


def _collect_tree_manifest(root_dir):
    """Build deterministic manifest of relative paths, modes, symlinks, and SHA-256 digests."""
    entries = []
    root_real = os.path.realpath(root_dir)
    for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
        dirnames.sort()
        filenames.sort()
        rel_dir = os.path.relpath(dirpath, root_real)
        if rel_dir != ".":
            st = os.lstat(dirpath)
            entries.append({
                "rel": rel_dir,
                "type": "dir",
                "mode": stat.S_IMODE(st.st_mode),
            })
        # Check symlinked directories too (os.walk puts dir symlinks in dirnames).
        for dname in list(dirnames):
            dp = os.path.join(dirpath, dname)
            if os.path.islink(dp):
                entries.append({
                    "rel": os.path.relpath(dp, root_real),
                    "type": "symlink",
                    "target": os.readlink(dp),
                })
                dirnames.remove(dname)
        for fname in filenames:
            fp = os.path.join(dirpath, fname)
            rel = os.path.relpath(fp, root_real)
            if rel == store_mod.FENCE:
                continue                    # the maintenance window, not state
            if os.path.islink(fp):
                entries.append({
                    "rel": rel,
                    "type": "symlink",
                    "target": os.readlink(fp),
                })
            else:
                st = os.lstat(fp)
                entries.append({
                    "rel": rel,
                    "type": "file",
                    "mode": stat.S_IMODE(st.st_mode),
                    "size": st.st_size,
                    "sha256": file_content_hash(fp),
                })
    entries.sort(key=lambda e: (e["rel"], e["type"]))
    return entries


def _copy_tree_exact(src, dst):
    """Copy directory tree preserving symlinks, file bytes, and exact directory/file modes."""
    top = os.path.realpath(src)
    shutil.copytree(src, dst, symlinks=True, copy_function=shutil.copy2,
                    ignore=lambda d, names: ([store_mod.FENCE] if os.path.realpath(d) == top
                                             and store_mod.FENCE in names else []))
    # Explicitly mirror directory modes bottom-up so read-only dirs still populate first.
    dir_modes = []
    src_real = os.path.realpath(src)
    for dirpath, dirnames, _filenames in os.walk(src_real, followlinks=False):
        rel = os.path.relpath(dirpath, src_real)
        st = os.lstat(dirpath)
        target_dir = dst if rel == "." else os.path.join(dst, rel)
        dir_modes.append((target_dir, stat.S_IMODE(st.st_mode)))
    for target_dir, mode in reversed(dir_modes):
        try:
            os.chmod(target_dir, mode)
        except OSError:
            pass


def _verify_tree_against_manifest(root_dir, expected_entries):
    actual = _collect_tree_manifest(root_dir)
    if actual == expected_entries:
        return True, []
    exp_map = {(e["rel"], e["type"]): e for e in expected_entries}
    act_map = {(e["rel"], e["type"]): e for e in actual}
    diffs = []
    for k in sorted(set(exp_map) | set(act_map)):
        if k not in act_map:
            diffs.append(f"missing:{k[1]}:{k[0]}")
        elif k not in exp_map:
            diffs.append(f"extra:{k[1]}:{k[0]}")
        elif exp_map[k] != act_map[k]:
            diffs.append(f"mismatch:{k[1]}:{k[0]}")
    return False, diffs[:50]


def _path_inside(child, parent):
    try:
        c = os.path.realpath(child)
        p = os.path.realpath(parent)
        return os.path.commonpath((c, p)) == p
    except ValueError:
        return False


# Directories holding copies of a store's records rather than a live store: a pre-reconcile
# backup, a reconcile's staging area, a restore's staging copy.
_INACTIVE_STORE_DIRS = ("backups", RECONCILE_STAGING_DIR)


def _scan_folded_sessions(root_dir):
    """Map `(rel_store_dir, session_id)` -> folded metadata across the `folded.json` of the
    ACTIVE stores under `root_dir` (backups and staging copies hold old records, not learning)."""
    out = {}
    if not root_dir or not os.path.isdir(root_dir):
        return out
    root_real = os.path.realpath(root_dir)
    for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
        dirnames[:] = [d for d in dirnames
                       if d not in _INACTIVE_STORE_DIRS and not d.startswith(".te-restore-")]
        if "folded.json" not in filenames:
            continue
        fp = os.path.join(dirpath, "folded.json")
        if os.path.islink(fp):
            continue
        try:
            with open(fp, encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        rel_store = os.path.relpath(dirpath, root_real)
        for sid, entry in doc.items():
            if isinstance(entry, dict):
                out[(rel_store, sid)] = {
                    "store": rel_store,
                    "session_id": sid,
                    "transcript": entry.get("transcript") or "",
                    "content_hash": entry.get("content_hash") or "",
                    "native_session_id": entry.get("native_session_id") or "",
                    "at": entry.get("at"),
                }
    return out


def _post_snapshot_sessions(snap_sessions, quar_sessions):
    """The learning the restore set aside: sessions an active store folded after the snapshot
    (`new`), or folded again with a different transcript since (`changed`, a resumed
    conversation); `rehashed` marks one first hashed after the snapshot, not new learning. A session already in the snapshot under another fold id of the same native
    conversation and bytes is a copy, not new learning. This is the replay queue."""
    known = {(v.get("native_session_id"), v.get("content_hash"))
             for v in snap_sessions.values() if v.get("native_session_id")}
    out = []
    for key in sorted(quar_sessions):
        cur = quar_sessions[key]
        old = snap_sessions.get(key)
        if old is None:
            if (cur.get("native_session_id"), cur.get("content_hash")) in known:
                continue
            out.append(dict(cur, change="new"))
        elif not old.get("content_hash") and cur.get("content_hash"):
            # Folded before hashes were kept, and hashed since (a reconcile backfills them):
            # nothing shows it was continued, so it is listed apart from the replay queue.
            out.append(dict(cur, change="rehashed"))
        elif cur.get("content_hash") != old.get("content_hash"):
            out.append(dict(cur, change="changed", snapshot_content_hash=old.get("content_hash")))
    return out


def create_root_snapshot(state_root, snapshot_dir, *, shared_dir=None, check_locks=True):
    """Capture a verified whole-root snapshot covering all profiles and shared namespaces."""
    if not state_root or not os.path.isdir(state_root):
        return {"state": "error", "reason": f"state_root not found: {state_root}"}
    if not snapshot_dir:
        return {"state": "error", "reason": "snapshot_dir required"}
    if _path_inside(snapshot_dir, state_root) or (shared_dir and _path_inside(snapshot_dir, shared_dir)):
        return {"state": "error", "reason": "snapshot_dir must be outside state_root and shared_dir"}
    if os.path.exists(snapshot_dir) and os.listdir(snapshot_dir):
        return {"state": "error", "reason": f"snapshot_dir already exists and is non-empty: {snapshot_dir}"}

    include_shared = bool(
        shared_dir and os.path.isdir(shared_dir) and not _path_inside(shared_dir, state_root)
    )
    roots = [state_root] + ([shared_dir] if include_shared else [])
    token = None
    if check_locks:
        token = store_mod.begin_maintenance(roots)
        if token is None:
            return {"state": "busy", "reason": "maintenance_window_held"}
    try:
        if check_locks:
            held = _active_locks_under(roots)
            if held:
                return {"state": "busy", "reason": "active_locks_present", "active_locks": held}
        return _create_root_snapshot(state_root, snapshot_dir, shared_dir, include_shared)
    finally:
        if token:
            store_mod.end_maintenance(roots, token)


def _create_root_snapshot(state_root, snapshot_dir, shared_dir, include_shared):
    os.makedirs(snapshot_dir, mode=0o700, exist_ok=True)
    snap_state = os.path.join(snapshot_dir, "state_root")
    _copy_tree_exact(state_root, snap_state)
    state_manifest = _collect_tree_manifest(snap_state)
    shared_manifest = None
    if include_shared:
        snap_shared = os.path.join(snapshot_dir, "shared_dir")
        _copy_tree_exact(shared_dir, snap_shared)
        shared_manifest = _collect_tree_manifest(snap_shared)

    # Verify the captured snapshot matches live bytes/modes/symlinks.
    ok_state, diffs_state = _verify_tree_against_manifest(state_root, state_manifest)
    if not ok_state:
        return {"state": "error", "reason": "source_mutated_during_snapshot", "diffs": diffs_state}
    if include_shared:
        ok_shared, diffs_shared = _verify_tree_against_manifest(shared_dir, shared_manifest)
        if not ok_shared:
            return {"state": "error", "reason": "shared_mutated_during_snapshot", "diffs": diffs_shared}

    manifest_doc = {
        "version": 1,
        "created_at": time.time(),
        "state_root": os.path.realpath(state_root),
        "shared_dir": os.path.realpath(shared_dir) if include_shared else "",
        "state_manifest": state_manifest,
        "shared_manifest": shared_manifest,
    }
    mpath = os.path.join(snapshot_dir, SNAPSHOT_MANIFEST)
    tmp = f"{mpath}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest_doc, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, mpath)
    return {
        "state": "done",
        "verified": True,
        "snapshot_dir": os.path.realpath(snapshot_dir),
        "manifest_path": os.path.realpath(mpath),
        "state_root": manifest_doc["state_root"],
        "shared_dir": manifest_doc["shared_dir"],
        "state_entries": len(state_manifest),
        "shared_entries": len(shared_manifest) if shared_manifest is not None else 0,
    }


def restore_root_snapshot(state_root, snapshot_dir, quarantine_dir, *, shared_dir=None):
    """Restore a verified whole-root snapshot atomically while quarantining active state
    so post-snapshot learning is preserved for controlled re-admission."""
    if not snapshot_dir or not os.path.isdir(snapshot_dir):
        return {"state": "error", "restored": False,
                "reason": f"snapshot_dir not found: {snapshot_dir}"}
    mpath = os.path.join(snapshot_dir, SNAPSHOT_MANIFEST)
    if not os.path.isfile(mpath):
        return {"state": "error", "restored": False, "reason": "snapshot_manifest_missing"}
    try:
        with open(mpath, encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError):
        return {"state": "error", "restored": False, "reason": "snapshot_manifest_corrupt"}
    if not isinstance(manifest, dict) or not isinstance(manifest.get("state_manifest"), list):
        return {"state": "error", "restored": False, "reason": "snapshot_manifest_invalid"}

    snap_state = os.path.join(snapshot_dir, "state_root")
    if not os.path.isdir(snap_state):
        return {"state": "error", "restored": False, "reason": "snapshot_state_root_missing"}
    ok_s, diffs_s = _verify_tree_against_manifest(snap_state, manifest["state_manifest"])
    if not ok_s:
        return {"state": "error", "restored": False,
                "reason": "snapshot_verification_failed", "diffs": diffs_s}

    has_shared = manifest.get("shared_manifest") is not None
    target_shared = shared_dir or manifest.get("shared_dir") or ""
    snap_shared = os.path.join(snapshot_dir, "shared_dir")
    if has_shared:
        if not target_shared:
            return {"state": "error", "restored": False, "reason": "shared_dir_required_for_restore"}
        if not os.path.isdir(snap_shared):
            return {"state": "error", "restored": False, "reason": "snapshot_shared_dir_missing"}
        ok_sh, diffs_sh = _verify_tree_against_manifest(snap_shared, manifest["shared_manifest"])
        if not ok_sh:
            return {"state": "error", "restored": False,
                    "reason": "snapshot_shared_verification_failed", "diffs": diffs_sh}

    if not quarantine_dir:
        return {"state": "error", "restored": False, "reason": "quarantine_dir required"}
    if _path_inside(quarantine_dir, state_root) or (has_shared and _path_inside(quarantine_dir, target_shared)):
        return {"state": "error", "restored": False,
                "reason": "quarantine_dir must be outside state_root and shared_dir"}
    if os.path.exists(quarantine_dir) and os.listdir(quarantine_dir):
        return {"state": "error", "restored": False,
                "reason": f"quarantine_dir already exists and is non-empty: {quarantine_dir}"}

    roots = [state_root] + ([target_shared] if has_shared else [])
    token = store_mod.begin_maintenance(roots)
    if token is None:
        return {"state": "busy", "restored": False, "reason": "maintenance_window_held"}
    try:
        held = _active_locks_under(roots)
        if held:
            return {"state": "busy", "restored": False,
                    "reason": "active_locks_present", "active_locks": held}
        return _restore_root_snapshot(state_root, snapshot_dir, quarantine_dir, manifest,
                                      has_shared, target_shared, snap_state, snap_shared, token)
    finally:
        store_mod.end_maintenance(roots, token)


def _restore_root_snapshot(state_root, snapshot_dir, quarantine_dir, manifest, has_shared,
                           target_shared, snap_state, snap_shared, token):
    os.makedirs(quarantine_dir, mode=0o700, exist_ok=True)
    # Stage verified copies adjacent to target paths so swaps stay on the same filesystem.
    state_parent = os.path.dirname(os.path.abspath(state_root))
    os.makedirs(state_parent, exist_ok=True)
    staged_state = os.path.join(state_parent, f".te-restore-state-{os.getpid()}")
    if os.path.exists(staged_state):
        shutil.rmtree(staged_state, ignore_errors=True)
    _copy_tree_exact(snap_state, staged_state)

    staged_shared = None
    if has_shared:
        shared_parent = os.path.dirname(os.path.abspath(target_shared))
        os.makedirs(shared_parent, exist_ok=True)
        staged_shared = os.path.join(shared_parent, f".te-restore-shared-{os.getpid()}")
        if os.path.exists(staged_shared):
            shutil.rmtree(staged_shared, ignore_errors=True)
        _copy_tree_exact(snap_shared, staged_shared)

    # The restored roots stay fenced until the restore has verified them.
    fence_doc = store_mod.fence_of(state_root) or {"token": token, "pid": os.getpid()}
    store_mod.Store(staged_state).write(store_mod.FENCE, fence_doc)
    if staged_shared:
        store_mod.Store(staged_shared).write(store_mod.FENCE, fence_doc)
    q_state = os.path.join(quarantine_dir, "state_root")
    q_shared = os.path.join(quarantine_dir, "shared_dir")
    try:
        if os.path.exists(state_root):
            shutil.move(state_root, q_state)
        os.replace(staged_state, state_root)
        if has_shared:
            if os.path.exists(target_shared):
                shutil.move(target_shared, q_shared)
            os.replace(staged_shared, target_shared)
    except Exception:
        _record_error(quarantine_dir)
        raise

    ok_post_s, diffs_post_s = _verify_tree_against_manifest(state_root, manifest["state_manifest"])
    ok_post_sh, diffs_post_sh = (
        _verify_tree_against_manifest(target_shared, manifest["shared_manifest"])
        if has_shared else (True, [])
    )

    # Identify post-snapshot sessions preserved in quarantine for safe chronological re-admission.
    snap_sessions = _scan_folded_sessions(snap_state)
    quar_sessions = _scan_folded_sessions(q_state) if os.path.isdir(q_state) else {}
    post_snapshot_sessions = _post_snapshot_sessions(snap_sessions, quar_sessions)
    q_summary = {
        "restored_at": time.time(),
        "snapshot_dir": os.path.realpath(snapshot_dir),
        "state_root": os.path.realpath(state_root),
        "shared_dir": os.path.realpath(target_shared) if has_shared else "",
        "verified": bool(ok_post_s and ok_post_sh),
        "post_snapshot_sessions": post_snapshot_sessions,
    }
    with open(os.path.join(quarantine_dir, "QUARANTINE_SUMMARY.json"), "w", encoding="utf-8") as fh:
        json.dump(q_summary, fh, indent=2, sort_keys=True)

    return {
        "state": "done" if (ok_post_s and ok_post_sh) else "error",
        "restored": bool(ok_post_s and ok_post_sh),
        "verified": bool(ok_post_s and ok_post_sh),
        "diffs": diffs_post_s + diffs_post_sh,
        "snapshot_dir": os.path.realpath(snapshot_dir),
        "quarantine_dir": os.path.realpath(quarantine_dir),
        "state_root": os.path.realpath(state_root),
        "shared_dir": os.path.realpath(target_shared) if has_shared else "",
        "post_snapshot_sessions": post_snapshot_sessions,
    }


def _infer_repo_root(rpath, hdir, host_obj, meta, repo_key=""):
    """Infer an existing checkout root for `(repo_key, host)` from repo.json, sessions, ledger, or transcripts."""
    import re
    from . import repos as repos_mod
    from .store import Store

    cand_paths = []
    if meta.get("root"):
        cand_paths.append(str(meta["root"]))
    st = Store(hdir)
    for rec in reversed(st.read_lines("ledger.jsonl")):
        if isinstance(rec, dict) and rec.get("cwd"):
            cand_paths.append(str(rec["cwd"]))
            break
    sdir = st.path("sessions")
    if os.path.isdir(sdir):
        try:
            for name in sorted(os.listdir(sdir), reverse=True)[:5]:
                if not name.endswith(".json"):
                    continue
                sdoc = st.read(os.path.join("sessions", name))
                if isinstance(sdoc, dict) and sdoc.get("cwd"):
                    cand_paths.append(str(sdoc["cwd"]))
                    break
        except OSError:
            pass
    folded = st.read("folded.json") or {}
    if isinstance(folded, dict):
        path_re = re.compile(
            r'"(?:[Cc]wd|AbsolutePath|TargetFile|SearchPath|DirectoryPath|Path)"\s*:\s*("(?:[^"\\]|\\.)*")'
        )
        for entry in list(folded.values())[:10]:
            if not isinstance(entry, dict):
                continue
            tp = entry.get("transcript") or ""
            if not tp or not os.path.isfile(tp):
                continue
            c = repos_mod._transcript_cwd(tp)
            if c:
                cand_paths.append(str(c))
            try:
                with open(tp, encoding="utf-8", errors="replace") as fh:
                    chunk = fh.read(524288)
                for m in path_re.finditer(chunk):
                    val = json.loads(m.group(1))
                    if isinstance(val, str) and os.path.isabs(val):
                        cand_paths.append(val)
                        if len(cand_paths) >= 20:
                            break
            except (OSError, ValueError, TypeError):
                pass
            if len(cand_paths) >= 20:
                break

    fallback = ""
    for raw in cand_paths:
        d = raw if os.path.isdir(raw) else os.path.dirname(raw)
        if not d or not os.path.isdir(d):
            continue
        try:
            rid = paths.repo_identity(d)
        except OSError:
            continue
        if repo_key and rid.key == repo_key:
            return rid.root
        if not fallback:
            fallback = rid.root
    return fallback or (cand_paths[0] if cand_paths else "")


def reconcile_all_repos(root, env, *, host_filter=None, dry_run=False,
                        allow_missing_transcripts=False, force=False,
                        include_new_history=True, budget_s=600.0, log=None):
    """Inspect or reconcile every `(repo, host)` store under `root/repos/`."""
    from . import hosts as host_mod, repos as repos_mod
    from .config import load_config
    from .context import LiveContext
    from .paths import RepoId
    from .store import Store

    t0 = _clock()
    rdir = repos_mod.repos_dir(root)
    stores = []
    if os.path.isdir(rdir):
        for repo_key in sorted(os.listdir(rdir)):
            rpath = os.path.join(rdir, repo_key)
            if not os.path.isdir(rpath):
                continue
            meta = {}
            meta_file = os.path.join(rpath, "repo.json")
            if os.path.isfile(meta_file):
                try:
                    with open(meta_file, encoding="utf-8") as fh:
                        meta = json.load(fh) or {}
                except (OSError, ValueError):
                    meta = {}
            repo_label = str(meta.get("label") or repos_mod.dir_label(rpath) or repo_key)
            repo_remote = str(meta.get("remote") or "")
            for hname in sorted(os.listdir(rpath)):
                if host_filter and hname != host_filter:
                    continue
                if hname not in host_mod.HOSTS:
                    continue
                hdir = os.path.join(rpath, hname)
                if not os.path.isdir(hdir):
                    continue
                if not any(os.path.exists(os.path.join(hdir, f))
                           for f in ("folded.json", "injection.json", "mechanisms")):
                    continue
                host_obj = host_mod.HOSTS[hname]()
                repo_root = _infer_repo_root(rpath, hdir, host_obj, meta, repo_key=repo_key)
                repo_obj = RepoId(root=repo_root or hdir, key=repo_key,
                                  label=repo_label, remote=repo_remote)
                cfg = load_config(root, rpath, env)
                ctx = LiveContext(host=host_obj, repo=repo_obj, root=root,
                                  store=Store(hdir), config=cfg, env=env)
                if not repo_root or not os.path.isdir(repo_root):
                    info = reconcile_plan(ctx, include_new_history=False)
                    if info["folded_sessions"] == 0:
                        stores.append(dict(
                            info, state="dry_run" if dry_run else "done",
                            outcome="dry_run" if dry_run else "up_to_date",
                            reason=None, needs_reconcile=False,
                            reconciled=False, idempotent=True, changed=False,
                            backup_dir=None, after_facts=info["before_facts"],
                        ))
                        continue
                    stores.append(dict(
                        info,
                        state="dry_run" if dry_run else "partial",
                        outcome="dry_run" if dry_run else "missing_source",
                        reason="repo_root_missing",
                        reconciled=False, idempotent=False, changed=False,
                        backup_dir=None, after_facts=info["before_facts"],
                    ))
                    continue
                stores.append(reconcile(
                    ctx, dry_run=dry_run,
                    allow_missing_transcripts=allow_missing_transcripts,
                    force=force, include_new_history=include_new_history,
                    budget_s=budget_s, log=log,
                ))

    for s in stores:
        if "outcome" not in s:
            s["outcome"] = _classify_outcome(s)
    outcome_keys = (
        "reconciled", "up_to_date", "skipped", "missing_source",
        "pending_shared", "partial", "failed", "dry_run",
    )
    outcomes = {k: sum(1 for s in stores if s.get("outcome") == k) for k in outcome_keys}
    incomplete = (
        outcomes["missing_source"] + outcomes["pending_shared"]
        + outcomes["partial"] + outcomes["failed"]
    )
    counts = {
        "total_stores": len(stores),
        "needs_reconcile": sum(1 for s in stores if s.get("needs_reconcile")),
        "reconciled": outcomes["reconciled"],
        "up_to_date": outcomes["up_to_date"],
        "noop": outcomes["up_to_date"],
        "dry_run": outcomes["dry_run"],
        "partial": outcomes["partial"],
        "missing_source": outcomes["missing_source"],
        "pending_shared": outcomes["pending_shared"],
        "failed": outcomes["failed"],
        "busy": sum(1 for s in stores if s.get("state") == "busy"),
        "skipped": outcomes["skipped"],
        "incomplete_stores": incomplete,
        "outcomes": outcomes,
        "missing_transcripts_total": sum(int(s.get("preserved_without_transcript") or 0) for s in stores),
    }
    return {
        "root": root,
        "host_filter": host_filter,
        "dry_run": dry_run,
        "duration_s": round(_clock() - t0, 3),
        "summary": counts,
        "stores": stores,
    }
