"""JSON state on disk, written atomically and serialized across hook processes.

Two Claude Code sessions in one repository run their hooks concurrently, and a session's
background fold can overlap the next session's start. Every read-modify-write of shared state
therefore happens under an exclusive lock on a sibling lock file, and every write lands through a
temporary file and `os.replace`, so a reader never sees half a document. A session document is
written by that session's own hooks, which `hookqueue` runs one at a time, so it needs no lock here.

Locking uses `fcntl.flock`, and `msvcrt.locking` on Windows. Canonical lock acquisition order across
the plugin is: `index -> fold -> mechanisms -> history -> shared_facts`. Where neither locking
primitive is available the lock degrades to a no-op rather than failing the hook.
"""
import contextlib
import json
import os
import threading
import time

try:
    import fcntl
except ImportError:          # pragma: no cover - Windows
    fcntl = None

try:
    import msvcrt
except ImportError:          # pragma: no cover - POSIX
    msvcrt = None

_WINDOWS = os.name == "nt"

# ---- maintenance fence ------------------------------------------------------------------------
# Whole-root snapshot, restore and bulk migration need every writer of a state root (and of an
# external shared knowledge directory) quiet for their whole run, not only at a lock scan: a fold
# started after the scan would write into state that is being copied or replaced. A fence file at
# the top of the root makes the learning locks (`FENCED_LOCKS`) report busy to every process
# that does not hold the fence, and a writer checks it AFTER taking its lock, so a writer either
# holds a lock the maintenance command sees, or sees the fence and backs off. Busy is a state
# every writer already handles (a fold is left for later, a hook fails open), so nothing is lost:
# the work is done once the fence is lifted. A fence a maintenance command takes for itself
# names its process and lapses if that process dies; an operator's window (`explicit`) stays
# until it is ended.
FENCE = "MAINTENANCE_FENCE.json"
FENCED_LOCKS = frozenset({"fold", "mechanisms", "history", "shared_facts", "history-exclusions"})
_HELD_FENCES = set()


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (OSError, ValueError, TypeError):
        return True
    return True


def fence_of(base):
    """The fence document governing directory `base` (its own or an ancestor's), else None."""
    d = os.path.abspath(base)
    while True:
        fp = os.path.join(d, FENCE)
        if os.path.isfile(fp):
            try:
                with open(fp, encoding="utf-8") as fh:
                    doc = json.load(fh)
            except (OSError, ValueError):
                doc = {"token": "", "explicit": True}     # unreadable: honored, never lapses
            return doc if isinstance(doc, dict) else {"token": "", "explicit": True}
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _fence_live(doc):
    return bool(doc) and (doc.get("explicit") or _pid_alive(doc.get("pid")))


def fenced(base):
    """Is `base` inside a maintenance window this process does not hold?"""
    doc = fence_of(base)
    if not _fence_live(doc):
        return False
    token = doc.get("token") or ""
    return not (token and (token in _HELD_FENCES
                           or os.environ.get("TE_MAINTENANCE_TOKEN") == token))


def begin_maintenance(roots, explicit=False):
    """Fence every directory of `roots` for this process. Returns the token, or None when a
    live fence another process took for itself is in the way. Under an operator's window
    (explicit fences on every root) the maintenance commands join it."""
    import secrets
    roots = [os.path.abspath(r) for r in roots if r]
    docs = [fence_of(r) for r in roots]
    live = [d for d in docs if _fence_live(d)]
    if live:
        tokens = {d.get("token") for d in live}
        if len(live) == len(roots) and len(tokens) == 1 and all(d.get("explicit") for d in live):
            token = tokens.pop()
            _HELD_FENCES.add(token)
            return token
        if not all((d.get("token") in _HELD_FENCES) for d in live):
            return None
    token = secrets.token_hex(16)
    doc = {"token": token, "pid": os.getpid(), "at": time.time(), "explicit": bool(explicit)}
    _HELD_FENCES.add(token)
    for r in roots:
        os.makedirs(r, exist_ok=True)
        Store(r).write(FENCE, doc)
    return token


def end_maintenance(roots, token, operator=False):
    """Lift the fences `token` placed on `roots`. An operator's window (`explicit`) is left in
    place unless this process opened it, or `operator` ends it."""
    for r in roots:
        if not r:
            continue
        fp = os.path.join(os.path.abspath(r), FENCE)
        try:
            with open(fp, encoding="utf-8") as fh:
                doc = json.load(fh)
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and doc.get("token") == token and (
                not doc.get("explicit") or operator or doc.get("pid") == os.getpid()):
            try:
                os.remove(fp)
            except OSError:
                pass
    _HELD_FENCES.discard(token)
# Seconds slept between tries on Windows: about 0.4 s in all before giving up.
_REPLACE_BACKOFF = (0.01, 0.02, 0.05, 0.1, 0.2)


def _try_lock(fh):
    """Take an exclusive lock on `fh` without blocking; raise OSError when it is held."""
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    else:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)


def _unlock(fh):
    if fcntl is not None:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    else:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def _retrying(call):
    """`call()`, retried briefly on Windows, where a file another process holds or is replacing
    raises PermissionError (a hook reading it, an indexer, antivirus). POSIX renames over an
    open file, so there it is one call."""
    if _WINDOWS:
        for delay in _REPLACE_BACKOFF:
            try:
                return call()
            except PermissionError:
                time.sleep(delay)
    return call()


def _replace(src, dst):
    return _retrying(lambda: os.replace(src, dst))


class Store:
    """One directory of JSON documents and JSONL logs."""

    def __init__(self, base):
        self.base = os.path.abspath(base)

    def path(self, *parts):
        return os.path.join(self.base, *parts)

    def ensure(self, *parts):
        d = self.path(*parts)
        os.makedirs(d, exist_ok=True)
        return d

    def read(self, name, default=None):
        """The document, or `default` when it is missing or is not JSON. Any other failure is
        raised: taken for a missing document, a file another process has open would read as an
        empty state, and the caller's next write would replace the real one with it."""
        def load():
            with open(self.path(name), encoding="utf-8") as fh:
                return json.load(fh)
        try:
            return _retrying(load)
        except (FileNotFoundError, ValueError):
            return default

    def write(self, name, obj):
        target = self.path(name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = f"{target}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(obj, fh, indent=2, sort_keys=True)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            _replace(tmp, target)
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
        return target

    def append(self, name, record):
        target = self.path(name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        line = json.dumps(record, sort_keys=True) + "\n"
        lock_name = os.path.basename(name)[:-6] if name.endswith(".jsonl") else ""
        lock = self.locked(lock_name) if lock_name else contextlib.nullcontext(True)
        with lock as got:
            if not got:
                raise OSError(f"could not lock {name}")
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    try:
                        fh.seek(0, os.SEEK_END)
                        fh.write(line)
                        fh.flush()
                    finally:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                else:
                    fh.write(line)
                    fh.flush()

    def upsert_jsonl(self, name, record, key_fields):
        """Atomically replace matching JSONL records with `record`, preserving other raw lines."""
        lock_name = os.path.basename(name)[:-6] if name.endswith(".jsonl") else ""
        if not lock_name or not key_fields:
            raise ValueError("upsert_jsonl requires a JSONL file and key fields")
        if any(key not in record for key in key_fields):
            raise ValueError("upsert record is missing a key field")
        target = self.path(name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        encoded = json.dumps(record, sort_keys=True) + "\n"
        with self.locked(lock_name) as got:
            if not got:
                raise OSError(f"could not lock {name}")
            lines = []
            replaced = False
            try:
                with open(target, encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            current = json.loads(line)
                        except ValueError:
                            lines.append(line)
                            continue
                        matches = (isinstance(current, dict)
                                   and all(current.get(key) == record[key] for key in key_fields))
                        if matches:
                            if not replaced:
                                lines.append(encoded)
                                replaced = True
                        else:
                            lines.append(line)
            except FileNotFoundError:
                pass
            content = "".join(lines)
            if content and not content.endswith("\n"):
                content += "\n"
            if not replaced:
                content += encoded
            tmp = f"{target}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(content)
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                _replace(tmp, target)
            finally:
                try:
                    os.unlink(tmp)
                except FileNotFoundError:
                    pass
        return target

    def cleanup_stale_temps(self, max_age_s=3600):
        """Remove orphaned `.tmp` files older than `max_age_s` whose owning PID is dead."""
        removed = 0
        now = time.time()
        if not os.path.isdir(self.base):
            return 0
        for top, _, files in os.walk(self.base):
            for fname in files:
                if not fname.endswith(".tmp"):
                    continue
                path = os.path.join(top, fname)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                if now - st.st_mtime < max_age_s:
                    continue
                parts = fname.rsplit(".", 3)
                pid = int(parts[-3]) if len(parts) >= 4 and parts[-3].isdigit() else None
                if pid is not None and os.name != "nt":
                    try:
                        os.kill(pid, 0)
                        continue  # owning process is still alive
                    except ProcessLookupError:
                        pass
                    except OSError:
                        continue
                try:
                    os.unlink(path)
                    removed += 1
                except OSError:
                    pass
        return removed

    def read_lines(self, name, limit=None):
        """Object records of a JSONL log, oldest first; the last `limit` when given."""
        out = []
        try:
            with open(self.path(name), encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(rec, dict):
                        out.append(rec)
        except OSError:
            return []
        return out[-limit:] if limit else out

    @contextlib.contextmanager
    def locked(self, name="state", timeout=10.0):
        """Exclusive lock over `name` for the duration of the block; yields whether it was taken.

        Polls a non-blocking flock rather than blocking outright, so a stuck holder costs at most
        `timeout` seconds -- a hook must never hang the agent, and a hook's caller proceeds
        either way. A caller that must not run unlocked (the fold) checks the yielded flag."""
        os.makedirs(self.base, exist_ok=True)
        if fcntl is None and msvcrt is None:
            yield True
            return
        fh = open(self.path(f".{name}.lock"), "a+", encoding="utf-8")
        got = False
        deadline = time.time() + timeout
        try:
            while True:
                try:
                    _try_lock(fh)
                    got = True
                    break
                except OSError:
                    if time.time() >= deadline:
                        break
                    time.sleep(0.05)
            if got and name in FENCED_LOCKS and fenced(self.base):
                # Checked under the lock: a maintenance window opened while waiting for it.
                _unlock(fh)
                got = False
            yield got
        finally:
            if got:
                _unlock(fh)
            fh.close()
