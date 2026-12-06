"""Explicit, read-only admission for offline diagnosis. Never discover session files."""
import json
import stat
import sys
from pathlib import Path

from ..diagnostics.trajectory import diagnose, export_ir
from ..trace.codex_diagnostics import MAX_TRACE_BYTES, diagnostic_calls
from ..trace.native_diagnostics import (antigravity_diagnostic_calls, claude_diagnostic_calls,
                                        freehand_diagnostic_calls, freehand_head)
from . import history, hosts, paths, provenance
from .context import LiveContext

MAX_TRACES = 8
_RESERVED = {"held-out", ".held-out-restricted", "held_out", "benchmark-results",
             "external-efficiency-campaign"}


def _excluded_path(path, root, patterns):
    return (any(part.lower() in _RESERVED for target in (path, Path(root)) for part in target.parts)
            or history._is_excluded_path(str(path), root, patterns))


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class _Freehand(hosts.Host):
    # Deliberately not registered for hooks, history discovery, or state migration.
    name = "freehand"

    def log_head(self, path):
        return freehand_head(path)


def _admitted_calls(ctx, filenames, parse):
    if provenance.is_experimental(ctx.env):
        raise ValueError("experimental_session")
    policy = provenance.exclusions(ctx.root)
    if policy is None:
        raise ValueError("invalid_exclusion_manifest")
    if not provenance.allows_repository(policy, ctx.repo.key):
        raise ValueError("repository_outside_history_scope")
    patterns = [*ctx.config.history_exclude_patterns, *policy.get("paths", ())]
    seen = set()
    for filename in filenames:
        named = Path(filename).expanduser().absolute()
        if _excluded_path(named, ctx.repo.root, patterns):
            raise ValueError("excluded_path")
        if ctx.host.name == "freehand":
            named = named / "log" / "journal.jsonl"
            if named.is_symlink() or named.parent.is_symlink():
                raise ValueError("unreadable_session_metadata")
        path = named.resolve(strict=True)
        if _excluded_path(path, ctx.repo.root, patterns):
            raise ValueError("excluded_path")
        st = path.stat()
        if path.suffix != ".jsonl" or not stat.S_ISREG(st.st_mode):
            raise ValueError("expected_regular_jsonl_file")
        if st.st_size > MAX_TRACE_BYTES:
            raise ValueError("trace_too_large")
        head = ctx.host.log_head(str(path))
        sid, cwd = head.get("session_id"), head.get("cwd")
        if (not ctx.host.safe_session_id(sid) or not isinstance(cwd, str) or not Path(cwd).is_absolute()
                or head.get("is_subagent") or (ctx.host.name == "claude" and "subagents" in path.parts)):
            raise ValueError("unattributed_or_child_rollout")
        if _excluded_path(Path(cwd), ctx.repo.root, patterns):
            raise ValueError("excluded_path")
        if not Path(cwd).is_dir() or paths.repo_identity(cwd, ctx.env).key != ctx.repo.key:
            raise ValueError("other_repository")
        if reason := history.source_exclusion(ctx, str(path), sid, head=head, policy=policy,
                                              historical=True):
            raise ValueError(reason)
        if sid in seen:
            continue
        calls = parse(path, head)
        if _stamp(st) != _stamp(path.stat()):
            raise ValueError("trace_changed_during_analysis")
        seen.add(sid)
        yield calls


def run(args):
    readers = {"codex": (hosts.Codex, lambda p, _h: diagnostic_calls(p)),
               "claude": (hosts.ClaudeCode, claude_diagnostic_calls),
               "antigravity": (hosts.Antigravity, antigravity_diagnostic_calls),
               "freehand": (_Freehand, freehand_diagnostic_calls)}
    if args.freehand and args.host:
        print("te diagnose: choose either --freehand or --host", file=sys.stderr)
        return 2
    name = "freehand" if args.freehand else args.host or "codex"
    if name not in readers:
        print("te diagnose: no completed-trace reader for this host", file=sys.stderr)
        return 2
    adapter, parse = readers[name]
    if len(args.rollouts) > MAX_TRACES:
        print(f"te diagnose: select at most {MAX_TRACES} rollouts", file=sys.stderr)
        return 2
    try:
        ctx = LiveContext.build(adapter(), args.cwd, settle=False)
        reports = diagnose(_admitted_calls(ctx, args.rollouts, parse))
    except (OSError, RuntimeError, TypeError, AttributeError, KeyError):
        print("te diagnose: could not read the selected rollouts", file=sys.stderr)
        return 2
    except ValueError as exc:
        # JSON and paths can contain secrets. Report only fixed reason labels.
        reason = str(exc)
        if not reason.isascii() or not reason.replace("_", "").isalnum():
            reason = "malformed_rollout"
        print(f"te diagnose: {reason}", file=sys.stderr)
        return 2
    print(json.dumps(export_ir(reports) if args.agentrx_ir else {"sessions": reports}, indent=2))
    return 0
