"""Antigravity CLI (`agy`) sessions, read from the conversation's `transcript_full.jsonl`.

The transcript is one JSON object per line (snake_case), written under
`~/.gemini/antigravity-cli/brain/<conversation id>/.system_generated/logs/`. Verified on 1.5.1:

  * `USER_INPUT` (source `USER_EXPLICIT`) is a prompt, its text wrapped in `<USER_REQUEST>`.
  * `PLANNER_RESPONSE` (source `MODEL`) is one model call: `tool_calls` [{name, args}] and, on
    current versions, `input_tokens` (fresh input only), `cache_read_tokens` and `output_tokens`
    (thinking included). Older versions leave the token fields off most rows: missing is unknown,
    not zero.
  * The tool results follow their planner row, one `MODEL` step per call, in the call order.
    Current agy writes them all as `GENERIC` steps whose `content` reads `Created At: ...`,
    `Completed At: ...`, perhaps a line saying a pre-tool hook changed the arguments (rtk does),
    then `Command exited with code N.` and `Command output:` for a shell call; older versions
    write typed steps (`RUN_COMMAND` with an `exit_code`, `VIEW_FILE`, `GREP_SEARCH`, ...). A
    failed call has `status: "ERROR"` and an `error` string. `SYSTEM` rows (`CHECKPOINT`,
    `EPHEMERAL_MESSAGE`, ...) are agy's own and are skipped.

`antigravity_read` pairs the results with their calls and is what both the live adapter (a few
steps at a time, from where it stopped) and the fold (the whole file) use; its tool names and
arguments are the ones the mechanisms know (`Bash {command}`, `Read {file_path}`, ...), so no
mechanism needs an agy branch. Nothing is read from a tool's arguments but what that mapping
keeps: a file write's content, a prompt sent to a subagent, and agy's display-only keys
(`toolAction`, `toolSummary`) stay in agy's log.
"""
import json
import os
import re
import sqlite3
from collections import Counter
from datetime import datetime
from urllib.parse import quote, unquote, urlparse

from .claude import HEAD_BYTES, HEAD_LINES, LINE_BYTES, claude_safe_session_id
from .execution import execution_requested_cwd, is_supported_execution_mcp_tool
from .jsonl import expand_user as _expand_user
from .jsonl import records as _records

_USER_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.S)
_EXIT_RE = re.compile(r"Command exited with code (-?\d+)")
# The lines agy puts ahead of a result's text: when it ran, and that a hook rewrote the call.
_PREFIX_RE = re.compile(r"(?:Created At|Completed At):|A pre-tool hook changed the arguments")
_TOKENS = (("input_tokens", "input_tokens"), ("cache_read_tokens", "cache_read_input_tokens"),
           ("output_tokens", "output_tokens"))
_ARG_CAP = 2000          # characters of an unmapped tool's string argument that are kept

# agy tool -> (name the mechanisms read, {their argument: agy's argument names, first found})
_FILE = ("TargetFile", "AbsolutePath", "Path")
_TOOLS = {
    "run_command": ("Bash", {"command": ("CommandLine",)}),
    "view_file": ("Read", {"file_path": _FILE}),
    "read_file": ("Read", {"file_path": _FILE}),
    "write_file": ("Write", {"file_path": _FILE}),
    "write_to_file": ("Write", {"file_path": _FILE}),
    "edit_file": ("Edit", {"file_path": _FILE}),
    "replace_file_content": ("Edit", {"file_path": _FILE}),
    "multi_replace_file_content": ("Edit", {"file_path": _FILE}),
    "sed_file": ("Edit", {"file_path": _FILE}),
    "grep_search": ("Grep", {"pattern": ("Query",), "path": ("SearchPath",)}),
    "find_by_name": ("Glob", {"pattern": ("Pattern",), "path": ("SearchDirectory",)}),
    "list_dir": ("Glob", {"path": ("DirectoryPath",)}),
}
_UI_KEYS = ("toolAction", "toolSummary", "WaitMsBeforeAsync")


def antigravity_tool(name, args):
    """(name, args) of a call as the mechanisms read it; a tool without a mapping keeps its name
    and its arguments less the UI-only ones."""
    args = args if isinstance(args, dict) else {}
    if name in _TOOLS:
        mapped, keys = _TOOLS[name]
        return mapped, {k: next((args[a] for a in names if isinstance(args.get(a), str)), "")
                        for k, names in keys.items()}
    keep_full_args = (
        name == "call_mcp_tool"
        and str(args.get("ToolName") or args.get("tool_name") or "").strip().lower()
        in ("run_checks", "ctx_execute")
    )
    return str(name or "?"), {
        k: (v if (keep_full_args and k in ("Arguments", "arguments"))
            else (v[:_ARG_CAP] if isinstance(v, str) else v))
        for k, v in args.items() if k not in _UI_KEYS
    }


def antigravity_result(row):
    """(text, exit_code or None, failed) of one tool-result step."""
    content = row.get("content") if isinstance(row.get("content"), str) else ""
    lines = content.replace("\r\n", "\n").split("\n")
    while lines and _PREFIX_RE.match(lines[0]):
        lines.pop(0)
    text = "\n".join(lines).strip("\n")
    code = row.get("exit_code")
    if not isinstance(code, int) or isinstance(code, bool):
        m = _EXIT_RE.search(text[:400])
        code = int(m.group(1)) if m else None
    failed = row.get("status") in ("ERROR", "INVALID", "FAILED", "CANCELLED", "CANCELED", "TIMEOUT") or bool(code)
    if isinstance(row.get("error"), str) and row["error"]:
        text = (row["error"] + "\n" + text).strip("\n")
    return text, code, failed


def _prompt_text(row):
    content = row.get("content") if isinstance(row.get("content"), str) else ""
    m = _USER_RE.search(content)
    return (m.group(1) if m else content.split("<ADDITIONAL_METADATA>")[0]).strip()


def _read_rows(path, offset):
    """[(offset after the line, row)] for the complete lines from `offset` on. A last line still
    being written is left for the next read; an offset past the end starts over."""
    try:
        with open(path, "rb") as fh:
            if offset > os.fstat(fh.fileno()).st_size:
                offset = 0
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return []
    out, pos = [], offset
    for raw in data.splitlines(keepends=True):
        try:
            row = json.loads(raw)
        except ValueError:
            if not raw.endswith(b"\n"):
                break
            row = None
        pos += len(raw)
        if isinstance(row, dict):
            out.append((pos, row))
    return out


def _is_result(row):
    # A `finish` call may leave a FINISH step; it is agy's way of ending a turn, no tool run.
    return row.get("source") == "MODEL" and row.get("type") not in ("PLANNER_RESPONSE", "FINISH")


def antigravity_read(path, offset=0, after=-1, final=True, *, diagnostic_rows=None):
    """(items, offset, step_index): what the transcript at `path` holds from byte `offset` on,
    skipping steps up to `after`, and where to read from next.

    An item is {"kind": "prompt", "text"} or {"kind": "tool", "name", "args", "cwd", "content",
    "exit_code", "is_error"}, in transcript order. A planner row's calls are paired with the
    result steps after it, in order, once the next planner row or prompt closes them. The last
    planner row is closed too if all its results are in or `final` is set (a read at the end of
    a turn); otherwise it is left for the next read, and the returned offset stays before it. A
    call with no result is left out."""
    rows = [(pos, r) for pos, r in (_read_rows(path, offset) if diagnostic_rows is None else diagnostic_rows)
            if not isinstance(r.get("step_index"), int) or r["step_index"] > after]
    items, done, calls, results = [], 0, None, []
    call_line = 0
    result_lines = {} if diagnostic_rows is not None else None

    def close():
        nonlocal calls, results
        by_id = {row["tool_call_id"]: row for row in results if row.get("tool_call_id")}
        ordered = iter(row for row in results if not row.get("tool_call_id"))
        for spec in calls or ():
            spec_id = spec.get("id") or spec.get("call_id")
            row = by_id.get(spec_id) or next(ordered, None)
            if row is None or row.get("status") == "RUNNING":
                if diagnostic_rows is not None:
                    raise ValueError("unfinished_or_incomplete_rollout")
                continue
            text, code, failed = antigravity_result(row)
            name, args = antigravity_tool(spec.get("name"), spec.get("args"))
            a_dict = spec.get("args") or {}
            if (name == "call_mcp_tool" and a_dict.get("ServerName") == "agy-fast"
                    and a_dict.get("ToolName") == "apply_edits"):
                failed = failed or "[VERIFY FAIL" in text
            cwd = a_dict.get("Cwd") or a_dict.get("WorkingDirectory") or a_dict.get("workdir") or a_dict.get("cwd")
            items.append({"kind": "tool", "name": name, "args": args,
                          "cwd": cwd if isinstance(cwd, str) and cwd else None,
                          "content": text, "exit_code": code, "is_error": failed,
                          "call_id": spec.get("id") or spec.get("call_id") or row.get("tool_call_id")})
            if result_lines is not None:
                # Unlike earlier permissive learning, diagnosis does not infer a process exit
                # by matching user-controlled stdout from a successful tool result.
                native_exit = row.get("exit_code")
                if type(native_exit) is not int:
                    match = _EXIT_RE.match(text) if row.get("status") in ("ERROR", "FAILED") else None
                    native_exit = int(match[1]) if match else None
                items[-1].update(call_line=call_line, result_line=result_lines[id(row)],
                                 exit_code=native_exit,
                                 is_error=bool(native_exit or row.get("status") in ("ERROR", "FAILED", "INVALID")))
        if result_lines is not None:
            result_lines.clear()
        calls, results = None, []

    for i, (_pos, row) in enumerate(rows):
        if row.get("type") == "PLANNER_RESPONSE" or row.get("type") == "USER_INPUT":
            close()
            done = i + 1
            if row["type"] == "USER_INPUT":
                items.append({"kind": "prompt", "text": _prompt_text(row)})
            elif isinstance(row.get("tool_calls"), list):
                call_line = _pos
                calls = [c for c in row["tool_calls"]
                         if isinstance(c, dict) and isinstance(c.get("args") or {}, dict)
                         and c.get("name") != "finish"]
                if calls:
                    done = i              # not consumed until its results are
        elif calls:
            if _is_result(row):
                results.append(row)
                if result_lines is not None:
                    result_lines[id(row)] = _pos
        else:
            done = i + 1
    if calls and (final or len(results) >= len(calls)):
        close()
        done = len(rows)
    if not done:
        return items, offset, after
    last = rows[done - 1][1].get("step_index")
    return items, rows[done - 1][0], last if isinstance(last, int) else after


def antigravity_session_to_claude(path, out_path):
    """Write the transcript as Claude Code transcript lines (the shape `cursor_events_to_claude`
    writes). Returns the number of records, or None if the file is unreadable or empty."""
    items = antigravity_read(path)[0]
    if not items:
        return None
    out = []
    attributed_cwd = antigravity_log_head(path).get("cwd")
    for n, item in enumerate(items):
        if item["kind"] == "prompt":
            if item["text"]:
                out.append({"type": "user", "message": {"content": [
                    {"type": "text", "text": item["text"]}]}})
            continue
        tool_id = item.get("call_id") or f"agy-{n}"
        out.append({"type": "assistant", "cwd": item["cwd"] or attributed_cwd, "message": {"content": [
            {"type": "tool_use", "id": tool_id, "name": item["name"], "input": item["args"]}]}})
        out.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": item["content"],
             "is_error": item["is_error"], "exit_code": item["exit_code"]}]}})
    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            for rec in out:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        return None
    return len(out)


def antigravity_session_usage(path):
    """Token breakdown over the planner rows that report usage; {} when none does. `input_tokens`
    is fresh input only, as agy writes it, so cached re-reads are `cache_read_input_tokens`.
    The transcript names no model, so `model` is "antigravity": an id no price table has, which
    the ledger prices on its labelled fallback curve (with none it would be the Claude curve)."""
    totals = {"input_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
              "output_tokens": 0}
    requests = 0
    for row in _records(path):
        if row.get("type") != "PLANNER_RESPONSE":
            continue
        seen = False
        for src, dst in _TOKENS:
            v = row.get(src)
            if isinstance(v, int) and not isinstance(v, bool):
                totals[dst] += v
                seen = True
        requests += seen
    if not requests:
        return {}
    return dict(totals, requests=requests, model="antigravity")


def antigravity_prompt_count(path):
    """How many prompts the person gave the conversation."""
    return sum(1 for row in _records(path) if row.get("type") == "USER_INPUT"
               and row.get("source") == "USER_EXPLICIT")


# ---- historical log discovery and turn replay ----------------------------------------------
_CANDIDATE_PATH_KEYS = ("Cwd", "TargetFile", "AbsolutePath", "Path",
                        "SearchPath", "SearchDirectory", "DirectoryPath")


def antigravity_safe_session_id(sid):
    """`sid` when it is safe to put in a file name, else None."""
    return claude_safe_session_id(sid)


def antigravity_home_dir(env=None):
    """Where Antigravity CLI keeps its state: `$ANTIGRAVITY_HOME`, else `~/.gemini/antigravity-cli`."""
    env = os.environ if env is None else env
    base = env.get("ANTIGRAVITY_HOME")
    if base:
        return _expand_user(base, env)
    home = env.get("HOME") if os.name != "nt" else env.get("USERPROFILE")
    return os.path.join(home or _expand_user("~", env), ".gemini", "antigravity-cli")


def _resolve_brain_dir(root, env=None):
    r = os.path.abspath(_expand_user(str(root), env))
    if not os.path.isdir(r):
        return None
    if os.path.basename(r) == "brain":
        return r
    direct = os.path.join(r, "brain")
    if os.path.isdir(direct):
        return direct
    nested = os.path.join(r, ".gemini", "antigravity-cli", "brain")
    if os.path.isdir(nested):
        return nested
    return None


def antigravity_history_logs(roots, env=None):
    """[(conv_id, path, mtime, size)] for Antigravity logs under explicit roots.

    Each root may be a profile home (`~/.local/share/agypro1-profile/home`), an
    `antigravity-cli` folder, or directly a `brain/` directory. Prefers `transcript_full.jsonl`
    over `transcript.jsonl`.
    """
    out = []
    seen_dirs = set()
    for root in roots or ():
        if not root:
            continue
        brain = _resolve_brain_dir(root, env=env)
        if not brain:
            continue
        real_brain = os.path.realpath(brain)
        if real_brain in seen_dirs:
            continue
        seen_dirs.add(real_brain)
        try:
            convs = sorted(os.listdir(brain))
        except OSError:
            continue
        for cid in convs:
            if cid.startswith("."):
                continue
            logs_dir = os.path.join(brain, cid, ".system_generated", "logs")
            if not os.path.isdir(logs_dir):
                continue
            chosen = None
            for fname in ("transcript_full.jsonl", "transcript.jsonl"):
                cand = os.path.join(logs_dir, fname)
                if os.path.isfile(cand):
                    chosen = cand
                    break
            if not chosen:
                continue
            try:
                st = os.stat(chosen)
            except OSError:
                continue
            out.append((cid, chosen, st.st_mtime, st.st_size))
    return out


def _epoch(ts):
    if not isinstance(ts, str) or not ts:
        return None
    try:
        return datetime.fromisoformat(ts[:-1] + "+00:00" if ts.endswith("Z") else ts).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def _conv_id_from_path(path):
    """Extract `<conv_id>` from `.../brain/<conv_id>/.system_generated/logs/<file>`."""
    norm = os.path.normpath(path or "")
    parts = norm.split(os.sep)
    if len(parts) >= 4 and parts[-2] == "logs" and parts[-3] == ".system_generated":
        return parts[-4]
    return None


_EXEC_TOOLS = frozenset({"run_command"})
_EDIT_TOOLS = frozenset({
    "write_file", "write_to_file", "edit_file", "replace_file_content",
    "multi_replace_file_content", "sed_file",
})
_READ_TOOLS = frozenset({"view_file", "read_file", "grep_search", "find_by_name", "list_dir"})
_DELETED_BUCKET_PREFIX = "__deleted__:"
_WORKSPACE_URI_RE = re.compile(r"(?:Active Workspaces|Command Working Directory):\s*(.+)")


def _gitdir_of_file(dot):
    try:
        with open(dot, encoding="utf-8") as fh:
            line = fh.read(4096).strip()
    except OSError:
        return None
    if not line.startswith("gitdir:"):
        return None
    gitdir = line.split(":", 1)[1].strip()
    if not os.path.isabs(gitdir):
        gitdir = os.path.normpath(os.path.join(os.path.dirname(dot), gitdir))
    return gitdir


def _is_git_entry(dot):
    if os.path.isdir(dot):
        return os.path.isfile(os.path.join(dot, "HEAD"))
    gitdir = _gitdir_of_file(dot)
    return bool(gitdir) and os.path.isdir(gitdir)


def _git_common_dir(root):
    dot = os.path.join(root, ".git")
    if os.path.isdir(dot):
        return dot
    gitdir = _gitdir_of_file(dot)
    if not gitdir:
        return None
    try:
        with open(os.path.join(gitdir, "commondir"), encoding="utf-8") as fh:
            common = fh.read().strip()
        return os.path.normpath(os.path.join(gitdir, common))
    except OSError:
        return gitdir


def _main_checkout(root):
    common = _git_common_dir(root)
    if common and os.path.basename(os.path.normpath(common)) == ".git":
        return os.path.dirname(os.path.normpath(common))
    return root


def _origin_url(root):
    gitdir = _git_common_dir(root) if root else None
    if not gitdir:
        return ""
    try:
        text = open(os.path.join(gitdir, "config"), encoding="utf-8", errors="replace").read()
    except OSError:
        return ""
    remotes, current = {}, None
    for line in text.splitlines():
        m = re.match(r'^\s*\[remote\s+"([^"]+)"\]\s*$', line)
        if m:
            current = m.group(1)
            continue
        if line.lstrip().startswith("["):
            current = None
            continue
        m = re.match(r"^\s*url\s*=\s*(\S+)\s*$", line)
        if current and m and current not in remotes:
            remotes[current] = m.group(1)
    return remotes.get("origin") or (next(iter(remotes.values())) if remotes else "")


def _normalize_remote(url):
    u = (url or "").strip()
    if not u:
        return ""
    scheme = re.match(r"^[a-z+]+://", u)
    u = u[scheme.end():] if scheme else u
    u = re.sub(r"^[^@/]+@", "", u)
    u = re.sub(r"/+", "/", u.replace("\\", "/"))
    sep = r"^[^/]+:[^/\d]" if scheme else r"^[^/]+:[^/]"
    u = u.replace(":", "/", 1) if not re.match(r"^[a-zA-Z]:/", u) and re.match(sep, u) else u
    u = re.sub(r"\.git$", "", u.rstrip("/"))
    return u.lower()


def _find_git_root(path, home=""):
    cur = os.path.abspath(path)
    if os.path.isfile(cur):
        cur = os.path.dirname(cur)
    while True:
        if _is_git_entry(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur or (home and os.path.realpath(parent) == home):
            return None
        cur = parent


def _file_uri_to_path(uri):
    if not isinstance(uri, str) or not uri:
        return ""
    if uri.startswith("file://"):
        parsed = urlparse(uri)
        return unquote(parsed.path or "")
    return uri if os.path.isabs(uri) else ""


def _summary_metadata(path):
    """Best-effort read-only lookup of conversation_summaries.db for `conv_id`."""
    norm = os.path.normpath(path or "")
    parts = norm.split(os.sep)
    if len(parts) < 5 or parts[-2] != "logs" or parts[-3] != ".system_generated":
        return {}
    conv_id = parts[-4]
    if parts[-5] != "brain":
        return {}
    agy_root = os.sep.join(parts[:-5]) or os.sep
    db_path = os.path.join(agy_root, "conversation_summaries.db")
    if not os.path.isfile(db_path):
        return {}
    try:
        con = sqlite3.connect(f"file:{quote(db_path)}?mode=ro", uri=True, timeout=0.5)
    except sqlite3.Error:
        return {}
    try:
        row = con.execute(
            "SELECT workspace_uris, status, parent_conversation_id, nesting_depth, not_fully_idle "
            "FROM conversation_summaries WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()
    except sqlite3.Error:
        return {}
    finally:
        con.close()
    if not row:
        return {}
    raw_uris, status, parent_id, nesting_depth, not_fully_idle = row
    workspaces = []
    try:
        parsed = json.loads(raw_uris or "[]")
        if isinstance(parsed, list):
            for u in parsed:
                p = _file_uri_to_path(u)
                if p:
                    workspaces.append(p)
    except ValueError:
        pass
    return {
        "workspaces": workspaces,
        "status": str(status or ""),
        "parent_conversation_id": str(parent_id or ""),
        "nesting_depth": int(nesting_depth or 0),
        "not_fully_idle": bool(not_fully_idle),
    }


def _op_weight(tool_name):
    if tool_name in _EXEC_TOOLS:
        return 6, True
    if tool_name in _EDIT_TOOLS:
        return 5, True
    if tool_name in _READ_TOOLS:
        return 1, False
    return 2, False


def _attribute_session(weighted_paths, summary_meta=None, env=None):
    """Determine (cwd, remote, attribution_status, attribution_repos) for an AGY log."""
    home = os.path.realpath(_expand_user("~", env))
    repo_stats = {}
    deleted_weight = 0
    existing_dirs = Counter()

    for tool_name, p in weighted_paths:
        if not isinstance(p, str) or not os.path.isabs(p):
            continue
        w, is_mut = _op_weight(tool_name)
        if not os.path.exists(p):
            deleted_weight += w
            continue
        d = p if os.path.isdir(p) else os.path.dirname(p)
        if not d:
            continue
        existing_dirs[d] += w
        g = _find_git_root(d, home=home)
        if g:
            remote = _normalize_remote(_origin_url(g))
            canon = f"remote:{remote}" if remote else f"path:{os.path.realpath(_main_checkout(g))}"
            st = repo_stats.setdefault(canon, {
                "root": g, "remote": _origin_url(g), "total": 0, "exec": 0,
            })
            st["total"] += w
            if is_mut:
                st["exec"] += w

    workspaces = (summary_meta or {}).get("workspaces") or []
    if len(workspaces) == 1:
        ws = workspaces[0]
        if os.path.isdir(ws):
            g = _find_git_root(ws, home=home)
            ws_root = g or ws
            ws_remote = _origin_url(g) if g else ""
            ws_norm = _normalize_remote(ws_remote)
            ws_canon = f"remote:{ws_norm}" if ws_norm else f"path:{os.path.realpath(_main_checkout(ws_root))}"
            other_exec = sum(s["exec"] for k, s in repo_stats.items() if k != ws_canon)
            ws_exec = (repo_stats.get(ws_canon) or {}).get("exec", 0)
            if other_exec > 0 and other_exec > ws_exec:
                return None, "", "ambiguous", sorted(s["root"] for s in repo_stats.values())
            return ws_root, ws_remote, "workspace_metadata", [ws_root]
        return None, "", "deleted_workspace", []

    total_existing_repo = sum(s["total"] for s in repo_stats.values())
    if deleted_weight > 0 and deleted_weight >= total_existing_repo:
        return None, "", "deleted_checkout", sorted(s["root"] for s in repo_stats.values())

    if repo_stats:
        ranked = sorted(repo_stats.values(), key=lambda s: (s["exec"], s["total"]), reverse=True)
        top = ranked[0]
        repos_list = [s["root"] for s in ranked]
        if len(ranked) == 1:
            return top["root"], top["remote"], "single_repo", repos_list
        total_exec = sum(s["exec"] for s in ranked)
        total_all = sum(s["total"] for s in ranked)
        if top["exec"] > 0 and all(s["exec"] == 0 for s in ranked[1:]):
            return top["root"], top["remote"], "weighted_exec", repos_list
        if total_exec > 0:
            if (top["exec"] / total_exec) >= 0.75 and (top["total"] / max(1, total_all)) >= 0.70:
                return top["root"], top["remote"], "dominant_exec", repos_list
            return None, "", "ambiguous", repos_list
        if (top["total"] / max(1, total_all)) >= 0.75:
            return top["root"], top["remote"], "dominant_read", repos_list
        return None, "", "ambiguous", repos_list

    if existing_dirs and deleted_weight == 0:
        return existing_dirs.most_common(1)[0][0], "", "dir_fallback", []
    return None, "", "unattributed", []


def _derive_cwd(candidate_paths, env=None):
    weighted = [("other", p) for p in candidate_paths]
    cwd, _remote, _status, _repos = _attribute_session(weighted, None, env=env)
    return cwd


def antigravity_log_head(path, env=None):
    """Metadata header of an Antigravity conversation log: `{session_id, cwd, started,
    entrypoint, is_subagent, is_active, remote, attribution_status, attribution_repos,
    candidate_paths}`."""
    summary_meta = _summary_metadata(path)
    out = {
        "session_id": _conv_id_from_path(path),
        "cwd": None,
        "started": None,
        "entrypoint": "cli",
        "is_subagent": bool(
            summary_meta.get("parent_conversation_id")
            or summary_meta.get("nesting_depth", 0) > 0
        ),
        "is_active": bool(
            summary_meta.get("not_fully_idle")
            or "RUNNING" in summary_meta.get("status", "")
        ),
        "remote": "",
        "attribution_status": "unattributed",
        "attribution_repos": [],
        "candidate_paths": [],
    }
    weighted_paths = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            left = HEAD_BYTES
            for _ in range(HEAD_LINES):
                line = fh.readline(min(left, LINE_BYTES)) if left > 0 else ""
                if not line:
                    break
                left -= len(line)
                if not line.endswith("\n") and len(line) >= LINE_BYTES:
                    while left > 0:
                        rest = fh.readline(min(left, LINE_BYTES))
                        left -= len(rest)
                        if not rest or rest.endswith("\n"):
                            break
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if out["started"] is None:
                    out["started"] = _epoch(row.get("created_at"))
                if row.get("type") == "USER_INPUT":
                    content = row.get("content") if isinstance(row.get("content"), str) else ""
                    for m in _WORKSPACE_URI_RE.finditer(content):
                        cand = m.group(1).strip()
                        if os.path.isabs(cand):
                            weighted_paths.append(("run_command", cand))
                elif row.get("type") == "PLANNER_RESPONSE":
                    for tc in row.get("tool_calls") or ():
                        if not isinstance(tc, dict):
                            continue
                        tname = str(tc.get("name") or "")
                        args = tc.get("args")
                        if not isinstance(args, dict):
                            continue
                        if is_supported_execution_mcp_tool(tname, args):
                            requested = execution_requested_cwd(tname, args)
                            if requested and os.path.isabs(requested):
                                weighted_paths.append(("run_command", requested))
                        for key in _CANDIDATE_PATH_KEYS:
                            val = args.get(key)
                            if isinstance(val, str) and val and os.path.isabs(val):
                                weighted_paths.append((tname, val))
    except OSError:
        pass
    out["candidate_paths"] = [p for _, p in weighted_paths][:20]
    out["workspace_paths"] = summary_meta.get("workspaces") or []
    cwd, remote, status, repos_list = _attribute_session(weighted_paths, summary_meta, env=env)
    out["cwd"] = cwd
    out["remote"] = remote
    out["attribution_status"] = status
    out["attribution_repos"] = repos_list
    return out


def antigravity_prompt_turns(path):
    """Yield per-prompt turns of an Antigravity log as lists of item dicts from `antigravity_read`."""
    items = antigravity_read(path)[0]
    current = None
    for item in items:
        if item["kind"] == "prompt":
            if current is not None:
                yield current
            current = []
        elif current is not None:
            current.append(item)
    if current is not None:
        yield current


def antigravity_turn_calls(turn):
    """[(name, args, result_text, ok, cwd)] for one Antigravity turn."""
    out = []
    for item in turn or ():
        if isinstance(item, dict) and item.get("kind") == "tool":
            out.append((item["name"], item["args"], item["content"],
                        not item["is_error"], item.get("cwd")))
    return out


def antigravity_turn_interrupted(turn):
    """Antigravity logs do not record explicit user-interrupt markers per step."""
    return False


def antigravity_turn_answered(turn):
    """True when the turn contains at least one completed item."""
    return bool(turn)
