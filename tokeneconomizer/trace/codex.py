"""Codex: the `exec --json` stream, and the rollout file an interactive session leaves.

`codex exec --json` emits one `item.completed` record per command or file change; those become
`shell` and `apply_patch` calls. The rollout (`~/.codex/sessions/.../rollout-*.jsonl`) wraps the
same item fields in `event_msg/item_completed` records with PascalCase item types, an argv list
for the command and a path-keyed map for changes; `codex_rollout_to_exec` rewrites it into exec
lines, after which every reader handles it as a harness stream. Usage comes from the rollout's
`token_count` events, converted as `te_harness.codex.row_usage` converts the exec stream's,
because Codex's `input_tokens` is the GRAND input total including both cache fields.

A compressed rollout (`.jsonl.zst`) cannot be read with the standard library; it is reported as
unreadable rather than half-read.
"""
import json
import ntpath
import os
import re
import shlex
from datetime import datetime

from .claude import HEAD_BYTES, HEAD_LINES, LINE_BYTES, claude_safe_session_id
from .execution import is_supported_execution_mcp_tool
from .jsonl import expand_user as _expand_user
from .jsonl import lines as _lines
from .jsonl import records as _records

_SHELL_PATCH_FILE_RE = re.compile(r"^\*\*\* (?:Update|Add|Delete) File:\s*(.+?)\s*$", re.M)
_SHELL_GIT_APPLY_PATH_RE = re.compile(r"^\+\+\+ b/(.+?)\s*$", re.M)


def _shell_patch_paths(command):
    """Paths touched by a patch applied through the shell, () when it is not one."""
    command = command or ""
    if "*** Begin Patch" in command:
        found = _SHELL_PATCH_FILE_RE.findall(command)
    elif re.search(r"\bgit\s+apply\b", command):
        found = _SHELL_GIT_APPLY_PATH_RE.findall(command)
    else:
        return ()
    return tuple(dict.fromkeys(p.strip() for p in found if p.strip()))


def _codex_mcp_name(item):
    raw_name = item.get("name")
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()
    server = str(item.get("server") or item.get("server_name") or "").strip()
    tool = str(item.get("tool") or item.get("tool_name") or "").strip()
    if server and tool:
        return f"mcp__{server}__{tool}"
    return ""


def _codex_mcp_args(item):
    raw = item.get("arguments")
    if raw is None:
        raw = item.get("args")
    if raw is None:
        raw = item.get("input")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.lstrip().startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return {}


def _codex_mcp_result(item):
    """Return `(text, transport_ok_or_None)` for a Codex `mcp_tool_call` item."""
    if item.get("error"):
        err = item.get("error")
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        return msg, False
    res = item.get("result")
    if res is None:
        res = item.get("output")
    is_err = None
    text = ""
    if isinstance(res, str) and res.lstrip().startswith("{"):
        try:
            parsed = json.loads(res)
            if isinstance(parsed, dict) and ("content" in parsed or "isError" in parsed or "is_error" in parsed):
                res = parsed
        except ValueError:
            pass
    if isinstance(res, dict):
        if isinstance(res.get("isError"), bool):
            is_err = res["isError"]
        elif isinstance(res.get("is_error"), bool):
            is_err = res["is_error"]
        content = res.get("content")
        if isinstance(content, list):
            text = "\n".join(x.get("text", "") for x in content if isinstance(x, dict))
        elif isinstance(content, str):
            text = content
        elif isinstance(res.get("output"), str):
            text = res["output"]
        elif isinstance(res.get("text"), str):
            text = res["text"]
    elif isinstance(res, list):
        text = "\n".join(x.get("text", "") for x in res if isinstance(x, dict))
    elif isinstance(res, str):
        text = res
    status = str(item.get("status") or "").lower()
    if is_err is not None:
        ok = not is_err
    elif status == "failed":
        ok = False
    else:
        ok = None
    return text, ok


def codex_exec_calls(lines, *, include_metadata=False):
    """Normalize Codex `exec --json` item events.

    Commands become `shell` calls with a `command` argument; file-change items become
    `apply_patch` calls carrying the changed paths. Supported execution MCP calls
    (`ctx_execute`, `run_checks`) keep their original MCP tool name and arguments.
    Agent messages are not tool calls."""
    out = []
    seen_ids = set()
    for line in lines:
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if not isinstance(ev, dict) or ev.get("type") != "item.completed":
            continue
        item = ev.get("item") or {}
        call_id = item.get("call_id") or item.get("id")
        if call_id:
            if call_id in seen_ids:
                continue
            seen_ids.add(call_id)
        start = len(out)
        cwd = item.get("cwd") or item.get("workdir")
        code = None
        kind = item.get("type")
        if kind == "command_execution":
            command = item.get("command") or ""
            output = item.get("aggregated_output") or ""
            try:
                code = int(item.get("exit_code"))
            except (TypeError, ValueError):
                pass
            ok = code == 0 if code is not None else None
            # A patch applied THROUGH THE SHELL (`apply_patch <<'PATCH' ... *** Begin
            # Patch`) is an edit as much as a native file_change item is; with some model
            # providers it is the only form the CLI emits. It is surfaced as the same
            # `apply_patch` call every reader already handles, so a provider change cannot
            # hide edits from them.
            paths = _shell_patch_paths(command)
            if paths and (ok or "Success." in output):
                out.append((
                    "apply_patch",
                    {"path": paths[0], "paths": list(paths), "changes": [],
                     "via": "shell"},
                    "",
                    True,
                ))
            cwd = item.get("cwd") or item.get("workdir")
            out.append(("shell", {"command": command, **({"cwd": cwd} if cwd else {})}, output, ok))
        elif kind == "file_change":
            changes = item.get("changes") or []
            paths = [c.get("path") for c in changes
                     if isinstance(c, dict) and c.get("path")]
            out.append((
                "apply_patch",
                {"path": paths[0] if paths else "", "paths": paths,
                 "changes": changes},
                "",
                item.get("status") == "completed",
            ))
        elif kind == "mcp_tool_call":
            tool_name = _codex_mcp_name(item)
            args = _codex_mcp_args(item)
            if tool_name and is_supported_execution_mcp_tool(tool_name, args):
                text, ok = _codex_mcp_result(item)
                out.append((tool_name, args, text, ok))
        if include_metadata:
            for index in range(start, len(out)):
                out[index] = (*out[index], cwd, call_id, code)
    return out


_ROLLOUT_ITEM_TYPES = {
    "CommandExecution": "command_execution",
    "FileChange": "file_change",
    "AgentMessage": "agent_message",
    "ImageView": "view_image",
    "Extension": "web_search",
    "McpToolCall": "mcp_tool_call",
    "CollabToolCall": "collab_tool_call",
}


def _command_text(command):
    if isinstance(command, list):
        script = _powershell_script(command)
        if script is not None:
            # Preserve the script verbatim; POSIX shell quoting hides it from envfacts.
            return script
        return shlex.join(str(c) for c in command)
    return str(command or "")


def _powershell_switch(arg, name, shortest):
    """Is `arg` PowerShell's `-<name>` switch? PowerShell takes any prefix of the name down to
    its shortest form (`-nop`, `-NoProf`, `-c`, `-Comm`), case-insensitively, after `-`, `--`
    or `/` (CommandLineParameterParser.MatchSwitch)."""
    key = arg.lower()
    if key.startswith("--"):
        key = key[2:]
    elif key[:1] in ("-", "/"):
        key = key[1:]
    else:
        return False
    return len(key) >= len(shortest) and name.startswith(key)


def _powershell_script(command):
    """The inline script of `pwsh`/`powershell [startup switches] -Command <script>`, else None.

    Only -NoLogo, -NoProfile, -NonInteractive and -ExecutionPolicy <policy> may come first: any
    other switch can start another mode (-File, -EncodedCommand), and that argv is left as it
    is. As PowerShell does, the words after -Command are joined with spaces, and `-Command -`
    (read the script from stdin) has no inline script."""
    if not command or ntpath.basename(str(command[0])).lower() not in {
            "pwsh", "pwsh.exe", "powershell", "powershell.exe"}:
        return None
    args = [str(a) for a in command[1:]]
    i = 0
    while i < len(args):
        arg = args[i]
        if _powershell_switch(arg, "command", "c"):
            rest = args[i + 1:]
            return " ".join(rest) if rest and rest[0] != "-" else None
        if any(_powershell_switch(arg, name, shortest) for name, shortest in (
                ("nologo", "nol"), ("noprofile", "nop"), ("noninteractive", "noni"))):
            i += 1
        elif (_powershell_switch(arg, "executionpolicy", "ex")
              or _powershell_switch(arg, "ep", "ep")) and (
                i + 1 < len(args) and args[i + 1][:1] not in ("-", "/", "")):
            i += 2
        else:
            return None
    return None


def rollout_item_to_exec(item):
    """One rollout item -> the `codex exec --json` item shape, or None to skip it."""
    kind = _ROLLOUT_ITEM_TYPES.get(item.get("type"), None)
    if kind is None:
        return None
    out = {"type": kind, "id": item.get("id")}
    if kind == "command_execution":
        out.update(command=_command_text(item.get("command")),
                   aggregated_output=item.get("aggregated_output")
                   or ((item.get("stdout") or "") + (item.get("stderr") or "")),
                   exit_code=item.get("exit_code"),
                   status=str(item.get("status") or "").lower() or "completed")
    elif kind == "file_change":
        changes = item.get("changes")
        if isinstance(changes, dict):
            changes = [dict({"path": p}, **({"kind": (v or {}).get("type")}
                                            if isinstance(v, dict) else {}))
                       for p, v in changes.items()]
        out.update(changes=changes or [],
                   status=str(item.get("status") or "").lower() or "completed")
    elif kind == "agent_message":
        content = item.get("content")
        if isinstance(content, list):
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
        out.update(text=content or "")
    else:
        out.update({k: v for k, v in item.items() if k not in ("type", "id")})
    return out


def codex_exec_cwds(lines):
    """Per-call `cwd` aligned with `codex_exec_calls(lines)`."""
    return [cwd for _, _, _, _, cwd, _, _ in codex_exec_calls(lines, include_metadata=True)]


def _rollout_records(lines):
    """Merge completed event items with correlated MCP results in hybrid logs."""
    items, response_lines = [], []
    thread, cwd = None, None
    for pos, line in enumerate(lines):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        kind = event.get("type")
        if kind in ("session_meta", "turn_context"):
            cwd = payload.get("cwd") or cwd
            if kind == "session_meta" and thread is None:
                thread = payload.get("id") or payload.get("session_id")
            response_lines.append((pos, event))
        elif kind == "response_item" and payload.get("type") in (
                "function_call", "custom_tool_call", "function_call_output", "custom_tool_call_output"):
            response_lines.append((pos, event))
        elif kind == "event_msg" and payload.get("type") == "item_completed":
            item = rollout_item_to_exec(payload.get("item") or {})
            if item is not None:
                if cwd and item.get("type") in ("command_execution", "mcp_tool_call") and not item.get("cwd"):
                    item["cwd"] = cwd
                items.append((pos, item))
    completed = {item.get("call_id") or item.get("id") for _, item in items}
    has_tools = any(item["type"] in ("command_execution", "file_change", "mcp_tool_call")
                    for _, item in items)
    for pos, item in _response_items_to_exec(response_lines):
        if item["id"] not in completed and (not has_tools or item["type"] == "mcp_tool_call"):
            items.append((pos, item))
    items.sort(key=lambda pair: pair[0])
    return thread, [item for _, item in items]


def codex_rollout_to_exec(rollout_path, out_path):
    """Rewrite a Codex rollout into `codex exec --json` lines."""
    if not rollout_path or rollout_path.endswith(".zst") or not os.path.exists(rollout_path):
        return None
    thread, items = _rollout_records(_lines(rollout_path))
    with open(out_path, "w", encoding="utf-8") as out:
        if thread:
            out.write(json.dumps({"type": "thread.started", "thread_id": thread}) + "\n")
        for item in items:
            out.write(json.dumps({"type": "item.completed", "item": item}) + "\n")
    return len(items)


_CODEX_SHELL_CALLS = frozenset({
    "bash", "shell", "exec_command", "local_shell", "unified_exec", "container.exec", "exec",
})
_RESP_EXIT_RE = re.compile(r"(?im)^(?:exit code|process exited with code|command exited with code)[:\s]+(-?\d+)")
_RESP_FAIL_RE = re.compile(r"(?im)^(?:script failed|command failed|execution failed)\b")


def _parse_resp_exit_code(out_text):
    if not out_text:
        return 0
    if out_text.lstrip().startswith("{"):
        try:
            obj = json.loads(out_text)
            meta = obj.get("metadata") if isinstance(obj, dict) else None
            if isinstance(meta, dict) and isinstance(meta.get("exit_code"), int):
                return int(meta["exit_code"])
        except ValueError:
            pass
    for chunk in (out_text[:1000], out_text[-1000:] if len(out_text) > 1000 else ""):
        if not chunk:
            continue
        m = _RESP_EXIT_RE.search(chunk)
        if m:
            return int(m.group(1))
    if _RESP_FAIL_RE.search(out_text[:1000]) or _RESP_FAIL_RE.search(out_text[-1000:]):
        return 1
    return 0


def _response_items_to_exec(lines):
    """Pair completed `response_item` tool calls with their outputs for older/hybrid rollouts."""
    calls, order, outputs = {}, [], {}
    cwd = None
    for pos, ev in lines:
        p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        if ev.get("type") in ("session_meta", "turn_context"):
            cwd = p.get("cwd") or cwd
        if ev.get("type") != "response_item":
            continue
        ptype = p.get("type")
        cid = p.get("call_id") or p.get("id")
        if not cid:
            continue
        if ptype in ("function_call", "custom_tool_call") and cid not in calls:
            calls[cid] = (pos, p, cwd)
            order.append(cid)
        elif ptype in ("function_call_output", "custom_tool_call_output") and cid not in outputs:
            out = p.get("output")
            if isinstance(out, list):
                out = "\n".join(x.get("text", "") for x in out if isinstance(x, dict))
            outputs[cid] = out if isinstance(out, str) else ""
    items = []
    for cid in order:
        if cid not in outputs:
            continue
        pos, p, default_cwd = calls[cid]
        name = str(p.get("name") or "").lower()
        raw_args = p.get("arguments") if p.get("type") == "function_call" else p.get("input")
        args = {}
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args = parsed
            except ValueError:
                args = {"input": raw_args}
        out_text = outputs[cid]
        if name in _CODEX_SHELL_CALLS:
            cmd = _command_text(args.get("command", args.get("cmd", "")))
            code = _parse_resp_exit_code(out_text)
            cwd = args.get("workdir") or args.get("cwd") or default_cwd
            item = {
                "type": "command_execution", "id": cid, "command": cmd,
                "aggregated_output": out_text, "exit_code": code, "status": "completed",
            }
            if isinstance(cwd, str) and cwd:
                item["cwd"] = cwd
            items.append((pos, item))
        elif name == "apply_patch":
            patch = next((v for v in (args.get("input"), args.get("patch"), raw_args)
                          if isinstance(v, str)), "")
            paths = _SHELL_PATCH_FILE_RE.findall(patch)
            items.append((pos, {
                "type": "file_change", "id": cid,
                "changes": [{"path": pt, "kind": "update"} for pt in paths],
                "status": "completed",
            }))
        elif is_supported_execution_mcp_tool(str(p.get("name") or ""), args):
            cwd = default_cwd
            item = {
                "type": "mcp_tool_call", "id": cid, "name": str(p.get("name") or ""),
                "arguments": args, "output": out_text, "status": "completed",
            }
            if isinstance(cwd, str) and cwd:
                item["cwd"] = cwd
            items.append((pos, item))
    return items


def codex_capability_trace(rollout_path, out_path):
    """The exec-stream lines `toolprune.codex.inspect_usage` reads, for a rollout.

    `codex_rollout_to_exec` keeps the items the other mechanisms read; capability evidence
    also needs the model's own tool calls. In code mode every call is one `exec` custom tool
    whose input calls `tools.<name>(...)` -- `tools.view_image(`, `tools.spawn_agent(` -- and
    those ride in `response_item` records, which are added here as `custom_tool_call` /
    `function_call` items, the shape `toolprune.codex._item_capabilities` parses. Returns the number
    of items written, or None when the rollout cannot be read."""
    n = codex_rollout_to_exec(rollout_path, out_path)
    if n is None:
        return None
    with open(out_path, "a", encoding="utf-8") as out:
        for line in _lines(rollout_path):
            if '"response_item"' not in line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            if ev.get("type") != "response_item" or p.get("type") not in (
                    "custom_tool_call", "function_call"):
                continue
            item = {"type": p.get("type"), "name": p.get("name"),
                    "id": p.get("call_id") or p.get("id"),
                    "status": str(p.get("status") or "completed").lower()}
            item["input" if p.get("type") == "custom_tool_call" else "arguments"] = (
                p.get("input") if p.get("type") == "custom_tool_call" else p.get("arguments"))
            out.write(json.dumps({"type": "item.completed", "item": item}) + "\n")
            n += 1
    return n


def codex_prompt_count(rollout_path):
    """How many prompts a Codex session ran: one turn each (`_turn_starts`)."""
    starts = _turn_starts(rollout_path)
    return sum(1 for d in _records(rollout_path) if starts(d))


def _turn_starts(rollout_path):
    """What opens a turn in this rollout: its `task_started` events (0.163.0), or where it has
    none, its `turn_context` records."""
    def started(d):
        return (d.get("type") == "event_msg"
                and (d.get("payload") or {}).get("type") == "task_started")
    if any(started(d) for d in _records(rollout_path)):
        return started
    return lambda d: d.get("type") == "turn_context"



def codex_session_meta(rollout_path):
    """{cwd, model, cli_version} from a rollout's session_meta / turn_context records."""
    meta = {}
    for line in _lines(rollout_path):
        if '"session_meta"' not in line and '"turn_context"' not in line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        if ev.get("type") == "session_meta":
            meta.setdefault("cwd", p.get("cwd"))
            meta.setdefault("cli_version", p.get("cli_version"))
        elif ev.get("type") == "turn_context" and p.get("model"):
            meta["model"] = p.get("model")
    return meta


def codex_session_usage(rollout_path):
    """Token breakdown of a Codex session from its last cumulative `token_count`.

    Fresh input is the grand input total less both cache fields. Codex's `output_tokens` already
    holds the reasoning tokens (its `total_tokens` is input plus output, and its own "tokens used"
    adds nothing for reasoning), so output is taken as reported; `reasoning_output_tokens` is kept
    as information only."""
    total = None
    requests = 0
    for line in _lines(rollout_path):
        if '"token_count"' not in line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        if p.get("type") != "token_count":
            continue
        info = p.get("info") or {}
        if info.get("total_token_usage"):
            # Codex re-sends the totals it has when nothing new was used (a rate-limit snapshot,
            # the estimate after compaction); a model call always adds to them.
            if info["total_token_usage"] != total:
                requests += 1
            total = info["total_token_usage"]
    meta = codex_session_meta(rollout_path)
    if not total:
        return {"input_tokens": None, "cache_read_input_tokens": None,
                "cache_creation_input_tokens": None, "output_tokens": None,
                "requests": 0, "model": meta.get("model")}
    inp = int(total.get("input_tokens") or 0)
    cached = int(total.get("cached_input_tokens") or 0)
    cw = int(total.get("cache_write_input_tokens") or 0)
    reasoning = int(total.get("reasoning_output_tokens") or 0)
    return {"input_tokens": max(0, inp - cached - cw),
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": cw,
            "output_tokens": int(total.get("output_tokens") or 0),
            "reasoning_output_tokens": reasoning,
            "requests": requests, "model": meta.get("model")}


# ---- historical rollout discovery and turn replay -----------------------------------------
_CODEX_UUID_RE = re.compile(
    r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\.jsonl(?:\.zst)?$"
)


def codex_safe_session_id(sid):
    """`sid` when it is safe to put in a file name, else None."""
    return claude_safe_session_id(sid)


def codex_home_dir(env=None):
    """Where Codex keeps its sessions: `$CODEX_HOME`, else `~/.codex`."""
    env = os.environ if env is None else env
    base = env.get("CODEX_HOME")
    if base:
        return _expand_user(base, env)
    home = env.get("HOME") if os.name != "nt" else env.get("USERPROFILE")
    return os.path.join(home or _expand_user("~", env), ".codex")


def _codex_rollout_files(directory):
    out = []
    try:
        for top, dirs, files in os.walk(directory):
            dirs.sort()
            for name in sorted(files):
                if not name.startswith("rollout-"):
                    continue
                if not (name.endswith(".jsonl") or name.endswith(".jsonl.zst")):
                    continue
                path = os.path.join(top, name)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                if os.path.isfile(path):
                    out.append((path, st.st_mtime, st.st_size))
    except OSError:
        pass
    return out


def codex_history_logs(roots, env=None):
    """[(folder_kind, path, mtime, size)] for rollout files under explicit Codex roots.

    Each root may be a Codex profile home (containing `sessions/` and/or `archived_sessions/`),
    or directly a `sessions/` or `archived_sessions/` directory. Active `sessions/` are listed
    before `archived_sessions/` so active copies win during deduplication.
    """
    out = []
    seen_dirs = set()
    for root in roots or ():
        if not root:
            continue
        r = os.path.abspath(_expand_user(str(root), env))
        if not os.path.isdir(r):
            continue
        base = os.path.basename(r)
        if base in ("sessions", "archived_sessions"):
            candidates = [(base, r)]
        else:
            candidates = [
                ("sessions", os.path.join(r, "sessions")),
                ("archived_sessions", os.path.join(r, "archived_sessions")),
            ]
        for kind, subdir in candidates:
            if not os.path.isdir(subdir):
                continue
            real = os.path.realpath(subdir)
            if real in seen_dirs:
                continue
            seen_dirs.add(real)
            for path, mtime, size in _codex_rollout_files(subdir):
                out.append((kind, path, mtime, size))
    return out


def _epoch(ts):
    if not isinstance(ts, str) or not ts:
        return None
    try:
        return datetime.fromisoformat(ts[:-1] + "+00:00" if ts.endswith("Z") else ts).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def codex_filename_session_id(path):
    m = _CODEX_UUID_RE.search(os.path.basename(path or ""))
    return m.group(1) if m else None


def codex_log_head(path):
    """Metadata header of a Codex rollout: `{session_id, cwd, started, entrypoint, is_subagent,
    remote, branch, compressed}`."""
    out = {
        "session_id": codex_filename_session_id(path),
        "cwd": None,
        "started": None,
        "entrypoint": "",
        "is_subagent": False,
        "remote": "",
        "branch": "",
        "compressed": str(path or "").endswith(".zst"),
    }
    if out["compressed"]:
        return out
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
                    ev = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if out["started"] is None:
                    out["started"] = _epoch(ev.get("timestamp"))
                if ev.get("type") == "session_meta":
                    p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
                    sid = p.get("id") or p.get("session_id")
                    if isinstance(sid, str) and sid:
                        out["session_id"] = sid
                    if isinstance(p.get("cwd"), str) and p["cwd"]:
                        out["cwd"] = p["cwd"]
                    if out["started"] is None:
                        out["started"] = _epoch(p.get("timestamp"))
                    src = p.get("source")
                    orig = str(p.get("originator") or "")
                    if isinstance(src, dict) or p.get("parent_thread_id"):
                        out["is_subagent"] = True
                    if src == "exec" or orig == "codex_exec":
                        out["entrypoint"] = "sdk"
                    elif isinstance(src, str) and src:
                        out["entrypoint"] = src
                    elif orig:
                        out["entrypoint"] = orig
                    git_info = p.get("git")
                    if isinstance(git_info, dict):
                        if isinstance(git_info.get("repository_url"), str):
                            out["remote"] = git_info["repository_url"]
                        if isinstance(git_info.get("branch"), str):
                            out["branch"] = git_info["branch"]
                    break
    except OSError:
        pass
    return out


def codex_prompt_turns(rollout_path):
    """Yield each prompt-turn of a Codex rollout as a list of JSONL lines."""
    if not rollout_path or rollout_path.endswith(".zst") or not os.path.exists(rollout_path):
        return
    starts = _turn_starts(rollout_path)
    current = None
    for line in _lines(rollout_path):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if starts(ev):
            if current is not None:
                yield current
            current = [line]
        elif current is not None:
            current.append(line)
    if current is not None:
        yield current


def codex_turn_calls(turn_lines):
    """[(name, args, result_text, ok, cwd)] for one Codex rollout turn."""
    _, items = _rollout_records(turn_lines)
    lines = (json.dumps({"type": "item.completed", "item": item}) for item in items)
    return [record[:5] for record in codex_exec_calls(lines, include_metadata=True)]


def codex_turn_interrupted(turn_lines):
    """True when the turn carries a `turn_aborted` event."""
    for line in turn_lines:
        if '"turn_aborted"' not in line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if isinstance(ev, dict) and ev.get("type") == "event_msg":
            p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            if p.get("type") == "turn_aborted":
                return True
    return False


def codex_turn_answered(turn_lines):
    """True when the turn ended with `task_complete` or a final assistant message."""
    has_msg_at_end = False
    for line in turn_lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        p = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        if etype == "event_msg":
            ptype = p.get("type")
            if ptype == "task_complete":
                return True
            if ptype == "item_completed":
                it = (p.get("item") or {}).get("type")
                if it == "AgentMessage":
                    has_msg_at_end = True
                elif it in ("CommandExecution", "FileChange"):
                    has_msg_at_end = False
        elif etype == "response_item":
            ptype = p.get("type")
            if ptype in ("agent_message", "message") and p.get("role", "assistant") == "assistant":
                has_msg_at_end = True
            elif ptype in ("function_call", "custom_tool_call"):
                has_msg_at_end = False
    return has_msg_at_end
