"""Read native Codex response calls, including Code Mode polls lost in the exec conversion.

This path is for explicit offline diagnosis only. Never interpret tool input as code.
"""
import json
import os
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

MAX_TRACE_BYTES = 16 * 1024 * 1024


@dataclass
class DiagnosticCall:
    line: int
    turn: int
    cwd: str
    tool: str
    args: dict | str
    output: str | None = None
    result_line: int = 0
    exit_code: int | None = None
    commands: list = field(default_factory=list)
    is_error: bool | None = None


def diagnostic_calls(path):
    """Return calls in invocation order, paired by ID; require a completed last turn."""
    with open(path, "rb") as stream:
        raw = stream.read(MAX_TRACE_BYTES + 1)
    if len(raw) > MAX_TRACE_BYTES:
        raise ValueError("trace_too_large")
    calls, pending = {}, {}
    turn, cwd, complete = 0, "", False
    try:
        for line_num, line in enumerate(raw.splitlines(), 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict) or not isinstance(event.get("payload"), dict):
                continue
            kind, p = event.get("type"), event["payload"]
            if kind in ("session_meta", "turn_context") and isinstance(p.get("cwd"), str):
                cwd = p["cwd"]
            if kind == "event_msg":
                if p.get("type") == "task_started":
                    turn += 1
                    complete = False
                elif p.get("type") in ("turn_aborted", "task_complete"):
                    complete = p["type"] == "task_complete"
                elif p.get("type") == "item_completed" and len(pending) == 1:
                    call = next(iter(pending.values()))
                    item = p.get("item")
                    if (call.tool == "exec" and call.turn == turn and len(call.commands) < 32
                            and isinstance(item, dict) and item.get("type") == "CommandExecution"
                            and item.get("source") == "unified_exec_startup"):
                        workdir = item.get("cwd")
                        if isinstance(workdir, str) and workdir.startswith("file://"):
                            uri = urlsplit(workdir)
                            workdir = unquote(uri.path) if not uri.netloc else ""
                        argv = item.get("command")
                        command = (argv[2] if isinstance(argv, list) and len(argv) == 3
                                   and all(isinstance(a, str) for a in argv)
                                   and os.path.basename(argv[0]) in {"zsh", "bash", "sh"}
                                   and argv[1] in ("-c", "-lc") else None)
                        code = item.get("exit_code")
                        # Keep a barrier even for an unrecognized command.
                        call.commands.append((line_num, workdir, command, code))
            if kind != "response_item" or not isinstance(p.get("call_id"), str):
                continue
            cid, typ = p["call_id"], p.get("type")
            if typ in ("function_call", "custom_tool_call") and cid not in calls:
                complete = False
                args = p.get("input") if typ == "custom_tool_call" else p.get("arguments")
                if typ == "function_call" and isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        pass
                calls[cid] = DiagnosticCall(line_num, turn, cwd, str(p.get("name") or ""),
                                            args if isinstance(args, (str, dict)) else {})
                pending[cid] = calls[cid]
            elif typ in ("function_call_output", "custom_tool_call_output") and cid in calls:
                result = p.get("output")
                if isinstance(result, list) and all(
                        isinstance(x, dict) and isinstance(x.get("text"), str) for x in result):
                    result = "".join(x["text"] for x in result)
                if calls[cid].output is None and isinstance(result, str):
                    calls[cid].output = result
                    calls[cid].result_line = line_num
                    pending.pop(cid, None)
                    if not result.startswith("Script completed\n"):
                        calls[cid].commands.clear()
    except (ValueError, RecursionError):
        raise ValueError("malformed_rollout") from None
    if not complete or any(c.output is None for c in calls.values()):
        raise ValueError("unfinished_or_incomplete_rollout")
    return list(calls.values())
