"""Offline native call evidence. No tool output sidecars or providers are opened."""
import json
from pathlib import Path
import stat

from . import antigravity, claude
from .codex_diagnostics import DiagnosticCall, MAX_TRACE_BYTES


def _local_json(path):
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size > 1 << 20:
        raise ValueError("unreadable_session_metadata")
    with path.open("rb") as stream:
        value = json.loads(stream.read((1 << 20) + 1))
    if not isinstance(value, dict):
        raise ValueError("unreadable_session_metadata")
    return value


def freehand_head(path):
    root = Path(path).parents[1]
    meta = _local_json(root / "session.json")
    cwd = meta.get("cwd")
    cfg = _local_json(root / "config.json")
    if not isinstance(cwd, str) or cfg.get("workdir") != cwd:
        raise ValueError("unattributed_freehand_workspace")
    return {"session_id": meta.get("id"), "cwd": cwd}


def _rows(path):
    with open(path, "rb") as stream:
        raw = stream.read(MAX_TRACE_BYTES + 1)
    if len(raw) > MAX_TRACE_BYTES:
        raise ValueError("trace_too_large")
    if not raw.endswith(b"\n"):
        raise ValueError("unfinished_or_incomplete_rollout")
    for i, line in enumerate(raw.splitlines(), 1):
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("malformed_rollout")
            yield i, value


def claude_diagnostic_calls(path, head):
    tool_calls, turn = {}, 0
    conversation = None
    for line, row in _rows(path):
        if row.get("isSidechain") or row.get("type") not in claude.CONVERSATION:
            continue
        if row.get("sessionId") not in (None, head["session_id"]):
            raise ValueError("mixed_session_ids")
        if claude._is_prompt(row) or claude._is_notification(row):
            turn += 1
        if not turn:
            continue
        conversation = row
        message = row.get("message") or {}
        blocks = message.get("content")
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "tool_use" and row.get("type") == "assistant":
                cid, name, args = block.get("id"), block.get("name"), block.get("input")
                if isinstance(cid, str) and isinstance(name, str) and isinstance(args, dict):
                    tool_calls.setdefault(cid, DiagnosticCall(
                        line, turn, row.get("cwd") or head["cwd"], name.lower(), args))
            elif kind == "tool_result" and row.get("type") == "user":
                call = tool_calls.get(block.get("tool_use_id"))
                if call and call.output is None:
                    text = block.get("content")
                    if isinstance(text, list):
                        text = "\n".join(b["text"] for b in text if isinstance(b, dict)
                                         and isinstance(b.get("text"), str))
                    call.output = text if isinstance(text, str) else ""
                    call.result_line = line
                    call.is_error = block.get("is_error") is True
                    code = block.get("exit_code")
                    if type(code) is int:
                        call.exit_code = code
    if (not conversation or (conversation.get("message") or {}).get("stop_reason") in (
            "tool_use", "max_tokens", "pause_turn")
            or not claude.claude_turn_answered([json.dumps(conversation)])
            or any(c.output is None for c in tool_calls.values())):
        raise ValueError("unfinished_or_incomplete_rollout")
    return list(tool_calls.values())


def antigravity_diagnostic_calls(path, head):
    rows = list(_rows(path))
    conversation = [row for _, row in rows if row.get("source") in ("MODEL", "USER_EXPLICIT")]
    last = conversation[-1] if conversation else {}
    if (head.get("is_active") or last.get("status") != "DONE" or not (
            last.get("type") == "FINISH" or (last.get("type") == "PLANNER_RESPONSE"
                                             and not last.get("tool_calls")
                                             and bool(last.get("content"))))):
        raise ValueError("unfinished_or_incomplete_rollout")
    items = antigravity.antigravity_read(path, diagnostic_rows=rows)[0]
    calls, turn = [], 0
    for item in items:
        if item["kind"] == "prompt":
            turn += 1
        elif turn:
            calls.append(DiagnosticCall(item["call_line"], turn, item["cwd"] or head["cwd"],
                                        item["name"].lower(), item["args"], item["content"],
                                        item["result_line"], item["exit_code"], is_error=item["is_error"]))
    return calls


def freehand_diagnostic_calls(path, head):
    root = Path(path).parents[1]
    state = root / ".state"
    if state.is_symlink():
        raise ValueError("unreadable_session_metadata")
    status = _local_json(state / "meta.json").get("status")
    if status not in ("idle", "done"):
        raise ValueError("unfinished_or_incomplete_rollout")
    calls, pending, ended = [], None, False
    turn = 0
    for line, row in _rows(path):
        kind = row.get("kind")
        if kind == "user" and not (row.get("context_only") or row.get("queued")):
            turn += 1
            ended = False
        elif kind == "tool_call":
            ended = False
            args = row.get("args")
            if isinstance(args, str):
                args = json.loads(args)
            tool = row.get("tool")
            pending = DiagnosticCall(line, turn, head["cwd"], tool, args) if (
                tool == "bash" and isinstance(args, dict)) else None
            # A tool with no explicit result is a boundary, not failure evidence.
            calls.append(pending or DiagnosticCall(line, turn, head["cwd"], "unknown", {}, "", line))
        elif kind in ("tool_result", "tool_error") and pending and row.get("tool") == "bash":
            code = row.get("exit_code")
            pending.exit_code = code if type(code) is int and not row.get("killed") else None
            pending.output, pending.result_line = "", line
            pending = None
        elif kind in ("finish", "turn_end", "interrupt", "assistant", "model_call"):
            ended = ((kind in ("finish", "turn_end") and row.get("status") in ("done", "replied"))
                     or (kind == "assistant" and status == "idle"))
    if not ended:
        raise ValueError("unfinished_or_incomplete_rollout")
    return [c if c.output is not None else DiagnosticCall(c.line, c.turn, c.cwd, "unknown", {}, "", c.line)
            for c in calls]
