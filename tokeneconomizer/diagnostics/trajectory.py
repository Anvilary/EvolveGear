"""Local invariants over completed native calls, with AgentRx-compatible evidence.

Indicators of overhead are not failure attribution. Only explicit invocation errors
map to an AgentRx failure category; no judge, dynamic code, or transcript text is exported.
"""
import json
import re
import shlex
from collections import defaultdict

from ..trace import is_supported_execution_mcp_tool, normalize_execution_call
from .agentrx_ir import validate_ir

_POLL_JS = re.compile(r'\s*text\(await tools\.write_stdin\(\{([^{}]{1,256})\}\)\)\s*;?\s*')
_SCRIPT = re.compile(r"^Script (completed|failed)\r?\nWall time [\d.]+ seconds?\r?\nOutput:\r?\n")
_RUNNING = re.compile(
    r"\A(?:Chunk ID: [\w-]+\r?\n)?Wall time: [\d.]+ seconds?\r?\n"
    r"Process running with session ID (\d{1,20})\r?\n"
    r"(?:Original token count: \d+\r?\n)?Output:\r?\n")
_CELL_RUNNING = re.compile(
    r"\AScript running with cell ID (\d{1,20})\r?\nWall time [\d.]+ seconds?\r?\nOutput:\r?\n")
_TRUNCATED = re.compile(r"^Warning: truncated output\b", re.M)
_PATCH = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: ([^\r\n]{1,240})$", re.M)
_PATCH_ERROR = re.compile(r"(?m)^apply_patch verification failed: Failed to find expected lines\b")
_INVALID = re.compile(
    r"^(?:invalid (?:argument(?:s)?|input|type|schema)\b|validation failed\b|"
    r"missing required (?:field|argument)\b|unknown field\b|SyntaxError:)", re.I)
_EXIT = re.compile(
    r"\A(?:Chunk ID: [\w-]+\r?\n)?(?:Wall time: [\d.]+ seconds?\r?\n)?"
    r"(?:Process exited with code|Exit code)[: ]+(-?\d{1,8})\b", re.I)
_SHELL = {"exec_command", "shell", "bash", "local_shell", "unified_exec"}
_SAFE_READ = re.compile(r"[A-Za-z0-9_./-]{1,240}")
_RANGE = re.compile(r"([1-9]\d{0,6}),([1-9]\d{0,6})p")
_SED = re.compile(r"sed -n ['\"]?([1-9]\d{0,6}),([1-9]\d{0,6})p['\"]? (?:-- )?([\w./-]{1,240})")
_MESSAGES = {
    "short_poll_streak": "Wait longer when collecting the result of a non-interactive check; keep verification.",
    "overlapping_read_batches": "Check whether the earlier output is visible before rereading; request only missing ranges in unchanged files.",
    "truncated_read_retry": "Request a smaller numbered slice or keep complete output in a local log.",
    "patch_context_retries": "Refresh the exact hunk context before retrying the patch.",
    "recurring_failure": "Investigate the repeated failure before retrying the same invocation.",
}


def _handle(value):
    return str(value) if type(value) in (str, int) and re.fullmatch(r"\d{1,20}", str(value)) else None


def _script_body(output, status):
    head = _SCRIPT.match(output)
    return output[head.end():] if head and head[1] == status else None


def _quiet_short_poll(call):
    tool, args, output = call.tool, call.args, call.output or ""
    if tool == "exec" and isinstance(args, str) and (match := _POLL_JS.fullmatch(args)):
        # Only a single literal call; never infer what arbitrary JavaScript did.
        fields = {}
        for field in match[1].split(","):
            name, sep, value = field.partition(":")
            name = name.strip()
            if not sep or name in fields or name not in (
                    "session_id", "chars", "yield_time_ms", "max_output_tokens"):
                return None
            try:
                fields[name] = json.loads(value.strip())
            except ValueError:
                return None
        tool, args = "write_stdin", fields
        body = _script_body(output, "completed")
        if body is None or len(body) > 2048:
            return None
        try:
            result = json.loads(body)
        except ValueError:
            return None
        if not isinstance(result, dict) or "exit_code" in result:
            return None
        handle, delta = _handle(result.get("session_id")), result.get("output")
    else:
        match = (_CELL_RUNNING.match(output) if tool == "wait" else
                 _RUNNING.match(output) if tool == "write_stdin" else None)
        if not match:
            return None
        handle, delta = match[1], output[match.end():]
    if not isinstance(args, dict):
        return None
    delay = args.get("yield_time_ms")
    field = "cell_id" if tool == "wait" else "session_id"
    if (handle and handle == _handle(args.get(field)) and args.get("chars", "") == ""
            and type(delay) is int and 0 < delay <= 2000
            and isinstance(delta, str) and len(delta.encode("utf-8", errors="replace")) < 200):
        return tool, handle, call.turn
    return None


def _read_range(call):
    """Only a single literal, read-only shell slice, not shell pipelines or JS batches."""
    if call.tool not in _SHELL or not isinstance(call.args, dict):
        return None
    command = call.args.get("cmd") or call.args.get("command") or ""
    match = _SED.fullmatch(command.strip()) if isinstance(command, str) else None
    if match:
        start, end = int(match[1]), int(match[2])
        if start <= end:
            return (call.args.get("workdir") or call.args.get("cwd") or call.cwd,
                    match[3], start, end)
    return None



def _batch_ranges(call):
    """Use native completed shell events, never JS. Unknown or mutating commands break a chain."""
    result = []
    for line, cwd, command, code in call.commands:
        if code not in (0, 1) or not cwd or not isinstance(command, str) or len(command) > 4000:
            return []
        # Avoid substitutions, writes, redirections and continuations. Quoted regexes containing
        # metacharacters may be skipped; this is deliberately not a shell interpreter.
        if any(c in command for c in ("$", "`", "\n", "<", ">")):
            return []
        try:
            lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
            lexer.whitespace_split = True
            words = list(lexer)
        except ValueError:
            return []
        # shlex doesn't retain whether a separator was quoted. The only recognized range
        # arguments have bounded numbers, and every segment must be independently read-only.
        part = []
        for word in (*words, ";"):
            if word not in (";", "|", "&&"):
                part.append(word)
                continue
            if not part:
                return []
            if part[0] == "sed":
                if len(part) != 4 or part[1] != "-n" or not _SAFE_READ.fullmatch(part[3]):
                    return []
                for r in part[2].split(";"):
                    if not (match := _RANGE.fullmatch(r)):
                        return []
                    lo, hi = map(int, match.groups())
                    if lo <= hi and code == 0:
                        result.append((line, cwd, part[3], lo, hi))
            elif (part[0] not in {"rg", "cat", "head", "tail", "ls"}
                  or any(arg.startswith(("--pre", "--hostname-bin", "--type-add", "--pager"))
                         or not arg.strip(";&|") for arg in part[1:])):
                return []
            part = []
    return result


def _overlaps(previous, current):
    for line, cwd, path, start, end in current:
        for old, pcwd, ppath, lo, hi in previous:
            if (cwd, path) != (pcwd, ppath):
                continue
            shared = min(end, hi) - max(start, lo) + 1
            if shared >= 20 and shared * 5 >= (end - start + 1) * 4:
                return old, line
    return ()


def _failed_patch(call):
    if not isinstance(call.args, str):
        return ()
    output = call.output or ""
    patch = call.args
    if call.tool == "exec" and patch.lstrip().startswith("text(await tools.apply_patch(`"):
        output = _script_body(output, "failed") or ""
        output = output.removeprefix("Script error:\n")
    elif call.tool != "apply_patch":
        return ()
    if _PATCH_ERROR.match(output):
        return tuple(sorted(set(_PATCH.findall(patch))))
    return ()


def _failure(call):
    """An exact comparable invocation, only when its result supplies explicit evidence."""
    if call.is_error is False:
        return None
    output, args, tool = call.output or "", call.args, call.tool
    if tool == "exec":
        header = _script_body(output, "failed") or ""
        invalid = header.startswith("Script error:\n") and bool(
            _INVALID.match(header.removeprefix("Script error:\n")))
    else:
        invalid = output.startswith("Error: ") and bool(_INVALID.match(output.removeprefix("Error: ")))
    status = "invalid_invocation" if invalid else ""
    if not status and tool in _SHELL and isinstance(args, dict) and type(call.exit_code) is int:
        if call.exit_code:
            status = f"exit:{call.exit_code}"
    if not status and tool in _SHELL and isinstance(args, dict) and (match := _EXIT.match(output)):
        # A shell command can print arbitrary text; only the outer exit header is evidence.
        if code := int(match[1]):
            status = f"exit:{code}"
    if not status and isinstance(args, dict) and is_supported_execution_mcp_tool(tool, args):
        records = normalize_execution_call(tool, args, output, cwd=call.cwd)
        # Don't attribute mixed batches, ambiguous output, or timeouts to a single invocation.
        if len(records) == 1 and records[0].status == "failed" and records[0].exit_code is not None:
            status = f"exit:{records[0].exit_code}"
    if not status:
        return None
    key = (tool, call.cwd, json.dumps(args, sort_keys=True), status)
    return key, invalid


def _finding(kind, lines, *, invalid=False, sessions=1):
    return {"kind": kind, "lines": list(lines)[:12], "occurrences": len(lines),
            "sessions": sessions, "guidance": _MESSAGES[kind],
            **({"agentrx_category": {"id": 3, "name": "Invalid Invocation"}} if invalid else {})}


def _inspect(calls):
    findings = []
    poll_key, polls = None, []
    prev_range, prev_line, prev_turn, truncated = None, 0, None, False
    patch_key, patches = (), []
    unresolved, failures = None, []
    pending_until = 0
    prev_batch, batch_turn, batch_truncated = [], None, False
    for call in calls:
        sequential = pending_until < call.line
        pending_until = max(pending_until, call.result_line)
        poll = _quiet_short_poll(call) if sequential else None
        if poll is None or poll != poll_key:
            if len(polls) >= 3:
                findings.append(_finding("short_poll_streak", polls))
            polls = []
        poll_key = poll
        if poll:
            polls.append(call.line)
        read = _read_range(call) if sequential else None
        if (truncated and read and read[:2] == prev_range[:2] and call.turn == prev_turn
                and max(read[2], prev_range[2]) <= min(read[3], prev_range[3])):
            findings.append(_finding("truncated_read_retry", (prev_line, call.line)))
        prev_range, prev_line, prev_turn = read, call.line, call.turn
        truncated = bool(read and _TRUNCATED.search(call.output or ""))
        batch = _batch_ranges(call) if sequential else []
        if batch and batch_turn == call.turn and (overlap := _overlaps(prev_batch, batch)):
            kind = "truncated_read_retry" if batch_truncated else "overlapping_read_batches"
            findings.append(_finding(kind, overlap))
        # The output cap is on the cell, not a particular native inner command.
        prev_batch = batch
        batch_truncated = bool(_TRUNCATED.search(call.output or ""))
        batch_turn = call.turn
        patch = _failed_patch(call) if sequential else ()
        if patch:
            pk = (call.turn, call.cwd, patch)
            if pk != patch_key:
                patches = []
            patches.append(call.line)
            patch_key = pk
            if len(patches) == 2:
                findings.append(_finding("patch_context_retries", patches))
        else:
            patch_key, patches = (), []
        failure = _failure(call) if sequential else None
        if failure:
            if failure != unresolved:
                failures = []
            failures.append(call.line)
            unresolved = failure
        elif not read or (unresolved and call.tool == unresolved[0][0]
                          and json.dumps(call.args, sort_keys=True) == unresolved[0][2]):
            # Later execution, edits, or unknown actions may have resolved the failure.
            unresolved, failures = None, []
    if len(polls) >= 3:
        findings.append(_finding("short_poll_streak", polls))
    return findings, unresolved, failures


def diagnose(trajectories):
    """Analyze distinct, admitted sessions. Return only detector labels and evidence line numbers."""
    reports, outstanding = [], defaultdict(list)
    for i, calls in enumerate(trajectories, 1):
        findings, failure, lines = _inspect(calls)
        report = {"trajectory_id": f"trajectory-{i}", "calls": len(calls), "findings": findings}
        reports.append(report)
        if failure:
            outstanding[failure].append((report, lines))
    for (_key, invalid), cases in outstanding.items():
        for report, lines in cases:
            if len(lines) >= 2 or len(cases) >= 2:
                report["findings"].append(_finding("recurring_failure", lines, invalid=invalid,
                                                    sessions=len(cases)))
    for report in reports:
        findings = report["findings"]
        report["omitted_findings"] = max(0, len(findings) - 12)
        report["findings"] = sorted(findings, key=lambda f: f["lines"][0])[:12]
    return reports


def export_ir(reports):
    """Export only selected cases as AgentRx Trajectory IR, using source lines as steps."""
    result = []
    for report in reports:
        by_line = defaultdict(list)
        for finding in report["findings"]:
            content = json.dumps({k: v for k, v in finding.items() if k != "lines"}, sort_keys=True)
            for line in finding["lines"]:
                by_line[line].append(content)
        if not by_line:
            continue
        ir = {"trajectory_id": report["trajectory_id"], "instruction": "", "steps": [
            {"index": line, "substeps": [{"sub_index": index, "role": "tool", "content": content}
                                         for index, content in enumerate(by_line[line], 1)]}
            for line in sorted(by_line)
        ]}
        validate_ir(ir)
        result.append(ir)
    return result
