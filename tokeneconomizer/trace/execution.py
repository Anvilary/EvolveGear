"""Narrow, authoritative execution-evidence normalization across native shell,
agy-fast Group V `run_checks`, and Context Mode `ctx_execute`.

Design invariants:
- Stdlib only; no imports from `tokeneconomizer.plugin` or `tokeneconomizer.microskills`.
- Preserve original tool-call identity, underlying command, working directory, exit status,
  truncation/indexing state, and per-check batch association.
- Never mistake MCP transport `isError=False` for underlying command success.
- Never flatten arbitrary MCP tools or non-shell language executions into shell commands.
- Never infer execution details (exit codes, outcomes, missing blocks) absent from the
  returned evidence; report them explicitly as `status="ambiguous"` with `exit_code=None`.
"""
import json
import os
import re
from dataclasses import dataclass

# Exact allowlisted MCP servers and tools.
_AGY_FAST_SERVERS = frozenset({"agy_fast"})
_CONTEXT_MODE_SERVERS = frozenset({
    "context_mode",
    "plugin_context_mode_context_mode",
})
# Native / generic exit code hints.
_EXIT_HINT_RE = re.compile(
    r"(?im)^\s*(?:error:\s*)?(?:exit code|process exited with code|command exited with code)[:\s]+(-?\d+)\b"
)
_COPILOT_EXIT_RE = re.compile(r"<shellId: [^>]*?completed with exit code (-?\d+)>")

# agy-fast Group V `run_checks` exact output grammar (0.3.4-corrected-55160df9).
_RC_SUMMARY_RE = re.compile(
    r"^Checks:\s+(?P<passed>\d+)/(?P<total>\d+)\s+passed"
    r"(?:,\s*(?P<failed>\d+)\s+failed)?"
    r"(?:,\s*(?P<interrupted>\d+)\s+interrupted)?"
    r"(?:,\s*(?P<not_run>\d+)\s+not run[^\n,]*)?"
    r"\s*\(wall:\s*\d+ms\)\s*$"
)
_RC_COMPACT_PASS_RE = re.compile(
    r"^- \[PASS(?:\s+\d+ms)?\]\s+(?P<rest>.+)$"
)
_RC_COMPACT_BLOCK_RE = re.compile(
    r"^## \[(?P<badge>FAIL \((?P<detail>[^)]+)\)|TIMEOUT|INTERRUPTED|ERROR)(?:\s+\d+ms)?\]\s+(?P<name>.+?)\s*$"
)
_RC_FULL_BLOCK_RE = re.compile(
    r"^## \[(?P<badge>PASS|FAIL \((?P<detail>[^)]+)\)|TIMEOUT|INTERRUPTED|ERROR)\]\s+(?P<name>.+?)\s+\(\d+ms\)\s*$"
)
_RC_NOT_RUN_RE = re.compile(r"^## \[NOT RUN\]\s+(?P<name>.+?)\s*$")
_RC_EXIT_DETAIL_RE = re.compile(r"^exit\s+(-?\d+)$", re.I)
_RC_CAPTURE_TRUNC_RE = re.compile(r"\[capture truncated at 1 MiB per-stream limit[^\]]*\]")
_RC_SPILL_FOOTER_RE = re.compile(
    r"\n+(?:\[Output truncated[^\n]*|Full output (?:saved|written) to [^\n]*|Tip: omit outputMode[^\n]*)\s*$",
    re.I,
)
_RC_VALIDATION_ERR_RE = re.compile(
    r"^(?:Validation failed\b|Error:\s*(?:'commands'|cwd\b|commands\[\d+\]))"
)

# Context Mode v2.2.6 `ctx_execute` exact output grammar (`src/core/tools/execute.ts`).
_CTX_HEAD_RE = re.compile(
    r"^exit\s+(-?\d+)\s*(?:\u00b7|\u2022|\|)\s*(\d+)\s+B(?:\r?\n|$)"
)
_CTX_MORE_RE = re.compile(r"\n?ctx_search\(\{queries:\[[^\n]*\}\)\s*$")
_CTX_TIMEOUT_RE = re.compile(r"^Timed out after \d+ ms\.")
_CTX_CANCEL_RE = re.compile(r"^Cancelled\.\s*$")
_CTX_SPAWN_ERR_RE = re.compile(r"^Failed to start the process:")
_CTX_PRE_EXEC_ERR_RE = re.compile(
    r"^(?:Path .+ is outside the project|Unknown field |Invalid argument |"
    r"No .+ runtime on PATH|Git Bash not found|ctx_execute:\s+)"
)
_CTX_BACKGROUND_PREFIX = "started in background, pid "
_CTX_ECHO_BLOCK_RE = re.compile(r"^```[^\n]*\n.*?\n```\n?", re.S)


@dataclass(frozen=True)
class ExecutionEvidence:
    """Normalized execution record for a single underlying shell command."""
    source: str                 # "native_shell" | "agy_fast_run_checks" | "context_mode_ctx_execute"
    tool_name: str              # original tool name
    tool_call_id: str           # original call id or deterministic fallback
    batch_index: int            # 0 for single commands; 0..N-1 for batched run_checks
    batch_size: int             # 1 for single commands; N for batched run_checks
    check_name: str             # check label for run_checks, else ""
    command: str                # underlying shell command
    cwd: str | None             # effective working directory for this command
    output: str                 # command-specific output text (untrusted evidence)
    exit_code: int | None       # authoritative integer exit code, or None when absent/ambiguous
    status: str                 # passed|failed|timed_out|interrupted|error|not_run|background|ambiguous
    truncated: bool = False     # True if output was truncated/compacted with omission/indexed
    indexed: bool = False       # True if Context Mode indexed output and returned chunk preview
    language: str = "shell"     # shell language label
    transport_ok: bool | None = None  # original transport flag (audit only; never implies success alone)

    @property
    def executed(self):
        return self.status not in ("not_run", "background", "ambiguous", "error")

    @property
    def outcome_known(self):
        return self.status in ("passed", "failed", "timed_out", "interrupted", "error")

    @property
    def succeeded(self):
        if self.status == "passed":
            return True
        if self.status in ("failed", "timed_out", "interrupted", "error"):
            return False
        return None


def _norm_token(value):
    return str(value or "").strip().lower().replace("-", "_")


def _parse_mcp_identity(name, args):
    """Return `(server_norm, tool_norm, inner_args, outer_cwd)` if `name` is an MCP tool call."""
    raw = _norm_token(name)
    args = args if isinstance(args, dict) else {}
    outer_cwd = (
        args.get("cwd") or args.get("Cwd") or args.get("workdir")
        or args.get("WorkingDirectory") or None
    )
    if not isinstance(outer_cwd, str) or not outer_cwd.strip():
        outer_cwd = None
    if raw == "call_mcp_tool":
        server = _norm_token(args.get("ServerName") or args.get("server_name"))
        tool = _norm_token(args.get("ToolName") or args.get("tool_name"))
        inner = args.get("Arguments")
        if inner is None:
            inner = args.get("arguments")
        if isinstance(inner, str):
            try:
                parsed = json.loads(inner)
                inner = parsed if isinstance(parsed, dict) else {}
            except ValueError:
                inner = {}
        elif not isinstance(inner, dict):
            inner = {}
        return server, tool, inner, outer_cwd
    if raw.startswith("mcp__"):
        parts = raw.split("__")
        if len(parts) >= 3:
            server = "__".join(parts[1:-1])
            tool = parts[-1]
            return server, tool, args, None
    return "", "", args, outer_cwd


def is_supported_execution_mcp_tool(name, args=None):
    """True only for allowlisted execution MCP tools (`agy-fast` `run_checks`,
    Context Mode `ctx_execute`). Never matches search/index/batch or unknown servers."""
    server, tool, _inner, _outer_cwd = _parse_mcp_identity(name, args)
    if server in _AGY_FAST_SERVERS and tool == "run_checks":
        return True
    if server in _CONTEXT_MODE_SERVERS and tool == "ctx_execute":
        return True
    return False


def _resolve_cwd(spec_cwd, base_cwd):
    spec = str(spec_cwd or "").strip() if isinstance(spec_cwd, str) else ""
    base = str(base_cwd or "").strip() if isinstance(base_cwd, str) else ""
    if not spec:
        return base or None
    if os.path.isabs(spec) or not base:
        return spec
    return os.path.normpath(os.path.join(base, spec))


def execution_requested_cwd(name, args):
    """Return a structured MCP tool's requested cwd, if its input declares one."""
    _, _, inner, outer = _parse_mcp_identity(name, args)
    return _resolve_cwd(inner.get("cwd"), outer)


def _extract_exit_hint(text):
    if not text:
        return None
    for chunk in (text[:500], text[-500:] if len(text) > 500 else ""):
        if not chunk:
            continue
        m = _EXIT_HINT_RE.search(chunk)
        if m:
            return int(m.group(1))
        m = _COPILOT_EXIT_RE.search(chunk)
        if m:
            return int(m.group(1))
    return None


def _normalize_native_shell(name, args, text, ok, cwd, tool_call_id, explicit_exit_code):
    args = args if isinstance(args, dict) else {}
    cmd = args.get("command") or args.get("cmd") or ""
    if not isinstance(cmd, str) or not cmd.strip():
        return []
    eff_cwd = _resolve_cwd(args.get("cwd") or args.get("workdir"), cwd)
    out = text if isinstance(text, str) else ""
    code = explicit_exit_code if isinstance(explicit_exit_code, int) and not isinstance(explicit_exit_code, bool) else None
    if code is None:
        code = _extract_exit_hint(out)
    if code is not None:
        status = "passed" if code == 0 else "failed"
    elif ok is True:
        status = "passed"
    elif ok is False:
        status = "failed"
    else:
        status = "ambiguous"
    return [ExecutionEvidence(
        source="native_shell",
        tool_name=str(name or ""),
        tool_call_id=str(tool_call_id or ""),
        batch_index=0,
        batch_size=1,
        check_name="",
        command=cmd,
        cwd=eff_cwd,
        output=out,
        exit_code=code,
        status=status,
        truncated=False,
        indexed=False,
        language="shell",
        transport_ok=ok if isinstance(ok, bool) else None,
    )]


def _parse_run_checks_specs(inner_args, base_cwd):
    raw_cmds = inner_args.get("commands")
    if isinstance(raw_cmds, str):
        try:
            raw_cmds = json.loads(raw_cmds)
        except ValueError:
            return []
    if not isinstance(raw_cmds, list) or not raw_cmds or len(raw_cmds) > 12:
        return []
    specs = []
    for i, item in enumerate(raw_cmds):
        if isinstance(item, str):
            cmd = item.strip()
            name = f"check-{i + 1}"
            cmd_cwd = base_cwd
        elif isinstance(item, dict):
            raw_command = item.get("command")
            cmd = raw_command.strip() if isinstance(raw_command, str) else ""
            raw_name = item.get("name")
            name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else f"check-{i + 1}"
            cmd_cwd = _resolve_cwd(item.get("cwd"), base_cwd)
        else:
            return []
        if not cmd:
            return []
        specs.append({"index": i, "name": name, "command": cmd, "cwd": cmd_cwd})
    return specs


def _parse_run_checks_blocks(body_text):
    """Parse structured per-check blocks after the `Checks:` summary header."""
    if not body_text:
        return []
    lines = body_text.splitlines()
    blocks = []
    cur = None

    def flush():
        nonlocal cur
        if cur is not None:
            blocks.append(cur)
            cur = None

    for line in lines:
        m_pass = _RC_COMPACT_PASS_RE.match(line)
        if m_pass:
            flush()
            blocks.append({
                "kind": "compact_pass",
                "rest": m_pass.group("rest"),
                "lines": [],
            })
            continue
        m_nr = _RC_NOT_RUN_RE.match(line)
        if m_nr:
            flush()
            cur = {
                "kind": "not_run",
                "name": m_nr.group("name").strip(),
                "badge": "NOT RUN",
                "detail": "",
                "lines": [],
            }
            continue
        m_full = _RC_FULL_BLOCK_RE.match(line)
        if m_full:
            flush()
            cur = {
                "kind": "block",
                "name": m_full.group("name").strip(),
                "badge": m_full.group("badge"),
                "detail": m_full.group("detail") or "",
                "lines": [],
            }
            continue
        m_comp = _RC_COMPACT_BLOCK_RE.match(line)
        if m_comp:
            flush()
            cur = {
                "kind": "block",
                "name": m_comp.group("name").strip(),
                "badge": m_comp.group("badge"),
                "detail": m_comp.group("detail") or "",
                "lines": [],
            }
            continue
        if cur is not None:
            cur["lines"].append(line)
    flush()
    return blocks


def _match_compact_pass_line(rest, spec_name, spec_cmd):
    """Extract `(matched, body, truncated)` from a compact `[PASS]` line's remainder."""
    # Full compact form: `<name> (`<cmd>`): <body>`
    prefix_full = f"{spec_name} (`"
    if rest.startswith(prefix_full):
        after_name = rest[len(prefix_full):]
        # Prefer exact command match if present, else split on `` `): ``.
        exact_sep = f"{spec_cmd}`): "
        if after_name.startswith(exact_sep):
            body = after_name[len(exact_sep):]
            trunc = bool(_RC_CAPTURE_TRUNC_RE.search(body)) or "..." in body[-6:]
            return True, body, trunc
        idx = after_name.find("`): ")
        if idx >= 0 and after_name[:idx].endswith("...") and spec_cmd.startswith(after_name[:idx - 3]):
            body = after_name[idx + 4:]
            trunc = True if after_name[:idx].endswith("...") else bool(_RC_CAPTURE_TRUNC_RE.search(body))
            return True, body, trunc
    # Heavily shrunk compact pass: `<name>` or `<name>...` or `<name>: ...`
    if rest in (spec_name, spec_name + "..."):
        return True, "", True
    return False, "", False


def _badge_to_status_and_code(badge, detail):
    if badge == "PASS":
        return "passed", 0
    if badge == "TIMEOUT":
        return "timed_out", None
    if badge == "INTERRUPTED":
        return "interrupted", None
    if badge == "ERROR":
        return "error", None
    if badge == "NOT RUN":
        return "not_run", None
    if badge.startswith("FAIL"):
        m = _RC_EXIT_DETAIL_RE.match((detail or "").strip())
        return "failed", (int(m.group(1)) if m else None)
    return "ambiguous", None


def _clean_block_body(raw_lines):
    lines = list(raw_lines)
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].startswith("$ "):
        lines.pop(0)
    truncated = False
    if lines and _RC_CAPTURE_TRUNC_RE.search(lines[0]):
        truncated = True
        lines.pop(0)
    body = "\n".join(lines).strip("\n")
    if _RC_CAPTURE_TRUNC_RE.search(body) or "[truncated" in body.lower() or "bytes omitted]" in body.lower():
        truncated = True
    return body, truncated


def _normalize_run_checks(name, inner_args, outer_cwd, text, ok, cwd, tool_call_id):
    base_cwd = _resolve_cwd(_resolve_cwd(inner_args.get("cwd"), outer_cwd), cwd)
    specs = _parse_run_checks_specs(inner_args, base_cwd)
    if not specs:
        return []
    out = (text if isinstance(text, str) else "").replace("\r\n", "\n")
    if _RC_VALIDATION_ERR_RE.match(out.lstrip()):
        # Validation / cwd error before any check started.
        return []

    batch_size = len(specs)
    transport_ok = ok if isinstance(ok, bool) else None
    lines = out.split("\n")
    first_line = lines[0].strip() if lines else ""
    m_sum = _RC_SUMMARY_RE.match(first_line)
    if not m_sum:
        # Missing authoritative `Checks:` summary header: never infer pass/fail from MCP transport.
        return [
            ExecutionEvidence(
                source="agy_fast_run_checks",
                tool_name=str(name or ""),
                tool_call_id=str(tool_call_id or ""),
                batch_index=s["index"],
                batch_size=batch_size,
                check_name=s["name"],
                command=s["command"],
                cwd=s["cwd"],
                output="",
                exit_code=None,
                status="ambiguous",
                truncated=False,
                indexed=False,
                language="shell",
                transport_ok=transport_ok,
            )
            for s in specs
        ]

    hdr_passed = int(m_sum.group("passed"))
    hdr_total = int(m_sum.group("total"))
    hdr_failed = int(m_sum.group("failed") or 0)
    hdr_interrupted = int(m_sum.group("interrupted") or 0)
    hdr_not_run = int(m_sum.group("not_run") or 0)

    rest_text = "\n".join(lines[1:]).strip("\n")
    global_truncated = False
    stripped_footer = _RC_SPILL_FOOTER_RE.sub("", rest_text)
    if stripped_footer != rest_text:
        global_truncated = True
        rest_text = stripped_footer.strip("\n")
    if "[truncated" in rest_text.lower() or "bytes omitted]" in rest_text.lower():
        global_truncated = True

    blocks = _parse_run_checks_blocks(rest_text)
    matched = [None] * batch_size
    used_blocks = set()

    # Match blocks to specs in order by name (exact check identity).
    unique_names = {s["name"] for s in specs if sum(t["name"] == s["name"] for t in specs) == 1}
    for s_idx, spec in enumerate(specs):
        if spec["name"] not in unique_names:
            continue
        for b_idx, blk in enumerate(blocks):
            if b_idx in used_blocks:
                continue
            if blk["kind"] == "compact_pass":
                hit, body, trunc = _match_compact_pass_line(blk["rest"], spec["name"], spec["command"])
                if hit:
                    used_blocks.add(b_idx)
                    matched[s_idx] = ("passed", 0, body, trunc or global_truncated)
                    break
            elif blk["name"] == spec["name"]:
                used_blocks.add(b_idx)
                status, code = _badge_to_status_and_code(blk["badge"], blk["detail"])
                first = next((line for line in blk["lines"] if line.strip()), "")
                if first.startswith("$ ") and first[2:] != spec["command"]:
                    continue
                body, trunc = _clean_block_body(blk["lines"])
                matched[s_idx] = (status, code, body, trunc or global_truncated)
                break

    # Cross-check summary counts against matched statuses to guard against malformed/partial text.
    counts_sane = (hdr_total == batch_size == hdr_passed + hdr_failed + hdr_interrupted + hdr_not_run)
    if counts_sane:
        parsed_pass = sum(1 for m in matched if m and m[0] == "passed")
        parsed_fail = sum(1 for m in matched if m and m[0] in ("failed", "timed_out", "error"))
        parsed_intr = sum(1 for m in matched if m and m[0] == "interrupted")
        parsed_nr = sum(1 for m in matched if m and m[0] == "not_run")
        # Never allow parsed passes to exceed summary passes or hide summary failures.
        if parsed_pass > hdr_passed or parsed_fail > hdr_failed or parsed_intr > hdr_interrupted or parsed_nr > hdr_not_run:
            counts_sane = False

    records = []
    for s_idx, spec in enumerate(specs):
        entry = matched[s_idx]
        if entry is None or not counts_sane:
            # Missing block (e.g. output truncated away) or inconsistent summary -> ambiguous.
            records.append(ExecutionEvidence(
                source="agy_fast_run_checks",
                tool_name=str(name or ""),
                tool_call_id=str(tool_call_id or ""),
                batch_index=spec["index"],
                batch_size=batch_size,
                check_name=spec["name"],
                command=spec["command"],
                cwd=spec["cwd"],
                output="",
                exit_code=None,
                status="ambiguous",
                truncated=True if (entry is None or global_truncated) else False,
                indexed=False,
                language="shell",
                transport_ok=transport_ok,
            ))
            continue
        status, code, body, trunc = entry
        records.append(ExecutionEvidence(
            source="agy_fast_run_checks",
            tool_name=str(name or ""),
            tool_call_id=str(tool_call_id or ""),
            batch_index=spec["index"],
            batch_size=batch_size,
            check_name=spec["name"],
            command=spec["command"],
            cwd=spec["cwd"],
            output=body,
            exit_code=code,
            status=status,
            truncated=trunc,
            indexed=False,
            language="shell",
            transport_ok=transport_ok,
        ))
    return records


def _normalize_ctx_execute(name, inner_args, outer_cwd, text, ok, cwd, tool_call_id, explicit_exit_code):
    language = str(inner_args.get("language") or "").strip().lower()
    command = inner_args.get("code")
    if language != "shell" or not isinstance(command, str) or not command.strip():
        return []
    effective_cwd = _resolve_cwd(_resolve_cwd(inner_args.get("cwd"), outer_cwd), cwd)
    out = (text if isinstance(text, str) else "").replace("\r\n", "\n")
    start = out.lstrip()
    indexed = bool(inner_args.get("intent") or _CTX_MORE_RE.search(out))
    truncated = indexed
    output = _CTX_MORE_RE.sub("", out) if indexed else out
    code = None
    status = "ambiguous"
    header = _CTX_HEAD_RE.match(out)
    if start.startswith(_CTX_BACKGROUND_PREFIX):
        status = "background"
    elif _CTX_PRE_EXEC_ERR_RE.match(start) or _CTX_SPAWN_ERR_RE.match(start):
        status = "not_run"
    elif _CTX_TIMEOUT_RE.match(start):
        status = "timed_out"
    elif _CTX_CANCEL_RE.match(start):
        status = "interrupted"
    elif header:
        code = int(header.group(1))
        output = output[header.end():]
        if inner_args.get("summary") is True:
            output = _CTX_ECHO_BLOCK_RE.sub("", output, count=1)
        truncated |= len(output.encode("utf-8")) < int(header.group(2))
    elif isinstance(explicit_exit_code, int) and not isinstance(explicit_exit_code, bool):
        code = explicit_exit_code
    elif (error := re.match(r"^Error: Exit code (-?\d+)\b", start)):
        # Codex's native error wrapper carries the command's status as text.
        code = int(error.group(1))
    if code is not None:
        status = "passed" if code == 0 else "failed"
    return [ExecutionEvidence(
        source="context_mode_ctx_execute", tool_name=str(name or ""),
        tool_call_id=str(tool_call_id or ""), batch_index=0, batch_size=1, check_name="",
        command=command, cwd=effective_cwd, output=output, exit_code=code, status=status,
        truncated=truncated, indexed=indexed, language=language, transport_ok=ok,
    )]


def normalize_execution_call(
    name,
    args,
    result_text,
    *,
    ok=None,
    cwd=None,
    tool_call_id="",
    explicit_exit_code=None,
):
    """Normalize one tool call into zero or more `ExecutionEvidence` records.

    Supported surfaces ONLY:
    1. Native shell tools (`SHELL_TOOLS` via `tool_kind`).
    2. `agy-fast` Group V `run_checks` (batched, preserving per-command outcomes).
    3. Context Mode `ctx_execute` when `language` is a shell language.

    All other tools (non-shell `ctx_execute`, `ctx_search`, `ctx_index`, `ctx_batch`,
    `agy-fast` `read_slices`/`batch_search`/`quick_outline`/`apply_edits`, and arbitrary MCP
    wrappers) return `[]`.
    """
    server, mcp_tool, inner_args, outer_cwd = _parse_mcp_identity(name, args)
    if server in _AGY_FAST_SERVERS and mcp_tool == "run_checks":
        return _normalize_run_checks(name, inner_args, outer_cwd, result_text, ok, cwd, tool_call_id)
    if server in _CONTEXT_MODE_SERVERS and mcp_tool == "ctx_execute":
        return _normalize_ctx_execute(
            name, inner_args, outer_cwd, result_text, ok, cwd, tool_call_id, explicit_exit_code
        )
    from .calls import SHELL_TOOLS, tool_kind
    # Explicit, user-configured shell roles remain supported by the native trace reader.
    if _norm_token(name) != "call_mcp_tool" and tool_kind(name) in SHELL_TOOLS:
        return _normalize_native_shell(name, args, result_text, ok, cwd, tool_call_id, explicit_exit_code)
    return []
