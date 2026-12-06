"""Folding a finished session into what the plugin knows about its repository.

It runs the mechanisms' own classes over the finished session: `PrefixStage` learns and renders
the micro-skills (the LLM-free facts, plus the paid proposer when allowed), and `ToolingStage`
accrues tool pruning's used-tool and unused-streak evidence.
A session is one "task" of the repository's stream for both, the unit they were built around.

Two adaptations, both forced by the setting:

  * The stage objects lived for a whole stream in one process; here each fold is a fresh
    process. `PrefixStage` already persists its distillers; `ToolingStage`'s streaks were
    in-memory only, so they are saved to `untool.json` and restored before each fold.
  * Folding runs OFF the agent's critical path. SessionEnd hooks are short (Codex caps them at
    three seconds), and parsing a long transcript -- or a paid proposer tick -- takes longer, so
    the hook spawns `te fold` detached and returns at once. A session whose end was never seen
    (a killed terminal) is folded by the next SessionStart once its transcript has gone quiet.

Each session is folded at its first end, keyed by session id. A resumed session whose transcript
has changed since is folded again, and so is the same conversation under another id (a copy in
another profile, Antigravity's other representation): the micro-skills ledger, keyed by the
host's native conversation id, credits each fact at most once per conversation, so a resumption
adds what is new without counting the same trajectory as a second session; tool pruning lets it
reset the streak of a tool it used and counts nothing else again.
"""
import hashlib
import json
import os
import shutil
import tempfile
import time

from .. import trace
from . import accounting, denylist, shared, sidecall
from . import adapter as live_adapter
from .adapter import LiveAdapter, load_catalog
from .hosts import FoldLater

STALE_S = 600          # an unfolded session whose transcript is quiet this long is over
# A fold never runs in a hook -- it is a detached process, or `te fold` -- so it can wait for
# another fold to finish, up to one paid side call, and must never proceed without the lock:
# two folds of one session would both find it unfolded and count it twice, in every mechanism's
# state and in the ledger. That happened whenever a session started while the previous one's
# paid fold was still in its side call (the next SessionStart re-folds whatever is not yet
# marked folded). A fold that still cannot take the lock skips: the holder finishes the
# session, or, if it died, the session stays pending and the next SessionStart folds it.
FOLD_LOCK_WAIT_S = sidecall.TIMEOUT_S + 60

# A deny list changes the tools a session sends, and the tools open the cached prompt prefix.
# A running session keeps the tools it started with, but a conversation resumed after the change
# sends the new ones, so its whole history is written to the prompt cache again instead of read
# from it (both verified on Claude Code 2.1.307, Codex 0.163.0 and Copilot 1.0.102). The fold
# runs just after a session ends, when that session's cache is warmest and resuming it is
# likeliest, so `auto` holds a new list as pending and writes it only once every session of the
# repository has been idle longer than a prompt cache lives (`toolprune_quiet_minutes`): then a
# resumed or new session finds the cache cold anyway. A list that has waited a day is written
# regardless, so a repository whose sessions never pause still gets it.
PENDING_MAX_S = 24 * 3600
WAITER_POLL_S = 600     # how often the waiter looks again, and so how fresh its heartbeat is


def _run_dir(workdir, trace_path):
    run = os.path.join(workdir, "run")
    os.makedirs(run, exist_ok=True)
    link = os.path.join(run, "transcript.jsonl")
    try:
        os.symlink(trace_path, link)
    except OSError:
        shutil.copyfile(trace_path, link)
    return run


def _microskills_config(ctx, profile):
    from tokeneconomizer.config import InjectionConfig
    from .history import extraction_version
    return InjectionConfig(enabled=True, profile=profile,
                           propose_every=ctx.config.microskills_propose_every,
                           max_facts=ctx.config.microskills_max_facts,
                           max_tokens=ctx.config.microskills_max_tokens,
                           retrieval=ctx.config.microskills_retrieval,
                           extraction_version=extraction_version(ctx.config),
                           procedures=ctx.config.microskills_procedures != "off",
                           provisional=ctx.config.microskills_provisional != "off")


def _file_sha256(path):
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


def native_session_id(host, transcript_path, fallback_sid=""):
    """The canonical native conversation ID of `transcript_path`, else `fallback_sid`."""
    return native_identity(host, transcript_path, fallback_sid)[0]


def native_identity(host, transcript_path, fallback_sid=""):
    """(id, authoritative): the host's own identity for the conversation `transcript_path`
    records, and whether it is one. Authoritative ids come from the transcript itself (Claude
    Code's `sessionId`, Codex's `session_meta`) or from where the host keeps it (Antigravity's
    conversation directory); otherwise the fold's own id stands in, and is not authoritative.

    Distinguishes genuine independent sessions from aliases, copies, or relocated files
    referencing the same underlying conversation."""
    fallback = (str(fallback_sid or ""), False)
    if not transcript_path or not os.path.isfile(transcript_path):
        return fallback
    hname = getattr(host, "name", "") if host is not None else ""
    try:
        if hname == "antigravity":
            parts = os.path.normpath(transcript_path).split(os.sep)
            for idx in range(len(parts) - 3):
                if parts[idx + 1] == ".system_generated" and parts[idx + 2] == "logs":
                    if parts[idx]:
                        return parts[idx], True
        with open(transcript_path, encoding="utf-8", errors="replace") as fh:
            for _ in range(12):
                line = fh.readline(65536)
                if not line:
                    break
                line = line.strip()
                if not line or not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                # Claude Code JSONL rows carry `sessionId`
                sid = row.get("sessionId") or row.get("session_id") or row.get("conversationId")
                if isinstance(sid, str) and sid.strip():
                    return sid.strip(), True
                # Codex rollout `session_meta` carries `payload.id` / `payload.session_id`
                payload = row.get("payload")
                if row.get("type") == "session_meta" and isinstance(payload, dict):
                    psid = payload.get("id") or payload.get("session_id")
                    if isinstance(psid, str) and psid.strip():
                        return psid.strip(), True
    except OSError:
        pass
    return fallback


def _exposure_boundary(ctx, transcript, sess):
    """{fact id: first call index the fact was in context}, from the transcript size each
    delivery recorded (`injected_at_bytes`): the calls in the transcript's first that many
    bytes ran before the agent saw the fact. Empty when nothing was delivered mid-session."""
    at = sess.get("injected_at_bytes") if isinstance(sess, dict) else None
    if not isinstance(at, dict) or not transcript or not os.path.isfile(transcript):
        return {}
    out, cache = {}, {}
    for fid, size in at.items():
        size = int(size or 0)
        if size <= 0:
            continue
        if size not in cache:
            cache[size] = _calls_before(ctx, transcript, size)
        out[fid] = cache[size]
    return out


def _calls_before(ctx, transcript, size):
    from tokeneconomizer.microskills.observe import load_call_records
    tmp = tempfile.mkdtemp(prefix="te-exposure-")
    try:
        prefix = os.path.join(tmp, os.path.basename(transcript))
        with open(transcript, "rb") as src, open(prefix, "wb") as dst:
            data = src.read(size)
            # A delivery lands between lines: drop a partial last line.
            dst.write(data[:data.rfind(b"\n") + 1] if b"\n" in data else b"")
        trace_path = ctx.host.mechanism_trace(prefix, os.path.join(tmp, "work"))
        return len(load_call_records(trace_path)) if trace_path else 0
    except (OSError, ValueError):
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def settle_shared_obligations(ctx, dist, traces=None):
    """Publish what folds still owe the shared store, oldest first, and acknowledge each in the
    bank once the store committed it.

    A fold records its obligation in the bank in the same write as the evidence
    (`EnvFactsDistiller.shared_obligations`), so no interruption between learning and
    publishing loses it: whatever is not acknowledged is published by the next fold of this
    repository, or by `history reconcile`. Publishing is idempotent (shared events are keyed by
    the native conversation), so a retry after an unrecorded success adds nothing. Stops at the
    first obligation that is not committed (a busy lock, an error), keeping it and every later
    one. `traces` maps an obligation key to a trace already made of its transcript; any other
    is traced again, and evaluated against shared facts only while its transcript is unchanged
    (a changed one is a resumed conversation, which its own fold evaluates). Call with the
    "mechanisms" lock held. Returns {complete, acknowledged, remaining, reason}."""
    obl = getattr(dist, "shared_obligations", None)
    if not obl:
        return {"complete": True, "acknowledged": 0, "remaining": 0, "reason": None}
    if not ctx.config.shared_knowledge_dir:
        obl.clear()
        dist.save(ctx.mech_dir)
        return {"complete": True, "acknowledged": 0, "remaining": 0, "reason": None}
    from . import history as hist_mod
    saved_digest = dist.last_digest
    acked, reason, progressed = [], None, False
    try:
        for key, o in list(obl.items()):
            sid = o.get("session_id") or ""
            lsid = o.get("logical_session_id") or sid
            c_hash = o.get("content_hash") or ""
            src_type = o.get("source_type") or "deterministic"
            if not o.get("published"):
                dist.last_digest = o.get("digest") or {}
                res = shared.publish_from_local(ctx, dist, sid, source_type=src_type,
                                                logical_session_id=lsid, content_hash=c_hash,
                                                event_at=o.get("event_at"))
                if not res.get("committed", True):
                    reason = res.get("reason") or "shared_lock_busy"
                    break
                o["published"] = progressed = True
            if not o.get("evaluated"):
                res = _evaluate_obligation(ctx, o, (traces or {}).get(key), hist_mod)
                if not res.get("committed", True):
                    reason = res.get("reason") or "shared_lock_busy"
                    break
                o["evaluated"] = True
            acked.append(key)
    except Exception:
        hist_mod._record_error(ctx.root)
        reason = "shared_publication_error"
    finally:
        dist.last_digest = saved_digest
    for key in acked:
        obl.pop(key, None)
    if acked or progressed:
        dist.save(ctx.mech_dir)
    return {"complete": not obl, "acknowledged": len(acked), "remaining": len(obl),
            "reason": reason if obl else None}


def _evaluate_obligation(ctx, o, trace_path, hist_mod):
    sid = o.get("session_id") or ""
    kw = {"source_type": o.get("source_type") or "deterministic",
          "logical_session_id": o.get("logical_session_id") or sid,
          "content_hash": o.get("content_hash") or "", "event_at": o.get("event_at")}
    if trace_path:
        return shared.evaluate_session_against_shared(ctx, trace_path, sid, **kw)
    path = o.get("transcript") or ""
    if (not path or not os.path.isfile(path)
            or (kw["content_hash"] and hist_mod.file_content_hash(path) != kw["content_hash"])):
        return {"committed": True, "skipped": "transcript_changed_or_missing"}
    tmp = tempfile.mkdtemp(prefix="te-obligation-")
    try:
        tr = ctx.host.mechanism_trace(path, tmp)
        if not tr:
            return {"committed": True, "skipped": "transcript_unreadable"}
        return shared.evaluate_session_against_shared(ctx, tr, sid, **kw)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fold_microskills(ctx, adapter, run_dir, session_id, injected=None, imported=False,
                      transcript_hash="", native_id="", injected_forms=None,
                      event_at=None, transcript_path="", authoritative=None,
                      exposure_boundary=None):
    profile = ctx.config.microskills
    if profile == "off":
        return None
    from tokeneconomizer.microskills import PrefixStage
    icfg = _microskills_config(ctx, profile)
    # Paused once the host's CLI said it is not signed in (`sidecall.paused`): the free layer
    # still learns. A session read from the agent's history never calls a model: the free
    # layer learns from it, and the proposer waits for sessions the plugin sees end.
    runner = None
    if icfg.paid and not imported:
        runner = (sidecall.runner_for(ctx.host.name, ctx.config, role="proposer", env=ctx.env)
                  if not sidecall.paused(ctx.host.name, ctx.root)
                  else sidecall.local_runner("proposer", ctx.config, env=ctx.env))
    stage = PrefixStage(icfg, ctx.repo.label, ctx.mech_dir, False, runner=runner,
                        optimizer_model="agent", adapter=adapter, agent=ctx.host.name)
    srow = {"resolved": None}
    logical_sid = native_id or session_id
    task = {
        "instance_id": session_id,
        "native_session_id": logical_sid,
        "content_hash": transcript_hash or "",
    }
    if injected is not None:
        task["injected_ids"] = injected
    if injected_forms:
        task["injected_forms"] = dict(injected_forms)
    if authoritative is not None:
        task["authoritative"] = bool(authoritative)
    if exposure_boundary:
        task["exposure_boundary"] = dict(exposure_boundary)
    tr_path = os.path.join(run_dir, "transcript.jsonl")
    c_hash = transcript_hash or shared.observation_hash(tr_path)
    if ctx.config.shared_knowledge_dir:
        # Saved with the evidence, so the publication survives any interruption after it.
        task["publish_shared"] = {
            "transcript": transcript_path or "", "event_at": event_at,
            "source_type": "historical" if imported else "deterministic"}
    task["content_hash"] = c_hash
    opt_tokens, reason = stage.after_task(task, {}, run_dir, srow)
    rendered = stage.render(repo_root=ctx.repo.root) or ""
    shared_pending = False
    env_dist = getattr(stage.distiller, "env", stage.distiller)
    if getattr(env_dist, "shared_obligations", None):
        cur = f"{(env_dist.last_digest or {}).get('native_id') or session_id}|{c_hash}"
        settled = settle_shared_obligations(ctx, env_dist, traces={cur: tr_path})
        shared_pending = not settled["complete"]
    from tokeneconomizer.microskills import envfacts as _envfacts, safety as _safety
    env_dist_obj = getattr(stage.distiller, "env", stage.distiller)
    prior = ctx.store.read("injection.json") or {}
    ctx.store.write("injection.json", {
        "profile": profile, "reason": reason, "rendered": rendered,
        "rendered_ids": stage.injected_ids(),
        "extraction_version": getattr(env_dist_obj, "extraction_version", icfg.extraction_version),
        "evidence_schema": getattr(env_dist_obj, "evidence_schema",
                                   _envfacts.EVIDENCE_SCHEMA_VERSION),
        "policy_version": _safety.POLICY_VERSION,
        "last_session_id": session_id,
        "facts": srow.get("manual_facts"), "updated": time.time(),
        "sessions": int(prior.get("sessions", 0)) + 1,
        "imported_sessions": int(prior.get("imported_sessions", 0)) + bool(imported)})
    return {"optimizer_tokens": float(opt_tokens or 0), "rendered_chars": len(rendered),
            "shared_pending": shared_pending}


class Busy(RuntimeError):
    """Another fold holds this repository's learning state."""


def forget_microskills(ctx, ids, undo=False):
    """`te microskills forget` (`unforget` with `undo`): forget the facts `ids` in this
    repository's learning state, so that no later fold learns them again, and render the cached
    block again without them (with them, for `unforget`). Returns [(id, changed, claim)];
    raises KeyError with the unknown ids, changing nothing, and `Busy` when a fold holds the
    state longer than the lock waits."""
    from tokeneconomizer.microskills import PrefixStage, forget_facts
    adapter = LiveAdapter(ctx.host, ctx.repo.root, vocabulary=ctx.config.vocabulary,
                          catalog={}, protect=ctx.config.toolprune_protect)
    vocab = adapter.env_vocabulary()
    with ctx.store.locked("mechanisms") as got:
        if not got:
            raise Busy("a fold of this repository's sessions holds its state")
        out = forget_facts(ctx.repo.label, ctx.mech_dir, ids, vocab=vocab, undo=undo)
        prior = ctx.store.read("injection.json")
        profile = (ctx.config.microskills if ctx.config.microskills != "off"
                   else (prior or {}).get("profile"))
        if not any(changed for _, changed, _ in out) or prior is None or not profile:
            return out
        stage = PrefixStage(_microskills_config(ctx, profile), ctx.repo.label, ctx.mech_dir,
                            False, adapter=adapter, agent=ctx.host.name)
        rendered = stage.render(repo_root=ctx.repo.root) or ""
        facts = dict(stage.distiller.debug_row()) if stage.distiller else {}
        # What only a fold knows (the last session's verdicts) stays as the fold left it.
        facts.update({k: v for k, v in (prior.get("facts") or {}).items()
                      if k.startswith("_") and k not in facts})
        from tokeneconomizer.microskills import safety as _safety
        ctx.store.write("injection.json", dict(
            prior, rendered=rendered, rendered_ids=stage.injected_ids(), facts=facts,
            policy_version=_safety.POLICY_VERSION, updated=time.time()))
    return out


def enough_evidence(sessions, prompts, cfg, high_risk=False):
    """Has a never-used tool gone unused long enough to be left out? Over `toolprune_evidence`
    prompts spread across at least `toolprune_min_sessions` sessions, or over
    `toolprune_sessions` sessions however short; a high-risk tool needs HIGH_RISK_FACTOR times
    the prompts and the sessions. Prompts let long sessions count for more; the floor keeps one
    session's prompts -- one piece of work -- from deciding alone (in recorded sessions that is
    what pruned tools a later session needed)."""
    k = live_adapter.HIGH_RISK_FACTOR if high_risk else 1
    return ((sessions >= cfg.toolprune_min_sessions and prompts >= cfg.toolprune_evidence * k)
            or sessions >= cfg.toolprune_sessions * k)


def _fold_toolprune(ctx, adapter, run_dir, session_id, transcript=None, workdir=None,
                    prompts=None, imported=False, resumed=False):
    """Tool pruning's evidence: the sessions a tool went unused (`ToolingStage`'s streaks) and
    the prompts those sessions ran (`prompt_streaks`), weighed by `enough_evidence`. A list
    applies from a later session, since a running session keeps the tools it started with.
    `prompts` is None where the log does not say, and the session counts as one prompt.

    A session read from the agent's history (`imported`) adds its evidence and changes nothing
    else: no deny rule is held, written or given back. Once a repository has such sessions, the
    sessions the plugin saw are also counted on their own (`live_streaks`), and `auto` holds
    only what they alone are enough evidence for; the rest of the proposal waits for
    `toolprune apply`, and the next session start says so."""
    if not denylist.supports(ctx.host.name) or ctx.config.toolprune == "off":
        return None
    if resumed and ctx.host.name == "codex":
        # A resumed conversation was counted once already; Codex's capability profile counts
        # whole sessions only, so the resumption adds nothing to it.
        return None
    if ctx.host.name == "codex":
        return _fold_toolprune_codex(ctx, adapter, session_id, transcript, workdir, prompts)
    host = ctx.host.name
    from tokeneconomizer.config import ToolingConfig
    from tokeneconomizer.toolprune import ToolingStage
    st = ctx.store.read("untool.json") or {}
    # The stage proposes never-used tools unused for the session floor; `enough_evidence`
    # decides among them.
    stage = ToolingStage(ToolingConfig(evidence=max(1, ctx.config.toolprune_min_sessions)),
                         host, "agent",
                         adapter=adapter, repo=ctx.repo.label, results_root=ctx.mech_dir,
                         fresh=True)
    stage.used_tools = set(st.get("used_tools", []))
    stage.tool_unused_streaks = {k: int(v) for k, v in (st.get("streaks") or {}).items()}
    # A session from before prompts were counted counts as one prompt.
    prompt_streaks = {k: int(v) for k, v in
                      (st.get("prompt_streaks") or stage.tool_unused_streaks).items()}
    stage.catalog_tools = set(st.get("catalog_tools", []))
    stage.catalog_desc = dict(st.get("catalog_desc") or {})
    applied = denylist.applied_for(ctx.store, ctx.repo.root, ctx.host.name)
    kept = set(denylist.kept_for(ctx.store, ctx.repo.root, ctx.host.name))   # given back
    # Read the session's catalog even when it ran under a deny list. The stage skips a masked
    # session's catalog, but here the catalog is only ever added to, so a shorter list removes
    # nothing, and skipping it would keep out every tool that first appears later.
    stage._exclude_tools = []
    # A tool that has since become protected (the web tools, from this version on) comes back:
    # remove the plugin's OWN deny rule for it. Only rules it recorded adding, never one the
    # person wrote, and only in the direction of giving a tool back.
    protected = adapter.protected_tools()
    restored = []
    if not imported and any(t in protected for t in applied) and not ctx.config.shadow:
        try:
            restored = denylist.restore(ctx.repo.root, ctx.store,
                                      [t for t in applied if t in protected], host=host)
        except RuntimeError:            # an unreadable or redirected settings file: leave it
            restored = []
    if restored:
        applied = denylist.applied_for(ctx.store, ctx.repo.root, ctx.host.name)
    # The stage warns once per STREAM when no catalog parses -- a harness defect signal there.
    # Here a stage lives for one fold, and a session that called no tool legitimately has no
    # observed catalog; the source (or its absence) is recorded in untool.json instead.
    stage._warned_no_catalog = True
    srow = {}
    before = dict(stage.tool_unused_streaks)
    stage.after_task({"instance_id": session_id},
                     {"untooled_excluded": stage._exclude_tools}, run_dir, srow)
    if resumed:
        # The conversation was counted as one session already: a tool it used since resets
        # its streak, and nothing unused counts a second time.
        for t, n in list(stage.tool_unused_streaks.items()):
            if n == before.get(t, 0) + 1:
                stage.tool_unused_streaks[t] = before.get(t, 0)
            elif t not in before and n == 1:
                stage.tool_unused_streaks.pop(t)
    for t, n in stage.tool_unused_streaks.items():
        if n == 0:
            prompt_streaks[t] = 0                          # used
        elif n == before.get(t, 0) + 1:                    # unused this session
            prompt_streaks[t] = prompt_streaks.get(t, 0) + (1 if prompts is None else prompts)
    # The same streaks over the plugin's own sessions alone, once history was imported.
    imported_n = int(st.get("imported_sessions", 0)) + bool(imported)
    live_streaks = {k: int(v) for k, v in (st.get("live_streaks") or {}).items()}
    live_prompts = {k: int(v) for k, v in (st.get("live_prompt_streaks") or {}).items()}
    if not imported:
        for t, n in stage.tool_unused_streaks.items():
            if n == 0:
                live_streaks[t] = live_prompts[t] = 0
            elif n == before.get(t, 0) + 1:
                live_streaks[t] = live_streaks.get(t, 0) + 1
                live_prompts[t] = live_prompts.get(t, 0) + (1 if prompts is None else prompts)
    sessions = int(st.get("sessions", 0)) + (0 if resumed else 1)
    raw = [t for t in stage.build_tools({"instance_id": f"after-{session_id}"}, sessions) or []
           if enough_evidence(stage.tool_unused_streaks.get(t, 0), prompt_streaks.get(t, 0),
                              ctx.config, high_risk=t in live_adapter.HIGH_RISK)]
    doc = {"used_tools": sorted(stage.used_tools), "streaks": stage.tool_unused_streaks,
           "prompt_streaks": prompt_streaks,
           "catalog_tools": sorted(stage.catalog_tools), "catalog_desc": stage.catalog_desc,
           # A session with no tool call and no catalog parses none; the last source still
           # describes the catalog.
           "catalog_source": srow.get("untool_catalog_source") or st.get("catalog_source"),
           "sessions": sessions, "prompts": int(st.get("prompts", 0)) + (prompts or 0),
           "updated": time.time()}
    if imported_n:
        doc.update({"imported_sessions": imported_n,
                    "imported_prompts": int(st.get("imported_prompts", 0))
                    + ((prompts or 0) if imported else 0),
                    "live_streaks": live_streaks, "live_prompt_streaks": live_prompts})
    if host == "copilot":
        # Copilot's only persistent lever is a whole MCP server (see `denylist`).
        servers = trace.copilot_mcp_servers(ctx.env)
        proposal = [s for s in denylist.copilot_server_proposal(
            raw, stage.catalog_tools, stage.used_tools, servers)
            if s not in applied and s not in kept]
        doc["servers"] = _server_summary(stage, servers, prompt_streaks)
    else:
        proposal = [t for t in raw if t not in applied and t not in kept]
    doc["proposal"] = proposal
    doc["new_in_proposal"] = sorted(set(proposal) - set(st.get("proposal", [])))
    if imported:
        # A session from the agent's history writes nothing and drops nothing that waits; what
        # it proposes waits for `toolprune apply`.
        for key in ("auto_pending", "auto_apply_refused"):
            if st.get(key):
                doc[key] = st[key]
        held = set((doc.get("auto_pending") or {}).get("items") or [])
        doc["needs_apply"] = [t for t in proposal if t not in held]
    elif ctx.config.toolprune == "auto" and proposal and not ctx.config.shadow:
        held = proposal
        if imported_n:
            # The plugin's own sessions must be enough evidence alone: what rests on history
            # waits for `toolprune apply`.
            held = [t for t in proposal if enough_evidence(
                live_streaks.get(t, 0), live_prompts.get(t, 0), ctx.config,
                high_risk=t in live_adapter.HIGH_RISK)]
            doc["needs_apply"] = [t for t in proposal if t not in held]
        if held:
            _hold(doc, st, held, ctx.repo.root)
    if restored:
        doc["restored_protected"] = restored
    ctx.store.write("untool.json", doc)
    return {"proposal": doc["proposal"], "pending": bool(doc.get("auto_pending")),
            "restored": restored}


def _server_summary(stage, servers, prompt_streaks):
    """{server: {tools, used, unused_sessions, unused_prompts}} -- the Copilot evidence at the
    unit it acts on: a server's least-evidenced tool."""
    out = {}
    for t in stage.catalog_tools:
        s = trace.mcp_server_of(t, servers)
        if not s:
            continue
        e = out.setdefault(s, {"tools": 0, "used": False, "unused_sessions": None,
                               "unused_prompts": None})
        e["tools"] += 1
        e["used"] = e["used"] or t in stage.used_tools
        for key, n in (("unused_sessions", stage.tool_unused_streaks.get(t, 0)),
                       ("unused_prompts", prompt_streaks.get(t, 0))):
            e[key] = int(n) if e[key] is None else min(e[key], int(n))
    return out


def _fold_toolprune_codex(ctx, adapter, session_id, transcript, workdir, prompts=None):
    """Codex: the experiments' capability controller (`codex_untool.CodexUntoolProfile`, driven
    through `ToolingStage`) decides which packages went unused, over a trace that carries the
    model's own `exec` calls (`trace.codex_capability_trace`). Two live adaptations:

      * the session ran under the capabilities the PERSON applied, not the profile's own mask
        (a plugin launches nothing), so the observation is recorded against the applied set;
      * a package is proposed only once the profile has demoted it AND it was loaded, and
        unused, long enough by `enough_evidence` (x3 for image/media, the high-risk package),
        with no use ever -- the profile alone demotes collaboration after one unused task, which
        was right for a sealed benchmark stream and is too quick for a person's sessions. The
        profile counts sessions; the prompts are counted here (`loaded_prompts`)."""
    from tokeneconomizer.config import ToolingConfig
    from tokeneconomizer.toolprune import ToolingStage
    if not transcript or not workdir:
        return None
    cap_dir = os.path.join(workdir, "capabilities")
    os.makedirs(cap_dir, exist_ok=True)
    cap_trace = os.path.join(cap_dir, "trace.jsonl")
    if trace.codex_capability_trace(transcript, cap_trace) is None:
        return None
    run_dir = _run_dir(cap_dir, cap_trace)
    stage = ToolingStage(ToolingConfig(codex_untool=True), "codex", "agent", adapter=adapter,
                         repo=ctx.repo.label, results_root=ctx.mech_dir, fresh=False)
    stage._warned_no_catalog = True
    stage.build_tools({"instance_id": session_id}, 0)
    applied = denylist.applied_for(ctx.store, ctx.repo.root, ctx.host.name)
    kept = set(denylist.kept_for(ctx.store, ctx.repo.root, ctx.host.name))   # given back
    # The packages this session ran without, read before any is given back below.
    stage.codex_profile._pending["logical_capabilities"] = sorted(applied)
    # A package that has since become protected comes back, as a tool does on the other
    # agents: only the plugin's own lines, and only toward giving it back.
    protected = adapter.protected_tools()
    restored = []
    # Never in a config the repository commits.
    if (any(c in protected for c in applied) and not ctx.config.shadow
            and not denylist._git_tracked(ctx.repo.root, denylist.CODEX_CONFIG_REL)):
        try:
            restored = denylist.restore(ctx.repo.root, ctx.store,
                                        [c for c in applied if c in protected], host="codex")
        except (RuntimeError, OSError, ValueError):     # unreadable or redirected: leave it
            restored = []
    if restored:
        applied = denylist.applied_for(ctx.store, ctx.repo.root, ctx.host.name)
    loaded_before = dict(stage.codex_profile.state.get("loaded_exposures") or {})
    srow = {}
    stage.after_task({"instance_id": session_id}, {}, run_dir, srow)
    state = stage.codex_profile.state
    ever_used = set(state.get("ever_completed") or ())
    loaded = state.get("loaded_exposures") or {}
    prior = ctx.store.read("untool.json") or {}
    # A session from before prompts were counted counts as one prompt.
    loaded_prompts = dict(prior.get("loaded_prompts") or
                          {c: int(n) for c, n in loaded_before.items()})
    for c in denylist.CODEX_LIVE_CAPABILITIES:
        if int(loaded.get(c, 0)) > int(loaded_before.get(c, 0)):     # loaded this session
            loaded_prompts[c] = int(loaded_prompts.get(c, 0)) + (1 if prompts is None
                                                                 else prompts)
    proposal = [c for c in denylist.CODEX_LIVE_CAPABILITIES
                if c in (state.get("current_pruned") or ()) and c not in ever_used
                and c not in applied and c not in kept and c not in protected
                and enough_evidence(int(loaded.get(c, 0)), int(loaded_prompts.get(c, 0)),
                                    ctx.config, high_risk=c in CODEX_HIGH_RISK)]
    doc = {"sessions": int(state.get("tasks_completed") or 0), "catalog_source": "capabilities",
           "prompts": int(prior.get("prompts", 0)) + (prompts or 0),
           "capabilities": {c: {"loaded_sessions": int(loaded.get(c, 0)),
                                "loaded_prompts": int(loaded_prompts.get(c, 0)),
                                "unused_sessions": int((state.get("zero_attempt_exposures")
                                                        or {}).get(c, 0)),
                                "used": c in ever_used}
                            for c in denylist.CODEX_LIVE_CAPABILITIES},
           "loaded_prompts": loaded_prompts,
           "proposal": proposal, "updated": time.time(),
           "new_in_proposal": sorted(set(proposal) - set(prior.get("proposal", [])))}
    if ctx.config.toolprune == "auto" and proposal and not ctx.config.shadow:
        _hold(doc, prior, proposal, ctx.repo.root)
    ctx.store.write("untool.json", doc)
    return {"proposal": doc["proposal"], "pending": bool(doc.get("auto_pending")),
            "restored": restored}


def unprotected(ctx, items):
    """`items` less what is protected now: a list stored before a tool or package was
    protected must not write it later."""
    if ctx.host.name == "copilot":      # its lists name MCP servers, not tools
        return list(items)
    protected = LiveAdapter(ctx.host, ctx.repo.root,
                            protect=ctx.config.toolprune_protect).protected_tools()
    return [t for t in items if t not in protected]


def _hold(doc, prior, proposal, root):
    """`auto`: keep the proposal as pending for `apply_pending`, from when it first waited. A
    refusal to write the file (a committed or unparseable one) stands until a write succeeds."""
    pend = prior.get("auto_pending") or {}
    doc["auto_pending"] = {"items": list(proposal), "root": root,
                           "since": pend.get("since") or time.time()}
    if prior.get("auto_apply_refused"):
        doc["auto_apply_refused"] = prior["auto_apply_refused"]


def last_activity(ctx):
    """When a session of this repository on this agent last did anything: a hook call (its
    record's write) or a line in its own session log, whichever is later; 0 when none did."""
    latest = 0.0
    sess_dir = ctx.store.path("sessions")
    try:
        names = [n for n in os.listdir(sess_dir) if n.endswith(".json")]
    except OSError:
        return latest
    for name in names:
        try:
            latest = max(latest, os.path.getmtime(os.path.join(sess_dir, name)))
        except OSError:
            continue
        tp = (ctx.store.read(os.path.join("sessions", name)) or {}).get("transcript")
        try:
            latest = max(latest, os.path.getmtime(tp)) if tp else latest
        except OSError:
            pass
    return latest


def apply_pending(ctx, now=None):
    """Write the pending `auto` deny list once the repository has been quiet long enough (see
    PENDING_MAX_S). Returns the seconds to wait before looking again, or None when there is
    nothing left to wait for: written, refused, given back or applied by hand meanwhile, or
    `toolprune` is no longer `auto`."""
    now = now or time.time()
    if os.path.exists(ctx.store.path(".reconcile-journal.json")):
        with ctx.store.locked("fold", timeout=5.0) as fgot:
            if not fgot:
                return min(5.0, float(WAITER_POLL_S))
            from . import history
            history.recover_reconcile_journal(ctx.store)
    with ctx.store.locked("mechanisms") as got:
        if not got:
            return min(5.0, float(WAITER_POLL_S))
        unt = ctx.store.read("untool.json") or {}
        pend = unt.get("auto_pending")
        if not pend:
            return None
        root = pend.get("root") or ctx.repo.root
        done = set(denylist.applied_for(ctx.store, root, ctx.host.name))
        done |= set(denylist.kept_for(ctx.store, root, ctx.host.name))
        items = unprotected(ctx, [t for t in pend.get("items") or [] if t not in done])
        if items and ctx.config.toolprune == "auto" and not ctx.config.shadow:
            idle = now - last_activity(ctx)
            quiet_s = ctx.config.toolprune_quiet_minutes * 60
            waited = now - float(pend.get("since") or now)
            if idle < quiet_s and waited < PENDING_MAX_S:
                return min(quiet_s - idle, PENDING_MAX_S - waited)
            try:
                unt["auto_applied"] = denylist.apply(root, items, ctx.store, host=ctx.host.name)
                unt["proposal"] = [t for t in unt.get("proposal") or [] if t not in items]
                unt.pop("auto_apply_refused", None)
            except RuntimeError as e:      # an unreadable, committed or redirected file
                unt["auto_apply_refused"] = str(e)
        # A tool protected while the list waited leaves the proposal too.
        if "proposal" in unt:
            unt["proposal"] = unprotected(ctx, unt["proposal"] or [])
        unt.pop("auto_pending", None)
        ctx.store.write("untool.json", unt)
        return None


def schedule_pending(ctx):
    """Look at the pending deny list now and, if it has to wait, leave a detached
    `te toolprune apply-pending` to write it later (only the look, when TE_FOLD_SYNC=1)."""
    wait = apply_pending(ctx)
    if wait is not None and ctx.env.get("TE_FOLD_SYNC") != "1":
        ctx.spawn(["toolprune", "apply-pending"], "fold.log")
    return wait


# Rarely used, but expensive to lose when a session needs it -- the Codex counterpart of
# adapter.HIGH_RISK (NotebookEdit on Claude Code).
CODEX_HIGH_RISK = frozenset({"image_media"})


# What `history` records of an import of the agent's earlier sessions (see there). While one
# runs, or waits to resume, no live session is folded: folding treats each session as the
# newest so far, so the import's older sessions must all come first.
HISTORY = "history.json"
HISTORY_BLOCKING = ("running", "partial")


def import_blocks(ctx, now=None):
    """Is an import of earlier sessions under way here, so that a live fold must wait?"""
    doc = ctx.store.read(HISTORY)
    if not isinstance(doc, dict) or doc.get("state") not in HISTORY_BLOCKING:
        return False
    if doc.get("state") == "running":
        from . import history
        if history._stale(doc, time.time() if now is None else now):
            return False
    return True


def fold_session(ctx, session_id, transcript_path=None, *, pending=False):
    """Fold one finished session. Returns the ledger record, or None if already folded -- or
    if it is left for later: the fold lock stayed busy, or an import of earlier sessions is
    under way (the session stays pending, and the import folds it once it is done, else the
    next session start does). That is checked before the lock is taken too, so that a fold
    never waits on an import's lock."""
    if import_blocks(ctx):
        return None
    with ctx.store.locked("fold", timeout=FOLD_LOCK_WAIT_S) as got:
        if not got or import_blocks(ctx):
            return None
        from . import history
        history.recover_reconcile_journal(ctx.store)
        return fold_locked(ctx, session_id, transcript_path, pending=pending)


def fold_locked(ctx, session_id, transcript_path=None, imported=False, span=None, *, pending=False):
    """`fold_session` for a caller that holds the "fold" lock (the history import holds it for
    its whole run). With `imported`, the session is one from the agent's history, read once
    and only to learn from (see `history`): it is scored against the tools its own log shows,
    no model is called, no deny rule is held, written or given back, and its ledger record and
    `folded.json` entry say `imported`. `span` is (started, ended) for a session the plugin
    never recorded."""
    sess_name = os.path.join("sessions", f"{session_id}.json")
    folded = ctx.store.read("folded.json") or {}
    prior = folded.get(session_id)
    if session_id in folded:
        # Folded before. Folded again only when its transcript has grown or changed since (a
        # resumed conversation): the learning ledger then credits only what is new.
        if not isinstance(prior, dict) or prior.get("excluded") or not prior.get("content_hash"):
            return None
        tp = transcript_path or prior.get("transcript") or ""
        if not tp or _file_sha256(tp) in ("", prior["content_hash"]):
            return None
    sess = {} if imported else (ctx.store.read(sess_name) or {})
    if imported:
        transcript = transcript_path or (prior or {}).get("transcript")
    else:
        try:
            transcript = ctx.host.complete(transcript_path or sess.get("transcript")
                                           or (prior or {}).get("transcript"), session_id,
                                           sess.get("cwd") or ctx.repo.root, sess)
        except FoldLater:
            return None
    if pending and session_id in folded and not _pending_resume(
        ctx, sess, prior, transcript, time.time(), STALE_S
    ):
        return None
    started, ended = span or (sess.get("started"), sess.get("ended"))
    if prior and not imported and ended and ended <= (prior.get("at") or 0):
        # Older r3.3 session documents can retain the end of the earlier invocation.
        ended = None
    record = {"kind": "session", "session_id": session_id, "host": ctx.host.name,
              "repo": ctx.repo.label, "folded_at": time.time(),
              "started": started, "ended": ended, "shadow": ctx.config.shadow}
    if imported:
        record["imported"] = True
    from . import history
    transcript_hash = _file_sha256(transcript)
    if prior is not None and transcript_hash in ("", (prior or {}).get("content_hash")):
        return None
    native_id, authoritative = native_identity(ctx.host, transcript, session_id)
    if reason := history.source_exclusion(ctx, transcript, session_id, historical=imported):
        return dict(record, error=reason)
    if native_id and native_id != session_id:
        if reason := history.source_exclusion(ctx, transcript, native_id, historical=imported):
            return dict(record, error=reason)
    # Exact-copy deduplication across aliases, copied files, and multi-profile imports. Under
    # an authoritative native id, identical bytes are a copy only of the same conversation
    # (Antigravity keeps the id outside the transcript, so two conversations can match).
    if transcript_hash and prior is None and any(
        isinstance(v, dict) and v.get("content_hash") == transcript_hash
        and (not authoritative or not v.get("native_session_id")
             or v.get("native_session_id") == native_id)
        for v in folded.values()
    ):
        entry = {"at": time.time(), "transcript": transcript,
                 "content_hash": transcript_hash, "native_session_id": native_id,
                 "deduplicated": True}
        if imported:
            entry["imported"] = True
        folded[session_id] = entry
        ctx.store.write("folded.json", folded)
        return dict(record, deduplicated=True, native_session_id=native_id)
    # Another fold id, or this one before, already folded this conversation: a resumption.
    resumed = prior is not None or (bool(native_id) and any(
        isinstance(v, dict) and v.get("native_session_id") == native_id
        and not v.get("excluded") for k, v in folded.items() if k != session_id))
    if resumed:
        record["resumed"] = True
    event_at = ended or (sess.get("updated") if resumed else None) or started or time.time()
    workdir = tempfile.mkdtemp(prefix="te-fold-")
    try:
        trace_path = ctx.host.mechanism_trace(transcript, workdir) if transcript else None
        try:
            prompts = ctx.host.prompt_count(transcript) if transcript else None
        except (OSError, ValueError):
            prompts = None
        record["prompts"] = prompts
        if not trace_path:
            record["error"] = "transcript unreadable"
        else:
            run_dir = _run_dir(workdir, trace_path)
            # An earlier session is scored against the tools its own log shows (used, listed),
            # never today's catalog: a tool installed since would count as unused in it.
            catalog = {} if imported else load_catalog(ctx.root, ctx.host.name)
            adapter = LiveAdapter(ctx.host, ctx.repo.root, vocabulary=ctx.config.vocabulary,
                                  catalog=catalog, protect=ctx.config.toolprune_protect)
            with ctx.store.locked("mechanisms") as got:
                if not got:
                    return None
                inj = _fold_microskills(ctx, adapter, run_dir, session_id,
                                        injected=sess.get("injected_ids"), imported=imported,
                                        transcript_hash=transcript_hash, native_id=native_id,
                                        injected_forms=sess.get("injected_forms"),
                                        event_at=event_at, transcript_path=transcript or "",
                                        authoritative=authoritative,
                                        exposure_boundary=_exposure_boundary(
                                            ctx, transcript, sess))
                # A session that ran no prompt is no evidence about the tools.
                unt = None if prompts == 0 else _fold_toolprune(
                    ctx, adapter, run_dir, session_id, transcript=transcript,
                    workdir=workdir, prompts=prompts, imported=imported, resumed=resumed)
            record["injection"] = inj
            record["untool"] = unt
            if unt and unt.get("pending") and not imported:
                schedule_pending(ctx)
            if not imported:
                ctx.host.settle(transcript)
            usage = ctx.host.session_usage(transcript)
            eff, priced_by = accounting.effective(usage)
            record.update({k: usage.get(k) for k in (
                "model", "requests", "input_tokens", "cache_read_input_tokens",
                "cache_creation_input_tokens", "output_tokens")})
            if usage.get("cache_creation_1h_input_tokens"):
                record["cache_creation_1h_input_tokens"] = usage["cache_creation_1h_input_tokens"]
            record["effective_tokens"], record["priced_by"] = eff, priced_by
        turns = sess.get("turns") or []
        record.update({
            "turns": len(turns),
            "nudges": int(sess.get("nudges", 0)), "aborts": int(sess.get("aborts", 0)),
            "injected_chars": int(sess.get("injected_chars", 0)),
            # A session from before the plugin ran under no deny list of its.
            "untool_applied": [] if imported else denylist.applied_for(
                ctx.store, ctx.repo.root, ctx.host.name),
            "overhead": {
                "optimizer_tokens": ((record.get("injection") or {}).get("optimizer_tokens")
                                     or 0),
                "spiral_judge_tokens": float(sess.get("judge_tokens", 0) or 0),
                "spiral_nudge_writer_tokens": float(sess.get("writer_tokens", 0) or 0)}})
        ctx.store.upsert_jsonl("ledger.jsonl", record, ("kind", "session_id"))
        entry = {"at": time.time(), "transcript": transcript}
        try:
            # The bytes folded: a later, longer transcript that starts with them is a
            # continuation (`history.appended_since_fold`).
            entry["size"] = os.path.getsize(transcript) if transcript else 0
        except OSError:
            pass
        if isinstance(prior, dict):
            entry["first_at"] = prior.get("first_at") or prior.get("at")
            entry["folds"] = int(prior.get("folds") or 1) + 1
        if transcript_hash:
            entry["content_hash"] = transcript_hash
        if native_id:
            entry["native_session_id"] = native_id
        if imported:
            entry["imported"] = True
        folded[session_id] = entry
        ctx.store.write("folded.json", folded)
        # The fold index already records completion. Hooks own the session document.
        return record
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _quiet(ctx, sess, transcript, now, stale_s):
    try:
        return now - ctx.host.last_active(transcript or "", sess) >= stale_s
    except OSError:
        return False


def _pending_resume(ctx, sess, prior, transcript, now, stale_s):
    from . import history

    if not isinstance(prior, dict) or prior.get("excluded") or prior.get("deduplicated"):
        return False
    folded_at = prior.get("at")
    if not isinstance(folded_at, (int, float)):
        return False
    # Housekeeping written after SessionEnd is insufficient without a new hook.
    if (sess.get("updated") or 0) <= folded_at:
        return False
    if (sess.get("ended") or 0) <= folded_at and not _quiet(ctx, sess, transcript, now, stale_s):
        return False
    return history.appended_since_fold(prior, transcript)


def pending_sessions(ctx, exclude=(), stale_s=STALE_S, now=None):
    """Recorded sessions that ended or went quiet before their latest fold."""
    now = now or time.time()
    folded = ctx.store.read("folded.json") or {}
    out = []
    base = ctx.store.path("sessions")
    if not os.path.isdir(base):
        return []
    for name in os.listdir(base):
        if not name.endswith(".json"):
            continue
        sid = name[:-5]
        if sid in exclude:
            continue
        sess = ctx.store.read(os.path.join("sessions", name)) or {}
        transcript = sess.get("transcript")
        if sid in folded:
            if not _pending_resume(ctx, sess, folded[sid], transcript, now, stale_s):
                continue
        elif not (sess.get("ended") or _quiet(ctx, sess, transcript, now, stale_s)):
            continue
        out.append((float(sess.get("started") or 0), sid))
    # Oldest first: the sessions a migration hands over are folded in the order they ran.
    return [sid for _, sid in sorted(out)]


def spawn_fold(ctx, session_ids, *, pending=False):
    """Fold sessions in a detached process (inline when TE_FOLD_SYNC=1, for tests). Not while
    an import of earlier sessions is under way: it folds them once it is done."""
    if not session_ids or import_blocks(ctx):
        return None
    if ctx.env.get("TE_FOLD_SYNC") == "1":
        return [fold_session(ctx, sid, pending=pending) for sid in session_ids]
    args = ["fold", "--pending"] if pending else ["fold"]
    return ctx.spawn(args + [a for sid in session_ids for a in ("--session", sid)], "fold.log")
