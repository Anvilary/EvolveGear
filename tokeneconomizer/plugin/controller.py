"""`LiveController`: what the plugin does at each hook.

    SessionStart      inject the repository's micro-skills (cached by the last fold), and
                      fold any earlier session that ended without its SessionEnd being seen;
                      the first time in a repository (Claude Code, with `history_import`
                      on), start the import of its sessions from before the plugin
                      (`history`), in the background; with `repomap` on, refresh a stale map
                      in the background
    UserPromptSubmit  open a prompt-turn for the loop guard; on a session's first prompt, add
                      the repository map (`repomap=on`)
    PostToolUse       fold the call into the turn's guard; a redirect when it first says the
                      turn is stuck, then a notice to the person saying how to stop it
    Stop              close the turn; an ended-green turn feeds the repository's envelope
    SessionEnd        hand the session to a detached `te fold`

Every handler returns quickly and fails open. A hook that raises would break the user's session
for a cost optimization, so `hook.main` turns any exception into an empty output, and nothing
here waits on the network: injection reads a cached render, and the only model call a hook can
cause -- the sampled stuck judge -- runs only when the guard's free gate is open, and then in a
detached job (`judge`), never in the hook itself.

Every visible action is announced in one `systemMessage` line, so a person can see why the agent
changed course; `shadow` computes and logs every decision without acting on any of them.
"""
import hashlib
import os
import time
import traceback

from .. import loopguard
from ..trace import droid as droid_trace
from . import denylist, fold, history, hookqueue, repomap, repos, shared, sidecall
from .hosts import merge_outputs
from .paths import ensure_launcher


def _transcript_size(path):
    """Bytes in the session's transcript now, 0 when there is none yet."""
    try:
        return os.path.getsize(path) if path else 0
    except (OSError, TypeError):
        return 0


TURN_HISTORY = 200

# Droid versions whose PostToolUse drops failed tool calls (#231), as [first,
# past-last): 1.12.0 and 1.12.1 are the versions verified to drop them. 0.233.0
# still dispatches failures, and a later release may restore the dispatch, so the
# range is bounded rather than open-ended: outside it the log is never read for
# failures, and a failure PostToolUse already folded is never counted twice.
_DROID_DROPS_FAILURES = ((1, 12, 0), (1, 13, 0))


class LiveController:
    def __init__(self, ctx, payload):
        self.ctx = ctx
        self.p = payload or {}
        self.host = ctx.host
        self.store = ctx.store
        self.cfg = ctx.config
        self.sid = self.host.session_id(self.p)
        self.replaying = False      # a queued event applied later: no one reads its answer

    # ---- plumbing -----------------------------------------------------------------------
    def _sess_name(self):
        return os.path.join("sessions", f"{self.sid}.json")

    def _session(self):
        s = self.store.read(self._sess_name())
        if not isinstance(s, dict):
            # Where the session started (its first hook's directory): what `repos` resolves
            # to tell which repository the session belongs to, when its log does not say.
            s = {"session_id": self.sid, "host": self.host.name, "started": time.time(),
                 "cwd": self.host.cwd(self.p, self.ctx.env), "turns": [], "nudges": 0,
                 "aborts": 0, "judge_tokens": 0.0, "writer_tokens": 0.0,
                 **self.host.session_state(self.ctx.env)}
        return s

    def _save(self, s):
        tp = self.host.transcript(self.p)
        if tp:
            s["transcript"] = tp
        s["updated"] = time.time()
        self.store.write(self._sess_name(), s)

    def _cmd(self, name):
        """How a person runs one of the plugin's commands on this host."""
        if self.host.name in ("claude", "copilot"):    # Copilot's TUI runs plugin commands too
            return f"/tokeneconomizer:{name}"
        if self.host.name == "pi":
            return f"/te {name}"                 # registered by the Pi extension
        if self.host.name == "codex":
            return f"$tokeneconomizer:{name}"    # the plugin's Codex skills
        return f"te --host {self.host.name} {name}"

    def _log(self, kind, **fields):
        self.store.append("events.jsonl", dict(
            fields, kind=kind, at=time.time(), session_id=self.sid, shadow=self.cfg.shadow))

    def handler(self, event):
        # PostToolUseFailure: Copilot reports a failed tool there, not in PostToolUse.
        return {"SessionStart": self.session_start, "UserPromptSubmit": self.user_prompt,
                "PostToolUse": self.post_tool, "PostToolUseFailure": self.post_tool,
                "Stop": self.stop, "SessionEnd": self.session_end}.get(event)

    def handle(self):
        # A payload without a session id is not a hook call any host makes; recording it would
        # leave an "unknown" session behind.
        if not self.cfg.enabled or not self.host.session_id(self.p):
            return {}
        self.ctx.settle()
        self.cfg = self.ctx.config
        event = self.p.get("hook_event_name") or ""
        if event in ("SessionStart", "UserPromptSubmit"):
            try:
                ensure_launcher(self.ctx.env)
            except OSError:
                self._record_error()
        handler = self.handler(event)
        return hookqueue.run(self, event, handler) if handler else {}

    # ---- SessionStart -----------------------------------------------------------------
    def session_start(self):
        source = self.p.get("source") or "startup"
        s = self._session()
        s["source"] = source
        if source == "resume":
            # The prior end belongs to the previous invocation of this conversation.
            s.pop("ended", None)
            s.pop("end_reason", None)
        s.setdefault("cwd", self.host.cwd(self.p, self.ctx.env))
        outputs = []
        seen = self.store.read("notices.json") or {}
        seen_before = dict(seen)

        if self.cfg.microskills != "off":
            from ..microskills import PrefixStage
            from .adapter import LiveAdapter

            adapter = LiveAdapter(self.host, self.ctx.repo.root, vocabulary=self.cfg.vocabulary,
                                  catalog={}, protect=self.cfg.toolprune_protect)
            stage = PrefixStage(fold._microskills_config(self.ctx, self.cfg.microskills),
                                self.ctx.repo.label, self.ctx.mech_dir, False,
                                adapter=adapter, agent=self.host.name)
            cwd = self.host.cwd(self.p, self.ctx.env)
            text = stage.render(
                repo_root=self.ctx.repo.root,
                cwd=cwd if self.cfg.microskills_retrieval == "conservative" else None,
            ) or ""
            rendered_ids = stage.injected_ids()
            rendered_forms = stage.rendered_forms()
            fresh = source in ("startup", "new", "clear", "compact")
            shared_ids = []
            if (fresh or not self.host.keeps_start_context) and self.cfg.shared_knowledge_dir:
                local_lines = [ln for ln in text.splitlines() if ln.startswith("- ")]
                rem_facts = max(0, self.cfg.microskills_max_facts - len(local_lines))
                rem_tokens = max(0, self.cfg.microskills_max_tokens - (len(text) // 4))
                shared_text, shared_ids = shared.select_for_injection(
                    self.ctx, local_claims=local_lines,
                    max_facts=rem_facts, max_tokens=rem_tokens, cwd=cwd,
                    local_fact_ids=rendered_ids,
                )
                if shared_text:
                    text = (text.rstrip("\n") + "\n" + shared_text) if text else shared_text
            if not fresh and not self.host.keeps_start_context:
                # Restore the original prefix only while the whole block still validates.
                if text != s.get("injected_text", ""):
                    text = ""
            if text and (fresh or not self.host.keeps_start_context):
                n_facts = sum(1 for ln in text.splitlines() if ln.startswith("- "))
                self._log("inject", chars=len(text), facts=n_facts, source=source,
                          shared_facts=len(shared_ids))
                if not self.cfg.shadow:
                    outputs.append(self.host.context("SessionStart", text))
                    s["injected_chars"] = len(text)
                    s["injected_text"] = text
                    s["injected_ids"] = list(rendered_ids)
                    s["injected_forms"] = dict(rendered_forms)
                    # Where in the transcript each fact first reached the agent: a form it ran
                    # before then (a compaction mid-session) is not adoption of the fact.
                    at = dict(s.get("injected_at_bytes") or {})
                    size = _transcript_size(self.p.get("transcript_path"))
                    for fid in rendered_ids:
                        at.setdefault(fid, size)
                    s["injected_at_bytes"] = at
                    s["start_injected_ids"] = list(rendered_ids)
                    if shared_ids:
                        s["shared_injected_ids"] = list(shared_ids)
                        s["start_shared_injected_ids"] = list(shared_ids)
                    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
                    if seen.get("injection") != digest:
                        if not self.host.suppress_start_info_notices:
                            outputs.append(self.host.notice(
                                f"TokenEconomizer: added {n_facts} learned fact(s) about "
                                f"{self.ctx.repo.label} to this session's context "
                                f"(review with `{self._cmd('microskills')}`)."))
                        seen["injection"] = digest

        if (self.cfg.toolprune != "off" and denylist.supports(self.host.name)
                and not self.cfg.shadow):
            outputs.extend(self._toolprune_notices(seen))

        pause = sidecall.paused(self.host.name, self.ctx.root)
        calls_a_model = "distiller" in self.cfg.microskills or self.cfg.loopguard != "off"
        if (pause and calls_a_model and not self.cfg.shadow
                and seen.get("sidecall_paused") != pause["at"]):
            # Pi answers with `/login` too when the model's provider is one this call did not
            # load, so its notice names the settings for that.
            why = {"copilot": " (with your own model key, Copilot does not pass it to the "
                              "plugin's hooks)",
                   "pi": " (Pi also answers this when the model's provider comes from an "
                         "extension, which these calls load only from `pi_extensions`; `pi_cli` "
                         "names the `pi` they run)"}.get(self.host.name, "")
            outputs.append(self.host.notice(
                f"TokenEconomizer: the plugin's own model calls go through "
                f"`{sidecall.call_name(self.host.name)}`, "
                f"which answered that it is not signed in{why}, so they are paused; facts that "
                f"need no model call are still learned, and the loop guard redirects only at its "
                f"backstop. `{self._cmd('config')} set microskills=on` (or `loopguard=on`) tries "
                f"again."))
            seen["sidecall_paused"] = pause["at"]

        note = repos.migration_notice(self.ctx.root, self._cmd("repos"))
        if note and not self.cfg.shadow:
            outputs.append(self.host.notice(note))

        if not self.cfg.shadow and not self.host.suppress_start_info_notices:
            try:
                note = history.notice(self.ctx)
            except Exception:           # a malformed history.json must not cost the output
                note = None
                self._record_error()
            if note:
                outputs.append(self.host.notice(note))

        if self.cfg.repomap != "off":
            if repomap.stale(self.ctx):
                repomap.spawn_refresh(self.ctx)
            at_start = self.cfg.repomap == "start" or not self.host.prompt_context
            if at_start and source in ("startup", "new", "clear", "compact"):
                outputs.extend(self._inject_map(s, seen, repomap.cached_block(self.ctx),
                                                "SessionStart", "cached"))
                s["repomap_done"] = True

        if seen != seen_before:
            self.store.write("notices.json", seen)
        self._save(s)
        repos.note_repo(self.ctx.root, self.ctx.repo)
        repos.prune_pins(self.ctx.root, self.host.name)
        repos.start_migration(self.ctx)
        try:
            history.maybe_start(self.ctx)
        except Exception:
            self._record_error()
        # Not while an import of earlier sessions runs: it folds these once it is done.
        fold.spawn_fold(self.ctx, fold.pending_sessions(self.ctx, exclude=(self.sid,)), pending=True)
        return merge_outputs(*outputs)

    def _record_error(self):
        """A traceback in `errors.log` for a step that failed open without failing the hook."""
        try:
            os.makedirs(self.ctx.root, exist_ok=True)
            with open(os.path.join(self.ctx.root, "errors.log"), "a", encoding="utf-8") as fh:
                fh.write(f"--- {time.strftime('%Y-%m-%dT%H:%M:%S')} pid={os.getpid()}\n")
                fh.write(traceback.format_exc())
        except Exception:
            pass

    def _toolprune_notices(self, seen):
        """The deny list's lines at session start, each said once: what `auto` removed from this
        checkout's sessions (from this one on), and a proposal still waiting -- under `propose`,
        or when `auto` could not write the settings file."""
        out = []
        cmd, unit = self._cmd("toolprune"), denylist.unit(self.host.name)
        unt = self.store.read("untool.json") or {}
        root = self.ctx.repo.root
        mine = sorted(denylist.applied_for(self.store, root, self.host.name))

        def few(items):
            return ", ".join(items[:4]) + ("..." if len(items) > 4 else "")
        if self.cfg.toolprune == "auto" and seen.get("untool_applied", "") != ",".join(mine):
            if mine:
                trusted = (denylist.codex_project_trusted(root) if self.host.name == "codex" else
                           denylist.copilot_folder_trusted(root) if self.host.name == "copilot"
                           else None)
                out.append(self.host.notice(
                    f"TokenEconomizer removed {len(mine)} {unit}(s) this repository's sessions "
                    f"never used ({few(mine)}), from this session on. Review with `{cmd}`; "
                    f"`{cmd} restore` gives them back."
                    + (" (The agent reads that setting only in a trusted folder: trust this "
                       "one.)" if trusted is False else "")))
            seen["untool_applied"] = ",".join(mine)
        # What this checkout already applied, or gave back, is no news here (another clone may
        # not have).
        kept = set(denylist.kept_for(self.store, root, self.host.name))
        prop = [t for t in unt.get("proposal") or [] if t not in mine and t not in kept]
        refused = unt.get("auto_apply_refused") if self.cfg.toolprune == "auto" else None
        # Under `auto`, a list waiting for the repository to go quiet is no news yet: the
        # session start after it is written says so (above). A refusal is, and so is what
        # rests on sessions from before the plugin, which `auto` leaves to the person.
        history_only = False
        if self.cfg.toolprune == "auto" and not refused:
            waiting = set(unt.get("needs_apply") or [])
            prop = [t for t in prop if t in waiting]
            history_only = bool(prop)
        if prop and seen.get("untool") != ",".join(prop):
            out.append(self.host.notice(
                f"TokenEconomizer: {len(prop)} {unit}(s) went unused in this repository's recent "
                f"sessions ({few(prop)})"
                + (", counting sessions from before the plugin" if history_only else "")
                + f". Review with `{cmd}`; "
                + (f"they could not be applied ({refused}), and `{cmd} apply` tries again."
                   if refused else f"nothing changes until you run `{cmd} apply`.")))
            seen["untool"] = ",".join(prop)
        return out

    def _file_relations_enabled(self):
        return str(self.ctx.env.get("TE_RENDER_FILE_RELATIONS", "")).strip().lower() in (
            "1", "true", "on", "yes")

    def _inject_prompt_microskills(self, s, prompt_text, ephemeral=False):
        """Inject task-conditioned facts (file relations, anchor docs, targeted repairs) on
        prompt submission when they match `prompt_text` and fit the remaining context budget."""
        try:
            from ..microskills import envfacts, observe
            existing_text = s.get("injected_text") or ""
            existing_lines = [ln for ln in existing_text.splitlines() if ln.startswith("- ")]
            rem_facts = max(0, self.cfg.microskills_max_facts - len(existing_lines))
            rem_tokens = max(0, self.cfg.microskills_max_tokens - (len(existing_text) // 4))
            if rem_facts <= 0 or rem_tokens <= 0:
                return []
            cwd = self.host.cwd(self.p, self.ctx.env)
            excl_local = list(s.get("start_injected_ids") or s.get("injected_ids") or ())
            if not ephemeral:
                excl_local = list(s.get("injected_ids") or ())
            dist = envfacts.EnvFactsDistiller.load(
                self.ctx.repo.label, self.ctx.mech_dir, vocab=observe.GENERIC,
                max_facts=rem_facts, max_tokens=rem_tokens, retrieval=self.cfg.microskills_retrieval,
                extraction_version=history.extraction_version(self.cfg),
            )
            allow_fr = self._file_relations_enabled()
            local_text, local_ids = dist.render_conditioned(
                prompt_text, repo_root=self.ctx.repo.root, cwd=cwd,
                exclude_ids=excl_local, max_facts=rem_facts, max_tokens=rem_tokens,
                include_file_relations=allow_fr,
            )
            text = local_text
            shared_ids = []
            if self.cfg.shared_knowledge_dir:
                used_lines = existing_lines + [ln for ln in text.splitlines() if ln.startswith("- ")]
                s_rem_facts = max(0, self.cfg.microskills_max_facts - len(used_lines))
                s_rem_tokens = max(0, self.cfg.microskills_max_tokens - ((len(existing_text) + len(text)) // 4))
                if s_rem_facts > 0 and s_rem_tokens > 0:
                    excl_shared = list(
                        (s.get("start_shared_injected_ids") or s.get("shared_injected_ids") or ())
                        if ephemeral else (s.get("shared_injected_ids") or ())
                    )
                    s_text, shared_ids = shared.select_for_injection(
                        self.ctx, local_claims=used_lines, max_facts=s_rem_facts,
                        max_tokens=s_rem_tokens, cwd=cwd, task=prompt_text,
                        exclude_ids=excl_shared, only_relevant=True,
                        include_file_relations=allow_fr,
                    )
                    if s_text:
                        text = (text.rstrip("\n") + "\n" + s_text) if text else s_text
            if not text:
                return []
            n_facts = sum(1 for ln in text.splitlines() if ln.startswith("- "))
            self._log("inject_prompt", chars=len(text), facts=n_facts,
                      shared_facts=len(shared_ids), ephemeral=ephemeral)
            if self.cfg.shadow:
                return []
            s["injected_chars"] = int(s.get("injected_chars") or 0) + len(text)
            s["injected_ids"] = list(dict.fromkeys(list(s.get("injected_ids") or ()) + local_ids))
            if shared_ids:
                s["shared_injected_ids"] = list(dict.fromkeys(
                    list(s.get("shared_injected_ids") or ()) + shared_ids
                ))
            return [self.host.context("UserPromptSubmit", text)]
        except Exception:
            self._record_error()
            return []

    def _inject_map(self, s, seen, block, event, how):
        """The outputs that put the repository map in context (and say so, once per repository)."""
        self._log("repomap", chars=len(block), how=how)
        if not block or self.cfg.shadow:
            return []
        s["repomap_chars"] = len(block)
        out = [self.host.context(event, block)]
        if not seen.get("repomap"):
            out.append(self.host.notice(
                f"TokenEconomizer: added a map of {self.ctx.repo.label}'s key files and symbols "
                f"to this session's context (~{len(block) // 4} tokens; `repomap=off` to stop)."))
            seen["repomap"] = True
        return out

    # ---- prompt-turns -------------------------------------------------------------------
    def _close_turn(self, s, stopped_normally):
        data = s.get("turn")
        if not data:
            return None
        g = loopguard.TurnGuard(data=data)
        if g.held:                  # reached on a queued call; the turn ended before the next one
            self._log("undelivered", action=g.held[0], reason=g.held[1])
        summary = g.summary(stopped_normally)
        if g.cum_turns and stopped_normally:
            loopguard.record_turn(self.store, g, level=self.cfg.loopguard_aggr,
                              overrides=self.cfg.loopguard_thresholds)
        s["turns"] = (s.get("turns") or [])[-(TURN_HISTORY - 1):] + [summary]
        s["judge_tokens"] = float(s.get("judge_tokens", 0) or 0) + g.judge_tokens
        s["writer_tokens"] = float(s.get("writer_tokens", 0) or 0) + g.writer_tokens
        s["turn"] = None
        return summary

    def user_prompt(self):
        can_prompt_ms = bool(self.host.prompt_context or self.host.ephemeral_prompt_context)
        prompt_microskills = (self.cfg.microskills != "off" and can_prompt_ms
                              and (self.cfg.microskills_retrieval == "expanded"
                                   or self._file_relations_enabled()))
        if (self.cfg.loopguard == "off"
                and not (self.cfg.repomap == "on" and self.host.prompt_context)
                and not prompt_microskills):
            return {}
        s = self._session()
        outputs = []
        # Persistent prompt_context hosts inject once on the first prompt; ephemeral hosts
        # (Antigravity PreInvocation) re-condition per turn since ephemeral messages are dropped
        # after each turn, while still excluding persistent SessionStart facts.
        should_inject_ms = prompt_microskills and (
            self.host.ephemeral_prompt_context or not s.get("prompt_microskills_done")
        )
        if should_inject_ms:
            if not self.host.ephemeral_prompt_context:
                s["prompt_microskills_done"] = True
            prompt_text = self.p.get("prompt") or ""
            if prompt_text.strip():
                outputs.extend(self._inject_prompt_microskills(
                    s, prompt_text, ephemeral=bool(self.host.ephemeral_prompt_context),
                ))
        if self.cfg.repomap == "on" and self.host.prompt_context and not s.get("repomap_done"):
            # Once per session, on its first prompt: a map ranked toward what the prompt names.
            s["repomap_done"] = True
            seen = self.store.read("notices.json") or {}
            block, how = repomap.for_prompt(self.ctx, self.p.get("prompt") or "")
            outputs.extend(self._inject_map(s, seen, block, "UserPromptSubmit", how))
            if outputs:
                self.store.write("notices.json", seen)
        if self.cfg.loopguard != "off":
            # A turn still open here never reached Stop -- the person interrupted it. Its
            # outcome is unknown, so it is recorded but does not feed the envelope.
            self._close_turn(s, stopped_normally=False)
            s["turn"] = loopguard.TurnGuard(turn_key=self.host.turn_key(self.p)).to_dict()
            if self.host.name == "droid":
                # The log's calls so far belong to turns already closed: the new turn
                # reconciles only what comes after this mark (#231). Only a Droid that drops
                # failed calls has its log read here.
                path = self._droid_log(s)
                try:
                    s["droid_log_seen"] = len(droid_trace.droid_session_calls(path)) \
                        if path else 0
                except OSError:
                    s.pop("droid_log_seen", None)
        self._save(s)
        return merge_outputs(*outputs) if outputs else {}

    def stop(self):
        if self.cfg.loopguard == "off" or self.p.get("stop_hook_active"):
            return {}
        s = self._session()
        data = s.get("turn")
        if data:
            g = loopguard.TurnGuard(data=data)
            self._reconcile_droid_failures(s, g)
            s["turn"] = g.to_dict()
        summary = self._close_turn(s, stopped_normally=self.host.stopped_normally(self.p))
        if summary:
            self._log("turn", **summary)
        self._save(s)
        return {}

    def _droid_log(self, s):
        """This Droid session's log -- the payload's transcript, else the one the session
        state kept from an earlier hook -- when it was written by a Droid whose PostToolUse
        drops failed calls (#231); "" otherwise, so other versions never read it."""
        if self.host.name != "droid":
            return ""
        path = self.host.transcript(self.p) or (s or {}).get("transcript") or ""
        if not path or not os.path.exists(path):
            return ""
        version = droid_trace.droid_version(path)
        if version is None or not (_DROID_DROPS_FAILURES[0] <= version < _DROID_DROPS_FAILURES[1]):
            return ""
        return path

    def _reconcile_droid_failures(self, s, g, thr=None):
        """Fold the failed calls of this Droid session that PostToolUse never
        delivered (#231): on Droid 1.12.x it fires only for successes, so a failed
        call is invisible to the live guard unless the session log is read. Only the
        failures are folded -- a success in the log already has its own hook, or is
        about to get one. `s["droid_log_seen"]` counts the log's calls already
        accounted for, so a failure is folded exactly once across the session's
        hooks. Judge-free and envelope-free, with the backstop nulled: the fold
        only accumulates the failure signals, and the call that follows (or the
        turn's close) decides on them -- a reconcile never spends a nudge or an
        abort itself."""
        path = self._droid_log(s)
        if not path:
            return
        try:
            calls = droid_trace.droid_session_calls(path)
        except OSError:
            return
        seen = s.get("droid_log_seen")
        if not isinstance(seen, int) or seen < 0:
            # No turn opened one (a resumed session, or a turn whose UserPromptSubmit
            # the plugin never saw): skip what came before rather than pulling an
            # old turn's failures into this one.
            seen = len(calls)
        for name, args, text, ok in calls[seen:]:
            if ok:
                continue
            g.fold(name, args, text, 1,
                   envelope=None,
                   thr=dict(thr, backstop_turns=None) if thr is not None else None,
                   judge=None)
        s["droid_log_seen"] = len(calls)

    # ---- PostToolUse ---------------------------------------------------------------------
    def _judge(self, thr, envelope):
        """The stuck judge, run in the background (`judge.AsyncJudge`): with the guard on, it
        makes every call to redirect but the backstop's. The hook only starts a job, and a later
        call picks up its verdict with the redirect already written, so the agent never waits.

        None before this repository has an envelope -- the guard does not act on a repository
        whose usual turns it has not learned (the rule fallback never acts without one either).
        While this agent's model calls are paused, or it has none (`sidecall.NO_SIDE_CALLS`),
        a judge that never answers: the turn is spared, as a missing verdict is, rather than
        redirected on the rule alone."""
        from .judge import AsyncJudge, NoVerdict
        if envelope is None:
            return None
        if self.host.name in sidecall.NO_SIDE_CALLS:
            return NoVerdict()
        # A local judge (`local_model`) needs no login, so it still answers while the host's
        # CLI is paused (signed out). Only the settings are read here, as this runs on every
        # tool call; the job checks that the model answers, and with none spares the turn.
        if (sidecall.paused(self.host.name, self.ctx.root)
                and not sidecall.local_routes("judge", self.ctx.config)):
            return NoVerdict()
        return AsyncJudge(self.ctx, self.sid, thr.get("judge_confidence"))

    def post_tool(self):
        hint = self._recovery_hint()
        out = self._guard_tool()
        return merge_outputs(out, hint) if hint else out

    def _recovery_hint(self):
        """`microskills_recovery`: when a command fails in the very way a learned repair
        describes (its failing form), give the agent that repair at once, once per fact per
        session, through the same context channel as the loop guard's redirect. Only facts the
        session start could deliver qualify: confirmed ones, and provisional ones when
        `microskills_provisional` is on."""
        if (self.cfg.microskills_recovery != "on" or self.cfg.microskills == "off"
                or self.cfg.shadow or self.replaying or self.host.is_subagent(self.p)):
            return None
        try:
            name, args, text, code = self.host.tool_call(self.p)
            cwd = self.host.cwd(self.p, self.ctx.env)
            call_id = self.p.get("tool_use_id") or self.p.get("call_id") or ""
            records = self.host.execution_records(self.p, name, args, text, cwd=cwd,
                                                  call_id=call_id)
            if records is None:          # a native shell call
                from .. import trace as _trace
                ok = False if self.p.get("hook_event_name") == "PostToolUseFailure" else None
                records = _trace.normalize_execution_call(
                    name, args, text, ok=ok, cwd=cwd, tool_call_id=call_id,
                    explicit_exit_code=code) or []
            failed = [r for r in records if r.succeeded is False or (
                r.exit_code is not None and r.exit_code != 0)]
            if not failed:
                return None
            from ..microskills import envfacts, observe
            from .adapter import LiveAdapter
            vocab = LiveAdapter(self.host, self.ctx.repo.root, vocabulary=self.cfg.vocabulary,
                                catalog={}, protect=self.cfg.toolprune_protect).env_vocabulary()
            forms = {(o.intent, o.form) for r in failed
                     for o in observe.classify_command(r.command or "", 0, vocab)}
            if not forms:
                return None
            bank = envfacts.EnvFactsDistiller.load(
                self.ctx.repo.label, self.ctx.mech_dir, vocab=vocab,
                provisional=self.cfg.microskills_provisional == "on")
            s = self._session()
            given = set(s.get("recovery_hints") or ())
            lines, ids = [], []
            for intent, form in sorted(forms):
                found = bank.recovery_for(intent, form, repo_root=self.ctx.repo.root)
                if found and found[0] not in given and found[0] not in ids:
                    ids.append(found[0])
                    lines.append(found[1])
            if not lines:
                return None
            s["recovery_hints"] = sorted(given | set(ids))
            self._save(s)
            self._log("recovery_hint", facts=len(ids), ids=ids)
            body = ("TokenEconomizer: this failure has been repaired here before.\n"
                    + "\n".join(f"- {ln}" for ln in lines))
            return self.host.context(self.p.get("hook_event_name") or "PostToolUse", body)
        except Exception:
            self._record_error()
            return None

    def _guard_tool(self):
        if self.cfg.loopguard == "off" or self.host.is_subagent(self.p):
            return {}
        # The answer names the event it answers: Claude Code rejects a PostToolUseFailure answer
        # labelled PostToolUse ("Hook returned incorrect event name", 2.1.306) and drops it whole,
        # redirect and notice -- and a stuck turn's calls are mostly failures.
        event = self.p.get("hook_event_name") or "PostToolUse"
        s = self._session()
        key = self.host.turn_key(self.p)
        data = s.get("turn")
        if data and key and data.get("turn_key") and data["turn_key"] != key:
            self._close_turn(s, stopped_normally=False)     # a turn we never saw end
            data = None
        g = loopguard.TurnGuard(data=data) if data else loopguard.TurnGuard(turn_key=key)
        name, args, text, code = self.host.tool_call(self.p)
        tracker = loopguard.load_envelope(self.store, level=self.cfg.loopguard_aggr,
                                      overrides=self.cfg.loopguard_thresholds)
        envelope = tracker.envelope
        thr = loopguard.thresholds(tracker, self.cfg.loopguard_thresholds)
        # The judge is woken only by a sign of trouble -- a repeated failure, or dense errors --
        # once a turn has run `min_turns` calls; never merely because the turn outran this
        # repository's usual length, which interactive turns do all the time (the experiments'
        # agents ran under a turn cap, hence their envelope gate).
        thr = dict(thr, gate_over_envelope=False,
                   gate_min_turns=max(thr["gate_min_turns"], thr["min_turns"]))
        # On Droid 1.12.x PostToolUse fires only for successes, so a failed call
        # never reaches this fold: recover the failures the session log shows
        # before judging this call, or the judge never wakes on a failure loop.
        self._reconcile_droid_failures(s, g, thr)
        call_id = self.p.get("tool_use_id") or self.p.get("call_id")
        records = self.host.execution_records(
            self.p, name, args, text, cwd=self.host.cwd(self.p, self.ctx.env), call_id=call_id,
        )
        if records is not None:
            from ..microskills.observe import execution_in_repo
            records = [rec for rec in records if execution_in_repo(rec, self.ctx.repo.root)]
        decision = g.fold(name, args, text, code, envelope=envelope, thr=thr,
                          judge=self._judge(thr, envelope),
                          nudge_budget=self.cfg.loopguard_nudges,
                          call_id=call_id, execution_records=records)
        # A queued call's hook has already answered, so a decision reached on it waits, untouched
        # and uncounted, for the turn's next call: acting on it here would spend the turn's redirect
        # on an answer no one reads.
        if self.replaying:
            g.held = g.held or decision
            decision = None
        elif g.held:
            decision, g.held = g.held, None
        out = {}
        if decision:
            action, reason = decision
            short = reason.split(":")[0]
            if action == "nudge":
                body = g.nudge_body(envelope)
                g.after_nudge()
                s["nudges"] = int(s.get("nudges", 0)) + 1
                self._log("nudge", reason=reason, tool_calls=g.cum_turns, envelope=envelope)
                if not self.cfg.shadow:
                    out = merge_outputs(
                        self.host.context(event, body),
                        self.host.notice(f"TokenEconomizer nudged this turn ({short}): the "
                                         f"same failure kept recurring."))
            elif action == "abort" and not g.abort_delivered:
                # Still stuck after the redirect. The plugin never stops a turn itself -- the
                # agents' hooks cannot all do it, and the person decides -- so the last rung is
                # a notice that says how to stop it, the same on every agent and in every mode.
                g.abort_delivered = True
                s["aborts"] = int(s.get("aborts", 0)) + 1
                self._log("abort", reason=reason, tool_calls=g.cum_turns, envelope=envelope,
                          delivered="notice")
                if not self.cfg.shadow:
                    headless = self.ctx.is_headless(self.host.transcript(self.p))
                    text = (f"TokenEconomizer: this turn still looks stuck after a redirect "
                            f"({short}, {g.cum_turns} tool calls). {self.host.stop_hint(headless)}")
                    out = self.host.notice(text)
                    if self.host.relays_notices:
                        # Where the agent keeps hook messages out of the person's view, the
                        # model passes the notice on in its reply, which they do see.
                        out = merge_outputs(out, self.host.context(event, self.host.relay(text)))
        s["turn"] = g.to_dict()
        self._save(s)
        return out

    # ---- SessionEnd ---------------------------------------------------------------------
    def session_end(self):
        # An end with no start and no session log is no session to learn from: Codex 0.163.0
        # sends one for a thread that never ran a prompt (`codex debug prompt-input`), and
        # recording it would only leave an unreadable fold in the ledger.
        tp = self.host.transcript(self.p)
        if not os.path.exists(self.store.path(self._sess_name())) and not (
                tp and os.path.exists(tp)):
            return {}
        s = self._session()
        self._close_turn(s, stopped_normally=self.host.completed_at_end(self.p))
        s["ended"] = time.time()
        s["end_reason"] = self.p.get("reason")
        self._save(s)
        fold.spawn_fold(self.ctx, [self.sid])
        return {}
