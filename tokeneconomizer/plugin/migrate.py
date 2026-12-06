"""State migration from pinned upstream TokenEconomizer state snapshots.

Supports dry-run inventory, idempotent merge-based migration, validation, shared-knowledge
seeding, and SHA-256 verified rollback without losing learned facts, session identities,
accounting records, or tool-pruning evidence.
"""
import hashlib
import json
import os
import shutil
import time

from ..loopguard.envelope import ENVELOPE_HISTORY
from ..microskills import envfacts
from . import denylist, hosts, paths, shared
from .config import load_config
from .context import LiveContext
from .store import Store

STATE_POLICY = {
    "config.json": "merge_missing_keys",
    "index.json": "merge_checkouts_and_checked",
    "sidecall-audit.jsonl": "dedup_append",
    "sessions/<host>/<sid>.json": "preserve_newer_pin",
    "hosts/<host>/": "copy_missing",
    "repos/<repo>/<host>/folded.json": "merge_missing_sessions",
    "repos/<repo>/<host>/ledger.jsonl": "dedup_append_all_kinds",
    "repos/<repo>/<host>/untool_applied.json": "semantic_merge_applied_and_kept",
    "repos/<repo>/<host>/notices.json": "merge_missing_keys",
    "repos/<repo>/<host>/events.jsonl": "dedup_append",
    "repos/<repo>/<host>/untool.json": "semantic_merge_evidence_and_proposals",
    "repos/<repo>/<host>/envelope.json": "merge_resolved_turns_capped",
    "repos/<repo>/<host>/mechanisms/envfacts_state/*.json": "semantic_merge_facts_and_forgotten",
    "repos/<repo>/<host>/injection.json": "copy_missing",
    "repos/<repo>/<host>/history.json": "copy_missing_normalized",
    "*.tmp / *.lock": "exclude_ephemeral",
}


def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _read_jsonl(path):
    out = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        return []
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _count_facts(mech_dir):
    n = 0
    for sub in ("envfacts_state", "manual_state"):
        d = os.path.join(mech_dir, sub)
        if not os.path.isdir(d):
            continue
        for fname in os.listdir(d):
            if not fname.endswith(".json"):
                continue
            doc = _read_json(os.path.join(d, fname))
            if isinstance(doc, dict) and isinstance(doc.get("facts"), dict):
                n += len(doc["facts"])
    return n


def inspect_state(src_root):
    """Read-only structured summary of a `TOKENECONOMIZER_HOME` directory."""
    src_root = os.path.abspath(os.path.expanduser(src_root))
    root_pins = 0
    root_sess_dir = os.path.join(src_root, "sessions")
    if os.path.isdir(root_sess_dir):
        for h in os.listdir(root_sess_dir):
            hd = os.path.join(root_sess_dir, h)
            if os.path.isdir(hd):
                root_pins += len([f for f in os.listdir(hd) if f.endswith(".json")])
    audit_n = len(_read_jsonl(os.path.join(src_root, "sidecall-audit.jsonl")))
    out = {
        "root": src_root,
        "exists": os.path.isdir(src_root),
        "global_config": _read_json(os.path.join(src_root, "config.json"), {}) or {},
        "index_layout": (_read_json(os.path.join(src_root, "index.json"), {}) or {}).get("layout"),
        "sidecall_audit_records": audit_n,
        "root_session_pins": root_pins,
        "repos": {},
        "totals": {
            "repos": 0, "folded_sessions": 0, "ledger_records": 0,
            "facts": 0, "events": 0, "sidecall_audit": audit_n, "root_pins": root_pins,
        },
    }
    repos_dir = os.path.join(src_root, "repos")
    if not os.path.isdir(repos_dir):
        return out
    for rkey in sorted(os.listdir(repos_dir)):
        rdir = os.path.join(repos_dir, rkey)
        if not os.path.isdir(rdir):
            continue
        rcfg = _read_json(os.path.join(rdir, "config.json"), {}) or {}
        rmeta = _read_json(os.path.join(rdir, "repo.json"), {}) or {}
        host_map = {}
        for hname in sorted(os.listdir(rdir)):
            hdir = os.path.join(rdir, hname)
            if not os.path.isdir(hdir) or hname.startswith("."):
                continue
            folded = _read_json(os.path.join(hdir, "folded.json"), {}) or {}
            ledger = _read_jsonl(os.path.join(hdir, "ledger.jsonl"))
            events = _read_jsonl(os.path.join(hdir, "events.jsonl"))
            facts_n = _count_facts(os.path.join(hdir, "mechanisms"))
            sdir = os.path.join(hdir, "sessions")
            sess_n = len([f for f in os.listdir(sdir) if f.endswith(".json")]) if os.path.isdir(sdir) else 0
            host_map[hname] = {
                "folded_count": len(folded) if isinstance(folded, dict) else 0,
                "ledger_records": len(ledger),
                "events_count": len(events),
                "facts_count": facts_n,
                "has_untool": os.path.isfile(os.path.join(hdir, "untool.json")),
                "has_untool_applied": os.path.isfile(os.path.join(hdir, "untool_applied.json")),
                "has_notices": os.path.isfile(os.path.join(hdir, "notices.json")),
                "has_envelope": os.path.isfile(os.path.join(hdir, "envelope.json")),
                "has_injection": os.path.isfile(os.path.join(hdir, "injection.json")),
                "has_history": os.path.isfile(os.path.join(hdir, "history.json")),
                "sessions_count": sess_n,
            }
            out["totals"]["folded_sessions"] += host_map[hname]["folded_count"]
            out["totals"]["ledger_records"] += host_map[hname]["ledger_records"]
            out["totals"]["facts"] += facts_n
            out["totals"]["events"] += len(events)
        out["repos"][rkey] = {"config": rcfg, "repo": rmeta, "hosts": host_map}
        out["totals"]["repos"] += 1
    return out


def _ledger_key(rec):
    return (
        str(rec.get("kind") or ""),
        str(rec.get("session_id") or ""),
        str(rec.get("folded_at") or rec.get("at") or ""),
        str(rec.get("job") or ""),
    )


def _record_key(rec):
    return json.dumps(rec, sort_keys=True, separators=(",", ":"))


def _dedup_append_jsonl(src_path, dst_store, rel_name, key_fn=_record_key):
    src_rows = _read_jsonl(src_path)
    if not src_rows:
        return 0
    existing = {key_fn(r) for r in dst_store.read_lines(rel_name)}
    added = 0
    for rec in src_rows:
        k = key_fn(rec)
        if k not in existing:
            dst_store.append(rel_name, rec)
            existing.add(k)
            added += 1
    return added


def _create_backup(dst_root):
    stamp = time.strftime("%Y%m%dT%H%M%S")
    bdir = os.path.join(dst_root, ".migrate-backups", f"pre-migrate-{stamp}-{os.getpid()}")
    suffix = 1
    while os.path.exists(bdir):
        suffix += 1
        bdir = os.path.join(dst_root, ".migrate-backups", f"pre-migrate-{stamp}-{os.getpid()}-{suffix}")
    os.makedirs(bdir, mode=0o700, exist_ok=True)
    hashes = {}
    for top, dirs, files in os.walk(dst_root):
        dirs[:] = [d for d in sorted(dirs) if d != ".migrate-backups"]
        rel_top = os.path.relpath(top, dst_root)
        for fname in sorted(files):
            if fname.endswith(".tmp") or fname.endswith(".lock"):
                continue
            src = os.path.join(top, fname)
            rel = fname if rel_top == "." else os.path.join(rel_top, fname)
            dst = os.path.join(bdir, rel)
            os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
            shutil.copy2(src, dst)
            hashes[rel] = _sha256(src)
    Store(bdir).write("SHA256SUMS.json", {
        "created": time.time(),
        "was_empty": not bool(hashes),
        "files": hashes,
    })
    return bdir


def _merge_json_dicts(dst_store, name, src_obj):
    cur = dst_store.read(name)
    if not isinstance(cur, dict):
        dst_store.write(name, src_obj)
        return len(src_obj)
    added = 0
    for k, v in src_obj.items():
        if k not in cur:
            cur[k] = v
            added += 1
    if added:
        dst_store.write(name, cur)
    return added


def _merge_tree_missing(src_dir, dst_dir):
    copied = 0
    if not os.path.isdir(src_dir):
        return 0
    for top, dirs, files in os.walk(src_dir):
        dirs.sort()
        rel = os.path.relpath(top, src_dir)
        out_dir = dst_dir if rel == "." else os.path.join(dst_dir, rel)
        os.makedirs(out_dir, mode=0o700, exist_ok=True)
        for fname in sorted(files):
            if fname.endswith(".tmp") or fname.endswith(".lock"):
                continue
            src = os.path.join(top, fname)
            dst = os.path.join(out_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                os.chmod(dst, 0o600)
                copied += 1
    return copied


def _merge_untool_applied(src_path, dst_store):
    s_doc = _read_json(src_path)
    if not isinstance(s_doc, dict):
        return 0
    d_doc = dst_store.read(denylist.APPLIED)
    if not isinstance(d_doc, dict):
        dst_store.write(denylist.APPLIED, s_doc)
        return 1
    by = denylist.applied_by_path(d_doc)
    kept = denylist.kept_by_path(d_doc)
    changed = False
    for p, tools in denylist.applied_by_path(s_doc).items():
        merged = sorted(set(by.get(p) or []) | set(tools))
        if merged != (by.get(p) or []):
            by[p] = merged
            changed = True
    for p, tools in denylist.kept_by_path(s_doc).items():
        merged = sorted(set(kept.get(p) or []) | set(tools))
        if merged != (kept.get(p) or []):
            kept[p] = merged
            changed = True
    if changed:
        denylist.write_applied(dst_store, by, kept)
        return 1
    return 0


def _merge_untool_doc(src_path, dst_store):
    s_doc = _read_json(src_path)
    if not isinstance(s_doc, dict):
        return 0
    d_doc = dst_store.read("untool.json")
    if not isinstance(d_doc, dict):
        dst_store.write("untool.json", s_doc)
        return 1
    merged = dict(d_doc)
    for list_key in ("used_tools", "catalog_tools", "proposal", "rules"):
        if list_key in s_doc or list_key in d_doc:
            merged[list_key] = sorted(set(d_doc.get(list_key) or []) | set(s_doc.get(list_key) or []))
    for dict_key in ("catalog_desc", "streaks", "prompt_streaks", "live_streaks",
                     "live_prompt_streaks", "capabilities", "servers", "loaded_prompts"):
        if isinstance(s_doc.get(dict_key), dict):
            cur = dict(d_doc.get(dict_key) or {})
            for k, v in s_doc[dict_key].items():
                if k not in cur:
                    cur[k] = v
                elif isinstance(v, (int, float)) and isinstance(cur[k], (int, float)):
                    cur[k] = max(cur[k], v)
            merged[dict_key] = cur
    for int_key in ("sessions", "prompts", "imported_sessions", "imported_prompts"):
        if int_key in s_doc or int_key in d_doc:
            merged[int_key] = max(int(d_doc.get(int_key) or 0), int(s_doc.get(int_key) or 0))
    if s_doc.get("auto_pending") and not merged.get("auto_pending"):
        merged["auto_pending"] = s_doc["auto_pending"]
    if merged != d_doc:
        dst_store.write("untool.json", merged)
        return 1
    return 0


def _merge_envelope_doc(src_path, dst_store):
    s_doc = _read_json(src_path)
    if not isinstance(s_doc, dict):
        return 0
    d_doc = dst_store.read("envelope.json")
    if not isinstance(d_doc, dict):
        dst_store.write("envelope.json", s_doc)
        return 1
    merged = dict(d_doc)
    for k in ("resolved_turns", "resolved_snaps"):
        existing = list(d_doc.get(k) or [])
        seen = set(existing)
        for item in (s_doc.get(k) or []):
            if item not in seen:
                existing.append(item)
                seen.add(item)
        if existing:
            merged[k] = existing[-ENVELOPE_HISTORY:]
    if merged != d_doc:
        dst_store.write("envelope.json", merged)
        return 1
    return 0


def _merge_envfacts_file(src_path, dst_path):
    s_doc = _read_json(src_path)
    if not isinstance(s_doc, dict):
        return 0
    if not os.path.exists(dst_path):
        os.makedirs(os.path.dirname(dst_path), mode=0o700, exist_ok=True)
        shutil.copy2(src_path, dst_path)
        os.chmod(dst_path, 0o600)
        return 1
    d_doc = _read_json(dst_path)
    if not isinstance(d_doc, dict):
        Store(os.path.dirname(dst_path)).write(os.path.basename(dst_path), s_doc)
        return 1
    merged = dict(d_doc)
    merged["now"] = max(int(d_doc.get("now") or 0), int(s_doc.get("now") or 0))
    forgotten = dict(d_doc.get("forgotten") or {})
    forgotten.update(s_doc.get("forgotten") or {})
    merged["forgotten"] = forgotten
    facts = dict(d_doc.get("facts") or {})
    for fid, sf in (s_doc.get("facts") or {}).items():
        if fid in forgotten:
            continue
        if fid not in facts:
            facts[fid] = sf
            continue
        df = dict(facts[fid])
        d_life = dict(df.get("life") or {})
        s_life = dict((sf or {}).get("life") or {})
        if s_life.get("state") == "RETIRED" or d_life.get("state") == "RETIRED":
            d_life["state"] = "RETIRED"
        elif s_life.get("state") == "ACTIVE" or d_life.get("state") == "ACTIVE":
            d_life["state"] = "ACTIVE"
        d_confs = list(d_life.get("confirms") or [])
        seen_c = {(c[0], tuple(c[1])) for c in d_confs if isinstance(c, list) and len(c) == 2}
        for c in (s_life.get("confirms") or []):
            if isinstance(c, list) and len(c) == 2 and (c[0], tuple(c[1])) not in seen_c:
                d_confs.append(c)
                seen_c.add((c[0], tuple(c[1])))
        d_life["confirms"] = d_confs
        d_contras = list(d_life.get("contradicts") or [])
        for c in (s_life.get("contradicts") or []):
            if c not in d_contras:
                d_contras.append(c)
        d_life["contradicts"] = d_contras
        d_life["fire_num"] = max(int(d_life.get("fire_num") or 0), int(s_life.get("fire_num") or 0))
        d_life["fire_den"] = max(int(d_life.get("fire_den") or 0), int(s_life.get("fire_den") or 0))
        df["life"] = d_life
        facts[fid] = df
    for fid in list(facts):
        if fid in forgotten:
            facts.pop(fid, None)
    merged["facts"] = facts
    if merged != d_doc:
        Store(os.path.dirname(dst_path)).write(os.path.basename(dst_path), merged)
        return 1
    return 0


def migrate_state(src_root, dst_root, *, shared_dir="", namespace="default",
                  dry_run=False, profile=""):
    """Migrate upstream state at `src_root` into `dst_root` idempotently."""
    src_root = os.path.abspath(os.path.expanduser(src_root))
    dst_root = os.path.abspath(os.path.expanduser(dst_root))
    if not os.path.isdir(src_root):
        raise FileNotFoundError(f"source state root does not exist: {src_root}")
    summary = inspect_state(src_root)
    if dry_run:
        return {"dry_run": True, "source": summary, "dst_root": dst_root, "ok": True}

    os.makedirs(dst_root, mode=0o700, exist_ok=True)
    os.chmod(dst_root, 0o700)
    dst_store = Store(dst_root)
    with dst_store.locked("migrate", timeout=10.0) as got:
        if not got:
            raise RuntimeError(f"destination migration lock busy: {dst_root}")
        backup_dir = _create_backup(dst_root)
        dst_store.write(".migrate-in-progress.json", {"started": time.time(), "source": src_root})
        try:
            src_cfg = _read_json(os.path.join(src_root, "config.json"), {}) or {}
            if src_cfg:
                _merge_json_dicts(dst_store, "config.json", src_cfg)

            src_idx = _read_json(os.path.join(src_root, "index.json"), {}) or {}
            if src_idx:
                cur_idx = dst_store.read("index.json")
                if not isinstance(cur_idx, dict):
                    dst_store.write("index.json", src_idx)
                else:
                    cur_idx.setdefault("layout", src_idx.get("layout", 2))
                    cur_idx.setdefault("checkouts", {}).update({
                        k: v for k, v in (src_idx.get("checkouts") or {}).items()
                        if k not in (cur_idx.get("checkouts") or {})
                    })
                    cur_idx.setdefault("checked", {}).update({
                        k: v for k, v in (src_idx.get("checked") or {}).items()
                        if k not in (cur_idx.get("checked") or {})
                    })
                    dst_store.write("index.json", cur_idx)

            stats = {
                "repos": 0, "folded_added": 0, "ledger_added": 0,
                "events_added": 0, "audit_added": 0, "files_copied": 0,
                "files_merged": 0, "shared_published": 0,
            }

            stats["audit_added"] += _dedup_append_jsonl(
                os.path.join(src_root, "sidecall-audit.jsonl"), dst_store, "sidecall-audit.jsonl"
            )
            stats["files_copied"] += _merge_tree_missing(
                os.path.join(src_root, "hosts"), os.path.join(dst_root, "hosts")
            )
            src_pins = os.path.join(src_root, "sessions")
            if os.path.isdir(src_pins):
                for hdir in sorted(os.listdir(src_pins)):
                    sh = os.path.join(src_pins, hdir)
                    if not os.path.isdir(sh):
                        continue
                    dh = os.path.join(dst_root, "sessions", hdir)
                    os.makedirs(dh, mode=0o700, exist_ok=True)
                    for fname in sorted(os.listdir(sh)):
                        if not fname.endswith(".json"):
                            continue
                        sp, dp = os.path.join(sh, fname), os.path.join(dh, fname)
                        if not os.path.exists(dp):
                            shutil.copy2(sp, dp)
                            os.chmod(dp, 0o600)
                            stats["files_copied"] += 1
                        else:
                            s_pin = _read_json(sp) or {}
                            d_pin = _read_json(dp) or {}
                            if float(s_pin.get("at") or 0) > float(d_pin.get("at") or 0):
                                shutil.copy2(sp, dp)
                                os.chmod(dp, 0o600)
                                stats["files_merged"] += 1

            repos_dir = os.path.join(src_root, "repos")
            if os.path.isdir(repos_dir):
                for rkey in sorted(os.listdir(repos_dir)):
                    rdir = os.path.join(repos_dir, rkey)
                    if not os.path.isdir(rdir):
                        continue
                    stats["repos"] += 1
                    dst_rdir = os.path.join(dst_root, "repos", rkey)
                    os.makedirs(dst_rdir, mode=0o700, exist_ok=True)
                    rstore = Store(dst_rdir)
                    for meta_name in ("config.json", "repo.json"):
                        meta_obj = _read_json(os.path.join(rdir, meta_name))
                        if isinstance(meta_obj, dict):
                            _merge_json_dicts(rstore, meta_name, meta_obj)

                    for hname in sorted(os.listdir(rdir)):
                        hdir = os.path.join(rdir, hname)
                        if not os.path.isdir(hdir) or hname.startswith("."):
                            continue
                        hstore = Store(os.path.join(dst_rdir, hname))
                        os.makedirs(hstore.base, mode=0o700, exist_ok=True)

                        folded = _read_json(os.path.join(hdir, "folded.json"))
                        if isinstance(folded, dict):
                            stats["folded_added"] += _merge_json_dicts(hstore, "folded.json", folded)

                        stats["ledger_added"] += _dedup_append_jsonl(
                            os.path.join(hdir, "ledger.jsonl"), hstore, "ledger.jsonl", key_fn=_ledger_key
                        )
                        stats["events_added"] += _dedup_append_jsonl(
                            os.path.join(hdir, "events.jsonl"), hstore, "events.jsonl"
                        )
                        stats["files_merged"] += _merge_untool_applied(
                            os.path.join(hdir, denylist.APPLIED), hstore
                        )
                        notices_obj = _read_json(os.path.join(hdir, "notices.json"))
                        if isinstance(notices_obj, dict):
                            if _merge_json_dicts(hstore, "notices.json", notices_obj):
                                stats["files_merged"] += 1
                        stats["files_merged"] += _merge_untool_doc(
                            os.path.join(hdir, "untool.json"), hstore
                        )
                        stats["files_merged"] += _merge_envelope_doc(
                            os.path.join(hdir, "envelope.json"), hstore
                        )

                        for doc_name in ("injection.json", "history.json"):
                            src_doc = os.path.join(hdir, doc_name)
                            dst_doc = hstore.path(doc_name)
                            if os.path.isfile(src_doc) and not os.path.exists(dst_doc):
                                if doc_name == "history.json":
                                    hist = _read_json(src_doc)
                                    if isinstance(hist, dict) and hist.get("state") in ("running", "partial"):
                                        hist = dict(
                                            {k: v for k, v in hist.items() if k != "plan"},
                                            state="stopped", reason="migrated",
                                        )
                                        hstore.write("history.json", hist)
                                    else:
                                        shutil.copy2(src_doc, dst_doc)
                                        os.chmod(dst_doc, 0o600)
                                else:
                                    shutil.copy2(src_doc, dst_doc)
                                    os.chmod(dst_doc, 0o600)
                                stats["files_copied"] += 1

                        # Merge sessions (keep newer updated) and mechanisms (merge envfacts_state).
                        src_hsess = os.path.join(hdir, "sessions")
                        if os.path.isdir(src_hsess):
                            dst_hsess = hstore.ensure("sessions")
                            for fname in sorted(os.listdir(src_hsess)):
                                if not fname.endswith(".json"):
                                    continue
                                sp, dp = os.path.join(src_hsess, fname), os.path.join(dst_hsess, fname)
                                if not os.path.exists(dp):
                                    shutil.copy2(sp, dp)
                                    os.chmod(dp, 0o600)
                                    stats["files_copied"] += 1
                                else:
                                    so = _read_json(sp) or {}
                                    do = _read_json(dp) or {}
                                    if float(so.get("updated") or 0) > float(do.get("updated") or 0):
                                        shutil.copy2(sp, dp)
                                        os.chmod(dp, 0o600)
                                        stats["files_merged"] += 1

                        src_mech = os.path.join(hdir, "mechanisms")
                        dst_mech = os.path.join(hstore.base, "mechanisms")
                        src_env = os.path.join(src_mech, envfacts.STATE_SUBDIR)
                        dst_env = os.path.join(dst_mech, envfacts.STATE_SUBDIR)
                        if os.path.isdir(src_env):
                            for fname in sorted(os.listdir(src_env)):
                                if fname.endswith(".json"):
                                    stats["files_merged"] += _merge_envfacts_file(
                                        os.path.join(src_env, fname), os.path.join(dst_env, fname)
                                    )
                        stats["files_copied"] += _merge_tree_missing(src_mech, dst_mech)

                        if shared_dir and hname in hosts.HOSTS:
                            rmeta = _read_json(os.path.join(rdir, "repo.json"), {}) or {}
                            repo_id = paths.RepoId(
                                root=rmeta.get("root") or "",
                                key=rkey,
                                label=rmeta.get("label") or rkey,
                                remote=rmeta.get("remote") or "",
                                how=rmeta.get("how") or "",
                            )
                            mech_dir = os.path.join(hstore.base, "mechanisms")
                            env_dir = os.path.join(mech_dir, envfacts.STATE_SUBDIR)
                            if os.path.isdir(env_dir):
                                ctx_env = {
                                    "HOME": os.path.dirname(dst_root),
                                    "TOKENECONOMIZER_HOME": dst_root,
                                    "TE_SHARED_KNOWLEDGE_DIR": shared_dir,
                                    "TE_SHARED_NAMESPACE": namespace,
                                    "TE_PROFILE": profile,
                                }
                                for fname in sorted(os.listdir(env_dir)):
                                    if not fname.endswith(".json"):
                                        continue
                                    env_doc = _read_json(os.path.join(env_dir, fname), {}) or {}
                                    dist_repo = env_doc.get("repo") or repo_id.label
                                    dist = envfacts.EnvFactsDistiller.load(dist_repo, mech_dir)
                                    if dist.facts:
                                        cfg = load_config(dst_root, repo_dir=dst_rdir, env=ctx_env)
                                        ctx = LiveContext(host=hosts.HOSTS[hname](), repo=repo_id,
                                                          root=dst_root, store=hstore, config=cfg,
                                                          env=ctx_env)
                                        res = shared.publish_from_local(
                                            ctx, dist, "migrated", source_type="migrated")
                                        stats["shared_published"] += res["published"]

            validation = validate_migrated_state(src_root, dst_root)
            dst_store.write("migration-receipt.json", {
                "migrated_at": time.time(),
                "source": src_root,
                "backup_dir": backup_dir,
                "stats": stats,
                "validation": validation,
            })
            return {"dry_run": False, "ok": validation["ok"], "backup_dir": backup_dir,
                    "stats": stats, "validation": validation}
        finally:
            try:
                os.remove(dst_store.path(".migrate-in-progress.json"))
            except OSError:
                pass


def validate_migrated_state(src_root, dst_root):
    """Verify all folded sessions, ledger records, configs, artifacts, and permissions in `dst_root`."""
    src_root = os.path.abspath(os.path.expanduser(src_root))
    dst_root = os.path.abspath(os.path.expanduser(dst_root))
    errors = []
    if not os.path.isdir(dst_root):
        return {"ok": False, "errors": [f"destination missing: {dst_root}"]}
    if os.name != "nt":
        mode = os.stat(dst_root).st_mode & 0o077
        if mode != 0:
            errors.append(f"destination permissions too loose: {oct(mode)}")

    src_audit = _read_jsonl(os.path.join(src_root, "sidecall-audit.jsonl"))
    if src_audit:
        dst_audit_keys = {_record_key(r) for r in _read_jsonl(os.path.join(dst_root, "sidecall-audit.jsonl"))}
        if any(_record_key(r) not in dst_audit_keys for r in src_audit):
            errors.append("missing root sidecall-audit.jsonl records")

    src_pins = os.path.join(src_root, "sessions")
    if os.path.isdir(src_pins):
        for h in sorted(os.listdir(src_pins)):
            sh = os.path.join(src_pins, h)
            if not os.path.isdir(sh):
                continue
            for fname in sorted(os.listdir(sh)):
                if fname.endswith(".json") and not os.path.isfile(os.path.join(dst_root, "sessions", h, fname)):
                    errors.append(f"missing root session pin: sessions/{h}/{fname}")

    src_info = inspect_state(src_root)
    for rkey, rdata in src_info["repos"].items():
        for hname, hdata in rdata["hosts"].items():
            src_h = os.path.join(src_root, "repos", rkey, hname)
            dst_h = os.path.join(dst_root, "repos", rkey, hname)
            if not os.path.isdir(dst_h):
                errors.append(f"missing host dir: {rkey}/{hname}")
                continue
            src_folded = _read_json(os.path.join(src_h, "folded.json"), {}) or {}
            dst_folded = _read_json(os.path.join(dst_h, "folded.json"), {}) or {}
            for sid in src_folded:
                if sid not in dst_folded:
                    errors.append(f"missing folded session {sid} in {rkey}/{hname}")
            src_ledger = _read_jsonl(os.path.join(src_h, "ledger.jsonl"))
            dst_ledger = _read_jsonl(os.path.join(dst_h, "ledger.jsonl"))
            dst_keys = [_ledger_key(r) for r in dst_ledger]
            if len(dst_keys) != len(set(dst_keys)):
                errors.append(f"duplicate ledger records in {rkey}/{hname}")
            dst_key_set = set(dst_keys)
            for rec in src_ledger:
                if _ledger_key(rec) not in dst_key_set:
                    errors.append(f"missing ledger record in {rkey}/{hname}")
            src_events = _read_jsonl(os.path.join(src_h, "events.jsonl"))
            if src_events:
                dst_ev_keys = {_record_key(r) for r in _read_jsonl(os.path.join(dst_h, "events.jsonl"))}
                if any(_record_key(r) not in dst_ev_keys for r in src_events):
                    errors.append(f"missing events.jsonl records in {rkey}/{hname}")
            if hdata.get("has_untool_applied") and not os.path.isfile(os.path.join(dst_h, denylist.APPLIED)):
                errors.append(f"missing untool_applied.json in {rkey}/{hname}")
            if hdata.get("has_notices") and not os.path.isfile(os.path.join(dst_h, "notices.json")):
                errors.append(f"missing notices.json in {rkey}/{hname}")
            if hdata["has_untool"]:
                dst_unt = _read_json(os.path.join(dst_h, "untool.json"))
                src_unt = _read_json(os.path.join(src_h, "untool.json")) or {}
                if not isinstance(dst_unt, dict):
                    errors.append(f"missing untool.json in {rkey}/{hname}")
                else:
                    for lk in ("used_tools", "catalog_tools", "proposal", "rules"):
                        if set(src_unt.get(lk) or []) - set(dst_unt.get(lk) or []):
                            errors.append(f"unmerged untool.json {lk} in {rkey}/{hname}")
            if hdata.get("has_envelope"):
                src_env = _read_json(os.path.join(src_h, "envelope.json")) or {}
                dst_env = _read_json(os.path.join(dst_h, "envelope.json")) or {}
                if not dst_env:
                    errors.append(f"missing envelope.json in {rkey}/{hname}")
                elif (src_env.get("resolved_turns") and not dst_env.get("resolved_turns")):
                    errors.append(f"unmerged envelope.json in {rkey}/{hname}")
            src_ef_dir = os.path.join(src_h, "mechanisms", envfacts.STATE_SUBDIR)
            dst_ef_dir = os.path.join(dst_h, "mechanisms", envfacts.STATE_SUBDIR)
            if os.path.isdir(src_ef_dir):
                for fname in sorted(os.listdir(src_ef_dir)):
                    if not fname.endswith(".json"):
                        continue
                    sd = _read_json(os.path.join(src_ef_dir, fname)) or {}
                    dd = _read_json(os.path.join(dst_ef_dir, fname)) or {}
                    d_known = set((dd.get("facts") or {}).keys()) | set((dd.get("forgotten") or {}).keys())
                    for fid in (sd.get("facts") or {}):
                        if fid not in d_known:
                            errors.append(f"missing envfacts {fid} in {rkey}/{hname}/{fname}")
    return {"ok": not errors, "errors": errors}


def rollback_migration(dst_root, backup_dir):
    """Restore `dst_root` from `backup_dir` after verifying SHA-256 checksums."""
    dst_root = os.path.abspath(os.path.expanduser(dst_root))
    backup_dir = os.path.abspath(os.path.expanduser(backup_dir))
    manifest = _read_json(os.path.join(backup_dir, "SHA256SUMS.json"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError(f"invalid backup manifest in {backup_dir}")
    files = manifest["files"]
    for rel, expected_sha in files.items():
        bpath = os.path.join(backup_dir, rel)
        if not os.path.isfile(bpath) or _sha256(bpath) != expected_sha:
            raise ValueError(f"backup checksum mismatch for {rel}")

    # Remove non-backup files currently in dst_root, then restore backed-up files.
    for name in list(os.listdir(dst_root)):
        if name == ".migrate-backups":
            continue
        p = os.path.join(dst_root, name)
        if os.path.isdir(p):
            shutil.rmtree(p)
        else:
            os.remove(p)

    restored = 0
    for rel in files:
        src = os.path.join(backup_dir, rel)
        dst = os.path.join(dst_root, rel)
        os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
        shutil.copy2(src, dst)
        restored += 1
    return {"ok": True, "restored_files": restored}
