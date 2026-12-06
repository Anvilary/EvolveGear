#!/usr/bin/env python3
"""Optional Agent Hub profile configuration for EvolveGear (stdlib-only).

Discovers profiles from Agent Hub `manifest.yaml`, supports `status`, `enable`, `disable`,
and `rollback`, enforces isolated per-profile state roots (`0700`), creates SHA-256 backups
before mutations, and refuses installing directly from a mutable development checkout unless
`--allow-dev-runtime` is explicitly passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time

SAFE_DEFAULTS = {
    "codex": {
        "microskills": "envfacts",
        "toolprune": "propose",
        "loopguard": "off",
        "repomap": "off",
        "history_import": False,
        "shared_knowledge_dir": "",
    },
    "claude": {
        "microskills": "envfacts",
        "toolprune": "propose",
        "loopguard": "off",
        "repomap": "off",
        "history_import": False,
        "shared_knowledge_dir": "",
    },
    "antigravity": {
        "microskills": "envfacts",
        "toolprune": "off",
        "loopguard": "off",
        "repomap": "off",
        "history_import": False,
        "shared_knowledge_dir": "",
    },
}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_manifest_profiles(manifest_path: str) -> dict[str, dict]:
    """Parse `profiles:` from Agent Hub `manifest.yaml` (stdlib-only fallback)."""
    profiles: dict[str, dict] = {}
    if not os.path.isfile(manifest_path):
        return profiles
    try:
        text = open(manifest_path, encoding="utf-8").read()
    except OSError:
        return profiles

    in_profiles = False
    cur_name: str | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw.startswith(" "):
            in_profiles = line.strip() == "profiles:"
            cur_name = None
            continue
        if not in_profiles:
            continue
        m_prof = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if m_prof:
            cur_name = m_prof.group(1)
            profiles[cur_name] = {}
            continue
        m_kv = re.match(r"^    ([A-Za-z0-9_]+):\s*(.+?)\s*$", line)
        if cur_name and m_kv:
            k, v = m_kv.group(1), m_kv.group(2).strip().strip('"').strip("'")
            if v in ("true", "True"):
                v = True
            elif v in ("false", "False"):
                v = False
            profiles[cur_name][k] = v
    return {k: v for k, v in profiles.items() if v.get("enabled", True) is not False}


def _host_for_kind(kind: str) -> str:
    if kind in ("antigravity-cli", "antigravity"):
        return "antigravity"
    if kind in ("claude", "codex"):
        return kind
    return kind or "codex"


def _write_json(path: str, obj: dict, mode: int = 0o600):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def _backup_files(paths_to_save: list[str], backup_dir: str) -> dict:
    os.makedirs(backup_dir, mode=0o700, exist_ok=True)
    saved = {}
    for p in paths_to_save:
        if os.path.isfile(p):
            rel = os.path.basename(p)
            dst = os.path.join(backup_dir, rel)
            shutil.copy2(p, dst)
            saved[p] = {"backup": rel, "sha256": _sha256(dst)}
    _write_json(os.path.join(backup_dir, "MANIFEST.json"), {
        "created_at": time.time(), "files": saved})
    return saved


def cmd_status(args) -> int:
    profiles = parse_manifest_profiles(args.manifest)
    rows = []
    for name, info in sorted(profiles.items()):
        host = _host_for_kind(str(info.get("kind") or ""))
        st_dir = os.path.join(args.state_base, name)
        cfg_path = os.path.join(st_dir, "config.json")
        enabled = None
        if os.path.isfile(cfg_path):
            try:
                cfg = json.load(open(cfg_path, encoding="utf-8"))
                enabled = cfg.get("enabled", True)
            except (OSError, ValueError):
                enabled = None
        rows.append({
            "profile": name, "host": host,
            "state_dir": st_dir, "state_exists": os.path.isdir(st_dir),
            "te_enabled": enabled,
        })
    if args.json:
        print(json.dumps({"manifest": args.manifest, "runtime_root": args.runtime_root,
                          "profiles": rows}, indent=2))
        return 0
    for r in rows:
        print(f"{r['profile']:10s} host={r['host']:12s} state={'yes' if r['state_exists'] else 'no ':3s} "
              f"enabled={r['te_enabled']}")
    return 0


def cmd_enable(args) -> int:
    runtime = os.path.realpath(os.path.abspath(args.runtime_root))
    # Clones have a .git directory and linked worktrees and submodules have a .git file.
    if os.path.lexists(os.path.join(runtime, ".git")) and not args.allow_dev_runtime:
        print(f"refused: {runtime} is a mutable development checkout; pass --allow-dev-runtime to override",
              file=sys.stderr)
        return 2
    profiles = parse_manifest_profiles(args.manifest)
    if args.profile not in profiles:
        print(f"unknown or disabled profile in manifest: {args.profile}", file=sys.stderr)
        return 2
    host = _host_for_kind(str(profiles[args.profile].get("kind") or ""))
    st_dir = os.path.join(args.state_base, args.profile)
    cfg_path = os.path.join(st_dir, "config.json")
    existing = {}
    if not getattr(args, "reset", False) and os.path.isfile(cfg_path):
        try:
            loaded = json.load(open(cfg_path, encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            existing = {}
    eff_cfg = _effective_config(st_dir)
    from tokeneconomizer.plugin.config import canonical

    desired = dict(existing)
    configured = {canonical(key) for key in existing}
    for k, v in SAFE_DEFAULTS.get(host, SAFE_DEFAULTS["codex"]).items():
        if k not in configured:
            desired[k] = v
    desired["enabled"] = True
    desired["profile"] = args.profile
    if getattr(args, "disable_shared", False):
        desired["shared_knowledge_dir"] = ""
    elif args.shared_dir:
        desired["shared_knowledge_dir"] = args.shared_dir
    elif getattr(args, "enable_shared", False):
        desired["shared_knowledge_dir"] = desired.get("shared_knowledge_dir") or os.path.join(args.state_base, "shared")
    if getattr(args, "disable_history", False):
        desired["history_import"] = False
    elif getattr(args, "enable_history", False):
        desired["history_import"] = True
    if getattr(args, "disable_paid", False):
        desired["microskills"] = "envfacts"
        desired["loopguard"] = "off"
    elif getattr(args, "enable_paid", False):
        desired["microskills"] = "envfacts+distiller"
        desired["loopguard"] = "nudge"
    if host == "codex":
        explicit_cli = args.codex_cli
        if explicit_cli:
            desired["codex_cli"] = explicit_cli
        elif not desired.get("codex_cli"):
            shim_dir = os.environ.get("TE_CODEX_SHIM_DIR")
            shim = os.path.join(shim_dir, "codex") if shim_dir else ""
            if shim and os.path.isfile(shim) and os.access(shim, os.X_OK):
                desired["codex_cli"] = shim
    if args.dry_run:
        print(json.dumps({"dry_run": True, "profile": args.profile, "host": host,
                          "state_dir": st_dir, "config": desired,
                          "effective_config": eff_cfg}, indent=2))
        return 0
    os.makedirs(args.state_base, mode=0o700, exist_ok=True)
    os.makedirs(st_dir, mode=0o700, exist_ok=True)
    active_shared = desired.get("shared_knowledge_dir") or ""
    if active_shared:
        os.makedirs(active_shared, mode=0o700, exist_ok=True)
    os.chmod(st_dir, 0o700)
    backup_dir = os.path.join(
        args.state_base, ".backups", f"{args.profile}-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}")
    _backup_files([cfg_path], backup_dir)
    _write_json(cfg_path, desired)
    print(json.dumps({"ok": True, "profile": args.profile, "host": host,
                      "state_dir": st_dir, "backup_dir": backup_dir}))
    return 0


def cmd_disable(args) -> int:
    st_dir = os.path.join(args.state_base, args.profile)
    cfg_path = os.path.join(st_dir, "config.json")
    if args.dry_run:
        print(json.dumps({"dry_run": True, "profile": args.profile, "action": "disable"}))
        return 0
    if not os.path.isdir(st_dir):
        print(json.dumps({"ok": True, "profile": args.profile, "note": "state dir absent"}))
        return 0
    backup_dir = os.path.join(
        args.state_base, ".backups", f"{args.profile}-disable-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}")
    _backup_files([cfg_path], backup_dir)
    cur = {}
    if os.path.isfile(cfg_path):
        try:
            cur = json.load(open(cfg_path, encoding="utf-8"))
        except (OSError, ValueError):
            cur = {}
    cur["enabled"] = False
    _write_json(cfg_path, cur)
    print(json.dumps({"ok": True, "profile": args.profile, "enabled": False,
                      "backup_dir": backup_dir}))
    return 0


def cmd_rollback(args) -> int:
    state = os.path.abspath(args.state_base)
    cfg_path = os.path.join(state, args.profile, "config.json")
    if os.path.islink(os.path.dirname(cfg_path)) or os.path.islink(cfg_path):
        raise ValueError("refused to roll back a symlinked profile config")
    backup = os.path.realpath(args.backup_dir)
    if not os.path.basename(backup).startswith(f"{args.profile}-") or (
            os.path.dirname(backup) != os.path.realpath(os.path.join(state, ".backups"))):
        raise ValueError("backup is not for the selected profile and state base")
    with open(os.path.join(backup, "MANIFEST.json"), encoding="utf-8") as source:
        files = json.load(source)["files"]
    restored = 0
    if not isinstance(files, dict) or len(files) > 1:
        raise ValueError("unexpected profile backup manifest")
    if files:
        (orig, meta), = files.items()
        if os.path.abspath(orig) != cfg_path or meta.get("backup") != "config.json":
            raise ValueError("backup targets a different profile config")
        bfile = os.path.join(backup, "config.json")
        os.makedirs(os.path.dirname(cfg_path), mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=os.path.dirname(cfg_path)) as staging:
            tmp = os.path.join(staging, "config.json")
            if os.path.islink(bfile):
                raise ValueError("backup config is a symlink")
            shutil.copyfile(bfile, tmp)
            if _sha256(tmp) != meta.get("sha256"):
                raise ValueError("profile backup checksum mismatch")
            os.chmod(tmp, 0o600)
            os.replace(tmp, cfg_path)
        restored = 1
    elif os.path.isfile(cfg_path):
        os.remove(cfg_path)
    print(json.dumps({"ok": True, "profile": args.profile, "restored_files": restored}))
    return 0


def _effective_config(state_dir: str) -> dict:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from tokeneconomizer.plugin import config as te_config
    cfg = te_config.load_config(state_dir, env=os.environ)
    return {"settings": cfg.as_dict(), "warnings": list(cfg.warnings)}


def cmd_effective_config(args) -> int:
    st_dir = os.path.join(args.state_base, args.profile)
    print(json.dumps({"profile": args.profile, "state_dir": st_dir,
                      **_effective_config(st_dir)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    home = os.environ.get("TE_INFRA_HOME") or os.path.expanduser("~")
    ap = argparse.ArgumentParser(prog="te-profile-manager", description=__doc__)
    ap.add_argument("--manifest", default=os.environ.get("TE_AGENT_HUB_MANIFEST")
                    or os.path.join(home, ".config", "agent-hub", "manifest.yaml"))
    ap.add_argument("--runtime-root", default=os.environ.get("TE_RUNTIME_ROOT")
                    or os.path.join(home, ".local", "opt", "evolvegear", "current", "runtime"))
    ap.add_argument("--state-base", default=os.environ.get("TE_STATE_BASE")
                    or os.path.join(home, ".local", "state", "tokeneconomizer"))
    ap.add_argument("--shared-dir", default="")
    ap.add_argument("--allow-dev-runtime", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("status")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("enable")
    p.add_argument("profile")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--codex-cli", default="")
    p.add_argument("--enable-shared", action="store_true")
    p.add_argument("--disable-shared", action="store_true")
    p.add_argument("--enable-history", action="store_true")
    p.add_argument("--disable-history", action="store_true")
    p.add_argument("--enable-paid", action="store_true")
    p.add_argument("--disable-paid", action="store_true")
    p.set_defaults(fn=cmd_enable)

    p = sub.add_parser("effective-config")
    p.add_argument("profile")
    p.set_defaults(fn=cmd_effective_config)

    p = sub.add_parser("disable")
    p.add_argument("profile")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_disable)

    p = sub.add_parser("rollback")
    p.add_argument("profile")
    p.add_argument("backup_dir")
    p.set_defaults(fn=cmd_rollback)
    return ap


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "profile", None) and not re.fullmatch(r"[A-Za-z0-9_-]+", args.profile):
        parser.error("invalid profile name")
    try:
        return args.fn(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"te-profile-manager: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
