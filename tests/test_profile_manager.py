"""Tests for scripts/te_profile_manager.py in isolated /tmp directories."""
import json
import os
import stat
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MGR = os.path.join(REPO, "scripts", "te_profile_manager.py")


def _manifest(tmp_path):
    p = tmp_path / "manifest.yaml"
    p.write_text(
        "version: 1\n"
        "profiles:\n"
        "  claude:\n"
        '    kind: "claude"\n'
        "    enabled: true\n"
        "  codex01:\n"
        '    kind: "codex"\n'
        "    enabled: true\n"
        "  agypro1:\n"
        '    kind: "antigravity-cli"\n'
        "    enabled: true\n"
    )
    return str(p)


@pytest.mark.parametrize("linked_worktree", [False, True])
def test_profile_manager_refuses_mutable_dev_checkout(tmp_path, linked_worktree):
    mf = _manifest(tmp_path)
    runtime = tmp_path / "checkout"
    runtime.mkdir()
    git_marker = runtime / ".git"
    if linked_worktree:
        git_marker.write_text("gitdir: ../repo/.git/worktrees/checkout\n")
    else:
        git_marker.mkdir()
    alias = tmp_path / "runtime-alias"
    alias.symlink_to(runtime, target_is_directory=True)
    state = tmp_path / "st"
    command = [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(alias),
               "--state-base", str(state)]
    p = subprocess.run([*command, "enable", "codex01"], capture_output=True, text=True)
    assert p.returncode == 2 and "mutable development checkout" in p.stderr
    assert not state.exists()

    p = subprocess.run([*command, "--allow-dev-runtime", "enable", "codex01", "--dry-run"],
                       capture_output=True, text=True, check=True)
    assert json.loads(p.stdout)["dry_run"]
    assert not state.exists()


def test_profile_manager_enable_disable_rollback_and_status(tmp_path):
    mf = _manifest(tmp_path)
    rt = tmp_path / "opt_runtime"
    rt.mkdir()
    sb = tmp_path / "state_base"

    # Dry-run writes nothing
    dry = subprocess.run(
        [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(rt),
         "--state-base", str(sb), "enable", "agypro1", "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(dry.stdout)["config"]["toolprune"] == "off"
    assert not sb.exists()

    # Enable agypro1
    en = subprocess.run(
        [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(rt),
         "--state-base", str(sb), "enable", "agypro1"],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(en.stdout)
    assert info["ok"] is True
    cfg_path = sb / "agypro1" / "config.json"
    assert json.loads(cfg_path.read_text())["enabled"] is True
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(sb / "agypro1").st_mode) == 0o700

    # Disable agypro1
    dis = subprocess.run(
        [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(rt),
         "--state-base", str(sb), "disable", "agypro1"],
        capture_output=True, text=True, check=True,
    )
    dis_info = json.loads(dis.stdout)
    assert json.loads(cfg_path.read_text())["enabled"] is False

    # Rollback to enabled state using disable's backup
    rb = subprocess.run(
        [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(rt),
         "--state-base", str(sb), "rollback", "agypro1", dis_info["backup_dir"]],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(rb.stdout)["restored_files"] == 1
    assert json.loads(cfg_path.read_text())["enabled"] is True

    # Status JSON lists all 3 profiles
    st = subprocess.run(
        [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(rt),
         "--state-base", str(sb), "status", "--json"],
        capture_output=True, text=True, check=True,
    )
    profs = {r["profile"]: r for r in json.loads(st.stdout)["profiles"]}
    assert set(profs) == {"agypro1", "claude", "codex01"}
    assert profs["agypro1"]["te_enabled"] is True


def test_te_q_09_profile_manager_preserves_custom_settings_and_supports_reset(tmp_path):
    """TE-Q-09: cmd_enable preserves pre-existing custom settings, records codex_cli, and --reset resets."""
    mf = _manifest(tmp_path)
    rt = tmp_path / "opt_runtime"
    rt.mkdir()
    sb = tmp_path / "state_base"
    cfg_path = sb / "codex01" / "config.json"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(json.dumps({"custom_setting": "keep_me", "toolprune": "auto"}), encoding="utf-8")

    fake_shim = tmp_path / "codex-shim"
    fake_shim.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_shim.chmod(0o755)

    subprocess.run(
        [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(rt),
         "--state-base", str(sb), "enable", "codex01", "--codex-cli", str(fake_shim)],
        capture_output=True, text=True, check=True,
    )
    after = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert after["custom_setting"] == "keep_me"
    assert after["toolprune"] == "auto"
    assert after["codex_cli"] == str(fake_shim)
    assert after["enabled"] is True

    subprocess.run(
        [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(rt),
         "--state-base", str(sb), "enable", "codex01", "--reset"],
        capture_output=True, text=True, check=True,
    )
    reset_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "custom_setting" not in reset_cfg
    assert reset_cfg["toolprune"] == "propose"


def test_rollback_rejects_other_profile_and_bad_checksum(tmp_path):
    mf = _manifest(tmp_path)
    state = tmp_path / "state"
    command = [sys.executable, MGR, "--manifest", mf, "--runtime-root", str(tmp_path / "runtime"),
               "--state-base", str(state)]
    subprocess.run([*command, "enable", "claude"], check=True, capture_output=True)
    out = subprocess.run([*command, "disable", "claude"], check=True, capture_output=True, text=True)
    backup = json.loads(out.stdout)["backup_dir"]
    cfg = state / "claude/config.json"
    saved = cfg.read_bytes()
    assert subprocess.run([*command, "rollback", "codex01", backup], capture_output=True).returncode == 2
    from pathlib import Path
    (Path(backup) / "config.json").write_text("tampered", encoding="utf-8")
    rejected = subprocess.run([*command, "rollback", "claude", backup], capture_output=True, text=True)
    assert rejected.returncode == 2 and "checksum" in rejected.stderr
    assert cfg.read_bytes() == saved


@pytest.mark.parametrize("with_override", [False, True])
def test_agent_hub_with_isolated_home_and_portable_paths(tmp_path, monkeypatch, with_override):
    infra = tmp_path / "Infrastructure User"
    agent = tmp_path / "Isolated Agent"
    manifest = infra / ".config" / "agent-hub" / "manifest.yaml"
    manifest.parent.mkdir(parents=True)
    os.replace(_manifest(tmp_path), manifest)
    runtime = infra / ".local" / "opt" / "evolvegear" / "current" / "runtime"
    state = infra / ".local" / "state" / "tokeneconomizer"
    monkeypatch.setenv("HOME", str(agent))
    monkeypatch.setenv("TE_INFRA_HOME", str(infra))
    if with_override:
        runtime = tmp_path / "Custom Runtime"
        state = tmp_path / "Custom State"
        monkeypatch.setenv("TE_RUNTIME_ROOT", str(runtime))
        monkeypatch.setenv("TE_STATE_BASE", str(state))
        monkeypatch.setenv("TE_AGENT_HUB_MANIFEST", str(manifest))
    runtime.mkdir(parents=True)
    cfg = state / "codex01" / "config.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text('{"inject":"envfacts","untool":"auto","spiral":"nudge"}')
    output = subprocess.check_output([sys.executable, MGR, "enable", "codex01", "--dry-run"],
                                     text=True)
    dry = json.loads(output)
    assert dry["state_dir"] == str(cfg.parent)
    assert "microskills" not in dry["config"] and "loopguard" not in dry["config"]
    assert dry["config"]["untool"] == "auto"
    assert dry["effective_config"]["settings"]["microskills"] == "envfacts"
    assert not agent.exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX profile launcher")
def test_bash_bridge_uses_infrastructure_home_and_respects_overrides(tmp_path):
    helper = os.path.join(REPO, "scripts", "tokeneconomizer-profile.sh")
    isolated = tmp_path / "Isolated Agent"
    infra = tmp_path / "Infrastructure User"
    command = [
        "bash", "-c",
        'source "$1"; te_enable_profile "primary" codex || exit; '
        'printf "%s\\n" "$TE_RUNTIME_ROOT" "$TOKENECONOMIZER_HOME" "${TE_SHARED_KNOWLEDGE_DIR:-}"',
        "fixture", helper,
    ]
    clean = {"HOME": str(isolated), "TE_INFRA_HOME": str(infra), "PATH": os.defpath}
    runtime, state, shared = subprocess.check_output(command, env=clean, text=True).splitlines()
    assert runtime == str(infra / ".local/opt/evolvegear/current/runtime")
    assert state == str(infra / ".local/state/tokeneconomizer/primary")
    assert shared == ""
    explicit = dict(clean, TE_RUNTIME_ROOT=str(tmp_path / "Runtime Override"),
                    TE_STATE_BASE=str(tmp_path / "State Base"),
                    TOKENECONOMIZER_HOME=str(tmp_path / "Private Override"),
                    TE_ENABLE_SHARED="1", TE_SHARED_KNOWLEDGE_DIR="")
    runtime, state, shared = subprocess.check_output(command, env=explicit, text=True).splitlines()
    assert runtime == explicit["TE_RUNTIME_ROOT"]
    assert state == explicit["TOKENECONOMIZER_HOME"]
    assert shared == "" and not (tmp_path / "State Base/shared").exists()
    status = subprocess.run(["bash", "-c", 'source "$1"; te_enable_profile "../outside"', "test",
                             helper], env=explicit)
    assert status.returncode == 2
