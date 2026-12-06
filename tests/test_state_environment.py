"""Regression tests for explicit environment ownership and cross-profile state isolation."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tokeneconomizer.plugin import context, hosts, paths, shared, sidecall
from tokeneconomizer.trace import antigravity, claude, codex


def test_explicit_env_home_overrides_process_home(tmp_path):
    alt_home = tmp_path / "alt_home"
    alt_home.mkdir()
    env = {"HOME": str(alt_home)}

    assert paths.state_root(env) == os.path.abspath(str(alt_home / ".tokeneconomizer"))
    assert paths.home_dir(env) == os.path.realpath(str(alt_home))

    env_tilde = {"HOME": str(alt_home), "TOKENECONOMIZER_HOME": "~/custom-te"}
    assert paths.state_root(env_tilde) == os.path.abspath(str(alt_home / "custom-te"))

    repo = paths.RepoId(root=str(tmp_path / "repo"), key="app-1234567890", label="org/app", remote="", how="dir")
    assert paths.shared_repo_dir("~/shared", "default", repo, env=env) == os.path.abspath(
        str(alt_home / "shared" / "default" / "repos" / "app-1234567890")
    )

    assert codex.codex_home_dir(env) == str(alt_home / ".codex")
    assert claude.claude_projects_dir(env) == str(alt_home / ".claude" / "projects")
    assert antigravity.antigravity_home_dir(env) == str(alt_home / ".gemini" / "antigravity-cli")


@pytest.mark.real_sidecalls
def test_sidecall_no_reply_and_refusal_write_only_to_call_env(tmp_path):
    alt_home = tmp_path / "alt_home"
    alt_state = tmp_path / "alt_state"
    alt_home.mkdir()
    alt_state.mkdir()

    env = {
        "HOME": str(alt_home),
        "TOKENECONOMIZER_HOME": str(alt_state),
        "TE_PROFILE": "codex01",
    }
    out = SimpleNamespace(returncode=1, stdout="", stderr="Please run /login to authenticate")
    sidecall._no_reply("codex", out, env=env)

    assert (alt_state / "errors.log").is_file()
    assert (alt_state / "hosts" / "codex" / "sidecall.json").is_file()
    assert not (alt_home / ".tokeneconomizer").exists()

    # Refusal in codex_call also writes to call_env state root, not process HOME.
    bad_env = dict(env, CODEX_HOME=str(tmp_path / "missing-codex"))
    text, eff = sidecall.codex_call("hello", env=bad_env)
    assert (text, eff) == ("", None)
    audit = alt_state / "sidecall-audit.jsonl"
    assert audit.is_file()
    rows = [json.loads(ln) for ln in audit.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rows and rows[-1]["status"] == "rejected"


def test_clean_subprocess_cross_profile_isolation(tmp_path):
    """Running LiveContext + shared + history in a clean subprocess never touches parent HOME."""
    sub_home = tmp_path / "sub_home"
    sub_state = tmp_path / "sub_state"
    shared_dir = tmp_path / "shared"
    repo_dir = tmp_path / "repo"
    sub_home.mkdir()
    sub_state.mkdir()
    shared_dir.mkdir()
    repo_dir.mkdir()

    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True)
    (repo_dir / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo_dir), check=True)

    # Marker in an unrelated profile home that must never be touched.
    foreign_home = tmp_path / "foreign_home"
    foreign_home.mkdir()

    script = (
        "import json, os; "
        "from tokeneconomizer.plugin import context, fold, history, hosts, shared; "
        "env = dict(os.environ); "
        f"ctx = context.LiveContext.build(hosts.Codex(), {str(repo_dir)!r}, env=env, session_id='s1'); "
        "p = history.plan(ctx); "
        "print(json.dumps({'root': ctx.root, 'planned': len(p['sessions'])}))"
    )
    sub_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        "HOME": str(sub_home),
        "TOKENECONOMIZER_HOME": str(sub_state),
        "TE_PROFILE": "codex01",
        "TE_SHARED_KNOWLEDGE_DIR": str(shared_dir),
    }
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(res.stdout)
    assert out["root"] == str(sub_state)
    assert not (foreign_home / ".tokeneconomizer").exists()
    assert not (sub_home / ".tokeneconomizer").exists()
