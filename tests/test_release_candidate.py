"""An exact packaged release can be prepared and rolled back without touching a profile."""
import io
from pathlib import Path
import tarfile
import subprocess
import shutil

import pytest
from scripts import release_candidate as release


def test_reproducible_package_and_atomic_switch(tmp_path, monkeypatch):
    # The package tests also run from shallow clones; make two exact commits locally.
    source = tmp_path / "source"
    for directory in (".claude-plugin", "plugin/scripts", "plugin/hooks", "plugin/slash-commands",
                      "plugin/.antigravity-plugin", "scripts", "tokeneconomizer"):
        (source / directory).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(release.__file__).with_name("build_plugin.py"), source / "scripts/build_plugin.py")
    (source / ".claude-plugin/marketplace.json").write_text('{"plugins": []}')
    (source / "scripts/tokeneconomizer-profile.sh").touch()
    (source / "scripts/te_profile_manager.py").touch()
    (source / "scripts/release_candidate.py").touch()
    (source / "plugin/hooks.json").write_text("{}")
    (source / "plugin/hooks/droid-hooks.json").write_text("{}")
    (source / "plugin/slash-commands/status.md").write_text("status")
    (source / "plugin/.antigravity-plugin/plugin.json").write_text('{}')
    for name in ("te", "te-hook"):
        script = source / "plugin/scripts" / name
        script.write_text("#!/bin/sh\nexit 0\n")
        script.chmod(0o755)
    (source / "LICENSE").touch()
    (source / "NOTICE").write_text("fixture notices")
    (source / "package.json").write_text("{}")
    feature = source / "tokeneconomizer/__init__.py"
    def git(*args):
        subprocess.run(["git", *args], cwd=source, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.name", "Release fixture")
    git("config", "user.email", "release@example.invalid")
    for i in range(2):
        feature.write_text(f"REVISION = {i}\n")
        git("add", ".")
        git("commit", "-qm", f"Fixture {i}")
    monkeypatch.setattr(release, "REPO", source)
    a, b = tmp_path / "a.tgz", tmp_path / "b.tgz"
    release.build("HEAD", a)
    release.build("HEAD", b)
    assert a.read_bytes() == b.read_bytes()
    root = tmp_path / "lab"
    with pytest.raises(ValueError, match="use init"):
        release.install(root, a, release.sha256(a))
    release.lab_root(root, init=True)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release.install(root, a, "0" * 64)
    assert not list((root / "releases").iterdir())
    release.install(root, a, release.sha256(a))
    rev, = (root / "releases").iterdir()
    c = tmp_path / "c.tgz"
    release.build("HEAD^", c)
    release.install(root, c, release.sha256(c))
    other, = set((root / "releases").iterdir()) - {rev}
    release.activate(root, other.name)
    assert (root / "current").resolve() == other
    release.activate(root, rev.name)
    assert (root / "current").resolve() == rev
    assert not (root / "state").exists()
    agy = root / "current/antigravity/tokeneconomizer"
    assert (agy / "hooks.json").is_file() and not (agy / "hooks").exists()
    assert (agy / "lib/tokeneconomizer/__init__.py").is_file()
    assert (root / "current/marketplace/tokeneconomizer/scripts/te").stat().st_mode & 0o100
    for layout in ("marketplace", "antigravity", "droid"):
        assert (rev / layout / "tokeneconomizer/NOTICE").read_text() == "fixture notices"


def test_archive_members_cannot_escape_or_link(tmp_path):
    for name in ("../escape", "/absolute", "runtime/../../../escape", "runtime/link"):
        target = tmp_path / "stage"
        target.mkdir(exist_ok=True)
        content = io.BytesIO()
        with tarfile.open(fileobj=content, mode="w:gz") as tar:
            member = tarfile.TarInfo(name)
            if name.endswith("link"):
                member.type = tarfile.SYMTYPE
                member.linkname = "../../escape"
            tar.addfile(member)
        content.seek(0)
        with pytest.raises(ValueError, match="invalid release member"):
            release._extract(content, target)
    assert not (tmp_path / "escape").exists()


def test_public_documentation_relative_links_resolve():
    import re
    from urllib.parse import unquote

    repo = Path(__file__).resolve().parents[1]
    guides = [repo / "README.md", repo / "SECURITY.md", repo / "CONTRIBUTING.md",
              *sorted((repo / "docs").glob("*.md"))]
    for guide in guides:
        for target in re.findall(r"\]\(([^\s)]+)\)", guide.read_text(encoding="utf-8")):
            if "://" in target:
                continue
            path, _, anchor = target.partition("#")
            file = guide.parent / unquote(path) if path else guide
            assert file.exists(), f"{guide.name}: broken link {target}"
            if anchor and file.suffix == ".md":
                headings = re.findall(r"^#+\s+(.+)$", file.read_text(encoding="utf-8"), re.M)
                slugs = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                assert anchor in slugs, f"{guide.name}: missing anchor {target}"
