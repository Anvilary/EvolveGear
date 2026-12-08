"""A same-version package from a different source commit fails release verification."""
import io
from pathlib import Path
import shutil
import subprocess
import tarfile
import zipfile

import pytest

from scripts import release_candidate, verify_release


def test_expected_revision_rejects_mixed_artifacts(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    root = Path(verify_release.__file__).resolve().parents[1]
    for name in (*release_candidate.RUNTIME, "README.md", "pyproject.toml", "MANIFEST.in",
                 ".gitattributes"):
        item = root / name
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if item.is_dir():
            shutil.copytree(item, target, ignore=shutil.ignore_patterns("__pycache__", "lib"))
        else:
            shutil.copy2(item, target)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=source, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Release fixture")
    git("config", "user.email", "release@example.invalid")
    git("config", "core.autocrlf", "false")
    git("add", ".")
    git("commit", "-qm", "First release source")
    first = git("rev-parse", "HEAD")
    # Keep every runtime module unchanged. A source change still yields a different revision.
    (source / "README.md").write_text("Fixture README\n", encoding="utf-8")
    git("commit", "-qam", "Second release source")
    second = git("rev-parse", "HEAD")
    monkeypatch.setattr(verify_release, "REPO", source)
    monkeypatch.setattr(release_candidate, "REPO", source)

    prefix = f"evolvegear-{verify_release.VERSION}"
    metadata = f"Name: evolvegear\nVersion: {verify_release.VERSION}\n".encode()

    def write_tar(path, files):
        with tarfile.open(path, "w:gz") as package:
            for name, data in files.items():
                item = tarfile.TarInfo(name)
                item.size = len(data)
                package.addfile(item, io.BytesIO(data))

    def package_fixture(directory, revision):
        directory.mkdir()
        original = verify_release.source_at(revision)
        payload = {name: data for name, data in original.items()
                   if name.startswith("tokeneconomizer/") and name.endswith((".py", ".json"))}
        legal = {name: original[name] for name in ("LICENSE", "NOTICE")}
        meta = f"{prefix}.dist-info"
        with zipfile.ZipFile(directory / f"{prefix}-py3-none-any.whl", "w") as package:
            package.writestr(f"{meta}/METADATA", metadata)
            package.writestr(f"{meta}/entry_points.txt", "[console_scripts]\n"
                             "evolvegear = tokeneconomizer.plugin.cli:main\n"
                             "te = tokeneconomizer.plugin.cli:main\n")
            for name, data in legal.items():
                package.writestr(f"{meta}/licenses/{name}", data)
            for name, data in payload.items():
                package.writestr(name, data)
        sdist = {**payload, **legal, "PKG-INFO": metadata, "evolvegear.egg-info/PKG-INFO": metadata}
        sdist.update({name: original[name] for name in ("README.md", "pyproject.toml", "MANIFEST.in")})
        write_tar(directory / f"{prefix}.tar.gz", {f"{prefix}/{name}": data for name, data in sdist.items()})
        release_candidate.build(revision, directory / f"{prefix}-runtime.tar.gz")

    stale = tmp_path / "stale"
    expected = tmp_path / "expected"
    package_fixture(stale, first)
    package_fixture(expected, second)
    assert verify_release.inspect(stale, first)["revision"] == first
    assert verify_release.inspect(expected, second)["revision"] == second
    for suffix, error in (("-py3-none-any.whl", "wheel payload differs"),
                          (".tar.gz", "sdist payload differs"),
                          ("-runtime.tar.gz", "runtime receipt differs")):
        name = f"{prefix}{suffix}"
        path = expected / name
        fresh = path.read_bytes()
        path.write_bytes((stale / name).read_bytes())
        with pytest.raises(ValueError, match=error):
            verify_release.inspect(expected, second)
        path.write_bytes(fresh)

    runtime = expected / f"{prefix}-runtime.tar.gz"
    with tarfile.open(runtime) as package:
        files = verify_release.tar_files(package)
    files["antigravity/tokeneconomizer/lib/" + verify_release.STAMP] = (
        verify_release.source_at(first)[verify_release.STAMP])
    write_tar(runtime, files)
    with pytest.raises(ValueError, match="antigravity bundled payload differs"):
        verify_release.inspect(expected, second)
