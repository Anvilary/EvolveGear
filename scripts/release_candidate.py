#!/usr/bin/env python3
"""Build and switch exact EvolveGear runtime artifacts in an explicitly initialized root.

Native registration and knowledge state are managed separately.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

REPO = Path(__file__).resolve().parents[1]
STAGE = ("runtime", "marketplace", "antigravity", "droid")
RUNTIME = (
    "plugin", "tokeneconomizer", ".claude-plugin", "LICENSE", "NOTICE", "package.json",
    "scripts/build_plugin.py", "scripts/release_candidate.py", "scripts/te_profile_manager.py",
    "scripts/tokeneconomizer-profile.sh",
)
MARKER = ".tokeneconomizer-release-lab"
RECEIPT = "RELEASE.json"
COMMIT = re.compile(r"[a-f0-9]{40}")
DIGEST = re.compile(r"[a-f0-9]{64}")


def sha256(path):
    with open(path, "rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_tar(stage, out):
    with gzip.GzipFile(fileobj=out, filename="", mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
            for path in sorted(stage.rglob("*")):
                if path.is_dir():
                    continue
                if not path.is_file() or path.is_symlink():
                    raise ValueError("a release member was not a regular file")
                entry = tarfile.TarInfo(path.relative_to(stage).as_posix())
                entry.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                entry.size = path.stat().st_size
                with path.open("rb") as src:
                    tar.addfile(entry, src)


def build(revision, output):
    commit = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                      f"{revision}^{{commit}}"], cwd=REPO, encoding="utf-8").strip()
    if not COMMIT.fullmatch(commit):
        raise ValueError("expected a Git commit")
    with tempfile.TemporaryDirectory(prefix="te-release-build-") as temp:
        base = Path(temp)
        stage = base / "stage"
        runtime = stage / "runtime"
        runtime.mkdir(parents=True)
        with subprocess.Popen(["git", "archive", "--format=tar", commit, "--", *RUNTIME],
                              cwd=REPO, stdout=subprocess.PIPE) as git:
            # This input comes from the requested Git tree, not a downloaded tarball.
            with tarfile.open(fileobj=git.stdout, mode="r|") as archive:
                for member in archive:
                    # No symlinks are needed: runtime launchers can import the adjacent package.
                    if member.isfile():
                        target = runtime / member.name
                        target.parent.mkdir(exist_ok=True, parents=True)
                        with target.open("xb") as out:
                            shutil.copyfileobj(archive.extractfile(member), out)
                        target.chmod(member.mode & 0o777)
            if git.wait():
                raise ValueError("git archive failed")
        for layout, flags in (("marketplace", ()), ("antigravity", ("--antigravity",)),
                              ("droid", ("--droid",))):
            subprocess.run([sys.executable, str(runtime / "scripts/build_plugin.py"),
                            "--out", str(stage / layout), *flags],
                           check=True, stdout=subprocess.DEVNULL)
        (stage / RECEIPT).write_text(json.dumps({"format": 1, "commit": commit}, sort_keys=True) + "\n", encoding="utf-8")
        with output.open("xb") as handle:
            _artifact_tar(stage, handle)
    print(json.dumps({"commit": commit, "sha256": sha256(output), "artifact": str(output)}))


def lab_root(root, init=False):
    root = root.absolute()
    if root.is_symlink() or root.resolve() != root:
        raise ValueError("lab path must be canonical and not a symlink")
    if init:
        root.mkdir(mode=0o700)  # never adopt an existing directory
        (root / MARKER).write_text("TokenEconomizer release lab 1\n", encoding="utf-8")
        (root / "releases").mkdir(mode=0o700)
    elif ((root / MARKER).is_symlink() or not (root / MARKER).is_file()
          or (root / MARKER).read_text(encoding="utf-8") != "TokenEconomizer release lab 1\n"
          or not (root / "releases").is_dir() or (root / "releases").is_symlink()):
        raise ValueError("use init with a new lab directory first")
    return root


def _extract(archive, dest):
    total, names = 0, set()
    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            total += member.size
            if (not name.parts or name.is_absolute() or ".." in name.parts or "\\" in member.name
                    or name in names or not member.isfile() or total > 64 << 20 or len(names) >= 5000
                    or (str(name) != RECEIPT and name.parts[0] not in STAGE)):
                raise ValueError("invalid release member")
            target = dest.joinpath(*name.parts)
            target.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
            with target.open("xb") as out:
                shutil.copyfileobj(tar.extractfile(member), out)
            target.chmod(0o500 if member.mode & 0o111 else 0o400)
            names.add(name)


def install(root, artifact, expected):
    base = lab_root(root) / "releases"
    if not DIGEST.fullmatch(expected):
        raise ValueError("expected a pinned SHA-256")
    with artifact.open("rb") as stream:
        actual = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            actual.update(chunk)
        if actual.hexdigest() != expected:
            raise ValueError("release SHA-256 mismatch")
        stream.seek(0)
        with tempfile.TemporaryDirectory(dir=base, prefix=".extract-") as temp:
            stage = Path(temp) / "release"
            stage.mkdir(mode=0o700)
            _extract(stream, stage)
            info = json.loads((stage / RECEIPT).read_text(encoding="utf-8"))
            commit = info.get("commit", "")
            if (info.get("format") != 1 or not COMMIT.fullmatch(commit)
                    or not (stage / "marketplace/tokeneconomizer/scripts/te-hook").is_file()
                    or not (stage / "antigravity/tokeneconomizer/hooks.json").is_file()
                    or not (stage / "runtime/scripts/tokeneconomizer-profile.sh").is_file()):
                raise ValueError("invalid release receipt or layout")
            dest = base / commit
            if os.path.lexists(dest):
                raise ValueError("this revision is already installed")
            stage.rename(dest)
    print(dest)


def activate(root, commit):
    root = lab_root(root)
    if not COMMIT.fullmatch(commit):
        raise ValueError("activation requires an exact installed commit")
    dest = root / "releases" / commit
    if dest.is_symlink() or not (dest / RECEIPT).is_file():
        raise ValueError("revision is not installed")
    info = json.loads((dest / RECEIPT).read_text(encoding="utf-8"))
    if info != {"format": 1, "commit": commit}:
        raise ValueError("release receipt does not match the selected commit")
    pointer = root / "current"
    if os.path.lexists(pointer) and not pointer.is_symlink():
        raise ValueError("current exists and is not a symlink")
    with tempfile.TemporaryDirectory(dir=root, prefix=".activate-") as temp:
        link = Path(temp) / "link"
        link.symlink_to(dest.relative_to(root), target_is_directory=True)
        os.replace(link, pointer)
    print(dest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("build")
    q.add_argument("revision")
    q.add_argument("output", type=Path)
    for action in ("init", "install", "activate"):
        q = sub.add_parser(action)
        q.add_argument("root", type=Path)
        if action == "install":
            q.add_argument("artifact", type=Path)
            q.add_argument("--sha256", required=True)
        elif action == "activate":
            q.add_argument("commit")
    a = p.parse_args(argv)
    try:
        if a.action == "build":
            build(a.revision, a.output)
        elif a.action == "init":
            print(lab_root(a.root, init=True))
        elif a.action == "install":
            install(a.root, a.artifact, a.sha256)
        else:
            activate(a.root, a.commit)
    except (OSError, ValueError, tarfile.TarError, subprocess.SubprocessError) as exc:
        p.exit(2, f"release: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
