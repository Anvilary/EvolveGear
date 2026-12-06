#!/usr/bin/env python3
"""Verify package contents against an explicit Git revision without extracting artifacts."""
import argparse
from email.parser import BytesParser
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

if __package__:
    from .release_candidate import COMMIT, REPO, RUNTIME, sha256
else:
    from release_candidate import COMMIT, REPO, RUNTIME, sha256

UPSTREAM = "7993da53b42288263e2837c96707a2fc30f90066"
VERSION = "0.1.0"
STAMP = "tokeneconomizer/_source_revision.py"
NATIVE = {
    "codex": ("marketplace", ".codex-plugin", VERSION),
    "claude": ("marketplace", ".claude-plugin", VERSION),
    "copilot": ("marketplace", ".github/plugin", VERSION),
    "cursor": ("marketplace", ".cursor-plugin", VERSION),
    "antigravity": ("antigravity", ".antigravity-plugin", VERSION),
    "droid": ("droid", ".factory-plugin", "0.2.0"),
}


def check_paths(paths):
    for name in paths:
        path = PurePosixPath(name)
        if (path.as_posix() != name or path.is_absolute() or ".." in path.parts or "\\" in name
                or path.suffix in {".jsonl", ".db", ".sqlite", ".sqlite3", ".log", ".pyc"}
                or any(part in {"experiments", "__pycache__", "tests", ".git", ".env"}
                       for part in path.parts)):
            raise ValueError(f"unexpected package member {name}")
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate package member")


def require(paths, *expected):
    missing = set(expected) - set(paths)
    if missing:
        raise ValueError(f"missing package members {sorted(missing)}")


def source_at(revision):
    if not COMMIT.fullmatch(revision):
        raise ValueError("expected a full source commit SHA")
    raw = subprocess.check_output(
        ["git", "archive", "--format=tar", revision, "--", *RUNTIME,
         "pyproject.toml", "MANIFEST.in", "README.md"], cwd=REPO)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        return {member.name: archive.extractfile(member).read()
                for member in archive if member.isfile()}


def tar_files(package, *, allow_directories=False):
    members = package.getmembers()
    if any(not (m.isfile() or (allow_directories and m.isdir())) for m in members):
        raise ValueError("unexpected non-regular archive member")
    check_paths([m.name for m in members])
    return {m.name: package.extractfile(m).read() for m in members if m.isfile()}


def match_payload(contents, expected, prefix, label):
    actual = {name.removeprefix(prefix): data for name, data in contents.items()
              if name.startswith(prefix)}
    if actual.keys() != expected.keys():
        raise ValueError(f"{label} inventory differs from source: {sorted(actual.keys() ^ expected.keys())}")
    for name, data in expected.items():
        if actual[name] != data:
            raise ValueError(f"{label} differs from source: {name}")


def check_version(metadata):
    headers = BytesParser().parsebytes(metadata, headersonly=True)
    if headers.get_all("Name") != ["evolvegear"] or headers.get_all("Version") != [VERSION]:
        raise ValueError("Python package name or public version differs from release")


def check_source_files(contents, source, prefix, *names):
    for name in names:
        if contents.get(prefix + name) != source[name]:
            raise ValueError(f"package member differs from source: {prefix + name}")


def inspect(directory, revision):
    source = source_at(revision)
    prefix = f"evolvegear-{VERSION}"
    wheel = directory / f"{prefix}-py3-none-any.whl"
    sdist = directory / f"{prefix}.tar.gz"
    runtime = directory / f"{prefix}-runtime.tar.gz"
    modules = {name: data for name, data in source.items() if name.startswith("tokeneconomizer/")}
    python_payload = {name.removeprefix("tokeneconomizer/"): data for name, data in modules.items()
                      if name.endswith((".py", ".json"))}
    require(modules, STAMP, "tokeneconomizer/diagnostics/agentrx_ir.py")
    if (f'REVISION = "{revision}"'.encode() not in source[STAMP].splitlines()
            or f'__version__ = "{VERSION}"'.encode()
            not in source["tokeneconomizer/__init__.py"].splitlines()):
        raise ValueError("source export revision or public version is invalid")

    with zipfile.ZipFile(wheel) as package:
        wheel_paths = package.namelist()
        check_paths(wheel_paths)
        wheel_files = {name: package.read(name) for name in wheel_paths}
    meta = f"{prefix}.dist-info"
    check_version(wheel_files[f"{meta}/METADATA"])
    entry = wheel_files[f"{meta}/entry_points.txt"].decode().splitlines()
    require(entry, "evolvegear = tokeneconomizer.plugin.cli:main", "te = tokeneconomizer.plugin.cli:main")
    check_source_files(wheel_files, source, f"{meta}/licenses/", "LICENSE", "NOTICE")
    if any(not name.startswith((f"{meta}/", "tokeneconomizer/")) for name in wheel_paths):
        raise ValueError("unexpected wheel installation path")
    match_payload(wheel_files, python_payload, "tokeneconomizer/", "wheel payload")

    with tarfile.open(sdist) as package:
        source_files = tar_files(package, allow_directories=True)
    check_version(source_files[f"{prefix}/PKG-INFO"])
    check_version(source_files[f"{prefix}/evolvegear.egg-info/PKG-INFO"])
    match_payload(source_files, python_payload, f"{prefix}/tokeneconomizer/", "sdist payload")
    check_source_files(source_files, source, f"{prefix}/", "LICENSE", "NOTICE", "pyproject.toml",
                       "MANIFEST.in", "README.md")

    with tarfile.open(runtime) as package:
        runtime_files = tar_files(package)
    require(runtime_files, "RELEASE.json", "marketplace/.claude-plugin/marketplace.json",
            "droid/.factory-plugin/marketplace.json")
    if json.loads(runtime_files["RELEASE.json"]) != {"format": 1, "commit": revision}:
        raise ValueError("runtime receipt differs from expected revision")
    match_payload(runtime_files, {name: data for name, data in source.items()
                                  if name not in {"pyproject.toml", "MANIFEST.in", "README.md"}},
                  "runtime/", "runtime payload")
    for layout in ("marketplace", "antigravity", "droid"):
        base = f"{layout}/tokeneconomizer/"
        match_payload(runtime_files, modules, f"{base}lib/", f"{layout} bundled payload")
        check_source_files(runtime_files, source, base, "LICENSE", "NOTICE")
        for launcher in ("te", "te-hook"):
            name = f"scripts/{launcher}"
            if runtime_files.get(base + name) != source[f"plugin/{name}"]:
                raise ValueError(f"{layout} bundled launcher differs from source: {name}")
    versions = {}
    for host, (layout, manifest_dir, version) in NATIVE.items():
        name = f"{manifest_dir}/plugin.json"
        data = runtime_files[f"{layout}/tokeneconomizer/{name}"]
        manifest = json.loads(data)
        if (data != source[f"plugin/{name}"] or manifest["name"] != "tokeneconomizer"
                or manifest["version"] != version):
            raise ValueError(f"{host} native manifest differs from source or expected identity")
        versions[host] = version

    artifacts = {}
    for artifact, paths in ((wheel, wheel_paths), (sdist, source_files), (runtime, runtime_files)):
        artifacts[artifact.name] = {"sha256": sha256(artifact), "bytes": artifact.stat().st_size,
                                    "files": sorted(paths)}
    return {"product": "EvolveGear", "version": VERSION, "revision": revision,
            "upstream": UPSTREAM, "native_plugin_versions": versions, "artifacts": artifacts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--expected-revision", required=True)
    args = parser.parse_args()
    try:
        manifest = inspect(args.directory, args.expected_revision)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, tarfile.TarError,
            zipfile.BadZipFile) as exc:
        parser.exit(2, f"release verification: {exc}\n")
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
