# Release checklist

- Record the clean source commit, upstream base, public version and native plugin versions.
- Run the offline suite on Python 3.10 and 3.14 with Node 24. Run applicable native fixture gates in disposable profiles and record exact CLI versions and skips.
- Audit every blob in reachable Git history. Check licenses, provenance and notices before requesting publication approval.
- Build from the accepted commit. Git expands the revision stamp in the exported source. The build front end creates the wheel from the sdist, which preserves the same stamp.
- Verify all three artifacts against the expected commit, install them in fresh environments, and rehearse native registration, state isolation and rollback.
- Publish the checksums and manifest with the approved artifacts.

From the clean source checkout, use a fresh output directory and a build environment with `build==1.6.1` and `setuptools==84.2.1`.

```sh
set -eu
revision="$(git rev-parse HEAD)"
SOURCE_DATE_EPOCH="$(git show -s --format=%ct "$revision")"
export SOURCE_DATE_EPOCH
work="$(mktemp -d)"
mkdir "$work/source" "$work/dist"
git archive --output="$work/source.tar" "$revision"
tar -xf "$work/source.tar" -C "$work/source"
python -m build --no-isolation --outdir "$work/dist" "$work/source"
python scripts/release_candidate.py build "$revision" "$work/dist/evolvegear-0.1.0-runtime.tar.gz"
python scripts/verify_release.py "$work/dist" "$work/dist/RELEASE_ARTIFACT_MANIFEST.json" \
  --expected-revision "$revision"
(cd "$work/dist" && sha256sum evolvegear-0.1.0* > SHA256SUMS)
```

The runtime archive normalizes ordering, timestamps, modes and ownership. Record the Python, zlib, Git and packaging tool versions. Wheel timestamps follow `SOURCE_DATE_EPOCH`. The sdist also reflects the backend and source file timestamps. A new source commit changes the embedded revision in every artifact, even if the Python runtime behavior is identical.
