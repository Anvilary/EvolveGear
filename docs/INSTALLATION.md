# Installation and native integrations

Python 3.10 or later is required. The Python runtime uses the standard library. The wheel provides the `evolvegear` and `te` commands. Native integrations require the runtime archive, which carries host manifests, launchers and the embedded Python package. Use a user-owned virtual environment for the wheel.

## Platform support

- **Linux**: supported and qualified on Python 3.10 and 3.14.
- **Windows**: experimental, with known filesystem, locking, and provenance compatibility failures.
- **macOS and WSL2**: not independently qualified.

## Install the native runtime

Run the following in a POSIX shell from the directory containing the downloaded files. Use the full source commit and SHA-256 values from the authenticated release manifest. `set -eu` stops this setup shell on failed checks.

```sh
set -eu
archive="$PWD/evolvegear-0.1.0-runtime.tar.gz"
wheel="$PWD/evolvegear-0.1.0-py3-none-any.whl"
printf '%s\n' 'Enter the source commit and runtime SHA-256 on separate lines:'
read -r revision
read -r runtime_sha256

verify_sha256() {
  python3 - "$1" "$2" <<'PYVERIFY'
import hashlib
import re
import sys

path, expected = sys.argv[1:]
with open(path, "rb") as stream:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
if not re.fullmatch(r"[0-9a-f]{64}", expected) or digest.hexdigest() != expected:
    sys.exit(f"SHA-256 verification failed for {path}")
PYVERIFY
}
verify_sha256 "$archive" "$runtime_sha256"
```

On Windows, compare `Get-FileHash -Algorithm SHA256` against the authenticated digest before opening either artifact. Use an empty, versioned directory for the runtime, retain previous versions and use the bundled `.cmd` launchers where supported. The managed `current` selector uses POSIX symlinks.

Install and activate the runtime from the verified archive. `init` creates a new managed root. If the root already contains a managed installation, `install` validates and reuses it. If the path contains unrelated files, choose a new root. If the revision is already installed, inspect its `RELEASE.json` and use `activate` directly with the verified revision.

```sh
installer="$(mktemp -d)"
tar -xOf "$archive" runtime/scripts/release_candidate.py > "$installer/install.py"
root="$HOME/.local/opt/evolvegear"
mkdir -p "$(dirname "$root")"
if [ ! -e "$root" ] && [ ! -L "$root" ]; then
  python3 "$installer/install.py" init "$root"
fi
release="$(python3 "$installer/install.py" install "$root" "$archive" --sha256 "$runtime_sha256")"
test "$release" = "$root/releases/$revision"
python3 "$installer/install.py" activate "$root" "$revision"
rm "$installer/install.py"
rmdir "$installer"
"$release/marketplace/tokeneconomizer/scripts/te" --version
```

For the optional standalone CLI, verify its wheel and use a fresh virtual environment. Both commands use the same local state as the native plugin when `TOKENECONOMIZER_HOME` is set in both launch environments.

```sh
printf '%s\n' 'Enter the wheel SHA-256:'
read -r wheel_sha256
verify_sha256 "$wheel" "$wheel_sha256"
venv="$HOME/.local/opt/evolvegear-cli/$revision"
python3 -m venv "$venv"
"$venv/bin/python" -m pip install --no-index --no-deps "$wheel"
"$venv/bin/evolvegear" --version
"$venv/bin/te" --version
```

Choose a separate state directory for each trust boundary. Set it in the agent's launch environment before registering hooks. This example opts into deterministic learning for Codex.

```sh
export TOKENECONOMIZER_HOME="$HOME/.local/state/evolvegear"
te="$release/marketplace/tokeneconomizer/scripts/te"
"$te" config set microskills=envfacts --global --host codex
```

## Native integrations

| Host | Bundle and evidence |
| --- | --- |
| Codex | `marketplace`. Synthetic native-hook and transcript fixtures and a gated CLI suite with a loopback mock. |
| Claude Code | `marketplace`. Hook and transcript fixtures. Earlier runtime revisions also have isolated mock probes. |
| Antigravity CLI | `antigravity/tokeneconomizer`. Native payload and history fixtures. Earlier revisions have native installation and offline probes. Desktop log readers have fixtures only. |
| Pi | `marketplace/tokeneconomizer/pi`. Extension fixtures. Earlier revisions have a native private-state mock probe. |
| Copilot CLI | `marketplace`. Native hook, transcript and permission fixtures. |
| OpenCode | `marketplace/tokeneconomizer/opencode`. 1.x/2.x adapter fixtures and a gated native suite. |
| Factory Droid | `droid`. Experimental package and hook fixtures. See [Droid limitations](DROID.md). |
| Cursor, Grok Build, Hermes | Experimental inherited adapters. Host and packaging fixtures cover some surfaces. |

Run the commands for the hosts you use. Register from `$release`, the immutable revision directory. Native managers may copy the bundle into a cache.

```sh
codex plugin marketplace add "$release/marketplace"
codex plugin add tokeneconomizer@tokeneconomizer

claude plugin marketplace add "$release/marketplace"
claude plugin install tokeneconomizer@tokeneconomizer

agy plugin install "$release/antigravity/tokeneconomizer"
```

Review the installed hook commands in the agent's trust interface. Open a new session to pick up the hooks. Check `"$te" status --explain --host codex` from the monitored repository, substituting the appropriate host name.

<details>
<summary>Other host registrations</summary>

- **Pi** supports loading the extension explicitly with `pi -e "$release/marketplace/tokeneconomizer/pi/tokeneconomizer.ts"`. Keep its state separate unless you deliberately qualify a shared deployment.
- **Copilot CLI** uses `copilot plugin marketplace add "$release/marketplace"` and `copilot plugin install tokeneconomizer@tokeneconomizer`.
- **Droid** uses `droid plugin marketplace add "$release/droid"` and `droid plugin install tokeneconomizer@tokeneconomizer-droid --scope user`.
- **OpenCode** can load the bundled `opencode/tokeneconomizer.ts` through a symlink under its configured plugins directory. Keep the symlink target in the versioned bundle so the dispatcher can locate the launchers.
- **Cursor** can load the marketplace plugin directory from its local plugins directory on supported POSIX hosts. Its event-based transcript has no token accounting.
- **Grok Build** uses the Claude-compatible plugin and can discover copies in the Claude plugin directory. Check both profiles before enabling or removing that copy.
- **Hermes** can load a symlink to the bundled `hermes` directory under the configured `plugins/tokeneconomizer` path. Enable it with `hermes plugins enable tokeneconomizer` before opening a new session.

</details>

## Update, back up and roll back

Close sessions and stop background writers for the affected local state and shared bank. Save the native registration, hook trust settings and state environment for each host. Snapshot to a fresh private directory. Add `--shared-dir "$shared"` to both snapshot commands if the shared bank is outside the state root.

```sh
old_release="$release"
old_revision="$revision"
old_te="$te"
manager="$old_release/runtime/scripts/release_candidate.py"
backup_dir="$(mktemp -d)"
backup="$backup_dir/state"
quarantine="$backup_dir/displaced"
"$old_te" history snapshot --state-root "$TOKENECONOMIZER_HOME" --out "$backup"
```

Set `new_archive` to the downloaded archive path and `new_revision` and `new_sha256` to the authenticated values for that release. The installed manager checks the digest before staging. Test with disposable state before switching active registrations. If you also use the standalone CLI, verify its new wheel and install it in a fresh revision-specific virtual environment as above.

```sh
new_release="$(python3 "$manager" install "$root" "$new_archive" --sha256 "$new_sha256")"
test "$new_release" = "$root/releases/$new_revision"
"$new_release/marketplace/tokeneconomizer/scripts/te" --version
```

Remove the old native registrations for your hosts using the commands under [Disable and uninstall](#disable-and-uninstall). Repeat [Native integrations](#native-integrations) with `release="$new_release"` and `te="$new_release/marketplace/tokeneconomizer/scripts/te"`. Then select the same release for the optional profile manager.

```sh
python3 "$manager" activate "$root" "$new_revision"
"$root/current/marketplace/tokeneconomizer/scripts/te" --version
```

To roll back, quiesce the writers again, remove the new registrations and repeat the registration for the saved `old_release`. Restore the saved hook trust settings as appropriate. Restore the snapshot only if you need to reverse state changes. The restore moves displaced state into quarantine.

```sh
python3 "$manager" activate "$root" "$old_revision"
"$old_te" --version
# Run this line when state restoration is needed.
"$old_te" history restore-snapshot --state-root "$TOKENECONOMIZER_HOME" \
  --snapshot "$backup" --quarantine "$quarantine"
```

## Disable and uninstall

Stop sessions using the affected state. If you applied pruning earlier, review and restore its settings with `"$te" toolprune restore` before uninstalling. To keep the plugin installed but disabled, use `"$te" config set enabled=false --global` against its state root, or set `TE_DISABLE=1` in its launch environment.

Remove the registrations you installed above. For other hosts, reverse the corresponding registration or remove the link from the host configuration. For Pi, stop supplying the extension.

```sh
codex plugin remove tokeneconomizer@tokeneconomizer
codex plugin marketplace remove tokeneconomizer

claude plugin uninstall tokeneconomizer@tokeneconomizer
claude plugin marketplace remove tokeneconomizer

agy plugin uninstall tokeneconomizer
```

Once no sessions, host caches or profiles use this installation, retire it. The state root, external shared bank and backups must be outside the installation root. Check those locations before moving the runtime. Keep the retired directory until you are satisfied with the removal. The dedicated CLI virtual environment may be removed independently.

```sh
retired="$(mktemp -d "$(dirname "$root")/evolvegear-retired.XXXXXX")"
mv "$root" "$retired/runtime"
```

### Optional Agent Hub integration

`runtime/scripts/te_profile_manager.py` reads an Agent Hub manifest and maintains its profiles' EvolveGear configuration. It does not register native hooks. Run `python3 "$root/current/runtime/scripts/te_profile_manager.py" status --json` and `python3 "$root/current/runtime/scripts/te_profile_manager.py" enable PROFILE --dry-run` after activation. For a custom installation path, pass `--runtime-root "$root/current/runtime"` before the subcommand. Set `TE_INFRA_HOME` to the canonical infrastructure home when an agent launches with an isolated `HOME`. Override with `--manifest` / `TE_AGENT_HUB_MANIFEST`, `--runtime-root` / `TE_RUNTIME_ROOT` and `--state-base` / `TE_STATE_BASE`. Existing launcher overrides such as `TOKENECONOMIZER_HOME` and explicit shim paths still apply. The Bash helper chooses the profile namespace before starting the host. A Codex shim is used only when explicitly configured.
