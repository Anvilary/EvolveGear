![Anvilary Tools](https://raw.githubusercontent.com/Anvilary/.github/1fb5a3122a855e5a6c813acbbe1fee10b39cd165/profile/assets/anvilary-readme-banner-1920x640.png)

# EvolveGear

**Persistent operational learning for AI coding agents.**

An open-source project from [Anvilary Tools](https://anvilary.tools), part of the **Gear Series**.

**Learn. Share. Improve.**

Coding agents can rediscover the same broken command or missing dependency every time they open a repository. EvolveGear learns from observed failures and successful repairs in local session records. It can suggest a working command in a later session when enough independent evidence supports the repair and the current checkout meets its prerequisites.

Learning and retrieval are local-first. The deterministic learning mode uses no auxiliary inference. An explicitly configured shared bank lets compatible agents, such as Codex and Antigravity, reuse qualified evidence within the same repository and trust boundary. Separate profile state and namespaces scope what each agent can retrieve.

## Quick start

Use Python 3.10 or later. Verify the release archive, activate its exact revision, and register it with your native agent. The optional wheel installs `evolvegear` and the compatible `te` command. [Installation, activation and rollback](docs/INSTALLATION.md)

Enable deterministic learning in the same state root the agent uses. This example uses the standalone CLI and Codex.

```sh
export TOKENECONOMIZER_HOME="$HOME/.local/state/evolvegear"
evolvegear config set microskills=envfacts --global --host codex
evolvegear status --explain --host codex
```

> [!IMPORTANT]
> Keep profiles separate by default. Share a bank only across profiles inside the same trust boundary and use a dedicated namespace. A recommendation is advisory. EvolveGear checks repository and environment applicability before rendering it. [Configuration and privacy](docs/PLUGIN.md)

## Compatibility and qualification

- **Linux**: supported and qualified (Python 3.10 and 3.14, native Codex and OpenCode integration gates, and reproducible release artifact checks).
- **Windows**: experimental, with known filesystem, locking, and provenance compatibility failures.
- **macOS and WSL2**: not independently qualified.

Codex, Claude Code and Antigravity CLI are the primary cross-agent learning integrations. The integration matrix documents other hosts, the evidence for each, and experimental support. Keep Pi in a private state root unless you deliberately qualify a shared deployment. [Native integrations and limitations](docs/INSTALLATION.md#native-integrations)

Deterministic fixtures cover qualified transfer, incompatible environments and namespace isolation. Live comparative measurements are pending. [Benchmark status](docs/BENCHMARKS.md)

<details>
<summary>Architecture, maintenance and compatibility identifiers</summary>

The Python namespace and native plugin identifier remain `tokeneconomizer`. State paths and `TOKENECONOMIZER_*` environment variables retain their compatibility meanings. [Architecture and state lifecycle](docs/ARCHITECTURE.md), [documentation and support](docs/README.md)

</details>

## Origins

EvolveGear is an independently maintained derivative of Microsoft TokenEconomizer, distributed under the original MIT license. The pinned upstream revision, research authors, and AgentRx attribution are documented in the source provenance. [Source provenance](docs/ATTRIBUTION.md), [NOTICE](NOTICE), [MIT license](LICENSE)
