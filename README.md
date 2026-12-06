# EvolveGear

**Learn. Share. Improve.**

**Persistent operational learning for AI coding agents.** An [Anvilary Tools](https://anvilary.tools) product in the **Gear Series**.

Coding agents can rediscover the same broken command, missing dependency or repository convention in every new session. EvolveGear can learn from observed tool execution and give a later session a short, applicable recommendation. A failed command followed by a verified working alternative is one source of evidence. Repeated observations, provenance and applicability checks determine whether a recommendation can be reused.

With an explicitly configured shared bank, compatible agents can reuse qualified evidence for the same repository and environment. Codex can, for example, benefit from a repair observed by Antigravity. This is operational learning from local records. The agents' model weights are unaffected.

## Quick start

Use Python 3.10 or later and the native CLI for your agent. Follow the [installation walkthrough](docs/INSTALLATION.md) to verify the wheel and runtime archive, activate the exact release, and register it with your agent. The wheel is optional for native users. Its standalone `evolvegear` and `te` commands use the same state when pointed at the same `TOKENECONOMIZER_HOME`.

## Compatibility and evidence

Codex, Claude Code and Antigravity are the primary cross-agent learning integrations. The release qualification uses synthetic transcript and hook fixtures for cross-agent transfer, incompatible environments, duplication and contradiction. Native package and CLI results have their own scope. Pi can use a separate private state root. See the [integration matrix](docs/INSTALLATION.md#native-integrations) for other host adapters and experimental surfaces.

EvolveGear has no live comparative performance result for this release. The original TokenEconomizer paper measured average token-cost reductions of 18.4–30.9% across its tested Claude Code, Codex and Copilot CLI settings with comparable task success. Those are upstream research results. [TokenEconomizer paper](https://arxiv.org/abs/2610.22732)

## Documentation

- [Installation, host integrations, updates and rollback](docs/INSTALLATION.md)
- [Configuration, privacy, history and CLI](docs/PLUGIN.md)
- [Learning architecture and state lifecycle](docs/ARCHITECTURE.md)
- [Development, support and attribution](docs/README.md)

## Origins

EvolveGear extends the research and software foundations of [Microsoft TokenEconomizer](https://github.com/microsoft/TokenEconomizer) at revision `7993da53b42288263e2837c96707a2fc30f90066`. Anvilary Tools maintains this independent distribution. The upstream research citation, authors and software notices are in [NOTICE](NOTICE) and [Attribution](docs/ATTRIBUTION.md). See the [MIT license](LICENSE).
