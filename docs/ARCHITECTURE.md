# Architecture

The three mechanisms (see the [main README](../README.md)) know neither the agent, the harness
nor the task domain. Everything specific to those enters through a few small interfaces in the
standard-library-only package `tokeneconomizer`:

- `tokeneconomizer.trace` is the one place a saved session log is read (`load_trajectory`,
  `call_cwds`, `tool_usage`, `parse_catalog`), with one module per agent's format. A new agent
  needs a reader here and nothing else.
- `tokeneconomizer.ledger` and `tokeneconomizer.pricing` are the one definition of cost.
  Mechanisms record their per-task overhead (in the plugin, a session counts as one task); the
  plugin's session ledger and the experiments' aggregation read it back through the same modules,
  so recorded and reported cost cannot drift.
- `tokeneconomizer.domain.DomainAdapter` is the interface to the task domain: reading a session,
  the tools pruning protects or excludes, a trajectory's loop signals, the task text for the
  optional judge, and the micro-skill vocabulary. A new domain is a new adapter, with no change
  to a mechanism. The plugin's adapter is `tokeneconomizer.plugin.adapter.LiveAdapter`; the
  benchmark adapters (SWE-Bench, Web-Bench, CredData, ReposVul) are in
  `experiments/te_bench/adapters/`.
- `tokeneconomizer.stage.Stage` is the set of hooks a mechanism offers whoever runs it:
  `before_task`, `build_tools`, `run_kwargs` and `after_task`.

The plugin and the standalone benchmark facade both run the stages.

- **The plugin** (`tokeneconomizer.plugin`) runs them inside a person's sessions through each
  agent's hooks: `PrefixStage` and `ToolingStage` over each finished session, and the loop guard
  (`loopguard.TurnGuard`) one tool call at a time. What happens at each hook, and what was
  verified on each agent, is in [`PLUGIN.md`](PLUGIN.md).
- **The experiments** (`experiments/te_bench`) run them over benchmark task streams: the
  `Economizer` facade wires the three stages around one adapter, and
  `te_bench.runner.AgentRunner` describes the runner interface. The public source keeps offline
  tools and fixtures for the facade, stage behavior and cost accounting. See the
  [standalone tooling guide](../experiments/README.md).

`tests/test_plugin_package.py` pins both boundaries: the mechanisms never import
`tokeneconomizer.plugin`, and nothing under `tokeneconomizer/` imports `experiments/`.

The opt-in `te diagnose` command is separate from the three mechanisms. It admits explicitly
named, completed Codex, Claude Code, Antigravity or Freehand sessions with the history provenance
checks, correlates native calls in `trace/codex_diagnostics.py` and `trace/native_diagnostics.py`,
and hands the result to `tokeneconomizer.diagnostics`. That package
runs local checks and validates the redacted export against the vendored Microsoft AgentRx
Trajectory IR validator. The hooks and the fact lifecycle do not import diagnostics.

## Deterministic learning lifecycle

1. A native adapter normalizes a completed transcript and keeps command/result pairing, source identity and available execution status. History import additionally checks scope, exclusions and completeness.
2. The fold builds repository-scoped observations under a state lock. Native session IDs and content fingerprints constrain replay across aliases, profiles and resumed sessions. Paid proposer scheduling is a separate live-fold path.
3. The evidence bank records corroboration and contradiction. A procedure can keep the safe settings and relative path that made its working command applicable. Promotion requires eligible observations. A transcript claim in ordinary message text supplies no execution witness.
4. Sharing, when configured, admits transferable facts to a repository and namespace keyed bank. The receiving host checks the checkout and required execution context before delivering advice within its context budget. Invalidated or rejected facts are withheld.
5. The ledger, fold index and state-store journal support recovery and reconciliation. Recovery relies on available local inputs and a later eligible hook or operator command. [Back up state](INSTALLATION.md#update-back-up-and-roll-back) before changing retention or policy.

State lives under `TOKENECONOMIZER_HOME` (by default `~/.tokeneconomizer`). Configuration, ledgers, fact banks and shared state can carry different internal format versions. Public releases retain compatibility contracts through the legacy readers and migration paths. Commands and paths recorded by one host can be inapplicable on another host, even for the same repository.

ExecGear owns recoverable command supervision. EvolveGear's recovery concerns its own learning state and accounting.
