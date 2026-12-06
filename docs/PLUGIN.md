# Configuration, privacy and CLI

EvolveGear computes settings at each hook. Precedence is built-in defaults, the state root's `config.json`, the repository's settings **within that state root**, then environment overrides. A repository checkout's arbitrary project configuration does not grant EvolveGear permissions. Native adapters can limit features that their host cannot safely run. `TE_DISABLE=1` wins over configuration which enables the runtime.

| Setting | Initial value and effect |
| --- | --- |
| `microskills` | `off`. Set `envfacts` to learn and retrieve deterministically. |
| `microskills_retrieval`, `form_repair_evidence` | `conservative`. Expanded retrieval and opportunity-based repair evidence are experimental opt-ins. |
| `microskills_procedures` | `on` when learning is enabled. Retains verified safe command settings subject to scope. |
| `microskills_provisional`, `microskills_recovery` | `off`. The latter is a mid-turn hint, separate from fold/accounting recovery. |
| `history_import` | `false`. An explicit history command can also request import. |
| `shared_knowledge_dir` | Empty. A nonempty path opts the profile into sharing. |
| `toolprune` | `propose`. Supported hosts can propose changes for review. `apply` and explicit `auto` can change host configuration. |
| `loopguard`, `local_model`, `repomap` | `off`. |

Use `evolvegear config show --host codex` to inspect the effective configuration and `config set KEY=VALUE` to set a repository override. Add `--global` to write the state root's configuration. Explicit legacy values keep their meanings. In legacy files and environment variables, `microskills=on` means `envfacts+distiller`, `loopguard=on` means `nudge`, and `toolprune=on` means `auto`. Use the explicit safe values when migrating older profiles. Choosing a local model for an enabled side-call role can fall back to the host runner. `probe` is a separate, explicit model-using command.

Auxiliary calls that use a nonempty Codex profile configuration require Python 3.11 or later so the runtime can parse it fully and disable configured tools. Deterministic learning remains available on Python 3.10. Set `TE_PYTHON` in the agent launch environment to select an interpreter for the hooks.

## Evidence and privacy

Native adapters read selected local transcript formats. Command and result pairs can become evidence of a repair. Confirmation requires independent observations and retrieval checks repository identity, path, environment requirements and contradictory evidence. The deterministic stage does not treat an assistant's account of a command as proof it ran. Ambiguous execution outcomes are excluded from verified evidence. Output and learned text still have to pass admission and rendering rules.

> [!CAUTION]
> Store state and backups in private directories. Paths, command patterns and repository metadata can be sensitive. Treat the shared bank as trusted local state. Limit write access to participants you trust. Namespaces segment routing within a bank. Use distinct directories and OS permissions for hard isolation.

Set the same approved `TE_SHARED_KNOWLEDGE_DIR` and `TE_SHARED_NAMESPACE` on participating hosts. Distinct profile roots retain their own local facts and accounting. Shared facts are filtered by repository identity and applicability, including required paths. A missing required executable or incompatible checkout can make a fact ineligible. Assess the trust and privacy implications before connecting profiles, especially when using the default namespace. An explicitly empty `TE_SHARED_KNOWLEDGE_DIR` disables sharing even when configuration specifies a directory.

## History and diagnostics

Start with `evolvegear history import --dry-run --host codex`. Check the selected profile, repository and history exclusions before applying. History access is local and folding imports uses deterministic learning even when a live proposer is enabled. Historical limits default to 420 sessions and 365 days. The host's reader must be able to identify the repository and completed transcript.

**Reconcile** rebuilds eligible state in chronological order through a staging store and journal. It can stop at its time budget and resume. Missing or rewritten inputs can prevent a complete rebuild. Snapshot before changing extraction policies or running large imports, and coordinate with all writers. See [installation and rollback](INSTALLATION.md#update-back-up-and-roll-back).

Diagnostics run only on request. `evolvegear diagnose TRACE` examines a selected completed log. `--agentrx-ir` can export a minimal redacted structure for supported cases. Review diagnostic output before transferring it. Diagnostic findings are separate from promotable evidence.

## CLI reference

| Command | Use |
| --- | --- |
| `evolvegear --version` | Public version. The native launcher and `te` use the same runtime. |
| `status --explain`, `doctor` | Inspect runtime, host, settings and state. |
| `config show/set/unset` | Inspect or change effective configuration. |
| `microskills show/forget/unforget` | Inspect or curate repository-local facts. |
| `shared show/reject/restore` | Inspect or curate qualified shared facts. |
| `history status/import/catchup/reconcile` | Inspect or process selected historical evidence. |
| `history snapshot/restore-snapshot` | Verify a backup or restore with quarantine. |
| `toolprune show/apply/restore` | Inspect and explicitly manage host pruning. |
| `diagnose TRACE` | Produce an offline diagnostic report. |

`--host HOST` and `--cwd DIR` select the host and repository. For troubleshooting, use the installed runtime's `doctor`, verify the host's hook registration points to the intended artifact, then check the selected state root's `errors.log`. Avoid publishing that log without review.
