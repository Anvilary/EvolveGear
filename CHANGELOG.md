# Changelog

## 0.1.1

- Improves prompt-conditioned retrieval precision under `microskills_retrieval=expanded` by matching snake_case and kebab-case file stems (while guarding generic stems) for `cmd_repair` and `file_relation`, restricting `anchor_doc` word fallback to single-segment subtrees, and enforcing word-boundary matching so multi-segment docs do not leak across sibling subtrees.
- Fixes `te status` shared-delivery telemetry to distinguish and deduplicate non-shadow session-start (`startup_injected_sessions`) and prompt-conditioned (`prompt_injected_sessions`) deliveries inside `injected_sessions`.
- Adds read-only `shared` delivery and abstention explanations to `te status --explain` without modifying evidence thresholds, safety checks, or state compatibility.

## 0.1.0

- First independent EvolveGear release. Adds the `evolvegear` distribution and CLI while preserving `te`, the Python namespace, native plugin identifiers and state compatibility.
- Learns deterministic repairs with `microskills=envfacts`. Conservative retrieval checks evidence and applicability. Optional shared banks give compatible agents scoped access to qualified facts.
- Ships self-contained, versioned native bundles with verified source provenance and documented installation, activation, update and rollback.
- Preserves concurrent resume updates during fold publication and supports recovery through the authoritative fold index.
- Includes offline diagnostics and deterministic validation. See [benchmark status](docs/BENCHMARKS.md) for the scope of the evidence.
