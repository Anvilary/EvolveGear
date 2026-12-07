# Contributing to EvolveGear

Use Python 3.10 or later, Git, and an isolated virtual environment. Install Node.js 24 for the TypeScript fixture tests. Use an account and checkout dedicated to testing native plugins when exercising integrations.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -ra
```

Include the runtime revision, affected host, expected and actual behavior, and the verification command. Prefer synthetic test fixtures. Keep session logs, state roots and provider configuration out of the repository. Avoid changing durable formats or native identifiers without a documented migration and recovery path.

Use the [release checklist](docs/RELEASING.md) for distribution changes. For vulnerability reports, use the [security policy](SECURITY.md).

## CI approval policy

Pull requests from all outside contributors and external forks require explicit approval from a repository maintainer before GitHub Actions workflows run. New commits pushed to an external pull request also require maintainer approval before re-running CI.

Trusted maintainer activity, pushes to `main`, and authorized manual `workflow_dispatch` runs execute with least-privilege `contents: read` permissions and `persist-credentials: false` on checkout. Workflows do not trigger automatically on `issues`, `issue_comment`, or `pull_request_target`.
