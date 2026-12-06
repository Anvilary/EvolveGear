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
