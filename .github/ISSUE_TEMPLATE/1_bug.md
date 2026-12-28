---
name: Bug report
about: Report a startup, API, or measurement problem on one DGX Spark.
title: ""
labels: bug
---

## What happened?

Describe what you expected and what happened instead. Include the smallest steps that reproduce the problem using synthetic data.

**Do not attach your `.env`, signing keys, logs, private prompts, or authorization headers.** Remove keys and personal data from all examples, including launch commands.

## Configuration

- Repository commit (`git rev-parse --short HEAD`):
- Checkpoint for the served model:
- Hardware and available memory before launch (`free -g`):
- Flare version (`flare --version`), Ignition and recipe revisions:
- Local export or supplied core, prepared concurrency, requested `PARALLEL` and `CONTEXT`:
- Does the failure occur in preparation, `flare inspect`, launch, readiness or a subsequent request?

Quote only the relevant redacted diagnostic. Do not share core files or private state.
