## Change and rationale

What problem does this solve? State any change to the served model's checkpoint, Hyperflare version, preparation or serving defaults.

## Verification

List the commands run, results and any checks not run. Use only synthetic examples; omit credentials, environment dumps and full logs.

- Run `scripts/check-offline.sh` for shell syntax, Python tests and stack digest checks.
- For launcher changes, include startup, restart failure and stop behavior.
- For inference changes, report Flare and recipe revisions, export options, `PARALLEL` and shared KV limit. Document any reply differences.
- For performance claims, include repeated paired measurements, first-token latency and minimum `MemAvailable`. Separate aggregate throughput from per-request decode speed.

## Compatibility and rollback

How can an operator revert the change? Link any relevant README or serving specification updates.
