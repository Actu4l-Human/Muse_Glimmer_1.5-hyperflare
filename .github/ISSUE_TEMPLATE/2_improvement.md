---
name: Improvement
about: Propose a change to an existing feature or measurement for the served model.
title: ""
labels: enhancement
---

## Current behavior and proposed change

What should improve, and which workload or configuration would benefit? Does it require a new core export or a different Flare release?

## Evidence and risks

For performance changes, give the Flare and recipe versions, preparation options, `CONTEXT` and `PARALLEL`. Compare equivalent requests on fresh servers. Report throughput, time to first token, minimum `MemAvailable` and any reply changes separately. Distinguish active requests from queued clients.

Use synthetic examples only. Do not include credentials, private data, environment dumps or full logs.
