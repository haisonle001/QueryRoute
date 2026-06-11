# Source Layout

This directory is reserved for the public QueryRoute evaluation package.

Suggested modules:

- `evaluation/`: utilities for joining selector outputs to frozen scores and computing retrieval and decision-quality metrics.
- `selectors/`: baseline selectors, including original, best-single, random, supervised, routing, QPP, and judge selectors.

The current paper-generation scripts live under `queryroute/paper/` and should remain separate from the public benchmark package.

