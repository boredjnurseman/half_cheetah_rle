# SAC Mathematical Naming Design

## Goal

Make the SAC implementation easier to connect to its mathematical definition
without changing algorithm behaviour or introducing unnecessary abstractions.

## API change

Rename `soft_update(target_net, online_net, tau)` to
`polyak_update(target_net, online_net, tau)` throughout production code, tests,
and current project documentation. Do not retain a compatibility alias: the
repository owns every current caller, and one canonical name avoids ambiguity.

The function contract remains unchanged. Its docstring will state the update
explicitly:

```text
theta_target <- (1 - tau) * theta_target + tau * theta_online
```

## Mathematical documentation

Add concise equations to the existing functional SAC docstrings:

- Bellman target: `r + gamma * (1 - terminated) * (min(Q_target) - alpha * log_pi)`;
- critic loss: mean squared Bellman error for `Q1` and `Q2`;
- actor loss: `mean(alpha * log_pi - min(Q1, Q2))`;
- temperature loss: `-mean(log_alpha * stop_gradient(log_pi + target_entropy))`.

Keep `alpha`, `gamma`, `tau`, `q1`, `q2`, and `td_target`. These identifiers
already match conventional SAC notation and remain readable Python.

## Verification

Tests will import and call `polyak_update`, retain interpolation and invalid
`tau` coverage, and run red before the production rename. The complete test,
formatting, linting, compilation, British-English, and smoke checks will then be
rerun. No full training, threshold evaluation, or video encoding will run.
