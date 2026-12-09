# v2: new architecture

The main line of work.

## Architecture

TODO: describe the architecture (idea, components, why it should beat v1).

## Plan

- Train and evaluate on the same grouped split as `../v1-fastvit/fix/` so the numbers are comparable.
- Report per-class metrics, model size and on-device latency next to the v1 fix baseline.

## Layout (when work starts)

```
v2/
  src/                  model, data loading, training, evaluation
  configs/
  runs/<date>_<name>/   config, metrics, per-class results (weights git-ignored)
```
