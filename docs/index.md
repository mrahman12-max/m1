# Gabriel documentation

**Gabriel** is a self-aware UAV SLAM stack that predicts and eliminates its own *failure
envelope*: it forecasts when visual tracking is about to break and pre-emptively switches to a
learned global localizer **before** the drone gets lost.

```{toctree}
:maxdepth: 2
:caption: Start here

overview
glossary
```

```{toctree}
:maxdepth: 2
:caption: Going deeper

algorithms
FAILURE_ENVELOPE
INTEGRATION_THESIS
```

```{toctree}
:maxdepth: 2
:caption: Reference

api
```

## Two tiers, by design

- **Tier 1 (everyone):** the [overview](overview.md) and [glossary](glossary.md) explain the
  idea with no jargon.
- **Tier 2 (every algorithm to its core):** the [algorithm reference](algorithms.md) opens up
  each method, and the LaTeX manual (`docs/math/theory.tex`) derives all of it from first
  principles.

## Quick start

```bash
pip install -e .          # core deps only: runs the full study in mock mode
gabriel info              # show version + which optional backends are present
gabriel sweep             # map the failure envelope (ASCII heat map)
gabriel study             # prove the controller shrinks the envelope
pytest                    # 70+ tests incl. "code == math" doctests
```
