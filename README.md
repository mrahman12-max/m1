# Gabriel

**A self-aware UAV SLAM stack that predicts and eliminates its own *failure envelope*.**

Agile drones break visual SLAM: fast tilt and high speed cause motion blur and rapid
viewpoint change, so feature-tracking front ends like **ORB-SLAM3** lose tracking. Gabriel
**measures where** that happens (the *failure envelope*), then runs a controller that
**predicts** envelope entry from the live flight state and **pre-emptively** switches/blends
to a learned global localizer (**DFNet**) — *before* tracking is lost, instead of recovering
after.

> The messenger that warns of incoming failure, and the guardian that shields against it.

```
failure field (pitch_rate ↑ vs velocity →)     gabriel study
%%%%%%%%%%                                      ─────────────
%%%%%%%%%%      ← danger zone (SLAM fails)      ATE baseline   : 0.53 m
 %%%%%%%%%                                      ATE controller : 0.16 m
   %%%%%%%      ← Gabriel pre-empts here        ATE reduction  : 70.9%
       %%%%                                     anchored frames: 54.1%
           ← safe (pure odometry)
```

## What makes it novel

1. **Predict-then-pre-empt**, driven by a *measured* multi-axis failure envelope — not
   feature-hardening, not after-the-fact recovery.
2. **Composed so every library cancels another's weakness** (see
   [`docs/INTEGRATION_THESIS.md`](docs/INTEGRATION_THESIS.md)), fine-tunable end-to-end.
3. **Simulator- and component-agnostic**: Flightmare → Cosys-AirSim → **NVIDIA Isaac Sim** →
   real flight, and DFNet / ORB-SLAM3 are swappable backends behind clean Protocols. The
   transferable IP is the *envelope methodology* and the *controller*.

## Install & run (no special hardware)

The full study and controller run in **mock mode** with only numpy/scipy/pyyaml/pandas:

```bash
pip install -e .
gabriel info     # version + which optional backends are present
gabriel sweep    # map the failure envelope (ASCII heat map)
gabriel study    # prove the controller shrinks the envelope
pytest           # 70+ tests, including "code == math" doctests
```

Optional backends install via extras: `pip install -e ".[opt,ml,viz,eval,exp]"`. Native
stacks (ORB-SLAM3 C++, DFNet/PyTorch, Unreal/Omniverse simulators) are documented in
[`scripts/`](scripts/) and plug in through the same interfaces — they are **not** required to
see Gabriel work.

## How it works (one loop)

For every frame: extract the flight state → **predict** failure risk → **select** a mode with
hysteresis (pre-empting) → step local odometry → fold in the global anchor through a Sim(3)
alignment via an error-state EKF. See `gabriel.core.self_aware_pipeline`.

```
flight state ─▶ FailurePredictor ─▶ SwitchingPolicy ─▶ ┌ odom ┐
                  (risk)             (hysteresis)       │ refine│─▶ PoseFuser ─▶ corrected pose
ORB-SLAM3 ─▶ relative pose + lost ──────────────────────│ fuse  │     (EKF)
DFNet ─────▶ absolute pose (via Sim3) ──────────────────└ reloc ┘
```

## Documentation

- **Everyone:** [`docs/overview.md`](docs/overview.md), [`docs/glossary.md`](docs/glossary.md)
- **Every algorithm to its core:** [`docs/algorithms.md`](docs/algorithms.md)
- **Full derivations:** the LaTeX manual [`docs/math/theory.tex`](docs/math/theory.tex)
- **The study:** [`docs/FAILURE_ENVELOPE.md`](docs/FAILURE_ENVELOPE.md)
- Build the site: `pip install -e ".[docs]" && sphinx-build -b html docs docs/_build/html`

## Repository layout

```
src/gabriel/        core/ (controller) · envelope/ · fusion/ · align/ · rescue/
                    sim/ · components/ · study/ · math/ (reference, matches the manual)
docs/               two-tier docs + docs/math/ LaTeX manual
tests/              mock-mode unit tests + doctests
scripts/            documented native-backend builds (not run in mock mode)
configs/            sweep + controller configs
```

## Status

Alpha. The Python library, the failure-envelope study, the self-aware controller, the test
suite, the math manual and the docs are implemented and run here in mock mode. Native backends
and photoreal/real-flight validation are scaffolded and documented.

---

*A previous Timer demo app remains under `timer_app/` for history; it is unrelated to Gabriel
and slated for removal.*

## License

MIT — see [`LICENSE`](LICENSE).
