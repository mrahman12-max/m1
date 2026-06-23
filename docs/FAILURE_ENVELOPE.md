# The failure-envelope study

This page describes the experimental half of Gabriel: how we *measure* where SLAM fails and
how we *prove* the controller shrinks that region.

## Axes (reconfigurable — "all possible envelopes")

The envelope is defined over a chosen set of **flight-state axes**, all in SI /
appearance-invariant units so envelopes transfer across simulators and toward real flight:

| Axis | Symbol | Unit | Why it matters |
|---|---|---|---|
| Linear speed | `velocity` | m/s | Fast motion → large optical flow, receding texture |
| Pitch angle | `pitch` | rad | Nose-down high-speed flight sees fast ground |
| Pitch rate | `pitch_rate` | rad/s | Rapid tilt → motion blur, viewpoint jump |
| Roll/Yaw rate | `roll_rate`,`yaw_rate` | rad/s | Aggressive maneuver blur |
| Blur proxy | `blur` | 0–1 | Appearance-invariant motion-blur estimate |
| Optical flow | `optical_flow` | px/frame | Direct image-motion magnitude |

The default 2-D study uses `(pitch_rate, velocity)`; any subset/superset is a config change
(`SweepSpec.axes`).

## Pipeline

1. **Sweep** (`gabriel.study.run_sweep`): the simulator flies every cell of the axis grid;
   the local odometry's *tracking-lost* flag labels each sample.
2. **Characterize** (`gabriel.envelope.characterize`): bin samples → failure field
   `p_fail(s)` → threshold → envelope and its **volume**.
3. **Train** the predictor on the labelled samples (`gabriel.core.predictor`).
4. **Re-fly with the controller** (`gabriel.study.run_with_controller`): run the full
   self-aware pipeline on identical flights.
5. **Report shrinkage** (`gabriel.study.report`): compare envelope volume and (unaligned)
   ATE, controller-on vs odometry-only, plus per-component ablations.

## Reading the metrics

- **Tracking-loss rate** and **envelope volume** are the primary failure measures.
- **ATE** is reported *unaligned* in the shrinkage comparison: a Sim(3)-aligned ATE can mask
  the very drift the anchors correct (manual §16.2).
- **Envelope-volume reduction** `1 − V_ctrl / V_base` is the headline number.

## Try it

```bash
gabriel sweep    # prints the envelope + an ASCII heat map
gabriel study    # prints the shrinkage report (ATE baseline vs controller)
```

In the bundled mock simulator the controller currently reduces unaligned ATE by ~70% and
anchors on roughly half the frames (those flagged risky), leaving calm flight on pure
odometry. On real backends these numbers depend on the scene and the DFNet checkpoint; the
methodology and code are identical.

## Sim-to-real and transfer

Because the envelope is in physical units and the predictor keys on *motion* not *appearance*,
an envelope learned in Flightmare is comparable to one from Isaac Sim or a real drone.
Domain randomization (Isaac Sim Replicator, AirSim) is the lever that narrows the sim-to-real
gap; real-flight validation on public benchmarks (UZH-FPV, EuRoC) is the documented next step.
