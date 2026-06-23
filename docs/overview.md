# Gabriel, explained for everyone

**The one-sentence idea:** Gabriel is software for drones that *senses when it is about
to get lost — and grabs a backup map before it does.*

## The problem, with no jargon

A flying drone figures out *where it is* by watching the world go by through its camera,
the way you might track your position by watching scenery from a train window. This works
well when the drone flies gently. But when it flies **aggressively** — tipping its nose
quickly, or speeding up — the camera image **blurs** and the view changes too fast. The
drone gets confused and can momentarily **lose track of where it is**. For a fast-moving
drone, even a moment of confusion is dangerous.

We call the set of "dangerous flying conditions" — particular combinations of **tilt and
speed** — the **failure envelope**. It's the zone where the normal navigation breaks.

## Gabriel's idea, in three steps

1. **Map the danger zone.** We fly the drone (in a simulator) through every combination
   of tilt and speed and write down exactly where navigation breaks. Now we have a *map of
   the danger zone* — something most systems never measure.

2. **Carry a backup.** There is a second kind of navigator (a neural network called DFNet)
   that recognizes *where it is from a single photo*, without needing smooth video. So it
   keeps working in exactly the moments the normal navigator fails.

3. **Look ahead and switch early.** This is the clever part. Gabriel watches the drone's
   own movement and, using the danger-zone map, notices *"I'm about to enter a bad
   patch."* It switches to the backup **before** anything goes wrong — instead of
   scrambling to recover *after* getting lost.

Then we prove it worked: re-fly the same routes with Gabriel switched on and show the
danger zone **shrinks** — fewer failures, smaller position errors.

## Why this is new

Most existing systems either try to make the camera-tracking tougher, or they *recover*
after getting lost. Gabriel **predicts the failure and steps around it in advance**, guided
by an actual measurement of where failures happen. The prediction-and-pre-emption is the
new idea; the map of failures is what makes the prediction trustworthy.

## Why the name "Gabriel"

Gabriel is the messenger and guardian — it **warns** of trouble coming and **shields**
against it. That is exactly what the system does: it forecasts the failure and protects the
drone's sense of place.

## What's actually in this repository

- A working Python library (`gabriel`) that runs the whole idea in a **mock simulator** on
  an ordinary computer — no special hardware needed — including the danger-zone map and the
  look-ahead controller. Try `gabriel sweep` and `gabriel study`.
- A **mathematics manual** (`docs/math/theory.tex`) that derives every algorithm in full.
- This documentation, in two layers: this plain-language tour, and a deeper
  [algorithm reference](algorithms.md) that opens up every method.

The heavy real-world pieces — the C++ SLAM system, the neural network, the photorealistic
simulators — are *interchangeable backends* that plug in through clean interfaces; building
them is documented in `scripts/` but not required to see Gabriel work.
