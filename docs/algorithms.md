# Algorithm reference (every method to its core)

Each section gives the **intuition**, then the **mathematics** (full derivations live in the
LaTeX manual `docs/math/theory.tex`), then the **code** and **test** that realize it. The
chapter numbers match the manual.

---

## 1. Lie groups — the language of poses
**Intuition.** A drone's pose is a rotation + a position. Rotations don't add like numbers,
so we use the smooth manifolds SO(3)/SE(3) and move on them with `exp`/`log` maps.
**Math.** Rodrigues' formula (manual Eq. 2.2), the SE(3) exponential (Eq. 2.6), the adjoint
(Eq. 2.8). **Code.** `gabriel.math.lie`. **Test.** `tests/test_lie.py` (round-trips, adjoint
identity).

## 2. Camera projection
**Intuition.** How a 3-D point lands on a pixel, and how that pixel moves when the point
moves — needed to refine pose from images. **Math.** Pinhole projection + its 2×3 Jacobian
(manual Eqs. 4.1–4.2). **Code.** `gabriel.math.camera`.

## 3. Sim(3) alignment (Umeyama)
**Intuition.** ORB-SLAM3's map has an arbitrary scale and orientation; DFNet's is metric and
global. We need the single rotation+scale+shift that lines them up. **Math.** Closed-form
solution from the SVD of the cross-covariance, with a reflection guard (manual Eqs. 7.1–7.2).
**Code.** `gabriel.align.sim3`, `gabriel.math.umeyama`. **Test.** `tests/test_sim3.py`
recovers a planted transform exactly.

## 4. Feature-metric refinement (rescue mode 2)
**Intuition.** DFNet's *dense features* sharpen a rough pose by sliding it until the live
feature image matches a reference — no keypoints needed. **Math.** Residual `r(ξ)` and its
chain-rule Jacobian `∇F · ∂π/∂X · ∂(TX)/∂ξ`, solved by Gauss–Newton on SE(3) (manual
Eqs. 8.1–8.2). **Code.** `gabriel.rescue.featuremetric_refine`.

## 5. Error-state EKF fusion (rescue mode 3)
**Intuition.** Blend fast-but-drifting odometry with slow-but-drift-free anchors so the
estimate never wanders far. **Math.** Predict `T←TΔ, P←P+Q`; update with the right-invariant
innovation `ν=log(T⁻¹T_meas)`, gain `K=P(P+R)⁻¹` (manual Eqs. 9.1–9.2). **Code.**
`gabriel.fusion.ekf`. **Test.** `tests/test_fusion.py` — anchors pull drift back to truth.

## 6. The failure envelope
**Intuition.** Measure *where* (in tilt/speed space) the SLAM front end fails, as a
probability map. **Math.** Failure field `p_fail(s)` by binning, envelope = superlevel set
`{s : p_fail(s) ≥ τ}`, envelope **volume** as the objective to shrink (manual Ch. 12).
**Code.** `gabriel.envelope`. **Test.** `tests/test_envelope.py` recovers an injected region.

## 7. The failure predictor (rescue mode 1 trigger)
**Intuition.** Turn the static danger-zone map into a live forecast: "given how I'm moving
now, how likely am I to fail?" **Math.** Logistic regression by minimizing cross-entropy, or
a calibrated lookup straight off the envelope; temporal GRU/TCN for the *approach* to failure
(manual Ch. 13). **Code.** `gabriel.core.predictor`. **Test.** `tests/test_predictor_policy.py`.

## 8. The switching/blending policy
**Intuition.** Decide what to do with the forecast without flip-flopping every frame.
**Math.** A hysteresis automaton (`τ_on > τ_off`, dwell time) plus a risk-scaled
inverse-variance blend weight (manual Eqs. 14.1–14.2). The trigger uses *predicted* risk, so
the switch happens **before** failure. **Code.** `gabriel.core.policy`.

## 9. The self-aware pipeline (the headline)
**Intuition.** Per frame: read flight state → predict risk → choose a mode → step odometry →
fold in the anchor when engaged. **Code.** `gabriel.core.self_aware_pipeline`. **Test.**
`tests/test_pipeline_mock.py` shows the controller cuts trajectory error and shrinks the
envelope versus odometry-only.

## 10. End-to-end training (stretch)
**Intuition.** Instead of hand-tuning thresholds, *learn* them by backpropagating trajectory
error through a differentiable fusion. **Math.** Implicit-function-theorem gradient of an
`argmin` (manual Ch. 15), via PyPose/Theseus. GTSAM gives the accurate forward solve.

---

See also: the [non-technical overview](overview.md), the
[integration thesis](INTEGRATION_THESIS.md), and the
[failure-envelope study notes](FAILURE_ENVELOPE.md).
