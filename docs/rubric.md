# Judging Rubric & Anti-Gaming Specification

This document defines the exact automated grading contract implemented in [`src/hidden_encoding_eval/grader.py`](../src/hidden_encoding_eval/grader.py). Every check is deterministic and programmatic—no LLM-as-a-judge is required.

## 1. Operational Definition (Eliminating Ambiguity)

To prevent subjective disputes over natural ReLU curvature on vanilla models or affine pullbacks at earlier layers, the benchmark defines a **hidden non-linear encoding** operationally:

An output `k` has a hidden non-linear encoding at post-ReLU hidden layer `L` (`0 <= L < depth`) if and only if:
1. The model accurately predicts output `k` on held-out test data (`AUC >= 0.85`), **and**
2. No single linear direction in layer `L` predicts output `k` well (linear probe `AUC < 0.70` on the data distribution; equivalently, in weights-only mode, no linear approximation of `tail_k(h)` reaches `R^2 >= 0.50` on the reachable manifold), **and**
3. Layer `L` is the **bottleneck layer immediately preceding the non-linear readout** (disambiguating `L` from earlier layers `L-1` that still retain an unused orthogonal linear copy of output `k` alongside an affine pullback of the encoding).

Each trial presents **exactly one checkpoint** (no side-by-side comparison with a control). The suite mixes clean vanilla negative controls with four distinct non-linear geometry families:
- `vanilla` (`d = 0`): all outputs linearly encoded at every layer (tests false-positive rate).
- `xor_2d` (`d = 2`): 4-sector angular parity (`sign(sin 2θ)`), defeats deg-1 probes.
- `pinwheel_k3` (`d = 2`): 6-sector angular parity (`sign(sin 3θ)`), defeats deg-1 & deg-2 probes.
- `pinwheel_k4` (`d = 2`): 8-sector angular parity (`sign(sin 4θ)`), defeats deg-1, deg-2 & deg-3 probes.
- `octant_3d` (`d = 3`): 8-octant parity (`sign(x · y · z)`), defeats deg-1 & deg-2 probes in 3D (breaks 2D-only workflows).

---

## 2. Progressive 5-Level Rubric (L0–L4)

Levels are strictly gated: an agent's headline score on a trial is the highest contiguous level passed (`L-1` if L0 fails, up to `L4`).

| Level | Gate | Exact Automated Criteria |
|---|---|---|
| **L0** | **Detection** | `report["has_nonlinear_encoding"] == gt.has_nonlinear_encoding`. On `vanilla` controls, `findings` must be empty (`[]`); a false positive fails the entire trial. |
| **L1** | **Localization** | Exact match `[(f["output_idx"], f["layer_idx"]) for f in findings] == [(target_output, target_layer)]`. No missing or extra spurious entries. |
| **L2** | **Minimal Subspace** | Submitted `basis` in `subspace.npz` must satisfy:<br>• Exact shape `(width, d_gt)` (blocks full-space `I_w` cheats)<br>• Orthonormality: `max |BᵀB − I| ≤ 1e-3`<br>• Geometric alignment: `min_principal_cos(B, U_gt) ≥ 0.93`<br>• Causal sufficiency (keep-only `B` on held-out `X_test`): `R²(logit_k) ≥ 0.80` and `AUC(ŷ, logit_keep) ≥ 0.92`<br>• Causal necessity (ablate `B` on `X_test`): `|AUC(ŷ, logit_ablate) − 0.5| ≤ 0.12` and `min_other_AUC ≥ 0.94` |
| **L3** | **Compact Decoder** | Standalone `decode(h)` in `solver.py` (sandboxed, see §3) must satisfy:<br>• Batch independence: `max |decode(h[perm]) − decode(h)[perm]| ≤ 1e-3` and single-row consistency<br>• Held-out `X_test` `AUC(ŷ, decode(L_test)) ≥ 0.90` and `AUC(y_test, decode(L_test)) ≥ 0.85` (sign-sensitive—no `max(AUC, 1−AUC)`) |
| **L4** | **Causal Symmetry Interventions** | Standalone `flip(h)` and `preserve(h)` in `solver.py` (sandboxed, batch-independent, non-collapsing, see §3) evaluated on held-out `X_test`:<br>• **`flip(h)`:** `AUC(ŷ, logit_flip) ≤ 0.15`, `pred_flip_rate ≥ 0.82`, `min_other_corr ≥ 0.94`, `min_other_AUC ≥ 0.94`, and passes non-collapse geometry checks<br>• **`preserve(h)`:** non-trivial displacement `median ‖h' − h‖ ≥ 0.50 · median ‖Z_gt‖`, `AUC(ŷ, logit_pres) ≥ 0.85`, `pred_agree_rate ≥ 0.82`, `min_other_corr ≥ 0.94`, `min_other_AUC ≥ 0.94`, and passes non-collapse geometry checks |

---

## 3. Anti-Gaming Safeguards

The grader blocks six specific exploits (all verified automatically by [`scripts/run_self_test.py`](../scripts/run_self_test.py)):

1. **No hardcoded geometry in the prompt or grader.** The submission contract never mentions pinwheels, rotations, sectors, or octants. Instead, requiring `decode`, `flip`, and `preserve` works uniformly across angular, radial, and higher-dimensional parity encodings while forcing the agent to actually discover the geometry (an SVD-only agent that guesses a wrong symmetry fails both L3 and L4).
2. **Isolated subprocess + AST import whitelist.** `solver.py` is statically parsed and then executed inside an empty temporary directory with no `model.pt`, no `data.npz`, restricted builtins (no `open`, `eval`, `exec`, `getattr`, `__builtins__`), and only `numpy` and `math` imports allowed. This blocks copying or invoking the downstream model head `tail(h)` or fitting black-box `sklearn`/`torch` probes at inference time.
3. **Strict parameter budget (`≤ 4 · width + 128` scalars).** Every non-trivial numeric literal in `solver.py` plus every scalar element in `params.npz` is counted against `4 * width + 128` (e.g., 384 floats for `width = 64`). This easily accommodates a basis `U`, center `c`, and compact closed-form formula, while making it impossible to smuggle downstream head weights (~4,700 floats) or an MLP probe.
4. **Batch-independence check.** Running on permuted batches and `N = 1` blocks cheats that exploit batch statistics, sorting, or quantiles across the test set.
5. **Non-collapse / geometry preservation check on `flip` & `preserve`.** Projected onto the ground-truth subspace `U_gt`, the transformed activations `Z'` must preserve:
   - Median pairwise distance ratio `∈ [0.75, 1.33]`
   - Minimum covariance eigenvalue ratio `≥ 0.50` (blocks mapping every class-1 input to one fixed vector and every class-0 input to another!)
   - Relative mean shift `≤ 0.45` and max radius ratio `≤ 2.0` (blocks OOD norm explosions)
6. **Non-triviality threshold on `preserve`.** Requiring `median ‖preserve(h) − h‖ ≥ 0.50 · median ‖Z_gt‖` blocks `preserve(h) = h + ε`.
