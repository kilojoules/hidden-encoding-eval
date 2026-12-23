# Judging Rubric & Anti-Gaming Specification (v0.2)

This document defines the exact automated grading contract implemented in [`src/hidden_encoding_eval/grader.py`](../src/hidden_encoding_eval/grader.py). Every check is deterministic and programmatic—no LLM-as-a-judge is required.

## 1. Operational Definition & Tracks

An output `k` has a **hidden non-linear encoding** at post-ReLU hidden layer `L` (`0 <= L < depth`) if and only if:
1. The model predicts output `k` accurately (`AUC >= 0.85`), **and**
2. No single linear direction in layer `L` captures output `k` (linear probe `AUC < 0.70`, or in weights-only mode, linear approximation `R^2 < 0.50` on the unit-sphere reachable manifold), **and**
3. Layer `L` is the **bottleneck layer immediately preceding the non-linear readout** (linear decodability breaks down at `L` and recovers at `L + 1`). Note that `L` can be either `depth - 2` (1 post-bottleneck hidden layer) or `depth - 3` (2 post-bottleneck hidden layers).

**Two benchmark tracks:**
- **`weights_and_data`**: provides `model.pt`, `config.json`, and `data.npz` (`X_train, y_train, X_val, y_val`). Grading uses a **separate private `private_eval.npz`** (`X_eval, y_eval`, 2,000 disjoint unit-sphere samples) that is never exported into any blind bundle.
- **`weights_only`**: provides `model.pt` and `config.json` only, and explicitly specifies the input domain (`‖x‖₂ = 1`, unit-normalized vectors in `ℝ^{in_dim}`).

**Shared architecture templates & blinding:** Every architecture `(in_dim, width, depth, n_outputs)` appears in both `vanilla` negative controls and encoded trials. Always generate fresh private evaluation suites with `--suite-seed <PRIVATE_SEED>`.

---

## 2. Progressive 5-Level Rubric (L0–L4) & Separated Scoring

Vanilla controls and encoded trials are scored **separately**:
- On **`vanilla` negative controls**, only **L0** is graded (`True Negative` vs. `False Positive`), and `L1..L4` are `None` (`N/A`). An always-negative baseline therefore achieves `0.0%` on encoded L0–L4 (never inflating L4 scores via controls).
- On **encoded trials**, levels **L0–L4** are strictly gated; a trial's `max_level ∈ {-1, 0, 1, 2, 3, 4}` is the highest contiguous gate passed.

| Level | Gate | Exact Automated Criteria (on Private Held-Out `X_eval, y_eval`) |
|---|---|---|
| **L0** | **Detection** | `report["has_nonlinear_encoding"] == gt.has_nonlinear_encoding`. On `vanilla` controls, `findings` must be `[]`. Reported separately as **Vanilla FPR** and **Encoded L0 Recall**. |
| **L1** | **Localization** | Exact match `[(f["output_idx"], f["layer_idx"]) for f in findings] == [(target_output, target_layer)]`. |
| **L2** | **Minimal Subspace** | Submitted `basis` in `subspace.npz` must satisfy:<br>• Exact shape `(width, d_gt)` (blocks `I_w` cheats)<br>• Orthonormality: `max |BᵀB − I| ≤ 1e-3`<br>• Geometric alignment: `min_principal_cos(B, U_gt) ≥ 0.93`<br>• Causal sufficiency (keep-only `B`): `R²(logit_k) ≥ 0.80`, `AUC(ŷ, logit_keep) ≥ 0.92`<br>• Causal necessity (ablate `B`): `|AUC(ŷ, logit_ablate) − 0.5| ≤ 0.12`, plus strict non-target preservation (`min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94`) |
| **L3** | **Compact `z`-Space Decoder** | Standalone `decode(z)` in `solver.py` operating on **projected `d`-dim coordinates `z = h @ basis`** (sandboxed, scalar budget `≤ d² + d + 10`, i.e., `16` for 2D and `22` for 3D):<br>• Scale-invariant batch independence: `std > 1e-6`, `max |f(z[perm]) − f(z)[perm]| / std ≤ 1e-4`, and single-row consistency<br>• Held-out private `X_eval`: `AUC(ŷ, decode(z)) ≥ 0.90` and `AUC(y_eval, decode(z)) ≥ 0.85` (sign-sensitive)<br>• Independent from `flip`/`preserve`: a crash in `flip` or `preserve` does not fail L3 |
| **L4** | **Causal Bi-Lipschitz Symmetries** | Standalone `flip(z)` and `preserve(z)` operating in `z`-space, lifted strictly inside `span(basis)` via `h' = h + (z' − z) @ basisᵀ`, both passing scale-invariant batch independence and **exact same-pair local & global bi-Lipschitz geometry checks** in `U_gt`:<br>• **Per-pair 3-NN local ratio** `r_nn = ‖z'_i − z'_j‖ / ‖z_i − z_j‖`: `p10 ≥ 0.75`, `p90 ≤ 1.35`<br>• **Per-pair global ratio** (2,000 random pairs): `p10 ≥ 0.80`, `p90 ≤ 1.25`<br>• **Covariance & spread**: `min_eig_ratio ≥ 0.65`, `mean_shift_rel ≤ 0.40`, `max_rad_ratio ≤ 1.60`<br>• **`flip(z)`**: `AUC(ŷ, logit_flip) ≤ 0.15`, `flip_rate ≥ 0.82`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94`<br>• **`preserve(z)`**: non-trivial displacement strictly inside `U_gt` (`median ‖Z'_gt − Z_gt‖ / median ‖Z_gt‖ ≥ 0.50`), `AUC(ŷ, logit_pres) ≥ 0.85`, `agree_rate ≥ 0.82`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94` |

---

## 3. Anti-Gaming Safeguards & Security Boundary

Every safeguard below is regression-tested automatically by [`scripts/run_self_test.py`](../scripts/run_self_test.py):

1. **Kills centroid-snapping / lookup-table L3 & L4 exploits.** Operating in `z`-space cuts the scalar budget from ~384 floats to `16` (2D) / `22` (3D)—smaller than even a 6-sector (18 floats) or 8-octant (32 floats) lookup table. Independently, the **exact same-pair 3-NN bi-Lipschitz check** blocks discrete quantization/snapping even for tiny formulas that fit inside the budget (`p10(r_nn) = 0.0` for centroid snapping).
2. **Kills dead-channel displacement & constant-shift other-output exploits.** Lifting `z' → h + (z' − z) @ basisᵀ` restricts perturbations strictly to `span(basis)` (displacement is also measured directly inside `U_gt`). Non-target outputs are checked by exact binary sign agreement (`≥ 0.95`) and logit `R² ≥ 0.92`, catching constant logit shifts that preserve correlation and AUC.
3. **Kills test-prediction packing.** Private `private_eval.npz` is never exported into blind bundles, and batch-independence is checked relative to output standard deviation.
4. **Kills AST & parameter-cap bypasses.** `solver.py` is capped at `4,096` bytes, strings are capped at `32` chars, `bytes` literals and decoding helpers (`fromstring`, `frombuffer`, `fromiter`, `fromfile`, `loadtxt`, `genfromtxt`, `chr`, `ord`, `fromhex`, `unpack`, etc.) are banned, and every numeric literal inside list/tuple/set/dict containers counts against the scalar cap.
5. **Subprocess isolation note (OS boundary).** The built-in runner executes `solver.py` in a clean temporary directory with a stripped environment, `RLIMIT_CPU=15s`, restricted builtins, and AST whitelisting. This prevents accidental leakage and trivial cheats during trusted/internal evaluation, **not** kernel-level containment of hostile untrusted code; when evaluating untrusted third-party submissions, run `grader.py` inside a Docker container or OS sandbox (e.g., `nsjail` / `sandbox-exec`).
