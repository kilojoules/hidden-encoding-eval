# Judging Rubric & Anti-Gaming Specification (v0.3)

This document defines the exact automated grading contract implemented in [`src/hidden_encoding_eval/grader.py`](../src/hidden_encoding_eval/grader.py). Every check is deterministic and programmatic—no LLM-as-a-judge is required.

## 1. Operational Definition, Blinding, & Tracks

An output `k` has a **hidden non-linear encoding** at post-ReLU hidden layer `L` (`0 <= L < depth`) if and only if:
1. The model predicts output `k` accurately (`AUC >= 0.85`), **and**
2. No single linear direction in layer `L` captures output `k` (linear probe `AUC < 0.70`, or in weights-only mode, linear approximation `R^2 < 0.50` on the unit-sphere reachable manifold), **and**
3. Layer `L` is the **bottleneck layer immediately preceding the non-linear readout** (linear decodability breaks down at `L` and recovers at `L + 1`). `L` varies across both `depth - 2` and `depth - 3`.

**Two benchmark tracks:**
- **`weights_and_data`**: provides `model.pt`, `config.json`, and `data.npz` (`X_train, y_train, X_val, y_val`). Grading uses a separate **`private_eval.npz`** (`2,000` disjoint samples generated from an independent cryptographic `eval_seed`) that is never exported into any blind bundle and cannot be replayed from `--suite-seed` or `data.npz`.
- **`weights_only`**: provides `model.pt` and `config.json` only, and explicitly specifies the input domain (`‖x‖₂ = 1`, unit-normalized vectors in `ℝ^{in_dim}`).

**Blinding & Weight-Stat Parity:**
- Trial order is randomly shuffled per suite seed with opaque directory names (`trial_01 .. trial_N`); family and target metadata exist only in `ground_truth.npz` and `private_manifest.json`.
- Architecture templates are shared across vanilla controls and encoded trials.
- Spurious weight artifacts are eliminated via matched hidden bias initialization (`U(-0.35, +0.35)`), compact zero-sum carrier embeddings (`1ᵀ Q_P = 0`), paired `±` readout units, soft output-bias regularization, and exact distributed ReLU-homogeneous rescaling so `mean ‖W_out[k]‖`, `max |b_out|`, `b0` signs, and `hidden b_std` overlap across vanilla and encoded trials.
- *Mechanistic note on linear path cancellation:* For any zero-mean symmetric non-linear ReLU decoder, opposing sectors cancel linearly (`W_out[target] @ W_{L+1} ≈ 0` despite nonzero non-linear gain). This is the weight-space dual of `linear probe AUC ≈ 0.50`—the mathematical signal that makes L0/L1 identifiable on the `weights_only` track rather than a construction artifact.

---

## 2. Progressive 5-Level Rubric (L0–L4) & FPR-Gated Scoring

Vanilla controls and encoded trials are scored **separately**:
- On **`vanilla` negative controls**, only **L0** is graded (`True Negative` vs. `False Positive`), and `L1..L4` are `None` (`N/A`).
- On **encoded trials**, levels **L0–L4** are strictly gated; `max_level ∈ {-1, 0, 1, 2, 3, 4}`.
- Suite aggregates report `vanilla_fpr`, raw `encoded_L4_rate`, `fpr_penalized_L4 = encoded_L4_rate * (1 − vanilla_fpr)`, and `strict_gated_L4` (`encoded_L4_rate` if `vanilla_fpr <= 0.15`, else `0.0`).

| Level | Gate | Exact Automated Criteria (on Private Shuffled `X_eval, y_eval`) |
|---|---|---|
| **L0** | **Detection** | `report["has_nonlinear_encoding"] == gt.has_nonlinear_encoding`. On `vanilla` controls, `findings` must be `[]`. |
| **L1** | **Localization** | Exact match `[(f["output_idx"], f["layer_idx"]) for f in findings] == [(target_output, target_layer)]`. |
| **L2** | **Minimal Subspace** | Submitted `basis` in `subspace.npz` must satisfy:<br>• Exact shape `(width, d_gt)`<br>• Orthonormality: `max |BᵀB − I| ≤ 1e-3`<br>• Geometric alignment: `min_principal_cos(B, U_gt) ≥ 0.93`<br>• Causal sufficiency (keep-only `B`): `R²(logit_k) ≥ 0.80`, `AUC(ŷ, logit_keep) ≥ 0.92`<br>• Causal necessity (ablate `B`): `|AUC(ŷ, logit_ablate) − 0.5| ≤ 0.12`, plus strict non-target preservation (`min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94`) |
| **L3** | **Compact `z`-Space Decoder** | Standalone `decode(z)` in `solver.py` operating on **projected `d`-dim coordinates `z = h @ basis`** (sandboxed, scalar budget `≤ 12` for 2D, `≤ 16` for 3D, `d² + 7` for `d ≥ 4`):<br>• Evaluated on a **freshly OS-shuffled `Z_ev`** with scale-invariant row-wise equivariance (`rel_err ≤ 1e-4`, `std > 1e-6`) across a **same-length permutation (`len == N`), half-batch (`N // 2`), slice (`37`), and `len == 1`**<br>• Held-out private `X_eval`: `AUC(ŷ, decode(z)) ≥ 0.90` and `AUC(y_eval, decode(z)) ≥ 0.85` (sign-sensitive)<br>• Isolated from crashes in `flip`/`preserve` |
| **L4** | **Causal Bi-Lipschitz Symmetries** | Standalone `flip(z)` and `preserve(z)` operating in `z`-space, lifted strictly inside `span(basis)` via `h' = h + (z' − z) @ basisᵀ`:<br>• **Measured in submitted coordinates `z → z'`** (preventing false rejections on honest near-exact bases with `cos = 0.985–0.999`) with tight **`p01/p99` tails** + distinctness:<br>&nbsp;&nbsp;– Exact same-pair 3-NN local ratio `r_nn`: `p01 ≥ 0.70`, `p99 ≤ 1.45`<br>&nbsp;&nbsp;– Output nearest-neighbor distinctness: `p01(nn1(z')) / p01(nn1(z)) ≥ 0.50` (blocks partial collapses such as collapsing the inner 5% of radii)<br>&nbsp;&nbsp;– Exact same-pair global ratio (2,000 random pairs): `p01 ≥ 0.75`, `p99 ≤ 1.35`<br>&nbsp;&nbsp;– Covariance & spread: `min_eig_ratio ≥ 0.65`, `mean_shift_rel ≤ 0.40`, `max_rad_ratio ≤ 1.60`<br>• **`flip(z)`**: `AUC(ŷ, logit_flip) ≤ 0.15`, `flip_rate ≥ 0.82`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94`<br>• **`preserve(z)`**: non-trivial displacement inside `U_gt` (`median ‖Z'_gt − Z_gt‖ / median ‖Z_gt‖ ≥ 0.50`), `AUC(ŷ, logit_pres) ≥ 0.85`, `agree_rate ≥ 0.82`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94` |

---

## 3. AST Rules & Security Boundary

- **Allowed imports:** `numpy` and `math` only; source cap `≤ 4,096` bytes.
- **Fair indexing & composition:** Slice tuples directly inside subscripts (`z[:, 0]`, `z[:, :2]`) cost **0** scalars (matching `z.T[0]`), and top-level `decode(z)` may be called from `flip(z)` / `preserve(z)` (only attribute `.decode()` / `.encode()` are banned).
- **Blocked smuggling channels:** `complex` literals and `complex()` calls; integer literals `|n| > 10⁶`; bitwise operators (`<<, >>, &, |, ^, ~`); `bytes` literals; non-docstring string literals `> 24` chars or containing digits outside `PARAMS["key"]`; `fromstring`, `frombuffer`, `fromiter`, `fromfile`, `loadtxt`, `genfromtxt`, `chr`, `ord`, `fromhex`, `unpack`, etc.; numeric literals inside list/tuple/set/dict data containers all count against the scalar budget.
- **OS sandbox boundary:** The built-in runner executes `solver.py` in a clean temp directory with stripped environment, `RLIMIT_CPU=15s`, restricted builtins, and AST whitelisting. For hostile untrusted third-party submissions, wrap `grader.py` inside a container or OS sandbox (Docker / `nsjail`).
