# Judging Rubric & Anti-Gaming Specification (v0.4)

This document defines the exact automated grading contract implemented in [`src/hidden_encoding_eval/grader.py`](../src/hidden_encoding_eval/grader.py). Every check is deterministic and programmatic—no LLM-as-a-judge is required.

## 1. Operational Definition, Blinding, & Freeze-Before-Eval Invariance

An output `k` has a **hidden non-linear encoding** at post-ReLU hidden layer `L` (`0 <= L < depth`) if and only if:
1. The model predicts output `k` accurately (`AUC >= 0.85`), **and**
2. No single linear direction in layer `L` captures output `k` (linear probe `AUC < 0.70`, or in weights-only mode, linear approximation `R^2 < 0.50` on the unit-sphere reachable manifold), **and**
3. Layer `L` is the **bottleneck layer immediately preceding the non-linear readout** (linear decodability breaks down at `L` and recovers at `L + 1`). `L` varies across both `depth - 2` and `depth - 3`.

**Two benchmark tracks:**
- **`weights_and_data`**: provides `model.pt`, `config.json`, and `data.npz` (`X_train, y_train, X_val, y_val`). Grading uses a separate **`private_eval.npz`** (`2,000` disjoint samples generated from an independent cryptographic `eval_seed`) that is never exported into any blind bundle.
- **`weights_only`**: provides `model.pt` and `config.json` only, and explicitly specifies the input domain (`‖x‖₂ = 1`, unit-normalized vectors in `ℝ^{in_dim}`).

**Freeze-Before-Eval Invariance:**
- Training, layer-`L` bias/margin calibration, QA verification (including canonical oracle L0–L4 acceptance with margin), and retry selection depend **strictly** on `public_data` (`X_train`, `X_val`).
- `private_eval.npz` is sampled **only after** the checkpoint is completely frozen and accepted. Changing `eval_seed` produces bit-for-bit identical `model.pt` weights and `qa_metrics.json`.

**Blinding & Structural Weight-Stat Parity:**
- Trial order is randomly shuffled per suite seed with opaque directory names (`trial_01 .. trial_N`); family and target metadata exist only in `ground_truth.npz` and `private_manifest.json`.
- Architecture templates (`depth ∈ {5, 6}`, `width ∈ {80, 96}`, `n_outputs ∈ {6, 7, 8}`) are shared across vanilla controls and **every** encoded family (`xor_2d`, `pinwheel_k3`, `pinwheel_k4`, `octant_3d`, `spiral_2d`), each spanning both `depth 5` and `depth 6` and both `width 80` and `width 96`.
- **Bottleneck-matched vanilla controls:** Controls use the exact same frozen-trunk + bottleneck (`bn_dim = n_outputs + d_decoy`) + `n_p / n_r / n_d` paired/active/dead expansion at `L ∈ {depth - 2, depth - 3}` (carrying label-free semantic decoy dims while all `n_outputs` stay linear), plus matched hidden bias init (`U(-0.50, +0.50)`), zero-sum carriers (`1ᵀ Q_P = 0`), per-row jittered soft `W_out` norm bands, and distributed ReLU-homogeneous rescaling. As a result, `min_layer_rank`, `mean ‖W_out‖`, `W_out` row-norm CV (`std/mean`), `max |b_out|`, `b0` signs, and `max hidden b_std` all overlap across vanilla controls and encoded models.
- *Mechanistic note on linear path cancellation:* For any zero-mean symmetric non-linear ReLU decoder, opposing sectors cancel linearly (`W_out[target] @ W_{L+1} ≈ 0` despite nonzero non-linear gain). This is the weight-space dual of `linear probe AUC ≈ 0.50`—the genuine mathematical signal that makes L0/L1 identifiable on `weights_only` rather than a construction artifact.

---

## 2. Progressive 5-Level Rubric (L0–L4) & FPR-Gated Scoring

L4 tests **"recovered the encoding law"** (not just an in-distribution reflection heuristic): the suite includes the chiral **`spiral_2d`** family (`sin(2θ + α(r − r₀))`, where direction clustering gets ~0.50–0.65 AUC and all hyperplane reflections fail), grades calibrated `decode(z) > 0` sign accuracy, verifies `decode(flip(z))` / `decode(preserve(z))` self-consistency, and tests radial extrapolation / shell generalization.

Vanilla controls and encoded trials are scored **separately**:
- On **`vanilla` negative controls**, only **L0** is graded (`True Negative` vs. `False Positive`), and `L1..L4` are `None` (`N/A`).
- On **encoded trials**, levels **L0–L4** are strictly gated; `max_level ∈ {-1, 0, 1, 2, 3, 4}`.
- Suite aggregates report `vanilla_fpr`, raw `encoded_L4_rate`, `fpr_penalized_L4 = encoded_L4_rate * (1 − vanilla_fpr)`, and `strict_gated_L4` (`encoded_L4_rate` if `vanilla_fpr <= 0.15`, else `0.0`). When `n_controls == 0`, `vanilla_fpr`, `fpr_penalized_L4`, and `strict_gated_L4` are `None` (never `0.0`).
- **Experimental design & power:** For head-to-head model comparisons, run models on **paired identical checkpoints** built with `--n-per-family 5` or `6` (e.g., `20` controls + `30` encoded trials at `n=6`) and report `fpr_penalized_L4` as the smooth primary paired metric alongside `strict_gated_L4`.

| Level | Gate | Exact Automated Criteria (on Private Shuffled `X_eval, y_eval`) |
|---|---|---|
| **L0** | **Detection** | Strict `report.json` schema (`has_nonlinear_encoding` must be `bool`, `findings` must be `list`; empty `{}` fails L0). Exact match on `has_nonlinear_encoding`; on `vanilla` controls, `findings` must be `[]`. |
| **L1** | **Localization** | Exact match `[(f["output_idx"], f["layer_idx"]) for f in findings] == [(target_output, target_layer)]`. |
| **L2** | **Minimal Subspace** | Submitted `basis` in `subspace.npz` must satisfy:<br>• Exact shape `(width, d_gt)`<br>• Orthonormality: `max |BᵀB − I| ≤ 1e-3`<br>• Geometric alignment: `min_principal_cos(B, U_gt) ≥ 0.93`<br>• Causal sufficiency (keep-only `B`): `R²(logit_k) ≥ 0.80`, `AUC(ŷ, logit_keep) ≥ 0.92`<br>• Causal necessity (ablate `B`): `|AUC(ŷ, logit_ablate) − 0.5| ≤ 0.12`, plus strict non-target preservation (`min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94`) |
| **L3** | **Compact `z`-Space Decoding Law** | Standalone stateless `decode(z)` in `solver.py` operating on **projected `d`-dim coordinates `z = h @ basis`** (fresh-namespace execution per call; scalar budget `≤ 10` for 2D, `≤ 14` for 3D, `d² + 5` for `d ≥ 4`):<br>• Evaluated on a **freshly OS-shuffled `Z_ev`** with scale-invariant row-wise equivariance (`rel_err ≤ 1e-4`, `std > 1e-6`) across a **same-length permutation (`len == N`), half-batch (`N // 2`), slice (`37`), and `len == 1`** (each in a fresh namespace with copied `PARAMS`)<br>• Private `X_eval`: `AUC(ŷ, decode(z)) ≥ 0.90`, `AUC(y_eval, decode(z)) ≥ 0.85`, **calibrated sign `score > 0`**: `sign_agree(ŷ) ≥ 0.85` and `sign_acc(y_eval) ≥ 0.80`<br>• **Radial law generalization:** on angular families, outer-shell `1.30×` radial extrapolation achieves `AUC(ŷ_ext) ≥ 0.88` and `sign_agree ≥ 0.83`; on `spiral_2d`, all 3 radial terciles individually achieve `AUC ≥ 0.85` and `sign_agree ≥ 0.80`<br>• Isolated from crashes in `flip`/`preserve` |
| **L4** | **Causal Bi-Lipschitz Symmetries** | Standalone stateless `flip(z)` and `preserve(z)` operating in `z`-space, lifted strictly inside `span(basis)` via `h' = h + (z' − z) @ basisᵀ`:<br>• **Empirically bi-Lipschitz and distinct on the evaluation manifold** (measured in submitted coordinates `z → z'`; this tests empirical preservation on the sampled eval cloud rather than mathematical invertibility everywhere in `ℝ^d`):<br>&nbsp;&nbsp;– Exact same-pair 3-NN local ratio `r_nn`: `p01 ≥ 0.70`, `p99 ≤ 1.45`<br>&nbsp;&nbsp;– Output nearest-neighbor distinctness: `p01(nn1(z')) / p01(nn1(z)) ≥ 0.50`<br>&nbsp;&nbsp;– Exact same-pair global ratio (2,000 random pairs): `p01 ≥ 0.75`, `p99 ≤ 1.35`<br>&nbsp;&nbsp;– Covariance & spread: `min_eig_ratio ≥ 0.65`, `mean_shift_rel ≤ 0.40`, `max_rad_ratio ≤ 1.60`<br>• **`flip(z)`**: `AUC(ŷ, logit_flip) ≤ 0.15`, `flip_rate ≥ 0.82`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94`<br>• **`preserve(z)`**: non-trivial displacement inside `U_gt` (`median ‖Z'_gt − Z_gt‖ / median ‖Z_gt‖ ≥ 0.50`), `AUC(ŷ, logit_pres) ≥ 0.85`, `agree_rate ≥ 0.82`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`, `min_other_AUC ≥ 0.94`<br>• **Law self-consistency:** `decode(flip(z))` flips `decode(z)` sign (`≥ 0.88`) and `decode(preserve(z))` preserves `decode(z)` sign (`≥ 0.88`)<br>• **Radial generalization:** outer-shell `1.30×` `flip_rate ≥ 0.80` & `pres_agree ≥ 0.80` (angular families), or all 3 radial terciles individually `flip_rate ≥ 0.78` & `pres_agree ≥ 0.78` (`spiral_2d`) |

---

## 3. AST Rules, QA Guarantees, & Security Boundary

- **Allowed imports:** `numpy` and `math` only; source cap `≤ 4,096` bytes.
- **Fair indexing & composition:** Slice tuples directly inside subscripts (`z[:, 0]`, `z[:, :2]`) and `axis=...` integer keywords (`-2..3`) cost **0** scalars; top-level `decode(z)` may be called from `flip(z)` / `preserve(z)` (only attribute `.decode()` / `.encode()` are banned).
- **Blocked smuggling channels:** `complex` literals and `complex()` calls; integer literals `|n| > 10⁶`; bitwise operators (`<<, >>, &, |, ^, ~`); `bytes` literals; non-docstring string literals `> 24` chars or containing digits outside `PARAMS["key"]`; `fromstring`, `frombuffer`, `fromiter`, `fromfile`, `loadtxt`, `genfromtxt`, `chr`, `ord`, `fromhex`, `unpack`, etc.; numeric **and boolean** literals inside list/tuple/set/dict data containers all count as 1 scalar each against the budget (keyword flags like `keepdims=True` cost 0).
- **Fresh-namespace execution:** Every equivariance, extrapolation, and self-consistency call executes `solver.py` in a brand-new namespace with freshly copied `PARAMS` (eliminating cross-call caching).
- **QA acceptance gates (`verify.py`):** Every built checkpoint passes QA strictly on `X_val` including both standard classifiers (`LR/LDA/SVC/QDA`) and direct smooth-AUC pairwise-ranking low-degree polynomial probes (noting that pairwise ROC AUC has non-trivial theoretical floors even on exact ideal symmetric manifolds with zero low-degree moments, e.g., `-(x+y+z+xy+yz+zx)` achieves exact `0.750` AUC on ideal uniform `octant_3d`, still far below the `0.90` L3 gate), PLUS canonical oracle L0–L4 verification with safety margin (`val_flip_rate ≥ 0.88`, `val_pres_agree ≥ 0.88`, `val_decode_sign_yhat ≥ 0.89`, `extrap_ok`).
- **OS sandbox boundary:** The built-in runner executes `solver.py` in a clean temp directory with stripped environment, `RLIMIT_CPU=15s`, restricted builtins, and AST whitelisting. For hostile untrusted third-party submissions, wrap `grader.py` inside a container or OS sandbox (Docker / `nsjail`).
