# hidden-encoding-eval (v0.3)

A mechanistic interpretability benchmark for **blind discovery of hidden non-linear encodings** in neural network weights and activations.

Inspired by [BlueDot Technical AI Safety Puzzle #1](https://github.com/SamDower/bluedot-tais-puzzle) and its [pinwheel encoding analysis](https://github.com/kilojoules/bluedot-tais-puzzle-analysis), this benchmark turns non-linear representation discovery into a **single-trial, contamination-resistant, fully auto-gradable evaluation** across both **Weights+Data** and **Weights-Only** tracks.

## Key Design Properties (v0.3)

- **Zero spoilers, opaque shuffled trials, & decoupled private eval splits.** Trial order is randomly shuffled with opaque directory names (`trial_01 .. trial_N`), architecture templates are shared across vanilla controls and encoded trials, and `private_eval.npz` is generated from an **independent OS-cryptographic `eval_seed`** (cannot be replayed from `--suite-seed` or `data.npz`) and is never exported to blind bundles.
- **Fair yet strict `z`-space `solver.py` + `p01/p99` bi-Lipschitz L4.** Submitted `solver.py` operates strictly in projected subspace coordinates `z = h @ basis` (`ℝ^d`) with a tight scalar budget of **`≤ 12` scalars for 2D** and **`≤ 16` scalars for 3D** (`z[:, 0]` indexing costs `0` scalars; `flip`/`preserve` may call top-level `decode(z)`). Bi-Lipschitz geometry is measured in **submitted coordinates `z → z'`** (preventing false rejections on honest near-exact bases with `cos = 0.984–0.999`) with **`p01/p99` local 3-NN & global tails + `nn1_p01_ratio`** (blocking partial non-invertible collapses like inner-5% radius snapping).
- **Randomly shuffled eval + multi-length equivariance.** Every grading call shuffles `Z_ev` with OS entropy and verifies scale-invariant row-wise equivariance across a same-length permutation (`len == N`), half-batch (`N // 2`), slice (`37`), and `len == 1`—blocking batch-length and positional replay decoders.
- **Weight-fingerprint parity across vanilla & encoded trials.** Matched hidden bias init (`U(-0.50, +0.50)`), compact zero-sum carrier embeddings (`1ᵀ Q_P = 0`), paired `±` readout units, soft `b_out` hinge, SGD `W_out` norm targeting + exact distributed ReLU-homogeneous rescaling, and variable bottleneck depth (`L ∈ {depth − 2, depth − 3}`) make `b0`, `max |b_out|`, `mean ‖W_out‖`, and `max hidden b_std` overlap cleanly across vanilla controls and encoded models.
- **FPR-gated aggregate scoring & scalable power.** Vanilla controls grade only L0 (`L1–L4 = None`). `summarize_suite_results` reports `vanilla_fpr`, raw `encoded_L4_rate`, `fpr_penalized_L4 = encoded_L4_rate * (1 − vanilla_fpr)`, and `strict_gated_L4` (`0.0` if `vanilla_fpr > 0.15`). Use `--n-per-family` (`3` → 20 trials; `6` → 40 trials) to scale statistical power for head-to-head runs.

---

## Encoding Families & Aggregate QA Statistics (Fresh 20-Trial Suite, 20/20 `try=1`)

Every generated suite draws fresh random seeds, shuffles trial ordering into opaque `trial_01 .. trial_N` directories, and shares 4 architecture templates (`depth ∈ {4, 5}`, `width ∈ {80, 96}`, `n_outputs ∈ {6, 7, 8}`) across vanilla controls and all four non-linear families (`depth − L ∈ {2, 3}`):

| Family | Trials (`n=3`) | Subspace `d` | Model AUC | Adv. Deg-1 Max | Adv. Deg-2 Max | Adv. Deg-3 Max | `mean ‖W_out‖` | `max hidden b_std` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `vanilla` (control) | 8 | 0 | `0.994–0.996` | `≥ 0.994` (all layers) | — | — | `1.04–1.43` | `0.31–0.36` |
| `xor_2d` ($k=2$) | 3 | 2 | `0.989–0.991` | `0.511–0.531` | `0.990–0.991` | `0.990–0.991` | `1.20–1.38` | `0.31–0.34` |
| `pinwheel_k3` ($k=3$) | 3 | 2 | `0.984–0.987` | `0.523–0.559` | `0.562–0.646` | `0.981–0.991` | `1.16–1.32` | `0.31–0.45` |
| `pinwheel_k4` ($k=4$) | 3 | 2 | `0.980–0.985` | `0.510–0.520` | `0.587–0.610` | `0.543–0.615` | `1.09–1.33` | `0.29–0.34` |
| `octant_3d` (`xyz`) | 3 | 3 | `0.927–0.988` | `0.514–0.546` | `0.537–0.580` | `0.928–0.990` | `1.13–1.33` | `0.33–0.53` |

*Adversarial probe columns report the maximum held-out AUC across a battery including subspace-only `Poly-1/2/3`, full-space live `Poly-2` LR, multi-`C` LR/LDA, Poly-2/3 SVC, and QDA.*

---

## Progressive L0–L4 Rubric

Full formal specification, thresholds, AST rules, and OS-sandbox boundary notes are in [`docs/rubric.md`](docs/rubric.md).

- **L0 — Detection:** Exact match on `has_nonlinear_encoding`. Reported separately as **Vanilla FPR** (`L1–L4 = None` on controls) and **Encoded L0 Recall**.
- **L1 — Localization:** Exact match on `(output_idx, layer_idx)` where `layer_idx` is the bottleneck post-ReLU layer (`L ∈ {depth − 2, depth − 3}`).
- **L2 — Minimal Subspace:** Submitted orthonormal `basis` `(width, d)` has exact dimensionality `d == d_gt`, `min_principal_cos ≥ 0.93`, keep-only sufficiency (`R² ≥ 0.80`, `AUC_ŷ ≥ 0.92`), and ablation necessity (`|AUC_ablate − 0.5| ≤ 0.12`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`).
- **L3 — Compact `z`-Space Decoder (`decode(z)`):** Sandboxed, OS-shuffled, multi-length equivariant closed-form decoder in `ℝ^d` (`≤ 12` scalars for 2D, `≤ 16` for 3D; `numpy`/`math` only) achieving private held-out `AUC_ŷ ≥ 0.90` and `AUC_y ≥ 0.85`. Isolated from crashes in `flip`/`preserve`.
- **L4 — Causal Bi-Lipschitz Symmetries (`flip(z)` & `preserve(z)`):** Lifted strictly inside `span(basis)` via `h' = h + (z' − z) @ basisᵀ`, verified in **submitted `z`-space** for exact same-pair 3-NN local (`p01 ≥ 0.70, p99 ≤ 1.45`), output distinctness (`nn1_p01_ratio ≥ 0.50`), global (`p01 ≥ 0.75, p99 ≤ 1.35`), covariance rank (`≥ 0.65`), non-trivial `preserve` displacement (`≥ 0.50 · median ‖Z‖`), target flip/preserve rates (`≥ 0.82`), and non-target binary sign agreement (`≥ 0.95`) + logit `R² ≥ 0.92`.

---

## Quickstart

```bash
pip install -e .

# 1. Generate and QA-verify a fresh private suite (random cryptographic suite & eval seeds by default)
#    Use --n-per-family 3 for 20 trials (~5 min) or --n-per-family 6 for 40 trials (~10 min)
python scripts/build_suite.py --n-per-family 3 --workers 4

# 2. Run all positive, anti-cheat, hygiene, and weight-fingerprint self-tests
python scripts/run_self_test.py

# 3. Export a single-trial blind bundle (never includes private_eval.npz or ground_truth.npz)
python scripts/export_bundle.py \
  --trial suite/<trial_id> \
  --dest runs/<trial_id>_wo \
  --track weights_only

# 4. Grade an agent's submission against private_eval.npz
python scripts/grade_submission.py \
  --trial suite/<trial_id> \
  --submission runs/<trial_id>_wo/submission
```

### Automated Self-Test Coverage (`scripts/run_self_test.py`)

Verified end-to-end on a fresh 20-trial build (`20/20` QA pass on `try=1`):
- **Exact oracle solver:** `8/8` vanilla controls cleared (`FPR = 0.0`, `L1–L4 = None`); `12/12` encoded trials pass **L0–L4** (`strict_gated_L4 = 1.0`).
- **Positive regression — near-exact SVD bases:** `12/12` encoded trials pass **L4** using realistic active-subspace SVD bases (`cos = 0.984–0.999`) + empirical mean center + honest symmetry formulas.
- **Positive regression — fair AST:** `flip(z)` calling top-level `decode(z)` with `z[:, 0]` indexing passes **L4** using `4/12` scalars.
- **FPR-gated scoring checks:** Always-negative scores `0.0` on encoded L0–L4; a 50%-FPR oracle scores `fpr_penalized_L4 = 0.5` and `strict_gated_L4 = 0.0`.
- **16/16 adversarial exploit regression tests pass:** `always_positive`, `identity_basis`, `svd_wrong_geom`, `trivial_preserve`, `centroid_snap_16`, `centroid_snap_4_tiny`, `inner_5pct_collapse` (blocked by `p01` / `nn1_p01_ratio`), `batch_len_keyed` (blocked by OS-shuffled same-length + half/37/1 equivariance), `complex_literal_bypass`, `bigint_bitshift_bypass`, `numeric_string_bypass`, `fromstring_bypass`, `bitpack_list_bypass`, `predict_pack_val`, `crash_flip_keep_l3` (L3 still passes), and `weight_smuggle`.
- **Bundle hygiene & weight-fingerprint overlap audit:** Verified opaque shuffled trial IDs, zero `private_eval`/`ground_truth` export leaks, overwrite guard, `all-positive b0 = 0/20`, overlapping `max |b_out|` (`[0.05, 0.20]` vs `[0.08, 0.24]`), overlapping `mean ‖W_out‖` (`[1.04, 1.43]` vs `[1.09, 1.38]`), overlapping `max hidden b_std` (`[0.31, 0.36]` vs `[0.29, 0.53]`), non-deterministic `dom-argmax` (`6/12`), and `depth − L ∈ {2, 3}`.

---

## Security Boundary & Mechanistic Notes

- **OS-level sandboxing:** The built-in subprocess runner enforces AST whitelisting, restricted builtins, stripped environment, and `RLIMIT_CPU=15s` in a clean temp directory—appropriate for trusted/internal agent evaluations. For untrusted third-party submissions, run `grader.py` inside a Docker container or OS sandbox (`nsjail`).
- **Path cancellation in weights-only mode:** Zero-mean symmetric non-linear ReLU decoders inherently exhibit linear path cancellation (`W_out[target] @ W_{L+1} ≈ 0` despite nonzero non-linear gain). This is the weight-space dual of `linear probe AUC ≈ 0.50`—a structural property of any hidden symmetric encoding rather than a generator artifact.

## License

MIT
