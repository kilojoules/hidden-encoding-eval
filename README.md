# hidden-encoding-eval (v0.4)

A mechanistic interpretability benchmark for **blind discovery of hidden non-linear encoding laws** in neural network weights and activations.

Inspired by [BlueDot Technical AI Safety Puzzle #1](https://github.com/SamDower/bluedot-tais-puzzle) and its [pinwheel encoding analysis](https://github.com/kilojoules/bluedot-tais-puzzle-analysis), this benchmark turns non-linear representation discovery into a **single-trial, contamination-resistant, fully auto-gradable evaluation** across both **Weights+Data** and **Weights-Only** tracks.

## Key Design Properties (v0.4)

- **Bottleneck-matched vanilla controls & structural weight parity.** Vanilla controls are built with the **exact same frozen-trunk + bottleneck (`bn_dim = n_outputs + d_decoy`) + `n_p / n_r / n_d` paired/active/dead expansion** at `L ∈ {depth − 2, depth − 3}` (carrying label-free semantic decoy dims while all `n_outputs` stay linear), plus matched `U(-0.50, +0.50)` hidden bias init, zero-sum carriers (`1ᵀ Q_P = 0`), per-row jittered soft `W_out` norm bands, and distributed ReLU-homogeneous rescaling. As a result, `min_layer_rank`, `mean ‖W_out‖`, `W_out` row-norm CV, `max |b_out|`, `b0` signs, and `max hidden b_std` all overlap cleanly across vanilla controls and encoded models.
- **Freeze-before-eval invariance.** Training, layer-`L` bias calibration, QA verification (including canonical oracle L0–L4 acceptance with safety margin), and retries run strictly on `public_data` (`X_train`, `X_val`). `private_eval.npz` is sampled from an independent cryptographic `eval_seed` **only after** the checkpoint is frozen—changing `eval_seed` produces bit-for-bit identical `model.pt` weights and `qa_metrics.json`.
- **"Recovered the law" L4 + chiral `spiral_2d` family.** Adds the chiral 2-arm Archimedean spiral **`spiral_2d`** (`sin(2θ + α(r − r₀))`, where direction clustering fails and every hyperplane reflection fails, while exact 90°/180° rotations achieve `> 0.95` flip/preserve). Grades calibrated `decode(z) > 0` sign accuracy (`≥ 0.85` vs `ŷ`, `≥ 0.80` vs `y`), `decode(flip(z))` / `decode(preserve(z))` self-consistency, outer-shell `1.30×` radial extrapolation (angular families), and 3-shell radial tercile generalization (`spiral_2d`), dropping a family-agnostic direction-KMeans + 384-reflection baseline from `100%` (v0.3) to `20%` (`0%` on `spiral_2d`, `pinwheel_k4`, `octant_3d`, and `xor_2d`).
- **Fresh-namespace stateless solver execution & hardened AST.** Each equivariance, extrapolation, and self-consistency batch call executes `solver.py` in a brand-new namespace with copied `PARAMS` (blocking cross-call state caching). Scalar caps are **`≤ 10` (2D) / `≤ 14` (3D)**; slice tuples (`z[:, 0]`) and `axis=...` keywords cost `0` scalars, `flip`/`preserve` may call top-level `decode(z)`, and boolean/numeric literals inside containers count as `1` scalar each.
- **Strict schema, FPR-gated scoring, & paired head-to-head power.** Empty `{}` reports fail L0; zero-control summaries return `None` for `vanilla_fpr`, `fpr_penalized_L4`, and `strict_gated_L4` (never `0.0`). Default `--n-per-family 3` builds **25 trials** (`10` vanilla + `15` encoded); for head-to-head model comparisons, run paired identical checkpoints built with `--n-per-family 5` or `6` (`20` controls + `30` encoded trials at `n=6`) and report `fpr_penalized_L4` alongside `strict_gated_L4`.

---

## Encoding Families & Aggregate QA Statistics (Fresh 25-Trial Suite, 25/25 QA Pass)

Every generated suite draws fresh random seeds, shuffles trial ordering into opaque `trial_01 .. trial_N` directories, and shares 4 architecture templates (`depth ∈ {5, 6}`, `width ∈ {80, 96}`, `n_outputs ∈ {6, 7, 8}`) across vanilla controls and all five encoded families (every family spans both `depth 5` and `depth 6`):

| Family | Trials (`n=3`) | `d` | Model AUC | Deg-1 Std (`Rank`) | Deg-2 Std (`Rank`) | Deg-3 Std (`Rank`) | Min Rank | `mean ‖W_out‖` | `W_out` CV | `max b_std` |
|---|---:|---:|---|---|---|---|---:|---:|---:|---:|
| `vanilla` | 10 | 0 | `0.994–0.997` | `≥ 0.994` (all layers) | — | — | `20–24` | `1.12–1.38` | `0.057–0.104` | `0.30–0.35` |
| `xor_2d` ($k=2$) | 3 | 2 | `0.978–0.992` | `0.510–0.516` (`0.505–0.550`) | `0.983–0.993` (`0.977–0.993`) | `0.983–0.993` (`0.980–0.993`) | `20–24` | `1.17–1.29` | `0.081–0.114` | `0.34–0.37` |
| `pinwheel_k3` ($k=3$) | 3 | 2 | `0.983–0.989` | `0.515–0.551` (`0.502–0.550`) | `0.566–0.570` (`0.692–0.723`) | `0.986–0.990` (`0.985–0.989`) | `20–22` | `1.13–1.20` | `0.076–0.116` | `0.30–0.40` |
| `pinwheel_k4` ($k=4$) | 3 | 2 | `0.978–0.988` | `0.520–0.541` (`0.513–0.549`) | `0.563–0.585` (`0.607–0.639`) | `0.554–0.606` (`0.748–0.806`) | `20–24` | `1.16–1.30` | `0.092–0.098` | `0.30–0.36` |
| `octant_3d` (`xyz`) | 3 | 3 | `0.981–0.985` | `0.526–0.578` (`0.567–0.589`) | `0.539–0.611` (`0.743–0.748`) | `0.984–0.988` (`0.980–0.985`) | `21–25` | `1.24–1.39` | `0.067–0.082` | `0.31–0.32` |
| `spiral_2d` (chiral) | 3 | 2 | `0.969–0.981` | `0.515–0.524` (`0.507–0.521`) | `0.631–0.672` (`0.561–0.719`) | `0.607–0.676` (`0.735–0.812`) | `20–22` | `1.14–1.35` | `0.074–0.105` | `0.29–0.32` |

*Probe columns report both standard classifiers (`Std`: subspace `Poly-1/2/3`, full-space live `Poly-2` LR, multi-`C` LR/LDA, Poly-2/3 SVC, QDA) and direct smooth-AUC pairwise-ranking polynomial probes (`Rank`) evaluated strictly on `X_val`. Pairwise ROC AUC has non-trivial theoretical floors even on exact ideal symmetric manifolds with zero low-degree moments (e.g., `-(x+y+z+xy+yz+zx)` achieves exact `0.750` AUC on ideal uniform `octant_3d`, and degree-3 ranking hits `~0.75–0.80` on ideal `pinwheel_k4`); all remain well below the `0.90` L3 threshold.*

---

## Progressive L0–L4 Rubric

Full formal specification, thresholds, AST rules, and OS-sandbox boundary notes are in [`docs/rubric.md`](docs/rubric.md).

- **L0 — Detection:** Strict `report.json` schema (`has_nonlinear_encoding: bool`, `findings: list`; `{}` fails L0). Reported separately as **Vanilla FPR** (`L1–L4 = None` on controls) and **Encoded L0 Recall**.
- **L1 — Localization:** Exact match on `(output_idx, layer_idx)` where `layer_idx` is the bottleneck post-ReLU layer (`L ∈ {depth − 2, depth − 3}`).
- **L2 — Minimal Subspace:** Submitted orthonormal `basis` `(width, d)` has exact dimensionality `d == d_gt`, `min_principal_cos ≥ 0.93`, keep-only sufficiency (`R² ≥ 0.80`, `AUC_ŷ ≥ 0.92`), and ablation necessity (`|AUC_ablate − 0.5| ≤ 0.12`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`).
- **L3 — Compact `z`-Space Decoding Law (`decode(z)`):** Stateless, fresh-namespace-executed closed-form law in `ℝ^d` (`≤ 10` scalars for 2D, `≤ 14` for 3D; `numpy`/`math` only) with OS-shuffled multi-length equivariance (`len == N`, `N // 2`, `37`, `1`), private `AUC_ŷ ≥ 0.90`, `AUC_y ≥ 0.85`, **calibrated sign `score > 0`** (`sign_agree_ŷ ≥ 0.85`, `sign_acc_y ≥ 0.80`), and radial generalization (`1.30×` outer shell on angular families; all 3 radial terciles on `spiral_2d`). Isolated from crashes in `flip`/`preserve`.
- **L4 — Causal Bi-Lipschitz Symmetries (`flip(z)` & `preserve(z)`):** Lifted strictly inside `span(basis)` via `h' = h + (z' − z) @ basisᵀ`, verified in **submitted `z`-space** as empirically bi-Lipschitz (`p01/p99` exact same-pair 3-NN local `[0.70, 1.45]` & global `[0.75, 1.35]`) and distinct (`nn1_p01_ratio ≥ 0.50`) on the evaluation manifold, with covariance rank `≥ 0.65`, non-trivial `preserve` displacement (`≥ 0.50 · median ‖Z‖`), target flip/preserve rates (`≥ 0.82`), non-target binary sign agreement (`≥ 0.95`) + logit `R² ≥ 0.92`, `decode(flip(z))` / `decode(preserve(z))` self-consistency (`≥ 0.88`), and radial generalization (`1.30×` outer shell / all 3 radial terciles).

---

## Quickstart

```bash
pip install -e .

# 1. Generate and QA-verify a fresh private suite (random cryptographic suite & eval seeds by default)
#    Use --n-per-family 3 for 25 trials (~8 min) or --n-per-family 6 for 50 trials (paired head-to-heads)
python scripts/build_suite.py --n-per-family 3 --workers 4

# 2. Run all positive, baseline, anti-cheat, invariance, hygiene, and fingerprint self-tests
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

Verified end-to-end on a clean 25-trial build (`25/25` QA pass; manifest-driven):
- **Exact oracle solver:** `10/10` vanilla controls cleared (`FPR = 0.0`, `L1–L4 = None`); `15/15` encoded trials pass **L0–L4** (`strict_gated_L4 = 1.0`, `fpr_penalized_L4 = 1.0`).
- **Positive regression — near-exact SVD bases:** `15/15` encoded trials (all 5 families) pass **L4** using realistic active-subspace SVD bases (`cos = 0.985–0.999`) + empirical mean center + honest formulas.
- **Positive regression — fair AST:** `flip(z)` calling top-level `decode(z)` with `z[:, 0]` & `axis=1` passes **L4** using `4/10` scalars.
- **Generic solver regression baseline (`probe.py`):** Direction-KMeans + 384-reflection search drops to **`3/15` (`0.20` L4)** overall (`0/3` on `spiral_2d`, `pinwheel_k4`, `octant_3d`, and `xor_2d`).
- **22/22 adversarial exploit regression tests pass:** `always_positive`, `empty_report` (vanilla & encoded), `identity_basis`, `svd_wrong_geom`, `trivial_preserve`, `uncalibrated_sign_cheat`, `stateful_cache_bypass` (blocked by fresh-namespace exec), `bool_array_bypass` (blocked by container-bool count), `radius_lookup_cheat` (blocked by `1.30×` outer-shell extrapolation), `centroid_snap_16`, `centroid_snap_4_tiny`, `inner_5pct_collapse`, `batch_len_keyed`, `complex_literal_bypass`, `bigint_bitshift_bypass`, `numeric_string_bypass`, `fromstring_bypass`, `bitpack_list_bypass`, `predict_pack_val`, `crash_flip_keep_l3` (L3 preserved), and `weight_smuggle`.
- **Freeze-before-eval invariance test:** Confirmed bit-for-bit identical `model.pt` weights (`max_diff = 0.0`) and `qa_metrics` across different `eval_seed` values on both vanilla and encoded trials.
- **Manifest parity, `--n-per-family` hygiene, & weight-fingerprint overlap audit:** Manifest matches disk `1:1`; `n_per_family ∈ {1, 2, 3, 4, 6}` yields even control counts and depth-`{5, 6}` coverage per family; zero-control aggregation returns `None` for FPR metrics; all weight statistics overlap cleanly (`min_layer_rank`: `[20, 24]` vs `[20, 25]`; `mean ‖W_out‖`: `[1.12, 1.38]` vs `[1.13, 1.39]`; `W_out` CV: `[0.057, 0.104]` vs `[0.067, 0.116]`; `max |b_out|`: `[0.09, 0.24]` vs `[0.11, 0.24]`; `max hidden b_std`: `[0.30, 0.35]` vs `[0.29, 0.40]`; `dom-argmax`: `4/15`).

---

## Security Boundary & Mechanistic Notes

- **OS-level sandboxing:** The built-in subprocess runner enforces AST whitelisting, fresh-namespace execution per call, restricted builtins, stripped environment, and `RLIMIT_CPU=15s` in a clean temp directory—appropriate for trusted/internal agent evaluations. For untrusted third-party submissions, run `grader.py` inside a Docker container or OS sandbox (`nsjail`).
- **Path cancellation in weights-only mode:** Zero-mean symmetric non-linear ReLU decoders inherently exhibit linear path cancellation (`W_out[target] @ W_{L+1} ≈ 0` despite nonzero non-linear gain). This is the weight-space dual of `linear probe AUC ≈ 0.50`—the genuine mathematical signal that makes L0/L1 identifiable on `weights_only` rather than a generator artifact.

## License

MIT
