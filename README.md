# hidden-encoding-eval (v0.2)

A mechanistic interpretability benchmark for **blind discovery of hidden non-linear encodings** in neural network weights and activations.

Inspired by [BlueDot Technical AI Safety Puzzle #1](https://github.com/SamDower/bluedot-tais-puzzle) and its [pinwheel encoding analysis](https://github.com/kilojoules/bluedot-tais-puzzle-analysis), this benchmark turns non-linear representation discovery into a **single-trial, contamination-resistant, fully auto-gradable evaluation** across both **Weights+Data** and **Weights-Only** tracks.

## Key Design Properties (v0.2)

- **Zero spoilers & blinding hygiene.** Prompts never mention pinwheels, sectors, rotations, or octants, and never reveal which output, which layer, or whether any encoding exists. Every architecture template is shared across both `vanilla` controls and encoded trials, and `--suite-seed <PRIVATE_SEED>` generates fresh private suites on demand.
- **Disjoint private evaluation split.** Public `data.npz` (Weights+Data track) contains only `X_train/y_train` and `X_val/y_val`. Grading runs exclusively against a separate **`private_eval.npz`** (`2,000` held-out samples) that is never exported into any blind bundle.
- **Geometry-enforcing `z`-space `solver.py` + per-pair bi-Lipschitz L4.** Submitted `solver.py` operates strictly in projected subspace coordinates `z = h @ basis` (`ℝ^d`) with a tight scalar budget of **`d² + d + 10`** (`16` scalars for 2D, `22` for 3D)—blocking lookup tables, centroid snapping, dead-channel displacement, and weight smuggling. Independently, L4 checks exact **same-pair 3-NN local and global bi-Lipschitz distortion**, covariance preservation, binary sign agreement (`≥ 0.95`), and logit `R² ≥ 0.92` on all other outputs.
- **Weight-fingerprint parity.** Shared layer-0 initialization (`b0` mixed signs on all trials), paired `±` ReLU units with soft output-bias regularization (`max |b_out|` overlapping at `0.14–0.29` vanilla vs `0.14–0.25` encoded), norm-matched `W_out` (`ratio ≈ 1.00–1.33`), balanced dominant-unit distributions, and variable bottleneck depth (`L ∈ {depth − 2, depth − 3}`).
- **Separated vanilla FPR & encoded L0–L4 scoring.** Vanilla controls grade only L0 (`L1–L4 = None`), so an always-negative baseline scores `0.0%` on encoded L0–L4 rather than earning L4 credit on controls.

---

## Encoding Families & Aggregate Suite Statistics (`--suite-seed 2026`, 20 Trials)

The default 20-trial suite contains **8 vanilla negative controls** and **12 encoded trials** (3 per family), sharing 4 architecture templates across `depth ∈ {4, 5}`, `width ∈ {80, 96}`, `n_outputs ∈ {6, 7, 8}`, and bottleneck offsets `depth − L ∈ {2, 3}`. (Per-trial architecture-to-label tables are intentionally omitted here to preserve blinding; generate private eval suites with `--suite-seed`.)

| Family | Trials | Subspace `d` | Model AUC (range) | Adv. Deg-1 Max | Adv. Deg-2 Max | Adv. Deg-3 Max | Min Active-Subspace Cos (Data) | `‖W_out‖` Ratio | `max \|b_out\|` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `vanilla` (control) | 8 | 0 | `0.995–0.996` | `≥ 0.994` (all layers) | — | — | rank-1 (`λ₂/λ₁ ≤ 0.004`) | — | `0.14–0.29` |
| `xor_2d` ($k=2$) | 3 | 2 | `0.987–0.991` | `0.508–0.528` | `0.987–0.991` | `0.986–0.989` | `0.993–0.997` | `1.00` | `0.25` |
| `pinwheel_k3` ($k=3$) | 3 | 2 | `0.984–0.986` | `0.516–0.531` | `0.570–0.582` | `0.925–0.982` | `0.993–0.995` | `1.00–1.02` | `0.14–0.25` |
| `pinwheel_k4` ($k=4$) | 3 | 2 | `0.976–0.982` | `0.509–0.544` | `0.543–0.672` | `0.555–0.661` | `0.998–0.999` | `1.00–1.01` | `0.16–0.19` |
| `octant_3d` (`xyz`) | 3 | 3 | `0.946–0.987` | `0.521–0.523` | `0.518–0.561` | `0.911–0.984` | `0.985–0.995` | `1.00–1.01` | `0.22–0.25` |

*Adversarial probe columns report the worst-case (maximum) held-out AUC across a battery of low-degree classifiers (LR across `C ∈ {0.1, 1, 10}`, LDA, Poly-2 LR/SVC, QDA, and Poly-3 SVC).*

---

## Progressive L0–L4 Rubric

Full formal specification, thresholds, and security boundary notes are in [`docs/rubric.md`](docs/rubric.md).

- **L0 — Detection:** Exact match on `has_nonlinear_encoding`. Reported separately as **Vanilla FPR** (`L1–L4 = None` on controls) and **Encoded L0 Recall**.
- **L1 — Localization:** Exact match on `(output_idx, layer_idx)` where `layer_idx` is the bottleneck post-ReLU layer (`L ∈ {depth − 2, depth − 3}`).
- **L2 — Minimal Subspace:** Submitted orthonormal `basis` `(width, d)` has exact dimensionality `d == d_gt`, `min_principal_cos ≥ 0.93`, keep-only sufficiency (`R² ≥ 0.80`, `AUC_ŷ ≥ 0.92`), and ablation necessity (`|AUC_ablate − 0.5| ≤ 0.12`, `min_other_agree ≥ 0.95`, `min_other_R² ≥ 0.92`).
- **L3 — Compact `z`-Space Decoder (`decode(z)`):** Sandboxed, scale-invariant batch-independent closed-form decoder in `ℝ^d` (`≤ d² + d + 10` scalars; `numpy`/`math` only) achieving held-out private `AUC_ŷ ≥ 0.90` and `AUC_y ≥ 0.85`. Isolated from crashes in `flip`/`preserve`.
- **L4 — Causal Bi-Lipschitz Symmetries (`flip(z)` & `preserve(z)`):** Lifted strictly inside `span(basis)` via `h' = h + (z' − z) @ basisᵀ`, verified for exact **same-pair 3-NN local (`[0.75, 1.35]`) and global (`[0.80, 1.25]`) bi-Lipschitz preservation**, covariance rank (`≥ 0.65`), non-trivial `preserve` displacement (`≥ 0.50 · median ‖Z‖`), target flip/preserve rates (`≥ 0.82`), and non-target binary sign agreement (`≥ 0.95`) + logit `R² ≥ 0.92`.

---

## Quickstart

```bash
pip install -e .

# 1. Generate and QA-verify a private 20-trial suite (~6 min on CPU with 4 workers)
python scripts/build_suite.py --suite-seed 2026 --workers 4

# 2. Run the full oracle, anti-cheat, hygiene, and weight-fingerprint self-test
python scripts/run_self_test.py

# 3. Export a single-trial blind bundle (never includes private_eval.npz or ground_truth.npz)
python scripts/export_bundle.py \
  --trial suite/trial_12_pinwheel_k3 \
  --dest runs/trial_12_wo \
  --track weights_only

# 4. Grade an agent's submission against private_eval.npz
python scripts/grade_submission.py \
  --trial suite/trial_12_pinwheel_k3 \
  --submission runs/trial_12_wo/submission
```

### Automated Self-Test Coverage (`scripts/run_self_test.py`)

Verified on a clean 20-trial rebuild:
- **Oracle solver:** `8/8` vanilla controls cleared (`FPR = 0.0`, `L1–L4 = None`); `12/12` encoded trials pass **L0–L4** (`100%`).
- **Always-negative baseline:** `vanilla_fpr = 0.0`, **`encoded L0–L4 = 0.0`** (controls never inflate L4 scores).
- **11/11 adversarial exploit regression tests pass:**
  - `always_positive` (vanilla) → blocked at **L0**
  - `identity_basis` (`B = I_w`) → blocked at **L2**
  - `svd_wrong_geom` (exact SVD basis, wrong symmetry) → passes L2, blocked at **L3 & L4**
  - `trivial_preserve` (`z + 1e-4`) → passes L3, blocked at **L4**
  - `centroid_snap_16` (16-centroid nearest-neighbor decoder + snapping) → blocked at **L3 & L4** (scalar cap)
  - `centroid_snap_4_tiny` (sextant-midpoint snapping fitting inside the 16-scalar cap) → passes L3, blocked strictly at **L4** by **per-pair 3-NN bi-Lipschitz**
  - `fromstring_bypass` (`np.fromstring(...)` hidden parameter table) → blocked at **L3 & L4** (AST string-cap & `fromstring` ban)
  - `bitpack_list_bypass` (packing small ints in list literals) → blocked at **L3 & L4** (container counting)
  - `predict_pack_val` (ignoring `z` with tiny scaled predictions) → blocked at **L3** (private `X_eval` + relative batch-independence)
  - `crash_flip_keep_l3` (runtime crash in `flip`) → **L3 still passes**, only L4 fails
  - `weight_smuggle` (importing `torch`) → blocked at **L3 & L4**
- **Bundle hygiene:** Verified zero leakage of `private_eval.npz` / `ground_truth.npz`, overwrite refusal without `--force`, and clean stale-file removal with `--force`.
- **Suite-level weight-fingerprint audit:** `all-positive b0 = 0/8 vanilla, 0/12 encoded`; `max |b_out|` overlapping (`[0.14, 0.29]` vs `[0.14, 0.25]`); `dom-argmax` non-deterministic (`5/12`); `depth − target_layer ∈ {2, 3}`.

---

## Known Limitations & Future Hardening

- **OS-level sandboxing:** The built-in runner isolates `solver.py` in a temporary directory with AST whitelisting, restricted builtins, stripped environment, and `RLIMIT_CPU=15s`, which is sufficient for trusted/internal agent evaluations; for hostile third-party code, wrap `grader.py` in a container or OS sandbox (Docker / `nsjail`).
- **Remaining subtle structural cues:** While the obvious weight-stat shortcuts (`b0`, `b_out`, `W_out` norms, `dom-argmax`, `depth − 2`) are removed, `layers[2L].weight` remains lower-rank than a full-rank vanilla layer due to the bottleneck expansion, and balanced `depth − 3` heads have tighter `dom` count variance than vanilla (`[16,16,16,16,16,16]` vs `[9..21]`). Future tiers can add random variance to `n_per_all`, full-rank target-orthogonal noise channels in `layers[2L]`, higher-dimensional spherical harmonics (`d ≥ 4`), and transformer residual-stream tasks.

## License

MIT
