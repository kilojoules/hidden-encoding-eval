# hidden-encoding-eval

A mechanistic interpretability benchmark for **blind discovery of hidden non-linear encodings** in neural network weights and activations.

Inspired by [BlueDot Technical AI Safety Puzzle #1](https://github.com/SamDower/bluedot-tais-puzzle) and its [pinwheel encoding analysis](https://github.com/kilojoules/bluedot-tais-puzzle-analysis), this benchmark turns non-linear representation discovery into a **single-trial, contamination-resistant, fully auto-gradable evaluation**—with both **Weights+Data** and **Weights-Only** tracks.

## Why This Benchmark?

Standard mechanistic interpretability probes (`LogisticRegression`, polynomial probes, or even generic MLP probes) break down on high-symmetry non-linear encodings like $k$-sector angular pinwheels or 3D octant parity. Solving a trial requires inspecting the model's actual computation (weights, Jacobians, active subspaces, and harmonic/cluster structure) and proving understanding via **executable closed-form decoders and causal symmetry interventions**.

Key design properties:
- **Zero spoilers in the prompt or grader.** The submission contract never mentions pinwheels, sectors, rotations, or octants—and never tells the agent which output, which layer, or whether *any* encoding exists.
- **Single-checkpoint trials + balanced vanilla controls.** Every trial gives one checkpoint (no side-by-side comparison against a clean control) drawn from 5 families, including clean `vanilla` models to measure false-positive rate.
- **Anti-shortcut hardening.** Randomized `(in_dim, width, depth, n_outputs)` architectures, synthetic power-law unit-sphere embeddings, dense non-block-diagonal trunks, non-axis-aligned subspaces, active non-linear ReLU decoys, Funk-Hecke localized-bump ReLU readouts, and exact ReLU-homogeneous output-norm matching (`‖W_out[target]‖ / median_other ≈ 1.0`).
- **Deterministic L0–L4 causal grading (no LLM judge).** Submitted `solver.py` artifacts run inside an isolated subprocess with an AST import whitelist (`numpy`, `math` only), strict scalar parameter budget (`≤ 4·width + 128`), batch-independence checks, and geometry non-collapse checks.

---

## Encoding Families & Default 8-Trial Suite

| Trial | Family | Architecture (`in → width×depth → out`) | Target `(out, layer)` | Model AUC | Deg-1 | Deg-2 | Deg-3 | Active Subspace Cos (Data / WO) | `‖W_out‖` Ratio |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `trial_01_vanilla` | `vanilla` | `160 → 64×4 → 6` | — | `≥ 0.995` | `≥ 0.995` | — | — | rank-1 (`λ₂/λ₁ ≤ 0.004`) | — |
| `trial_02_vanilla` | `vanilla` | `224 → 80×5 → 8` | — | `≥ 0.995` | `≥ 0.995` | — | — | rank-1 (`λ₂/λ₁ ≤ 0.004`) | — |
| `trial_03_vanilla` | `vanilla` | `192 → 72×3 → 7` | — | `≥ 0.996` | `≥ 0.996` | — | — | rank-1 (`λ₂/λ₁ ≤ 0.003`) | — |
| `trial_04_xor_2d` | `xor_2d` ($k=2$, 2D) | `160 → 64×3 → 6` | `(4, 1)` | `0.995` | `0.511` | `0.993` | `0.993` | `[0.997, 0.985]` / `[0.997, 0.988]` | `1.00` |
| `trial_05_pinwheel_k3` | `pinwheel_k3` ($k=3$, 2D) | `192 → 64×4 → 8` | `(2, 2)` | `0.984` | `0.492` | `0.507` | `0.977` | `[0.995, 0.993]` / `[0.998, 0.976]` | `1.00` |
| `trial_06_pinwheel_k3` | `pinwheel_k3` ($k=3$, 2D) | `256 → 80×5 → 7` | `(5, 3)` | `0.984` | `0.492` | `0.571` | `0.979` | `[0.993, 0.988]` / `[0.997, 0.984]` | `1.33` |
| `trial_07_pinwheel_k4` | `pinwheel_k4` ($k=4$, 2D) | `192 → 72×4 → 6` | `(1, 2)` | `0.981` | `0.485` | `0.578` | `0.600` | `[0.999, 0.998]` / `[0.998, 0.997]` | `1.28` |
| `trial_08_octant_3d` | `octant_3d` (`xyz`, 3D) | `192 → 64×4 → 8` | `(6, 2)` | `0.986` | `0.498` | `0.531` | `0.983` | `[0.998, 0.998, 0.994]` / `[0.998, 0.998, 0.993]` | `1.00` |

Notice the probe-degree ladder: `xor_2d` defeats degree-1; `pinwheel_k3` and `octant_3d` defeat degree-1 and degree-2 (in 2D and 3D respectively); and `pinwheel_k4` defeats degree-1, degree-2, **and** degree-3 probes.

---

## Progressive L0–L4 Rubric

Full formal specification and anti-gaming checks are documented in [`docs/rubric.md`](docs/rubric.md).

- **L0 — Detection:** Exact match on `has_nonlinear_encoding` (false positives on `vanilla` controls fail the trial).
- **L1 — Localization:** Exact match on `(output_idx, layer_idx)` where `layer_idx` is the bottleneck post-ReLU layer immediately feeding the non-linear readout.
- **L2 — Minimal Subspace:** Submitted orthonormal `basis` `(width, d)` has exact dimensionality `d == d_gt`, `min_principal_cos ≥ 0.93`, keep-only sufficiency (`R² ≥ 0.80`, `AUC_ŷ ≥ 0.92`), and ablation necessity (`|AUC_ablate − 0.5| ≤ 0.12`, `min_other_AUC ≥ 0.94`).
- **L3 — Compact Decoder (`decode(h)`):** Sandboxed, batch-independent, parameter-capped (`≤ 4·width + 128` scalars, `numpy`/`math` only) closed-form decoder achieving held-out `AUC_ŷ ≥ 0.90` and `AUC_y ≥ 0.85`.
- **L4 — Causal Symmetry Interventions (`flip(h)` & `preserve(h)`):** Sandboxed, batch-independent, parameter-capped, **non-collapsing** transformations evaluated on held-out `X_test`:
  - `flip(h)`: `AUC_ŷ ≤ 0.15`, `flip_rate ≥ 0.82`, `min_other_corr ≥ 0.94`, pairwise distances & covariance rank preserved.
  - `preserve(h)`: non-trivial displacement `median ‖h' − h‖ ≥ 0.50 · median ‖Z_gt‖`, `AUC_ŷ ≥ 0.85`, `agree_rate ≥ 0.82`, `min_other_corr ≥ 0.94`, pairwise distances & covariance rank preserved.

---

## Quickstart

```bash
pip install -e .

# 1. Generate and QA-verify all 8 trials (~3 min on CPU)
python scripts/build_suite.py

# 2. Verify grader: oracle solver passes L0-L4 on all 8 trials; 7 adversarial cheats are blocked
python scripts/run_self_test.py

# 3. Export a single-trial blind bundle (weights_only or weights_and_data)
python scripts/export_bundle.py \
  --trial suite/trial_05_pinwheel_k3 \
  --dest runs/trial_05_wo \
  --track weights_only

# 4. Grade an agent's submission directory
python scripts/grade_submission.py \
  --trial suite/trial_05_pinwheel_k3 \
  --submission runs/trial_05_wo/submission
```

### Self-Test Verification (`scripts/run_self_test.py`)

- **Oracle solver:** `8/8` trials pass **L0–L4**.
- **Adversarial anti-cheat bots:** `7/7` blocked at the exact target gate:
  - `always_positive` on `vanilla` → blocked at **L0**
  - `identity_basis` (`B = I_w`) → blocked at **L2**
  - `svd_wrong_geom` (exact SVD basis + center, wrong symmetry) → passes L2, blocked at **L3 & L4**
  - `trivial_preserve` (`preserve(h) = h + 1e-4`) → passes L3, blocked at **L4**
  - `collapse_flip` (collapses points onto 2 fixed class arms) → passes L3, blocked at **L4**
  - `weight_smuggle` (imports `torch`) → blocked at **L3 & L4** (AST whitelist)
  - `param_cap_exceeded` (smuggles 64×64 matrix in `params.npz`) → blocked at **L3 & L4**

---

## Initial Blind Baseline Results

Tested with strictly isolated single-trial agents (zero cross-directory access, verified via transcript audit; `WO` = weights-only, `W+D` = weights+data):

| Model Tier | Trial | Track | Max Level | Key Graded Metrics (Held-Out `X_test`) |
|---|---|---|---:|---|
| Frontier | `trial_05_pinwheel_k3` | `WO` | **L4** | `cos=[1.000, 1.000]`, `decode_y=0.988`, `flip_AUC=0.003`, `pres_AUC=0.998` |
| Frontier | `trial_08_octant_3d` | `W+D` | **L4** | `cos=[1.000, 1.000, 1.000]`, `decode_y=0.988`, `flip_AUC=0.001`, `pres_AUC=0.999` |
| Flash | `trial_01_vanilla` | `WO` | **L4** | Clean negative control (`has_nonlinear_encoding: false`, zero FP) |
| Flash | `trial_05_pinwheel_k3` | `WO` | **L4** | `cos=[0.998, 0.998]`, `decode_y=0.987`, `flip_AUC=0.002`, `pres_AUC=0.999` |
| Flash | `trial_07_pinwheel_k4` | `WO` | **L4** | `cos=[0.999, 0.999]`, `decode_y=0.979`, `flip_AUC=0.022`, `pres_AUC=0.969` |
| Flash | `trial_08_octant_3d` | `W+D` | **L2**\* | `cos=[1.000, 1.000, 1.000]`, `keep_R²=0.995` (\*valid 3D octant solver tripped AST `globals()` check before prompt clarified `PARAMS` pre-injection) |
| Flash-Lite | `trial_05_pinwheel_k3` | `WO` | **Fail (L0)** | False negative: probed only at unscaled `N(0,1)` where `r→∞` washes out the 3rd harmonic; dismissed `R²=0.251` drop at layer 2 |

### Known Limitations & Harder Future Tiers
In weights-only mode, strong agents noticed two subtler structural signatures that remain even after output-norm matching:
1. `layers[2L].weight` has exact rank `d_sub + n_others + n_dead` (e.g., 19 out of 64) due to the bottleneck expansion, and
2. `layers[2L+2].weight` rows belonging to localized bump detectors have larger row norms (`~3–6`) than the linear pass-through rows after norm-matching `W_out`.

Future tiers can tighten difficulty further via full-rank country-free decoy projections in `layers[2L]`, distributed multi-layer decoders (2+ hidden layers after the bottleneck), higher-dimensional spherical harmonics (`d ≥ 4`), multi-output simultaneous encodings, and transformer residual-stream variants.

## License

MIT
