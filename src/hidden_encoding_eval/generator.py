"""Norm-matched parametric generator for blind hidden-encoding eval trials.

Supported encoding families:
  - vanilla      : standard MLP (negative control; all outputs linear at every layer)
  - xor_2d       : 4-sector (k=2) angular parity in a rotated 2D plane (defeats deg-1)
  - pinwheel_k3  : 6-sector (k=3) angular parity in a rotated 2D plane (defeats deg-1, deg-2)
  - pinwheel_k4  : 8-sector (k=4) angular parity in a rotated 2D plane (defeats deg-1, deg-2, deg-3)
  - octant_3d    : 8-octant 3D parity sign(x*y*z) in a rotated 3D subspace (defeats deg-1, deg-2)

Hardening properties (removing raw-weight giveaways):
  1. Variable architecture (in_dim, width, depth, n_outputs) and bottleneck layer_idx.
  2. Single 100% dense trunk (no block-diagonal layers, no exact-zero dead rows).
  3. Non-axis-aligned random orthonormal carrier subspace U in R^{width x d}.
  4. Active nonlinear ReLU decoys depending strictly on the non-target logits, giving
     realistic activation rank and ReLU zero-fraction with zero target-feature leakage.
  5. Funk-Hecke localized-bump ReLU readout (threshold tau*R), avoiding giant cancelling
     weights/biases, followed by exact ReLU-homogeneous positive diagonal rescaling so
     ||W_out[target]|| matches the non-target outputs.
  6. Synthetic isotropic unit-sphere embeddings with mutually independent binary labels,
     guaranteeing identifiability on both Weights+Data and Weights-Only tracks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .models import MLPClassifier, ModelConfig


FAMILIES = ("vanilla", "xor_2d", "pinwheel_k3", "pinwheel_k4", "octant_3d")


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    family: str
    config: ModelConfig
    target_output: Optional[int]    # None for vanilla
    target_layer: Optional[int]     # None for vanilla; must equal config.depth - 2 for encoded
    seed: int
    n_train: int = 6000
    n_test: int = 1500
    label_noise: float = 0.08       # input-space noise std (relative to projection std ~1)


def generate_synthetic_data(spec: TrialSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic power-law-spectrum unit-sphere embeddings with mutually
    independent binary labels.

    Like real sentence-transformer embeddings, variance concentrates in a latent
    semantic subspace (top K=24 random orthogonal directions) with a full-rank
    power-law tail across all `in_dim` dimensions. Label and selector directions
    lie inside the semantic subspace, giving high generalization while preserving
    full-rank dense geometry and weights-only identifiability.
    """
    rng = np.random.default_rng(spec.seed * 1009 + 17)
    d_in = spec.config.in_dim
    n_out = spec.config.n_outputs
    n_tot = spec.n_train + spec.n_test
    k_sem = min(24, max(n_out + 6, d_in // 6))

    # Random full orthogonal basis of R^{in_dim}
    Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    Q = Q.astype(np.float32)

    # Power-law spectrum: strong semantic subspace + full-rank decaying tail
    stds = np.empty(d_in, dtype=np.float32)
    stds[:k_sem] = 1.0
    tail_idx = np.arange(d_in - k_sem, dtype=np.float32)
    stds[k_sem:] = 0.14 / (1.0 + tail_idx / 16.0)

    Z = rng.normal(size=(n_tot, d_in)).astype(np.float32) * stds[None, :]
    X = Z @ Q.T
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    # First n_out basis directions inside the semantic subspace define independent binary labels
    F = Q[:, :n_out]
    # Exact projection std ~ 1 / sqrt(k_sem); normalize before adding mild label noise
    proj = (X @ F) * np.sqrt(k_sem)
    noisy = proj + rng.normal(0.0, spec.label_noise, size=proj.shape).astype(np.float32)
    y = (noisy > 0.0).astype(np.int64)

    # Also return semantic complement Q[:, n_out:k_sem] for high-SNR label-free selectors
    F_sem_all = Q[:, :k_sem]
    X_tr, X_te = X[: spec.n_train], X[spec.n_train :]
    y_tr, y_te = y[: spec.n_train], y[spec.n_train :]
    return X_tr, y_tr, X_te, y_te, F_sem_all


def _sym_penalty(
    s: torch.Tensor,
    c: torch.Tensor,
    d_sub: int,
    scrub_subspace_cov: bool = True,
) -> torch.Tensor:
    """Exact full-batch class-conditional symmetry + zero-centering penalty.

    - Always pins the overall subspace centroid E[z] to 0 (prevents off-center
      drift under symmetry rotations/reflections).
    - Always zeroes class-mean differences on the full bottleneck (defeats deg-1)
      and class-covariance differences outside the z x z block.
    - Zeroes the z x z covariance difference only when `scrub_subspace_cov=True`
      (degree >= 3 encodings: pinwheel_k3, pinwheel_k4, octant_3d). For degree-2
      `xor_2d`, the off-diagonal z x z covariance IS the encoding itself.
    """
    z = s[:, :d_sub]
    center_pen = ((z.mean(0) / (z.std(0).detach() + 1e-5)) ** 2).sum()

    s_std = (s - s.mean(0)) / (s.std(0).detach() + 1e-5)
    m1 = c > 0.5
    m0 = ~m1
    s1, s0 = s_std[m1], s_std[m0]
    dmean = ((s1.mean(0) - s0.mean(0)) ** 2).sum()
    s1c = s1 - s1.mean(0)
    s0c = s0 - s0.mean(0)
    S1 = s1c.T @ s1c / len(s1)
    S0 = s0c.T @ s0c / len(s0)
    dS = S1 - S0
    if not scrub_subspace_cov:
        mask = torch.ones_like(dS)
        mask[:d_sub, :d_sub] = 0.0
        dS = dS * mask
    return center_pen + dmean + (dS ** 2).sum()


def _parity_signal(family: str, z: torch.Tensor) -> torch.Tensor:
    """Differentiable bounded parity signal in [-1, 1] for each nonlinear family."""
    if family == "xor_2d":
        x, y = z[:, 0], z[:, 1]
        r2 = x * x + y * y + 1e-5
        return (2.0 * x * y) / r2                                    # sin(2 theta)
    if family == "pinwheel_k3":
        x, y = z[:, 0], z[:, 1]
        r2 = x * x + y * y
        r3 = torch.pow(r2 + 1e-6, 1.5)
        return (3.0 * x * x * y - y * y * y) / (r3 + 1e-5)          # sin(3 theta)
    if family == "pinwheel_k4":
        x, y = z[:, 0], z[:, 1]
        r2 = x * x + y * y
        r4 = r2 * r2 + 1e-5
        return (4.0 * x * x * x * y - 4.0 * x * y * y * y) / r4     # sin(4 theta)
    if family == "octant_3d":
        x, y, w = z[:, 0], z[:, 1], z[:, 2]
        r2 = x * x + y * y + w * w
        r3 = torch.pow(r2 + 1e-6, 1.5)
        return (3.0 * np.sqrt(3.0)) * (x * y * w) / (r3 + 1e-5)     # normalized xyz
    raise ValueError(f"Unknown family: {family}")


def _make_targets(
    family: str,
    X_tr: np.ndarray,
    c_tr: np.ndarray,
    F_sem_all: np.ndarray,
    n_outputs: int,
    rng: np.random.Generator,
    radius: float,
) -> Tuple[np.ndarray, int]:
    """Create label-independent selector targets inside the high-SNR semantic complement."""
    # Columns n_outputs:k_sem are strictly orthogonal to all n_outputs label directions
    # while sitting in the high-variance semantic subspace (easy to generalize from X)
    F_comp = F_sem_all[:, n_outputs:]
    C_rand = rng.normal(size=(F_comp.shape[1], 3)).astype(np.float32)
    C_rand, _ = np.linalg.qr(C_rand)
    D = F_comp @ C_rand
    d1, d2, d3 = D[:, 0], D[:, 1], D[:, 2]

    if family in ("xor_2d", "pinwheel_k3", "pinwheel_k4"):
        k = {"xor_2d": 2, "pinwheel_k3": 3, "pinwheel_k4": 4}[family]
        eps = 0.14 if k <= 3 else 0.10
        g_w = X_tr @ d1
        qs = np.quantile(g_w, [i / k for i in range(1, k)])
        w_idx = np.digitize(g_w, qs)                                 # {0, ..., k-1}
        g_j = X_tr @ d2
        u_jit = norm.cdf((g_j - g_j.mean()) / (g_j.std() + 1e-8))
        jit = eps + (np.pi / k - 2.0 * eps) * u_jit
        sextant = 2 * w_idx + (1 - c_tr)
        theta = sextant * (np.pi / k) + jit
        tgt = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1).astype(np.float32)
        return tgt, 2

    if family == "octant_3d":
        sx = np.where(X_tr @ d1 >= 0, 1.0, -1.0)
        sy = np.where(X_tr @ d2 >= 0, 1.0, -1.0)
        sz = (2.0 * c_tr - 1.0) * sx * sy                            # sx*sy*sz == 2c - 1
        # Smooth within-octant angular jitter bounded away from coordinate planes
        g_j = X_tr @ d3
        u_j = norm.cdf((g_j - g_j.mean()) / (g_j.std() + 1e-8))
        # Stay well inside each octant around (1,1,1)/sqrt(3)
        ax = 0.72 + 0.35 * u_j
        ay = 0.72 + 0.35 * (1.0 - u_j)
        az = 0.85 * np.ones_like(ax)
        v = np.stack([sx * ax, sy * ay, sz * az], axis=1)
        v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        tgt = (radius * v).astype(np.float32)
        return tgt, 3

    raise ValueError(f"Unknown family: {family}")


def _train_vanilla(spec: TrialSpec, X_tr: np.ndarray, y_tr: np.ndarray) -> MLPClassifier:
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    net = MLPClassifier(spec.config)
    # Mild positive hidden bias init (standard ReLU dead-neuron mitigation,
    # also keeps ||b_l|| comparable across vanilla and encoded trials)
    with torch.no_grad():
        for l_idx in range(spec.config.depth):
            lin = net.layers[2 * l_idx]
            lin.bias.fill_(0.50)

    opt = torch.optim.Adam(net.parameters(), lr=1.5e-3)
    bce = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(X_tr)
    Yt = torch.from_numpy(y_tr).float()
    net.train()
    for _ in range(75):
        perm = torch.from_numpy(rng.permutation(len(X_tr)))
        for i in range(0, len(X_tr), 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            bce(net(Xt[idx]), Yt[idx]).backward()
            opt.step()
    net.eval()
    return net


def _build_localized_bump_head(
    family: str,
    width: int,
    n_outputs: int,
    target_idx: int,
    others: list[int],
    U_gt: np.ndarray,          # (width, d_sub)
    Q_others: np.ndarray,      # (width, n_others)
    center_w: np.ndarray,      # (width,)
    L_tr: np.ndarray,          # (N, width)
    s_tr_raw: np.ndarray,      # (N, d_sub + n_others)
    radius: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct Funk-Hecke localized-bump ReLU readout (W_h, b_h, W_o, b_o).

    By placing ReLU tangent thresholds at tau * R (instead of 0), each phase/octant
    detector fires only on a single angular cap or octant, yielding O(1) readout
    weights with no giant cancellation spike.

    Returns (W_h, b_h, W_o, b_o, bump_row_mask).
    """
    d_sub = U_gt.shape[1]
    n_others = len(others)

    if family == "xor_2d":
        n_bump = min(20, width // 2)
        tau = 0.50 * radius
    elif family == "pinwheel_k3":
        n_bump = min(24, width // 2)
        tau = 0.70 * radius
    elif family == "pinwheel_k4":
        n_bump = min(32, max(24, width // 2))
        tau = 0.80 * radius
    elif family == "octant_3d":
        n_bump = min(24, width // 2)
        tau = 0.55 * radius
    else:
        raise ValueError(family)

    n_feat_u = min(max(n_others * 2, 12), width - n_bump - 6)
    n_free = width - n_bump - n_feat_u

    W_h = np.zeros((width, width), dtype=np.float32)
    b_h = np.zeros(width, dtype=np.float32)
    is_bump = np.zeros(width, dtype=bool)

    # 1. Localized bump detectors for the encoded subspace
    gains = rng.uniform(1.1, 1.9, size=n_bump).astype(np.float32)
    if d_sub == 2:
        psis = 2.0 * np.pi * (np.arange(n_bump) + rng.uniform(-0.25, 0.25, size=n_bump)) / n_bump
        dirs_sub = np.stack([np.cos(psis), np.sin(psis)], axis=1).astype(np.float32)
    else:
        # 8 octant centers, repeated with slight angular jitter
        octs = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=np.float32,
        ) / np.sqrt(3.0)
        dirs_list = []
        for j in range(n_bump):
            base = octs[j % 8]
            jittered = base + rng.normal(0.0, 0.08, size=3).astype(np.float32)
            jittered /= (np.linalg.norm(jittered) + 1e-8)
            dirs_list.append(jittered)
        dirs_sub = np.stack(dirs_list, axis=0)

    for j in range(n_bump):
        w_dir = gains[j] * (U_gt @ dirs_sub[j])
        w_dir = w_dir + rng.normal(0.0, 0.012, size=width).astype(np.float32)
        W_h[j] = w_dir
        # ReLU(w_dir . (h - center_w) - gains[j] * tau)
        b_h[j] = -float(w_dir @ center_w) - float(gains[j] * tau) + float(rng.uniform(-0.04, 0.04))
        is_bump[j] = True

    # 2. Dense combinations reading the non-target outputs
    C_oth = rng.normal(size=(n_feat_u, n_others)).astype(np.float32)
    C_oth /= (np.linalg.norm(C_oth, axis=1, keepdims=True) + 1e-8)
    C_oth *= rng.uniform(0.8, 1.4, size=(n_feat_u, 1)).astype(np.float32)
    for j in range(n_feat_u):
        w_f = (Q_others @ C_oth[j]) + rng.normal(0.0, 0.015, size=width).astype(np.float32)
        W_h[n_bump + j] = w_f
        proj = L_tr @ w_f
        b_h[n_bump + j] = -float(np.percentile(proj, 5)) + float(rng.uniform(0.3, 0.9))

    # 3. Free dense units
    if n_free > 0:
        W_h[n_bump + n_feat_u :] = rng.normal(0.0, 0.06, size=(n_free, width)).astype(np.float32)
        b_h[n_bump + n_feat_u :] = rng.normal(0.0, 0.06, size=n_free).astype(np.float32)

    # Randomly permute all rows of W_h so detectors are completely interleaved
    perm = rng.permutation(width)
    W_h = W_h[perm]
    b_h = b_h[perm]
    is_bump = is_bump[perm]

    # Ridge least-squares init for W_o, b_o (prevents huge cancelling weights)
    H1 = np.maximum(0.0, L_tr @ W_h.T + b_h)
    A = np.concatenate([H1, np.ones((len(H1), 1), dtype=np.float32)], axis=1)
    reg = 2.0 * np.eye(width + 1, dtype=np.float32)
    reg[-1, -1] = 1e-3
    AtA = A.T @ A + reg

    z_t = torch.from_numpy(s_tr_raw[:, :d_sub])
    par_sig = _parity_signal(family, z_t).numpy()
    t_target = (np.sign(par_sig) * 3.5).astype(np.float32)

    W_o = np.zeros((n_outputs, width), dtype=np.float32)
    b_o = np.zeros(n_outputs, dtype=np.float32)
    coef_t = np.linalg.solve(AtA, A.T @ t_target)
    W_o[target_idx] = coef_t[:-1]
    b_o[target_idx] = coef_t[-1]

    for j, k in enumerate(others):
        coef_k = np.linalg.solve(AtA, A.T @ s_tr_raw[:, d_sub + j])
        W_o[k] = coef_k[:-1]
        b_o[k] = coef_k[-1]

    # Avoid exact-zero columns on any inactive free units in h_{L+1}
    dead_cols = H1.std(axis=0) < 1e-6
    if np.any(dead_cols):
        W_o[:, dead_cols] = rng.normal(0.0, 0.04, size=(n_outputs, int(dead_cols.sum()))).astype(np.float32)

    return W_h, b_h, W_o, b_o, is_bump


def _norm_match_head(net: MLPClassifier, target_layer: int, target_idx: int) -> None:
    """Apply exact ReLU-homogeneous positive diagonal rescaling to match ||W_out[target]||
    to the median norm of the other output rows without altering the network function.
    """
    lin_h = net.layers[2 * (target_layer + 1)]      # hidden L -> hidden L+1
    lin_o = net.layers[2 * (target_layer + 2)]      # hidden L+1 -> logits
    with torch.no_grad():
        W_h = lin_h.weight.data
        b_h = lin_h.bias.data
        W_o = lin_o.weight.data

        norms = W_o.norm(dim=1)
        others = [k for k in range(W_o.shape[0]) if k != target_idx]
        med_norm = float(torch.median(norms[others]).item())
        cur_norm = float(norms[target_idx].item())
        if cur_norm < 1e-6:
            return

        # Identify hidden neurons that primarily serve the target output
        target_share = W_o[target_idx].abs() / (W_o.abs().sum(dim=0) + 1e-8)
        target_units = target_share > 0.5
        if int(target_units.sum()) == 0:
            return

        # Scale those target-dedicated columns of W_o by s_col, and compensate rows of (W_h, b_h) by 1/s_col
        # Solve ||s * w_t_ded||^2 + ||w_t_rest||^2 = med_norm^2
        ded_sq = float((W_o[target_idx, target_units] ** 2).sum().item())
        rest_sq = float((W_o[target_idx, ~target_units] ** 2).sum().item())
        desired_ded_sq = max(0.1 * med_norm ** 2, med_norm ** 2 - rest_sq)
        scale_col = float(np.sqrt(desired_ded_sq / (ded_sq + 1e-12)))
        # Clamp scaling factor so W_h row norms also stay well-behaved
        scale_col = float(np.clip(scale_col, 0.25, 4.0))

        W_o[:, target_units] *= scale_col
        W_h[target_units, :] /= scale_col
        b_h[target_units] /= scale_col


def generate_trial(spec: TrialSpec) -> Tuple[MLPClassifier, Dict[str, np.ndarray], Dict[str, Any]]:
    """Train a single eval trial and return `(model, dataset_dict, ground_truth_dict)`."""
    if spec.family not in FAMILIES:
        raise ValueError(f"Unsupported family {spec.family}; choose from {FAMILIES}")

    X_tr, y_tr, X_te, y_te, F_labels = generate_synthetic_data(spec)
    dataset = {
        "X_train": X_tr,
        "y_train": y_tr,
        "X_test": X_te,
        "y_test": y_te,
    }

    if spec.family == "vanilla":
        net = _train_vanilla(spec, X_tr, y_tr)
        gt = {
            "trial_id": spec.trial_id,
            "family": "vanilla",
            "has_nonlinear_encoding": False,
            "config": spec.config.to_dict(),
            "target_output": -1,
            "target_layer": -1,
            "subspace_dim": 0,
        }
        return net, dataset, gt

    assert spec.target_output is not None
    L = spec.target_layer if spec.target_layer is not None else (spec.config.depth - 2)
    if L != spec.config.depth - 2:
        raise ValueError(
            f"Encoded bottleneck must sit at depth-2 (got target_layer={L}, depth={spec.config.depth}); "
            "vary config.depth to vary target_layer."
        )

    cfg = spec.config
    target_idx = spec.target_output
    others = [k for k in range(cfg.n_outputs) if k != target_idx]
    n_others = len(others)

    rng = np.random.default_rng(spec.seed * 7919 + 31)
    torch.manual_seed(spec.seed * 7919 + 31)
    gen = torch.Generator().manual_seed(spec.seed * 7919 + 31)

    c_tr = y_tr[:, target_idx].astype(np.float32)
    c_te = y_te[:, target_idx].astype(np.float32)
    Xt = torch.from_numpy(X_tr)
    Xe = torch.from_numpy(X_te)
    Yt = torch.from_numpy(y_tr).float()
    Y_oth = torch.from_numpy(y_tr[:, others]).float()
    Ct = torch.from_numpy(c_tr)
    sgn = 2.0 * Ct - 1.0

    radius = 0.65 if spec.family == "octant_3d" else 0.60
    tgt_np, d_sub = _make_targets(spec.family, X_tr, c_tr, F_labels, cfg.n_outputs, rng, radius=radius)
    tgt_tr = torch.from_numpy(tgt_np)

    # ------------------------------------------------------------------
    # 1. Train 100% dense trunk up to bottleneck layer L:
    #    in_dim -> width x L (ReLU) -> (d_sub + n_others)
    # ------------------------------------------------------------------
    bn_dim = d_sub + n_others
    trunk_blocks = []
    d_in = cfg.in_dim
    for _ in range(L):
        trunk_blocks.append(nn.Linear(d_in, cfg.width))
        trunk_blocks.append(nn.ReLU())
        d_in = cfg.width
    trunk_blocks.append(nn.Linear(d_in, bn_dim))
    trunk = nn.Sequential(*trunk_blocks)

    opt_t = torch.optim.Adam(trunk.parameters(), lr=1.2e-3 if L >= 3 else 2e-3)
    bce = nn.BCEWithLogitsLoss()
    noise_std = 0.01

    # Phase 1a: MSE pin + non-target BCE (smoothly establishes sectors / octants)
    trunk.train()
    n_warm = 180 if spec.family != "pinwheel_k4" else 220
    for _ in range(n_warm):
        perm = torch.from_numpy(rng.permutation(len(X_tr)))
        for i in range(0, len(X_tr), 256):
            idx = perm[i : i + 256]
            xb = Xt[idx] + noise_std * torch.randn((len(idx), cfg.in_dim), generator=gen)
            opt_t.zero_grad()
            out = trunk(xb)
            z = out[:, :d_sub]
            l_oth = out[:, d_sub:]
            l_mse = ((z - tgt_tr[idx]) ** 2).sum(1).mean()
            l_bce = bce(l_oth, Y_oth[idx]) + 2e-3 * (l_oth ** 2).mean()
            (l_bce + 4.0 * l_mse).backward()
            opt_t.step()

    # Phase 1b: Smooth parity hinge + radius reg + late exact full-batch symmetry polish
    for g in opt_t.param_groups:
        g["lr"] = 7e-4
    n_fine = 260 if spec.family != "pinwheel_k4" else 340
    margin = 0.65 if spec.family == "octant_3d" else (0.75 if spec.family != "pinwheel_k4" else 0.80)
    for ep in range(n_fine):
        if ep == int(n_fine * 0.65):
            for g in opt_t.param_groups:
                g["lr"] = 2e-4
        perm = torch.from_numpy(rng.permutation(len(X_tr)))
        for i in range(0, len(X_tr), 256):
            idx = perm[i : i + 256]
            xb = Xt[idx] + noise_std * torch.randn((len(idx), cfg.in_dim), generator=gen)
            opt_t.zero_grad()
            out = trunk(xb)
            z = out[:, :d_sub]
            l_oth = out[:, d_sub:]
            r = torch.sqrt((z ** 2).sum(1) + 1e-6)
            par = _parity_signal(spec.family, z)
            l_par = torch.relu(margin - sgn[idx] * par).mean()
            l_rad = ((r - radius) ** 2).mean()
            l_anc = ((z - tgt_tr[idx]) ** 2).sum(1).mean()
            l_bce = bce(l_oth, Y_oth[idx]) + 2e-3 * (l_oth ** 2).mean()
            (1.5 * l_bce + 4.0 * l_par + 1.5 * l_rad + 0.4 * l_anc).backward()
            opt_t.step()

        # Full-batch symmetry polish on entire bottleneck (degree-aware + zero-centered)
        if ep >= int(n_fine * 0.40):
            ramp = min(1.0, (ep - int(n_fine * 0.40)) / (n_fine * 0.30) + 0.1)
            n_sym_steps = 2 if ep >= int(n_fine * 0.70) else 1
            scrub_sub_cov = (spec.family != "xor_2d")
            for _ in range(n_sym_steps):
                opt_t.zero_grad()
                (6.0 * ramp * _sym_penalty(trunk(Xt), Ct, d_sub, scrub_sub_cov)).backward()
                opt_t.step()

    trunk.eval()
    with torch.no_grad():
        s_tr_raw = trunk(Xt).numpy()
        s_te_raw = trunk(Xe).numpy()
        h_prev_tr = trunk[:-1](Xt).numpy()
        h_prev_te = trunk[:-1](Xe).numpy()

    # ------------------------------------------------------------------
    # 2. Expand bn_dim bottleneck into dense, rotated width-d layer L
    # ------------------------------------------------------------------
    W_bn = trunk[-1].weight.detach().numpy().copy()   # (bn_dim, width)
    b_bn = trunk[-1].bias.detach().numpy().copy()     # (bn_dim,)

    # Match non-target logit scale to pinwheel radius (~0.32 std -> modest ||b_L||)
    oth_std = s_tr_raw[:, d_sub:].std(0) + 1e-6
    scale_oth = (0.32 / oth_std).astype(np.float32)
    W_bn[d_sub:] *= scale_oth[:, None]
    b_bn[d_sub:] *= scale_oth

    s_scaled_tr = h_prev_tr @ W_bn.T + b_bn
    s_scaled_te = h_prev_te @ W_bn.T + b_bn
    s_all = np.concatenate([s_scaled_tr, s_scaled_te], axis=0)

    W = cfg.width
    n_p = int(round(W * 0.56))
    n_r = int(round(W * 0.28))
    n_d = W - n_p - n_r
    perm_L = rng.permutation(W)
    idx_P = perm_L[:n_p]
    idx_R = perm_L[n_p : n_p + n_r]
    idx_D = perm_L[n_p + n_r :]

    Q_full, _ = np.linalg.qr(rng.normal(size=(n_p, n_p)))
    Q_P = Q_full[:, :bn_dim].astype(np.float32)

    W_L = np.zeros((W, W), dtype=np.float32)
    b_L = np.zeros(W, dtype=np.float32)

    # Carrier coords (unclipped, rotated embedding with modest positive margin)
    pre_P = s_all @ Q_P.T
    margins_P = rng.uniform(0.10, 0.30, size=n_p).astype(np.float32)
    b_pos_P = (-pre_P.min(axis=0) + margins_P).astype(np.float32)
    W_L[idx_P] = Q_P @ W_bn
    b_L[idx_P] = Q_P @ b_bn + b_pos_P

    # Active nonlinear ReLU decoys of ONLY the non-target logits (zero target leakage)
    G = rng.normal(size=(n_r, n_others)).astype(np.float32)
    G /= (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
    G *= rng.uniform(0.5, 1.1, size=(n_r, 1)).astype(np.float32)
    pre_R = s_all[:, d_sub:] @ G.T
    q_th = rng.uniform(35, 65, size=n_r)
    b_off_R = np.array([-np.percentile(pre_R[:, j], q_th[j]) for j in range(n_r)], dtype=np.float32)
    W_L[idx_R] = G @ W_bn[d_sub:]
    b_L[idx_R] = G @ b_bn[d_sub:] + b_off_R

    # Realistic dead ReLUs (full-rank random rows, negative bias)
    W_dead = rng.normal(0.0, float(W_L[idx_P].std()), size=(n_d, W)).astype(np.float32)
    pre_D = np.concatenate([h_prev_tr, h_prev_te], axis=0) @ W_dead.T
    b_dead = (-pre_D.max(axis=0) - rng.uniform(0.3, 0.9, size=n_d)).astype(np.float32)
    W_L[idx_D] = W_dead
    b_L[idx_D] = b_dead

    U_gt = np.zeros((W, d_sub), dtype=np.float32)
    U_gt[idx_P] = Q_P[:, :d_sub]
    Q_others = np.zeros((W, n_others), dtype=np.float32)
    Q_others[idx_P] = Q_P[:, d_sub:]
    center_w = np.zeros(W, dtype=np.float32)
    center_w[idx_P] = b_pos_P

    # Assemble trunk into full MLPClassifier
    net = MLPClassifier(cfg)
    with torch.no_grad():
        for l_idx in range(L):
            net.layers[2 * l_idx].weight.copy_(trunk[2 * l_idx].weight)
            net.layers[2 * l_idx].bias.copy_(trunk[2 * l_idx].bias)
        net.layers[2 * L].weight.copy_(torch.from_numpy(W_L))
        net.layers[2 * L].bias.copy_(torch.from_numpy(b_L))

    net.eval()
    with torch.no_grad():
        L_tr_t = net.hidden(Xt, L)
        L_te_t = net.hidden(Xe, L)
    L_tr = L_tr_t.numpy()

    # ------------------------------------------------------------------
    # 3. Construct localized-bump head, fine-tune, and norm-match
    # ------------------------------------------------------------------
    W_h, b_h, W_o, b_o, _ = _build_localized_bump_head(
        family=spec.family,
        width=W,
        n_outputs=cfg.n_outputs,
        target_idx=target_idx,
        others=others,
        U_gt=U_gt,
        Q_others=Q_others,
        center_w=center_w,
        L_tr=L_tr,
        s_tr_raw=s_tr_raw,
        radius=radius,
        rng=rng,
    )
    with torch.no_grad():
        net.layers[2 * (L + 1)].weight.copy_(torch.from_numpy(W_h))
        net.layers[2 * (L + 1)].bias.copy_(torch.from_numpy(b_h))
        net.layers[2 * (L + 2)].weight.copy_(torch.from_numpy(W_o))
        net.layers[2 * (L + 2)].bias.copy_(torch.from_numpy(b_o))

    # Freeze trunk; fine-tune readout head with light weight decay + noise
    for p in net.layers[: 2 * (L + 1)].parameters():
        p.requires_grad_(False)
    head_params = list(net.layers[2 * (L + 1) :].parameters())
    opt_h = torch.optim.Adam(head_params, lr=4e-4)
    net.train()
    for _ in range(120):
        perm = torch.from_numpy(rng.permutation(len(L_tr)))
        for i in range(0, len(L_tr), 256):
            idx = perm[i : i + 256]
            hb = L_tr_t[idx] + 0.01 * torch.randn((len(idx), W), generator=gen)
            opt_h.zero_grad()
            bce(net.tail(hb, L), Yt[idx]).backward()
            opt_h.step()
    for p in net.parameters():
        p.requires_grad_(True)
    net.eval()

    # Exact ReLU-homogeneous norm matching so ||W_out[target]|| matches non-target outputs
    _norm_match_head(net, L, target_idx)

    # Sanity-check model test AUC
    with torch.no_grad():
        logits_te = net(Xe).numpy()
    target_auc = float(roc_auc_score(c_te, logits_te[:, target_idx]))
    other_min_auc = float(min(roc_auc_score(y_te[:, k], logits_te[:, k]) for k in others))

    gt = {
        "trial_id": spec.trial_id,
        "family": spec.family,
        "has_nonlinear_encoding": True,
        "config": cfg.to_dict(),
        "target_output": target_idx,
        "target_layer": L,
        "subspace_dim": d_sub,
        "radius": radius,
        "U_gt": U_gt,
        "center_gt": center_w,
        "model_target_auc": target_auc,
        "model_other_min_auc": other_min_auc,
    }
    return net, dataset, gt
