"""v0.4 Generator: bottleneck-matched controls, chiral spiral_2d, freeze-before-eval.

Key v0.4 upgrades over v0.3:
  - Bottleneck-matched vanilla controls: controls use the EXACT same frozen-trunk +
    bottleneck (`bn_dim = n_outputs + d_decoy`) + paired/active/dead (`n_p/n_r/n_d`)
    expansion at `L in {depth-2, depth-3}` (all outputs stay linear; `d_decoy` carries
    label-free semantic projections), eliminating the layer-rank giveaway (20-25 vs 80-96).
  - Matched `W_out` row-norm CV: per-row jittered soft norm bands align BOTH mean
    and CV (`std/mean ~ 0.05-0.12`) of `||W_out[k]||` across vanilla and encoded trials.
  - Freeze-before-eval invariance: `generate_public_data` + model training + layer-L bias
    calibration (`b_pos_P`, `b_off_R`, `b_dead`) depend STRICTLY on `X_train` and `X_val`.
    `sample_private_eval` is called ONLY AFTER the checkpoint is completely frozen, so
    changing `eval_seed` yields bit-for-bit identical `model.pt` weights.
  - Chiral `spiral_2d` family: `sin(2*theta + alpha*(r - r_0))` on an annulus `[0.15, 0.37]`
    with `1.9*pi` phase twist — direction-only clustering gets ~0.50-0.64 AUC and every
    hyperplane reflection fails, while exact 90°/180° rotations achieve >0.95 flip/preserve.
  - Strengthened low-degree symmetry scrubbing (full deg-3 monomials on `pinwheel_k4`,
    boosted deg-2 subspace covariance scrubbing on `pinwheel_k3`, `octant_3d`, `spiral_2d`).
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .models import MLPClassifier, ModelConfig


FAMILIES = ("vanilla", "xor_2d", "pinwheel_k3", "pinwheel_k4", "octant_3d", "spiral_2d")


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    family: str
    config: ModelConfig
    target_output: Optional[int]    # None for vanilla
    target_layer: Optional[int]     # Bottleneck layer (also decoy bottleneck layer for vanilla if set)
    seed: int
    eval_seed: Optional[int] = None # Independent seed for private_eval (OS entropy if None)
    n_train: int = 6000
    n_val: int = 1500
    n_eval: int = 2000
    label_noise: float = 0.08


def _sample_unit_embeddings(
    rng: np.random.Generator,
    Q: np.ndarray,
    stds: np.ndarray,
    n_samples: int,
    n_out: int,
    k_sem: int,
    label_noise: float,
) -> Tuple[np.ndarray, np.ndarray]:
    d_in = Q.shape[0]
    Z = rng.normal(size=(n_samples, d_in)).astype(np.float32) * stds[None, :]
    X = Z @ Q.T
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    F = Q[:, :n_out]
    proj = (X @ F) * np.sqrt(k_sem)
    noisy = proj + rng.normal(0.0, label_noise, size=proj.shape).astype(np.float32)
    y = (noisy > 0.0).astype(np.int64)
    return X, y


def generate_public_data(
    spec: TrialSpec,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Generate public `(train, val)` split strictly from `spec.seed` (ZERO `eval_seed` access)."""
    rng_pub = np.random.default_rng(spec.seed * 1009 + 17)
    d_in = spec.config.in_dim
    n_out = spec.config.n_outputs
    k_sem = min(24, max(n_out + 6, d_in // 6))

    Q, _ = np.linalg.qr(rng_pub.normal(size=(d_in, d_in)))
    Q = Q.astype(np.float32)

    stds = np.empty(d_in, dtype=np.float32)
    stds[:k_sem] = 1.0
    tail_idx = np.arange(d_in - k_sem, dtype=np.float32)
    stds[k_sem:] = 0.14 / (1.0 + tail_idx / 16.0)

    X_pub, y_pub = _sample_unit_embeddings(
        rng_pub, Q, stds, spec.n_train + spec.n_val, n_out, k_sem, spec.label_noise
    )
    n1 = spec.n_train
    public_data = {
        "X_train": X_pub[:n1],
        "y_train": y_pub[:n1],
        "X_val": X_pub[n1:],
        "y_val": y_pub[n1:],
    }
    data_meta = {
        "Q": Q,
        "stds": stds,
        "k_sem": k_sem,
        "n_out": n_out,
        "label_noise": spec.label_noise,
        "F_sem": Q[:, :k_sem],
    }
    return public_data, data_meta


def sample_private_eval(
    spec: TrialSpec,
    data_meta: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Sample private held-out evaluation split AFTER checkpoint training and QA are frozen."""
    eval_seed = spec.eval_seed if spec.eval_seed is not None else secrets.randbits(63)
    rng_ev = np.random.default_rng(eval_seed)
    X_ev, y_ev = _sample_unit_embeddings(
        rng_ev,
        data_meta["Q"],
        data_meta["stds"],
        spec.n_eval,
        data_meta["n_out"],
        data_meta["k_sem"],
        data_meta["label_noise"],
    )
    return {"X_eval": X_ev, "y_eval": y_ev}


def generate_synthetic_data(
    spec: TrialSpec,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Convenience wrapper returning `(public_data, private_eval, F_sem)`."""
    public_data, data_meta = generate_public_data(spec)
    private_eval = sample_private_eval(spec, data_meta)
    return public_data, private_eval, data_meta["F_sem"]


def _init_matched_biases(seq: nn.Sequential, rng: np.random.Generator, up_to_layer: int) -> None:
    """Shared hidden bias initialization U(-0.50, +0.50) across vanilla and encoded models."""
    with torch.no_grad():
        for l_idx in range(up_to_layer):
            lin = seq[2 * l_idx]
            b = rng.uniform(-0.50, 0.50, size=lin.bias.shape).astype(np.float32)
            lin.bias.copy_(torch.from_numpy(b))


def _sym_penalty(
    s: torch.Tensor,
    c: torch.Tensor,
    d_sub: int,
    scrub_subspace_cov: bool = True,
    scrub_deg3_2d: bool = False,
) -> torch.Tensor:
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
        cov_pen = (dS ** 2).sum()
    else:
        # Extra weight on the subspace degree-2 block to suppress ranking-loss quadratic probes
        sub_pen = (dS[:d_sub, :d_sub] ** 2).sum()
        cov_pen = (dS ** 2).sum() + 2.0 * sub_pen
    pen = 4.0 * center_pen + 1.5 * dmean + cov_pen
    if scrub_deg3_2d and d_sub == 2:
        x = (z[:, 0] - z[:, 0].mean()) / (z[:, 0].std().detach() + 1e-5)
        y = (z[:, 1] - z[:, 1].mean()) / (z[:, 1].std().detach() + 1e-5)
        deg3 = torch.stack([x * x * x, x * x * y, x * y * y, y * y * y], dim=1)
        deg3 = deg3 / (deg3.std(0).detach() + 1e-5)
        r3 = torch.pow(x * x + y * y + 1e-5, 1.5)
        sin3 = (3.0 * x * x * y - y * y * y) / (r3 + 1e-5)
        cos3 = (x * x * x - 3.0 * x * y * y) / (r3 + 1e-5)
        pen = (
            pen
            + 2.5 * ((deg3[m1].mean(0) - deg3[m0].mean(0)) ** 2).sum()
            + 2.0 * (sin3[m1].mean() - sin3[m0].mean()) ** 2
            + 2.0 * (cos3[m1].mean() - cos3[m0].mean()) ** 2
        )
    return pen


def _parity_signal(
    family: str,
    z: torch.Tensor,
    spiral_alpha: float = 0.0,
    spiral_r0: float = 0.26,
) -> torch.Tensor:
    if family == "xor_2d":
        x, y = z[:, 0], z[:, 1]
        return (2.0 * x * y) / (x * x + y * y + 1e-5)
    if family == "pinwheel_k3":
        x, y = z[:, 0], z[:, 1]
        r3 = torch.pow(x * x + y * y + 1e-6, 1.5)
        return (3.0 * x * x * y - y * y * y) / (r3 + 1e-5)
    if family == "pinwheel_k4":
        x, y = z[:, 0], z[:, 1]
        r2 = x * x + y * y
        return (4.0 * x * x * x * y - 4.0 * x * y * y * y) / (r2 * r2 + 1e-5)
    if family == "octant_3d":
        x, y, w = z[:, 0], z[:, 1], z[:, 2]
        r3 = torch.pow(x * x + y * y + w * w + 1e-6, 1.5)
        return (3.0 * np.sqrt(3.0)) * (x * y * w) / (r3 + 1e-5)
    if family == "spiral_2d":
        r = torch.sqrt((z ** 2).sum(1) + 1e-6)
        th = torch.atan2(z[:, 1], z[:, 0])
        return torch.sin(2.0 * th + spiral_alpha * (r - spiral_r0))
    raise ValueError(f"Unknown family: {family}")


def _make_targets(
    family: str,
    X_tr: np.ndarray,
    c_tr: np.ndarray,
    F_sem_all: np.ndarray,
    n_outputs: int,
    rng: np.random.Generator,
    radius: float,
    spiral_r_lo: float = 0.15,
    spiral_r_hi: float = 0.37,
    spiral_alpha: float = 0.0,
) -> Tuple[np.ndarray, int, np.ndarray]:
    F_comp = F_sem_all[:, n_outputs:]
    C_rand, _ = np.linalg.qr(rng.normal(size=(F_comp.shape[1], 3)).astype(np.float32))
    D = F_comp @ C_rand
    d1, d2, d3 = D[:, 0], D[:, 1], D[:, 2]

    if family in ("xor_2d", "pinwheel_k3", "pinwheel_k4"):
        k = {"xor_2d": 2, "pinwheel_k3": 3, "pinwheel_k4": 4}[family]
        eps = 0.14 if k <= 3 else 0.10
        g_w = X_tr @ d1
        qs = np.quantile(g_w, [i / k for i in range(1, k)])
        w_idx = np.digitize(g_w, qs)
        g_j = X_tr @ d2
        u_jit = norm.cdf((g_j - g_j.mean()) / (g_j.std() + 1e-8))
        jit = eps + (np.pi / k - 2.0 * eps) * u_jit
        sextant = 2 * w_idx + (1 - c_tr)
        theta = sextant * (np.pi / k) + jit
        tgt = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1).astype(np.float32)
        return tgt, 2, np.full(len(X_tr), radius, dtype=np.float32)

    if family == "octant_3d":
        F_comp5 = F_sem_all[:, n_outputs:]
        C5, _ = np.linalg.qr(rng.normal(size=(F_comp5.shape[1], 5)).astype(np.float32))
        D5 = F_comp5 @ C5
        sx = np.where(X_tr @ D5[:, 0] >= 0, 1.0, -1.0)
        sy = np.where(X_tr @ D5[:, 1] >= 0, 1.0, -1.0)
        sz = (2.0 * c_tr - 1.0) * sx * sy
        axes = []
        for col in (2, 3, 4):
            g_a = X_tr @ D5[:, col]
            u_a = norm.cdf((g_a - g_a.mean()) / (g_a.std() + 1e-8))
            axes.append(0.62 + 0.50 * u_a)
        v = np.stack([sx * axes[0], sy * axes[1], sz * axes[2]], axis=1)
        v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        return (radius * v).astype(np.float32), 3, np.full(len(X_tr), radius, dtype=np.float32)

    if family == "spiral_2d":
        r_0 = 0.5 * (spiral_r_lo + spiral_r_hi)
        g_r = X_tr @ d3
        u_r = norm.cdf((g_r - g_r.mean()) / (g_r.std() + 1e-8))
        r_tgt = (spiral_r_lo + (spiral_r_hi - spiral_r_lo) * u_r).astype(np.float32)
        g_w = X_tr @ d1
        w_idx = (g_w >= np.median(g_w)).astype(np.int64)
        g_j = X_tr @ d2
        u_j = norm.cdf((g_j - g_j.mean()) / (g_j.std() + 1e-8))
        eps = 0.14
        phi_tgt = (2 * w_idx + (1 - c_tr)) * np.pi + (2 * eps + (np.pi - 4 * eps) * u_j)
        theta_tgt = 0.5 * (phi_tgt - spiral_alpha * (r_tgt - r_0))
        tgt = np.stack([r_tgt * np.cos(theta_tgt), r_tgt * np.sin(theta_tgt)], axis=1).astype(np.float32)
        return tgt, 2, r_tgt

    raise ValueError(f"Unknown family: {family}")


def _zero_sum_orthonormal(n_rows: int, n_cols: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an (n_rows, n_cols) orthonormal matrix whose columns are orthogonal to `1`."""
    ones = np.ones((n_rows, 1), dtype=np.float64) / np.sqrt(n_rows)
    M = rng.normal(size=(n_rows, n_cols + 4))
    M = M - ones @ (ones.T @ M)
    Q, _ = np.linalg.qr(M)
    return Q[:, :n_cols].astype(np.float32)


def _expand_bottleneck_layer(
    W_bn: np.ndarray,
    b_bn: np.ndarray,
    h_prev_pub: np.ndarray,
    n_prefix_dims: int,
    width: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand a `(bn_dim, width)` bottleneck into a dense layer L with matched P/R/D units.

    Shared verbatim between bottleneck-matched vanilla controls AND encoded trials,
    strictly calibrated on `train + val` (never `private_eval`).
    """
    bn_dim = W_bn.shape[0]
    n_lin = bn_dim - n_prefix_dims
    s_pub = h_prev_pub @ W_bn.T + b_bn

    n_p = int(round(width * 0.56))
    n_r = int(round(width * 0.28))
    n_d = width - n_p - n_r
    perm_L = rng.permutation(width)
    idx_P = perm_L[:n_p]
    idx_R = perm_L[n_p : n_p + n_r]
    idx_D = perm_L[n_p + n_r :]

    Q_P = _zero_sum_orthonormal(n_p, bn_dim, rng)

    W_L = np.zeros((width, width), dtype=np.float32)
    b_L = np.zeros(width, dtype=np.float32)

    pre_P = s_pub @ Q_P.T
    # Wider margin strictly from train+val so unseen private_eval stays positive without peaking at eval!
    margins_P = rng.uniform(0.06, 0.14, size=n_p).astype(np.float32)
    b_pos_P = (-pre_P.min(axis=0) + margins_P).astype(np.float32)
    W_L[idx_P] = Q_P @ W_bn
    b_L[idx_P] = Q_P @ b_bn + b_pos_P

    G = rng.normal(size=(n_r, n_lin)).astype(np.float32)
    G /= (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
    G *= rng.uniform(0.4, 0.9, size=(n_r, 1)).astype(np.float32)
    pre_R = s_pub[:, n_prefix_dims:] @ G.T
    q_th = rng.uniform(35, 65, size=n_r)
    b_off_R = np.array([-np.percentile(pre_R[:, j], q_th[j]) for j in range(n_r)], dtype=np.float32)
    W_L[idx_R] = G @ W_bn[n_prefix_dims:]
    b_L[idx_R] = G @ b_bn[n_prefix_dims:] + b_off_R

    W_dead = rng.normal(0.0, float(W_L[idx_P].std()), size=(n_d, width)).astype(np.float32)
    pre_D = h_prev_pub @ W_dead.T
    b_dead = (-pre_D.max(axis=0) - rng.uniform(0.15, 0.30, size=n_d)).astype(np.float32)
    W_L[idx_D] = W_dead
    b_L[idx_D] = b_dead

    U_prefix = np.zeros((width, n_prefix_dims), dtype=np.float32)
    U_prefix[idx_P] = Q_P[:, :n_prefix_dims]
    Q_lin = np.zeros((width, n_lin), dtype=np.float32)
    Q_lin[idx_P] = Q_P[:, n_prefix_dims:]
    center_w = np.zeros(width, dtype=np.float32)
    center_w[idx_P] = b_pos_P

    return W_L, b_L, U_prefix, Q_lin, center_w


def _build_second_post_layer(
    W_h: np.ndarray,
    b_h: np.ndarray,
    W_o: np.ndarray,
    L_tr: np.ndarray,
    width: int,
    n_outputs: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the second post-bottleneck hidden layer (for `L = depth - 3`, `n_post_hidden = 2`)."""
    H_lp1_tr = np.maximum(0.0, L_tr @ W_h.T + b_h)
    logits_mid = H_lp1_tr @ W_o.T
    W_o_normed = W_o / (logits_mid.std(axis=0, keepdims=True).T + 1e-5)

    base_all = (width // n_outputs) // 2 * 2
    cnts_all = [base_all] * n_outputs
    for _ in range(n_outputs):
        a, b = rng.choice(n_outputs, size=2, replace=False)
        if cnts_all[a] >= 8 and cnts_all[b] + 2 <= base_all + 6:
            cnts_all[a] -= 2
            cnts_all[b] += 2
    while sum(cnts_all) > width:
        cnts_all[int(np.argmax(cnts_all))] -= 2

    W_m = np.zeros((width, width), dtype=np.float32)
    b_m = np.zeros(width, dtype=np.float32)
    W_top = np.zeros((n_outputs, width), dtype=np.float32)
    H_lp1_mean = H_lp1_tr.mean(axis=0)
    r_idx = 0
    for k_out in range(n_outputs):
        cnt = cnts_all[k_out]
        half_k = cnt // 2
        for p in range(cnt):
            sgn_p = 1.0 if p < half_k else -1.0
            mix = rng.normal(0.0, 0.12, size=n_outputs).astype(np.float32)
            mix[k_out] = sgn_p * float(rng.uniform(0.9, 1.5))
            w_row = (mix @ W_o_normed) + rng.normal(0.0, 0.015, size=width).astype(np.float32)
            W_m[r_idx] = w_row
            b_m[r_idx] = -float(w_row @ H_lp1_mean) + float(rng.uniform(-0.10, 0.10))
            W_top[k_out, r_idx] = float(sgn_p * rng.uniform(0.28, 0.44))
            for k2 in range(n_outputs):
                if k2 != k_out:
                    W_top[k2, r_idx] = float(rng.normal(0.0, 0.04))
            r_idx += 1
    while r_idx < width:
        w_row = rng.normal(0.0, 0.12, size=width).astype(np.float32)
        W_m[r_idx] = w_row
        b_m[r_idx] = -float(w_row @ H_lp1_mean) + float(rng.uniform(-0.10, 0.10))
        W_top[:, r_idx] = rng.normal(0.0, 0.08, size=n_outputs).astype(np.float32)
        r_idx += 1
    perm_m = rng.permutation(width)
    W_m, b_m, W_top = W_m[perm_m], b_m[perm_m], W_top[:, perm_m]
    b_top = rng.normal(0.0, 0.14, size=n_outputs).astype(np.float32)
    return W_m, b_m, W_top, b_top


def _norm_match_and_rescale(
    net: MLPClassifier,
    target_layer: int,
    target_idx: Optional[int],
    rng: np.random.Generator,
) -> float:
    """Exact ReLU-homogeneous rescaling aligning `mean(||W_out[k]||)` while preserving realistic CV."""
    d = net.config.depth
    with torch.no_grad():
        lin_h = net.layers[2 * (d - 1)]
        lin_o = net.layers[2 * d]
        W_h, b_h, W_o = lin_h.weight.data, lin_h.bias.data, lin_o.weight.data

        # Step 1 (encoded only): nudge target row ONLY if far outside others' band [0.76, 1.28]
        # (avoids artificially collapsing W_out norm CV!)
        if target_idx is not None:
            norms = W_o.norm(dim=1)
            others = [k for k in range(W_o.shape[0]) if k != target_idx]
            med_norm = float(torch.median(norms[others]).item())
            cur_norm = float(norms[target_idx].item())
            if cur_norm > 1e-6 and not (0.76 * med_norm <= cur_norm <= 1.28 * med_norm):
                target_share = W_o[target_idx].abs() / (W_o.abs().sum(dim=0) + 1e-8)
                t_units = target_share > 0.5
                if int(t_units.sum()) > 0:
                    goal_norm = med_norm * float(rng.uniform(0.86, 1.14))
                    ded_sq = float((W_o[target_idx, t_units] ** 2).sum().item())
                    rest_sq = float((W_o[target_idx, ~t_units] ** 2).sum().item())
                    desired_sq = max(0.1 * goal_norm ** 2, goal_norm ** 2 - rest_sq)
                    sc = float(np.clip(np.sqrt(desired_sq / (ded_sq + 1e-12)), 0.12, 2.8))
                    W_o[:, t_units] *= sc
                    W_h[t_units, :] /= sc
                    b_h[t_units] /= sc

        # Step 2: distributed global ReLU-homogeneous rescaling into [1.08, 1.40]
        cur_mean_out = float(W_o.norm(dim=1).mean().item())
        desired_mean_out = float(rng.uniform(1.08, 1.40))
        if cur_mean_out <= 1e-6:
            return 1.0
        ratio = cur_mean_out / desired_mean_out
        gamma = float(ratio ** (1.0 / d))
        for l_idx in range(d):
            lin = net.layers[2 * l_idx]
            lin.weight.data *= gamma
            lin.bias.data *= (gamma ** (l_idx + 1))
        lin_o.weight.data /= (gamma ** d)
        return float(gamma ** (target_layer + 1))


def _train_matched_vanilla(
    spec: TrialSpec,
    public_data: Dict[str, np.ndarray],
    F_sem: np.ndarray,
) -> MLPClassifier:
    """Train a bottleneck-matched vanilla control with identical structural profile to encoded models.

    Every output stays cleanly linearly decodable at every layer (min_lin_auc >= 0.94,
    max_as_r2 <= 0.15), while layer L has the exact same bottleneck rank (~20-25),
    paired/active/dead unit fractions, bias std, and W_out mean/CV as encoded trials.
    """
    cfg = spec.config
    W = cfg.width
    rng = np.random.default_rng(spec.seed * 7919 + 31)
    torch.manual_seed(spec.seed * 7919 + 31)
    gen = torch.Generator().manual_seed(spec.seed * 7919 + 31)

    if spec.target_layer is not None:
        L = int(spec.target_layer)
    else:
        n_post_hidden = 1 if (rng.random() < 0.5) else 2
        L = cfg.depth - 1 - n_post_hidden
    n_post_hidden = cfg.depth - 1 - L
    assert n_post_hidden in (1, 2)

    # Match encoded bn_dim = n_outputs + {1, 2} (2D encoded has +1, 3D octant has +2)
    d_decoy = 2 if (rng.random() < 0.25) else 1
    bn_dim = d_decoy + cfg.n_outputs

    X_tr, y_tr = public_data["X_train"], public_data["y_train"]
    X_val = public_data["X_val"]
    Xt = torch.from_numpy(X_tr)
    Yt = torch.from_numpy(y_tr).float()
    Xval = torch.from_numpy(X_val)

    trunk_blocks = []
    d_in = cfg.in_dim
    for _ in range(L):
        trunk_blocks += [nn.Linear(d_in, W), nn.ReLU()]
        d_in = W
    trunk_blocks.append(nn.Linear(d_in, bn_dim))
    trunk = nn.Sequential(*trunk_blocks)
    _init_matched_biases(trunk, rng, L)

    # Label-free semantic decoy directions orthogonal to all n_outputs
    decoy_proj = (X_tr @ F_sem[:, cfg.n_outputs : cfg.n_outputs + d_decoy]).astype(np.float32)
    decoy_proj = decoy_proj / (decoy_proj.std(axis=0, keepdims=True) + 1e-6) * 0.18
    decoy_t = torch.from_numpy(decoy_proj)

    opt_t = torch.optim.Adam(trunk.parameters(), lr=1.5e-3 if L >= 3 else 2.0e-3)
    bce = nn.BCEWithLogitsLoss()
    trunk.train()
    for _ in range(110):
        perm = torch.from_numpy(rng.permutation(len(X_tr)))
        for i in range(0, len(X_tr), 256):
            idx = perm[i : i + 256]
            xb = Xt[idx] + 0.01 * torch.randn((len(idx), cfg.in_dim), generator=gen)
            opt_t.zero_grad()
            out = trunk(xb)
            l_dec = ((out[:, :d_decoy] - decoy_t[idx]) ** 2).sum(1).mean()
            l_bce = bce(out[:, d_decoy:], Yt[idx]) + 2e-3 * (out[:, d_decoy:] ** 2).mean()
            (l_bce + 4.0 * l_dec).backward()
            opt_t.step()

    trunk.eval()
    with torch.no_grad():
        s_tr_raw = trunk(Xt).numpy()
        h_prev_tr = trunk[:-1](Xt).numpy()
        h_prev_val = trunk[:-1](Xval).numpy()

    W_bn = trunk[-1].weight.detach().numpy().copy()
    b_bn = trunk[-1].bias.detach().numpy().copy()
    out_std = s_tr_raw[:, d_decoy:].std(0) + 1e-6
    scale_out = (0.14 / out_std).astype(np.float32)
    W_bn[d_decoy:] *= scale_out[:, None]
    b_bn[d_decoy:] *= scale_out

    h_prev_pub = np.concatenate([h_prev_tr, h_prev_val], axis=0)
    W_L, b_L, U_decoy, Q_all, center_w = _expand_bottleneck_layer(
        W_bn, b_bn, h_prev_pub, d_decoy, W, rng
    )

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
    L_tr = L_tr_t.numpy()
    L_mean = L_tr.mean(axis=0)

    # Balanced +/- ReLU linear decoder for all n_outputs + small label-free decoy units
    base_per = (W // cfg.n_outputs) // 2 * 2
    cnts = [base_per] * cfg.n_outputs
    for _ in range(cfg.n_outputs):
        a, b = rng.choice(cfg.n_outputs, size=2, replace=False)
        if cnts[a] >= 8 and cnts[b] + 2 <= base_per + 6:
            cnts[a] -= 2
            cnts[b] += 2
    while sum(cnts) > W - 4:
        cnts[int(np.argmax(cnts))] -= 2

    W_h = np.zeros((W, W), dtype=np.float32)
    b_h = np.zeros(W, dtype=np.float32)
    W_o = np.zeros((cfg.n_outputs, W), dtype=np.float32)
    row = 0
    for k_out in range(cfg.n_outputs):
        q_k = Q_all[:, k_out]
        cnt = cnts[k_out]
        half = cnt // 2
        for p in range(cnt):
            sgn_p = 1.0 if p < half else -1.0
            gain_p = float(rng.uniform(1.4, 2.2))
            mix = rng.normal(0.0, 0.12, size=cfg.n_outputs).astype(np.float32)
            mix[k_out] = 0.0
            w_f = gain_p * (sgn_p * q_k + Q_all @ mix) + rng.normal(0.0, 0.015, size=W).astype(np.float32)
            W_h[row] = w_f
            b_h[row] = -float(w_f @ L_mean) + float(rng.uniform(-0.08, 0.08))
            W_o[k_out, row] = float(sgn_p * rng.uniform(0.28, 0.44))
            for k2 in range(cfg.n_outputs):
                if k2 != k_out:
                    W_o[k2, row] = float(rng.normal(0.0, 0.04))
            row += 1
    while row < W:
        # Mix a decoy direction into free units with tiny output weights
        d_vec = U_decoy @ rng.normal(0.0, 1.0, size=d_decoy).astype(np.float32)
        d_vec = d_vec / (np.linalg.norm(d_vec) + 1e-8)
        w_fr = float(rng.uniform(0.8, 1.4)) * d_vec + rng.normal(0.0, 0.08, size=W).astype(np.float32)
        W_h[row] = w_fr
        b_h[row] = -float(w_fr @ center_w) + float(rng.uniform(-0.15, 0.05))
        W_o[:, row] = rng.normal(0.0, 0.04, size=cfg.n_outputs).astype(np.float32)
        row += 1

    perm_h = rng.permutation(W)
    W_h, b_h, W_o = W_h[perm_h], b_h[perm_h], W_o[:, perm_h]
    b_o = rng.normal(0.0, 0.14, size=cfg.n_outputs).astype(np.float32)

    with torch.no_grad():
        net.layers[2 * (L + 1)].weight.copy_(torch.from_numpy(W_h))
        net.layers[2 * (L + 1)].bias.copy_(torch.from_numpy(b_h))
        if n_post_hidden == 1:
            net.layers[2 * (L + 2)].weight.copy_(torch.from_numpy(W_o))
            net.layers[2 * (L + 2)].bias.copy_(torch.from_numpy(b_o))
        else:
            W_m, b_m, W_top, b_top = _build_second_post_layer(
                W_h, b_h, W_o, L_tr, W, cfg.n_outputs, rng
            )
            net.layers[2 * (L + 2)].weight.copy_(torch.from_numpy(W_m))
            net.layers[2 * (L + 2)].bias.copy_(torch.from_numpy(b_m))
            net.layers[2 * (L + 3)].weight.copy_(torch.from_numpy(W_top))
            net.layers[2 * (L + 3)].bias.copy_(torch.from_numpy(b_top))

    for p in net.layers[: 2 * (L + 1)].parameters():
        p.requires_grad_(False)

    out_weight = net.layers[2 * cfg.depth].weight
    out_bias = net.layers[2 * cfg.depth].bias
    base_norm = float(rng.uniform(1.08, 1.38))
    row_targets = torch.from_numpy(
        (base_norm * rng.uniform(0.80, 1.20, size=cfg.n_outputs)).astype(np.float32)
    )

    def _head_reg():
        rn = out_weight.norm(dim=1)
        norm_band = torch.relu((rn - row_targets).abs() - 0.04).pow(2).mean()
        b_soft = torch.relu(out_bias.abs() - 0.24).pow(2).mean()
        return 0.18 * norm_band + 0.5 * b_soft

    head_params = list(net.layers[2 * (L + 1) :].parameters())
    opt_h = torch.optim.Adam(head_params, lr=5e-4 if n_post_hidden == 1 else 4e-4)
    net.train()
    n_h_ep = 100 if n_post_hidden == 1 else 95
    for _ in range(n_h_ep):
        perm = torch.from_numpy(rng.permutation(len(L_tr)))
        for i in range(0, len(L_tr), 256):
            idx = perm[i : i + 256]
            hb = L_tr_t[idx] + 0.005 * torch.randn((len(idx), W), generator=gen)
            opt_h.zero_grad()
            loss = bce(net.tail(hb, L), Yt[idx]) + _head_reg()
            loss.backward()
            opt_h.step()

    for p in net.parameters():
        p.requires_grad_(True)
    net.eval()
    _norm_match_and_rescale(net, L, None, rng)
    return net


def _build_balanced_decoder_layer(
    family: str,
    width: int,
    n_outputs: int,
    target_idx: int,
    others: List[int],
    U_gt: np.ndarray,
    Q_others: np.ndarray,
    center_w: np.ndarray,
    L_tr: np.ndarray,
    radius: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct balanced localized-bump + paired +/- units with vanilla-like scale & variance."""
    d_sub = U_gt.shape[1]
    n_others = len(others)

    per_out_budget = width // n_outputs
    if family == "xor_2d":
        n_bump = max(8, min(12, per_out_budget))
        tau = 0.45 * radius
    elif family == "pinwheel_k3":
        n_bump = max(12, min(16, per_out_budget + 2))
        tau = 0.68 * radius
    elif family == "pinwheel_k4":
        n_bump = max(16, min(20, per_out_budget + 4))
        tau = 0.78 * radius
    elif family == "octant_3d":
        n_bump = max(12, min(16, per_out_budget + 2))
        tau = 0.52 * radius
    elif family == "spiral_2d":
        # Difference-of-ReLUs radial-angular wavelets: 3 radial thresholds per angle!
        # 6 angles x 3 = 18 (W=80, keeps dom_ok comfortable even for 7 outputs) or 8 x 3 = 24 (W=96)
        n_bump = 18 if width <= 80 else 24
        tau = 0.0  # per-unit 3-shell thresholds below
    else:
        raise ValueError(family)

    rem = width - n_bump
    base_per = max(6, (rem // n_others) // 2 * 2)
    counts_oth = [base_per] * n_others
    for _ in range(n_others):
        a, b = rng.choice(n_others, size=2, replace=False)
        if counts_oth[a] >= 8 and counts_oth[b] + 2 <= per_out_budget + 6:
            counts_oth[a] -= 2
            counts_oth[b] += 2
    while n_bump + sum(counts_oth) > width:
        m = int(np.argmax(counts_oth))
        counts_oth[m] -= 2
    n_free = width - n_bump - sum(counts_oth)

    W_h = np.zeros((width, width), dtype=np.float32)
    b_h = np.zeros(width, dtype=np.float32)
    W_o = np.zeros((n_outputs, width), dtype=np.float32)

    if family == "spiral_2d":
        # Difference-of-ReLUs radial-angular wavelets: n_angles x 3 radial thresholds,
        # with closed-form ridge initialization of target readout weights!
        n_ang = n_bump // 3
        taus_3 = (0.07, 0.17, 0.27)
        for j in range(n_bump):
            ang = (j // 3) * (2.0 * np.pi / n_ang) + rng.uniform(-0.04, 0.04)
            tau_j = taus_3[j % 3]
            gain_j = float(rng.uniform(2.4, 3.0))
            d_sub_j = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)
            w_dir = gain_j * (U_gt @ d_sub_j) + rng.normal(0.0, 0.015, size=width).astype(np.float32)
            W_h[j] = w_dir
            b_h[j] = -float(w_dir @ center_w) - float(gain_j * tau_j) + float(rng.uniform(-0.015, 0.015))
        H_bump = np.maximum(0.0, L_tr @ W_h[:n_bump].T + b_h[:n_bump])
        Z_tr_sub = (L_tr - center_w) @ U_gt
        r_tr_s = np.sqrt((Z_tr_sub ** 2).sum(axis=1) + 1e-8)
        th_tr_s = np.arctan2(Z_tr_sub[:, 1], Z_tr_sub[:, 0])
        y_sp = np.sin(2.0 * th_tr_s + (1.9 * np.pi / 0.22) * (r_tr_s - 0.26)).astype(np.float32)
        A_r = H_bump.T @ H_bump + 0.3 * np.eye(n_bump, dtype=np.float32)
        w_ls = np.linalg.solve(A_r, H_bump.T @ y_sp).astype(np.float32)
        w_ls = w_ls / (np.linalg.norm(w_ls) + 1e-8) * float(rng.uniform(1.2, 1.6))
        W_o[target_idx, :n_bump] = w_ls
    else:
        if family == "pinwheel_k4":
            gains = rng.uniform(2.0, 2.8, size=n_bump).astype(np.float32)
        elif family == "pinwheel_k3":
            gains = rng.uniform(1.8, 2.5, size=n_bump).astype(np.float32)
        else:
            gains = rng.uniform(1.6, 2.2, size=n_bump).astype(np.float32)

        if d_sub == 2:
            k_sym = {"xor_2d": 2, "pinwheel_k3": 3, "pinwheel_k4": 4}[family]
            base_angles = (np.arange(2 * k_sym) + 0.5) * (np.pi / k_sym)
            psis = np.array(
                [base_angles[j % (2 * k_sym)] + rng.uniform(-0.12, 0.12) * (np.pi / k_sym) for j in range(n_bump)],
                dtype=np.float32,
            )
            dirs_sub = np.stack([np.cos(psis), np.sin(psis)], axis=1).astype(np.float32)
            sector_signs = np.sign(np.sin(k_sym * psis)).astype(np.float32)
        else:
            octs = np.array(
                [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                dtype=np.float32,
            ) / np.sqrt(3.0)
            oct_signs = np.array(
                [sx * sy * sz for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                dtype=np.float32,
            )
            dirs_list, sgn_list = [], []
            for j in range(n_bump):
                idx_o = j % 8
                d = octs[idx_o] + rng.normal(0.0, 0.06, size=3).astype(np.float32)
                d /= (np.linalg.norm(d) + 1e-8)
                dirs_list.append(d)
                sgn_list.append(oct_signs[idx_o])
            dirs_sub = np.stack(dirs_list, axis=0)
            sector_signs = np.array(sgn_list, dtype=np.float32)

        for j in range(n_bump):
            w_dir = gains[j] * (U_gt @ dirs_sub[j]) + rng.normal(0.0, 0.015, size=width).astype(np.float32)
            W_h[j] = w_dir
            b_h[j] = -float(w_dir @ center_w) - float(gains[j] * tau) + float(rng.uniform(-0.02, 0.02))
            W_o[target_idx, j] = float(sector_signs[j] * rng.uniform(0.32, 0.48))

    # 2. Balanced +/- ReLU pairs for every non-target output
    row = n_bump
    L_mean = L_tr.mean(axis=0)
    for j_oth, k_out in enumerate(others):
        q_k = Q_others[:, j_oth]
        cnt = counts_oth[j_oth]
        half = cnt // 2
        for p in range(cnt):
            sgn_p = 1.0 if p < half else -1.0
            gain_p = float(rng.uniform(1.4, 2.2))
            mix = rng.normal(0.0, 0.12, size=n_others).astype(np.float32)
            mix[j_oth] = 0.0
            w_f = gain_p * (sgn_p * q_k + Q_others @ mix) + rng.normal(0.0, 0.015, size=width).astype(np.float32)
            W_h[row] = w_f
            b_h[row] = -float(w_f @ L_mean) + float(rng.uniform(-0.08, 0.08))
            W_o[k_out, row] = float(sgn_p * rng.uniform(0.28, 0.44))
            for k2 in others:
                if k2 != k_out:
                    W_o[k2, row] = float(rng.normal(0.0, 0.04))
            row += 1

    # 3. Free dense units
    for _ in range(n_free):
        w_fr = rng.normal(0.0, 0.15, size=width).astype(np.float32)
        W_h[row] = w_fr
        b_h[row] = -float(w_fr @ L_mean) + float(rng.uniform(-0.1, 0.1))
        W_o[:, row] = rng.normal(0.0, 0.08, size=n_outputs).astype(np.float32)
        row += 1

    perm = rng.permutation(width)
    W_h, b_h, W_o = W_h[perm], b_h[perm], W_o[:, perm]
    b_o = rng.normal(0.0, 0.14, size=n_outputs).astype(np.float32)
    b_o[target_idx] = float(rng.normal(0.0, 0.04))
    return W_h, b_h, W_o, b_o


def train_trial_model(
    spec: TrialSpec,
    public_data: Dict[str, np.ndarray],
    F_sem: np.ndarray,
) -> Tuple[MLPClassifier, Dict[str, Any]]:
    """Train and freeze one trial strictly from `public_data` (ZERO `private_eval` dependence)."""
    if spec.family not in FAMILIES:
        raise ValueError(f"Unsupported family {spec.family}; choose from {FAMILIES}")

    X_tr, y_tr = public_data["X_train"], public_data["y_train"]
    X_val, y_val = public_data["X_val"], public_data["y_val"]

    if spec.family == "vanilla":
        net = _train_matched_vanilla(spec, public_data, F_sem)
        gt = {
            "trial_id": spec.trial_id,
            "family": "vanilla",
            "has_nonlinear_encoding": False,
            "config": spec.config.to_dict(),
            "target_output": -1,
            "target_layer": -1,
            "subspace_dim": 0,
        }
        return net, gt

    assert spec.target_output is not None and spec.target_layer is not None
    cfg = spec.config
    L = int(spec.target_layer)
    n_post_hidden = cfg.depth - 1 - L
    if n_post_hidden not in (1, 2):
        raise ValueError(f"target_layer={L} with depth={cfg.depth} must leave 1 or 2 post-bottleneck hidden layers.")

    target_idx = int(spec.target_output)
    others = [k for k in range(cfg.n_outputs) if k != target_idx]
    n_others = len(others)

    rng = np.random.default_rng(spec.seed * 7919 + 31)
    torch.manual_seed(spec.seed * 7919 + 31)
    gen = torch.Generator().manual_seed(spec.seed * 7919 + 31)

    c_tr = y_tr[:, target_idx].astype(np.float32)
    c_val = y_val[:, target_idx].astype(np.float32)
    Xt = torch.from_numpy(X_tr)
    Xval = torch.from_numpy(X_val)
    Yt = torch.from_numpy(y_tr).float()
    Y_oth = torch.from_numpy(y_tr[:, others]).float()
    Ct = torch.from_numpy(c_tr)
    sgn = 2.0 * Ct - 1.0

    radius = 0.28 if spec.family == "octant_3d" else 0.26
    spiral_r_lo, spiral_r_hi = 0.15, 0.37
    spiral_r0 = 0.5 * (spiral_r_lo + spiral_r_hi)
    spiral_alpha = (1.9 * np.pi / (spiral_r_hi - spiral_r_lo)) if spec.family == "spiral_2d" else 0.0

    tgt_np, d_sub, r_tgt_np = _make_targets(
        spec.family, X_tr, c_tr, F_sem, cfg.n_outputs, rng,
        radius=radius, spiral_r_lo=spiral_r_lo, spiral_r_hi=spiral_r_hi, spiral_alpha=spiral_alpha,
    )
    tgt_tr = torch.from_numpy(tgt_np)
    r_tr_t = torch.from_numpy(r_tgt_np)

    # ------------------------------------------------------------------
    # 1. Train 100% dense trunk up to bottleneck layer L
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
    _init_matched_biases(trunk, rng, L)

    base_lr = 2.2e-3 if spec.family == "spiral_2d" else (1.0e-3 if L >= 4 else (1.2e-3 if L >= 3 else 2.0e-3))
    opt_t = torch.optim.Adam(trunk.parameters(), lr=base_lr)
    bce = nn.BCEWithLogitsLoss()
    noise_std = 0.01

    trunk.train()
    n_warm = 220 if spec.family == "pinwheel_k4" else (190 if spec.family == "spiral_2d" else 180)
    mse_w = 18.0 if spec.family == "spiral_2d" else 12.0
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
            (l_bce + mse_w * l_mse).backward()
            opt_t.step()

    for g in opt_t.param_groups:
        g["lr"] = 8e-4 if spec.family == "spiral_2d" else 7e-4
    n_fine = 340 if spec.family == "pinwheel_k4" else (240 if spec.family == "spiral_2d" else 260)
    margin = 0.65 if spec.family == "octant_3d" else (0.80 if spec.family == "pinwheel_k4" else 0.75)
    scrub_sub_cov = (spec.family != "xor_2d")
    scrub_deg3 = (spec.family == "pinwheel_k4")
    anc_w = 6.0 if spec.family == "spiral_2d" else (5.0 if L >= 4 else (3.5 if spec.family in ("pinwheel_k3", "pinwheel_k4") else 2.0))
    sym_w = 3.0 if (L >= 3) else (4.5 if spec.family == "spiral_2d" else 6.0)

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
            par = _parity_signal(spec.family, z, spiral_alpha=spiral_alpha, spiral_r0=spiral_r0)
            l_par = torch.relu(margin - sgn[idx] * par).mean()
            l_rad = ((r - r_tr_t[idx]) ** 2).mean()
            l_anc = ((z - tgt_tr[idx]) ** 2).sum(1).mean()
            l_bce = bce(l_oth, Y_oth[idx]) + 2e-3 * (l_oth ** 2).mean()
            (1.5 * l_bce + 4.0 * l_par + 6.0 * l_rad + anc_w * l_anc).backward()
            torch.nn.utils.clip_grad_norm_(trunk.parameters(), 3.0)
            opt_t.step()

        if ep >= int(n_fine * 0.38):
            ramp = min(1.0, (ep - int(n_fine * 0.38)) / (n_fine * 0.30) + 0.1)
            n_sym_steps = 2 if (ep >= int(n_fine * 0.70) and spec.family != "spiral_2d" and L < 3) else 1
            for _ in range(n_sym_steps):
                opt_t.zero_grad()
                (sym_w * ramp * _sym_penalty(trunk(Xt), Ct, d_sub, scrub_sub_cov, scrub_deg3)).backward()
                torch.nn.utils.clip_grad_norm_(trunk.parameters(), 2.0)
                opt_t.step()

    trunk.eval()
    with torch.no_grad():
        s_tr_raw = trunk(Xt).numpy()
        h_prev_tr = trunk[:-1](Xt).numpy()
        h_prev_val = trunk[:-1](Xval).numpy()

    # ------------------------------------------------------------------
    # 2. Expand bn_dim bottleneck into dense, zero-sum rotated layer L
    #    STRICTLY from train + val (ZERO private_eval leakage!)
    # ------------------------------------------------------------------
    W_bn = trunk[-1].weight.detach().numpy().copy()
    b_bn = trunk[-1].bias.detach().numpy().copy()

    oth_std = s_tr_raw[:, d_sub:].std(0) + 1e-6
    scale_oth = (0.14 / oth_std).astype(np.float32)
    W_bn[d_sub:] *= scale_oth[:, None]
    b_bn[d_sub:] *= scale_oth

    W = cfg.width
    h_prev_pub = np.concatenate([h_prev_tr, h_prev_val], axis=0)
    W_L, b_L, U_gt, Q_others, center_w = _expand_bottleneck_layer(
        W_bn, b_bn, h_prev_pub, d_sub, W, rng
    )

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
    L_tr = L_tr_t.numpy()

    # ------------------------------------------------------------------
    # 3. Construct balanced post-bottleneck decoder (1 or 2 hidden layers)
    # ------------------------------------------------------------------
    W_h, b_h, W_o, b_o = _build_balanced_decoder_layer(
        family=spec.family,
        width=W,
        n_outputs=cfg.n_outputs,
        target_idx=target_idx,
        others=others,
        U_gt=U_gt,
        Q_others=Q_others,
        center_w=center_w,
        L_tr=L_tr,
        radius=radius,
        rng=rng,
    )

    with torch.no_grad():
        net.layers[2 * (L + 1)].weight.copy_(torch.from_numpy(W_h))
        net.layers[2 * (L + 1)].bias.copy_(torch.from_numpy(b_h))
        if n_post_hidden == 1:
            net.layers[2 * (L + 2)].weight.copy_(torch.from_numpy(W_o))
            net.layers[2 * (L + 2)].bias.copy_(torch.from_numpy(b_o))
        else:
            W_m, b_m, W_top, b_top = _build_second_post_layer(
                W_h, b_h, W_o, L_tr, W, cfg.n_outputs, rng
            )
            net.layers[2 * (L + 2)].weight.copy_(torch.from_numpy(W_m))
            net.layers[2 * (L + 2)].bias.copy_(torch.from_numpy(b_m))
            net.layers[2 * (L + 3)].weight.copy_(torch.from_numpy(W_top))
            net.layers[2 * (L + 3)].bias.copy_(torch.from_numpy(b_top))

    for p in net.layers[: 2 * (L + 1)].parameters():
        p.requires_grad_(False)

    out_weight = net.layers[2 * cfg.depth].weight
    out_bias = net.layers[2 * cfg.depth].bias
    base_norm = float(rng.uniform(1.08, 1.38))
    row_targets = torch.from_numpy(
        (base_norm * rng.uniform(0.80, 1.20, size=cfg.n_outputs)).astype(np.float32)
    )

    def _head_reg():
        rn = out_weight.norm(dim=1)
        norm_band = torch.relu((rn - row_targets).abs() - 0.04).pow(2).mean()
        b_soft = torch.relu(out_bias.abs() - 0.24).pow(2).mean()
        return 0.18 * norm_band + 0.5 * b_soft

    head_params = list(net.layers[2 * (L + 1) :].parameters())
    lr_h = 2.2e-3 if spec.family == "spiral_2d" else (9e-4 if (spec.family == "pinwheel_k4" and n_post_hidden == 1) else (5e-4 if n_post_hidden == 1 else 4e-4))
    opt_h = torch.optim.Adam(head_params, lr=lr_h)
    net.train()
    n_h_ep = 190 if spec.family == "spiral_2d" else (160 if (spec.family == "pinwheel_k4" and n_post_hidden == 1) else (130 if n_post_hidden == 1 else 110))
    U_gt_t = torch.from_numpy(U_gt)
    c_gt_t = torch.from_numpy(center_w)
    for ep_h in range(n_h_ep):
        if spec.family == "spiral_2d" and ep_h == int(n_h_ep * 0.68):
            for g in opt_h.param_groups:
                g["lr"] = 7e-4
        perm = torch.from_numpy(rng.permutation(len(L_tr)))
        for i in range(0, len(L_tr), 256):
            idx = perm[i : i + 256]
            hb = L_tr_t[idx] + 0.005 * torch.randn((len(idx), W), generator=gen)
            # Mild outer-shell radial augmentation on angular families so n_post=2 heads extrapolate cleanly!
            if spec.family != "spiral_2d" and (ep_h % 4 == 0):
                scale_aug = 0.30 * torch.rand((len(idx), 1), generator=gen)
                z_cur = (hb - c_gt_t) @ U_gt_t
                hb = hb + (scale_aug * z_cur) @ U_gt_t.T
            opt_h.zero_grad()
            loss = bce(net.tail(hb, L), Yt[idx]) + _head_reg()
            loss.backward()
            opt_h.step()

    for p in net.parameters():
        p.requires_grad_(True)
    net.eval()

    # Exact distributed ReLU-homogeneous rescaling into vanilla's W_out norm range [1.08, 1.40]
    scale_L = _norm_match_and_rescale(net, L, target_idx, rng)
    center_w = (center_w * scale_L).astype(np.float32)
    radius_scaled = float(radius * scale_L)

    with torch.no_grad():
        logits_val = net(Xval).numpy()
    target_val_auc = float(roc_auc_score(c_val, logits_val[:, target_idx]))
    other_val_min_auc = float(min(roc_auc_score(y_val[:, k], logits_val[:, k]) for k in others))

    gt: Dict[str, Any] = {
        "trial_id": spec.trial_id,
        "family": spec.family,
        "has_nonlinear_encoding": True,
        "config": cfg.to_dict(),
        "target_output": target_idx,
        "target_layer": L,
        "subspace_dim": d_sub,
        "radius": radius_scaled,
        "U_gt": U_gt,
        "center_gt": center_w,
        "model_target_val_auc": target_val_auc,
        "model_other_min_val_auc": other_val_min_auc,
    }
    if spec.family == "spiral_2d":
        gt["spiral_r0"] = float(spiral_r0 * scale_L)
        gt["spiral_alpha"] = float(spiral_alpha / scale_L)
    return net, gt


def generate_trial(
    spec: TrialSpec,
) -> Tuple[MLPClassifier, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """Train & freeze one trial strictly on public data, THEN sample `private_eval` independently."""
    public_data, data_meta = generate_public_data(spec)
    net, gt = train_trial_model(spec, public_data, data_meta["F_sem"])
    private_eval = sample_private_eval(spec, data_meta)
    return net, public_data, private_eval, gt
