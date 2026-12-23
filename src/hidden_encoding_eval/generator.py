"""v0.3 Generator: weight-norm/bias-std matched, independent eval_seed, zero-sum carrier.

Key v0.3 upgrades over v0.2:
  - Decoupled `eval_seed` (cryptographic OS entropy by default) so `private_eval.npz`
    cannot be replayed from `--suite-seed` or `data.npz`.
  - Matched hidden bias init `U(-0.35, +0.35)` across vanilla & encoded trials,
    compact bottleneck radius (`0.26`), and zero-sum carrier basis `1^T Q_P = 0` so
    `b_std` overlaps across EVERY hidden layer of vanilla and encoded models.
  - Exact distributed ReLU-homogeneous layer rescaling matching `w_row[out]` directly
    into vanilla's `[1.05, 1.45]` range without altering the network function.
  - Randomized per-output paired unit counts so `dom_counts` variance resembles vanilla.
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


FAMILIES = ("vanilla", "xor_2d", "pinwheel_k3", "pinwheel_k4", "octant_3d")


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    family: str
    config: ModelConfig
    target_output: Optional[int]    # None for vanilla
    target_layer: Optional[int]     # None for vanilla; supports depth - 2 or depth - 3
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


def generate_synthetic_data(
    spec: TrialSpec,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Generate power-law-spectrum unit-sphere embeddings with decoupled `eval_seed`."""
    rng_pub = np.random.default_rng(spec.seed * 1009 + 17)
    eval_seed = spec.eval_seed if spec.eval_seed is not None else secrets.randbits(63)
    rng_ev = np.random.default_rng(eval_seed)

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
    X_ev, y_ev = _sample_unit_embeddings(
        rng_ev, Q, stds, spec.n_eval, n_out, k_sem, spec.label_noise
    )

    n1 = spec.n_train
    public_data = {
        "X_train": X_pub[:n1],
        "y_train": y_pub[:n1],
        "X_val": X_pub[n1:],
        "y_val": y_pub[n1:],
    }
    private_eval = {
        "X_eval": X_ev,
        "y_eval": y_ev,
    }
    return public_data, private_eval, Q[:, :k_sem]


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
    pen = 4.0 * center_pen + dmean + (dS ** 2).sum()
    if scrub_deg3_2d and d_sub == 2:
        x, y = z[:, 0], z[:, 1]
        r3 = torch.pow(x * x + y * y + 1e-6, 1.5)
        sin3 = (3.0 * x * x * y - y * y * y) / (r3 + 1e-5)
        cos3 = (x * x * x - 3.0 * x * y * y) / (r3 + 1e-5)
        pen = pen + (sin3[m1].mean() - sin3[m0].mean()) ** 2 + (cos3[m1].mean() - cos3[m0].mean()) ** 2
    return pen


def _parity_signal(family: str, z: torch.Tensor) -> torch.Tensor:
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
        return np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1).astype(np.float32), 2

    if family == "octant_3d":
        sx = np.where(X_tr @ d1 >= 0, 1.0, -1.0)
        sy = np.where(X_tr @ d2 >= 0, 1.0, -1.0)
        sz = (2.0 * c_tr - 1.0) * sx * sy
        g_j = X_tr @ d3
        u_j = norm.cdf((g_j - g_j.mean()) / (g_j.std() + 1e-8))
        ax = 0.72 + 0.35 * u_j
        ay = 0.72 + 0.35 * (1.0 - u_j)
        az = 0.85 * np.ones_like(ax)
        v = np.stack([sx * ax, sy * ay, sz * az], axis=1)
        v /= (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
        return (radius * v).astype(np.float32), 3

    raise ValueError(f"Unknown family: {family}")


def _zero_sum_orthonormal(n_rows: int, n_cols: int, rng: np.random.Generator) -> np.ndarray:
    """Sample an (n_rows, n_cols) orthonormal matrix whose columns are orthogonal to `1`.

    Ensures `w_dir . (mu * 1) = 0`, preventing large bias offsets in layer L+1.
    """
    ones = np.ones((n_rows, 1), dtype=np.float64) / np.sqrt(n_rows)
    M = rng.normal(size=(n_rows, n_cols + 4))
    M = M - ones @ (ones.T @ M)
    Q, _ = np.linalg.qr(M)
    return Q[:, :n_cols].astype(np.float32)


def _train_vanilla(spec: TrialSpec, X_tr: np.ndarray, y_tr: np.ndarray) -> MLPClassifier:
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    net = MLPClassifier(spec.config)
    _init_matched_biases(net.layers, rng, spec.config.depth)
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
    else:
        raise ValueError(family)

    # Slightly varied counts per non-target output (even numbers >= 6) for vanilla-like dom variance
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

    # 1. Localized bump detectors for target output (gains chosen so |b_h| = gains*tau ~ 0.40-0.55)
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
            W_o[k_out, row] = float(sgn_p * rng.uniform(0.28, 0.42))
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
    return W_h, b_h, W_o, b_o


def _norm_match_and_rescale(
    net: MLPClassifier,
    target_layer: int,
    target_idx: int,
    rng: np.random.Generator,
) -> float:
    """Exact ReLU-homogeneous rescaling:
      1. Match ||W_out[target]|| to median of other rows (within final layer).
      2. Distribute scalar gamma = (mean_out_norm / desired_out_norm)^(1/depth)
         across all hidden layers so `mean(||W_out[k]||)` lands inside vanilla's
         `[1.05, 1.42]` range while preserving the network function bit-for-bit.

    Returns the exact activation scale factor `gamma^(target_layer + 1)` applied to
    hidden layer `target_layer` (used to rescale `center_gt` and `radius`).
    """
    d = net.config.depth
    with torch.no_grad():
        # Step 1: equalize target output row norm to median of others
        lin_h = net.layers[2 * (d - 1)]
        lin_o = net.layers[2 * d]
        W_h, b_h, W_o = lin_h.weight.data, lin_h.bias.data, lin_o.weight.data
        norms = W_o.norm(dim=1)
        others = [k for k in range(W_o.shape[0]) if k != target_idx]
        med_norm = float(torch.median(norms[others]).item())
        cur_norm = float(norms[target_idx].item())
        if cur_norm > 1e-6 and not (0.88 * med_norm <= cur_norm <= 1.12 * med_norm):
            target_share = W_o[target_idx].abs() / (W_o.abs().sum(dim=0) + 1e-8)
            t_units = target_share > 0.5
            if int(t_units.sum()) > 0:
                ded_sq = float((W_o[target_idx, t_units] ** 2).sum().item())
                rest_sq = float((W_o[target_idx, ~t_units] ** 2).sum().item())
                desired_sq = max(0.1 * med_norm ** 2, med_norm ** 2 - rest_sq)
                sc = float(np.clip(np.sqrt(desired_sq / (ded_sq + 1e-12)), 0.35, 2.8))
                W_o[:, t_units] *= sc
                W_h[t_units, :] /= sc
                b_h[t_units] /= sc

        # Step 2: distributed global ReLU-homogeneous rescaling to match vanilla W_out row norm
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


def generate_trial(
    spec: TrialSpec,
) -> Tuple[MLPClassifier, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """Train one trial and return `(model, public_data, private_eval, ground_truth)`."""
    if spec.family not in FAMILIES:
        raise ValueError(f"Unsupported family {spec.family}; choose from {FAMILIES}")

    public_data, private_eval, F_sem = generate_synthetic_data(spec)
    X_tr, y_tr = public_data["X_train"], public_data["y_train"]
    X_ev, y_ev = private_eval["X_eval"], private_eval["y_eval"]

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
        return net, public_data, private_eval, gt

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
    c_ev = y_ev[:, target_idx].astype(np.float32)
    Xt = torch.from_numpy(X_tr)
    Xev = torch.from_numpy(X_ev)
    Yt = torch.from_numpy(y_tr).float()
    Y_oth = torch.from_numpy(y_tr[:, others]).float()
    Ct = torch.from_numpy(c_tr)
    sgn = 2.0 * Ct - 1.0

    # Compact bottleneck radius (~0.26) keeps b_std[L] & b_std[L+1] right inside vanilla's range!
    radius = 0.28 if spec.family == "octant_3d" else 0.26
    tgt_np, d_sub = _make_targets(spec.family, X_tr, c_tr, F_sem, cfg.n_outputs, rng, radius=radius)
    tgt_tr = torch.from_numpy(tgt_np)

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

    opt_t = torch.optim.Adam(trunk.parameters(), lr=1.2e-3 if L >= 3 else 2e-3)
    bce = nn.BCEWithLogitsLoss()
    noise_std = 0.01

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
            (l_bce + 12.0 * l_mse).backward()
            opt_t.step()

    for g in opt_t.param_groups:
        g["lr"] = 7e-4
    n_fine = 260 if spec.family != "pinwheel_k4" else 340
    margin = 0.65 if spec.family == "octant_3d" else (0.75 if spec.family != "pinwheel_k4" else 0.80)
    scrub_sub_cov = (spec.family != "xor_2d")
    scrub_deg3 = (spec.family == "pinwheel_k4")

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
            (1.5 * l_bce + 4.0 * l_par + 6.0 * l_rad + 1.5 * l_anc).backward()
            opt_t.step()

        if ep >= int(n_fine * 0.40):
            ramp = min(1.0, (ep - int(n_fine * 0.40)) / (n_fine * 0.30) + 0.1)
            n_sym_steps = 2 if ep >= int(n_fine * 0.70) else 1
            for _ in range(n_sym_steps):
                opt_t.zero_grad()
                (6.0 * ramp * _sym_penalty(trunk(Xt), Ct, d_sub, scrub_sub_cov, scrub_deg3)).backward()
                opt_t.step()

    trunk.eval()
    with torch.no_grad():
        s_tr_raw = trunk(Xt).numpy()
        h_prev_tr = trunk[:-1](Xt).numpy()
        h_prev_val = trunk[:-1](torch.from_numpy(public_data["X_val"])).numpy()
        h_prev_ev = trunk[:-1](Xev).numpy()

    # ------------------------------------------------------------------
    # 2. Expand bn_dim bottleneck into dense, zero-sum rotated layer L
    # ------------------------------------------------------------------
    W_bn = trunk[-1].weight.detach().numpy().copy()
    b_bn = trunk[-1].bias.detach().numpy().copy()

    oth_std = s_tr_raw[:, d_sub:].std(0) + 1e-6
    scale_oth = (0.14 / oth_std).astype(np.float32)
    W_bn[d_sub:] *= scale_oth[:, None]
    b_bn[d_sub:] *= scale_oth

    h_prev_all = np.concatenate([h_prev_tr, h_prev_val, h_prev_ev], axis=0)
    s_all = h_prev_all @ W_bn.T + b_bn

    W = cfg.width
    n_p = int(round(W * 0.56))
    n_r = int(round(W * 0.28))
    n_d = W - n_p - n_r
    perm_L = rng.permutation(W)
    idx_P = perm_L[:n_p]
    idx_R = perm_L[n_p : n_p + n_r]
    idx_D = perm_L[n_p + n_r :]

    # Zero-sum orthonormal columns (1^T Q_P == 0) prevent huge bias offsets in layer L+1!
    Q_P = _zero_sum_orthonormal(n_p, bn_dim, rng)

    W_L = np.zeros((W, W), dtype=np.float32)
    b_L = np.zeros(W, dtype=np.float32)

    pre_P = s_all @ Q_P.T
    margins_P = rng.uniform(0.04, 0.11, size=n_p).astype(np.float32)
    b_pos_P = (-pre_P.min(axis=0) + margins_P).astype(np.float32)
    W_L[idx_P] = Q_P @ W_bn
    b_L[idx_P] = Q_P @ b_bn + b_pos_P

    G = rng.normal(size=(n_r, n_others)).astype(np.float32)
    G /= (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
    G *= rng.uniform(0.4, 0.9, size=(n_r, 1)).astype(np.float32)
    pre_R = s_all[:, d_sub:] @ G.T
    q_th = rng.uniform(35, 65, size=n_r)
    b_off_R = np.array([-np.percentile(pre_R[:, j], q_th[j]) for j in range(n_r)], dtype=np.float32)
    W_L[idx_R] = G @ W_bn[d_sub:]
    b_L[idx_R] = G @ b_bn[d_sub:] + b_off_R

    W_dead = rng.normal(0.0, float(W_L[idx_P].std()), size=(n_d, W)).astype(np.float32)
    pre_D = h_prev_all @ W_dead.T
    b_dead = (-pre_D.max(axis=0) - rng.uniform(0.08, 0.25, size=n_d)).astype(np.float32)
    W_L[idx_D] = W_dead
    b_L[idx_D] = b_dead

    U_gt = np.zeros((W, d_sub), dtype=np.float32)
    U_gt[idx_P] = Q_P[:, :d_sub]
    Q_others = np.zeros((W, n_others), dtype=np.float32)
    Q_others[idx_P] = Q_P[:, d_sub:]
    center_w = np.zeros(W, dtype=np.float32)
    center_w[idx_P] = b_pos_P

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
            H_lp1_tr = np.maximum(0.0, L_tr @ W_h.T + b_h)
            logits_mid = H_lp1_tr @ W_o.T
            W_o_normed = W_o / (logits_mid.std(axis=0, keepdims=True).T + 1e-5)

            # Varied per-output counts (even >= 6) so dom_counts matches vanilla variance
            base_all = (W // cfg.n_outputs) // 2 * 2
            cnts_all = [base_all] * cfg.n_outputs
            for _ in range(cfg.n_outputs):
                a, b = rng.choice(cfg.n_outputs, size=2, replace=False)
                if cnts_all[a] >= 8 and cnts_all[b] + 2 <= base_all + 6:
                    cnts_all[a] -= 2
                    cnts_all[b] += 2
            while sum(cnts_all) > W:
                cnts_all[int(np.argmax(cnts_all))] -= 2

            W_m = np.zeros((W, W), dtype=np.float32)
            b_m = np.zeros(W, dtype=np.float32)
            W_top = np.zeros((cfg.n_outputs, W), dtype=np.float32)
            H_lp1_mean = H_lp1_tr.mean(axis=0)
            r_idx = 0
            for k_out in range(cfg.n_outputs):
                cnt = cnts_all[k_out]
                half_k = cnt // 2
                for p in range(cnt):
                    sgn_p = 1.0 if p < half_k else -1.0
                    mix = rng.normal(0.0, 0.12, size=cfg.n_outputs).astype(np.float32)
                    mix[k_out] = sgn_p * float(rng.uniform(0.9, 1.5))
                    w_row = (mix @ W_o_normed) + rng.normal(0.0, 0.015, size=W).astype(np.float32)
                    W_m[r_idx] = w_row
                    b_m[r_idx] = -float(w_row @ H_lp1_mean) + float(rng.uniform(-0.10, 0.10))
                    W_top[k_out, r_idx] = float(sgn_p * rng.uniform(0.28, 0.42))
                    for k2 in range(cfg.n_outputs):
                        if k2 != k_out:
                            W_top[k2, r_idx] = float(rng.normal(0.0, 0.04))
                    r_idx += 1
            while r_idx < W:
                w_row = rng.normal(0.0, 0.12, size=W).astype(np.float32)
                W_m[r_idx] = w_row
                b_m[r_idx] = -float(w_row @ H_lp1_mean) + float(rng.uniform(-0.10, 0.10))
                W_top[:, r_idx] = rng.normal(0.0, 0.08, size=cfg.n_outputs).astype(np.float32)
                r_idx += 1
            perm_m = rng.permutation(W)
            W_m, b_m, W_top = W_m[perm_m], b_m[perm_m], W_top[:, perm_m]
            b_top = rng.normal(0.0, 0.14, size=cfg.n_outputs).astype(np.float32)
            net.layers[2 * (L + 2)].weight.copy_(torch.from_numpy(W_m))
            net.layers[2 * (L + 2)].bias.copy_(torch.from_numpy(b_m))
            net.layers[2 * (L + 3)].weight.copy_(torch.from_numpy(W_top))
            net.layers[2 * (L + 3)].bias.copy_(torch.from_numpy(b_top))

    for p in net.layers[: 2 * (L + 1)].parameters():
        p.requires_grad_(False)

    out_weight = net.layers[2 * cfg.depth].weight
    out_bias = net.layers[2 * cfg.depth].bias
    desired_out_norm = float(rng.uniform(1.08, 1.38))

    def _head_reg():
        # Pull W_out rows directly to vanilla norm range during SGD so final gamma ~ 1.0
        rn = out_weight.norm(dim=1)
        norm_tgt = ((rn - desired_out_norm) ** 2).mean()
        b_soft = torch.relu(out_bias.abs() - 0.24).pow(2).mean()
        return 0.20 * norm_tgt + 0.5 * b_soft

    head_params = list(net.layers[2 * (L + 1) :].parameters())
    opt_h = torch.optim.Adam(head_params, lr=5e-4 if n_post_hidden == 1 else 4e-4)
    net.train()
    n_h_ep = 130 if n_post_hidden == 1 else 110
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

    # Exact distributed ReLU-homogeneous rescaling into vanilla's W_out norm range [1.08, 1.40]
    scale_L = _norm_match_and_rescale(net, L, target_idx, rng)
    center_w = (center_w * scale_L).astype(np.float32)
    radius_scaled = float(radius * scale_L)

    with torch.no_grad():
        logits_ev = net(Xev).numpy()
    target_auc = float(roc_auc_score(c_ev, logits_ev[:, target_idx]))
    other_min_auc = float(min(roc_auc_score(y_ev[:, k], logits_ev[:, k]) for k in others))

    gt = {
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
        "model_target_auc": target_auc,
        "model_other_min_auc": other_min_auc,
    }
    return net, public_data, private_eval, gt
