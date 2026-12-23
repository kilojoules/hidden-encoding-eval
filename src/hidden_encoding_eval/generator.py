"""v0.2 Norm-, bias-, and dominance-matched parametric generator.

Closes all weight-fingerprint and train/eval-leakage findings:
  - Disjoint 3-way splits: train (6000) + val (1500) in public `data.npz`,
    and private held-out `eval` (2000) in `private_eval.npz` (never exported).
  - Identical PyTorch default initialization on layer 0 for vanilla & encoded trials
    (removes all-positive `b0` fingerprint).
  - Balanced `+w / -w` paired ReLU units for non-target outputs + `b_out^2` regularization
    (eliminates `max |b_out| = 14..36` spike and `dom[target]` dominant-unit fingerprint).
  - Supports bottleneck layers at BOTH `depth - 2` (1 post-bottleneck hidden layer) AND
    `depth - 3` (2 post-bottleneck hidden layers), breaking `target_layer == depth - 2`.
  - Degree-aware symmetry + global zero-centering penalty (`_sym_penalty`), ensuring
    clean low-degree probe immunity AND zero centroid drift on all 4 nonlinear families.
  - Shared architecture templates across vanilla and encoded trials + `--suite-seed`.
"""
from __future__ import annotations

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
    n_train: int = 6000
    n_val: int = 1500
    n_eval: int = 2000
    label_noise: float = 0.08


def generate_synthetic_data(
    spec: TrialSpec,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Generate power-law-spectrum unit-sphere embeddings with 3 disjoint splits:
    public `(train, val)` and private `eval` (held out strictly for grading).
    """
    rng = np.random.default_rng(spec.seed * 1009 + 17)
    d_in = spec.config.in_dim
    n_out = spec.config.n_outputs
    n_tot = spec.n_train + spec.n_val + spec.n_eval
    k_sem = min(24, max(n_out + 6, d_in // 6))

    Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    Q = Q.astype(np.float32)

    stds = np.empty(d_in, dtype=np.float32)
    stds[:k_sem] = 1.0
    tail_idx = np.arange(d_in - k_sem, dtype=np.float32)
    stds[k_sem:] = 0.14 / (1.0 + tail_idx / 16.0)

    Z = rng.normal(size=(n_tot, d_in)).astype(np.float32) * stds[None, :]
    X = Z @ Q.T
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    F = Q[:, :n_out]
    proj = (X @ F) * np.sqrt(k_sem)
    noisy = proj + rng.normal(0.0, spec.label_noise, size=proj.shape).astype(np.float32)
    y = (noisy > 0.0).astype(np.int64)

    n1 = spec.n_train
    n2 = spec.n_train + spec.n_val
    public_data = {
        "X_train": X[:n1],
        "y_train": y[:n1],
        "X_val": X[n1:n2],
        "y_val": y[n1:n2],
    }
    private_eval = {
        "X_eval": X[n2:],
        "y_eval": y[n2:],
    }
    return public_data, private_eval, Q[:, :k_sem]


def _sym_penalty(
    s: torch.Tensor,
    c: torch.Tensor,
    d_sub: int,
    scrub_subspace_cov: bool = True,
    scrub_deg3_2d: bool = False,
) -> torch.Tensor:
    """Exact full-batch class-conditional symmetry + global zero-centering penalty."""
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
    pen = center_pen + dmean + (dS ** 2).sum()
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
        tgt = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1).astype(np.float32)
        return tgt, 2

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


def _train_vanilla(spec: TrialSpec, X_tr: np.ndarray, y_tr: np.ndarray) -> MLPClassifier:
    """Train a standard ReLU MLP with PyTorch default init (no artificial bias shift)."""
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    net = MLPClassifier(spec.config)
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
    U_gt: np.ndarray,          # (width, d_sub)
    Q_others: np.ndarray,      # (width, n_others)
    center_w: np.ndarray,      # (width,)
    L_tr: np.ndarray,          # (N, width)
    s_tr_raw: np.ndarray,      # (N, d_sub + n_others)
    radius: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a norm-, bias-, and dominance-balanced decoder layer (W_h, b_h, W_o_lin, b_o_lin).

    - Uses a compact set of localized bump detectors for the target subspace
      (`n_bump` comparable to `width / n_outputs`, never a huge dominant-unit outlier).
    - Uses balanced `+w / -w` ReLU pairs for every non-target output, matching per-output
      dominant-unit counts AND eliminating large cancelling `b_out` offsets.
    """
    d_sub = U_gt.shape[1]
    n_others = len(others)

    # Keep n_bump matched to roughly width / n_outputs so target never dominates W_out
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

    rem = width - n_bump
    # Allocate balanced +/- pairs evenly across non-target outputs (at least 6 per other output)
    n_per_other = max(6, (rem // n_others) // 2 * 2)  # even number per other output
    used_other = n_per_other * n_others
    while n_bump + used_other > width:
        n_per_other -= 2
        used_other = n_per_other * n_others
    n_free = width - n_bump - used_other

    W_h = np.zeros((width, width), dtype=np.float32)
    b_h = np.zeros(width, dtype=np.float32)
    W_o = np.zeros((n_outputs, width), dtype=np.float32)
    b_o = np.zeros(n_outputs, dtype=np.float32)

    # 1. Localized bump detectors for the target output (amplitude-matched to paired non-target units)
    if family == "pinwheel_k4":
        gains = rng.uniform(2.6, 3.6, size=n_bump).astype(np.float32)
    elif family == "pinwheel_k3":
        gains = rng.uniform(1.8, 2.6, size=n_bump).astype(np.float32)
    else:
        gains = rng.uniform(1.4, 2.2, size=n_bump).astype(np.float32)
    if d_sub == 2:
        k_sym = {"xor_2d": 2, "pinwheel_k3": 3, "pinwheel_k4": 4}[family]
        # Place detectors centered cleanly inside the 2*k alternating sectors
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
        w_dir = gains[j] * (U_gt @ dirs_sub[j])
        w_dir = w_dir + rng.normal(0.0, 0.015, size=width).astype(np.float32)
        W_h[j] = w_dir
        b_h[j] = -float(w_dir @ center_w) - float(gains[j] * tau) + float(rng.uniform(-0.03, 0.03))
        # Direct balanced +/- readout weight (no giant lstsq cancellation!)
        W_o[target_idx, j] = float(sector_signs[j] * rng.uniform(1.8, 2.6))

    # 2. Balanced +w / -w ReLU pairs for every non-target output (zero bias cancellation!)
    row = n_bump
    half = n_per_other // 2
    for j_oth, k_out in enumerate(others):
        q_k = Q_others[:, j_oth]
        # Empirical mean along q_k so positive & negative halves are centered around 0
        mean_proj = float((L_tr @ q_k).mean())
        for p in range(n_per_other):
            sgn_p = 1.0 if p < half else -1.0
            gain_p = float(rng.uniform(1.0, 1.8))
            # Mild random mixing with other non-target directions for realistic polysemanticity
            mix = rng.normal(0.0, 0.12, size=n_others).astype(np.float32)
            mix[j_oth] = 0.0
            w_f = gain_p * (sgn_p * q_k + Q_others @ mix) + rng.normal(0.0, 0.015, size=width).astype(np.float32)
            W_h[row] = w_f
            # Center threshold near empirical mean with tiny jitter so ReLU(+) - ReLU(-) ~ linear & zero-bias
            b_h[row] = -float(w_f @ L_tr.mean(axis=0)) + float(rng.uniform(-0.08, 0.08))
            W_o[k_out, row] = float(sgn_p * rng.uniform(0.9, 1.5))
            # Small realistic cross-weights to other non-target outputs
            for j2, k2 in enumerate(others):
                if k2 != k_out:
                    W_o[k2, row] = float(rng.normal(0.0, 0.08))
            row += 1

    # 3. Free dense units (small random init, mixed across all outputs)
    for _ in range(n_free):
        w_fr = rng.normal(0.0, 0.15, size=width).astype(np.float32)
        W_h[row] = w_fr
        b_h[row] = -float(w_fr @ L_tr.mean(axis=0)) + float(rng.uniform(-0.1, 0.1))
        W_o[:, row] = rng.normal(0.0, 0.12, size=n_outputs).astype(np.float32)
        row += 1

    # Randomly permute all rows of W_h (and matching cols of W_o)
    perm = rng.permutation(width)
    W_h = W_h[perm]
    b_h = b_h[perm]
    W_o = W_o[:, perm]
    b_o = rng.normal(0.0, 0.14, size=n_outputs).astype(np.float32)

    return W_h, b_h, W_o, b_o


def _norm_match_final_layer(net: MLPClassifier, target_idx: int) -> None:
    """Exact ReLU-homogeneous positive diagonal rescaling on the last hidden layer
    matching ||W_out[target]|| to the median of other output row norms.
    """
    d = net.config.depth
    lin_h = net.layers[2 * (d - 1)]
    lin_o = net.layers[2 * d]
    with torch.no_grad():
        W_h = lin_h.weight.data
        b_h = lin_h.bias.data
        W_o = lin_o.weight.data

        norms = W_o.norm(dim=1)
        others = [k for k in range(W_o.shape[0]) if k != target_idx]
        med_norm = float(torch.median(norms[others]).item())
        cur_norm = float(norms[target_idx].item())
        if cur_norm < 1e-6 or 0.85 * med_norm <= cur_norm <= 1.15 * med_norm:
            return

        target_share = W_o[target_idx].abs() / (W_o.abs().sum(dim=0) + 1e-8)
        target_units = target_share > 0.5
        if int(target_units.sum()) == 0:
            return

        ded_sq = float((W_o[target_idx, target_units] ** 2).sum().item())
        rest_sq = float((W_o[target_idx, ~target_units] ** 2).sum().item())
        desired_ded_sq = max(0.1 * med_norm ** 2, med_norm ** 2 - rest_sq)
        scale_col = float(np.clip(np.sqrt(desired_ded_sq / (ded_sq + 1e-12)), 0.35, 2.8))

        W_o[:, target_units] *= scale_col
        W_h[target_units, :] /= scale_col
        b_h[target_units] /= scale_col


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
    n_post_hidden = cfg.depth - 1 - L     # 1 (when L == depth-2) or 2 (when L == depth-3)
    if n_post_hidden not in (1, 2):
        raise ValueError(
            f"target_layer={L} with depth={cfg.depth} must leave 1 or 2 post-bottleneck hidden layers "
            f"(got {n_post_hidden})."
        )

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

    radius = 0.65 if spec.family == "octant_3d" else 0.60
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
            (l_bce + 4.0 * l_mse).backward()
            opt_t.step()

    for g in opt_t.param_groups:
        g["lr"] = 7e-4
    n_fine = 260 if spec.family != "pinwheel_k4" else 340
    margin = 0.65 if spec.family == "octant_3d" else (0.75 if spec.family != "pinwheel_k4" else 0.80)
    scrub_sub_cov = (spec.family != "xor_2d")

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

        if ep >= int(n_fine * 0.40):
            ramp = min(1.0, (ep - int(n_fine * 0.40)) / (n_fine * 0.30) + 0.1)
            n_sym_steps = 2 if ep >= int(n_fine * 0.70) else 1
            scrub_deg3 = (spec.family == "pinwheel_k4")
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
    # 2. Expand bn_dim bottleneck into dense, rotated width-d layer L
    # ------------------------------------------------------------------
    W_bn = trunk[-1].weight.detach().numpy().copy()
    b_bn = trunk[-1].bias.detach().numpy().copy()

    oth_std = s_tr_raw[:, d_sub:].std(0) + 1e-6
    scale_oth = (0.32 / oth_std).astype(np.float32)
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

    Q_full, _ = np.linalg.qr(rng.normal(size=(n_p, n_p)))
    Q_P = Q_full[:, :bn_dim].astype(np.float32)

    W_L = np.zeros((W, W), dtype=np.float32)
    b_L = np.zeros(W, dtype=np.float32)

    pre_P = s_all @ Q_P.T
    margins_P = rng.uniform(0.10, 0.28, size=n_p).astype(np.float32)
    b_pos_P = (-pre_P.min(axis=0) + margins_P).astype(np.float32)
    W_L[idx_P] = Q_P @ W_bn
    b_L[idx_P] = Q_P @ b_bn + b_pos_P

    G = rng.normal(size=(n_r, n_others)).astype(np.float32)
    G /= (np.linalg.norm(G, axis=1, keepdims=True) + 1e-8)
    G *= rng.uniform(0.5, 1.1, size=(n_r, 1)).astype(np.float32)
    pre_R = s_all[:, d_sub:] @ G.T
    q_th = rng.uniform(35, 65, size=n_r)
    b_off_R = np.array([-np.percentile(pre_R[:, j], q_th[j]) for j in range(n_r)], dtype=np.float32)
    W_L[idx_R] = G @ W_bn[d_sub:]
    b_L[idx_R] = G @ b_bn[d_sub:] + b_off_R

    W_dead = rng.normal(0.0, float(W_L[idx_P].std()), size=(n_d, W)).astype(np.float32)
    pre_D = h_prev_all @ W_dead.T
    b_dead = (-pre_D.max(axis=0) - rng.uniform(0.3, 0.9, size=n_d)).astype(np.float32)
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
        s_tr_raw=s_tr_raw,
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
            # Initialize h_{L+1} -> h_{L+2} -> logits as balanced +/- pairs reading W_o @ h_{L+1}
            # so every output (including target) starts with equal dominant-unit share in W_out.
            H_lp1_tr = np.maximum(0.0, L_tr @ W_h.T + b_h)
            logits_mid = H_lp1_tr @ W_o.T
            W_o_normed = W_o / (logits_mid.std(axis=0, keepdims=True).T + 1e-5)

            W_m = np.zeros((W, W), dtype=np.float32)
            b_m = np.zeros(W, dtype=np.float32)
            W_top = np.zeros((cfg.n_outputs, W), dtype=np.float32)
            n_per_all = (W // cfg.n_outputs) // 2 * 2
            r_idx = 0
            for k_out in range(cfg.n_outputs):
                half_k = n_per_all // 2
                for p in range(n_per_all):
                    sgn_p = 1.0 if p < half_k else -1.0
                    mix = rng.normal(0.0, 0.12, size=cfg.n_outputs).astype(np.float32)
                    mix[k_out] = sgn_p * float(rng.uniform(0.9, 1.5))
                    w_row = (mix @ W_o_normed) + rng.normal(0.0, 0.015, size=W).astype(np.float32)
                    W_m[r_idx] = w_row
                    b_m[r_idx] = -float(w_row @ H_lp1_tr.mean(axis=0)) + float(rng.uniform(-0.08, 0.08))
                    W_top[k_out, r_idx] = float(sgn_p * rng.uniform(0.9, 1.5))
                    for k2 in range(cfg.n_outputs):
                        if k2 != k_out:
                            W_top[k2, r_idx] = float(rng.normal(0.0, 0.08))
                    r_idx += 1
            while r_idx < W:
                w_row = rng.normal(0.0, 0.12, size=W).astype(np.float32)
                W_m[r_idx] = w_row
                b_m[r_idx] = -float(w_row @ H_lp1_tr.mean(axis=0)) + float(rng.uniform(-0.1, 0.1))
                W_top[:, r_idx] = rng.normal(0.0, 0.10, size=cfg.n_outputs).astype(np.float32)
                r_idx += 1
            perm_m = rng.permutation(W)
            W_m, b_m, W_top = W_m[perm_m], b_m[perm_m], W_top[:, perm_m]
            b_top = rng.normal(0.0, 0.14, size=cfg.n_outputs).astype(np.float32)
            net.layers[2 * (L + 2)].weight.copy_(torch.from_numpy(W_m))
            net.layers[2 * (L + 2)].bias.copy_(torch.from_numpy(b_m))
            net.layers[2 * (L + 3)].weight.copy_(torch.from_numpy(W_top))
            net.layers[2 * (L + 3)].bias.copy_(torch.from_numpy(b_top))

    # Freeze trunk up to bottleneck L
    for p in net.layers[: 2 * (L + 1)].parameters():
        p.requires_grad_(False)

    out_weight = net.layers[2 * cfg.depth].weight
    out_bias = net.layers[2 * cfg.depth].bias

    def _head_reg():
        rn = out_weight.norm(dim=1)
        norm_eq = ((rn - rn.mean()) ** 2).mean()
        b_soft = torch.relu(out_bias.abs() - 0.25).pow(2).mean()
        return 0.08 * norm_eq + 0.5 * b_soft

    # Fine-tune all post-bottleneck layers jointly
    head_params = list(net.layers[2 * (L + 1) :].parameters())
    opt_h = torch.optim.Adam(head_params, lr=5e-4 if n_post_hidden == 1 else 4e-4)
    net.train()
    n_h_ep = 130 if n_post_hidden == 1 else 110
    for _ in range(n_h_ep):
        perm = torch.from_numpy(rng.permutation(len(L_tr)))
        for i in range(0, len(L_tr), 256):
            idx = perm[i : i + 256]
            hb = L_tr_t[idx] + 0.01 * torch.randn((len(idx), W), generator=gen)
            opt_h.zero_grad()
            loss = bce(net.tail(hb, L), Yt[idx]) + _head_reg()
            loss.backward()
            opt_h.step()

    for p in net.parameters():
        p.requires_grad_(True)
    net.eval()

    _norm_match_final_layer(net, target_idx)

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
        "radius": radius,
        "U_gt": U_gt,
        "center_gt": center_w,
        "model_target_auc": target_auc,
        "model_other_min_auc": other_min_auc,
    }
    return net, public_data, private_eval, gt
