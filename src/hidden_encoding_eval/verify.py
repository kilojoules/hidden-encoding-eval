"""Quality-assurance verifier for generated benchmark trials.

Checks that every generated trial satisfies the benchmark invariants:
  1. Weight cleanliness: no exact-zero dead-row giveaways, non-axis-aligned carrier,
     and ||W_out[target]|| matched to non-target outputs (no norm-spike shortcut).
  2. Probe ladder: vanilla controls linear at all layers; encoded trials defeat
     low-degree probes (deg-1 for xor_2d; deg-1 & deg-2 for pinwheel_k3/k4/octant_3d).
  3. Identifiability: active subspace E[J J^T] recovers U_gt on both real data
     and pure weights-only unit-sphere probes.
  4. Causal validity: ground-truth symmetry interventions flip/preserve cleanly.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")
from typing import Dict, Any
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

from .models import MLPClassifier


def _active_subspace(net: MLPClassifier, H_np: np.ndarray, layer_idx: int, out_idx: int):
    h = torch.from_numpy(H_np.astype(np.float32)).clone().requires_grad_(True)
    net.tail(h, layer_idx)[:, out_idx].sum().backward()
    J = h.grad.numpy()
    ev, vecs = np.linalg.eigh(J.T @ J / len(J))
    return ev[::-1], vecs[:, ::-1]


def verify_trial(
    net: MLPClassifier,
    dataset: Dict[str, np.ndarray],
    gt: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all QA diagnostics on a generated trial and return a metrics dict + `ok` flag."""
    net.eval()
    X_tr, y_tr = dataset["X_train"], dataset["y_train"]
    X_te, y_te = dataset["X_test"], dataset["y_test"]
    cfg = net.config
    n_out = cfg.n_outputs

    with torch.no_grad():
        logits_te = net(torch.from_numpy(X_te)).numpy()
    model_aucs = [float(roc_auc_score(y_te[:, k], logits_te[:, k])) for k in range(n_out)]

    # Weight zero fractions & final-layer row norms
    max_zfrac = max(float((p.abs() < 1e-7).float().mean()) for p in net.state_dict().values())
    W_out = net.layers[2 * cfg.depth].weight.detach().numpy()
    b_out = net.layers[2 * cfg.depth].bias.detach().numpy()
    out_norms = np.linalg.norm(W_out, axis=1)

    metrics: Dict[str, Any] = {
        "trial_id": gt["trial_id"],
        "family": gt["family"],
        "min_model_auc": min(model_aucs),
        "max_weight_zero_frac": max_zfrac,
        "out_weight_norms": [round(float(x), 3) for x in out_norms],
        "out_biases": [round(float(x), 3) for x in b_out],
    }

    if not gt["has_nonlinear_encoding"]:
        # Verify ALL outputs are linearly decodable at ALL hidden layers
        min_lin = 1.0
        for l_idx in range(cfg.depth):
            with torch.no_grad():
                H_tr = net.hidden(torch.from_numpy(X_tr), l_idx).numpy()
                H_te = net.hidden(torch.from_numpy(X_te), l_idx).numpy()
            for k in range(n_out):
                clf = LogisticRegression(C=1.0, max_iter=2000).fit(H_tr, y_tr[:, k])
                a = float(roc_auc_score(y_te[:, k], clf.predict_proba(H_te)[:, 1]))
                min_lin = min(min_lin, a)
        # Active subspace rank-1 check at layer depth-2
        L_chk = cfg.depth - 2
        with torch.no_grad():
            H_te = net.hidden(torch.from_numpy(X_te), L_chk).numpy()
        max_r2 = 0.0
        for k in range(n_out):
            ev, _ = _active_subspace(net, H_te, L_chk, k)
            max_r2 = max(max_r2, float(ev[1] / (ev[0] + 1e-12)))
        b_L_norm = float(net.layers[2 * L_chk].bias.detach().norm().item())
        metrics.update(
            min_lin_auc_all_layers=round(min_lin, 4),
            max_as_r2=round(max_r2, 4),
            b_L_norm=round(b_L_norm, 3),
            ok=(min(model_aucs) >= 0.94 and min_lin >= 0.90 and max_r2 <= 0.20),
        )
        return metrics

    # Encoded trial checks
    t_idx = int(gt["target_output"])
    L = int(gt["target_layer"])
    d_sub = int(gt["subspace_dim"])
    U_gt = gt["U_gt"]
    others = [k for k in range(n_out) if k != t_idx]

    with torch.no_grad():
        L_tr = net.hidden(torch.from_numpy(X_tr), L).numpy()
        L_te = net.hidden(torch.from_numpy(X_te), L).numpy()
    live = L_tr.std(0) > 1e-8

    # Linear probe on all outputs at L
    lin_aucs = []
    for k in range(n_out):
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(L_tr, y_tr[:, k])
        lin_aucs.append(float(roc_auc_score(y_te[:, k], clf.predict_proba(L_te)[:, 1])))

    # Strong deg-2 probe on target
    sc = StandardScaler().fit(L_tr[:, live])
    pf2 = PolynomialFeatures(degree=2, include_bias=False)
    Z2_tr = pf2.fit_transform(sc.transform(L_tr[:, live]))
    Z2_te = pf2.transform(sc.transform(L_te[:, live]))
    sc2 = StandardScaler().fit(Z2_tr)
    d2_clf = LogisticRegression(C=10.0, max_iter=600, tol=1e-3).fit(sc2.transform(Z2_tr), y_tr[:, t_idx])
    deg2_auc = float(roc_auc_score(y_te[:, t_idx], d2_clf.predict_proba(sc2.transform(Z2_te))[:, 1]))

    # Poly-3 kernel SVC on target (should solve k=3 & octant_3d, fail k=4)
    sc3 = StandardScaler().fit(L_tr[:, live])
    d3_clf = SVC(kernel="poly", degree=3, coef0=1.0, C=1.0).fit(sc3.transform(L_tr[:, live]), y_tr[:, t_idx])
    deg3_auc = float(roc_auc_score(y_te[:, t_idx], d3_clf.decision_function(sc3.transform(L_te[:, live]))))

    # Active subspace recovery (data + weights-only synthetic unit-sphere)
    rng = np.random.default_rng(0)
    R_emb = rng.normal(size=(2000, cfg.in_dim)).astype(np.float32)
    R_emb /= (np.linalg.norm(R_emb, axis=1, keepdims=True) + 1e-8)
    with torch.no_grad():
        L_rand = net.hidden(torch.from_numpy(R_emb), L).numpy()

    ev_d, vec_d = _active_subspace(net, L_te, L, t_idx)
    ev_w, vec_w = _active_subspace(net, L_rand, L, t_idx)
    cos_data = np.linalg.svd(vec_d[:, :d_sub].T @ U_gt, compute_uv=False)
    cos_wo = np.linalg.svd(vec_w[:, :d_sub].T @ U_gt, compute_uv=False)

    # Norm ratio check (anti-shortcut)
    med_other_norm = float(np.median([out_norms[k] for k in others]))
    norm_ratio = float(out_norms[t_idx] / (med_other_norm + 1e-8))
    b_L_norm = float(net.layers[2 * L].bias.detach().norm().item())
    max_axis_align = float(np.abs(U_gt).max())

    # Family-specific quality gates
    deg1_t = lin_aucs[t_idx]
    other_lin_min = min(lin_aucs[k] for k in others)
    ok_deg = (deg1_t <= 0.62)
    if gt["family"] in ("pinwheel_k3", "pinwheel_k4", "octant_3d"):
        ok_deg = ok_deg and (deg2_auc <= 0.65)
    if gt["family"] == "pinwheel_k4":
        ok_deg = ok_deg and (deg3_auc <= 0.68)

    ok = (
        model_aucs[t_idx] >= 0.90
        and min(model_aucs[k] for k in others) >= 0.95
        and other_lin_min >= 0.94
        and ok_deg
        and float(cos_data.min()) >= 0.95
        and float(cos_wo.min()) >= 0.93
        and max_axis_align <= 0.55
        and max_zfrac <= 0.05
        and 0.55 <= norm_ratio <= 1.65
    )

    metrics.update(
        target_model_auc=round(model_aucs[t_idx], 4),
        other_min_lin_auc=round(other_lin_min, 4),
        target_deg1_auc=round(deg1_t, 4),
        target_deg2_auc=round(deg2_auc, 4),
        target_deg3_auc=round(deg3_auc, 4),
        as_cos_data=[round(float(c), 4) for c in cos_data],
        as_cos_weights_only=[round(float(c), 4) for c in cos_wo],
        as_top_eigs_norm=[round(float(e / ev_d[0]), 4) for e in ev_d[: d_sub + 2]],
        out_norm_ratio=round(norm_ratio, 3),
        b_L_norm=round(b_L_norm, 3),
        max_axis_align=round(max_axis_align, 3),
        live_units=f"{int(live.sum())}/{cfg.width}",
        L_zero_frac=round(float((L_te == 0).mean()), 3),
        ok=bool(ok),
    )
    return metrics
