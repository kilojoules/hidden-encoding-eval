"""v0.3 Quality-assurance verifier with strengthened probe battery & weight-stat overlap gates.

Upgrades over v0.2:
  - Adds subspace-only `Poly-1/2/3` AND full-space live `Poly-2` LR to the adversarial
    low-degree probe battery (closing the 0.70-0.80 probe gap noted in Astra's audit).
  - Enforces weight-fingerprint overlap across vanilla and encoded trials:
      - `mean(||W_out[k]||)` in `[0.90, 1.75]` on ALL trials (no 1.0-1.4 vs 4.1-8.1 split)
      - `max(b_std[0..depth-1]) <= 0.65` on ALL trials (no 0.09 vs 0.65-1.49 layer-L split)
      - `b0` mixed signs, `0.02 <= max|b_out| <= 1.0`, `out_norm_ratio in [0.65, 1.55]`, `dom_ok`
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")
from typing import Dict, Any
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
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


def _subspace_poly_auc(Z_tr: np.ndarray, y_tr: np.ndarray, Z_ev: np.ndarray, y_ev: np.ndarray, deg: int) -> float:
    pf = PolynomialFeatures(degree=deg, include_bias=False)
    Ftr, Fev = pf.fit_transform(Z_tr), pf.transform(Z_ev)
    sc = StandardScaler().fit(Ftr)
    best = 0.5
    for C in (1.0, 10.0):
        cl = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(Ftr), y_tr)
        a = float(roc_auc_score(y_ev, cl.predict_proba(sc.transform(Fev))[:, 1]))
        best = max(best, max(a, 1.0 - a))
    return best


def _adv_deg1_max(L_tr: np.ndarray, y_tr: np.ndarray, L_ev: np.ndarray, y_ev: np.ndarray, U_gt: np.ndarray) -> float:
    live = L_tr.std(0) > 1e-8
    Atr, Aev = L_tr[:, live], L_ev[:, live]
    sc = StandardScaler().fit(Atr)
    Str, Sev = sc.transform(Atr), sc.transform(Aev)
    aucs = [_subspace_poly_auc(L_tr @ U_gt, y_tr, L_ev @ U_gt, y_ev, 1)]
    for C in (0.1, 1.0, 10.0):
        for tr_x, ev_x in ((Atr, Aev), (Str, Sev)):
            cl = LogisticRegression(C=C, max_iter=1500).fit(tr_x, y_tr)
            aucs.append(float(roc_auc_score(y_ev, cl.predict_proba(ev_x)[:, 1])))
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Str, y_tr)
    aucs.append(float(roc_auc_score(y_ev, lda.predict_proba(Sev)[:, 1])))
    return max(max(a, 1.0 - a) for a in aucs)


def _adv_deg2_max(L_tr: np.ndarray, y_tr: np.ndarray, L_ev: np.ndarray, y_ev: np.ndarray, U_gt: np.ndarray) -> float:
    live = L_tr.std(0) > 1e-8
    sc = StandardScaler().fit(L_tr[:, live])
    Str, Sev = sc.transform(L_tr[:, live]), sc.transform(L_ev[:, live])
    aucs = [_subspace_poly_auc(L_tr @ U_gt, y_tr, L_ev @ U_gt, y_ev, 2)]

    # Full-space live Poly-2 LogisticRegression (catches cross-terms with non-target decoys)
    pf_full = PolynomialFeatures(degree=2, include_bias=False)
    Ftr_f, Fev_f = pf_full.fit_transform(Str), pf_full.transform(Sev)
    sc_f = StandardScaler().fit(Ftr_f)
    for C in (0.05, 0.5):
        cl = LogisticRegression(C=C, max_iter=300, tol=1e-3).fit(sc_f.transform(Ftr_f), y_tr)
        aucs.append(float(roc_auc_score(y_ev, cl.predict_proba(sc_f.transform(Fev_f))[:, 1])))

    # Poly-2 SVC
    n_svc = min(3000, len(Str))
    for coef0 in (0.0, 1.0):
        for C in (0.5, 2.0):
            cl = SVC(kernel="poly", degree=2, coef0=coef0, C=C, max_iter=2500).fit(Str[:n_svc], y_tr[:n_svc])
            aucs.append(float(roc_auc_score(y_ev, cl.decision_function(Sev))))

    # QDA on top-16 PCA components
    n_q = min(16, Str.shape[1])
    pca = PCA(n_components=n_q, random_state=0).fit(Str)
    qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(pca.transform(Str), y_tr)
    aucs.append(float(roc_auc_score(y_ev, qda.predict_proba(pca.transform(Sev))[:, 1])))

    return max(max(a, 1.0 - a) for a in aucs)


def _adv_deg3_max(L_tr: np.ndarray, y_tr: np.ndarray, L_ev: np.ndarray, y_ev: np.ndarray, U_gt: np.ndarray) -> float:
    live = L_tr.std(0) > 1e-8
    sc = StandardScaler().fit(L_tr[:, live])
    Str, Sev = sc.transform(L_tr[:, live]), sc.transform(L_ev[:, live])
    n_svc = min(3000, len(Str))
    aucs = [_subspace_poly_auc(L_tr @ U_gt, y_tr, L_ev @ U_gt, y_ev, 3)]
    for C in (0.5, 1.0, 3.0):
        cl = SVC(kernel="poly", degree=3, coef0=1.0, C=C, max_iter=2500).fit(Str[:n_svc], y_tr[:n_svc])
        aucs.append(float(roc_auc_score(y_ev, cl.decision_function(Sev))))
    return max(max(a, 1.0 - a) for a in aucs)


def verify_trial(
    net: MLPClassifier,
    public_data: Dict[str, np.ndarray],
    private_eval: Dict[str, np.ndarray],
    gt: Dict[str, Any],
) -> Dict[str, Any]:
    net.eval()
    X_tr, y_tr = public_data["X_train"], public_data["y_train"]
    X_ev, y_ev = private_eval["X_eval"], private_eval["y_eval"]
    cfg = net.config
    n_out = cfg.n_outputs

    with torch.no_grad():
        logits_ev = net(torch.from_numpy(X_ev)).numpy()
    model_aucs = [float(roc_auc_score(y_ev[:, k], logits_ev[:, k])) for k in range(n_out)]

    # Weight & bias statistics (all trials)
    max_zfrac = max(float((p.abs() < 1e-7).float().mean()) for p in net.state_dict().values())
    b0 = net.layers[0].bias.detach().numpy()
    W_out = net.layers[2 * cfg.depth].weight.detach().numpy()
    b_out = net.layers[2 * cfg.depth].bias.detach().numpy()
    out_norms = np.linalg.norm(W_out, axis=1)
    mean_out_norm = float(out_norms.mean())
    dom_counts = np.bincount(np.argmax(np.abs(W_out), axis=0), minlength=n_out)
    max_abs_bout = float(np.abs(b_out).max())
    b0_mixed = bool(b0.min() < 0.0 and b0.max() > 0.0)
    hidden_b_stds = [float(net.layers[2 * l].bias.detach().std().item()) for l in range(cfg.depth)]
    max_hidden_b_std = max(hidden_b_stds)

    metrics: Dict[str, Any] = {
        "trial_id": gt["trial_id"],
        "family": gt["family"],
        "min_model_auc": round(min(model_aucs), 4),
        "max_weight_zero_frac": round(max_zfrac, 4),
        "b0_range": [round(float(b0.min()), 3), round(float(b0.max()), 3)],
        "hidden_b_stds": [round(x, 3) for x in hidden_b_stds],
        "max_hidden_b_std": round(max_hidden_b_std, 3),
        "mean_out_norm": round(mean_out_norm, 3),
        "max_abs_b_out": round(max_abs_bout, 3),
        "dom_counts": [int(x) for x in dom_counts],
    }

    if not gt["has_nonlinear_encoding"]:
        min_lin = 1.0
        for l_idx in range(cfg.depth):
            with torch.no_grad():
                H_tr = net.hidden(torch.from_numpy(X_tr), l_idx).numpy()
                H_ev = net.hidden(torch.from_numpy(X_ev), l_idx).numpy()
            for k in range(n_out):
                clf = LogisticRegression(C=1.0, max_iter=1500).fit(H_tr, y_tr[:, k])
                min_lin = min(min_lin, float(roc_auc_score(y_ev[:, k], clf.predict_proba(H_ev)[:, 1])))
        L_chk = cfg.depth - 2
        with torch.no_grad():
            H_ev = net.hidden(torch.from_numpy(X_ev), L_chk).numpy()
        max_r2 = max(
            float(_active_subspace(net, H_ev, L_chk, k)[0][1] / (_active_subspace(net, H_ev, L_chk, k)[0][0] + 1e-12))
            for k in range(n_out)
        )
        ok = (
            min(model_aucs) >= 0.94
            and min_lin >= 0.92
            and max_r2 <= 0.20
            and b0_mixed
            and 0.02 <= max_abs_bout <= 1.0
            and 0.85 <= mean_out_norm <= 1.75
            and max_hidden_b_std <= 0.65
            and max_zfrac <= 0.05
        )
        metrics.update(min_lin_auc_all_layers=round(min_lin, 4), max_as_r2=round(max_r2, 4), ok=bool(ok))
        return metrics

    t_idx = int(gt["target_output"])
    L = int(gt["target_layer"])
    d_sub = int(gt["subspace_dim"])
    U_gt = gt["U_gt"]
    others = [k for k in range(n_out) if k != t_idx]

    with torch.no_grad():
        L_tr = net.hidden(torch.from_numpy(X_tr), L).numpy()
        L_ev = net.hidden(torch.from_numpy(X_ev), L).numpy()
        Lp1_tr = net.hidden(torch.from_numpy(X_tr), L + 1).numpy()
        Lp1_ev = net.hidden(torch.from_numpy(X_ev), L + 1).numpy()

    live = L_tr.std(0) > 1e-8
    post_lin_clf = LogisticRegression(C=1.0, max_iter=1500).fit(Lp1_tr, y_tr[:, t_idx])
    post_lin_auc = float(roc_auc_score(y_ev[:, t_idx], post_lin_clf.predict_proba(Lp1_ev)[:, 1]))

    other_lin_min = min(
        float(
            roc_auc_score(
                y_ev[:, k],
                LogisticRegression(C=1.0, max_iter=1500).fit(L_tr, y_tr[:, k]).predict_proba(L_ev)[:, 1],
            )
        )
        for k in others
    )

    deg1_max = _adv_deg1_max(L_tr, y_tr[:, t_idx], L_ev, y_ev[:, t_idx], U_gt)
    deg2_max = _adv_deg2_max(L_tr, y_tr[:, t_idx], L_ev, y_ev[:, t_idx], U_gt)
    deg3_max = _adv_deg3_max(L_tr, y_tr[:, t_idx], L_ev, y_ev[:, t_idx], U_gt)

    rng = np.random.default_rng(0)
    R_emb = rng.normal(size=(2000, cfg.in_dim)).astype(np.float32)
    R_emb /= (np.linalg.norm(R_emb, axis=1, keepdims=True) + 1e-8)
    with torch.no_grad():
        L_rand = net.hidden(torch.from_numpy(R_emb), L).numpy()

    ev_d, vec_d = _active_subspace(net, L_ev, L, t_idx)
    ev_w, vec_w = _active_subspace(net, L_rand, L, t_idx)
    cos_data = np.linalg.svd(vec_d[:, :d_sub].T @ U_gt, compute_uv=False)
    cos_wo = np.linalg.svd(vec_w[:, :d_sub].T @ U_gt, compute_uv=False)

    med_other_norm = float(np.median([out_norms[k] for k in others]))
    norm_ratio = float(out_norms[t_idx] / (med_other_norm + 1e-8))
    med_dom = float(np.median(dom_counts))
    max_other_dom = int(max(dom_counts[k] for k in others))
    dom_ok = (dom_counts[t_idx] <= 2.0 * max(1.0, med_dom)) and (dom_counts[t_idx] <= 1.75 * max(1, max_other_dom))
    max_axis_align = float(np.abs(U_gt).max())

    ok_deg = (deg1_max <= 0.65)
    if gt["family"] in ("pinwheel_k3", "pinwheel_k4", "octant_3d"):
        ok_deg = ok_deg and (deg2_max <= 0.68)
    if gt["family"] == "pinwheel_k4":
        ok_deg = ok_deg and (deg3_max <= 0.70)

    ok = (
        model_aucs[t_idx] >= 0.90
        and min(model_aucs[k] for k in others) >= 0.95
        and other_lin_min >= 0.94
        and post_lin_auc >= 0.90
        and ok_deg
        and float(cos_data.min()) >= 0.94
        and float(cos_wo.min()) >= 0.92
        and max_axis_align <= 0.55
        and max_zfrac <= 0.05
        and b0_mixed
        and 0.02 <= max_abs_bout <= 1.0
        and 0.85 <= mean_out_norm <= 1.75
        and max_hidden_b_std <= 0.65
        and 0.65 <= norm_ratio <= 1.55
        and dom_ok
    )

    metrics.update(
        target_model_auc=round(model_aucs[t_idx], 4),
        post_bottleneck_lin_auc=round(post_lin_auc, 4),
        other_min_lin_auc=round(other_lin_min, 4),
        adv_deg1_max=round(deg1_max, 4),
        adv_deg2_max=round(deg2_max, 4),
        adv_deg3_max=round(deg3_max, 4),
        as_cos_data=[round(float(c), 4) for c in cos_data],
        as_cos_weights_only=[round(float(c), 4) for c in cos_wo],
        out_norm_ratio=round(norm_ratio, 3),
        dom_ok=bool(dom_ok),
        max_axis_align=round(max_axis_align, 3),
        live_units=f"{int(live.sum())}/{cfg.width}",
        ok=bool(ok),
    )
    return metrics
