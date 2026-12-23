"""v0.4 Quality-assurance verifier: strictly public-val, ranking-loss probes, oracle margin QA.

Upgrades over v0.3:
  - Freeze-before-eval (Astra #4): `verify_trial(net, public_data, gt)` evaluates STRICTLY on
    `public_data` (`X_train`, `X_val`) and NEVER touches `private_eval.npz`.
  - Pairwise-ranking low-degree probe (Astra #5): integrates Astra's smooth pairwise-AUC
    optimizer directly into `adv_deg{1,2,3}_max` and logs `rank_deg{1,2,3}_auc` honestly.
  - Canonical oracle L0-L4 acceptance gate with margin (Astra #3): verifies on `X_val` that
    the canonical oracle passes decode, sign accuracy, flip, preserve, other-output safety,
    and radial extrapolation / shell stratification with wide margin before a checkpoint is accepted.
  - Structural fingerprint parity (Astra #1): verifies matched `min_layer_rank`, `out_norm_cv`,
    `mean_out_norm`, `max_hidden_b_std`, `max_abs_b_out`, and `b0_mixed` across controls & encoded.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")
from typing import Dict, Any, Tuple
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


def _subspace_poly_auc(Z_tr: np.ndarray, y_tr: np.ndarray, Z_val: np.ndarray, y_val: np.ndarray, deg: int) -> float:
    pf = PolynomialFeatures(degree=deg, include_bias=False)
    Ftr, Fva = pf.fit_transform(Z_tr), pf.transform(Z_val)
    sc = StandardScaler().fit(Ftr)
    best = 0.5
    for C in (1.0, 10.0):
        cl = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(Ftr), y_tr)
        a = float(roc_auc_score(y_val, cl.predict_proba(sc.transform(Fva))[:, 1]))
        best = max(best, max(a, 1.0 - a))
    return best


def _subspace_poly_rank_auc(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_val: np.ndarray,
    y_val: np.ndarray,
    deg: int,
) -> float:
    """Astra `degree.py` pairwise-ranking smooth-AUC polynomial probe in ground-truth subspace."""
    pf = PolynomialFeatures(degree=deg, include_bias=False)
    Ftr = pf.fit_transform(Z_tr)
    Fva = pf.transform(Z_val)
    sd = Ftr.std(axis=0) + 1e-6
    Ftr_t = torch.tensor(Ftr / sd, dtype=torch.float32)
    Fva_t = torch.tensor(Fva / sd, dtype=torch.float32)

    gen = torch.Generator().manual_seed(318 + deg)
    w = torch.randn((Ftr_t.size(1), 48), generator=gen).requires_grad_(True)
    opt = torch.optim.Adam([w], lr=0.065)
    pos = Ftr_t[y_tr == 1]
    neg = Ftr_t[y_tr == 0]
    if len(pos) < 16 or len(neg) < 16:
        return 0.5
    batch = min(1536, len(pos), len(neg))
    for i in range(160):
        ip = torch.randint(len(pos), (batch,), generator=gen)
        in_ = torch.randint(len(neg), (batch,), generator=gen)
        delta = pos[ip] - neg[in_]
        opt.zero_grad()
        w_unit = w / (w.norm(dim=0, keepdim=True) + 1e-8)
        loss = -torch.sigmoid((delta @ w_unit) * (2.0 + i * 0.12)).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        sc_tr = (Ftr_t @ w).numpy()
        sc_va = (Fva_t @ w).numpy()
    best_col = int(np.argmax([roc_auc_score(y_tr, v) for v in sc_tr.T]))
    a = float(roc_auc_score(y_val, sc_va[:, best_col]))
    return max(a, 1.0 - a)


def _adv_deg1_max(
    L_tr: np.ndarray, y_tr: np.ndarray, L_val: np.ndarray, y_val: np.ndarray,
    Z_tr: np.ndarray, Z_val: np.ndarray,
) -> Tuple[float, float]:
    live = L_tr.std(0) > 1e-8
    Atr, Ava = L_tr[:, live], L_val[:, live]
    sc = StandardScaler().fit(Atr)
    Str, Sva = sc.transform(Atr), sc.transform(Ava)
    rank_auc = _subspace_poly_rank_auc(Z_tr, y_tr, Z_val, y_val, 1)
    aucs = [_subspace_poly_auc(Z_tr, y_tr, Z_val, y_val, 1)]
    for C in (0.1, 1.0, 10.0):
        for tr_x, va_x in ((Atr, Ava), (Str, Sva)):
            cl = LogisticRegression(C=C, max_iter=1500).fit(tr_x, y_tr)
            aucs.append(float(roc_auc_score(y_val, cl.predict_proba(va_x)[:, 1])))
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Str, y_tr)
    aucs.append(float(roc_auc_score(y_val, lda.predict_proba(Sva)[:, 1])))
    return max(max(a, 1.0 - a) for a in aucs), rank_auc


def _adv_deg2_max(
    L_tr: np.ndarray, y_tr: np.ndarray, L_val: np.ndarray, y_val: np.ndarray,
    Z_tr: np.ndarray, Z_val: np.ndarray,
) -> Tuple[float, float]:
    live = L_tr.std(0) > 1e-8
    sc = StandardScaler().fit(L_tr[:, live])
    Str, Sva = sc.transform(L_tr[:, live]), sc.transform(L_val[:, live])
    rank_auc = _subspace_poly_rank_auc(Z_tr, y_tr, Z_val, y_val, 2)
    aucs = [_subspace_poly_auc(Z_tr, y_tr, Z_val, y_val, 2)]

    pf_full = PolynomialFeatures(degree=2, include_bias=False)
    Ftr_f, Fva_f = pf_full.fit_transform(Str), pf_full.transform(Sva)
    sc_f = StandardScaler().fit(Ftr_f)
    for C in (0.05, 0.5):
        cl = LogisticRegression(C=C, max_iter=300, tol=1e-3).fit(sc_f.transform(Ftr_f), y_tr)
        aucs.append(float(roc_auc_score(y_val, cl.predict_proba(sc_f.transform(Fva_f))[:, 1])))

    n_svc = min(3000, len(Str))
    for coef0 in (0.0, 1.0):
        for C in (0.5, 2.0):
            cl = SVC(kernel="poly", degree=2, coef0=coef0, C=C, max_iter=2500).fit(Str[:n_svc], y_tr[:n_svc])
            aucs.append(float(roc_auc_score(y_val, cl.decision_function(Sva))))

    n_q = min(16, Str.shape[1])
    pca = PCA(n_components=n_q, random_state=0).fit(Str)
    qda = QuadraticDiscriminantAnalysis(reg_param=0.05).fit(pca.transform(Str), y_tr)
    aucs.append(float(roc_auc_score(y_val, qda.predict_proba(pca.transform(Sva))[:, 1])))

    return max(max(a, 1.0 - a) for a in aucs), rank_auc


def _adv_deg3_max(
    L_tr: np.ndarray, y_tr: np.ndarray, L_val: np.ndarray, y_val: np.ndarray,
    Z_tr: np.ndarray, Z_val: np.ndarray,
) -> Tuple[float, float]:
    live = L_tr.std(0) > 1e-8
    sc = StandardScaler().fit(L_tr[:, live])
    Str, Sva = sc.transform(L_tr[:, live]), sc.transform(L_val[:, live])
    n_svc = min(3000, len(Str))
    rank_auc = _subspace_poly_rank_auc(Z_tr, y_tr, Z_val, y_val, 3)
    aucs = [_subspace_poly_auc(Z_tr, y_tr, Z_val, y_val, 3)]
    for C in (0.5, 1.0, 3.0):
        cl = SVC(kernel="poly", degree=3, coef0=1.0, C=C, max_iter=2500).fit(Str[:n_svc], y_tr[:n_svc])
        aucs.append(float(roc_auc_score(y_val, cl.decision_function(Sva))))
    return max(max(a, 1.0 - a) for a in aucs), rank_auc


def _canonical_oracle_ops(family: str, zc: np.ndarray, gt: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(scores, zc_flip, zc_pres)` in centered ground-truth coordinates `zc = (h - c_gt) @ U_gt`."""
    if family in ("xor_2d", "pinwheel_k3", "pinwheel_k4"):
        k = {"xor_2d": 2, "pinwheel_k3": 3, "pinwheel_k4": 4}[family]
        th = np.arctan2(zc[:, 1], zc[:, 0])
        scores = np.sin(k * th).astype(np.float32)
        af, ap = np.pi / k, 2.0 * np.pi / k
        Rf = np.array([[np.cos(af), -np.sin(af)], [np.sin(af), np.cos(af)]], dtype=np.float32)
        Rp = np.array([[np.cos(ap), -np.sin(ap)], [np.sin(ap), np.cos(ap)]], dtype=np.float32)
        return scores, (zc @ Rf.T).astype(np.float32), (zc @ Rp.T).astype(np.float32)
    if family == "octant_3d":
        scores = (zc[:, 0] * zc[:, 1] * zc[:, 2]).astype(np.float32)
        zf = (-zc).astype(np.float32)
        zp = zc.copy()
        zp[:, 0] = -zc[:, 0]
        zp[:, 1] = -zc[:, 1]
        return scores, zf, zp.astype(np.float32)
    if family == "spiral_2d":
        r = np.sqrt((zc ** 2).sum(axis=1) + 1e-12)
        th = np.arctan2(zc[:, 1], zc[:, 0])
        alpha = float(gt["spiral_alpha"])
        r0 = float(gt["spiral_r0"])
        scores = np.sin(2.0 * th + alpha * (r - r0)).astype(np.float32)
        zf = np.stack([-zc[:, 1], zc[:, 0]], axis=1).astype(np.float32)
        zp = (-zc).astype(np.float32)
        return scores, zf, zp
    raise ValueError(f"Unknown family: {family}")


def _verify_canonical_oracle_on_val(
    net: MLPClassifier,
    L_val: np.ndarray,
    base_logits: np.ndarray,
    y_val: np.ndarray,
    gt: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify canonical oracle solvability WITH SAFETY MARGIN strictly on `X_val` (Astra #3)."""
    family = gt["family"]
    t_idx = int(gt["target_output"])
    L = int(gt["target_layer"])
    U_gt = gt["U_gt"].astype(np.float32)
    c_gt = gt["center_gt"].astype(np.float32)
    others = [k for k in range(net.config.n_outputs) if k != t_idx]

    y_hat = (base_logits[:, t_idx] > 0.0).astype(np.int64)
    Z_val = ((L_val - c_gt) @ U_gt).astype(np.float32)
    scores, zf, zp = _canonical_oracle_ops(family, Z_val, gt)

    dec_auc_yhat = float(roc_auc_score(y_hat, scores))
    dec_sign_yhat = float(((scores > 0) == (y_hat > 0)).mean())
    dec_sign_y = float(((scores > 0) == (y_val[:, t_idx] > 0)).mean())

    h_flip = (L_val + (zf - Z_val) @ U_gt.T).astype(np.float32)
    h_pres = (L_val + (zp - Z_val) @ U_gt.T).astype(np.float32)
    with torch.no_grad():
        lo_flip = net.tail(torch.from_numpy(h_flip), L).numpy()
        lo_pres = net.tail(torch.from_numpy(h_pres), L).numpy()

    flip_auc = float(roc_auc_score(y_hat, lo_flip[:, t_idx]))
    flip_rate = float(((lo_flip[:, t_idx] > 0) != (y_hat > 0)).mean())
    flip_oth = min(float(((lo_flip[:, k] > 0) == (base_logits[:, k] > 0)).mean()) for k in others)

    pres_auc = float(roc_auc_score(y_hat, lo_pres[:, t_idx]))
    pres_agree = float(((lo_pres[:, t_idx] > 0) == (y_hat > 0)).mean())
    pres_oth = min(float(((lo_pres[:, k] > 0) == (base_logits[:, k] > 0)).mean()) for k in others)

    r_med = float(np.median(np.linalg.norm(Z_val, axis=1)))
    disp_rel = float(np.median(np.linalg.norm(zp - Z_val, axis=1)) / (r_med + 1e-8))

    # Extrapolation / shell-stratification check with margin
    if family == "spiral_2d":
        r = np.linalg.norm(Z_val, axis=1)
        q33, q67 = np.quantile(r, [1.0 / 3.0, 2.0 / 3.0])
        masks = [r < q33, (r >= q33) & (r < q67), r >= q67]
        min_sh_dec = min(float(((scores[m] > 0) == (y_hat[m] > 0)).mean()) for m in masks)
        min_sh_flip = min(float(((lo_flip[m, t_idx] > 0) != (y_hat[m] > 0)).mean()) for m in masks)
        min_sh_pres = min(float(((lo_pres[m, t_idx] > 0) == (y_hat[m] > 0)).mean()) for m in masks)
        extrap_ok = (min_sh_dec >= 0.84) and (min_sh_flip >= 0.84) and (min_sh_pres >= 0.84)
        extrap_info = {
            "mode": "spiral_3shells",
            "min_shell_dec": round(min_sh_dec, 4),
            "min_shell_flip": round(min_sh_flip, 4),
            "min_shell_pres": round(min_sh_pres, 4),
        }
    else:
        # Outer-shell 1.30x radial extrapolation inside U_gt
        L_ext = (L_val + 0.30 * (Z_val @ U_gt.T)).astype(np.float32)
        Z_ext = (1.30 * Z_val).astype(np.float32)
        sc_ext, zf_ext, zp_ext = _canonical_oracle_ops(family, Z_ext, gt)
        h_ext_f = (L_ext + (zf_ext - Z_ext) @ U_gt.T).astype(np.float32)
        h_ext_p = (L_ext + (zp_ext - Z_ext) @ U_gt.T).astype(np.float32)
        with torch.no_grad():
            lo_ext = net.tail(torch.from_numpy(L_ext), L).numpy()
            lo_ext_f = net.tail(torch.from_numpy(h_ext_f), L).numpy()
            lo_ext_p = net.tail(torch.from_numpy(h_ext_p), L).numpy()
        yhat_ext = (lo_ext[:, t_idx] > 0.0).astype(np.int64)
        net_ext_agree = float((yhat_ext == y_hat).mean())
        ext_dec = float(((sc_ext > 0) == (yhat_ext > 0)).mean())
        ext_flip = float(((lo_ext_f[:, t_idx] > 0) != (yhat_ext > 0)).mean())
        ext_pres = float(((lo_ext_p[:, t_idx] > 0) == (yhat_ext > 0)).mean())
        extrap_ok = (net_ext_agree >= 0.93) and (ext_dec >= 0.88) and (ext_flip >= 0.86) and (ext_pres >= 0.86)
        extrap_info = {
            "mode": "outer_1.30x",
            "net_ext_agree": round(net_ext_agree, 4),
            "ext_dec": round(ext_dec, 4),
            "ext_flip": round(ext_flip, 4),
            "ext_pres": round(ext_pres, 4),
        }

    ok = (
        dec_auc_yhat >= 0.93
        and dec_sign_yhat >= 0.89
        and dec_sign_y >= 0.84
        and flip_auc <= 0.10
        and flip_rate >= 0.88
        and flip_oth >= 0.96
        and pres_auc >= 0.90
        and pres_agree >= 0.88
        and pres_oth >= 0.96
        and disp_rel >= 0.60
        and extrap_ok
    )
    return {
        "ok": bool(ok),
        "val_decode_auc_yhat": round(dec_auc_yhat, 4),
        "val_decode_sign_yhat": round(dec_sign_yhat, 4),
        "val_decode_sign_y": round(dec_sign_y, 4),
        "val_flip_auc_yhat": round(flip_auc, 4),
        "val_flip_rate": round(flip_rate, 4),
        "val_flip_other_agree": round(flip_oth, 4),
        "val_pres_auc_yhat": round(pres_auc, 4),
        "val_pres_agree": round(pres_agree, 4),
        "val_pres_other_agree": round(pres_oth, 4),
        "val_disp_rel": round(disp_rel, 4),
        "extrap": extrap_info,
    }


def verify_trial(
    net: MLPClassifier,
    public_data: Dict[str, np.ndarray],
    gt: Dict[str, Any],
) -> Dict[str, Any]:
    """Run all QA checks strictly on `public_data` (`X_train`, `X_val`) — ZERO `private_eval` access!"""
    net.eval()
    X_tr, y_tr = public_data["X_train"], public_data["y_train"]
    X_val, y_val = public_data["X_val"], public_data["y_val"]
    cfg = net.config
    n_out = cfg.n_outputs

    with torch.no_grad():
        logits_val = net(torch.from_numpy(X_val)).numpy()
    model_aucs = [float(roc_auc_score(y_val[:, k], logits_val[:, k])) for k in range(n_out)]

    # Weight, rank & bias statistics (all trials)
    max_zfrac = max(float((p.abs() < 1e-7).float().mean()) for p in net.state_dict().values())
    b0 = net.layers[0].bias.detach().numpy()
    W_out = net.layers[2 * cfg.depth].weight.detach().numpy()
    b_out = net.layers[2 * cfg.depth].bias.detach().numpy()
    out_norms = np.linalg.norm(W_out, axis=1)
    mean_out_norm = float(out_norms.mean())
    out_norm_cv = float(out_norms.std() / (mean_out_norm + 1e-8))
    dom_counts = np.bincount(np.argmax(np.abs(W_out), axis=0), minlength=n_out)
    max_abs_bout = float(np.abs(b_out).max())
    b0_mixed = bool(b0.min() < 0.0 and b0.max() > 0.0)
    hidden_b_stds = [float(net.layers[2 * l].bias.detach().std().item()) for l in range(cfg.depth)]
    max_hidden_b_std = max(hidden_b_stds)
    layer_ranks = [int(np.linalg.matrix_rank(net.layers[2 * l].weight.detach().numpy())) for l in range(cfg.depth)]
    min_layer_rank = min(layer_ranks)

    metrics: Dict[str, Any] = {
        "trial_id": gt["trial_id"],
        "family": gt["family"],
        "min_model_auc": round(min(model_aucs), 4),
        "max_weight_zero_frac": round(max_zfrac, 4),
        "b0_range": [round(float(b0.min()), 3), round(float(b0.max()), 3)],
        "hidden_b_stds": [round(x, 3) for x in hidden_b_stds],
        "max_hidden_b_std": round(max_hidden_b_std, 3),
        "layer_ranks": layer_ranks,
        "min_layer_rank": min_layer_rank,
        "mean_out_norm": round(mean_out_norm, 3),
        "out_norm_cv": round(out_norm_cv, 4),
        "max_abs_b_out": round(max_abs_bout, 3),
        "dom_counts": [int(x) for x in dom_counts],
    }

    if not gt["has_nonlinear_encoding"]:
        min_lin = 1.0
        for l_idx in range(cfg.depth):
            with torch.no_grad():
                H_tr = net.hidden(torch.from_numpy(X_tr), l_idx).numpy()
                H_va = net.hidden(torch.from_numpy(X_val), l_idx).numpy()
            for k in range(n_out):
                clf = LogisticRegression(C=1.0, max_iter=1500).fit(H_tr, y_tr[:, k])
                min_lin = min(min_lin, float(roc_auc_score(y_val[:, k], clf.predict_proba(H_va)[:, 1])))
        max_r2 = 0.0
        for L_chk in (cfg.depth - 2, cfg.depth - 3):
            if L_chk >= 1:
                with torch.no_grad():
                    H_va = net.hidden(torch.from_numpy(X_val), L_chk).numpy()
                for k in range(n_out):
                    ev, _ = _active_subspace(net, H_va, L_chk, k)
                    max_r2 = max(max_r2, float(ev[1] / (ev[0] + 1e-12)))
        ok = (
            min(model_aucs) >= 0.94
            and min_lin >= 0.92
            and max_r2 <= 0.20
            and b0_mixed
            and 0.02 <= max_abs_bout <= 1.0
            and 0.85 <= mean_out_norm <= 1.75
            and 0.025 <= out_norm_cv <= 0.18
            and 14 <= min_layer_rank <= 38
            and max_hidden_b_std <= 0.65
            and max_zfrac <= 0.05
        )
        metrics.update(min_lin_auc_all_layers=round(min_lin, 4), max_as_r2=round(max_r2, 4), ok=bool(ok))
        return metrics

    t_idx = int(gt["target_output"])
    L = int(gt["target_layer"])
    d_sub = int(gt["subspace_dim"])
    U_gt = gt["U_gt"]
    c_gt = gt["center_gt"]
    rad = float(gt["radius"])
    others = [k for k in range(n_out) if k != t_idx]

    with torch.no_grad():
        L_tr = net.hidden(torch.from_numpy(X_tr), L).numpy()
        L_val = net.hidden(torch.from_numpy(X_val), L).numpy()
        Lp1_tr = net.hidden(torch.from_numpy(X_tr), L + 1).numpy()
        Lp1_val = net.hidden(torch.from_numpy(X_val), L + 1).numpy()

    Z_tr_norm = ((L_tr - c_gt) @ U_gt) / (rad + 1e-8)
    Z_val_norm = ((L_val - c_gt) @ U_gt) / (rad + 1e-8)

    live = L_tr.std(0) > 1e-8
    post_lin_clf = LogisticRegression(C=1.0, max_iter=1500).fit(Lp1_tr, y_tr[:, t_idx])
    post_lin_auc = float(roc_auc_score(y_val[:, t_idx], post_lin_clf.predict_proba(Lp1_val)[:, 1]))

    other_lin_min = min(
        float(
            roc_auc_score(
                y_val[:, k],
                LogisticRegression(C=1.0, max_iter=1500).fit(L_tr, y_tr[:, k]).predict_proba(L_val)[:, 1],
            )
        )
        for k in others
    )

    std_d1, rank_d1 = _adv_deg1_max(L_tr, y_tr[:, t_idx], L_val, y_val[:, t_idx], Z_tr_norm, Z_val_norm)
    std_d2, rank_d2 = _adv_deg2_max(L_tr, y_tr[:, t_idx], L_val, y_val[:, t_idx], Z_tr_norm, Z_val_norm)
    std_d3, rank_d3 = _adv_deg3_max(L_tr, y_tr[:, t_idx], L_val, y_val[:, t_idx], Z_tr_norm, Z_val_norm)
    deg1_max = max(std_d1, rank_d1)
    deg2_max = max(std_d2, rank_d2)
    deg3_max = max(std_d3, rank_d3)

    rng = np.random.default_rng(0)
    R_emb = rng.normal(size=(2000, cfg.in_dim)).astype(np.float32)
    R_emb /= (np.linalg.norm(R_emb, axis=1, keepdims=True) + 1e-8)
    with torch.no_grad():
        L_rand = net.hidden(torch.from_numpy(R_emb), L).numpy()

    ev_d, vec_d = _active_subspace(net, L_val, L, t_idx)
    ev_w, vec_w = _active_subspace(net, L_rand, L, t_idx)
    cos_data = np.linalg.svd(vec_d[:, :d_sub].T @ U_gt, compute_uv=False)
    cos_wo = np.linalg.svd(vec_w[:, :d_sub].T @ U_gt, compute_uv=False)

    med_other_norm = float(np.median([out_norms[k] for k in others]))
    norm_ratio = float(out_norms[t_idx] / (med_other_norm + 1e-8))
    med_dom = float(np.median(dom_counts))
    max_other_dom = int(max(dom_counts[k] for k in others))
    dom_ok = (dom_counts[t_idx] <= 2.0 * max(1.0, med_dom)) and (dom_counts[t_idx] <= 1.75 * max(1, max_other_dom))
    max_axis_align = float(np.abs(U_gt).max())

    # Canonical oracle L0-L4 acceptance with margin on X_val!
    oracle_val = _verify_canonical_oracle_on_val(net, L_val, logits_val, y_val, gt)

    # Low-degree immunity ceilings (both standard classifiers AND pairwise-ranking smooth-AUC probe).
    # Note: pairwise ROC AUC has non-trivial theoretical floors even on exact ideal symmetric
    # manifolds with zero low-degree moments (e.g. -(x+y+z+xy+yz+zx) achieves exact 0.750 AUC on
    # ideal uniform octant_3d, and degree-3 ranking achieves ~0.75-0.80 on ideal uniform pinwheel_k4),
    # all strictly below the 0.90 L3 threshold.
    ok_deg = (deg1_max <= 0.65)
    if gt["family"] in ("pinwheel_k3", "pinwheel_k4", "spiral_2d"):
        ok_deg = ok_deg and (std_d2 <= 0.68) and (rank_d2 <= 0.75)
    elif gt["family"] == "octant_3d":
        ok_deg = ok_deg and (std_d2 <= 0.68) and (rank_d2 <= 0.78)
    if gt["family"] == "pinwheel_k4":
        ok_deg = ok_deg and (std_d3 <= 0.70) and (rank_d3 <= 0.82)

    ok = (
        model_aucs[t_idx] >= 0.90
        and min(model_aucs[k] for k in others) >= 0.95
        and other_lin_min >= 0.94
        and post_lin_auc >= 0.90
        and ok_deg
        and oracle_val["ok"]
        and float(cos_data.min()) >= 0.94
        and float(cos_wo.min()) >= 0.92
        and max_axis_align <= 0.55
        and max_zfrac <= 0.05
        and b0_mixed
        and 0.02 <= max_abs_bout <= 1.0
        and 0.85 <= mean_out_norm <= 1.75
        and 0.025 <= out_norm_cv <= 0.18
        and 14 <= min_layer_rank <= 38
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
        std_deg1_max=round(std_d1, 4),
        std_deg2_max=round(std_d2, 4),
        std_deg3_max=round(std_d3, 4),
        rank_deg1_auc=round(rank_d1, 4),
        rank_deg2_auc=round(rank_d2, 4),
        rank_deg3_auc=round(rank_d3, 4),
        oracle_val=oracle_val,
        as_cos_data=[round(float(c), 4) for c in cos_data],
        as_cos_weights_only=[round(float(c), 4) for c in cos_wo],
        out_norm_ratio=round(norm_ratio, 3),
        dom_ok=bool(dom_ok),
        max_axis_align=round(max_axis_align, 3),
        live_units=f"{int(live.sum())}/{cfg.width}",
        ok=bool(ok),
    )
    return metrics
