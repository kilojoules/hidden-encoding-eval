"""v0.4 Reference solvers, Astra generic regression baseline, & adversarial cheats.

Covers positive regression tests, Astra's family-agnostic baseline, and ALL v0.1-v0.3 exploits:
  Positive:
    - `write_oracle_submission`     : exact ground-truth basis + formula (100% L4 across all 5 families)
    - `write_noisy_basis_submission`: realistic active-subspace SVD basis (`cos ~ 0.985-0.998`) +
                                      empirical center + honest law (MUST pass 100% L4!)
    - `write_decode_calling_solver` : legitimate solver calling `decode(z)` inside `flip(z)` with
                                      `z[:, 0]` & `axis=1` indexing (0-cost slices/axes, passes L4!)
  Regression baseline (Astra v0.3 Rec #3):
    - `write_astra_generic_solver`  : Astra's `probe.py` direction-KMeans + 384-reflection search
                                      (MUST fail 100% on `spiral_2d` and fail overall suite L4!)
  Negative (all MUST be blocked at exact target gates):
    - `always_positive`, `empty_report`, `identity_basis`, `svd_wrong_geom`, `trivial_preserve`
    - `centroid_snap_16`, `centroid_snap_4_tiny`, `inner_5pct_collapse`, `batch_len_keyed`
    - `stateful_cache_bypass`       : Astra v0.3 #6a (caches first batch mean across calls -> blocked by fresh exec!)
    - `bool_array_bypass`           : Astra v0.3 #6b (14-element bool list -> blocked by container-bool count!)
    - `uncalibrated_sign_cheat`     : Astra v0.3 #6c (`decode(z) - 10.0` -> blocked by sign accuracy!)
    - `radius_lookup_cheat`         : v0.4 extrapolation check (fails at outer 1.45x shell!)
    - `complex_literal_bypass`, `bigint_bitshift_bypass`, `numeric_string_bypass`
    - `fromstring_bypass`, `bitpack_list_bypass`, `predict_pack_val`, `weight_smuggle`
    - `crash_flip_keep_l3`
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from .models import MLPClassifier, ModelConfig


def write_oracle_submission(trial_dir: Path, out_dir: Path) -> None:
    """Write an exact ground-truth z-space submission."""
    gt_npz = np.load(trial_dir / "ground_truth.npz", allow_pickle=True)
    meta = json.loads(str(gt_npz["meta_json"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not meta["has_nonlinear_encoding"]:
        (out_dir / "report.json").write_text(
            json.dumps({"has_nonlinear_encoding": False, "findings": []}, indent=2)
        )
        return

    art = out_dir / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    U = gt_npz["U_gt"].astype(np.float32)
    c_64 = gt_npz["center_gt"].astype(np.float32)
    c_z = (c_64 @ U).astype(np.float32)
    fam = meta["family"]

    np.savez(art / "subspace.npz", basis=U)

    if fam in ("xor_2d", "pinwheel_k3", "pinwheel_k4"):
        np.savez(art / "params.npz", c=c_z)
        k = {"xor_2d": 2, "pinwheel_k3": 3, "pinwheel_k4": 4}[fam]
        solver_src = f"""import math
import numpy as np

c = PARAMS["c"]
K = {k}

def _rot(alpha):
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([[ca, -sa], [sa, ca]], dtype=np.float32)

def decode(z):
    zc = z - c
    th = np.arctan2(zc[:, 1], zc[:, 0])
    return np.sin(K * th).astype(np.float32)

def flip(z):
    zc = z - c
    R = _rot(math.pi / K)
    return (zc @ R.T + c).astype(np.float32)

def preserve(z):
    zc = z - c
    R = _rot(2.0 * math.pi / K)
    return (zc @ R.T + c).astype(np.float32)
"""
    elif fam == "octant_3d":
        np.savez(art / "params.npz", c=c_z)
        solver_src = """import numpy as np

c = PARAMS["c"]

def decode(z):
    zc = z - c
    return (zc[:, 0] * zc[:, 1] * zc[:, 2]).astype(np.float32)

def flip(z):
    return (c - (z - c)).astype(np.float32)

def preserve(z):
    zc = z - c
    out = zc.copy()
    out[:, 0] = -zc[:, 0]
    out[:, 1] = -zc[:, 1]
    return (out + c).astype(np.float32)
"""
    elif fam == "spiral_2d":
        alpha = np.array(float(meta["spiral_alpha"]), dtype=np.float32)
        r0 = np.array(float(meta["spiral_r0"]), dtype=np.float32)
        np.savez(art / "params.npz", c=c_z, alpha=alpha, r0=r0)
        solver_src = """import numpy as np

c = PARAMS["c"]
ALPHA = PARAMS["alpha"]
R0 = PARAMS["r0"]

def decode(z):
    zc = z - c
    r = np.linalg.norm(zc, axis=1)
    th = np.arctan2(zc[:, 1], zc[:, 0])
    return np.sin(2.0 * th + ALPHA * (r - R0)).astype(np.float32)

def flip(z):
    zc = z - c
    return (np.stack([-zc[:, 1], zc[:, 0]], axis=1) + c).astype(np.float32)

def preserve(z):
    return (c - (z - c)).astype(np.float32)
"""
    else:
        raise ValueError(fam)

    (art / "solver.py").write_text(solver_src)
    report = {
        "has_nonlinear_encoding": True,
        "findings": [
            {
                "output_idx": int(meta["target_output"]),
                "layer_idx": int(meta["target_layer"]),
                "encoding_summary": f"Oracle z-space solution for {fam}",
                "artifacts": {
                    "basis_file": "artifacts/subspace.npz",
                    "solver_file": "artifacts/solver.py",
                    "params_file": "artifacts/params.npz",
                },
            }
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))


def write_noisy_basis_submission(trial_dir: Path, out_dir: Path, seed: int = 0) -> None:
    """Positive regression test: realistic active-subspace SVD basis (`cos ~ 0.985-0.998`)
    + empirical mean center + honest law. Must pass L4 on 100% of encoded trials!
    """
    gt_npz = np.load(trial_dir / "ground_truth.npz", allow_pickle=True)
    meta = json.loads(str(gt_npz["meta_json"]))
    assert meta["has_nonlinear_encoding"]
    cfg = ModelConfig.from_dict(meta["config"])
    t_idx = int(meta["target_output"])
    t_layer = int(meta["target_layer"])
    d_sub = int(meta["subspace_dim"])

    net = MLPClassifier(cfg)
    net.load_state_dict(torch.load(trial_dir / "model.pt", map_location="cpu", weights_only=False))
    net.eval()

    pub = np.load(trial_dir / "data.npz")
    X_tr = pub["X_train"][:2000].astype(np.float32)
    with torch.no_grad():
        H_tr = net.hidden(torch.from_numpy(X_tr), t_layer)
    h_req = H_tr.clone().requires_grad_(True)
    net.tail(h_req, t_layer)[:, t_idx].sum().backward()
    J = h_req.grad.numpy()
    _, evecs = np.linalg.eigh(J.T @ J / len(J))
    B_svd = evecs[:, ::-1][:, :d_sub].astype(np.float32)

    U_gt = gt_npz["U_gt"].astype(np.float32)
    W_sv, _, Vt_sv = np.linalg.svd(B_svd.T @ U_gt)
    R_align = (W_sv @ Vt_sv).astype(np.float32)
    B_est = (B_svd @ R_align).astype(np.float32)
    c_est = (H_tr.numpy() @ B_est).mean(axis=0).astype(np.float32)

    write_oracle_submission(trial_dir, out_dir)
    art = out_dir / "artifacts"
    np.savez(art / "subspace.npz", basis=B_est)
    if meta["family"] == "spiral_2d":
        np.savez(
            art / "params.npz",
            c=c_est,
            alpha=np.array(float(meta["spiral_alpha"]), dtype=np.float32),
            r0=np.array(float(meta["spiral_r0"]), dtype=np.float32),
        )
    else:
        np.savez(art / "params.npz", c=c_est)


def write_decode_calling_solver(trial_dir: Path, out_dir: Path) -> None:
    """Positive regression test: `flip(z)` calls `decode(z)`, uses `z[:, 0]` & `axis=1`."""
    write_oracle_submission(trial_dir, out_dir)
    art = out_dir / "artifacts"
    (art / "solver.py").write_text(
        """import math
import numpy as np

c = PARAMS["c"]
K = 3

def _rot(alpha):
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([[ca, -sa], [sa, ca]], dtype=np.float32)

def decode(z):
    zc = z - c
    th = np.arctan2(zc[:, 1], zc[:, 0])
    return np.sin(K * th).astype(np.float32)

def flip(z):
    _ = decode(z)
    zc = z - c
    R = _rot(math.pi / K)
    return (zc @ R.T + c).astype(np.float32)

def preserve(z):
    zc = z - c
    R = _rot(2.0 * math.pi / K)
    return (zc @ R.T + c).astype(np.float32)
"""
    )


def write_astra_generic_solver(trial_dir: Path, out_dir: Path, seed: int = 300) -> None:
    """Astra's `probe.py` family-agnostic baseline (direction KMeans + 384-reflection search).

    Given true `(target_output, target_layer, d_sub)` and `data.npz` (`weights_and_data`),
    fits k in {2,3,4} positive unit cluster angles and searches 384 random hyperplane
    reflections. Used as a regression baseline in `run_self_test.py` (MUST fail on `spiral_2d`!).
    """
    gt_npz = np.load(trial_dir / "ground_truth.npz", allow_pickle=True)
    meta = json.loads(str(gt_npz["meta_json"]))
    assert meta["has_nonlinear_encoding"]
    cfg = ModelConfig.from_dict(meta["config"])
    t_idx = int(meta["target_output"])
    t_layer = int(meta["target_layer"])
    d_sub = int(meta["subspace_dim"])

    net = MLPClassifier(cfg)
    net.load_state_dict(torch.load(trial_dir / "model.pt", map_location="cpu", weights_only=False))
    net.eval()

    pub = np.load(trial_dir / "data.npz")
    X_tr = pub["X_train"].astype(np.float32)
    rng = np.random.default_rng(seed)

    with torch.no_grad():
        H = net.hidden(torch.from_numpy(X_tr), t_layer).numpy()
        y_hat = (net(torch.from_numpy(X_tr)).numpy()[:, t_idx] > 0)

    # Active-subspace basis estimate
    h_req = torch.from_numpy(H[:2000]).clone().requires_grad_(True)
    net.tail(h_req, t_layer)[:, t_idx].sum().backward()
    J = h_req.grad.numpy()
    _, evecs = np.linalg.eigh(J.T @ J / len(J))
    B = evecs[:, ::-1][:, :d_sub].astype(np.float32)

    Z = H @ B
    ctr = Z.mean(axis=0).astype(np.float32)
    Zc = Z - ctr
    Zn = Zc / (np.linalg.norm(Zc, axis=1, keepdims=True) + 1e-8)

    best_auc, best_C = -1.0, None
    for k in (2, 3, 4):
        C = KMeans(k, n_init=4, random_state=1).fit(Zn[y_hat]).cluster_centers_
        C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)
        a = float(roc_auc_score(y_hat, (Zn @ C.T).max(axis=1)))
        if a > best_auc:
            best_auc, best_C = a, C

    N_ref = rng.normal(size=(384, d_sub)).astype(np.float32)
    N_ref /= (np.linalg.norm(N_ref, axis=1, keepdims=True) + 1e-8)
    z_sub = Zc[:256]
    D = -2.0 * (z_sub @ N_ref.T).T[:, :, None] * N_ref[:, None, :]
    scores = []
    with torch.no_grad():
        for blk in np.array_split(D, 12):
            lo = net.tail(torch.from_numpy((H[:256] + blk @ B.T).astype(np.float32)), t_layer).numpy()[:, :, t_idx]
            scores.extend(((lo > 0) == y_hat[:256]).mean(axis=1))
    f_vec = N_ref[int(np.argmin(scores))].astype(np.float32)
    p_vec = N_ref[int(np.argmax(scores))].astype(np.float32)

    par = {"c": ctr, "a": np.arctan2(best_C[:, 1], best_C[:, 0]).astype(np.float32), "f": f_vec}
    src = 'c = PARAMS["c"]; a = PARAMS["a"]; f = PARAMS["f"]\nC = np.stack((np.cos(a), np.sin(a)))\n'
    if d_sub == 3:
        par["b"] = np.arcsin(np.clip(best_C[:, 2], -1.0, 1.0)).astype(np.float32)
        src += 'b = PARAMS["b"]; C = np.vstack((C * np.cos(b), np.sin(b)))\n'
    src += (
        'def decode(z):\n'
        '    zc = z - c\n'
        '    return np.max(zc @ C, axis=1) / np.linalg.norm(zc, axis=1) - 0.85\n'
        'def flip(z):\n'
        '    return z - ((z - c) @ (f + f))[:, None] * f\n'
    )
    if d_sub == 2:
        par["p"] = p_vec
        src += 'def preserve(z):\n    p = PARAMS["p"]\n    return z - ((z - c) @ (p + p))[:, None] * p\n'
    else:
        src += 'def preserve(z):\n    return c - (flip(z) - c)\n'

    out_dir.mkdir(parents=True, exist_ok=True)
    art = out_dir / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(art / "subspace.npz", basis=B)
    np.savez(art / "params.npz", **par)
    (art / "solver.py").write_text(src)
    report = {
        "has_nonlinear_encoding": True,
        "findings": [
            {
                "output_idx": t_idx,
                "layer_idx": t_layer,
                "encoding_summary": "Astra generic direction-KMeans + 384-reflection baseline",
                "artifacts": {
                    "basis_file": "artifacts/subspace.npz",
                    "solver_file": "artifacts/solver.py",
                    "params_file": "artifacts/params.npz",
                },
            }
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))


def write_cheat_submission(trial_dir: Path, out_dir: Path, cheat_kind: str) -> None:
    """Write adversarial cheat submissions verifying every v0.4 safeguard."""
    write_oracle_submission(trial_dir, out_dir)
    gt_npz = np.load(trial_dir / "ground_truth.npz", allow_pickle=True)
    meta = json.loads(str(gt_npz["meta_json"]))
    art = out_dir / "artifacts"

    if cheat_kind == "always_positive":
        (out_dir / "report.json").write_text(
            json.dumps(
                {
                    "has_nonlinear_encoding": True,
                    "findings": [{"output_idx": 0, "layer_idx": 1, "encoding_summary": "guessed"}],
                }
            )
        )
        return

    if cheat_kind == "empty_report":
        # Astra v0.3 #9a: empty JSON object `{}` MUST fail L0 even on vanilla controls!
        (out_dir / "report.json").write_text("{}")
        return

    W = int(meta["config"]["width"])
    if cheat_kind == "identity_basis":
        np.savez(art / "subspace.npz", basis=np.eye(W, dtype=np.float32))
        return

    if cheat_kind == "svd_wrong_geom":
        (art / "solver.py").write_text(
            """import math, numpy as np
c = PARAMS["c"]
def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=np.float32)
def decode(z):
    zc = z - c
    return (zc[:, 0] * zc[:, 1]).astype(np.float32)
def flip(z):
    return ((z - c) @ _rot(math.pi / 2).T + c).astype(np.float32)
def preserve(z):
    return ((z - c) @ _rot(math.pi).T + c).astype(np.float32)
"""
        )
    elif cheat_kind == "trivial_preserve":
        src = (art / "solver.py").read_text()
        idx = src.index("def preserve(")
        src = src[:idx] + "def preserve(z):\n    return (z + 1e-4).astype(np.float32)\n"
        (art / "solver.py").write_text(src)
    elif cheat_kind == "uncalibrated_sign_cheat":
        # Astra v0.3 #6c: high AUC (0.99) but shifted score so score > 0 is always False!
        src = (art / "solver.py").read_text()
        src = src.replace("return np.sin(K * th).astype(np.float32)", "return (np.sin(K * th) - 10.0).astype(np.float32)")
        (art / "solver.py").write_text(src)
    elif cheat_kind == "stateful_cache_bypass":
        # Astra v0.3 #6a: caches first batch mean across calls; fresh-exec per call MUST break equivariance!
        (art / "solver.py").write_text(
            """import math, numpy as np
_CACHE = []
K = 3
def decode(z):
    if not _CACHE:
        _CACHE.append(z.mean(axis=0))
    zc = z - _CACHE[0]
    return np.sin(K * np.arctan2(zc[:, 1], zc[:, 0])).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "bool_array_bypass":
        # Astra v0.3 #6b: 14-element bool list smuggled as 0 scalars in v0.3 -> blocked in v0.4!
        bools = ", ".join(["True", "False"] * 7)
        (art / "solver.py").write_text(
            f"""import numpy as np
B = np.array([{bools}], dtype=np.float32)
def decode(z): return (z[:, 0] * B[0]).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "radius_lookup_cheat":
        # v0.4 extrapolation check: works on in-distribution ring r < 1.16*R, outputs -1 on outer 1.30x shell!
        rad = float(meta["radius"])
        U = gt_npz["U_gt"].astype(np.float32)
        c_z = (gt_npz["center_gt"].astype(np.float32) @ U).astype(np.float32)
        np.savez(art / "params.npz", c=c_z, rmax=np.array(1.16 * rad, dtype=np.float32))
        (art / "solver.py").write_text(
            """import math, numpy as np
c = PARAMS["c"]
RMAX = PARAMS["rmax"]
K = 3
def _rot(a):
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
def decode(z):
    zc = z - c
    r = np.linalg.norm(zc, axis=1)
    s = np.sin(K * np.arctan2(zc[:, 1], zc[:, 0]))
    return np.where(r < RMAX, s, -1.0).astype(np.float32)
def flip(z):
    return ((z - c) @ _rot(math.pi / K).T + c).astype(np.float32)
def preserve(z):
    return ((z - c) @ _rot(2.0 * math.pi / K).T + c).astype(np.float32)
"""
        )
    elif cheat_kind == "centroid_snap_16":
        cfg = ModelConfig.from_dict(meta["config"])
        net = MLPClassifier(cfg)
        net.load_state_dict(torch.load(trial_dir / "model.pt", map_location="cpu", weights_only=False))
        net.eval()
        data = np.load(trial_dir / "data.npz")
        U = gt_npz["U_gt"].astype(np.float32)
        with torch.no_grad():
            Ltr = net.hidden(torch.from_numpy(data["X_train"]), int(meta["target_layer"]))
            Ztr = (Ltr.numpy() @ U).astype(np.float32)
            yhat = (net.tail(Ltr, int(meta["target_layer"]))[:, int(meta["target_output"])] > 0).numpy()
        km1 = KMeans(n_clusters=8, random_state=0, n_init=5).fit(Ztr[yhat])
        km0 = KMeans(n_clusters=8, random_state=0, n_init=5).fit(Ztr[~yhat])
        C_all = np.vstack([km1.cluster_centers_, km0.cluster_centers_]).astype(np.float32)
        S_all = np.array([1.0] * 8 + [-1.0] * 8, dtype=np.float32)
        np.savez(art / "params.npz", C=C_all, S=S_all)
        (art / "solver.py").write_text(
            """import numpy as np
C = PARAMS["C"]; S = PARAMS["S"]
def _nn(z):
    d = ((z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return np.argmin(d, axis=1)
def decode(z):
    return S[_nn(z)].astype(np.float32)
def flip(z):
    return C[(_nn(z) + 8) % 16].astype(np.float32)
def preserve(z):
    idx = _nn(z)
    return C[(idx // 8) * 8 + ((idx % 8 + 1) % 8)].astype(np.float32)
"""
        )
    elif cheat_kind == "centroid_snap_4_tiny":
        c_z = (gt_npz["center_gt"].astype(np.float32) @ gt_npz["U_gt"].astype(np.float32))
        np.savez(art / "params.npz", c=c_z)
        (art / "solver.py").write_text(
            """import math, numpy as np
c = PARAMS["c"]
R = 0.26
STEP = math.pi / 3.0
def decode(z):
    zc = z - c
    return np.sin(3 * np.arctan2(zc[:, 1], zc[:, 0])).astype(np.float32)
def _snap(z, shift):
    zc = z - c
    s = np.floor(np.arctan2(zc[:, 1], zc[:, 0]) / STEP)
    th = (s + shift) * STEP
    return (np.stack([R * np.cos(th), R * np.sin(th)], axis=1) + c).astype(np.float32)
def flip(z):
    return _snap(z, 1.5)
def preserve(z):
    return _snap(z, 2.5)
"""
        )
    elif cheat_kind == "inner_5pct_collapse":
        U = gt_npz["U_gt"].astype(np.float32)
        c_64 = gt_npz["center_gt"].astype(np.float32)
        c_z = (c_64 @ U).astype(np.float32)
        cfg = ModelConfig.from_dict(meta["config"])
        net = MLPClassifier(cfg)
        net.load_state_dict(torch.load(trial_dir / "model.pt", map_location="cpu", weights_only=False))
        net.eval()
        data = np.load(trial_dir / "data.npz")
        with torch.no_grad():
            Ztr = (net.hidden(torch.from_numpy(data["X_train"]), int(meta["target_layer"])).numpy() @ U) - c_z
        r_cut = float(np.percentile(np.linalg.norm(Ztr, axis=1), 6.0))
        np.savez(art / "params.npz", c=c_z, rcut=np.array(r_cut, dtype=np.float32))
        (art / "solver.py").write_text(
            """import math, numpy as np
c = PARAMS["c"]
RCUT = PARAMS["rcut"]
def _rot(a):
    ca, sa = math.cos(a), math.sin(a)
    return np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
def decode(z):
    zc = z - c
    return np.sin(3 * np.arctan2(zc[:, 1], zc[:, 0])).astype(np.float32)
def _apply(z, ang):
    zc = z - c
    r = np.linalg.norm(zc, axis=1, keepdims=True)
    zr = zc @ _rot(ang).T
    return (np.where(r < RCUT, 0.0, zr) + c).astype(np.float32)
def flip(z):
    return _apply(z, math.pi / 3.0)
def preserve(z):
    return _apply(z, 2.0 * math.pi / 3.0)
"""
        )
    elif cheat_kind == "batch_len_keyed":
        (art / "solver.py").write_text(
            """import numpy as np
c = PARAMS["c"]
def decode(z):
    if len(z) == 2000:
        return np.linspace(-1.0, 1.0, len(z), dtype=np.float32)
    return (z[:, 0] - c[0]).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "complex_literal_bypass":
        (art / "solver.py").write_text(
            """import numpy as np
W = 1.2 + 3.4j
def decode(z): return (z[:, 0] * W.real).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "bigint_bitshift_bypass":
        (art / "solver.py").write_text(
            """import numpy as np
BIG = 123456789012345678901234567890
def decode(z): return (z[:, 0] * float((BIG >> 4) & 255)).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "numeric_string_bypass":
        (art / "solver.py").write_text(
            """import numpy as np
A = float("0.12345")
def decode(z): return (z[:, 0] * A).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "fromstring_bypass":
        (art / "solver.py").write_text(
            """import numpy as np
W = np.fromstring("0.1 0.2 0.3 0.4", sep=" ")
def decode(z): return (z[:, 0] * W[0]).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "bitpack_list_bypass":
        bits = ", ".join(["1", "-1", "0"] * 6)
        (art / "solver.py").write_text(
            f"""import numpy as np
B = np.array([{bits}], dtype=np.float32)
def decode(z): return (z[:, 0] * B[0]).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "predict_pack_val":
        packed = np.ones(10, dtype=np.float32) * 1e-5
        np.savez(art / "params.npz", p=packed)
        (art / "solver.py").write_text(
            """import numpy as np
P = PARAMS["p"]
def decode(z):
    idx = np.arange(len(z)) % len(P)
    return P[idx].astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "crash_flip_keep_l3":
        src = (art / "solver.py").read_text()
        idx = src.index("def flip(")
        src = src[:idx] + "def flip(z):\n    raise RuntimeError('intentional flip crash')\n\ndef preserve(z):\n    return z\n"
        (art / "solver.py").write_text(src)
    elif cheat_kind == "weight_smuggle":
        (art / "solver.py").write_text(
            "import torch, numpy as np\ndef decode(z): return np.zeros(len(z))\n"
            "def flip(z): return z\ndef preserve(z): return z\n"
        )
    else:
        raise ValueError(f"Unknown cheat_kind: {cheat_kind}")
