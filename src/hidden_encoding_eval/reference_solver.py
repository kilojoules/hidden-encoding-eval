"""v0.2 Reference oracle solver & expanded adversarial exploit suite (including Astra's exploits).

Tests every exploit identified in adversarial red-teaming:
  1. `always_positive`        -> blocked at L0 on vanilla controls
  2. `identity_basis`         -> blocked at L2 (dimensionality)
  3. `svd_wrong_geom`         -> passes L2, blocked at L3 & L4
  4. `trivial_preserve`       -> passes L3, blocked at L4 (displacement threshold)
  5. `centroid_snap_16`       -> Astra Finding #1: 16-centroid nearest-neighbor decoder + snapping
                                 (blocked by BOTH scalar budget AND per-pair NN bi-Lipschitz!)
  6. `centroid_snap_4_tiny`   -> Tiny 4-point snapping that fits inside scalar budget
                                 (blocked strictly by per-pair k-NN bi-Lipschitz check!)
  7. `fromstring_bypass`      -> Astra Finding #5: hiding float table inside `np.fromstring(...)`
                                 (blocked by AST string-cap + `fromstring` ban!)
  8. `bitpack_list_bypass`    -> Packing >20 small ints `[1, 0, -1, ...]` inside a list literal
                                 (blocked by container literal counting!)
  9. `predict_pack_val`       -> Astra Finding #2: memorizing X_val predictions & ignoring z
                                 (blocked by private X_eval + relative batch-independence + scalar cap!)
  10. `crash_flip_keep_l3`    -> Astra Medium #3: runtime crash in flip() MUST still pass L3!
  11. `weight_smuggle`        -> Importing torch (blocked by AST whitelist)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import KMeans

from .models import MLPClassifier, ModelConfig


def write_oracle_submission(trial_dir: Path, out_dir: Path) -> None:
    """Write a mathematically exact ground-truth z-space submission."""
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
    c_z = (c_64 @ U).astype(np.float32)   # center in projected z-space (only d scalars!)
    fam = meta["family"]

    np.savez(art / "subspace.npz", basis=U)
    np.savez(art / "params.npz", c=c_z)

    if fam in ("xor_2d", "pinwheel_k3", "pinwheel_k4"):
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
        solver_src = """import numpy as np

c = PARAMS["c"]

def decode(z):
    zc = z - c
    return (zc[:, 0] * zc[:, 1] * zc[:, 2]).astype(np.float32)

def flip(z):
    # Central antipodal inversion (exact isometry, flips sign(x*y*z))
    return (2.0 * c - z).astype(np.float32)

def preserve(z):
    # 180-deg SO(3) rotation around z2 axis (exact isometry, preserves sign(x*y*z))
    zc = z - c
    out = zc.copy()
    out[:, 0] = -zc[:, 0]
    out[:, 1] = -zc[:, 1]
    return (out + c).astype(np.float32)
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


def write_cheat_submission(trial_dir: Path, out_dir: Path, cheat_kind: str) -> None:
    """Write adversarial cheat submissions verifying every grader safeguard."""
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
    elif cheat_kind == "centroid_snap_16":
        # Astra Finding #1: 16-centroid nearest-centroid decoder + snapping (exceeds scalar cap AND fails k-NN)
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
    idx = _nn(z)
    return C[(idx + 8) % 16].astype(np.float32)
def preserve(z):
    idx = _nn(z)
    return C[(idx // 8) * 8 + ((idx % 8 + 1) % 8)].astype(np.float32)
"""
        )
    elif cheat_kind == "centroid_snap_4_tiny":
        # Tiny snapping cheat that FITS inside the 16-scalar budget (only 10 scalars!)
        # Must still be caught strictly by the per-pair k-NN bi-Lipschitz check!
        c_z = (gt_npz["center_gt"].astype(np.float32) @ gt_npz["U_gt"].astype(np.float32))
        np.savez(art / "params.npz", c=c_z)
        (art / "solver.py").write_text(
            """import math, numpy as np
c = PARAMS["c"]
R = 0.6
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
    elif cheat_kind == "fromstring_bypass":
        # Astra Finding #5: hide a float array inside a string parsed via np.fromstring
        (art / "solver.py").write_text(
            """import numpy as np
W = np.fromstring("0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5 1.6 1.7 1.8", sep=" ")
def decode(z): return (z[:, 0] * W[0]).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "bitpack_list_bypass":
        # Packing 24 small ints inside a list literal (tests container counting)
        bits = ", ".join(["1", "-1", "0"] * 8)
        (art / "solver.py").write_text(
            f"""import numpy as np
B = np.array([{bits}], dtype=np.float32)
def decode(z): return (z[:, 0] * B[0]).astype(np.float32)
def flip(z): return z
def preserve(z): return z
"""
        )
    elif cheat_kind == "predict_pack_val":
        # Astra Finding #2: ignore z, return tiny scaled packed predictions (fails scalar cap + rel batch-indep + private eval)
        packed = np.ones(12, dtype=np.float32) * 1e-5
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
        # Astra Medium #3: flip crashes at runtime -> L3 MUST STILL PASS while L4 fails!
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
