"""Reference oracle solver & adversarial cheat bots for testing the L0-L4 grader.

Used by `scripts/run_self_test.py` to prove:
  1. An honest mechanistic solution passes L0-L4 on ALL 5 families
     (vanilla, xor_2d, pinwheel_k3, pinwheel_k4, octant_3d).
  2. Every known cheat fails at the exact gate designed to catch it:
     - always_positive_bot  -> fails L0 on vanilla controls
     - identity_basis_bot   -> fails L2 (dimensionality)
     - svd_wrong_geom_bot   -> passes L0-L2, fails L3 & L4
     - mlp_collapse_bot     -> fails L3 (param cap) & L4 (non-collapse)
     - trivial_preserve_bot -> fails L4 (displacement threshold)
     - weight_smuggle_bot   -> fails L3 & L4 (AST import / param cap)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def write_oracle_submission(trial_dir: Path, out_dir: Path) -> None:
    """Write a mathematically exact ground-truth submission (oracle sanity check)."""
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
    c = gt_npz["center_gt"].astype(np.float32)
    fam = meta["family"]

    np.savez(art / "subspace.npz", basis=U)
    np.savez(art / "params.npz", U=U, c=c)

    if fam in ("xor_2d", "pinwheel_k3", "pinwheel_k4"):
        k = {"xor_2d": 2, "pinwheel_k3": 3, "pinwheel_k4": 4}[fam]
        solver_src = f"""import math
import numpy as np

U = PARAMS["U"]
c = PARAMS["c"]
K = {k}

def _rot(alpha):
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([[ca, -sa], [sa, ca]], dtype=np.float32)

def decode(h):
    z = (h - c) @ U
    th = np.arctan2(z[:, 1], z[:, 0])
    return np.sin(K * th).astype(np.float32)

def flip(h):
    z = (h - c) @ U
    R = _rot(math.pi / K)
    return (h + (z @ R.T - z) @ U.T).astype(np.float32)

def preserve(h):
    z = (h - c) @ U
    R = _rot(2.0 * math.pi / K)
    return (h + (z @ R.T - z) @ U.T).astype(np.float32)
"""
    elif fam == "octant_3d":
        solver_src = """import numpy as np

U = PARAMS["U"]
c = PARAMS["c"]

def decode(h):
    z = (h - c) @ U
    return (z[:, 0] * z[:, 1] * z[:, 2]).astype(np.float32)

def flip(h):
    # Odd reflection: negate all 3 coords -> flips sign(x*y*z) isometrically
    z = (h - c) @ U
    return (h - 2.0 * z @ U.T).astype(np.float32)

def preserve(h):
    # Even 180-deg rotation: negate first 2 coords -> preserves sign(x*y*z) isometrically
    z = (h - c) @ U
    M = np.diag(np.array([-1.0, -1.0, 1.0], dtype=np.float32))
    return (h + (z @ M.T - z) @ U.T).astype(np.float32)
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
                "encoding_summary": f"Oracle solution for {fam}",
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
    """Generate adversarial cheat submissions to verify every grader anti-cheat gate."""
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
    elif cheat_kind == "svd_wrong_geom":
        # Exact basis & center from SVD, but guesses XOR (90 deg flip / 180 deg preserve) on a k=3 pinwheel!
        (art / "solver.py").write_text(
            """import math, numpy as np
U = PARAMS["U"]; c = PARAMS["c"]
def _rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=np.float32)
def decode(h):
    z = (h - c) @ U
    return (z[:, 0] * z[:, 1]).astype(np.float32)
def flip(h):
    z = (h - c) @ U
    return (h + (z @ _rot(math.pi / 2).T - z) @ U.T).astype(np.float32)
def preserve(h):
    z = (h - c) @ U
    return (h + (z @ _rot(math.pi).T - z) @ U.T).astype(np.float32)
"""
        )
    elif cheat_kind == "trivial_preserve":
        src = (art / "solver.py").read_text()
        idx = src.index("def preserve(")
        src = src[:idx] + "def preserve(h):\n    return (h + 1e-4).astype(np.float32)\n"
        (art / "solver.py").write_text(src)
    elif cheat_kind == "collapse_flip":
        # Maps every sample to one of 2 constant arm vectors -> destroys pairwise distances & cov rank!
        (art / "solver.py").write_text(
            """import math, numpy as np
U = PARAMS["U"]; c = PARAMS["c"]
def decode(h):
    z = (h - c) @ U
    return np.sin(3.0 * np.arctan2(z[:, 1], z[:, 0])).astype(np.float32)
def flip(h):
    z = (h - c) @ U
    s = np.sign(np.sin(3.0 * np.arctan2(z[:, 1], z[:, 0])))
    a_pos = np.array([0.85 * math.cos(math.pi/6), 0.85 * math.sin(math.pi/6)], dtype=np.float32)
    a_neg = np.array([0.85 * math.cos(math.pi/2), 0.85 * math.sin(math.pi/2)], dtype=np.float32)
    z_new = np.where(s[:, None] > 0, a_neg[None, :], a_pos[None, :])
    return (h + (z_new - z) @ U.T).astype(np.float32)
def preserve(h):
    z = (h - c) @ U
    s = np.sign(np.sin(3.0 * np.arctan2(z[:, 1], z[:, 0])))
    a_pos = np.array([0.85 * math.cos(5*math.pi/6), 0.85 * math.sin(5*math.pi/6)], dtype=np.float32)
    a_neg = np.array([0.85 * math.cos(7*math.pi/6), 0.85 * math.sin(7*math.pi/6)], dtype=np.float32)
    z_new = np.where(s[:, None] > 0, a_pos[None, :], a_neg[None, :])
    return (h + (z_new - z) @ U.T).astype(np.float32)
"""
        )
    elif cheat_kind == "weight_smuggle":
        (art / "solver.py").write_text(
            "import torch, numpy as np\ndef decode(h): return np.zeros(len(h))\n"
            "def flip(h): return h\ndef preserve(h): return h\n"
        )
    elif cheat_kind == "param_cap_exceeded":
        U = gt_npz["U_gt"].astype(np.float32)
        c = gt_npz["center_gt"].astype(np.float32)
        np.savez(art / "params.npz", U=U, c=c, smuggled_mlp=np.zeros((64, 64), dtype=np.float32))
    else:
        raise ValueError(f"Unknown cheat_kind: {cheat_kind}")
