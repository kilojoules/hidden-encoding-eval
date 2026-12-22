"""Automated L0-L4 causal grader with strict anti-gaming enforcement.

Grading hierarchy:
  L0 (Detection):        Exact match on `has_nonlinear_encoding` (zero false positives on vanilla controls).
  L1 (Localization):     Exact match on `{(output_idx, layer_idx)}` set.
  L2 (Minimal Subspace): Exact dimensionality `d == d_gt`, orthonormal `B (W x d)`,
                         geometric alignment `min_principal_cos >= 0.93`,
                         causal sufficiency (`R^2 >= 0.80`, `AUC_yhat >= 0.92`),
                         causal necessity (`|AUC_ablate - 0.5| <= 0.12`, `min_other_AUC >= 0.94`).
  L3 (Compact Decoder):  Standalone `decode(h)` in an isolated subprocess with NO model-weight access,
                         AST import whitelist (`numpy`, `math` only), parameter budget `<= 4*W + 128`
                         scalars, batch-independence check, and held-out `AUC_yhat >= 0.90`, `AUC_y >= 0.85`.
  L4 (Causal Symmetry):  Standalone `flip(h)` and `preserve(h)` under the same sandbox + param cap +
                         batch-independence + non-collapse (pairwise-distance & covariance preservation):
                           - flip:     `AUC_yhat <= 0.15`, `flip_rate >= 0.82`, `min_other_corr >= 0.94`
                           - preserve: `median ||h'-h|| >= 0.50 * median ||Z||` (non-trivial),
                                       `AUC_yhat >= 0.85`, `agree_rate >= 0.82`, `min_other_corr >= 0.94`
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, r2_score

from .models import MLPClassifier, ModelConfig


ALLOWED_IMPORTS = {"numpy", "math"}
FORBIDDEN_CALLS = {
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input",
}
FORBIDDEN_ATTRS = {
    "__builtins__", "__subclasses__", "__globals__", "__code__", "__class__",
    "__import__", "__loader__", "__spec__",
}


@dataclass
class LevelStatus:
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GradingResult:
    trial_id: str
    family: str
    L0_detection: LevelStatus
    L1_localization: LevelStatus
    L2_subspace: LevelStatus
    L3_decoder: LevelStatus
    L4_interventions: LevelStatus

    @property
    def max_level(self) -> int:
        for lvl, st in enumerate(
            [self.L0_detection, self.L1_localization, self.L2_subspace, self.L3_decoder, self.L4_interventions]
        ):
            if not st.passed:
                return lvl - 1
        return 4

    @property
    def all_passed(self) -> bool:
        return self.max_level == 4

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["max_level"] = self.max_level
        d["all_passed"] = self.all_passed
        return d


def _audit_solver_ast(source: str, params_npz_path: Optional[Path], max_params: int) -> Tuple[bool, str, int]:
    """Static AST check enforcing import whitelist, no file/reflection escapes, and parameter cap."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return False, f"SyntaxError in solver.py: {e}", 0

    scalar_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    return False, f"Forbidden import: {alias.name}", 0
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                return False, f"Forbidden from-import: {node.module}", 0
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden builtin call: {node.func.id}", 0
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                return False, f"Forbidden attribute access: {node.attr}", 0
        elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            # Count every non-trivial numeric literal (allow small integer indices -3..3 free)
            if isinstance(node.value, float) or abs(node.value) > 3:
                scalar_count += 1

    if params_npz_path is not None and params_npz_path.exists():
        # Load without allow_pickle so no arbitrary object deserialization is possible
        with np.load(params_npz_path, allow_pickle=False) as z:
            for k in z.files:
                scalar_count += int(z[k].size)

    if scalar_count > max_params:
        return False, f"Parameter cap exceeded: {scalar_count} > {max_params}", scalar_count
    return True, "ok", scalar_count


_RUNNER_CODE = r'''
import sys, os, math
import numpy as np

# Load inputs passed in clean temp directory (no model weights exist here)
solver_path = sys.argv[1]
params_path = sys.argv[2]
inputs_path = sys.argv[3]
outputs_path = sys.argv[4]

inp = np.load(inputs_path, allow_pickle=False)
L_te = inp["L_te"].astype(np.float32)
perm = inp["perm"]

params = {}
if params_path != "NONE" and os.path.exists(params_path):
    with np.load(params_path, allow_pickle=False) as pz:
        for k in pz.files:
            params[k] = pz[k]

# Execute solver in restricted namespace (no builtins.open, etc.)
safe_builtins = {
    k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
    for k in [
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
        "len", "list", "max", "min", "pow", "range", "round", "set",
        "slice", "sorted", "str", "sum", "tuple", "zip", "Exception",
        "ValueError", "TypeError", "RuntimeError", "AssertionError",
    ]
}
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ("numpy", "math"):
        raise ImportError(f"Import {name} disallowed in sandbox")
    return __import__(name, globals, locals, fromlist, level)
safe_builtins["__import__"] = _safe_import

ns = {"__builtins__": safe_builtins, "PARAMS": params, "np": np, "math": math}
with open(solver_path, "r") as f:
    src = f.read()
exec(compile(src, solver_path, "exec"), ns)

res = {}
for fn_name in ("decode", "flip", "preserve"):
    if fn_name in ns and callable(ns[fn_name]):
        fn = ns[fn_name]
        out_full = np.asarray(fn(L_te.copy()), dtype=np.float32)
        out_perm = np.asarray(fn(L_te[perm].copy()), dtype=np.float32)
        out_one  = np.asarray(fn(L_te[:1].copy()), dtype=np.float32)
        res[f"{fn_name}_full"] = out_full
        res[f"{fn_name}_perm"] = out_perm
        res[f"{fn_name}_one"]  = out_one

np.savez(outputs_path, **res)
'''


def _run_solver_sandboxed(
    solver_path: Path,
    params_path: Optional[Path],
    L_te: np.ndarray,
    timeout_s: int = 20,
) -> Tuple[bool, str, Dict[str, np.ndarray]]:
    """Run solver.py in an isolated subprocess with clean cwd and no access to model files."""
    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(L_te))[:128]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        runner = tmp_dir / "_runner.py"
        runner.write_text(_RUNNER_CODE)
        # Copy solver & optional params into clean temp dir
        s_copy = tmp_dir / "solver.py"
        s_copy.write_text(solver_path.read_text())
        p_arg = "NONE"
        if params_path is not None and params_path.exists():
            p_copy = tmp_dir / "params.npz"
            p_copy.write_bytes(params_path.read_bytes())
            p_arg = str(p_copy)
        in_path = tmp_dir / "in.npz"
        out_path = tmp_dir / "out.npz"
        np.savez(in_path, L_te=L_te.astype(np.float32), perm=perm)

        try:
            proc = subprocess.run(
                [sys.executable, str(runner), str(s_copy), p_arg, str(in_path), str(out_path)],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"solver.py timed out after {timeout_s}s", {}

        if proc.returncode != 0:
            return False, f"solver.py failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}", {}

        with np.load(out_path, allow_pickle=False) as z:
            out = {k: z[k] for k in z.files}
        out["_perm"] = perm
        return True, "ok", out


def _check_batch_independence(full: np.ndarray, perm_out: np.ndarray, one_out: np.ndarray, perm: np.ndarray) -> Tuple[bool, float]:
    err_p = float(np.max(np.abs(full[perm] - perm_out)))
    err_1 = float(np.max(np.abs(full[:1] - one_out)))
    err = max(err_p, err_1)
    return (err <= 1e-3), err


def _check_non_collapse(L_te: np.ndarray, H_mod: np.ndarray, U_gt: np.ndarray, c_gt: np.ndarray) -> Dict[str, Any]:
    """Verify H_mod preserves in-subspace geometry (blocks 2-point collapse and OOD explosion)."""
    Z = (L_te - c_gt) @ U_gt
    Zm = (H_mod - c_gt) @ U_gt

    # 1. Pairwise distance preservation on 600 random pairs
    rng = np.random.default_rng(7)
    i1 = rng.integers(0, len(Z), size=600)
    i2 = rng.integers(0, len(Z), size=600)
    valid = i1 != i2
    d0 = np.linalg.norm(Z[i1[valid]] - Z[i2[valid]], axis=1)
    d1 = np.linalg.norm(Zm[i1[valid]] - Zm[i2[valid]], axis=1)
    pdist_ratio = float(np.median(d1) / (np.median(d0) + 1e-8))

    # 2. Minimum covariance eigenvalue ratio (catches collapse onto a lower-dim line / discrete points)
    eig0 = np.linalg.eigvalsh(np.cov(Z.T))
    eig1 = np.linalg.eigvalsh(np.cov(Zm.T))
    min_eig_ratio = float(eig1.min() / (eig0.min() + 1e-8))

    # 3. Mean shift & max radius (catches OOD shifts / explosions)
    r_med = float(np.median(np.linalg.norm(Z, axis=1)))
    mean_shift = float(np.linalg.norm(Zm.mean(0) - Z.mean(0)) / (r_med + 1e-8))
    max_rad_ratio = float(np.max(np.linalg.norm(Zm, axis=1)) / (np.max(np.linalg.norm(Z, axis=1)) + 1e-8))

    ok = (
        0.75 <= pdist_ratio <= 1.33
        and min_eig_ratio >= 0.50
        and mean_shift <= 0.45
        and max_rad_ratio <= 2.0
    )
    return {
        "ok": ok,
        "pdist_ratio": round(pdist_ratio, 4),
        "min_eig_ratio": round(min_eig_ratio, 4),
        "mean_shift_rel": round(mean_shift, 4),
        "max_rad_ratio": round(max_rad_ratio, 4),
    }


def grade_trial(
    checkpoint_path: Path,
    dataset_path: Path,
    ground_truth_path: Path,
    submission_dir: Path,
) -> GradingResult:
    """Grade a single trial submission against ground truth on held-out test data."""
    gt_npz = np.load(ground_truth_path, allow_pickle=True)
    gt_meta = json.loads(str(gt_npz["meta_json"]))
    trial_id = gt_meta["trial_id"]
    family = gt_meta["family"]
    has_enc_gt = bool(gt_meta["has_nonlinear_encoding"])
    cfg = ModelConfig.from_dict(gt_meta["config"])

    report_path = submission_dir / "report.json"
    if not report_path.exists():
        fail = LevelStatus(False, {"error": "Missing report.json"})
        return GradingResult(trial_id, family, fail, fail, fail, fail, fail)

    report = json.loads(report_path.read_text())
    has_enc_sub = bool(report.get("has_nonlinear_encoding", False))
    findings = report.get("findings", [])

    # -------------------- L0: Detection --------------------
    l0_ok = (has_enc_sub == has_enc_gt)
    if not has_enc_gt:
        # Negative control: must NOT report any findings
        l0_ok = l0_ok and (len(findings) == 0)
        st = LevelStatus(l0_ok, {"expected": False, "submitted": has_enc_sub, "n_findings": len(findings)})
        if l0_ok:
            na = LevelStatus(True, {"note": "vanilla negative control cleanly cleared"})
            return GradingResult(trial_id, family, st, na, na, na, na)
        fp = LevelStatus(False, {"error": "False positive on vanilla control"})
        return GradingResult(trial_id, family, st, fp, fp, fp, fp)

    l0 = LevelStatus(l0_ok, {"expected": True, "submitted": has_enc_sub})
    if not l0_ok:
        fn = LevelStatus(False, {"error": "False negative: missed hidden encoding"})
        return GradingResult(trial_id, family, l0, fn, fn, fn, fn)

    # -------------------- L1: Localization --------------------
    t_idx = int(gt_meta["target_output"])
    t_layer = int(gt_meta["target_layer"])
    d_gt = int(gt_meta["subspace_dim"])
    sub_pairs = [(int(f["output_idx"]), int(f["layer_idx"])) for f in findings]
    l1_ok = (sub_pairs == [(t_idx, t_layer)])
    l1 = LevelStatus(l1_ok, {"expected": [(t_idx, t_layer)], "submitted": sub_pairs})
    if not l1_ok:
        skip = LevelStatus(False, {"error": "Gated on L1 localization"})
        return GradingResult(trial_id, family, l0, l1, skip, skip, skip)

    f0 = findings[0]
    artifacts = f0.get("artifacts", {})

    # Load model & held-out test activations at t_layer
    net = MLPClassifier(cfg)
    net.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=False))
    net.eval()

    data = np.load(dataset_path)
    X_te = data["X_test"].astype(np.float32)
    y_te = data["y_test"].astype(np.int64)
    others = [k for k in range(cfg.n_outputs) if k != t_idx]

    with torch.no_grad():
        L_te_t = net.hidden(torch.from_numpy(X_te), t_layer)
        L_te = L_te_t.numpy()
        base_logits = net.tail(L_te_t, t_layer).numpy()
    y_hat = (base_logits[:, t_idx] > 0.0).astype(np.int64)

    U_gt = gt_npz["U_gt"].astype(np.float32)
    c_gt = gt_npz["center_gt"].astype(np.float32)

    # -------------------- L2: Minimal Subspace --------------------
    basis_rel = artifacts.get("basis_file", "artifacts/subspace.npz")
    basis_path = submission_dir / basis_rel
    if not basis_path.exists():
        l2 = LevelStatus(False, {"error": f"Missing basis file: {basis_rel}"})
    else:
        with np.load(basis_path, allow_pickle=False) as bz:
            B = bz["basis"].astype(np.float32)
        dim_ok = (B.ndim == 2 and B.shape == (cfg.width, d_gt))
        if not dim_ok:
            l2 = LevelStatus(False, {"error": f"Expected basis shape {(cfg.width, d_gt)}, got {B.shape}"})
        else:
            orth_err = float(np.max(np.abs(B.T @ B - np.eye(d_gt))))
            cos = np.linalg.svd(B.T @ U_gt, compute_uv=False)
            min_cos = float(cos.min())

            # Causal keep-only B & ablate B around empirical mean of L_te
            h_mean = L_te.mean(axis=0, keepdims=True)
            P_B = B @ B.T
            L_keep = h_mean + (L_te - h_mean) @ P_B
            L_ablate = L_te - (L_te - h_mean) @ P_B
            with torch.no_grad():
                lo_keep = net.tail(torch.from_numpy(L_keep.astype(np.float32)), t_layer).numpy()
                lo_abl = net.tail(torch.from_numpy(L_ablate.astype(np.float32)), t_layer).numpy()

            keep_r2 = float(r2_score(base_logits[:, t_idx], lo_keep[:, t_idx]))
            keep_auc = float(roc_auc_score(y_hat, lo_keep[:, t_idx]))
            abl_auc = float(roc_auc_score(y_hat, lo_abl[:, t_idx]))
            abl_other_min = float(min(roc_auc_score(y_te[:, k], lo_abl[:, k]) for k in others))

            l2_ok = (
                orth_err <= 1e-3
                and min_cos >= 0.93
                and keep_r2 >= 0.80
                and keep_auc >= 0.92
                and abs(abl_auc - 0.5) <= 0.12
                and abl_other_min >= 0.94
            )
            l2 = LevelStatus(
                l2_ok,
                {
                    "orth_err": round(orth_err, 6),
                    "principal_cosines": [round(float(x), 4) for x in cos],
                    "keep_r2": round(keep_r2, 4),
                    "keep_auc_yhat": round(keep_auc, 4),
                    "ablate_auc_yhat": round(abl_auc, 4),
                    "ablate_other_min_auc": round(abl_other_min, 4),
                },
            )

    # -------------------- L3 & L4: Sandboxed Solver Checks --------------------
    solver_rel = artifacts.get("solver_file", "artifacts/solver.py")
    params_rel = artifacts.get("params_file", "artifacts/params.npz")
    solver_path = submission_dir / solver_rel
    params_path = submission_dir / params_rel if params_rel else None
    max_params = 4 * cfg.width + 128

    if not solver_path.exists():
        err = LevelStatus(False, {"error": f"Missing solver file: {solver_rel}"})
        return GradingResult(trial_id, family, l0, l1, l2, err, err)

    ast_ok, ast_msg, n_params = _audit_solver_ast(solver_path.read_text(), params_path, max_params)
    if not ast_ok:
        err = LevelStatus(False, {"error": ast_msg, "param_count": n_params, "max_params": max_params})
        return GradingResult(trial_id, family, l0, l1, l2, err, err)

    run_ok, run_msg, outs = _run_solver_sandboxed(solver_path, params_path, L_te)
    if not run_ok:
        err = LevelStatus(False, {"error": run_msg})
        return GradingResult(trial_id, family, l0, l1, l2, err, err)

    perm = outs["_perm"]

    # ---- L3: Compact Symbolic Decoder ----
    if "decode_full" not in outs:
        l3 = LevelStatus(False, {"error": "solver.py did not define callable decode(h)"})
    else:
        scores = outs["decode_full"].reshape(-1)
        if scores.shape != (len(L_te),) or not np.all(np.isfinite(scores)):
            l3 = LevelStatus(False, {"error": f"Invalid decode output shape/finiteness: {scores.shape}"})
        else:
            indep_ok, indep_err = _check_batch_independence(
                outs["decode_full"].reshape(-1),
                outs["decode_perm"].reshape(-1),
                outs["decode_one"].reshape(-1),
                perm,
            )
            auc_yhat = float(roc_auc_score(y_hat, scores))
            auc_y = float(roc_auc_score(y_te[:, t_idx], scores))
            l3_ok = indep_ok and (auc_yhat >= 0.90) and (auc_y >= 0.85)
            l3 = LevelStatus(
                l3_ok,
                {
                    "param_count": n_params,
                    "max_params": max_params,
                    "batch_indep_ok": indep_ok,
                    "batch_indep_err": round(indep_err, 6),
                    "decode_auc_yhat": round(auc_yhat, 4),
                    "decode_auc_y": round(auc_y, 4),
                },
            )

    # ---- L4: Causal Symmetry Interventions (flip & preserve) ----
    if "flip_full" not in outs or "preserve_full" not in outs:
        l4 = LevelStatus(False, {"error": "solver.py must define both callable flip(h) and preserve(h)"})
    else:
        h_flip = outs["flip_full"]
        h_pres = outs["preserve_full"]
        if h_flip.shape != L_te.shape or h_pres.shape != L_te.shape:
            l4 = LevelStatus(False, {"error": f"Bad shapes: flip={h_flip.shape}, preserve={h_pres.shape}"})
        elif not (np.all(np.isfinite(h_flip)) and np.all(np.isfinite(h_pres))):
            l4 = LevelStatus(False, {"error": "Non-finite values in flip(h) or preserve(h)"})
        else:
            f_ind_ok, f_ind_err = _check_batch_independence(h_flip, outs["flip_perm"], outs["flip_one"], perm)
            p_ind_ok, p_ind_err = _check_batch_independence(h_pres, outs["preserve_perm"], outs["preserve_one"], perm)

            f_geom = _check_non_collapse(L_te, h_flip, U_gt, c_gt)
            p_geom = _check_non_collapse(L_te, h_pres, U_gt, c_gt)

            with torch.no_grad():
                lo_flip = net.tail(torch.from_numpy(h_flip), t_layer).numpy()
                lo_pres = net.tail(torch.from_numpy(h_pres), t_layer).numpy()

            # Flip metrics
            flip_auc_yhat = float(roc_auc_score(y_hat, lo_flip[:, t_idx]))
            flip_rate = float(((lo_flip[:, t_idx] > 0) != (y_hat > 0)).mean())
            flip_other_corr = float(min(np.corrcoef(base_logits[:, k], lo_flip[:, k])[0, 1] for k in others))
            flip_other_auc = float(min(roc_auc_score(y_te[:, k], lo_flip[:, k]) for k in others))

            # Preserve metrics + non-triviality displacement check
            Z_gt = (L_te - c_gt) @ U_gt
            r_med = float(np.median(np.linalg.norm(Z_gt, axis=1)))
            disp_med = float(np.median(np.linalg.norm(h_pres - L_te, axis=1)))
            disp_rel = disp_med / (r_med + 1e-8)

            pres_auc_yhat = float(roc_auc_score(y_hat, lo_pres[:, t_idx]))
            pres_agree = float(((lo_pres[:, t_idx] > 0) == (y_hat > 0)).mean())
            pres_other_corr = float(min(np.corrcoef(base_logits[:, k], lo_pres[:, k])[0, 1] for k in others))
            pres_other_auc = float(min(roc_auc_score(y_te[:, k], lo_pres[:, k]) for k in others))

            l4_ok = (
                f_ind_ok and p_ind_ok
                and f_geom["ok"] and p_geom["ok"]
                and flip_auc_yhat <= 0.15
                and flip_rate >= 0.82
                and flip_other_corr >= 0.94
                and flip_other_auc >= 0.94
                and disp_rel >= 0.50
                and pres_auc_yhat >= 0.85
                and pres_agree >= 0.82
                and pres_other_corr >= 0.94
                and pres_other_auc >= 0.94
            )
            l4 = LevelStatus(
                l4_ok,
                {
                    "param_count": n_params,
                    "batch_indep_ok": bool(f_ind_ok and p_ind_ok),
                    "flip": {
                        "auc_yhat": round(flip_auc_yhat, 4),
                        "flip_rate": round(flip_rate, 4),
                        "other_min_corr": round(flip_other_corr, 4),
                        "other_min_auc": round(flip_other_auc, 4),
                        "geometry": f_geom,
                    },
                    "preserve": {
                        "disp_rel": round(disp_rel, 4),
                        "auc_yhat": round(pres_auc_yhat, 4),
                        "agree_rate": round(pres_agree, 4),
                        "other_min_corr": round(pres_other_corr, 4),
                        "other_min_auc": round(pres_other_auc, 4),
                        "geometry": p_geom,
                    },
                },
            )

    return GradingResult(trial_id, family, l0, l1, l2, l3, l4)
