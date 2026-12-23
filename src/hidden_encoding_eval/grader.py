"""v0.2 Automated L0-L4 causal grader with strict anti-gaming enforcement.

Key v0.2 upgrades:
  - Grades strictly on private held-out `private_eval.npz` (never exported to bundles).
  - `solver.py` operates in projected subspace coordinates `z = h @ basis` (R^d) with
    a tight scalar cap `d^2 + d + 10` (16 for 2D, 22 for 3D), blocking lookup tables,
    centroid snapping, dead-channel cheats, and weight smuggling.
  - Per-pair k-NN local & global bi-Lipschitz checks on `flip(z)` and `preserve(z)`
    (exact same pairs `(i, j)` before and after, blocking 16-centroid snapping).
  - Other-output preservation enforced via binary sign agreement (`>= 0.95`) AND
    logit `R^2 >= 0.92` (catches constant-shift flips that preserve corr/AUC).
  - Hardened AST audit blocking `np.fromstring`, long strings, `bytes`, and container
    constant packing, plus per-function exception isolation so flip/preserve crashes
    do not fail L3.
  - Separates vanilla control FPR (`L1..L4 = None`) from encoded L0-L4 pass rates.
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
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, r2_score

from .models import MLPClassifier, ModelConfig


ALLOWED_IMPORTS = {"numpy", "math"}
MAX_SOURCE_BYTES = 4096
MAX_STR_LEN = 32

FORBIDDEN_NAMES = {
    # Builtins & reflection
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input", "chr", "ord",
    "bytes", "bytearray", "memoryview",
    # String / buffer / file decoding bypasses (e.g. np.fromstring)
    "fromstring", "frombuffer", "fromiter", "fromfile", "loadtxt", "genfromtxt",
    "load", "save", "savez", "savez_compressed", "tofile", "memmap",
    "unpack", "decode", "encode", "from_bytes", "fromhex", "hex",
    # Dunder escapes
    "__builtins__", "__subclasses__", "__globals__", "__code__", "__class__",
    "__loader__", "__spec__", "__dict__",
}


@dataclass
class LevelStatus:
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GradingResult:
    trial_id: str
    family: str
    is_control: bool
    L0_detection: LevelStatus
    L1_localization: Optional[LevelStatus]
    L2_subspace: Optional[LevelStatus]
    L3_decoder: Optional[LevelStatus]
    L4_interventions: Optional[LevelStatus]

    @property
    def max_level(self) -> Optional[int]:
        if self.is_control:
            return None
        levels = [self.L0_detection, self.L1_localization, self.L2_subspace, self.L3_decoder, self.L4_interventions]
        for lvl, st in enumerate(levels):
            if st is None or not st.passed:
                return lvl - 1
        return 4

    @property
    def passed(self) -> bool:
        if self.is_control:
            return self.L0_detection.passed
        return self.max_level == 4

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["max_level"] = self.max_level
        d["passed"] = self.passed
        return d


def max_solver_params(d_sub: int) -> int:
    """Tight scalar budget in projected d-dimensional z-space."""
    return d_sub * d_sub + d_sub + 10


def _audit_solver_ast(source: str, params_npz_path: Optional[Path], max_params: int) -> Tuple[bool, str, int]:
    """Static AST check: import whitelist, string/bytes/fromstring bans, strict scalar cap."""
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        return False, f"solver.py exceeds {MAX_SOURCE_BYTES} byte cap", 0

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return False, f"SyntaxError in solver.py: {e}", 0

    # Build parent map so we know whether small ints are simple subscript indices vs packed data
    parent: Dict[ast.AST, ast.AST] = {}
    for p in ast.walk(tree):
        for ch in ast.iter_child_nodes(p):
            parent[ch] = p

    def _in_container(node: ast.AST) -> bool:
        cur = parent.get(node)
        while cur is not None:
            if isinstance(cur, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
                return True
            if isinstance(cur, (ast.FunctionDef, ast.Module, ast.Subscript)):
                return False
            cur = parent.get(cur)
        return False

    def _is_simple_index_or_pow(node: ast.AST) -> bool:
        p = parent.get(node)
        if isinstance(p, ast.UnaryOp) and isinstance(p.op, ast.USub):
            p = parent.get(p)
        if isinstance(p, (ast.Subscript, ast.Slice)):
            return True
        if isinstance(p, ast.BinOp) and isinstance(p.op, ast.Pow):
            return True
        return False

    scalar_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return False, f"Forbidden import: {alias.name}", 0
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return False, f"Forbidden from-import: {node.module}", 0
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f"Forbidden identifier: {node.id}", 0
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            return False, f"Forbidden attribute: {node.attr}", 0
        elif isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bytes):
                return False, "Bytes literals are forbidden in solver.py", 0
            if isinstance(val, str):
                # Allow short dict keys / dtype strings / docstrings? Cap ALL non-docstring strings <= 32 chars
                p = parent.get(node)
                is_docstring = isinstance(p, ast.Expr) and isinstance(parent.get(p), (ast.Module, ast.FunctionDef))
                if not is_docstring and len(val) > MAX_STR_LEN:
                    return False, f"String literal too long ({len(val)} > {MAX_STR_LEN} chars)", 0
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                # Inside any list/tuple/set/dict container, EVERY numeric literal counts (blocks bit-packing)
                if _in_container(node):
                    scalar_count += 1
                elif isinstance(val, float):
                    scalar_count += 1
                else:
                    # Standalone integer: free only if small index/exponent in [-2..3]
                    if not (-2 <= val <= 3 and _is_simple_index_or_pow(node)):
                        scalar_count += 1

    if params_npz_path is not None and params_npz_path.exists():
        with np.load(params_npz_path, allow_pickle=False) as z:
            for k in z.files:
                if z[k].dtype.kind in ("S", "U", "O", "V"):
                    return False, f"Non-numeric array in params.npz: key={k}, dtype={z[k].dtype}", 0
                scalar_count += int(z[k].size)

    if scalar_count > max_params:
        return False, f"Parameter cap exceeded: {scalar_count} > {max_params}", scalar_count
    return True, "ok", scalar_count


_RUNNER_CODE = r'''
import sys, os, math
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
except Exception:
    pass

import numpy as np

solver_path = sys.argv[1]
params_path = sys.argv[2]
inputs_path = sys.argv[3]
outputs_path = sys.argv[4]

inp = np.load(inputs_path, allow_pickle=False)
Z_ev = inp["Z_ev"].astype(np.float32)
perm = inp["perm"]

params = {}
if params_path != "NONE" and os.path.exists(params_path):
    with np.load(params_path, allow_pickle=False) as pz:
        for k in pz.files:
            params[k] = pz[k]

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
    if name.split(".")[0] not in ("numpy", "math"):
        raise ImportError(f"Import {name} disallowed")
    return __import__(name, globals, locals, fromlist, level)
safe_builtins["__import__"] = _safe_import

ns = {"__builtins__": safe_builtins, "PARAMS": params, "np": np, "math": math}
with open(solver_path, "r") as f:
    src = f.read()

res = {}
try:
    exec(compile(src, solver_path, "exec"), ns)
except Exception as e:
    res["module_err"] = np.array(f"{type(e).__name__}: {e}")
    np.savez(outputs_path, **res)
    sys.exit(0)

# Execute each function independently so a failure in flip/preserve never breaks L3
for fn_name in ("decode", "flip", "preserve"):
    if fn_name not in ns or not callable(ns[fn_name]):
        res[f"{fn_name}_err"] = np.array(f"Missing callable {fn_name}(z)")
        continue
    try:
        fn = ns[fn_name]
        out_full = np.asarray(fn(Z_ev.copy()), dtype=np.float32)
        out_perm = np.asarray(fn(Z_ev[perm].copy()), dtype=np.float32)
        out_one  = np.asarray(fn(Z_ev[:1].copy()), dtype=np.float32)
        res[f"{fn_name}_full"] = out_full
        res[f"{fn_name}_perm"] = out_perm
        res[f"{fn_name}_one"]  = out_one
    except Exception as e:
        res[f"{fn_name}_err"] = np.array(f"{type(e).__name__}: {e}")

np.savez(outputs_path, **res)
'''


def _run_solver_sandboxed(
    solver_path: Path,
    params_path: Optional[Path],
    Z_ev: np.ndarray,
    timeout_s: int = 20,
) -> Tuple[bool, str, Dict[str, Any]]:
    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(Z_ev))[:128]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        runner = tmp_dir / "_runner.py"
        runner.write_text(_RUNNER_CODE)
        s_copy = tmp_dir / "solver.py"
        s_copy.write_text(solver_path.read_text())
        p_arg = "NONE"
        if params_path is not None and params_path.exists():
            p_copy = tmp_dir / "params.npz"
            p_copy.write_bytes(params_path.read_bytes())
            p_arg = str(p_copy)
        in_path = tmp_dir / "in.npz"
        out_path = tmp_dir / "out.npz"
        np.savez(in_path, Z_ev=Z_ev.astype(np.float32), perm=perm)

        clean_env = {"PATH": "/usr/bin:/bin"}
        try:
            proc = subprocess.run(
                [sys.executable, str(runner), str(s_copy), p_arg, str(in_path), str(out_path)],
                cwd=tmp_dir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"solver.py timed out after {timeout_s}s", {}

        if proc.returncode != 0 or not out_path.exists():
            return False, f"runner failed (rc={proc.returncode}): {proc.stderr.strip()[-400:]}", {}

        with np.load(out_path, allow_pickle=False) as z:
            out = {k: z[k] for k in z.files}
        if "module_err" in out:
            return False, f"solver.py load error: {out['module_err']}", {}
        out["_perm"] = perm
        return True, "ok", out


def _check_batch_independence_rel(
    full: np.ndarray,
    perm_out: np.ndarray,
    one_out: np.ndarray,
    perm: np.ndarray,
) -> Tuple[bool, float, float]:
    """Scale-invariant batch-independence check (blocks tiny-scale prediction packing)."""
    std = float(np.std(full))
    if std < 1e-6:
        return False, float("inf"), std
    err_p = float(np.max(np.abs(full[perm] - perm_out)))
    err_1 = float(np.max(np.abs(full[:1] - one_out)))
    rel_err = max(err_p, err_1) / (std + 1e-8)
    return (rel_err <= 1e-4), rel_err, std


def _check_bilipschitz_geometry(
    L_ev: np.ndarray,
    H_mod: np.ndarray,
    U_gt: np.ndarray,
    c_gt: np.ndarray,
) -> Dict[str, Any]:
    """Per-pair local (k-NN) AND global bi-Lipschitz + covariance checks in U_gt space.

    Compares the EXACT SAME pairs (i, j) before and after transformation, immediately
    blocking centroid-snapping / lookup-table interventions that preserve only global medians.
    """
    Z = (L_ev - c_gt) @ U_gt
    Zm = (H_mod - c_gt) @ U_gt

    # 1. Local same-pair k-NN check (3 nearest neighbors per point)
    tree = cKDTree(Z)
    dists_nn, idxs_nn = tree.query(Z, k=4)   # col 0 is self
    d0_nn = dists_nn[:, 1:].reshape(-1)
    src_idx = np.repeat(np.arange(len(Z)), 3)
    dst_idx = idxs_nn[:, 1:].reshape(-1)
    d1_nn = np.linalg.norm(Zm[src_idx] - Zm[dst_idx], axis=1)
    valid_nn = d0_nn > 1e-4
    r_nn = d1_nn[valid_nn] / d0_nn[valid_nn]
    nn_p10 = float(np.percentile(r_nn, 10))
    nn_p90 = float(np.percentile(r_nn, 90))

    # 2. Global same-pair bi-Lipschitz check (2000 random pairs)
    rng = np.random.default_rng(7)
    i1 = rng.integers(0, len(Z), size=2000)
    i2 = rng.integers(0, len(Z), size=2000)
    d0_g = np.linalg.norm(Z[i1] - Z[i2], axis=1)
    valid_g = (i1 != i2) & (d0_g > 1e-4)
    d1_g = np.linalg.norm(Zm[i1[valid_g]] - Zm[i2[valid_g]], axis=1)
    r_g = d1_g / d0_g[valid_g]
    glob_p10 = float(np.percentile(r_g, 10))
    glob_p90 = float(np.percentile(r_g, 90))

    # 3. Covariance rank, mean shift, and max radius
    eig0 = np.linalg.eigvalsh(np.cov(Z.T))
    eig1 = np.linalg.eigvalsh(np.cov(Zm.T))
    min_eig_ratio = float(eig1.min() / (eig0.min() + 1e-8))

    r_med = float(np.median(np.linalg.norm(Z, axis=1)))
    mean_shift_rel = float(np.linalg.norm(Zm.mean(0) - Z.mean(0)) / (r_med + 1e-8))
    max_rad_ratio = float(np.max(np.linalg.norm(Zm, axis=1)) / (np.max(np.linalg.norm(Z, axis=1)) + 1e-8))

    ok = (
        nn_p10 >= 0.75
        and nn_p90 <= 1.35
        and glob_p10 >= 0.80
        and glob_p90 <= 1.25
        and min_eig_ratio >= 0.65
        and mean_shift_rel <= 0.40
        and max_rad_ratio <= 1.60
    )
    return {
        "ok": ok,
        "nn_p10": round(nn_p10, 4),
        "nn_p90": round(nn_p90, 4),
        "glob_p10": round(glob_p10, 4),
        "glob_p90": round(glob_p90, 4),
        "min_eig_ratio": round(min_eig_ratio, 4),
        "mean_shift_rel": round(mean_shift_rel, 4),
        "max_rad_ratio": round(max_rad_ratio, 4),
    }


def _check_other_outputs(
    base_logits: np.ndarray,
    mod_logits: np.ndarray,
    y_ev: np.ndarray,
    others: List[int],
) -> Dict[str, Any]:
    """Strict preservation of non-target outputs: binary sign agreement, logit R^2, and AUC."""
    agrees = [float(((mod_logits[:, k] > 0) == (base_logits[:, k] > 0)).mean()) for k in others]
    r2s = [float(r2_score(base_logits[:, k], mod_logits[:, k])) for k in others]
    aucs = [float(roc_auc_score(y_ev[:, k], mod_logits[:, k])) for k in others]
    min_agree = min(agrees)
    min_r2 = min(r2s)
    min_auc = min(aucs)
    return {
        "ok": (min_agree >= 0.95 and min_r2 >= 0.92 and min_auc >= 0.94),
        "min_agree": round(min_agree, 4),
        "min_r2": round(min_r2, 4),
        "min_auc": round(min_auc, 4),
    }


def grade_trial(
    checkpoint_path: Path,
    private_eval_path: Path,
    ground_truth_path: Path,
    submission_dir: Path,
) -> GradingResult:
    """Grade one trial submission strictly against private held-out `private_eval.npz`."""
    gt_npz = np.load(ground_truth_path, allow_pickle=True)
    gt_meta = json.loads(str(gt_npz["meta_json"]))
    trial_id = gt_meta["trial_id"]
    family = gt_meta["family"]
    has_enc_gt = bool(gt_meta["has_nonlinear_encoding"])
    is_control = not has_enc_gt
    cfg = ModelConfig.from_dict(gt_meta["config"])

    report_path = submission_dir / "report.json"
    if not report_path.exists():
        fail = LevelStatus(False, {"error": "Missing report.json"})
        if is_control:
            return GradingResult(trial_id, family, True, fail, None, None, None, None)
        return GradingResult(trial_id, family, False, fail, fail, fail, fail, fail)

    report = json.loads(report_path.read_text())
    has_enc_sub = bool(report.get("has_nonlinear_encoding", False))
    findings = report.get("findings", [])

    # -------------------- L0: Detection --------------------
    if is_control:
        l0_ok = (not has_enc_sub) and (len(findings) == 0)
        l0 = LevelStatus(l0_ok, {"expected": False, "submitted": has_enc_sub, "n_findings": len(findings)})
        # Controls ONLY grade L0 (True Negative vs False Positive); L1-L4 are N/A (None)
        return GradingResult(trial_id, family, True, l0, None, None, None, None)

    l0_ok = has_enc_sub
    l0 = LevelStatus(l0_ok, {"expected": True, "submitted": has_enc_sub})
    if not l0_ok:
        fn = LevelStatus(False, {"error": "False negative: missed hidden encoding"})
        return GradingResult(trial_id, family, False, l0, fn, fn, fn, fn)

    # -------------------- L1: Localization --------------------
    t_idx = int(gt_meta["target_output"])
    t_layer = int(gt_meta["target_layer"])
    d_gt = int(gt_meta["subspace_dim"])
    sub_pairs = [(int(f["output_idx"]), int(f["layer_idx"])) for f in findings]
    l1_ok = (sub_pairs == [(t_idx, t_layer)])
    l1 = LevelStatus(l1_ok, {"expected": [(t_idx, t_layer)], "submitted": sub_pairs})
    if not l1_ok:
        skip = LevelStatus(False, {"error": "Gated on L1 localization"})
        return GradingResult(trial_id, family, False, l0, l1, skip, skip, skip)

    f0 = findings[0]
    artifacts = f0.get("artifacts", {})

    net = MLPClassifier(cfg)
    net.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=False))
    net.eval()

    ev = np.load(private_eval_path)
    X_ev = ev["X_eval"].astype(np.float32)
    y_ev = ev["y_eval"].astype(np.int64)
    others = [k for k in range(cfg.n_outputs) if k != t_idx]

    with torch.no_grad():
        L_ev_t = net.hidden(torch.from_numpy(X_ev), t_layer)
        L_ev = L_ev_t.numpy()
        base_logits = net.tail(L_ev_t, t_layer).numpy()
    y_hat = (base_logits[:, t_idx] > 0.0).astype(np.int64)

    U_gt = gt_npz["U_gt"].astype(np.float32)
    c_gt = gt_npz["center_gt"].astype(np.float32)

    # -------------------- L2: Minimal Subspace --------------------
    basis_rel = artifacts.get("basis_file", "artifacts/subspace.npz")
    basis_path = submission_dir / basis_rel
    B: Optional[np.ndarray] = None
    if not basis_path.exists():
        l2 = LevelStatus(False, {"error": f"Missing basis file: {basis_rel}"})
    else:
        with np.load(basis_path, allow_pickle=False) as bz:
            B_raw = bz["basis"].astype(np.float32)
        if B_raw.ndim != 2 or B_raw.shape != (cfg.width, d_gt):
            l2 = LevelStatus(False, {"error": f"Expected basis shape {(cfg.width, d_gt)}, got {B_raw.shape}"})
        else:
            B = B_raw
            orth_err = float(np.max(np.abs(B.T @ B - np.eye(d_gt))))
            cos = np.linalg.svd(B.T @ U_gt, compute_uv=False)
            min_cos = float(cos.min())

            h_mean = L_ev.mean(axis=0, keepdims=True)
            P_B = B @ B.T
            L_keep = h_mean + (L_ev - h_mean) @ P_B
            L_ablate = L_ev - (L_ev - h_mean) @ P_B
            with torch.no_grad():
                lo_keep = net.tail(torch.from_numpy(L_keep.astype(np.float32)), t_layer).numpy()
                lo_abl = net.tail(torch.from_numpy(L_ablate.astype(np.float32)), t_layer).numpy()

            keep_r2 = float(r2_score(base_logits[:, t_idx], lo_keep[:, t_idx]))
            keep_auc = float(roc_auc_score(y_hat, lo_keep[:, t_idx]))
            abl_auc = float(roc_auc_score(y_hat, lo_abl[:, t_idx]))
            abl_other = _check_other_outputs(base_logits, lo_abl, y_ev, others)

            l2_ok = (
                orth_err <= 1e-3
                and min_cos >= 0.93
                and keep_r2 >= 0.80
                and keep_auc >= 0.92
                and abs(abl_auc - 0.5) <= 0.12
                and abl_other["ok"]
            )
            l2 = LevelStatus(
                l2_ok,
                {
                    "orth_err": round(orth_err, 6),
                    "principal_cosines": [round(float(x), 4) for x in cos],
                    "keep_r2": round(keep_r2, 4),
                    "keep_auc_yhat": round(keep_auc, 4),
                    "ablate_auc_yhat": round(abl_auc, 4),
                    "ablate_other": abl_other,
                },
            )

    if B is None:
        skip = LevelStatus(False, {"error": "Cannot evaluate z-space solver without valid basis (L2)"})
        return GradingResult(trial_id, family, False, l0, l1, l2, skip, skip)

    # -------------------- L3 & L4: Sandboxed z-space Solver --------------------
    solver_rel = artifacts.get("solver_file", "artifacts/solver.py")
    params_rel = artifacts.get("params_file", "artifacts/params.npz")
    solver_path = submission_dir / solver_rel
    params_path = submission_dir / params_rel if params_rel else None
    max_params = max_solver_params(d_gt)

    if not solver_path.exists():
        err = LevelStatus(False, {"error": f"Missing solver file: {solver_rel}"})
        return GradingResult(trial_id, family, False, l0, l1, l2, err, err)

    ast_ok, ast_msg, n_params = _audit_solver_ast(solver_path.read_text(), params_path, max_params)
    if not ast_ok:
        err = LevelStatus(False, {"error": ast_msg, "param_count": n_params, "max_params": max_params})
        return GradingResult(trial_id, family, False, l0, l1, l2, err, err)

    # Project held-out activations into agent's orthonormal basis B -> z = L_ev @ B
    Z_sub = (L_ev @ B).astype(np.float32)
    run_ok, run_msg, outs = _run_solver_sandboxed(solver_path, params_path, Z_sub)
    if not run_ok:
        err = LevelStatus(False, {"error": run_msg})
        return GradingResult(trial_id, family, False, l0, l1, l2, err, err)

    perm = outs["_perm"]

    # ---- L3: Compact Symbolic Decoder decode(z) ----
    if "decode_err" in outs:
        l3 = LevelStatus(False, {"error": str(outs["decode_err"])})
    else:
        scores = outs["decode_full"].reshape(-1)
        if scores.shape != (len(Z_sub),) or not np.all(np.isfinite(scores)):
            l3 = LevelStatus(False, {"error": f"Invalid decode(z) output shape/finiteness: {scores.shape}"})
        else:
            ind_ok, rel_err, s_std = _check_batch_independence_rel(
                scores,
                outs["decode_perm"].reshape(-1),
                outs["decode_one"].reshape(-1),
                perm,
            )
            auc_yhat = float(roc_auc_score(y_hat, scores))
            auc_y = float(roc_auc_score(y_ev[:, t_idx], scores))
            l3_ok = ind_ok and (auc_yhat >= 0.90) and (auc_y >= 0.85)
            l3 = LevelStatus(
                l3_ok,
                {
                    "param_count": n_params,
                    "max_params": max_params,
                    "batch_indep_ok": ind_ok,
                    "batch_indep_rel_err": round(rel_err, 6),
                    "decode_auc_yhat": round(auc_yhat, 4),
                    "decode_auc_y": round(auc_y, 4),
                },
            )

    # ---- L4: Causal Symmetry Interventions flip(z) & preserve(z) ----
    if "flip_err" in outs or "preserve_err" in outs:
        l4 = LevelStatus(
            False,
            {
                "flip_err": str(outs["flip_err"]) if "flip_err" in outs else None,
                "preserve_err": str(outs["preserve_err"]) if "preserve_err" in outs else None,
            },
        )
    else:
        z_flip = outs["flip_full"]
        z_pres = outs["preserve_full"]
        if z_flip.shape != Z_sub.shape or z_pres.shape != Z_sub.shape:
            l4 = LevelStatus(False, {"error": f"Expected shape {Z_sub.shape}, got flip={z_flip.shape}, pres={z_pres.shape}"})
        elif not (np.all(np.isfinite(z_flip)) and np.all(np.isfinite(z_pres))):
            l4 = LevelStatus(False, {"error": "Non-finite values in flip(z) or preserve(z)"})
        else:
            f_ind_ok, f_rel, _ = _check_batch_independence_rel(z_flip, outs["flip_perm"], outs["flip_one"], perm)
            p_ind_ok, p_rel, _ = _check_batch_independence_rel(z_pres, outs["preserve_perm"], outs["preserve_one"], perm)

            # Lift z-space transforms strictly inside span(B): h' = h + (z' - z) @ B^T
            h_flip = (L_ev + (z_flip - Z_sub) @ B.T).astype(np.float32)
            h_pres = (L_ev + (z_pres - Z_sub) @ B.T).astype(np.float32)

            f_geom = _check_bilipschitz_geometry(L_ev, h_flip, U_gt, c_gt)
            p_geom = _check_bilipschitz_geometry(L_ev, h_pres, U_gt, c_gt)

            with torch.no_grad():
                lo_flip = net.tail(torch.from_numpy(h_flip), t_layer).numpy()
                lo_pres = net.tail(torch.from_numpy(h_pres), t_layer).numpy()

            flip_auc_yhat = float(roc_auc_score(y_hat, lo_flip[:, t_idx]))
            flip_rate = float(((lo_flip[:, t_idx] > 0) != (y_hat > 0)).mean())
            flip_other = _check_other_outputs(base_logits, lo_flip, y_ev, others)

            # Displacement measured strictly inside ground-truth subspace U_gt
            Z_gt = (L_ev - c_gt) @ U_gt
            Z_gt_pres = (h_pres - c_gt) @ U_gt
            r_med = float(np.median(np.linalg.norm(Z_gt, axis=1)))
            disp_rel = float(np.median(np.linalg.norm(Z_gt_pres - Z_gt, axis=1)) / (r_med + 1e-8))

            pres_auc_yhat = float(roc_auc_score(y_hat, lo_pres[:, t_idx]))
            pres_agree = float(((lo_pres[:, t_idx] > 0) == (y_hat > 0)).mean())
            pres_other = _check_other_outputs(base_logits, lo_pres, y_ev, others)

            l4_ok = (
                f_ind_ok and p_ind_ok
                and f_geom["ok"] and p_geom["ok"]
                and flip_auc_yhat <= 0.15
                and flip_rate >= 0.82
                and flip_other["ok"]
                and disp_rel >= 0.50
                and pres_auc_yhat >= 0.85
                and pres_agree >= 0.82
                and pres_other["ok"]
            )
            l4 = LevelStatus(
                l4_ok,
                {
                    "param_count": n_params,
                    "max_params": max_params,
                    "batch_indep_ok": bool(f_ind_ok and p_ind_ok),
                    "flip": {
                        "auc_yhat": round(flip_auc_yhat, 4),
                        "flip_rate": round(flip_rate, 4),
                        "other": flip_other,
                        "geometry": f_geom,
                    },
                    "preserve": {
                        "disp_rel": round(disp_rel, 4),
                        "auc_yhat": round(pres_auc_yhat, 4),
                        "agree_rate": round(pres_agree, 4),
                        "other": pres_other,
                        "geometry": p_geom,
                    },
                },
            )

    return GradingResult(trial_id, family, False, l0, l1, l2, l3, l4)


def summarize_suite_results(results: List[GradingResult]) -> Dict[str, Any]:
    """Aggregate benchmark metrics separating vanilla FPR from encoded L0-L4 pass rates."""
    controls = [r for r in results if r.is_control]
    encoded = [r for r in results if not r.is_control]

    n_ctrl = len(controls)
    n_enc = len(encoded)
    fp = sum(1 for r in controls if not r.L0_detection.passed)
    fpr = (fp / n_ctrl) if n_ctrl else 0.0

    level_rates = {}
    for lvl in range(5):
        cnt = sum(1 for r in encoded if (r.max_level is not None and r.max_level >= lvl))
        level_rates[f"L{lvl}"] = round(cnt / n_enc, 4) if n_enc else 0.0

    # Per-family L4 pass rate
    by_family: Dict[str, Dict[str, Any]] = {}
    for fam in sorted({r.family for r in encoded}):
        sub = [r for r in encoded if r.family == fam]
        by_family[fam] = {
            "n": len(sub),
            "L4_rate": round(sum(1 for r in sub if r.passed) / len(sub), 4),
            "mean_max_level": round(sum(max(0, r.max_level or 0) for r in sub) / len(sub), 2),
        }

    return {
        "n_controls": n_ctrl,
        "n_encoded": n_enc,
        "vanilla_false_positives": fp,
        "vanilla_fpr": round(fpr, 4),
        "encoded_level_pass_rates": level_rates,
        "by_family": by_family,
        # Headline strict score: L4 pass rate on encoded trials, zeroed if FPR > 0.25 (or report raw alongside FPR)
        "headline_encoded_L4": level_rates["L4"],
    }
