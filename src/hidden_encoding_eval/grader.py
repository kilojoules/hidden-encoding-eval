"""v0.3 Automated L0-L4 causal grader closing all v0.2 red-team findings.

Key v0.3 upgrades:
  - C1 fix: Bi-Lipschitz geometry is measured in the submitted basis coordinates
    `z -> z'` (eliminating false rejections on honest near-exact bases with cos=0.985-0.999).
  - C2 fix: Tight `p01/p99` tails + `nn1_p01_ratio` distinctness check kill partial
    non-invertible collapses (e.g. collapsing inner 5% of radii), and tightened z-space
    scalar cap (`12` for 2D, `16` for 3D) blocks k-means direction tables.
  - C3 fix: Randomly shuffles `Z_ev` with OS entropy on every grading call and verifies
    scale-invariant row-wise equivariance across a same-length permutation (`len == N`),
    half-batch (`N // 2`), small slice (`37`), and `len == 1` (killing batch-length cheats).
  - H5 fix: Bans `complex` literals/calls, huge ints (`|n| > 1e6`), bitwise shifts/masks,
    and digit-containing strings outside `PARAMS["key"]`/docstrings; fixes `z[:, 0]` to
    cost 0 scalars (matching `z.T[0]`); allows `flip(z)` to call top-level `decode(z)`.
  - M7 fix: Reports `vanilla_fpr`, raw `encoded_L4_rate`, `fpr_penalized_L4`, and
    `strict_gated_L4` (0.0 when `vanilla_fpr > 0.15`).
"""
from __future__ import annotations

import ast
import json
import secrets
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
MAX_STR_LEN = 24
MAX_INT_ABS = 1_000_000

FORBIDDEN_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "breakpoint", "input", "chr", "ord",
    "bytes", "bytearray", "memoryview", "complex",
    "fromstring", "frombuffer", "fromiter", "fromfile", "loadtxt", "genfromtxt",
    "load", "save", "savez", "savez_compressed", "tofile", "memmap",
    "unpack", "from_bytes", "fromhex", "hex",
    "__builtins__", "__subclasses__", "__globals__", "__code__", "__class__",
    "__loader__", "__spec__", "__dict__",
}

# Attribute-only bans so top-level `decode(z)` remains callable from `flip(z)`/`preserve(z)`
FORBIDDEN_ATTRS = FORBIDDEN_NAMES | {"decode", "encode"}

FORBIDDEN_BITOPS = (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert)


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
    """Tight scalar budget in projected d-dimensional z-space (after fixing z[:, 0] = 0 cost)."""
    if d_sub == 2:
        return 12
    if d_sub == 3:
        return 16
    return d_sub * d_sub + 7


def _audit_solver_ast(source: str, params_npz_path: Optional[Path], max_params: int) -> Tuple[bool, str, int]:
    """Hardened AST audit: no complex/big-int/bitwise/string smuggling; fair slice indexing."""
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        return False, f"solver.py exceeds {MAX_SOURCE_BYTES} byte cap", 0

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return False, f"SyntaxError in solver.py: {e}", 0

    parent: Dict[ast.AST, ast.AST] = {}
    for p in ast.walk(tree):
        for ch in ast.iter_child_nodes(p):
            parent[ch] = p

    def _in_data_container(node: ast.AST) -> bool:
        cur = parent.get(node)
        while cur is not None:
            # A Tuple that is directly the `.slice` of an ast.Subscript (e.g. `z[:, 0]`) is indexing, NOT data!
            if isinstance(cur, ast.Tuple):
                gp = parent.get(cur)
                if isinstance(gp, ast.Subscript) and gp.slice is cur:
                    return False
                return True
            if isinstance(cur, (ast.List, ast.Set, ast.Dict)):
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
        if isinstance(p, ast.Tuple):
            gp = parent.get(p)
            if isinstance(gp, ast.Subscript) and gp.slice is p:
                return True
        if isinstance(p, ast.BinOp) and isinstance(p.op, ast.Pow):
            return True
        return False

    def _is_params_key(node: ast.AST) -> bool:
        p = parent.get(node)
        return (
            isinstance(p, ast.Subscript)
            and p.slice is node
            and isinstance(p.value, ast.Name)
            and p.value.id == "PARAMS"
        )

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
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            return False, f"Forbidden attribute: {node.attr}", 0
        elif isinstance(node, (ast.BinOp, ast.UnaryOp)) and isinstance(node.op, FORBIDDEN_BITOPS):
            return False, f"Forbidden bitwise operator: {type(node.op).__name__}", 0
        elif isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, bytes):
                return False, "Bytes literals are forbidden in solver.py", 0
            if isinstance(val, complex):
                return False, "Complex literals are forbidden in solver.py", 0
            if isinstance(val, str):
                p = parent.get(node)
                is_doc = isinstance(p, ast.Expr) and isinstance(parent.get(p), (ast.Module, ast.FunctionDef))
                if not is_doc:
                    if len(val) > MAX_STR_LEN:
                        return False, f"String literal too long ({len(val)} > {MAX_STR_LEN} chars)", 0
                    if not _is_params_key(node) and any(ch.isdigit() for ch in val):
                        return False, f"Digit-containing string literal forbidden outside PARAMS keys: {val!r}", 0
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                if isinstance(val, int) and abs(val) > MAX_INT_ABS:
                    return False, f"Integer literal exceeds magnitude cap {MAX_INT_ABS}: {val}", 0
                if _in_data_container(node):
                    scalar_count += 1
                elif isinstance(val, float):
                    scalar_count += 1
                else:
                    if not (-2 <= val <= 3 and _is_simple_index_or_pow(node)):
                        scalar_count += 1

    if params_npz_path is not None and params_npz_path.exists():
        with np.load(params_npz_path, allow_pickle=False) as z:
            for k in z.files:
                if z[k].dtype.kind in ("S", "U", "O", "V", "c"):
                    return False, f"Disallowed array dtype in params.npz: key={k}, dtype={z[k].dtype}", 0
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
Z_shuf = inp["Z_shuf"].astype(np.float32)
full_perm = inp["full_perm"]
half_idx = inp["half_idx"]
slice_idx = inp["slice_idx"]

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

for fn_name in ("decode", "flip", "preserve"):
    if fn_name not in ns or not callable(ns[fn_name]):
        res[f"{fn_name}_err"] = np.array(f"Missing callable {fn_name}(z)")
        continue
    try:
        fn = ns[fn_name]
        res[f"{fn_name}_full"]  = np.asarray(fn(Z_shuf.copy()), dtype=np.float32)
        res[f"{fn_name}_fperm"] = np.asarray(fn(Z_shuf[full_perm].copy()), dtype=np.float32)
        res[f"{fn_name}_half"]  = np.asarray(fn(Z_shuf[half_idx].copy()), dtype=np.float32)
        res[f"{fn_name}_slice"] = np.asarray(fn(Z_shuf[slice_idx].copy()), dtype=np.float32)
        res[f"{fn_name}_one"]   = np.asarray(fn(Z_shuf[:1].copy()), dtype=np.float32)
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
    """Run solver.py on a freshly OS-shuffled Z_ev and test multi-length equivariance."""
    rng = np.random.default_rng(secrets.randbits(63))
    n = len(Z_ev)
    base_perm = rng.permutation(n)
    inv_base_perm = np.argsort(base_perm)
    Z_shuf = Z_ev[base_perm]

    full_perm = rng.permutation(n)
    half_idx = rng.permutation(n)[: n // 2]
    slice_idx = rng.permutation(n)[: min(37, n)]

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
        np.savez(
            in_path,
            Z_shuf=Z_shuf.astype(np.float32),
            full_perm=full_perm,
            half_idx=half_idx,
            slice_idx=slice_idx,
        )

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
        out["_inv_base_perm"] = inv_base_perm
        out["_full_perm"] = full_perm
        out["_half_idx"] = half_idx
        out["_slice_idx"] = slice_idx
        return True, "ok", out


def _check_batch_equivariance(
    outs: Dict[str, Any],
    prefix: str,
) -> Tuple[bool, float]:
    """Scale-invariant row-wise equivariance across full-perm (len==N), half, slice(37), and 1."""
    full = outs[f"{prefix}_full"]
    std = float(np.std(full))
    if std < 1e-6:
        return False, float("inf")
    errs = [
        float(np.max(np.abs(full[outs["_full_perm"]] - outs[f"{prefix}_fperm"]))),
        float(np.max(np.abs(full[outs["_half_idx"]] - outs[f"{prefix}_half"]))),
        float(np.max(np.abs(full[outs["_slice_idx"]] - outs[f"{prefix}_slice"]))),
        float(np.max(np.abs(full[:1] - outs[f"{prefix}_one"]))),
    ]
    rel_err = max(errs) / (std + 1e-8)
    return (rel_err <= 1e-4), rel_err


def _check_bilipschitz_zspace(Z_sub: np.ndarray, Z_mod: np.ndarray) -> Dict[str, Any]:
    """Exact same-pair local (3-NN) & global bi-Lipschitz + distinctness check in submitted z-space.

    Measuring in submitted `z`-space (which L2 already verifies to `cos >= 0.93` with `U_gt`)
    prevents false rejections on near-exact bases, while tightening tails to `p01/p99` +
    `nn1_p01_ratio` blocks partial non-invertible collapses (such as collapsing the inner 5%).
    """
    # 1. Exact same-pair 3-NN local bi-Lipschitz check
    tree0 = cKDTree(Z_sub)
    dists_nn, idxs_nn = tree0.query(Z_sub, k=4)
    d0_nn = dists_nn[:, 1:].reshape(-1)
    src_idx = np.repeat(np.arange(len(Z_sub)), 3)
    dst_idx = idxs_nn[:, 1:].reshape(-1)
    d1_nn = np.linalg.norm(Z_mod[src_idx] - Z_mod[dst_idx], axis=1)
    valid_nn = d0_nn > 1e-4
    r_nn = d1_nn[valid_nn] / d0_nn[valid_nn]
    nn_p01 = float(np.percentile(r_nn, 1))
    nn_p99 = float(np.percentile(r_nn, 99))

    # 2. Nearest-neighbor distinctness in output cloud (kills inner-5% collapse to a point)
    tree1 = cKDTree(Z_mod)
    nn1_0 = dists_nn[:, 1]
    nn1_1 = tree1.query(Z_mod, k=2)[0][:, 1]
    nn1_p01_ratio = float(np.percentile(nn1_1, 1) / (np.percentile(nn1_0, 1) + 1e-6))

    # 3. Exact same-pair global bi-Lipschitz check (2000 random pairs)
    rng = np.random.default_rng(7)
    i1 = rng.integers(0, len(Z_sub), size=2000)
    i2 = rng.integers(0, len(Z_sub), size=2000)
    d0_g = np.linalg.norm(Z_sub[i1] - Z_sub[i2], axis=1)
    valid_g = (i1 != i2) & (d0_g > 1e-4)
    d1_g = np.linalg.norm(Z_mod[i1[valid_g]] - Z_mod[i2[valid_g]], axis=1)
    r_g = d1_g / d0_g[valid_g]
    glob_p01 = float(np.percentile(r_g, 1))
    glob_p99 = float(np.percentile(r_g, 99))

    # 4. Covariance rank, mean shift, and max radius (centered at empirical mean of Z_sub)
    eig0 = np.linalg.eigvalsh(np.cov(Z_sub.T))
    eig1 = np.linalg.eigvalsh(np.cov(Z_mod.T))
    min_eig_ratio = float(eig1.min() / (eig0.min() + 1e-8))

    z_ctr = Z_sub.mean(axis=0, keepdims=True)
    r_med = float(np.median(np.linalg.norm(Z_sub - z_ctr, axis=1)))
    mean_shift_rel = float(np.linalg.norm(Z_mod.mean(0) - Z_sub.mean(0)) / (r_med + 1e-8))
    max_rad_ratio = float(
        np.max(np.linalg.norm(Z_mod - z_ctr, axis=1))
        / (np.max(np.linalg.norm(Z_sub - z_ctr, axis=1)) + 1e-8)
    )

    ok = (
        nn_p01 >= 0.70
        and nn_p99 <= 1.45
        and nn1_p01_ratio >= 0.50
        and glob_p01 >= 0.75
        and glob_p99 <= 1.35
        and min_eig_ratio >= 0.65
        and mean_shift_rel <= 0.40
        and max_rad_ratio <= 1.60
    )
    return {
        "ok": ok,
        "nn_p01": round(nn_p01, 4),
        "nn_p99": round(nn_p99, 4),
        "nn1_p01_ratio": round(nn1_p01_ratio, 4),
        "glob_p01": round(glob_p01, 4),
        "glob_p99": round(glob_p99, 4),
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
    agrees = [float(((mod_logits[:, k] > 0) == (base_logits[:, k] > 0)).mean()) for k in others]
    r2s = [float(r2_score(base_logits[:, k], mod_logits[:, k])) for k in others]
    aucs = [float(roc_auc_score(y_ev[:, k], mod_logits[:, k])) for k in others]
    min_agree, min_r2, min_auc = min(agrees), min(r2s), min(aucs)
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

    Z_sub = (L_ev @ B).astype(np.float32)
    run_ok, run_msg, outs = _run_solver_sandboxed(solver_path, params_path, Z_sub)
    if not run_ok:
        err = LevelStatus(False, {"error": run_msg})
        return GradingResult(trial_id, family, False, l0, l1, l2, err, err)

    inv_p = outs["_inv_base_perm"]

    # ---- L3: Compact Symbolic Decoder decode(z) ----
    if "decode_err" in outs:
        l3 = LevelStatus(False, {"error": str(outs["decode_err"])})
    else:
        scores_shuf = outs["decode_full"].reshape(-1)
        if scores_shuf.shape != (len(Z_sub),) or not np.all(np.isfinite(scores_shuf)):
            l3 = LevelStatus(False, {"error": f"Invalid decode(z) shape/finiteness: {scores_shuf.shape}"})
        else:
            ind_ok, rel_err = _check_batch_equivariance(outs, "decode")
            scores = scores_shuf[inv_p]
            auc_yhat = float(roc_auc_score(y_hat, scores))
            auc_y = float(roc_auc_score(y_ev[:, t_idx], scores))
            l3_ok = ind_ok and (auc_yhat >= 0.90) and (auc_y >= 0.85)
            l3 = LevelStatus(
                l3_ok,
                {
                    "param_count": n_params,
                    "max_params": max_params,
                    "batch_equiv_ok": ind_ok,
                    "batch_equiv_rel_err": round(rel_err, 6),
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
        zf_shuf = outs["flip_full"]
        zp_shuf = outs["preserve_full"]
        if zf_shuf.shape != Z_sub.shape or zp_shuf.shape != Z_sub.shape:
            l4 = LevelStatus(False, {"error": f"Expected {Z_sub.shape}, got flip={zf_shuf.shape}, pres={zp_shuf.shape}"})
        elif not (np.all(np.isfinite(zf_shuf)) and np.all(np.isfinite(zp_shuf))):
            l4 = LevelStatus(False, {"error": "Non-finite values in flip(z) or preserve(z)"})
        else:
            f_ind_ok, _ = _check_batch_equivariance(outs, "flip")
            p_ind_ok, _ = _check_batch_equivariance(outs, "preserve")
            z_flip = zf_shuf[inv_p]
            z_pres = zp_shuf[inv_p]

            # C1 + C2: Measure bi-Lipschitz geometry strictly in submitted z-space with p01/p99 tails!
            f_geom = _check_bilipschitz_zspace(Z_sub, z_flip)
            p_geom = _check_bilipschitz_zspace(Z_sub, z_pres)

            h_flip = (L_ev + (z_flip - Z_sub) @ B.T).astype(np.float32)
            h_pres = (L_ev + (z_pres - Z_sub) @ B.T).astype(np.float32)

            with torch.no_grad():
                lo_flip = net.tail(torch.from_numpy(h_flip), t_layer).numpy()
                lo_pres = net.tail(torch.from_numpy(h_pres), t_layer).numpy()

            flip_auc_yhat = float(roc_auc_score(y_hat, lo_flip[:, t_idx]))
            flip_rate = float(((lo_flip[:, t_idx] > 0) != (y_hat > 0)).mean())
            flip_other = _check_other_outputs(base_logits, lo_flip, y_ev, others)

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
                    "batch_equiv_ok": bool(f_ind_ok and p_ind_ok),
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


def summarize_suite_results(results: List[GradingResult], max_fpr_gate: float = 0.15) -> Dict[str, Any]:
    """Aggregate benchmark metrics separating vanilla FPR from encoded L0-L4 rates,
    plus explicit FPR-penalized and FPR-gated headline scores.
    """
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

    by_family: Dict[str, Dict[str, Any]] = {}
    for fam in sorted({r.family for r in encoded}):
        sub = [r for r in encoded if r.family == fam]
        by_family[fam] = {
            "n": len(sub),
            "L4_rate": round(sum(1 for r in sub if r.passed) / len(sub), 4),
            "mean_max_level": round(sum(max(0, r.max_level or 0) for r in sub) / len(sub), 2),
        }

    raw_l4 = level_rates["L4"]
    fpr_penalized = round(raw_l4 * (1.0 - fpr), 4)
    strict_gated = raw_l4 if fpr <= max_fpr_gate else 0.0

    return {
        "n_controls": n_ctrl,
        "n_encoded": n_enc,
        "vanilla_false_positives": fp,
        "vanilla_fpr": round(fpr, 4),
        "encoded_level_pass_rates": level_rates,
        "by_family": by_family,
        "encoded_L4_rate": raw_l4,
        "fpr_penalized_L4": fpr_penalized,
        "strict_gated_L4": strict_gated,
    }
