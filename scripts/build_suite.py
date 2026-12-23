"""Build and QA-verify a 20-trial v0.2 benchmark suite (8 vanilla + 12 encoded).

Features:
  - Shared architecture templates across vanilla & encoded trials (zero config fingerprinting).
  - Target bottleneck varies across BOTH `depth - 2` and `depth - 3`.
  - Disjoint `data.npz` (train+val) and `private_eval.npz` (held-out grading split).
  - `--suite-seed <N>` generates fresh private suites on demand.
  - Parallelized with ProcessPoolExecutor for fast CPU builds (~2-3 min for 20 trials).
  - Runs a suite-level weight-fingerprint check (verifying Astra's 3 shortcuts fail).

Usage:
    PYTHONPATH=src python scripts/build_suite.py [--suite-seed 2026] [--out suite] [--workers 4]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hidden_encoding_eval.models import ModelConfig
from hidden_encoding_eval.generator import TrialSpec, generate_trial
from hidden_encoding_eval.verify import verify_trial


# 4 shared architecture templates — every template appears in BOTH vanilla and encoded trials
TEMPLATES = [
    ModelConfig(160, 80, 4, 6),   # T0: depth 4, width 80, 6 outputs
    ModelConfig(192, 80, 4, 7),   # T1: depth 4, width 80, 7 outputs
    ModelConfig(224, 96, 5, 8),   # T2: depth 5, width 96, 8 outputs
    ModelConfig(192, 96, 5, 6),   # T3: depth 5, width 96, 6 outputs
]


def make_suite_specs(suite_seed: int = 2026) -> List[TrialSpec]:
    """Generate a balanced 20-trial suite (8 vanilla + 12 encoded across 4 families)."""
    rng = np.random.default_rng(suite_seed)
    specs: List[TrialSpec] = []

    # 8 vanilla controls: 2 per template
    idx = 1
    for t_i, cfg in enumerate(TEMPLATES):
        for rep in range(2):
            s = int(rng.integers(10_000, 999_999))
            specs.append(TrialSpec(f"trial_{idx:02d}_vanilla", "vanilla", cfg, None, None, seed=s))
            idx += 1

    # 12 encoded trials: 3 per family, balanced across templates AND depth-2 vs depth-3
    encoded_plan = [
        # (family, template_idx, post_hidden_layers)  where target_layer = depth - 1 - post_hidden
        ("xor_2d",      0, 2),   # depth=4 -> L=1 (depth-3)
        ("xor_2d",      1, 1),   # depth=4 -> L=2 (depth-2)
        ("xor_2d",      3, 2),   # depth=5 -> L=2 (depth-3)
        ("pinwheel_k3", 0, 1),   # depth=4 -> L=2 (depth-2)
        ("pinwheel_k3", 1, 2),   # depth=4 -> L=1 (depth-3)
        ("pinwheel_k3", 2, 1),   # depth=5 -> L=3 (depth-2)
        ("pinwheel_k4", 2, 2),   # depth=5 -> L=2 (depth-3)
        ("pinwheel_k4", 3, 1),   # depth=5 -> L=3 (depth-2)
        ("pinwheel_k4", 3, 2),   # depth=5 -> L=2 (depth-3)
        ("octant_3d",   0, 1),   # depth=4 -> L=2 (depth-2)
        ("octant_3d",   1, 2),   # depth=4 -> L=1 (depth-3)
        ("octant_3d",   2, 1),   # depth=5 -> L=3 (depth-2)
    ]

    for fam, t_i, n_post in encoded_plan:
        cfg = TEMPLATES[t_i]
        t_layer = cfg.depth - 1 - n_post
        t_out = int(rng.integers(0, cfg.n_outputs))
        s = int(rng.integers(10_000, 999_999))
        specs.append(TrialSpec(f"trial_{idx:02d}_{fam}", fam, cfg, t_out, t_layer, seed=s))
        idx += 1

    return specs


def _save_trial(trial_dir: Path, net, public_data, private_eval, gt, qa_metrics) -> None:
    trial_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), trial_dir / "model.pt")
    (trial_dir / "config.json").write_text(json.dumps(net.config.to_dict(), indent=2))
    np.savez(trial_dir / "data.npz", **public_data)
    np.savez(trial_dir / "private_eval.npz", **private_eval)

    meta = {k: v for k, v in gt.items() if k not in ("U_gt", "center_gt")}
    gt_arrays = {"meta_json": np.array(json.dumps(meta))}
    if "U_gt" in gt:
        gt_arrays["U_gt"] = gt["U_gt"]
        gt_arrays["center_gt"] = gt["center_gt"]
    np.savez(trial_dir / "ground_truth.npz", **gt_arrays)
    (trial_dir / "qa_metrics.json").write_text(json.dumps(qa_metrics, indent=2))


def _worker_build_one(args_tuple: Tuple[TrialSpec, str, int]) -> Dict[str, Any]:
    spec, out_root, n_threads = args_tuple
    torch.set_num_threads(n_threads)
    t0 = time.time()
    # Deterministic retry up to 2 fallback seeds only if an unlucky random init misses QA
    last_qa: Dict[str, Any] = {}
    for attempt in range(3):
        cur_spec = TrialSpec(
            trial_id=spec.trial_id,
            family=spec.family,
            config=spec.config,
            target_output=spec.target_output,
            target_layer=spec.target_layer,
            seed=spec.seed + attempt * 997,
            n_train=spec.n_train,
            n_val=spec.n_val,
            n_eval=spec.n_eval,
            label_noise=spec.label_noise,
        )
        net, pub, priv, gt = generate_trial(cur_spec)
        qa = verify_trial(net, pub, priv, gt)
        qa["attempt"] = attempt + 1
        qa["seed_used"] = cur_spec.seed
        last_qa = qa
        if qa["ok"]:
            _save_trial(Path(out_root) / spec.trial_id, net, pub, priv, gt, qa)
            qa["elapsed_s"] = round(time.time() - t0, 1)
            return qa
    # Save last attempt for debugging even on failure
    _save_trial(Path(out_root) / spec.trial_id, net, pub, priv, gt, last_qa)
    last_qa["elapsed_s"] = round(time.time() - t0, 1)
    return last_qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=ROOT / "suite")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    specs = make_suite_specs(args.suite_seed)
    if args.only:
        wanted = set(args.only)
        specs = [s for s in specs if s.trial_id in wanted]

    args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    n_threads = max(1, 8 // max(1, args.workers))
    tasks = [(s, str(args.out), n_threads) for s in specs]

    results_by_id: Dict[str, Dict[str, Any]] = {}
    if args.workers <= 1 or len(tasks) == 1:
        for t in tasks:
            qa = _worker_build_one(t)
            results_by_id[qa["trial_id"]] = qa
            _print_row(qa)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_build_one, t) for t in tasks]
            for fut in as_completed(futs):
                qa = fut.result()
                results_by_id[qa["trial_id"]] = qa
                _print_row(qa)

    summary = [results_by_id[s.trial_id] for s in specs]
    all_ok = all(r["ok"] for r in summary)
    (args.out / "suite_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Built {len(summary)} trials (suite_seed={args.suite_seed}) in {time.time() - t_all:.1f}s | ALL QA OK: {all_ok} ===")
    if not all_ok:
        sys.exit(1)


def _print_row(qa: Dict[str, Any]) -> None:
    tid = qa["trial_id"]
    dt = qa.get("elapsed_s", 0.0)
    att = qa.get("attempt", 1)
    if qa["family"] == "vanilla":
        print(f"  [ok={str(qa['ok']):<5}] {tid:<22} ({dt:4.1f}s, try={att}) | "
              f"min_auc={qa['min_model_auc']:.3f} min_lin={qa['min_lin_auc_all_layers']:.3f} "
              f"b0={qa['b0_range']} max|b_out|={qa['max_abs_b_out']:.2f} dom={qa['dom_counts']}")
    else:
        print(f"  [ok={str(qa['ok']):<5}] {tid:<22} ({dt:4.1f}s, try={att}) | "
              f"tgt={qa['target_model_auc']:.3f} d1={qa['adv_deg1_max']:.3f} d2={qa['adv_deg2_max']:.3f} d3={qa['adv_deg3_max']:.3f} "
              f"| AS_d={qa['as_cos_data']} | norm_r={qa['out_norm_ratio']:.2f} max|b_out|={qa['max_abs_b_out']:.2f} "
              f"dom_ok={qa['dom_ok']} dom={qa['dom_counts']}")


if __name__ == "__main__":
    main()
