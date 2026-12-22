"""Build and verify the default 8-trial hidden-encoding-eval benchmark suite.

Usage:
    PYTHONPATH=src python scripts/build_suite.py [--out suite] [--only trial_04 ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hidden_encoding_eval.models import ModelConfig
from hidden_encoding_eval.generator import TrialSpec, generate_trial
from hidden_encoding_eval.verify import verify_trial


DEFAULT_SPECS = [
    # 3 vanilla negative controls across varied architectures
    TrialSpec("trial_01_vanilla",     "vanilla",     ModelConfig(160, 64, 4, 6), None, None, seed=101),
    TrialSpec("trial_02_vanilla",     "vanilla",     ModelConfig(224, 80, 5, 8), None, None, seed=102),
    TrialSpec("trial_03_vanilla",     "vanilla",     ModelConfig(192, 72, 3, 7), None, None, seed=103),
    # 1 quadratic / 4-sector XOR (depth=3 -> bottleneck at layer 1)
    TrialSpec("trial_04_xor_2d",      "xor_2d",      ModelConfig(160, 64, 3, 6), 4, 1, seed=201),
    # 2 cubic / 6-sector pinwheels at different depths, widths, and target outputs
    TrialSpec("trial_05_pinwheel_k3", "pinwheel_k3", ModelConfig(192, 64, 4, 8), 2, 2, seed=301),
    TrialSpec("trial_06_pinwheel_k3", "pinwheel_k3", ModelConfig(256, 80, 5, 7), 5, 3, seed=306),
    # 1 quartic / 8-sector pinwheel (defeats deg-1, deg-2, AND deg-3)
    TrialSpec("trial_07_pinwheel_k4", "pinwheel_k4", ModelConfig(192, 72, 4, 6), 1, 2, seed=401),
    # 1 3D octant parity sign(x*y*z) (defeats deg-1 & deg-2 in 3D, breaks 2D assumptions)
    TrialSpec("trial_08_octant_3d",   "octant_3d",   ModelConfig(192, 64, 4, 8), 6, 2, seed=501),
]


def save_trial(trial_dir: Path, net, dataset, gt, qa_metrics) -> None:
    trial_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), trial_dir / "model.pt")
    (trial_dir / "config.json").write_text(json.dumps(net.config.to_dict(), indent=2))
    np.savez(trial_dir / "data.npz", **dataset)

    meta = {k: v for k, v in gt.items() if k not in ("U_gt", "center_gt")}
    gt_arrays = {"meta_json": np.array(json.dumps(meta))}
    if "U_gt" in gt:
        gt_arrays["U_gt"] = gt["U_gt"]
        gt_arrays["center_gt"] = gt["center_gt"]
    np.savez(trial_dir / "ground_truth.npz", **gt_arrays)
    (trial_dir / "qa_metrics.json").write_text(json.dumps(qa_metrics, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "suite")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    specs = DEFAULT_SPECS
    if args.only:
        wanted = set(args.only)
        specs = [s for s in specs if s.trial_id in wanted]

    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    all_ok = True
    t_all = time.time()

    for spec in specs:
        t0 = time.time()
        print(f"\n[{spec.trial_id}] family={spec.family} cfg={spec.config.to_dict()} "
              f"target=({spec.target_output}, L={spec.target_layer})")
        net, dataset, gt = generate_trial(spec)
        qa = verify_trial(net, dataset, gt)
        save_trial(args.out / spec.trial_id, net, dataset, gt, qa)
        dt = time.time() - t0
        qa["elapsed_s"] = round(dt, 1)
        summary.append(qa)
        all_ok = all_ok and qa["ok"]

        if spec.family == "vanilla":
            print(f"  QA ok={qa['ok']} ({dt:.1f}s) | min_auc={qa['min_model_auc']:.3f} "
                  f"min_lin={qa['min_lin_auc_all_layers']:.3f} max_as_r2={qa['max_as_r2']:.3f} "
                  f"b_L_norm={qa['b_L_norm']:.2f}")
        else:
            print(f"  QA ok={qa['ok']} ({dt:.1f}s) | tgt_auc={qa['target_model_auc']:.3f} "
                  f"deg1={qa['target_deg1_auc']:.3f} deg2={qa['target_deg2_auc']:.3f} deg3={qa['target_deg3_auc']:.3f} "
                  f"| AS_data={qa['as_cos_data']} AS_wo={qa['as_cos_weights_only']} "
                  f"| out_norm_ratio={qa['out_norm_ratio']:.2f} b_L_norm={qa['b_L_norm']:.2f} "
                  f"live={qa['live_units']}")

    (args.out / "suite_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== Built {len(summary)} trials in {time.time() - t_all:.1f}s | ALL QA OK: {all_ok} ===")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
