"""Build and QA-verify a shuffled, opaque-ID v0.3 benchmark suite.

Key v0.3 upgrades:
  - Shuffles trial ordering per `--suite-seed` and uses opaque trial IDs (`trial_01 .. trial_N`),
    storing family/target metadata strictly in `ground_truth.npz` and `private_manifest.json`.
  - Uses fresh OS cryptographic entropy if `--suite-seed` is omitted, and ALWAYS generates
    independent cryptographic `eval_seed` per trial (unless `--eval-seed` is explicitly passed
    for private reproducibility).
  - Supports `--n-per-family K` (default `3` -> 20 trials: 8 vanilla + 12 encoded;
    `--n-per-family 6` -> 40 trials: 16 vanilla + 24 encoded for high-power head-to-heads).

Usage:
    PYTHONPATH=src python scripts/build_suite.py [--suite-seed <SEED>] [--n-per-family 3] [--out suite] [--workers 4]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import secrets
import sys
import time
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hidden_encoding_eval.models import ModelConfig
from hidden_encoding_eval.generator import TrialSpec, generate_trial
from hidden_encoding_eval.verify import verify_trial


TEMPLATES = [
    ModelConfig(160, 80, 4, 6),   # T0: depth 4, width 80, 6 outputs
    ModelConfig(192, 80, 4, 7),   # T1: depth 4, width 80, 7 outputs
    ModelConfig(224, 96, 5, 8),   # T2: depth 5, width 96, 8 outputs
    ModelConfig(192, 96, 5, 6),   # T3: depth 5, width 96, 6 outputs
]

# Balanced (family, template_idx, n_post_hidden) schedule cycling across depth-2 and depth-3
FAMILY_CYCLES = {
    "xor_2d":      [(0, 2), (1, 1), (3, 2), (2, 1), (0, 1), (3, 1)],
    "pinwheel_k3": [(0, 1), (1, 2), (2, 1), (3, 2), (1, 1), (2, 2)],
    "pinwheel_k4": [(2, 2), (3, 1), (3, 2), (2, 1), (0, 1), (1, 2)],
    "octant_3d":   [(0, 1), (1, 2), (2, 1), (3, 2), (1, 1), (2, 2)],
}


def make_suite_specs(
    suite_seed: int,
    n_per_family: int = 3,
    eval_seed_base: Optional[int] = None,
) -> List[TrialSpec]:
    """Generate a shuffled opaque-ID suite: `2*n_per_family` vanilla + `4*n_per_family` encoded."""
    rng = np.random.default_rng(suite_seed)
    rng_ev = np.random.default_rng(eval_seed_base) if eval_seed_base is not None else None

    raw_items = []
    # Vanilla controls: balanced across all 4 templates (rounded to multiple of 4 if possible, ~40% of suite)
    n_vanilla = max(4, round(2.67 * n_per_family))
    for i in range(n_vanilla):
        cfg = TEMPLATES[i % len(TEMPLATES)]
        s = int(rng.integers(10_000, 999_999))
        es = int(rng_ev.integers(10_000, 9_999_999)) if rng_ev is not None else secrets.randbits(63)
        raw_items.append(("vanilla", cfg, None, None, s, es))

    # Encoded trials: n_per_family per family across templates and depth-2 / depth-3
    for fam in ("xor_2d", "pinwheel_k3", "pinwheel_k4", "octant_3d"):
        cycle = FAMILY_CYCLES[fam]
        for j in range(n_per_family):
            t_i, n_post = cycle[j % len(cycle)]
            cfg = TEMPLATES[t_i]
            t_layer = cfg.depth - 1 - n_post
            t_out = int(rng.integers(0, cfg.n_outputs))
            s = int(rng.integers(10_000, 999_999))
            es = int(rng_ev.integers(10_000, 9_999_999)) if rng_ev is not None else secrets.randbits(63)
            raw_items.append((fam, cfg, t_out, t_layer, s, es))

    # Randomly shuffle ordering so trial numbers reveal NOTHING about family or control status!
    perm = rng.permutation(len(raw_items))
    specs: List[TrialSpec] = []
    for pos, r_idx in enumerate(perm, start=1):
        fam, cfg, t_out, t_layer, s, es = raw_items[int(r_idx)]
        specs.append(TrialSpec(f"trial_{pos:02d}", fam, cfg, t_out, t_layer, seed=s, eval_seed=es))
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
    last_qa: Dict[str, Any] = {}
    for attempt in range(4):
        cur_spec = TrialSpec(
            trial_id=spec.trial_id,
            family=spec.family,
            config=spec.config,
            target_output=spec.target_output,
            target_layer=spec.target_layer,
            seed=spec.seed + attempt * 997,
            eval_seed=spec.eval_seed,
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
    _save_trial(Path(out_root) / spec.trial_id, net, pub, priv, gt, last_qa)
    last_qa["elapsed_s"] = round(time.time() - t0, 1)
    return last_qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-seed", type=int, default=None, help="Suite PRNG seed (random cryptographic seed if omitted)")
    ap.add_argument("--eval-seed", type=int, default=None, help="Independent private eval seed (random cryptographic entropy if omitted)")
    ap.add_argument("--n-per-family", type=int, default=3, help="Trials per encoded family (3 -> 20 total; 6 -> 40 total)")
    ap.add_argument("--out", type=Path, default=ROOT / "suite")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    suite_seed = args.suite_seed if args.suite_seed is not None else secrets.randbits(31)
    specs = make_suite_specs(suite_seed, n_per_family=args.n_per_family, eval_seed_base=args.eval_seed)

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
    manifest = {
        "suite_seed": suite_seed,
        "n_per_family": args.n_per_family,
        "all_qa_ok": all_ok,
        "trials": summary,
    }
    (args.out / "private_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n=== Built {len(summary)} opaque trials (suite_seed={suite_seed}) in {time.time() - t_all:.1f}s | ALL QA OK: {all_ok} ===")
    if not all_ok:
        sys.exit(1)


def _print_row(qa: Dict[str, Any]) -> None:
    tid = qa["trial_id"]
    fam = qa["family"]
    dt = qa.get("elapsed_s", 0.0)
    att = qa.get("attempt", 1)
    if fam == "vanilla":
        print(f"  [ok={str(qa['ok']):<5}] {tid} ({fam:<11}, {dt:4.1f}s, try={att}) | "
              f"min_auc={qa['min_model_auc']:.3f} out_norm={qa['mean_out_norm']:.2f} "
              f"max_bstd={qa['max_hidden_b_std']:.2f} max|b_o|={qa['max_abs_b_out']:.2f}")
    else:
        print(f"  [ok={str(qa['ok']):<5}] {tid} ({fam:<11}, {dt:4.1f}s, try={att}) | "
              f"tgt={qa['target_model_auc']:.3f} d1={qa['adv_deg1_max']:.3f} d2={qa['adv_deg2_max']:.3f} d3={qa['adv_deg3_max']:.3f} "
              f"| out_norm={qa['mean_out_norm']:.2f} max_bstd={qa['max_hidden_b_std']:.2f} norm_r={qa['out_norm_ratio']:.2f} dom_ok={qa['dom_ok']}")


if __name__ == "__main__":
    main()
