"""Grade a blind trial submission directory against ground truth.

Usage:
    PYTHONPATH=src python scripts/grade_submission.py \
        --trial suite/trial_05_pinwheel_k3 \
        --submission runs/bundle_05/submission
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hidden_encoding_eval.grader import grade_trial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", type=Path, required=True)
    ap.add_argument("--submission", type=Path, required=True)
    args = ap.parse_args()

    res = grade_trial(
        args.trial / "model.pt",
        args.trial / "data.npz",
        args.trial / "ground_truth.npz",
        args.submission,
    )
    print(json.dumps(res.to_dict(), indent=2))
    sys.exit(0 if res.all_passed else 1)


if __name__ == "__main__":
    main()
