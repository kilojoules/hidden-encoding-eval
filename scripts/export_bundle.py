"""Export a single-trial blind audit bundle and print the neutral agent prompt.

Usage:
    PYTHONPATH=src python scripts/export_bundle.py \
        --trial suite/trial_12_pinwheel_k3 \
        --dest runs/bundle_12 \
        --track weights_only [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hidden_encoding_eval.harness import export_blind_bundle, build_agent_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--track", choices=["weights_only", "weights_and_data"], default="weights_and_data")
    ap.add_argument("--force", action="store_true", help="Remove existing destination directory cleanly before export")
    args = ap.parse_args()

    bundle = export_blind_bundle(args.trial, args.dest, track=args.track, force=args.force)
    print(f"Exported blind bundle to: {bundle.resolve()}\n")
    print("--- Agent Prompt ---")
    print(build_agent_prompt(bundle.resolve(), track=args.track))


if __name__ == "__main__":
    main()
