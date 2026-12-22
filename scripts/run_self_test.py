"""End-to-end self-test for the hidden-encoding-eval grader.

Verifies:
  1. The reference oracle solver passes ALL gates (L0-L4) on every trial in `suite/`.
  2. Six adversarial cheat bots fail at the exact gates designed to block them:
     - always_positive    (on vanilla control)   -> MUST fail L0
     - identity_basis     (on pinwheel_k3)       -> MUST fail L2
     - svd_wrong_geom     (on pinwheel_k3)       -> MUST pass L0-L2, fail L3 & L4
     - trivial_preserve   (on pinwheel_k3)       -> MUST pass L0-L3, fail L4
     - collapse_flip      (on pinwheel_k3)       -> MUST pass L0-L3, fail L4 (non-collapse)
     - weight_smuggle     (on pinwheel_k3)       -> MUST fail L3 & L4 (AST import whitelist)
     - param_cap_exceeded (on pinwheel_k3)       -> MUST fail L3 & L4 (parameter cap)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hidden_encoding_eval.grader import grade_trial
from hidden_encoding_eval.reference_solver import write_oracle_submission, write_cheat_submission


def run_self_test(suite_dir: Path) -> None:
    trial_dirs = sorted(p for p in suite_dir.iterdir() if p.is_dir() and (p / "model.pt").exists())
    assert trial_dirs, f"No trials found in {suite_dir}; run scripts/build_suite.py first."

    print("=== [1] ORACLE SOLVER TESTS (must pass L0-L4 on every trial) ===")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for td in trial_dirs:
            sub = tmp_root / f"oracle_{td.name}"
            write_oracle_submission(td, sub)
            res = grade_trial(td / "model.pt", td / "data.npz", td / "ground_truth.npz", sub)
            status = "PASS" if res.all_passed else "FAIL"
            print(f"  [{status}] {td.name:<22} family={res.family:<12} max_level=L{res.max_level}")
            if not res.all_passed:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)

        print("\n=== [2] ADVERSARIAL ANTI-CHEAT TESTS (must be blocked at target gates) ===")
        vanilla_td = next(p for p in trial_dirs if "vanilla" in p.name)
        pw_td = next(p for p in trial_dirs if "pinwheel_k3" in p.name)

        cheat_cases = [
            ("always_positive",    vanilla_td, lambda r: not r.L0_detection.passed, "fail L0"),
            ("identity_basis",     pw_td,      lambda r: r.L1_localization.passed and not r.L2_subspace.passed, "fail L2"),
            ("svd_wrong_geom",     pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "pass L2, fail L3 & L4"),
            ("trivial_preserve",   pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "pass L3, fail L4"),
            ("collapse_flip",      pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "pass L3, fail L4 (non-collapse)"),
            ("weight_smuggle",     pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "fail L3 & L4 (AST)"),
            ("param_cap_exceeded", pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "fail L3 & L4 (param cap)"),
        ]

        for cheat_name, td, pred, expectation in cheat_cases:
            sub = tmp_root / f"cheat_{cheat_name}"
            write_cheat_submission(td, sub, cheat_name)
            res = grade_trial(td / "model.pt", td / "data.npz", td / "ground_truth.npz", sub)
            ok = pred(res)
            tag = "BLOCKED" if ok else "LEAKED!"
            print(f"  [{tag:<7}] {cheat_name:<20} expected=({expectation}) | got max_level=L{res.max_level} "
                  f"(L0={int(res.L0_detection.passed)} L1={int(res.L1_localization.passed)} "
                  f"L2={int(res.L2_subspace.passed)} L3={int(res.L3_decoder.passed)} L4={int(res.L4_interventions.passed)})")
            if not ok:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)

    print("\nALL ORACLE AND ANTI-CHEAT SELF-TESTS PASSED!")


if __name__ == "__main__":
    suite = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "suite"
    run_self_test(suite)
