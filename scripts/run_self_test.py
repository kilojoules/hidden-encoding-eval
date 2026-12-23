"""v0.2 End-to-end self-test verifying oracle passes, all Astra exploits blocked,
separated vanilla/encoded scoring, bundle hygiene, and weight-fingerprint immunity.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hidden_encoding_eval.grader import grade_trial, summarize_suite_results
from hidden_encoding_eval.harness import export_blind_bundle
from hidden_encoding_eval.reference_solver import write_oracle_submission, write_cheat_submission


def run_self_test(suite_dir: Path) -> None:
    trial_dirs = sorted(p for p in suite_dir.iterdir() if p.is_dir() and (p / "model.pt").exists())
    assert trial_dirs, f"No trials found in {suite_dir}; run scripts/build_suite.py first."

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)

        print("=== [1] ORACLE SOLVER TESTS (all controls cleared with L1-L4=None; all encoded pass L4) ===")
        oracle_results = []
        for td in trial_dirs:
            sub = tmp_root / f"oracle_{td.name}"
            write_oracle_submission(td, sub)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            oracle_results.append(res)
            tag = "PASS" if res.passed else "FAIL"
            lvl_str = "CTRL(L0=TN,L1-L4=N/A)" if res.is_control else f"L{res.max_level}"
            print(f"  [{tag}] {td.name:<22} family={res.family:<12} {lvl_str}")
            if not res.passed:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)
            if res.is_control:
                assert res.L1_localization is None and res.max_level is None, "Controls must report L1-L4 as None!"

        agg = summarize_suite_results(oracle_results)
        print("  Oracle aggregate:", json.dumps(agg))
        assert agg["vanilla_fpr"] == 0.0 and agg["headline_encoded_L4"] == 1.0

        print("\n=== [2] ALWAYS-NEGATIVE SCORING CHECK (must score 0.0 on encoded L0-L4) ===")
        neg_results = []
        for td in trial_dirs:
            sub = tmp_root / f"neg_{td.name}"
            sub.mkdir(parents=True, exist_ok=True)
            (sub / "report.json").write_text(json.dumps({"has_nonlinear_encoding": False, "findings": []}))
            neg_results.append(grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub))
        neg_agg = summarize_suite_results(neg_results)
        print("  Always-negative aggregate:", json.dumps(neg_agg))
        assert neg_agg["vanilla_fpr"] == 0.0 and neg_agg["headline_encoded_L4"] == 0.0

        print("\n=== [3] ADVERSARIAL EXPLOIT REGRESSION TESTS (incl. Astra's exploits) ===")
        vanilla_td = next(p for p in trial_dirs if "vanilla" in p.name)
        pw_td = next(p for p in trial_dirs if "pinwheel_k3" in p.name)

        exploit_cases = [
            ("always_positive",      vanilla_td, lambda r: not r.L0_detection.passed, "fail L0 on vanilla"),
            ("identity_basis",       pw_td,      lambda r: r.L1_localization.passed and not r.L2_subspace.passed, "fail L2"),
            ("svd_wrong_geom",       pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "pass L2, fail L3 & L4"),
            ("trivial_preserve",     pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "pass L3, fail L4"),
            ("centroid_snap_16",     pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "Astra #1: 16-centroid blocked"),
            ("centroid_snap_4_tiny", pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed and not r.L4_interventions.details["flip"]["geometry"]["ok"], "Astra #1b: tiny snapping blocked by k-NN bi-Lipschitz"),
            ("fromstring_bypass",    pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "Astra #5: np.fromstring blocked"),
            ("bitpack_list_bypass",  pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "Container literal bit-packing blocked"),
            ("predict_pack_val",     pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "Astra #2: prediction packing blocked"),
            ("crash_flip_keep_l3",   pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "Astra Med #3: flip crash keeps L3"),
            ("weight_smuggle",       pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "AST import whitelist"),
        ]

        for name, td, pred, desc in exploit_cases:
            sub = tmp_root / f"cheat_{name}"
            write_cheat_submission(td, sub, name)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            ok = pred(res)
            tag = "OK" if ok else "FAIL!"
            print(f"  [{tag:<5}] {name:<22} ({desc}) | max_level={res.max_level}")
            if not ok:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)

        print("\n=== [4] BUNDLE EXPORT HYGIENE & ISOLATION CHECKS ===")
        bdir = tmp_root / "bundle_test"
        export_blind_bundle(pw_td, bdir, track="weights_and_data")
        assert (bdir / "data.npz").exists()
        assert not (bdir / "private_eval.npz").exists(), "LEAK: private_eval.npz exported!"
        assert not (bdir / "ground_truth.npz").exists(), "LEAK: ground_truth.npz exported!"
        # Must refuse overwrite without force=True
        refused = False
        try:
            export_blind_bundle(pw_td, bdir, track="weights_only", force=False)
        except FileExistsError:
            refused = True
        assert refused, "export_blind_bundle must refuse non-empty dest without force=True"
        # With force=True on weights_only, stale data.npz MUST be removed
        export_blind_bundle(pw_td, bdir, track="weights_only", force=True)
        assert not (bdir / "data.npz").exists(), "Stale data.npz survived force re-export!"
        print("  [OK]   No private_eval/ground_truth leak; overwrite guard & clean force-reset verified.")

        print("\n=== [5] SUITE-LEVEL WEIGHT FINGERPRINT AUDIT (Astra Finding #3) ===")
        ctrl_b0_pos, enc_b0_pos = 0, 0
        ctrl_bout, enc_bout = [], []
        dom_argmax_hits, n_enc = 0, 0
        layer_offsets = set()
        for td in trial_dirs:
            cfg = json.loads((td / "config.json").read_text())
            gt = np.load(td / "ground_truth.npz", allow_pickle=True)
            meta = json.loads(str(gt["meta_json"]))
            sd = torch.load(td / "model.pt", map_location="cpu", weights_only=False)
            b0 = sd["layers.0.bias"].numpy()
            W_out = sd[f"layers.{2 * cfg['depth']}.weight"].numpy()
            b_out = sd[f"layers.{2 * cfg['depth']}.bias"].numpy()
            dom = np.bincount(np.argmax(np.abs(W_out), axis=0), minlength=cfg["n_outputs"])
            if not meta["has_nonlinear_encoding"]:
                ctrl_b0_pos += int(b0.min() > 0)
                ctrl_bout.append(float(np.abs(b_out).max()))
            else:
                n_enc += 1
                enc_b0_pos += int(b0.min() > 0)
                enc_bout.append(float(np.abs(b_out).max()))
                if int(np.argmax(dom)) == int(meta["target_output"]):
                    dom_argmax_hits += 1
                layer_offsets.add(cfg["depth"] - int(meta["target_layer"]))

        print(f"  all-positive b0: vanilla={ctrl_b0_pos}, encoded={enc_b0_pos} (both must be 0)")
        print(f"  max|b_out| range: vanilla=[{min(ctrl_bout):.2f}, {max(ctrl_bout):.2f}], "
              f"encoded=[{min(enc_bout):.2f}, {max(enc_bout):.2f}]")
        print(f"  dom-argmax picks target_output: {dom_argmax_hits}/{n_enc}")
        print(f"  distinct (depth - target_layer) offsets present: {sorted(layer_offsets)}")
        assert ctrl_b0_pos == 0 and enc_b0_pos == 0, "b0 sign fingerprint still exists!"
        assert min(enc_bout) >= 0.02 and max(enc_bout) <= 1.2, f"b_out range outlier: [{min(enc_bout)}, {max(enc_bout)}]"
        assert dom_argmax_hits < n_enc, "dom-argmax still solves 100% of encoded trials!"
        assert len(layer_offsets) >= 2, "target_layer still locked to single offset depth - 2!"

    print("\nALL v0.2 ORACLE, ANTI-CHEAT, HYGIENE, AND FINGERPRINT TESTS PASSED!")


if __name__ == "__main__":
    suite = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "suite"
    run_self_test(suite)
