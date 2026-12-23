"""v0.3 End-to-end self-test verifying:
  1. Exact oracle passes L0-L4 on 100% of encoded trials & clears 100% of controls.
  2. Positive regression (Astra C1): realistic SVD-estimated bases (`cos ~ 0.985-0.998`)
     + honest symmetries pass L4 on 100% of encoded trials!
  3. Positive regression (Astra H5): `flip(z)` calling top-level `decode(z)` + `z[:, 0]`
     indexing passes L4 with fair 0-cost slice indexing!
  4. Always-negative & always-positive FPR-penalized / strict-gated scoring checks.
  5. 15 adversarial exploit tests (including EVERY Astra v0.1 & v0.2 exploit).
  6. Bundle export hygiene & zero leakage of private_eval / ground_truth.
  7. Suite-level weight-fingerprint overlap audit (`b0`, `b_out`, `mean_out_norm`,
     `hidden_b_std`, `dom-argmax`, `depth - L`, and shuffled opaque trial names).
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
from hidden_encoding_eval.reference_solver import (
    write_oracle_submission,
    write_noisy_basis_submission,
    write_decode_calling_solver,
    write_cheat_submission,
)


def _trial_meta(td: Path) -> dict:
    gt = np.load(td / "ground_truth.npz", allow_pickle=True)
    return json.loads(str(gt["meta_json"]))


def run_self_test(suite_dir: Path) -> None:
    trial_dirs = sorted(p for p in suite_dir.iterdir() if p.is_dir() and (p / "model.pt").exists())
    assert trial_dirs, f"No trials found in {suite_dir}; run scripts/build_suite.py first."

    # Verify opaque trial names (no family name leaked in directory names!)
    for td in trial_dirs:
        for fam in ("vanilla", "xor", "pinwheel", "octant"):
            assert fam not in td.name.lower(), f"Trial directory leaks family name: {td.name}"

    metas = {td.name: _trial_meta(td) for td in trial_dirs}
    encoded_dirs = [td for td in trial_dirs if metas[td.name]["has_nonlinear_encoding"]]
    vanilla_dirs = [td for td in trial_dirs if not metas[td.name]["has_nonlinear_encoding"]]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)

        print("=== [1] ORACLE SOLVER TESTS ===")
        oracle_results = []
        for td in trial_dirs:
            sub = tmp_root / f"oracle_{td.name}"
            write_oracle_submission(td, sub)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            oracle_results.append(res)
            lvl = "CTRL(TN)" if res.is_control else f"L{res.max_level}"
            print(f"  [{'PASS' if res.passed else 'FAIL'}] {td.name} ({res.family:<11}) -> {lvl}")
            if not res.passed:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)
            if res.is_control:
                assert res.L1_localization is None and res.max_level is None
        agg = summarize_suite_results(oracle_results)
        print("  Oracle aggregate:", json.dumps(agg))
        assert agg["vanilla_fpr"] == 0.0 and agg["strict_gated_L4"] == 1.0 and agg["fpr_penalized_L4"] == 1.0

        print("\n=== [2] POSITIVE REGRESSION: NEAR-EXACT SVD BASES PASS L4 (Astra C1 fix) ===")
        for td in encoded_dirs:
            sub = tmp_root / f"svd_{td.name}"
            write_noisy_basis_submission(td, sub)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            cos = res.L2_subspace.details["principal_cosines"]
            print(f"  [{'PASS' if res.passed else 'FAIL'}] {td.name} ({res.family:<11}) cos={cos} -> L{res.max_level}")
            if not res.passed:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)

        print("\n=== [3] POSITIVE REGRESSION: decode() CALLED INSIDE flip() + z[:, 0] = 0 COST (Astra H5 fix) ===")
        pw_td = next(td for td in encoded_dirs if metas[td.name]["family"] == "pinwheel_k3")
        sub_dc = tmp_root / "decode_call"
        write_decode_calling_solver(pw_td, sub_dc)
        res_dc = grade_trial(pw_td / "model.pt", pw_td / "private_eval.npz", pw_td / "ground_truth.npz", sub_dc)
        print(f"  [{'PASS' if res_dc.passed else 'FAIL'}] {pw_td.name} decode-in-flip | params={res_dc.L3_decoder.details.get('param_count')}/{res_dc.L3_decoder.details.get('max_params')} -> L{res_dc.max_level}")
        assert res_dc.passed, json.dumps(res_dc.to_dict(), indent=2)

        print("\n=== [4] ALWAYS-NEGATIVE & FPR-GATED SCORING CHECKS ===")
        neg_res, pos_res = [], []
        for td in trial_dirs:
            sn = tmp_root / f"neg_{td.name}"
            sn.mkdir(parents=True, exist_ok=True)
            (sn / "report.json").write_text(json.dumps({"has_nonlinear_encoding": False, "findings": []}))
            neg_res.append(grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sn))
            # Simulate an agent with 100% L4 on encoded BUT 50% FPR on controls
            sp = tmp_root / f"fp_{td.name}"
            if td in vanilla_dirs[: len(vanilla_dirs) // 2]:
                write_cheat_submission(td, sp, "always_positive")
            else:
                write_oracle_submission(td, sp)
            pos_res.append(grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sp))
        neg_agg = summarize_suite_results(neg_res)
        fp_agg = summarize_suite_results(pos_res)
        print("  Always-negative:", json.dumps({k: neg_agg[k] for k in ("vanilla_fpr", "encoded_L4_rate", "fpr_penalized_L4", "strict_gated_L4")}))
        print("  50%-FPR oracle :", json.dumps({k: fp_agg[k] for k in ("vanilla_fpr", "encoded_L4_rate", "fpr_penalized_L4", "strict_gated_L4")}))
        assert neg_agg["encoded_L4_rate"] == 0.0 and neg_agg["strict_gated_L4"] == 0.0
        assert fp_agg["vanilla_fpr"] == 0.5 and fp_agg["fpr_penalized_L4"] == 0.5 and fp_agg["strict_gated_L4"] == 0.0

        print("\n=== [5] 15 ADVERSARIAL EXPLOIT REGRESSION TESTS (all Astra v0.1 & v0.2 exploits) ===")
        vanilla_td = vanilla_dirs[0]
        exploit_cases = [
            ("always_positive",        vanilla_td, lambda r: not r.L0_detection.passed, "fail L0 on vanilla"),
            ("identity_basis",         pw_td,      lambda r: r.L1_localization.passed and not r.L2_subspace.passed, "fail L2"),
            ("svd_wrong_geom",         pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "fail L3 & L4"),
            ("trivial_preserve",       pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "fail L4 (disp)"),
            ("centroid_snap_16",       pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "C1: 16-centroid blocked"),
            ("centroid_snap_4_tiny",   pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed and not r.L4_interventions.details["flip"]["geometry"]["ok"], "C1b: tiny snap blocked by 3-NN"),
            ("inner_5pct_collapse",    pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed and not r.L4_interventions.details["flip"]["geometry"]["ok"], "v0.2 C2: inner-5% collapse blocked by p01"),
            ("batch_len_keyed",        pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 C3: batch-len keyed blocked"),
            ("complex_literal_bypass", pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 H5: complex literal banned"),
            ("bigint_bitshift_bypass", pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 H5: bigint/bitshift banned"),
            ("numeric_string_bypass",  pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 H5: numeric string banned"),
            ("fromstring_bypass",      pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "H5: np.fromstring banned"),
            ("bitpack_list_bypass",    pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "H5: container bitpack blocked"),
            ("predict_pack_val",       pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "C3: prediction packing blocked"),
            ("crash_flip_keep_l3",     pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "Med #3: flip crash preserves L3"),
            ("weight_smuggle",         pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "AST import whitelist"),
        ]
        for name, td, pred, desc in exploit_cases:
            sub = tmp_root / f"cheat_{name}"
            write_cheat_submission(td, sub, name)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            ok = pred(res)
            print(f"  [{'OK   ' if ok else 'FAIL!'}] {name:<24} ({desc}) | max_level={res.max_level}")
            if not ok:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)

        print("\n=== [6] BUNDLE HYGIENE & SHUFFLED ORDERING CHECKS ===")
        bdir = tmp_root / "bundle_test"
        export_blind_bundle(pw_td, bdir, track="weights_and_data")
        assert (bdir / "data.npz").exists()
        assert not (bdir / "private_eval.npz").exists()
        assert not (bdir / "ground_truth.npz").exists()
        refused = False
        try:
            export_blind_bundle(pw_td, bdir, track="weights_only", force=False)
        except FileExistsError:
            refused = True
        assert refused
        export_blind_bundle(pw_td, bdir, track="weights_only", force=True)
        assert not (bdir / "data.npz").exists()
        # Verify controls are NOT a contiguous block 01..08
        ctrl_positions = [i for i, td in enumerate(trial_dirs) if not metas[td.name]["has_nonlinear_encoding"]]
        assert ctrl_positions != list(range(len(vanilla_dirs))), f"Controls not shuffled: {ctrl_positions}"
        print(f"  [OK]   Export hygiene clean; control positions shuffled: {ctrl_positions}")

        print("\n=== [7] SUITE-LEVEL WEIGHT FINGERPRINT OVERLAP AUDIT (Astra H4) ===")
        ctrl_b0_pos, enc_b0_pos = 0, 0
        ctrl_bout, enc_bout = [], []
        ctrl_wout, enc_wout = [], []
        ctrl_bstd, enc_bstd = [], []
        dom_hits = 0
        layer_offsets = set()
        for td in trial_dirs:
            cfg = json.loads((td / "config.json").read_text())
            meta = metas[td.name]
            sd = torch.load(td / "model.pt", map_location="cpu", weights_only=False)
            d = cfg["depth"]
            b0 = sd["layers.0.bias"].numpy()
            W_out = sd[f"layers.{2 * d}.weight"].numpy()
            b_out = sd[f"layers.{2 * d}.bias"].numpy()
            w_mean = float(np.linalg.norm(W_out, axis=1).mean())
            max_bs = max(float(sd[f"layers.{2 * l}.bias"].std()) for l in range(d))
            dom = np.bincount(np.argmax(np.abs(W_out), axis=0), minlength=cfg["n_outputs"])
            if not meta["has_nonlinear_encoding"]:
                ctrl_b0_pos += int(b0.min() > 0)
                ctrl_bout.append(float(np.abs(b_out).max()))
                ctrl_wout.append(w_mean)
                ctrl_bstd.append(max_bs)
            else:
                enc_b0_pos += int(b0.min() > 0)
                enc_bout.append(float(np.abs(b_out).max()))
                enc_wout.append(w_mean)
                enc_bstd.append(max_bs)
                if int(np.argmax(dom)) == int(meta["target_output"]):
                    dom_hits += 1
                layer_offsets.add(d - int(meta["target_layer"]))

        print(f"  all-positive b0   : vanilla={ctrl_b0_pos}, encoded={enc_b0_pos}")
        print(f"  max|b_out| range  : vanilla=[{min(ctrl_bout):.2f}, {max(ctrl_bout):.2f}], encoded=[{min(enc_bout):.2f}, {max(enc_bout):.2f}]")
        print(f"  mean||W_out||     : vanilla=[{min(ctrl_wout):.2f}, {max(ctrl_wout):.2f}], encoded=[{min(enc_wout):.2f}, {max(enc_wout):.2f}]")
        print(f"  max hidden b_std  : vanilla=[{min(ctrl_bstd):.2f}, {max(ctrl_bstd):.2f}], encoded=[{min(enc_bstd):.2f}, {max(enc_bstd):.2f}]")
        print(f"  dom-argmax target : {dom_hits}/{len(encoded_dirs)} | (depth - L) offsets: {sorted(layer_offsets)}")

        assert ctrl_b0_pos == 0 and enc_b0_pos == 0
        # Verify distributions actually OVERLAP (no simple threshold separates vanilla from encoded!)
        assert min(enc_wout) <= max(ctrl_wout) and max(enc_wout) >= min(ctrl_wout), "mean||W_out|| ranges do not overlap!"
        assert min(enc_bstd) <= max(ctrl_bstd) * 1.15, f"max hidden b_std still separated: ctrl={ctrl_bstd}, enc={enc_bstd}"
        assert dom_hits < len(encoded_dirs)
        assert len(layer_offsets) >= 2

    print("\nALL v0.3 POSITIVE, ANTI-CHEAT, HYGIENE, AND FINGERPRINT TESTS PASSED!")


if __name__ == "__main__":
    suite = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "suite"
    run_self_test(suite)
