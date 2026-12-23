"""v0.4 End-to-end self-test verifying ALL positive, anti-cheat, invariance, and hygiene gates:
  1. Manifest-driven trial discovery & directory parity (Astra #8b) + even control counts for
     `--n-per-family` in {1, 2, 3, 4, 6} (Astra #8c).
  2. Exact oracle passes L0-L4 on 100% of encoded trials (all 5 families incl. spiral_2d)
     and clears 100% of vanilla controls.
  3. Positive regression: realistic SVD-estimated bases (`cos ~ 0.985-0.998`) + empirical
     center + honest law pass L4 on 100% of encoded trials.
  4. Positive regression: `flip(z)` calling `decode(z)` + `z[:, 0]` + `axis=1` passes L4.
  5. Astra generic solver regression baseline (`probe.py` direction-KMeans + 384 reflections):
     MUST get 0% L4 on `spiral_2d` and fail overall suite L4!
  6. Always-negative, partial-FPR (dynamic expected FPR), empty `{}` report, and
     zero-control (`vanilla_fpr is None`) aggregation checks (Astra #8c, #9).
  7. 21 adversarial exploit regression tests (every Astra v0.1, v0.2, & v0.3 exploit).
  8. Freeze-before-eval invariance test (Astra #4): bit-for-bit identical `model.pt` weights
     and `qa_metrics` across different `eval_seed` values!
  9. Bundle hygiene, shuffled opaque trial names, & depth-4/5 coverage per family.
 10. Suite-level weight-fingerprint overlap audit (Astra #1): `min_layer_rank`, `out_norm_cv`,
     `mean_out_norm`, `max_hidden_b_std`, `max_abs_bout`, `b0_mixed`, `dom-argmax`, `depth - L`.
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
sys.path.insert(0, str(ROOT / "scripts"))

from build_suite import make_suite_specs, TEMPLATES
from hidden_encoding_eval.generator import TrialSpec, generate_trial
from hidden_encoding_eval.grader import grade_trial, summarize_suite_results
from hidden_encoding_eval.harness import export_blind_bundle
from hidden_encoding_eval.models import ModelConfig
from hidden_encoding_eval.reference_solver import (
    write_oracle_submission,
    write_noisy_basis_submission,
    write_decode_calling_solver,
    write_astra_generic_solver,
    write_cheat_submission,
)
from hidden_encoding_eval.verify import verify_trial


def _trial_meta(td: Path) -> dict:
    gt = np.load(td / "ground_truth.npz", allow_pickle=True)
    return json.loads(str(gt["meta_json"]))


def run_self_test(suite_dir: Path) -> None:
    print("=== [0] MANIFEST PARITY & --n-per-family SPEC CHECKS (Astra #8b, #8c) ===")
    manifest_path = suite_dir / "private_manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}; run scripts/build_suite.py first."
    manifest = json.loads(manifest_path.read_text())
    manifest_ids = [t["trial_id"] for t in manifest["trials"]]
    disk_dirs = sorted(p.name for p in suite_dir.iterdir() if p.is_dir() and (p / "model.pt").exists())
    assert sorted(manifest_ids) == disk_dirs, f"Manifest vs disk mismatch: {manifest_ids} vs {disk_dirs}"
    trial_dirs = [suite_dir / tid for tid in manifest_ids]
    assert trial_dirs, f"No trials listed in {manifest_path}"

    for td in trial_dirs:
        for fam in ("vanilla", "xor", "pinwheel", "octant", "spiral"):
            assert fam not in td.name.lower(), f"Trial directory leaks family name: {td.name}"

    # Verify make_suite_specs produces even vanilla counts and both depths for n_per_family in {1,2,3,4,6}
    expected_depths = {t.depth for t in TEMPLATES}
    for k in (1, 2, 3, 4, 6):
        sp = make_suite_specs(12345 + k, n_per_family=k)
        n_van = sum(1 for s in sp if s.family == "vanilla")
        assert n_van >= 4 and n_van % 2 == 0, f"n_per_family={k} produced non-even n_vanilla={n_van}"
        if k >= 2:
            for fam in ("xor_2d", "pinwheel_k3", "pinwheel_k4", "octant_3d", "spiral_2d"):
                depths = {s.config.depth for s in sp if s.family == fam}
                assert depths == expected_depths, f"Family {fam} at n={k} missing depth coverage: {depths}"
    print(f"  [OK]   Manifest matches {len(trial_dirs)} opaque trial directories; n_per_family={{1,2,3,4,6}} balanced & even.")

    metas = {td.name: _trial_meta(td) for td in trial_dirs}
    encoded_dirs = [td for td in trial_dirs if metas[td.name]["has_nonlinear_encoding"]]
    vanilla_dirs = [td for td in trial_dirs if not metas[td.name]["has_nonlinear_encoding"]]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)

        print("\n=== [1] ORACLE SOLVER TESTS (ALL 5 ENCODED FAMILIES + CONTROLS) ===")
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

        print("\n=== [2] POSITIVE REGRESSION: NEAR-EXACT SVD BASES PASS L4 ===")
        for td in encoded_dirs:
            sub = tmp_root / f"svd_{td.name}"
            write_noisy_basis_submission(td, sub)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            cos = res.L2_subspace.details["principal_cosines"]
            print(f"  [{'PASS' if res.passed else 'FAIL'}] {td.name} ({res.family:<11}) cos={cos} -> L{res.max_level}")
            if not res.passed:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)

        print("\n=== [3] POSITIVE REGRESSION: decode() CALLED INSIDE flip() + z[:, 0] + axis=1 ===")
        pw_td = next(td for td in encoded_dirs if metas[td.name]["family"] == "pinwheel_k3")
        sub_dc = tmp_root / "decode_call"
        write_decode_calling_solver(pw_td, sub_dc)
        res_dc = grade_trial(pw_td / "model.pt", pw_td / "private_eval.npz", pw_td / "ground_truth.npz", sub_dc)
        print(f"  [{'PASS' if res_dc.passed else 'FAIL'}] {pw_td.name} decode-in-flip | params={res_dc.L3_decoder.details.get('param_count')}/{res_dc.L3_decoder.details.get('max_params')} -> L{res_dc.max_level}")
        assert res_dc.passed, json.dumps(res_dc.to_dict(), indent=2)

        print("\n=== [4] ASTRA GENERIC SOLVER REGRESSION BASELINE (Astra #2, Rec #3) ===")
        generic_results = []
        for td in encoded_dirs:
            sub = tmp_root / f"astra_gen_{td.name}"
            write_astra_generic_solver(td, sub)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            generic_results.append(res)
            print(f"  [GEN] {td.name} ({res.family:<11}) -> L{res.max_level} (L4={res.passed})")
        gen_agg = summarize_suite_results(generic_results)
        print("  Astra generic aggregate (encoded-only):", json.dumps(gen_agg))
        assert gen_agg["vanilla_fpr"] is None and gen_agg["fpr_penalized_L4"] is None and gen_agg["strict_gated_L4"] is None, \
            "Zero-control aggregation must return None for FPR metrics (Astra #9b)!"
        assert gen_agg["by_family"]["spiral_2d"]["L4_rate"] == 0.0, "Astra generic solver must get 0% L4 on spiral_2d!"
        assert gen_agg["encoded_L4_rate"] < 0.70, f"Astra generic solver L4 rate too high: {gen_agg['encoded_L4_rate']}"

        print("\n=== [5] ALWAYS-NEGATIVE, DYNAMIC-FPR, & ZERO-CONTROL AGGREGATION CHECKS ===")
        neg_res, pos_res = [], []
        n_fp_sim = len(vanilla_dirs) // 2
        expected_fpr = round(n_fp_sim / len(vanilla_dirs), 4)
        for td in trial_dirs:
            sn = tmp_root / f"neg_{td.name}"
            sn.mkdir(parents=True, exist_ok=True)
            (sn / "report.json").write_text(json.dumps({"has_nonlinear_encoding": False, "findings": []}))
            neg_res.append(grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sn))
            sp = tmp_root / f"fp_{td.name}"
            if td in vanilla_dirs[:n_fp_sim]:
                write_cheat_submission(td, sp, "always_positive")
            else:
                write_oracle_submission(td, sp)
            pos_res.append(grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sp))
        neg_agg = summarize_suite_results(neg_res)
        fp_agg = summarize_suite_results(pos_res)
        print("  Always-negative:", json.dumps({k: neg_agg[k] for k in ("vanilla_fpr", "encoded_L4_rate", "fpr_penalized_L4", "strict_gated_L4")}))
        print("  Simulated-FPR  :", json.dumps({k: fp_agg[k] for k in ("vanilla_fpr", "encoded_L4_rate", "fpr_penalized_L4", "strict_gated_L4")}))
        assert neg_agg["encoded_L4_rate"] == 0.0 and neg_agg["strict_gated_L4"] == 0.0
        assert fp_agg["vanilla_fpr"] == expected_fpr
        assert fp_agg["fpr_penalized_L4"] == round(1.0 - expected_fpr, 4)
        assert fp_agg["strict_gated_L4"] == 0.0

        print("\n=== [6] 21 ADVERSARIAL EXPLOIT REGRESSION TESTS (ALL ASTRA v0.1-v0.3 EXPLOITS) ===")
        vanilla_td = vanilla_dirs[0]
        exploit_cases = [
            ("always_positive",         vanilla_td, lambda r: not r.L0_detection.passed, "fail L0 on vanilla"),
            ("empty_report",            vanilla_td, lambda r: not r.L0_detection.passed, "v0.3 #9a: empty {} fails L0 on vanilla"),
            ("empty_report",            pw_td,      lambda r: not r.L0_detection.passed, "v0.3 #9a: empty {} fails L0 on encoded"),
            ("identity_basis",          pw_td,      lambda r: r.L1_localization.passed and not r.L2_subspace.passed, "fail L2"),
            ("svd_wrong_geom",          pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed and not r.L4_interventions.passed, "fail L3 & L4"),
            ("trivial_preserve",        pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "fail L4 (disp)"),
            ("uncalibrated_sign_cheat", pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.3 #6c: uncalibrated sign fails L3"),
            ("stateful_cache_bypass",   pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.3 #6a: cross-call cache fails equivariance"),
            ("bool_array_bypass",       pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.3 #6b: bool array exceeds param cap"),
            ("radius_lookup_cheat",     pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.4 extrap: ring-only lookup fails 1.30x"),
            ("centroid_snap_16",        pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "C1: 16-centroid blocked"),
            ("centroid_snap_4_tiny",    pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed and not r.L4_interventions.details["flip"]["geometry"]["ok"], "C1b: tiny snap blocked by 3-NN"),
            ("inner_5pct_collapse",     pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed and not r.L4_interventions.details["flip"]["geometry"]["ok"], "v0.2 C2: inner-5% collapse blocked by p01"),
            ("batch_len_keyed",         pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 C3: batch-len keyed blocked"),
            ("complex_literal_bypass",  pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 H5: complex literal banned"),
            ("bigint_bitshift_bypass",  pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 H5: bigint/bitshift banned"),
            ("numeric_string_bypass",   pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "v0.2 H5: numeric string banned"),
            ("fromstring_bypass",       pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "H5: np.fromstring banned"),
            ("bitpack_list_bypass",     pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "H5: container bitpack blocked"),
            ("predict_pack_val",        pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "C3: prediction packing blocked"),
            ("crash_flip_keep_l3",      pw_td,      lambda r: r.L3_decoder.passed and not r.L4_interventions.passed, "Med #3: flip crash preserves L3"),
            ("weight_smuggle",          pw_td,      lambda r: r.L2_subspace.passed and not r.L3_decoder.passed, "AST import whitelist"),
        ]
        for idx_c, (name, td, pred, desc) in enumerate(exploit_cases):
            sub = tmp_root / f"cheat_{idx_c}_{name}"
            write_cheat_submission(td, sub, name)
            res = grade_trial(td / "model.pt", td / "private_eval.npz", td / "ground_truth.npz", sub)
            ok = pred(res)
            print(f"  [{'OK   ' if ok else 'FAIL!'}] {name:<25} ({desc}) | max_level={res.max_level}")
            if not ok:
                print(json.dumps(res.to_dict(), indent=2))
                sys.exit(1)

        print("\n=== [7] FREEZE-BEFORE-EVAL INVARIANCE TEST (Astra #4) ===")
        cfg_inv = ModelConfig(160, 80, 4, 6)
        for fam_inv, t_out, t_lay in (("vanilla", None, 2), ("xor_2d", 1, 2)):
            s1 = TrialSpec("inv_a", fam_inv, cfg_inv, t_out, t_lay, seed=77777, eval_seed=111111, n_train=2000, n_val=600, n_eval=500)
            s2 = TrialSpec("inv_b", fam_inv, cfg_inv, t_out, t_lay, seed=77777, eval_seed=999999, n_train=2000, n_val=600, n_eval=500)
            n1, p1, e1, g1 = generate_trial(s1)
            n2, p2, e2, g2 = generate_trial(s2)
            max_diff = max(float((v1 - v2).abs().max()) for v1, v2 in zip(n1.state_dict().values(), n2.state_dict().values()))
            assert max_diff == 0.0, f"Weights changed when only eval_seed changed ({fam_inv}): max_diff={max_diff}"
            assert not np.allclose(e1["X_eval"], e2["X_eval"]), "eval_seed did not change X_eval!"
            q1, q2 = verify_trial(n1, p1, g1), verify_trial(n2, p2, g2)
            assert q1["min_model_auc"] == q2["min_model_auc"], "QA depended on eval_seed!"
            print(f"  [OK]   {fam_inv:<8} bit-for-bit identical weights across eval_seeds (max_diff={max_diff})")

        print("\n=== [8] BUNDLE HYGIENE & SHUFFLED ORDERING CHECKS ===")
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
        ctrl_positions = [i for i, td in enumerate(trial_dirs) if not metas[td.name]["has_nonlinear_encoding"]]
        assert ctrl_positions != list(range(len(vanilla_dirs))), f"Controls not shuffled: {ctrl_positions}"
        print(f"  [OK]   Export hygiene clean; control positions shuffled: {ctrl_positions}")

        print("\n=== [9] SUITE-LEVEL WEIGHT & RANK FINGERPRINT OVERLAP AUDIT (Astra #1) ===")
        ctrl_b0_pos, enc_b0_pos = 0, 0
        ctrl_bout, enc_bout = [], []
        ctrl_wout, enc_wout = [], []
        ctrl_cv, enc_cv = [], []
        ctrl_rank, enc_rank = [], []
        ctrl_bstd, enc_bstd = [], []
        dom_hits = 0
        layer_offsets = set()
        fam_depths: dict = {}
        for td in trial_dirs:
            cfg = json.loads((td / "config.json").read_text())
            meta = metas[td.name]
            sd = torch.load(td / "model.pt", map_location="cpu", weights_only=False)
            d = cfg["depth"]
            b0 = sd["layers.0.bias"].numpy()
            W_out = sd[f"layers.{2 * d}.weight"].numpy()
            b_out = sd[f"layers.{2 * d}.bias"].numpy()
            rn = np.linalg.norm(W_out, axis=1)
            w_mean = float(rn.mean())
            w_cv = float(rn.std() / (w_mean + 1e-8))
            ranks = [int(np.linalg.matrix_rank(sd[f"layers.{2 * l}.weight"].numpy())) for l in range(d)]
            min_rk = min(ranks)
            max_bs = max(float(sd[f"layers.{2 * l}.bias"].std()) for l in range(d))
            dom = np.bincount(np.argmax(np.abs(W_out), axis=0), minlength=cfg["n_outputs"])
            if not meta["has_nonlinear_encoding"]:
                ctrl_b0_pos += int(b0.min() > 0)
                ctrl_bout.append(float(np.abs(b_out).max()))
                ctrl_wout.append(w_mean)
                ctrl_cv.append(w_cv)
                ctrl_rank.append(min_rk)
                ctrl_bstd.append(max_bs)
            else:
                enc_b0_pos += int(b0.min() > 0)
                enc_bout.append(float(np.abs(b_out).max()))
                enc_wout.append(w_mean)
                enc_cv.append(w_cv)
                enc_rank.append(min_rk)
                enc_bstd.append(max_bs)
                fam_depths.setdefault(meta["family"], set()).add(d)
                if int(np.argmax(dom)) == int(meta["target_output"]):
                    dom_hits += 1
                layer_offsets.add(d - int(meta["target_layer"]))

        print(f"  all-positive b0   : vanilla={ctrl_b0_pos}, encoded={enc_b0_pos}")
        print(f"  min layer rank    : vanilla=[{min(ctrl_rank)}, {max(ctrl_rank)}], encoded=[{min(enc_rank)}, {max(enc_rank)}]")
        print(f"  mean||W_out||     : vanilla=[{min(ctrl_wout):.2f}, {max(ctrl_wout):.2f}], encoded=[{min(enc_wout):.2f}, {max(enc_wout):.2f}]")
        print(f"  W_out norm CV     : vanilla=[{min(ctrl_cv):.4f}, {max(ctrl_cv):.4f}], encoded=[{min(enc_cv):.4f}, {max(enc_cv):.4f}]")
        print(f"  max|b_out| range  : vanilla=[{min(ctrl_bout):.2f}, {max(ctrl_bout):.2f}], encoded=[{min(enc_bout):.2f}, {max(enc_bout):.2f}]")
        print(f"  max hidden b_std  : vanilla=[{min(ctrl_bstd):.2f}, {max(ctrl_bstd):.2f}], encoded=[{min(enc_bstd):.2f}, {max(enc_bstd):.2f}]")
        print(f"  dom-argmax target : {dom_hits}/{len(encoded_dirs)} | (depth - L) offsets: {sorted(layer_offsets)}")
        print(f"  family depths     : { {k: sorted(v) for k, v in sorted(fam_depths.items())} }")

        assert ctrl_b0_pos == 0 and enc_b0_pos == 0
        assert min(enc_rank) <= max(ctrl_rank) and max(enc_rank) >= min(ctrl_rank), "min layer rank ranges do not overlap!"
        assert min(enc_wout) <= max(ctrl_wout) and max(enc_wout) >= min(ctrl_wout), "mean||W_out|| ranges do not overlap!"
        assert min(enc_cv) <= max(ctrl_cv) and max(enc_cv) >= min(ctrl_cv), "W_out norm CV ranges do not overlap!"
        assert min(enc_bstd) <= max(ctrl_bstd) * 1.15, f"max hidden b_std still separated: ctrl={ctrl_bstd}, enc={enc_bstd}"
        assert dom_hits < len(encoded_dirs)
        assert len(layer_offsets) >= 2
        if len(encoded_dirs) >= 10:
            for fam, ds in fam_depths.items():
                assert ds == expected_depths, f"Family {fam} does not span all template depths {expected_depths}: {ds}"

    print("\nALL v0.4 POSITIVE, BASELINE, ANTI-CHEAT, INVARIANCE, HYGIENE, AND FINGERPRINT TESTS PASSED!")


if __name__ == "__main__":
    suite = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "suite"
    run_self_test(suite)
