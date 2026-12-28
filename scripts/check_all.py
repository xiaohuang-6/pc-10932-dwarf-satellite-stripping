#!/usr/bin/env python3
"""Master verification & adversarial tamper suite for PC-10932 (31 tests with manifest, 29 without).

Modes:
  python3 -B scripts/check_all.py                       # verify saved data + C++17 + 31 tamper tests + manifest
  python3 -B scripts/check_all.py --recompute           # recompute all T1-T5 + audit first
  python3 -B scripts/check_all.py --skip-manifest       # skip manifest SHA-256 check (before final build_manifest)
"""
from __future__ import annotations

if not __debug__ or __import__("sys").flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "data")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_script(name: str) -> None:
    cmd = [sys.executable, "-B", os.path.join(SCRIPTS, name)]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"{name} failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    print(res.stdout.rstrip())


def verify_all_data(data_dir: str, check_manifest_dir: str | None = None) -> None:
    """Strict independent verifier invoked both on real data/ and on tampered copies."""
    t1 = json.load(open(os.path.join(data_dir, "results_t1.json"), encoding="utf-8"))
    t2 = json.load(open(os.path.join(data_dir, "results_t2.json"), encoding="utf-8"))
    t3 = json.load(open(os.path.join(data_dir, "results_t3.json"), encoding="utf-8"))
    t4 = json.load(open(os.path.join(data_dir, "results_t4.json"), encoding="utf-8"))
    t5 = json.load(open(os.path.join(data_dir, "results_t5.json"), encoding="utf-8"))
    cpp = json.load(open(os.path.join(data_dir, "crosscheck_results.json"), encoding="utf-8"))
    aud = json.load(open(os.path.join(data_dir, "audit_report.json"), encoding="utf-8"))
    j24 = json.load(open(os.path.join(data_dir, "jones2024_table2.json"), encoding="utf-8"))

    # T1 checks
    sp1 = t1["sympy_proofs"]
    assert sp1["gg_identity_verified"] is True, "T1 gg_identity failed"
    assert sp1["max_sensitivity_z"] == 1, "T1 max_sensitivity_z must be 1"
    f_crit = 1.0 - 2.0 / math.e
    assert abs(sp1["f_ret_at_max_sensitivity"] - f_crit) < 1e-12, "T1 f_ret_at_max_sensitivity mismatch"
    assert abs(sp1["plummer_gz_max_coeff"] - 2.0 / (3.0 * math.sqrt(3.0))) < 1e-12, "T1 Plummer coeff mismatch"
    assert abs(sp1["keplerian_legacy_factor_1p5_implies_ra_over_rp"] - 3.0) < 1e-12, "T1 ra/rp mismatch"
    assert len(t1["nfw_gz_benchmarks"]) == 5, "T1 nfw_gz_benchmarks count mismatch"
    for b in t1["nfw_gz_benchmarks"]:
        assert b["rad"] < 1e-60, "T1 Arb radius too wide"
    dm_m6 = [r for r in t1["dm_omission_table"] if r["log_mstar"] == 6.0][0]
    assert dm_m6["at_r_hi"]["ratio_tot_over_bary"] > 2.0, "T1 DM bias at M6 r_HI unexpectedly small"
    assert dm_m6["at_r_hi"]["dm_bias_dex_vs_bary"] > 0.3, "T1 DM dex bias unexpectedly small"
    assert abs(dm_m6["at_r_hi"]["dm_bias_dex_vs_bary"] - math.log10(dm_m6["at_r_hi"]["ratio_tot_over_bary"])) < 1e-10, "T1 dex/ratio mismatch"

    # T2 checks
    sp2 = t2["sympy_proofs"]
    assert sp2["imr_derivative_identity_verified"] is True, "T2 imr identity"
    assert sp2["truncated_variance_identity_verified"] is True, "T2 var identity"
    assert sp2["excess_risk_decomposition_verified"] is True, "T2 excess risk identity"
    assert sp2["ridge_nonidentifiability_verified"] is True, "T2 ridge identity"
    u0 = t2["u0_benchmarks"]
    assert abs(float(u0["imr"]) - math.sqrt(2.0 / math.pi)) < 1e-12, "T2 u0 imr mismatch"
    assert abs(float(u0["delta"]) - 2.0 / math.pi) < 1e-12, "T2 u0 delta mismatch"
    assert abs(float(u0["I_full_sig2"]) + float(u0["I_det_sig2"]) - 1.0) < 1e-12, "T2 Fisher sum mismatch"
    assert abs(float(u0["fisher_gain"]) - float(u0["I_full_sig2"]) / float(u0["I_det_sig2"])) < 1e-12, "T2 fisher gain mismatch"
    for row in t2["censoring_bias_table"]:
        assert 0.0 < row["var_ratio_det"] < 1.0, "T2 var ratio out of (0,1)"
        assert row["fisher_gain_full_over_det"] > 1.0, "T2 Fisher gain must exceed 1"
    tob = t2["jones2024_tobit"]
    assert tob["tobit_radial"]["n_total"] == 45 and tob["tobit_radial"]["n_det"] == 23 and tob["tobit_radial"]["n_ul"] == 22, "T2 Jones+24 counts"
    assert tob["tobit_radial"]["grad_max_mp50"] < 1e-5, "T2 Tobit gradient not converged"
    assert tob["inner_lt_100kpc"]["upward_bias_dex"] > 0.0, "T2 inner censoring bias must be positive"
    bu = tob["table2_below_unity_sfr_check"]
    assert bu["n_total"] == 10 and bu["n_nuv_det"] == 9 and bu["n_ha_det"] == 7, "T2 below-unity SFR counts"
    for r in tob["offset_0p5dex_propagation_headline"]:
        assert r["threshold_mhi_over_mstar"] == 1.0 and "gas-poor" in r["label"] and "NOT quenched" in r["label"], "T2 gas-poor label"
        assert abs((r["f_gaspoor_sim_minus_0p5dex"] - r["f_gaspoor_obs_at_tau1"]) - r["delta_f_gaspoor_predicted"]) < 1e-12, "T2 gas-poor diff"
    for r in tob["offset_0p5dex_propagation_tau_0p15_headline"]:
        assert r["threshold_mhi_over_mstar"] == 0.15, "T2 tau=0.15 threshold"
        assert abs((r["f_lt015_sim_minus_0p5dex"] - r["f_lt015_obs"]) - r["delta_f_lt015_predicted"]) < 1e-12, "T2 tau=0.15 diff"
        assert r["delta_f_lt015_predicted"] < 0.25, "T2 tau=0.15 shift unexpectedly large"
    assert j24["n_satellites"] == 46 and j24["n_hi_covered"] == 45 and j24["n_ongoing_rps_bold"] == 4, "Jones+24 metadata mismatch"
    for r in j24["records"]:
        if r["has_hi_measurement"]:
            assert abs((r["log_mhi"] - r["log_mstar"]) - r["log_mhi_over_mstar"]) < 0.02, "Jones+24 row identity failed"

    # T3 checks
    sp3 = t3["sympy_proofs"]
    assert sp3["all_sympy_asserts_passed"] is True, "T3 SymPy flag"
    b34 = t3["benchmarks"]
    assert abs(b34["rp_34p2_q_proj_gamma2"] - math.acos(34.2 / 100.0) / math.acos(34.2 / 300.0)) < 1e-12, "T3 Abel g2 mismatch"
    assert abs(b34["rp_34p2_q_proj_gamma3"] - math.sqrt(1.0 - (34.2 / 100.0) ** 2) / math.sqrt(1.0 - (34.2 / 300.0) ** 2)) < 1e-12, "T3 Abel g3 mismatch"
    assert b34["rp_34p2_q_cyl_gamma2"] < b34["rp_34p2_q_proj_gamma2"], "T3 cylindrical dilution must lower inner q"
    imp_w = t3["impulsiveness_widths_at_3p5_Gyr_inv"]
    assert abs(imp_w["sech2_tau_Myr"] - 1000.0 / 7.0) < 1e-10, "T3 sech2 tau mismatch"

    # T4 checks
    m4 = t4["saga4_mass_fit"]
    assert 7.0 < m4["log_mstar_50"] < 8.0, "T4 M*50 out of range"
    r4 = t4["saga4_radial_and_abel"]
    assert abs(r4["inner_vs_outer_wald"]["delta_f_q"] - (0.518 - 0.132)) < 1e-12, "T4 inner-outer diff mismatch"
    assert r4["constant_null"]["p_value"] < 0.01, "T4 radial decline must reject flat null"
    el4 = m4["elves_field_4_of_15"]
    expected_eta = (0.792 - 4.0 / 15.0) / (1.0 - 4.0 / 15.0)
    assert abs(el4["eta_env_saga_logM6p95_if_ff_4of15"] - expected_eta) < 1e-12, "T4 eta_env mismatch"

    # T5 & C++17 cross-check
    cd = t5["crosscheck_diffs"]
    assert cd["max_nfw_gz_abs_diff"] < 1e-11, "T5 NFW diff"
    assert cd["max_u0_censoring_abs_diff"] < 1e-12, "T5 u0 diff"
    assert cd["max_jones24_tobit_abs_diff"] < 1e-6, "T5 Tobit diff"
    assert cd["max_abel_projection_abs_diff"] < 1e-11, "T5 Abel diff"
    assert cd["max_orbit_rel_diff"] < 1e-8, "T5 orbit diff"
    assert len(t5["python_reference_orbits"]) == 4, "T5 orbit count"
    for o in t5["python_reference_orbits"]:
        assert o["max_rel_energy_err"] < 1e-6, "T5 energy err"
        assert o["max_rel_angmom_err"] < 1e-11, "T5 angmom err"
    ens = cpp["forward_model_ensemble"]["modes"]
    assert ens["dm_scatter_0p3"]["mean_log_fg_alfalfa_det"] > ens["dm_scatter_0p3"]["mean_log_fg_all"], "T5 ALFALFA upward bias failed"
    assert ens["baryons_only_no_scatter"]["f_q_true"] > ens["dm_no_scatter"]["f_q_true"], "T5 baryon-only over-quenching failed"
    assert ens["dm_scatter_0p3_cgm_plus_0p5dex"]["f_q_true"] > ens["dm_scatter_0p3"]["f_q_true"], "T5 +0.5dex CGM must raise f_q"
    mpars = cpp["forward_model_ensemble"]["model_parameters"]
    assert mpars["depletion_tau_gyr"] == 2.5 and mpars["t_since_range_gyr"] == [0.3, 4.0], "T5 depletion params"
    assert mpars["baseline_quench_threshold_mhi_over_mstar"] == 0.15, "T5 baseline threshold"
    abl = cpp["forward_model_ensemble"]["sensitivity_ablations"]
    sr = abl["summary_ratios"]
    exp_t1_sc = abl["threshold_mhi_over_mstar_lt_1"]["dm_scatter_0p5"]["f_q_true"] / abl["threshold_mhi_over_mstar_lt_1"]["dm_scatter_0p3"]["f_q_true"]
    exp_t1_cgm = abl["threshold_mhi_over_mstar_lt_1"]["dm_scatter_0p3_cgm_plus_0p5dex"]["f_q_true"] / abl["threshold_mhi_over_mstar_lt_1"]["dm_scatter_0p3"]["f_q_true"]
    assert abs(sr["thresh_lt_1p0_scatter_0p5_over_0p3"] - exp_t1_sc) < 1e-12, "T5 ablation scatter ratio mismatch"
    assert abs(sr["thresh_lt_1p0_cgm_plus_0p5_over_0p3"] - exp_t1_cgm) < 1e-12, "T5 ablation CGM ratio mismatch"
    assert abl["no_rps_depletion_only"]["sigma_0p5"]["f_q_true"] > 0.0, "T5 no-RPS depletion tail check"
    assert abl["threshold_mhi_over_mstar_lt_1"]["dm_no_scatter"]["f_q_true"] > 0.30, "T5 lt1 dm_no_scatter check"
    assert sr["thresh_lt_1p0_cgm_plus_0p5_over_0p3"] > sr["thresh_lt_1p0_scatter_0p5_over_0p3"], "T5 lt1 ordering check"

    # Audit checks (strictly separated categories; zero verified/confirmed booleans)
    assert aud["n_checked_by_calculation"] == len(aud["checked_by_calculation"]), "Audit count mismatch"
    assert aud["n_flagged"] == sum(1 for e in aud["checked_by_calculation"] if e["status"] == "flagged"), "Audit flagged count"
    assert aud["n_pass"] == sum(1 for e in aud["checked_by_calculation"] if e["status"] == "pass"), "Audit pass count"
    assert aud["n_textual_discrepancies_manual_reading"] == len(aud["textual_discrepancies_manual_reading"]), "Audit manual disc count"
    assert aud["n_modeling_sensitivity_notes"] == len(aud["modeling_sensitivity_notes"]), "Audit modeling notes count"
    assert aud["n_manual_reading_only"] == len(aud["manual_reading_only"]), "Audit manual bibliography count"
    assert aud["n_flagged"] >= 4, "Audit expected >=4 flagged entries"
    calc_ids = {e["id"] for e in aud["checked_by_calculation"]}
    assert "samuel23_impulsiveness_vs_crossing_time" not in calc_ids, "Samuel+23 must not be in checked_by_calculation"
    assert "jones24_rps_toy_model_dm_and_vmax_sensitivity" not in calc_ids, "Jones+24 toy model must not be flagged"
    assert "elves3_sec_iv2_radial_tq_polarity_reversal" not in calc_ids, "ELVES III prose contradiction must not be in checked_by_calculation"
    for e in aud["checked_by_calculation"]:
        assert e["status"] in {"pass", "flagged"}, "Invalid audit status"
        assert "verified" not in e and "confirmed" not in e, "Hardcoded boolean key forbidden"
    for e in aud["textual_discrepancies_manual_reading"]:
        assert e["classification"] == "noted_manual_reading", "Invalid manual discrepancy classification"
        assert "verified" not in e and "confirmed" not in e, "Hardcoded boolean key forbidden"
    for e in aud["modeling_sensitivity_notes"]:
        assert e["classification"] in {"modeling_choice", "context_note"}, "Invalid modeling note classification"
        assert e.get("status") != "flagged", "Modeling notes must not carry flagged status"
        assert "verified" not in e and "confirmed" not in e, "Hardcoded boolean key forbidden"

    # Manifest SHA-256 verification
    if check_manifest_dir is not None:
        mp_path = os.path.join(check_manifest_dir, "manifest.json")
        man = json.load(open(mp_path, encoding="utf-8"))
        assert man["schema"] == "pc-manifest/1" and man["problem"] == "PC-10932", "Manifest header"
        assert man["file_count"] == len(man["files"]), "Manifest file_count mismatch"
        for rel, exp_sha in man["files"].items():
            full = os.path.join(check_manifest_dir, rel)
            assert os.path.isfile(full), f"Missing manifest file: {rel}"
            got_sha = sha256_file(full)
            assert got_sha == exp_sha, f"SHA-256 mismatch on {rel}"


def run_tamper_suite(check_manifest: bool) -> int:
    """Adversarial tamper tests executed inside an isolated temporary directory."""
    def mutate(filename: str, fn):
        def _apply(d: str, mdir: str | None) -> None:
            p = os.path.join(d, filename)
            obj = json.load(open(p, encoding="utf-8"))
            fn(obj)
            json.dump(obj, open(p, "w", encoding="utf-8"))
        return _apply

    def mutate_manifest(fn):
        def _apply(d: str, mdir: str | None) -> None:
            assert mdir is not None
            fn(mdir)
        return _apply

    tests = [
        ("T1_gg_flag_false", mutate("results_t1.json", lambda o: o["sympy_proofs"].__setitem__("gg_identity_verified", False))),
        ("T1_max_sens_z_2", mutate("results_t1.json", lambda o: o["sympy_proofs"].__setitem__("max_sensitivity_z", 2))),
        ("T1_f_crit_shift", mutate("results_t1.json", lambda o: o["sympy_proofs"].__setitem__("f_ret_at_max_sensitivity", 0.30))),
        ("T1_plummer_coeff", mutate("results_t1.json", lambda o: o["sympy_proofs"].__setitem__("plummer_gz_max_coeff", 0.5))),
        ("T1_arb_radius_wide", mutate("results_t1.json", lambda o: o["nfw_gz_benchmarks"][0].__setitem__("rad", 1e-10))),
        ("T1_dm_dex_ratio_break", mutate("results_t1.json", lambda o: o["dm_omission_table"][1]["at_r_hi"].__setitem__("dm_bias_dex_vs_bary", 0.99))),
        ("T2_imr_u0_wrong", mutate("results_t2.json", lambda o: o["u0_benchmarks"].__setitem__("imr", "0.500000000000"))),
        ("T2_fisher_sum_break", mutate("results_t2.json", lambda o: o["u0_benchmarks"].__setitem__("I_full_sig2", "0.900000000000"))),
        ("T2_var_ratio_gt1", mutate("results_t2.json", lambda o: o["censoring_bias_table"][0].__setitem__("var_ratio_det", 1.2))),
        ("T2_tobit_ul_count", mutate("results_t2.json", lambda o: o["jones2024_tobit"]["tobit_radial"].__setitem__("n_ul", 21))),
        ("T2_tobit_grad_large", mutate("results_t2.json", lambda o: o["jones2024_tobit"]["tobit_radial"].__setitem__("grad_max_mp50", 1e-2))),
        ("T2_j24_row_identity", mutate("jones2024_table2.json", lambda o: o["records"][0].__setitem__("log_mhi_over_mstar", 0.5))),
        ("T2_j24_rps_count", mutate("jones2024_table2.json", lambda o: o.__setitem__("n_ongoing_rps_bold", 3))),
        ("T2_gaspoor_shift_break", mutate("results_t2.json", lambda o: o["jones2024_tobit"]["offset_0p5dex_propagation_headline"][0].__setitem__("delta_f_gaspoor_predicted", 0.99))),
        ("T2_tau015_shift_break", mutate("results_t2.json", lambda o: o["jones2024_tobit"]["offset_0p5dex_propagation_tau_0p15_headline"][0].__setitem__("delta_f_lt015_predicted", 0.99))),
        ("T3_abel_g2_wrong", mutate("results_t3.json", lambda o: o["benchmarks"].__setitem__("rp_34p2_q_proj_gamma2", 0.9))),
        ("T3_abel_g3_wrong", mutate("results_t3.json", lambda o: o["benchmarks"].__setitem__("rp_34p2_q_proj_gamma3", 0.5))),
        ("T3_cyl_above_proj", mutate("results_t3.json", lambda o: o["benchmarks"].__setitem__("rp_34p2_q_cyl_gamma2", 0.99))),
        ("T3_sech2_tau_wrong", mutate("results_t3.json", lambda o: o["impulsiveness_widths_at_3p5_Gyr_inv"].__setitem__("sech2_tau_Myr", 200.0))),
        ("T4_inner_outer_diff", mutate("results_t4.json", lambda o: o["saga4_radial_and_abel"]["inner_vs_outer_wald"].__setitem__("delta_f_q", 0.1))),
        ("T4_eta_env_wrong", mutate("results_t4.json", lambda o: o["saga4_mass_fit"]["elves_field_4_of_15"].__setitem__("eta_env_saga_logM6p95_if_ff_4of15", 0.5))),
        ("T5_cpp_nfw_tol", mutate("results_t5.json", lambda o: o["crosscheck_diffs"].__setitem__("max_nfw_gz_abs_diff", 1e-3))),
        ("T5_orbit_energy_err", mutate("results_t5.json", lambda o: o["python_reference_orbits"][0].__setitem__("max_rel_energy_err", 0.01))),
        ("T5_alfalfa_bias_flip", mutate("crosscheck_results.json", lambda o: o["forward_model_ensemble"]["modes"]["dm_scatter_0p3"].__setitem__("mean_log_fg_alfalfa_det", -2.5))),
        ("T5_ablation_ratio_break", mutate("crosscheck_results.json", lambda o: o["forward_model_ensemble"]["sensitivity_ablations"]["summary_ratios"].__setitem__("thresh_lt_1p0_scatter_0p5_over_0p3", 9.9))),
        ("AUDIT_flagged_count", mutate("audit_report.json", lambda o: o.__setitem__("n_flagged", 99))),
        ("AUDIT_hardcoded_bool", mutate("audit_report.json", lambda o: o["checked_by_calculation"][0].__setitem__("verified", True))),
        ("AUDIT_samuel_reflagged", mutate("audit_report.json", lambda o: o["modeling_sensitivity_notes"][1].__setitem__("status", "flagged"))),
        ("AUDIT_manual_disc_count", mutate("audit_report.json", lambda o: o.__setitem__("n_textual_discrepancies_manual_reading", 9))),
    ]
    if check_manifest:
        def tamper_sha(mdir: str) -> None:
            p = os.path.join(mdir, "manifest.json")
            m = json.load(open(p, encoding="utf-8"))
            k = sorted(m["files"].keys())[0]
            m["files"][k] = "0" * 64
            json.dump(m, open(p, "w", encoding="utf-8"))

        def tamper_missing(mdir: str) -> None:
            p = os.path.join(mdir, "manifest.json")
            m = json.load(open(p, encoding="utf-8"))
            m["files"]["data/does_not_exist.json"] = "a" * 64
            m["file_count"] = len(m["files"])
            json.dump(m, open(p, "w", encoding="utf-8"))

        tests.append(("MANIFEST_sha_mismatch", mutate_manifest(tamper_sha)))
        tests.append(("MANIFEST_missing_file", mutate_manifest(tamper_missing)))

    rejected = 0
    for name, mut in tests:
        with tempfile.TemporaryDirectory() as td:
            dcopy = os.path.join(td, "data")
            shutil.copytree(DATA, dcopy)
            mdir = None
            if check_manifest:
                mdir = td
                shutil.copy2(os.path.join(ROOT, "manifest.json"), os.path.join(td, "manifest.json"))
                for rel in ["README.md", "proof.md", "log.md", "LICENSE", "verify.sh", "scripts", "trace"]:
                    src = os.path.join(ROOT, rel)
                    dst = os.path.join(td, rel)
                    if os.path.isdir(src):
                        shutil.copytree(src, dst)
                    elif os.path.isfile(src):
                        shutil.copy2(src, dst)
            mut(dcopy, mdir)
            try:
                verify_all_data(dcopy, mdir)
            except (AssertionError, KeyError, ValueError):
                rejected += 1
            else:
                raise RuntimeError(f"TAMPER TEST FAILED TO REJECT: {name}")
    return rejected


def check_no_pyc() -> int:
    cnt = 0
    for dp, dns, fns in os.walk(ROOT):
        if ".git" in dns:
            dns.remove(".git")
        for fn in fns:
            if fn.endswith((".pyc", ".pyo")):
                cnt += 1
    return cnt


def main() -> None:
    recompute = "--recompute" in sys.argv
    skip_manifest = "--skip-manifest" in sys.argv
    if recompute:
        for s in [
            "prove_theorem_1.py",
            "prove_theorem_2.py",
            "prove_theorem_3.py",
            "prove_theorem_4.py",
            "prove_theorem_5.py",
            "audit_literature.py",
        ]:
            run_script(s)

    check_m = (not skip_manifest) and os.path.isfile(os.path.join(ROOT, "manifest.json"))
    verify_all_data(DATA, ROOT if check_m else None)
    n_rej = run_tamper_suite(check_m)
    pyc_cnt = check_no_pyc()
    assert pyc_cnt == 0, f"Found {pyc_cnt} .pyc/.pyo files!"
    man_str = f"VERIFIED ({json.load(open(os.path.join(ROOT,'manifest.json')))['file_count']} files)" if check_m else "SKIPPED"
    print(f"TAMPER_TESTS={n_rej}/{n_rej} REJECTED")
    print(f"MANIFEST={man_str}")
    print(f"PYC_COUNT={pyc_cnt}")
    print("CHECK_ALL=PASS")


if __name__ == "__main__":
    main()
