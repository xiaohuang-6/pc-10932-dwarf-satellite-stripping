#!/usr/bin/env python3
"""Theorem 4 — Quantitative Synthesis of Primary-Source Tables (SAGA IV Tables A.1 & A.2,
ELVES-Field 4/15 Baseline, HI Survey Flux-Limit Completeness, Jones+24 CGM Sensitivity).

All transcribed numbers carry exact arXiv locators verified against extracted PDFs/HTMLs.
"""
from __future__ import annotations

if not __debug__ or __import__("sys").flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import json
import math
import os

import mpmath as mp
import numpy as np
from scipy import optimize, stats

mp.mp.dps = 50

# SAGA IV (Geha et al. 2024, arXiv:2404.14499v2) Table A.1 verbatim:
# (log10(M_*/M_sun), f_quenched, sigma_f_quenched)
SAGA4_TABLE_A1 = [
    (9.38, 0.135, 0.049),
    (8.62, 0.160, 0.053),
    (8.15, 0.259, 0.061),
    (7.83, 0.335, 0.063),
    (7.57, 0.408, 0.061),
    (7.31, 0.562, 0.056),
    (6.95, 0.792, 0.026),
]

# SAGA IV (Geha et al. 2024, arXiv:2404.14499v2) Table A.2 verbatim (Gold sample, M_* > 10^7.5 M_sun):
# (d_proj_kpc, f_quenched, sigma_f_quenched)
SAGA4_TABLE_A2 = [
    (34.2, 0.518, 0.071),
    (82.5, 0.252, 0.067),
    (130.8, 0.247, 0.073),
    (179.2, 0.166, 0.064),
    (227.5, 0.205, 0.065),
    (275.8, 0.132, 0.048),
]


def logistic_mass_fit() -> dict:
    """Weighted nonlinear least-squares logistic fit f_q(x) = 1 / (1 + exp(k * (x - x50))) to Table A.1."""
    x = np.array([r[0] for r in SAGA4_TABLE_A1], dtype=np.float64)
    y = np.array([r[1] for r in SAGA4_TABLE_A1], dtype=np.float64)
    sy = np.array([r[2] for r in SAGA4_TABLE_A1], dtype=np.float64)

    def resid(p):
        k, x50 = p
        pred = 1.0 / (1.0 + np.exp(k * (x - x50)))
        return (pred - y) / sy

    res = optimize.least_squares(resid, x0=[2.0, 7.45], method="lm")
    k_hat, x50_hat = float(res.x[0]), float(res.x[1])
    J = res.jac
    chi2 = float(np.sum(res.fun**2))
    dof = len(x) - 2
    cov = np.linalg.inv(J.T @ J)
    se = np.sqrt(np.diag(cov))

    # Reconstruct implied effective N in each bin from SAGA IV's MAP formula:
    # sigma^2 = p'(1-p')/N -> N_eff ~ f(1-f)/sigma^2 (ignoring +1/+2 finite-sample tweak)
    n_eff = [float(f * (1 - f) / (s * s)) for _, f, s in SAGA4_TABLE_A1]

    # Check Geha+24's MW draw probability!
    # Most massive 5 MW satellites in 10^6.75 - 10^10 M_sun: LMC (~9.18), SMC (~8.66), Sgr (~7.32), Fornax (~7.30), Leo I (~6.74/6.7)
    # Using Table A.1 probabilities matched to approximate MW masses (LMC: bin 9.38->0.135, SMC: 8.62->0.160,
    # Sgr/Fornax: 7.31->0.562, 5th sat (~6.95): 0.792):
    p_mw_exact = (1 - 0.135) * (1 - 0.160) * 0.562 * 0.562 * 0.792
    # Also using logistic fit at exact masses (9.18, 8.66, 7.32, 7.30, 6.74):
    def fq_log(lm):
        return 1.0 / (1.0 + math.exp(k_hat * (lm - x50_hat)))
    p_mw_fit = (1 - fq_log(9.18)) * (1 - fq_log(8.66)) * fq_log(7.32) * fq_log(7.30) * fq_log(6.74)

    # Check exact ELVES-Field (Carlsten+26, arXiv:2602.16778v1) baseline at M_* < 10^7 M_sun: ~4/15 = 0.2667
    # Compute exact Jeffreys 68% interval (Beta(4.5, 11.5)) & Wilson 68% interval for 4/15
    k_el, n_el = 4, 15
    f_el = k_el / n_el
    jef_lo = float(stats.beta.ppf(0.15865525393145707, k_el + 0.5, n_el - k_el + 0.5))
    jef_hi = float(stats.beta.ppf(1 - 0.15865525393145707, k_el + 0.5, n_el - k_el + 0.5))
    # Apply van den Bosch+08 environmental quenching efficiency to SAGA lowest bin (log M_*=6.95, f_q=0.792 +- 0.026):
    f_sat_low = 0.792
    sf_sat_low = 0.026
    eta_if_0 = f_sat_low
    eta_if_el = (f_sat_low - f_el) / (1 - f_el)
    # Propagate independent errors on f_sat_low and f_el (using symmetric half-width of Jeffreys CI)
    sf_el = 0.5 * (jef_hi - jef_lo)
    s_eta_el = math.sqrt((sf_sat_low / (1 - f_el)) ** 2 + ((1 - f_sat_low) * sf_el / (1 - f_el) ** 2) ** 2)

    # Also compute exact ELVES-Field sensitivity across f_field in [0, 0.30]
    eta_curve = [
        {"f_field": ff, "eta_env_at_logM6p95": (f_sat_low - ff) / (1 - ff)}
        for ff in [0.0, 0.05, 0.10, 0.20, round(f_el, 6), 0.30, 0.40]
    ]

    return {
        "source": "Geha et al. (2024), arXiv:2404.14499v2, Table A.1",
        "k_slope": k_hat,
        "k_slope_se": float(se[0]),
        "log_mstar_50": x50_hat,
        "log_mstar_50_se": float(se[1]),
        "chi2": chi2,
        "dof": dof,
        "p_value_gof": float(1 - stats.chi2.cdf(chi2, dof)),
        "implied_n_eff_per_bin": n_eff,
        "mw_5sat_draw_prob_binned": p_mw_exact,
        "mw_5sat_draw_prob_logistic": p_mw_fit,
        "saga4_reported_mw_draw_prob": 0.16,
        "elves_field_4_of_15": {
            "f_field": f_el,
            "jeffreys_68_lo": jef_lo,
            "jeffreys_68_hi": jef_hi,
            "eta_env_saga_logM6p95_if_ff0": eta_if_0,
            "eta_env_saga_logM6p95_if_ff_4of15": eta_if_el,
            "eta_env_saga_logM6p95_se": s_eta_el,
            "sensitivity_curve": eta_curve,
        },
    }


def radial_analysis_and_deprojection() -> dict:
    """Weighted linear, exponential, and inverse-Abel deprojection analysis of SAGA IV Table A.2."""
    r = np.array([row[0] for row in SAGA4_TABLE_A2], dtype=np.float64)
    y = np.array([row[1] for row in SAGA4_TABLE_A2], dtype=np.float64)
    sy = np.array([row[2] for row in SAGA4_TABLE_A2], dtype=np.float64)
    w = 1.0 / (sy * sy)

    # 1. Constant (flat) null hypothesis test
    y_bar = float(np.sum(w * y) / np.sum(w))
    chi2_flat = float(np.sum(w * (y - y_bar) ** 2))
    p_flat = float(1 - stats.chi2.cdf(chi2_flat, len(r) - 1))

    # 2. Inner-vs-outer exact Wald difference (34.2 kpc vs 275.8 kpc)
    diff_in_out = float(y[0] - y[-1])
    se_diff = float(math.sqrt(sy[0] ** 2 + sy[-1] ** 2))
    z_in_out = diff_in_out / se_diff
    p_in_out_2s = float(2 * stats.norm.sf(abs(z_in_out)))

    # 3. Weighted linear regression f_q(d) = a + b * (d / 100 kpc)
    x = r / 100.0
    X = np.column_stack([np.ones(len(x)), x])
    W = np.diag(w)
    cov_lin = np.linalg.inv(X.T @ W @ X)
    beta_lin = cov_lin @ (X.T @ W @ y)
    se_lin = np.sqrt(np.diag(cov_lin))
    chi2_lin = float(np.sum(w * (y - X @ beta_lin) ** 2))
    z_slope = float(beta_lin[1] / se_lin[1])
    p_slope_2s = float(2 * stats.norm.sf(abs(z_slope)))

    # 4. Weighted exponential fit f_q(d) = f0 * exp(-d / R_q)
    res_exp = optimize.least_squares(lambda p: (p[0] * np.exp(-r / p[1]) - y) / sy, x0=[0.6, 150.0])
    f0_e, rq_e = float(res_exp.x[0]), float(res_exp.x[1])
    chi2_exp = float(np.sum(res_exp.fun**2))
    cov_exp = np.linalg.inv(res_exp.jac.T @ res_exp.jac)
    se_exp = np.sqrt(np.diag(cov_exp))

    # 5. Parametric 3D Abel forward-fit matching Table A.2 under n(r) ~ r^{-2} on [0, 300 kpc]:
    #    Test two 3D quenching laws:
    #    (a) step function q_3D(r) = q_in for r < r_q, q_out for r >= r_q
    #    (b) power/exponential q_3D(r) = A * exp(-r / r_3d)
    rv = 300.0
    def q_proj_step_g2(rp: float, rq: float, q_in: float, q_out: float) -> float:
        if rp >= rq:
            return q_out
        frac = math.acos(rp / rq) / math.acos(rp / rv)
        return q_in * frac + q_out * (1.0 - frac)

    res_step = optimize.least_squares(
        lambda p: np.array([q_proj_step_g2(ri, p[0], p[1], p[2]) for ri in r]) - y / 1.0,
        x0=[80.0, 0.9, 0.15],
        bounds=([40.0, 0.0, 0.0], [200.0, 1.0, 0.5]),
    )
    # Proper weighted step fit!
    res_step_w = optimize.least_squares(
        lambda p: (np.array([q_proj_step_g2(ri, p[0], p[1], p[2]) for ri in r]) - y) / sy,
        x0=[85.0, 0.95, 0.15],
        bounds=([36.0, 0.0, 0.0], [250.0, 1.0, 0.5]),
    )
    rq_3d, q_in_3d, q_out_3d = [float(v) for v in res_step_w.x]
    chi2_step_3d = float(np.sum(res_step_w.fun**2))

    # Also test exact q_in = 1.0 (purely quenched core r < r_q) with free (r_q, q_out)
    res_step_core1 = optimize.least_squares(
        lambda p: (np.array([q_proj_step_g2(ri, p[0], 1.0, p[1]) for ri in r]) - y) / sy,
        x0=[70.0, 0.16],
        bounds=([36.0, 0.0], [250.0, 0.5]),
    )
    rq_c1, qout_c1 = [float(v) for v in res_step_core1.x]
    chi2_c1 = float(np.sum(res_step_core1.fun**2))

    # Check implied n_eff in Table A.2
    n_eff_a2 = [float(f * (1 - f) / (s * s)) for _, f, s in SAGA4_TABLE_A2]
    # Also check exact consistency of Table A.2 outer bin (0.132 +- 0.048) vs text ("15 +- 7%")
    avg_outer2 = 0.5 * (0.205 + 0.132)
    return {
        "source": "Geha et al. (2024), arXiv:2404.14499v2, Table A.2 (Gold sample)",
        "constant_null": {"f_q_mean": y_bar, "chi2": chi2_flat, "dof": len(r) - 1, "p_value": p_flat},
        "inner_vs_outer_wald": {
            "d_in_kpc": 34.2,
            "f_in": 0.518,
            "d_out_kpc": 275.8,
            "f_out": 0.132,
            "delta_f_q": diff_in_out,
            "se_delta": se_diff,
            "z_score": z_in_out,
            "p_value_two_sided": p_in_out_2s,
        },
        "linear_fit_per_100kpc": {
            "intercept": float(beta_lin[0]),
            "intercept_se": float(se_lin[0]),
            "slope_per_100kpc": float(beta_lin[1]),
            "slope_se": float(se_lin[1]),
            "z_slope": z_slope,
            "p_slope_two_sided": p_slope_2s,
            "chi2": chi2_lin,
            "dof": len(r) - 2,
        },
        "exponential_fit": {
            "f0": f0_e,
            "f0_se": float(se_exp[0]),
            "R_q_kpc": rq_e,
            "R_q_se_kpc": float(se_exp[1]),
            "chi2": chi2_exp,
            "dof": len(r) - 2,
        },
        "abel_3d_step_fit_gamma2": {
            "r_q_kpc": rq_3d,
            "q_in_3d": q_in_3d,
            "q_out_3d": q_out_3d,
            "chi2": chi2_step_3d,
            "dof": len(r) - 3,
        },
        "abel_3d_quenched_core_q1_gamma2": {
            "r_q_kpc": rq_c1,
            "q_out_3d": qout_c1,
            "chi2": chi2_c1,
            "dof": len(r) - 2,
        },
        "implied_n_eff_per_bin": n_eff_a2,
        "text_vs_table_outer_check": {
            "table_275p8_f_q": 0.132,
            "table_275p8_sigma": 0.048,
            "text_sec_III3_virial_f_q": 0.15,
            "text_sec_III3_virial_sigma": 0.07,
            "avg_outer_two_bins": avg_outer2,
        },
    }


def hi_survey_completeness() -> list[dict]:
    """Exact HI mass detection limits M_HI = 2.356e5 D^2 F_HI vs Bradford+15 isolated relation.
    Demonstrates the maximum detectable gas depletion depth Delta_max = log10(M_HI,B15 / M_HI,lim).
    """
    surveys = [
        ("SAGA_ALFALFA_typo_0p3mJy_25Mpc", 25.0, 0.0003),
        ("SAGA_ALFALFA_typo_0p3mJy_40Mpc", 40.0, 0.0003),
        ("ALFALFA_0p3Jy_25Mpc", 25.0, 0.3),
        ("ALFALFA_0p3Jy_40Mpc", 40.0, 0.3),
        ("ALFALFA_0p5Jy_35Mpc", 35.0, 0.5),
        ("FASHI_0p1Jy_35Mpc", 35.0, 0.1),
        ("HIPASS_5p0Jy_35Mpc", 35.0, 5.0),
        ("GBT_LV_5sig_8Mpc_1mJy", 8.0, 0.25),   # 5 * 50 km/s * 1 mJy = 0.25 Jy km/s (Karunakaran+22 Eq. 2)
        ("GBT_LV_5sig_5Mpc_0p5mJy", 5.0, 0.125),
        ("LG_100kpc_0p1Jy", 0.1, 0.1),
    ]
    rows = []
    for name, d_mpc, f_jy in surveys:
        m_lim = 2.356e5 * (d_mpc**2) * f_jy
        log_mlim = math.log10(m_lim)
        depths = {}
        for lms in [6.0, 7.0, 7.5, 8.0, 8.5, 9.0]:
            if lms < 8.6:
                log_mhi_b15 = 1.052 * lms + 0.236 - math.log10(1.4)
            else:
                log_mhi_b15 = 0.461 * lms + 5.329 - math.log10(1.4)
            depths[f"logM{lms:.1f}"] = log_mhi_b15 - log_mlim
        rows.append({
            "survey_case": name,
            "D_mpc": d_mpc,
            "F_hi_Jy_kms": f_jy,
            "M_hi_lim_msun": m_lim,
            "log10_M_hi_lim": log_mlim,
            "detectable_depletion_depth_dex": depths,
        })
    return rows


def jones24_rho_cgm_sensitivity() -> dict:
    """Test sensitivity of Jones+24's quoted log10(rho_CGM / g cm^-3) = -27.3 to:
      (a) velocity upper bound v_max = 275 vs 350 km/s (uniform draw over [|dcz|, v_max]),
      (b) missing dark-matter halo restoring force (from Theorem 1 results_t1.json!).
    """
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    j24 = json.load(open(os.path.join(data_dir, "jones2024_table2.json"), encoding="utf-8"))
    t1 = json.load(open(os.path.join(data_dir, "results_t1.json"), encoding="utf-8"))
    dets = [r for r in j24["records"] if r["has_hi_measurement"] and not r["is_upper_limit"]]

    # Exact E[v^2] = (a^2 + a*b + b^2)/3 for v ~ U(a, b) with a = |Delta cz|, b = v_max
    def mean_v2(vmax: float) -> float:
        vals = []
        for r in dets:
            a = min(abs(r["delta_cz_kms"]), vmax)
            vals.append((a * a + a * vmax + vmax * vmax) / 3.0)
        return float(np.mean(vals))

    # Also harmonic mean E[1/v^2] = 1/(a*b) since rho_CGM = P_rest / v^2!
    def mean_inv_v2(vmax: float) -> float:
        vals = []
        for r in dets:
            a = max(1.0, min(abs(r["delta_cz_kms"]), vmax - 1e-6))
            vals.append(1.0 / (a * vmax))
        return float(np.mean(vals))

    mv2_275 = mean_v2(275.0)
    mv2_350 = mean_v2(350.0)
    # Shift in median inferred log10(rho_CGM) when replacing v_max = 275 -> 350 km/s
    median_shifts = []
    for r in dets:
        a = abs(r["delta_cz_kms"])
        if a < 275:
            med_275 = 0.5 * (a + 275.0)
            med_350 = 0.5 * (a + 350.0)
            median_shifts.append(-2.0 * math.log10(med_350 / med_275))

    dm_m8 = [r for r in t1["dm_omission_table"] if r["log_mstar"] == 8.0][0]["at_r_hi"]["dm_bias_dex_vs_bary"]
    dm_m75 = [r for r in t1["dm_omission_table"] if r["log_mstar"] == 7.5][0]["at_r_hi"]["dm_bias_dex_vs_bary"]
    return {
        "n_hi_detections": len(dets),
        "jones24_quoted_log10_rho_cgm": -27.3,
        "mean_v2_275_kms2": mv2_275,
        "mean_v2_350_kms2": mv2_350,
        "log10_rho_shift_vmax_275_to_350_from_mean_v2": -math.log10(mv2_350 / mv2_275),
        "log10_rho_shift_vmax_275_to_350_from_median_v": float(np.mean(median_shifts)),
        "log10_rho_shift_vmax_275_to_350_naive_sq": -2.0 * math.log10(350.0 / 275.0),
        "salem2015_mw_log10_rho_at_48p2kpc": math.log10(1.1e-4 * 1.16 * 1.67262192369e-24),
        "dm_restoring_bias_dex_logM7p5_at_rHI": dm_m75,
        "dm_restoring_bias_dex_logM8p0_at_rHI": dm_m8,
    }


def binomial_ci_comparison() -> list[dict]:
    """Compare SAGA IV MAP sqrt(p'(1-p')/N) with Wilson score 68% CI and Jeffreys 68% CI."""
    z = 1.0  # 68.27% ~ 1-sigma
    rows = []
    for n, k in [(15, 4), (10, 0), (10, 10), (50, 26), (100, 13)]:
        p_map = (k + 1) / (n + 2)
        hw_map = math.sqrt(p_map * (1 - p_map) / n)
        # Wilson 68%
        denom = 1 + z * z / n
        ctr = (k / n + z * z / (2 * n)) / denom
        hw_wil = z * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n)) / denom
        # Jeffreys 68%
        p_tail = float(stats.norm.sf(1.0))
        j_lo = float(stats.beta.ppf(p_tail, k + 0.5, n - k + 0.5)) if k > 0 else 0.0
        j_hi = float(stats.beta.ppf(1 - p_tail, k + 0.5, n - k + 0.5)) if k < n else 1.0
        rows.append({
            "N": n, "k": k, "p_hat": k / n,
            "map_center": p_map, "map_hw": hw_map,
            "wilson_center": ctr, "wilson_hw": hw_wil,
            "jeffreys_lo": j_lo, "jeffreys_hi": j_hi,
        })
    return rows


def main() -> None:
    mass = logistic_mass_fit()
    rad = radial_analysis_and_deprojection()
    hi_lim = hi_survey_completeness()
    j24_sens = jones24_rho_cgm_sensitivity()
    bci = binomial_ci_comparison()

    out = {
        "theorem": "Theorem 4 — Primary-source empirical synthesis (SAGA IV, ELVES-Field, HI limits, Jones+24)",
        "saga4_mass_fit": mass,
        "saga4_radial_and_abel": rad,
        "hi_survey_completeness": hi_lim,
        "jones24_rho_cgm_sensitivity": j24_sens,
        "binomial_ci_comparison": bci,
    }
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    with open(os.path.join(data_dir, "results_t4.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print(
        f"T4_MASS_FIT: logM*50={mass['log_mstar_50']:.3f}+-{mass['log_mstar_50_se']:.3f}, "
        f"k={mass['k_slope']:.3f}+-{mass['k_slope_se']:.3f}, chi2={mass['chi2']:.2f}/{mass['dof']}, "
        f"MW_draw={mass['mw_5sat_draw_prob_binned']:.3f} (fit {mass['mw_5sat_draw_prob_logistic']:.3f}) vs SAGA 0.16"
    )
    el = mass["elves_field_4_of_15"]
    print(
        f"T4_ELVES_FIELD: 4/15={el['f_field']:.3f} [{el['jeffreys_68_lo']:.3f},{el['jeffreys_68_hi']:.3f}] -> "
        f"eta_env(logM=6.95)={el['eta_env_saga_logM6p95_if_ff_4of15']:.3f}+-{el['eta_env_saga_logM6p95_se']:.3f} vs 0.792"
    )
    print(
        f"T4_RADIAL: flat chi2={rad['constant_null']['chi2']:.2f} (p={rad['constant_null']['p_value']:.4f}), "
        f"in-out z={rad['inner_vs_outer_wald']['z_score']:.2f} (p={rad['inner_vs_outer_wald']['p_value_two_sided']:.2e}), "
        f"R_q={rad['exponential_fit']['R_q_kpc']:.1f}+-{rad['exponential_fit']['R_q_se_kpc']:.1f} kpc, "
        f"Abel core(q=1) r_q={rad['abel_3d_quenched_core_q1_gamma2']['r_q_kpc']:.1f} kpc (chi2={rad['abel_3d_quenched_core_q1_gamma2']['chi2']:.2f})"
    )
    print(
        f"T4_J24_RHO_SENS: vmax 275->350 shift={j24_sens['log10_rho_shift_vmax_275_to_350_from_median_v']:+.3f} dex (median v), "
        f"DM(logM=8.0,rHI)={j24_sens['dm_restoring_bias_dex_logM8p0_at_rHI']:+.3f} dex"
    )


if __name__ == "__main__":
    main()
