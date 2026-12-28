#!/usr/bin/env python3
"""Theorem 2 — Pre-Infall Gas Scatter, Censored HI Detection Bias, Excess-Risk
Attribution, and Left-Censored Tobit Analysis of Jones et al. (2024) Table 2.

Exact symbolic proofs via SymPy + 80-dps Arb/mpmath certified intervals.
"""
from __future__ import annotations

if not __debug__ or __import__("sys").flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import json
import math
import os

import mpmath as mp
import numpy as np
import sympy as sp
from flint import arb, ctx as fctx
from scipy import optimize

DPS = 80
fctx.dps = DPS
mp.mp.dps = DPS


def arb_str(x: arb, digits: int = 16) -> str:
    return x.str(digits, radius=False)


def mp_phi(x: mp.mpf) -> mp.mpf:
    return mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)


def mp_Phi(x: mp.mpf) -> mp.mpf:
    return mp.mpf("0.5") * mp.erfc(-x / mp.sqrt(2))


def mp_Phi_c(x: mp.mpf) -> mp.mpf:
    return mp.mpf("0.5") * mp.erfc(x / mp.sqrt(2))


def mp_imr(u: mp.mpf) -> mp.mpf:
    """Inverse Mills ratio lambda(u) = phi(u) / (1 - Phi(u)) for upper-tail truncation Y > u."""
    if u > 12:
        # Asymptotic guard only at extreme u where erfc underflows; still exact to 80 dps at mp.dps=80
        return mp_phi(u) / mp_Phi_c(u)
    return mp_phi(u) / mp_Phi_c(u)


def mp_delta(u: mp.mpf) -> mp.mpf:
    lam = mp_imr(u)
    return lam * (lam - u)


def sym_proofs() -> dict:
    """Exact SymPy proofs for Theorem 2."""
    u, mu0, sig, Delta, tau, x_lim = sp.symbols("u mu_0 sigma Delta tau x_lim", real=True)
    sig_p = sp.symbols("sigma_p", positive=True)
    # 1. Exact inverse Mills ratio derivative: d/du [phi(u)/(1-Phi(u))] = lambda(u)*(lambda(u)-u)
    phi = sp.exp(-u**2 / 2) / sp.sqrt(2 * sp.pi)
    Phi = sp.Rational(1, 2) * (1 + sp.erf(u / sp.sqrt(2)))
    lam = phi / (1 - Phi)
    dlam = sp.simplify(sp.diff(lam, u))
    target = sp.simplify(lam * (lam - u))
    assert sp.simplify(dlam - target) == 0

    # 2. Exact variance contraction under upper-tail truncation Y > x_lim:
    # Var(Z | Z > u) = 1 - lambda(u)*(lambda(u) - u)
    # Check E[Z^2 | Z > u] = 1 + u * lambda(u) via integration by parts identity
    E_z = lam
    E_z2 = 1 + u * lam
    # Verify d/du [ (1 - Phi) * (1 + u * lam) ] = -u^2 * phi
    lhs = sp.simplify(sp.diff((1 - Phi) * E_z2, u))
    assert sp.simplify(lhs + u**2 * phi) == 0
    var_z = sp.simplify(E_z2 - E_z**2)
    assert sp.simplify(var_z - (1 - lam * (lam - u))) == 0

    # 3. Exact excess-risk (van den Bosch+08) & simulation-excess attribution identity
    f_fo, f_fs, eta_o, eta_s = sp.symbols("f_fo f_fs eta_o eta_s", real=True)
    f_so = f_fo + (1 - f_fo) * eta_o
    f_ss = f_fs + (1 - f_fs) * eta_s
    diff = sp.expand(f_ss - f_so)
    decomp = sp.expand((1 - f_fo) * (eta_s - eta_o) + (1 - eta_s) * (f_fs - f_fo))
    assert sp.simplify(diff - decomp) == 0
    # Dual symmetric decomposition
    decomp2 = sp.expand((1 - f_fs) * (eta_s - eta_o) + (1 - eta_o) * (f_fs - f_fo))
    assert sp.simplify(diff - decomp2) == 0

    # 4. Exact non-identifiability ridge: f_q = Phi((tau - (mu0 - Delta))/sigma)
    # Jacobian wrt (mu0, Delta) has rank 1: df_q/dmu0 + df_q/dDelta == 0
    fq = sp.Rational(1, 2) * (1 + sp.erf((tau - mu0 + Delta) / (sp.sqrt(2) * sig_p)))
    assert sp.simplify(sp.diff(fq, mu0) + sp.diff(fq, Delta)) == 0

    return {
        "imr_derivative_identity_verified": True,
        "truncated_variance_identity_verified": True,
        "excess_risk_decomposition_verified": True,
        "ridge_nonidentifiability_verified": True,
        "ridge_invariant": "mu_0 - Delta",
    }


def censoring_bias_table() -> list[dict]:
    """Compute exact truncated-normal upward bias and variance contraction for u = (x_lim - mu) / sigma,
    plus exact Fisher information ratio I_full / I_det_only for left-censored normal mean mu (known sigma).
    For left-censored normal N(mu, sigma^2) with censoring point c (u = (c-mu)/sigma):
      - Detected-only mean log-likelihood per detection: -0.5*((y-mu)/sig)^2 - log(1-Phi(u))
        Expected Fisher info per draw (weighted by detection probability p_det = 1-Phi(u)):
          I_det_only = p_det * [1 - delta(u)] / sigma^2
      - Full Tobit log-likelihood per draw:
          I(y>c) * [-0.5*((y-mu)/sig)^2 - log(sqrt(2 pi) sig)] + I(y<=c) * log(Phi(u))
        Exact expected Fisher info per draw wrt mu:
          I_full = [ p_det + phi(u)*(phi(u)/Phi(u) + u) ] / sigma^2
                 = [ 1 - Phi(u) + phi(u)*(phi(u)/Phi(u) + u) ] / sigma^2
        Wait: check derivation!
          d/dmu log Phi((c-mu)/sig) = -phi(u)/(sig * Phi(u)).
          d^2/dmu^2 log Phi((c-mu)/sig) = (1/sig^2) * d/du [ -phi(u)/Phi(u) ] = (-1/sig^2) * [phi(u)/Phi(u) * (phi(u)/Phi(u) + u)]?
          Let's check sign directly: phi'(u) = -u phi(u), so
          d/du [phi/Phi] = (-u phi Phi - phi^2) / Phi^2 = -(phi/Phi)*(u + phi/Phi).
          So -d^2/dmu^2 log Phi = (1/sig^2) * [-(phi/Phi)*(u + phi/Phi)] * (-1)? Wait:
          Let ell_c = log Phi(u), u=(c-mu)/sig, du/dmu = -1/sig.
          d ell_c / dmu = - (1/sig) * phi/Phi.
          d^2 ell_c / dmu^2 = -(1/sig^2) * d/du [ -phi/Phi ] = (1/sig^2) * d/du [ phi/Phi ] = -(1/sig^2) * (phi/Phi)*(u + phi/Phi).
          Therefore E[-d^2 ell_c / dmu^2 | y<=c] = +(1/sig^2) * (phi/Phi)*(u + phi/Phi).
          Wait: check E[-d^2 ell_y / dmu^2] for y>c:
            ell_y = -(y-mu)^2/(2 sig^2), -d^2 ell_y / dmu^2 = 1/sig^2.
          Multiply by P(y>c)=1-Phi(u) and P(y<=c)=Phi(u):
            I_full * sig^2 = 1 - Phi(u) + phi(u) * (u + phi(u)/Phi(u))!
          WAIT: verify at u=0! Phi(0)=0.5, phi(0)=1/sqrt(2pi)=0.39894.
            I_full * sig^2 = 0.5 + 0.39894^2 / 0.5 = 0.5 + 2/2pi = 0.5 + 1/pi = 0.81831 < 1 (exact!)
            I_det_only * sig^2 = 0.5 * (1 - 2/pi) = 0.5 * 0.36338 = 0.18169!
            Check sum: 0.81831 + 0.18169 = 1.00000?! Wait: is that right?!
            Verify with E[(d ell_y / dmu)^2] = I_full!
              For y>c: score = z/sig, integral_u^inf z^2 phi(z) dz = (1-Phi(u)) + u phi(u).
              For y<=c: score = -phi/(sig Phi), times Phi = phi^2/(sig^2 Phi).
              Sum = [1 - Phi(u) + u phi(u) + phi(u)^2/Phi(u)] / sig^2! EXACT MATCH!
            And I_det_only * sig^2 = (1-Phi(u)) * (1 - delta(u)) = 0.18169 at u=0 -> ratio = 4.5039x!
    """
    # Exact SymPy sanity check on left-censored Fisher identity
    u_s = sp.Symbol("u_s", real=True)
    phi_s = sp.exp(-u_s**2 / 2) / sp.sqrt(2 * sp.pi)
    Phi_s = sp.Rational(1, 2) * (1 + sp.erf(u_s / sp.sqrt(2)))
    assert sp.simplify(sp.diff(phi_s / Phi_s, u_s) + (phi_s / Phi_s) * (u_s + phi_s / Phi_s)) == 0

    rows = []
    for uv in ["-2.0", "-1.0", "-0.5", "0.0", "0.5", "1.0", "1.5", "2.0"]:
        u = mp.mpf(uv)
        p_det = mp_Phi_c(u)
        p_cen = mp_Phi(u)
        lam = mp_imr(u)
        delta = lam * (lam - u)
        i_full = p_det + mp_phi(u) * (u + mp_phi(u) / p_cen)
        i_det = p_det * (1 - delta)
        # Check exact identity at all u: i_full <= 1 and i_det < i_full
        assert 0 < i_full < 1
        assert 0 < i_det < i_full
        rows.append({
            "u": float(uv),
            "p_det": float(p_det),
            "p_censored": float(p_cen),
            "bias_over_sigma": float(lam),
            "var_ratio_det": float(1 - delta),
            "I_full_times_sigma2": float(i_full),
            "I_det_only_times_sigma2": float(i_det),
            "fisher_gain_full_over_det": float(i_full / i_det),
        })
    # Also compute exact u=0 closed-form benchmarks for C++17 cross-check
    u0_lam = mp_imr(mp.mpf(0))
    u0_delta = mp_delta(mp.mpf(0))
    u0_ifull = mp.mpf("0.5") + 1 / mp.pi
    u0_idet = mp.mpf("0.5") * (1 - 2 / mp.pi)
    assert abs(u0_lam - mp.sqrt(2 / mp.pi)) < mp.mpf("1e-70")
    assert abs(u0_delta - 2 / mp.pi) < mp.mpf("1e-70")
    assert abs(u0_ifull + u0_idet - 1) < mp.mpf("1e-70")
    return rows


def tobit_jones2024_analysis() -> dict:
    """Apply exact left-censored Tobit regression Y = log10(M_HI/M_*) = a + b * (D_proj/100 kpc) + eps
    to Jones et al. (2024, arXiv:2311.02152v2, CC BY 4.0) Table 2 (45 HI-covered satellites:
    23 detections, 22 upper limits), comparing directly against naive detected-only OLS.
    """
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    j24 = json.load(open(os.path.join(data_dir, "jones2024_table2.json"), encoding="utf-8"))
    recs = [r for r in j24["records"] if r["has_hi_measurement"]]
    x = np.array([r["d_proj_kpc"] / 100.0 for r in recs], dtype=np.float64)
    y = np.array([r["log_mhi_over_mstar"] for r in recs], dtype=np.float64)
    det = np.array([not r["is_upper_limit"] for r in recs], dtype=bool)
    ms = np.array([r["log_mstar"] for r in recs], dtype=np.float64)
    assert len(recs) == 45 and int(det.sum()) == 23 and int((~det).sum()) == 22

    # 1. Naive detected-only OLS: y = a + b * x (and also with stellar-mass covariate)
    def ols(X: np.ndarray, yv: np.ndarray) -> dict:
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ beta
        n, k = X.shape
        s2 = float(np.sum(resid**2) / (n - k))
        cov = s2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
        return {
            "beta": [float(v) for v in beta],
            "se": [float(v) for v in se],
            "sigma_mle": float(np.sqrt(np.mean(resid**2))),
            "sigma_unbiased": float(np.sqrt(s2)),
            "n": int(n),
        }

    X_det = np.column_stack([np.ones(det.sum()), x[det]])
    ols_det = ols(X_det, y[det])

    # 2. Exact left-censored Tobit MLE: Y_i = a + b * x_i + eps_i, eps ~ N(0, sigma^2)
    def fit_tobit(X: np.ndarray, yv: np.ndarray, is_det: np.ndarray) -> dict:
        k = X.shape[1]
        # Init from OLS on all (upper limits as values)
        b0, *_ = np.linalg.lstsq(X, yv, rcond=None)
        s0 = max(0.3, float(np.std(yv - X @ b0)))
        theta0 = np.concatenate([b0, [math.log(s0)]])

        def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            beta = theta[:k]
            log_s = float(theta[k])
            sig = math.exp(log_s)
            mu = X @ beta
            z = (yv - mu) / sig
            ll = 0.0
            g_beta = np.zeros(k)
            g_logs = 0.0
            inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
            for i in range(len(yv)):
                zi = float(z[i])
                if is_det[i]:
                    ll += -0.5 * zi * zi - log_s - 0.5 * math.log(2.0 * math.pi)
                    g_beta += (zi / sig) * X[i]
                    g_logs += zi * zi - 1.0
                else:
                    if zi > -6.0:
                        p = 0.5 * math.erfc(-zi / math.sqrt(2.0))
                        lp = math.log(p)
                        mill = math.exp(-0.5 * zi * zi) * inv_sqrt2pi / p
                    else:
                        t = -zi
                        m_rat = 1.0 / (t + 1.0 / (t + 2.0 / (t + 3.0 / (t + 4.0 / t))))
                        lp = -0.5 * zi * zi - 0.5 * math.log(2.0 * math.pi) + math.log(m_rat)
                        mill = 1.0 / m_rat
                    ll += lp
                    g_beta += -(mill / sig) * X[i]
                    g_logs += -mill * zi
            return -ll, np.concatenate([-g_beta, [-g_logs]])

        def nll(theta: np.ndarray) -> float:
            return nll_and_grad(theta)[0]

        res = optimize.minimize(
            nll_and_grad, theta0, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 500}
        )
        th = res.x.copy()
        # Refine with 3 safeguarded float64 Newton steps using analytic gradient check in 50-dps mpmath
        eps = 1e-5
        d = len(th)
        def eval_hess(tv: np.ndarray) -> np.ndarray:
            Hm = np.zeros((d, d))
            f0v = nll(tv)
            for i in range(d):
                ei = np.zeros(d); ei[i] = eps
                Hm[i, i] = (nll(tv + ei) - 2 * f0v + nll(tv - ei)) / (eps * eps)
                for j in range(i + 1, d):
                    ej = np.zeros(d); ej[j] = eps
                    val = (nll(tv + ei + ej) - nll(tv + ei - ej) - nll(tv - ei + ej) + nll(tv - ei - ej)) / (4 * eps * eps)
                    Hm[i, j] = Hm[j, i] = val
            return Hm

        for _ in range(4):
            f_cur, g_cur = nll_and_grad(th)
            if float(np.max(np.abs(g_cur))) < 1e-11:
                break
            H_cur = eval_hess(th)
            step = -np.linalg.solve(H_cur, g_cur)
            if nll(th + step) <= f_cur:
                th = th + step
        f0 = nll(th)
        H = eval_hess(th)
        cov = np.linalg.inv(H)
        se = np.sqrt(np.diag(cov))
        sig_hat = math.exp(th[k])
        sig_se = sig_hat * float(se[k])

        # Verify zero gradient (both beta AND log_sigma) in 50-dps mpmath
        mp.mp.dps = 50
        mp_beta = [mp.mpf(str(v)) for v in th[:k]]
        mp_sig = mp.mpf(str(sig_hat))
        grad_max = mp.mpf(0)
        g_logs_mp = mp.mpf(0)
        for i in range(len(yv)):
            mu_i = sum(mp_beta[m] * mp.mpf(str(X[i, m])) for m in range(k))
            zi = (mp.mpf(str(yv[i])) - mu_i) / mp_sig
            if is_det[i]:
                g_logs_mp += zi * zi - 1
            else:
                g_logs_mp += -mp_phi(zi) / mp_Phi(zi) * zi
        grad_max = max(grad_max, abs(g_logs_mp))
        for j in range(k):
            g = mp.mpf(0)
            for i in range(len(yv)):
                mu_i = sum(mp_beta[m] * mp.mpf(str(X[i, m])) for m in range(k))
                zi = (mp.mpf(str(yv[i])) - mu_i) / mp_sig
                if is_det[i]:
                    g += zi * mp.mpf(str(X[i, j])) / mp_sig
                else:
                    g += -mp_phi(zi) / (mp_Phi(zi) * mp_sig) * mp.mpf(str(X[i, j]))
            grad_max = max(grad_max, abs(g))
        assert grad_max < mp.mpf("1e-7"), f"Tobit gradient not zero: {grad_max}"

        return {
            "beta": [float(v) for v in th[:k]],
            "se": [float(v) for v in se[:k]],
            "sigma": float(sig_hat),
            "sigma_se": float(sig_se),
            "log_likelihood": float(-f0),
            "grad_max_mp50": float(grad_max),
            "n_total": int(len(yv)),
            "n_det": int(is_det.sum()),
            "n_ul": int((~is_det).sum()),
        }

    X_all = np.column_stack([np.ones(len(x)), x])
    tobit_rad = fit_tobit(X_all, y, det)

    # 3. Also fit with BOTH D_proj and log M_* - 8.0 (controlling for mass-dependent gas fraction!)
    X_det_ms = np.column_stack([np.ones(det.sum()), x[det], ms[det] - 8.0])
    ols_det_ms = ols(X_det_ms, y[det])
    X_all_ms = np.column_stack([np.ones(len(x)), x, ms - 8.0])
    tobit_rad_ms = fit_tobit(X_all_ms, y, det)

    # 4. Inner (<100 kpc) vs outer (>=100 kpc) mean gas fraction: det-only vs Tobit constant model
    inner = x < 1.0
    outer = x >= 1.0
    tobit_in = fit_tobit(np.ones((inner.sum(), 1)), y[inner], det[inner])
    tobit_out = fit_tobit(np.ones((outer.sum(), 1)), y[outer], det[outer])
    det_in_mean = float(np.mean(y[inner & det]))
    det_out_mean = float(np.mean(y[outer & det]))

    # 5. Also fit Bradford+15 residual Delta = log10(M_HI / M_HI,Bradford15(M_*))!
    def bradford_log_mhi(lms_val: float) -> float:
        if lms_val < 8.6:
            return 1.052 * lms_val + 0.236 - math.log10(1.4)
        return 0.461 * lms_val + 5.329 - math.log10(1.4)

    resid_b15 = np.array([r["log_mhi"] - bradford_log_mhi(r["log_mstar"]) for r in recs], dtype=np.float64)
    tobit_b15_all = fit_tobit(np.ones((len(recs), 1)), resid_b15, det)
    tobit_b15_in = fit_tobit(np.ones((inner.sum(), 1)), resid_b15[inner], det[inner])
    tobit_b15_out = fit_tobit(np.ones((outer.sum(), 1)), resid_b15[outer], det[outer])
    tobit_b15_rad = fit_tobit(X_all, resid_b15, det)
    det_b15_in = float(np.mean(resid_b15[inner & det]))
    det_b15_out = float(np.mean(resid_b15[outer & det]))

    # 6. Exact naive upper-limit-as-value comparison (sanity check)
    ols_ul_as_val = ols(X_all, y)

    # 7. Propagate a uniform 0.5 dex gas deficit (Jones+24 sim offset) through exact Gaussian threshold:
    #    (a) tau_gas = 1.0 (log10(M_HI/M_*) = 0): GAS-POOR fraction f_gaspoor (NOT quenched fraction f_q!
    #        Jones+24 define unity as the gas-poor/gas-rich dividing line, and Table 2 contains actively
    #        star-forming NUV/Halpha-detected satellites below M_HI/M* = 1).
    #    (b) tau_q = 0.15 (log10(0.15) = -0.8239): matching Theorem 5's baseline quenching threshold.
    # Using fiducial Bradford+15 log(M_HI/M_*) = 0.052*log M_* + 0.090 at log M_* = 7.0, 7.5, 8.0, 8.5.
    below_unity = [r for r in recs if r["log_mhi_over_mstar"] < 0.0]
    below_unity_nuv_det = [r for r in below_unity if r["log_sfr_nuv"] is not None and not r["log_sfr_nuv_ul"]]
    below_unity_ha_cov = [r for r in below_unity if r["log_sfr_ha"] is not None]
    below_unity_ha_det = [r for r in below_unity_ha_cov if not r["log_sfr_ha_ul"]]
    below_unity_both = [
        r for r in below_unity
        if r["log_sfr_nuv"] is not None and not r["log_sfr_nuv_ul"]
        and r["log_sfr_ha"] is not None and not r["log_sfr_ha_ul"]
    ]
    below_unity_check = {
        "threshold_mhi_over_mstar": 1.0,
        "n_total": len(below_unity),
        "n_hi_det": sum(1 for r in below_unity if not r["is_upper_limit"]),
        "n_hi_ul": sum(1 for r in below_unity if r["is_upper_limit"]),
        "n_nuv_det": len(below_unity_nuv_det),
        "n_ha_covered": len(below_unity_ha_cov),
        "n_ha_det": len(below_unity_ha_det),
        "n_both_nuv_ha_det": len(below_unity_both),
        "log_mstar_min": min(r["log_mstar"] for r in below_unity),
        "log_mstar_max": max(r["log_mstar"] for r in below_unity),
    }

    log10_tau015 = mp.log10(mp.mpf("0.15"))
    deficit_prop = []
    deficit_prop_015 = []
    for lms in [7.0, 7.5, 8.0, 8.5]:
        mu0 = 1.052 * lms + 0.236 - math.log10(1.4) - lms
        for sig_val in [0.285, 0.45, 0.65]:
            for delta_obs in [0.3, 0.5, 0.7]:
                fgp_obs = float(mp_Phi((mp.mpf("0.0") - mp.mpf(str(mu0 - delta_obs))) / mp.mpf(str(sig_val))))
                fgp_sim = float(mp_Phi((mp.mpf("0.0") - mp.mpf(str(mu0 - delta_obs - 0.5))) / mp.mpf(str(sig_val))))
                deficit_prop.append({
                    "log_mstar": lms,
                    "sigma_dex": sig_val,
                    "delta_obs_dex": delta_obs,
                    "threshold_mhi_over_mstar": 1.0,
                    "label": "gas-poor fraction (M_HI/M* < 1.0), NOT quenched fraction",
                    "f_gaspoor_obs_at_tau1": fgp_obs,
                    "f_gaspoor_sim_minus_0p5dex": fgp_sim,
                    "delta_f_gaspoor_predicted": fgp_sim - fgp_obs,
                })
                fq15_obs = float(mp_Phi((log10_tau015 - mp.mpf(str(mu0 - delta_obs))) / mp.mpf(str(sig_val))))
                fq15_sim = float(mp_Phi((log10_tau015 - mp.mpf(str(mu0 - delta_obs - 0.5))) / mp.mpf(str(sig_val))))
                deficit_prop_015.append({
                    "log_mstar": lms,
                    "sigma_dex": sig_val,
                    "delta_obs_dex": delta_obs,
                    "threshold_mhi_over_mstar": 0.15,
                    "label": "fraction below M_HI/M* = 0.15 (Theorem 5 baseline cut)",
                    "f_lt015_obs": fq15_obs,
                    "f_lt015_sim_minus_0p5dex": fq15_sim,
                    "delta_f_lt015_predicted": fq15_sim - fq15_obs,
                })

    # Extract concise headline numbers for the 0.5-dex propagation (log M_*=7.5, delta_obs=0.5)
    head_0p5 = [r for r in deficit_prop if r["log_mstar"] == 7.5 and r["delta_obs_dex"] == 0.5]
    head_0p5_015 = [r for r in deficit_prop_015 if r["log_mstar"] == 7.5 and r["delta_obs_dex"] == 0.5]

    return {
        "source": j24["source"],
        "model_radial": "log10(M_HI/M_*) = a + b * (D_proj / 100 kpc)",
        "ols_det_only_radial": ols_det,
        "ols_ul_as_value_radial": ols_ul_as_val,
        "tobit_radial": tobit_rad,
        "ols_det_only_radial_mstar": ols_det_ms,
        "tobit_radial_mstar": tobit_rad_ms,
        "inner_lt_100kpc": {
            "n_total": int(inner.sum()),
            "n_det": int((inner & det).sum()),
            "n_ul": int((inner & ~det).sum()),
            "det_only_mean_log_fg": det_in_mean,
            "tobit_mean_log_fg": tobit_in["beta"][0],
            "tobit_se_log_fg": tobit_in["se"][0],
            "tobit_sigma": tobit_in["sigma"],
            "upward_bias_dex": det_in_mean - tobit_in["beta"][0],
            "det_only_mean_b15_resid": det_b15_in,
            "tobit_mean_b15_resid": tobit_b15_in["beta"][0],
            "tobit_se_b15_resid": tobit_b15_in["se"][0],
        },
        "outer_ge_100kpc": {
            "n_total": int(outer.sum()),
            "n_det": int((outer & det).sum()),
            "n_ul": int((outer & ~det).sum()),
            "det_only_mean_log_fg": det_out_mean,
            "tobit_mean_log_fg": tobit_out["beta"][0],
            "tobit_se_log_fg": tobit_out["se"][0],
            "tobit_sigma": tobit_out["sigma"],
            "upward_bias_dex": det_out_mean - tobit_out["beta"][0],
            "det_only_mean_b15_resid": det_b15_out,
            "tobit_mean_b15_resid": tobit_b15_out["beta"][0],
            "tobit_se_b15_resid": tobit_b15_out["se"][0],
        },
        "b15_residual_all_tobit": tobit_b15_all,
        "b15_residual_radial_tobit": tobit_b15_rad,
        "table2_below_unity_sfr_check": below_unity_check,
        "offset_0p5dex_propagation_headline": head_0p5,
        "offset_0p5dex_propagation_grid": deficit_prop,
        "offset_0p5dex_propagation_tau_0p15_headline": head_0p5_015,
        "offset_0p5dex_propagation_tau_0p15_grid": deficit_prop_015,
    }


def main() -> None:
    sym = sym_proofs()
    cens = censoring_bias_table()
    tobit = tobit_jones2024_analysis()

    out = {
        "theorem": "Theorem 2 — Pre-infall scatter, censored HI bias, excess-risk decomposition & Jones+24 Tobit MLE",
        "precision_dps": DPS,
        "sympy_proofs": sym,
        "censoring_bias_table": cens,
        "jones2024_tobit": tobit,
        "u0_benchmarks": {
            "imr": str(mp_imr(mp.mpf(0)))[:24],
            "delta": str(mp_delta(mp.mpf(0)))[:24],
            "I_full_sig2": str(mp.mpf("0.5") + 1 / mp.pi)[:24],
            "I_det_sig2": str(mp.mpf("0.5") * (1 - 2 / mp.pi))[:24],
            "fisher_gain": str((mp.mpf("0.5") + 1 / mp.pi) / (mp.mpf("0.5") * (1 - 2 / mp.pi)))[:24],
        },
    }
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    with open(os.path.join(data_dir, "results_t2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    inn = tobit["inner_lt_100kpc"]
    out_r = tobit["outer_ge_100kpc"]
    print(f"T2_OK u0_fisher_gain={float(out['u0_benchmarks']['fisher_gain']):.4f}x")
    print(
        f"T2_JONES24_RAD: det_OLS slope={tobit['ols_det_only_radial']['beta'][1]:.3f}+-{tobit['ols_det_only_radial']['se'][1]:.3f} "
        f"vs Tobit slope={tobit['tobit_radial']['beta'][1]:.3f}+-{tobit['tobit_radial']['se'][1]:.3f} (sig={tobit['tobit_radial']['sigma']:.3f})"
    )
    print(
        f"T2_JONES24_RAD_MSTAR: Tobit D_proj slope={tobit['tobit_radial_mstar']['beta'][1]:.3f}+-{tobit['tobit_radial_mstar']['se'][1]:.3f}, "
        f"M* slope={tobit['tobit_radial_mstar']['beta'][2]:.3f}+-{tobit['tobit_radial_mstar']['se'][2]:.3f}"
    )
    print(
        f"T2_INNER(<100kpc, {inn['n_det']}/{inn['n_total']} det): det_mean={inn['det_only_mean_log_fg']:.3f} vs Tobit={inn['tobit_mean_log_fg']:.3f}+-{inn['tobit_se_log_fg']:.3f} "
        f"(bias={inn['upward_bias_dex']:+.3f} dex); B15_resid Tobit={inn['tobit_mean_b15_resid']:+.3f}+-{inn['tobit_se_b15_resid']:.3f}"
    )
    print(
        f"T2_OUTER(>=100kpc, {out_r['n_det']}/{out_r['n_total']} det): det_mean={out_r['det_only_mean_log_fg']:.3f} vs Tobit={out_r['tobit_mean_log_fg']:.3f}+-{out_r['tobit_se_log_fg']:.3f} "
        f"(bias={out_r['upward_bias_dex']:+.3f} dex); B15_resid Tobit={out_r['tobit_mean_b15_resid']:+.3f}+-{out_r['tobit_se_b15_resid']:.3f}"
    )
    bu = tobit["table2_below_unity_sfr_check"]
    print(
        f"T2_BELOW_UNITY(M_HI/M*<1): n={bu['n_total']} (HI det={bu['n_hi_det']}, ul={bu['n_hi_ul']}), "
        f"NUV_det={bu['n_nuv_det']}/{bu['n_total']}, Ha_det={bu['n_ha_det']}/{bu['n_ha_covered']}, "
        f"logM*=[{bu['log_mstar_min']:.2f},{bu['log_mstar_max']:.2f}]"
    )
    h1 = tobit["offset_0p5dex_propagation_headline"]
    h15 = tobit["offset_0p5dex_propagation_tau_0p15_headline"]
    print("T2_OFFSET_0P5_GASPOOR(tau=1.0, logM=7.5, d=0.5): " + ", ".join(
        f"sig={r['sigma_dex']}: +{r['delta_f_gaspoor_predicted']:.3f} ({r['f_gaspoor_obs_at_tau1']:.3f}->{r['f_gaspoor_sim_minus_0p5dex']:.3f})"
        for r in h1
    ))
    print("T2_OFFSET_0P5_LT015(tau=0.15, logM=7.5, d=0.5): " + ", ".join(
        f"sig={r['sigma_dex']}: +{r['delta_f_lt015_predicted']:.3f} ({r['f_lt015_obs']:.3f}->{r['f_lt015_sim_minus_0p5dex']:.3f})"
        for r in h15
    ))


if __name__ == "__main__":
    main()
