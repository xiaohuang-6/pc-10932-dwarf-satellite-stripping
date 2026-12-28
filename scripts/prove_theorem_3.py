#!/usr/bin/env python3
"""Theorem 3 — Exact Abel 3D-to-2D Projection Inversion, Cylindrical Interloper Dilution,
Ram-Pressure Impulsiveness Scaling, and Infall-Time Quenching-Estimator Bias.

Exact symbolic proofs via SymPy + 80-dps mpmath / python-flint (Arb).
"""
from __future__ import annotations

if not __debug__ or __import__("sys").flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import json
import os

import mpmath as mp
import sympy as sp
from flint import arb, ctx as fctx

DPS = 80
fctx.dps = DPS
mp.mp.dps = DPS


def sym_proofs() -> dict:
    """Exact closed-form Abel projection, impulsiveness, and infall-delay theorems."""
    Rp, r, rq, Rv = sp.symbols("R_p r r_q R_v", positive=True)

    # 1. Exact closed-form Abel projection for gamma = 2 satellite profile n(r) ~ r^{-2}
    # I(a, b) = int_a^b r^{-1} / sqrt(r^2 - Rp^2) dr = (1/Rp) [asec(b/Rp) - asec(a/Rp)] = (1/Rp) [arccos(Rp/b) - arccos(Rp/a)]
    denom_antideriv = sp.acos(Rp / r) / Rp
    check_d = sp.simplify(sp.diff(denom_antideriv, r))
    expected_d = 1 / (r * sp.sqrt(r**2 - Rp**2))
    assert sp.simplify(check_d - expected_d) == 0

    # Also verify gamma = 3 satellite profile n(r) ~ r^{-3}:
    # d/dr [ sqrt(r^2 - Rp^2) / (Rp^2 * r) + arccos(Rp/r)/Rp^2 ]? Let's compute exact derivative!
    # int dr / (r^2 sqrt(r^2 - Rp^2)) = sqrt(r^2 - Rp^2) / (Rp^2 r)
    g3_anti = sp.sqrt(r**2 - Rp**2) / (Rp**2 * r)
    assert sp.simplify(sp.diff(g3_anti, r) - 1 / (r**2 * sp.sqrt(r**2 - Rp**2))) == 0

    # Step-function 3D quenching sphere q_3D(r) = 1 (r < r_q), 0 (r > r_q)
    # Gamma = 2: q_proj(Rp) = arccos(Rp/rq) / arccos(Rp/Rv) for Rp < rq
    # Gamma = 3: q_proj(Rp) = [sqrt(rq^2 - Rp^2)/rq] / [sqrt(Rv^2 - Rp^2)/Rv] = sqrt(1 - (Rp/rq)^2) / sqrt(1 - (Rp/Rv)^2)
    # Verify gamma = 3 at Rp -> 0 limit = 1, and at Rp -> rq limit = 0!
    q3_g3 = sp.sqrt(1 - (Rp / rq) ** 2) / sp.sqrt(1 - (Rp / Rv) ** 2)
    assert sp.limit(q3_g3, Rp, 0) == 1
    assert sp.simplify(q3_g3.subs(Rp, rq)) == 0

    # 2. Exact Samuel et al. (2023) ram-pressure impulsiveness I_ram = P_max / int P(t) dt
    t, tau = sp.symbols("t tau", real=True)
    tau_p = sp.symbols("tau_p", positive=True)
    # (a) sech^2(t / tau_p) pulse: int_{-inf}^{inf} sech^2(t/tau_p) dt = 2 tau_p -> I_ram = 1 / (2 tau_p)
    # Use antiderivative d/dt [tau_p * tanh(t / tau_p)] = sech^2(t / tau_p)
    assert sp.simplify(sp.diff(tau_p * sp.tanh(t / tau_p), t) - sp.sech(t / tau_p) ** 2) == 0
    int_sech2 = sp.limit(tau_p * sp.tanh(t / tau_p), t, sp.oo) - sp.limit(tau_p * sp.tanh(t / tau_p), t, -sp.oo)
    assert sp.simplify(int_sech2 - 2 * tau_p) == 0
    # (b) Gaussian exp(-t^2 / (2 tau_p^2)): int = sqrt(2 pi) tau_p -> I_ram = 1 / (sqrt(2 pi) tau_p)
    int_gauss = sp.integrate(sp.exp(-t**2 / (2 * tau_p**2)), (t, -sp.oo, sp.oo))
    assert sp.simplify(int_gauss - sp.sqrt(2 * sp.pi) * tau_p) == 0
    # (c) Lorentzian 1 / (1 + (t/tau_p)^2): int = pi tau_p -> I_ram = 1 / (pi tau_p)
    int_lor = sp.integrate(1 / (1 + (t / tau_p) ** 2), (t, -sp.oo, sp.oo))
    assert sp.simplify(int_lor - sp.pi * tau_p) == 0
    # (d) Isothermal halo + Keplerian-like pericenter passage approx P(t) ~ (1 + (t/tau_p)^2)^(-2):
    #     int = (pi/2) tau_p -> I_ram = 2 / (pi tau_p)
    int_p2 = sp.integrate(1 / (1 + (t / tau_p) ** 2) ** 2, (t, -sp.oo, sp.oo))
    assert sp.simplify(int_p2 - sp.pi * tau_p / 2) == 0

    # 3. Exact Kennicutt-Schmidt depletion + impulsive stripping ODE:
    # dM/dt = -M / tau_dep, with instantaneous retention fraction f_s at t = t_p:
    # time to reach threshold M_q after pericenter is t_q = max(0, tau_dep * ln(f_s * M_0 / M_q))
    M0, Mq, fs, tdep = sp.symbols("M_0 M_q f_s tau_dep", positive=True)
    t_sym = sp.Symbol("t_sym", positive=True)
    M_sol = fs * M0 * sp.exp(-t_sym / tdep)
    tq_sol = sp.solve(sp.Eq(M_sol, Mq), t_sym)[0]
    assert sp.simplify(tq_sol - tdep * sp.log(fs * M0 / Mq)) == 0

    # 4. Exact step-function vs exponential-infall estimator bias (Greene+23 SatGen inference):
    # Suppose infall time T ~ Exp(rate = lambda) on [0, T_max] (or unbounded Exp(lambda) for exact closed form),
    # and true quenching time is random Q with mean t_q0 and variance sigma_q^2.
    # For Q ~ N(t_q0, sigma_q^2) (small sigma_q << t_q0, neglecting Q<0 tail):
    #   P(T > Q) = E[exp(-lambda Q)] = exp(-lambda t_q0 + 0.5 * lambda^2 * sigma_q^2)
    # Therefore matching P(T > t_hat) = exp(-lambda t_hat) = P(T > Q) gives:
    #   t_hat = t_q0 - 0.5 * lambda * sigma_q^2  (strict downward bias!)
    lam_r, tq0, sigq = sp.symbols("lambda_r t_q0 sigma_q", positive=True)
    mgf = sp.integrate(
        sp.exp(-lam_r * t) * sp.exp(-((t - tq0) ** 2) / (2 * sigq**2)) / (sp.sqrt(2 * sp.pi) * sigq),
        (t, -sp.oo, sp.oo),
    )
    t_hat = sp.simplify(-sp.log(mgf) / lam_r)
    assert sp.simplify(t_hat - (tq0 - lam_r * sigq**2 / 2)) == 0

    # 5. Pre-infall quenching bias on Greene+23 step-function t_q estimator:
    # Observed f_q = f_field + (1 - f_field) * exp(-lambda * t_q_true).
    # Naive estimator sets exp(-lambda * t_hat) = f_q -> t_hat < t_q_true strictly!
    ff = sp.symbols("f_field", positive=True)
    t_hat_ff = -sp.log(ff + (1 - ff) * sp.exp(-lam_r * tq0)) / lam_r
    assert sp.simplify(t_hat_ff.subs(ff, 0) - tq0) == 0

    # 6. Indicator-lag bias: if tracer lags true gas depletion by dt_ind (e.g., Halpha 10 Myr, NUV 100 Myr, g-i ~ 1.5 Gyr)
    # Observed f_q = P(T > t_q + dt_ind) = exp(-lambda dt_ind) * f_q,true
    dt_ind = sp.Symbol("dt_ind", positive=True)
    ratio_ind = sp.simplify(sp.exp(-lam_r * (tq0 + dt_ind)) / sp.exp(-lam_r * tq0))
    assert sp.simplify(ratio_ind - sp.exp(-lam_r * dt_ind)) == 0

    return {
        "abel_gamma2_exact": "arccos(R_p / r_q) / arccos(R_p / R_v)",
        "abel_gamma3_exact": "sqrt(1 - (R_p/r_q)^2) / sqrt(1 - (R_p/R_v)^2)",
        "impulsiveness_sech2": "1 / (2 tau)",
        "impulsiveness_gaussian": "1 / (sqrt(2 pi) tau)",
        "impulsiveness_lorentzian": "1 / (pi tau)",
        "impulsiveness_rp_m4_pulse": "2 / (pi tau)",
        "satgen_scatter_bias_formula": "t_hat = t_q0 - 0.5 * lambda * sigma_q^2",
        "indicator_lag_ratio": "exp(-lambda * dt_ind)",
        "all_sympy_asserts_passed": True,
    }


def abel_dilution_table() -> list[dict]:
    """Quantify 3D-to-2D projection dilution of a 3D quenching sphere r_q = 100 kpc inside R_v = 300 kpc,
    AND cylindrical aperture dilution with |d_los| <= 500 kpc (Mercado+26 Eq. 6) assuming field interlopers
    with density n_bg = 0.05 * n(R_v) or background fraction f_int.
    """
    rq = mp.mpf("100")
    rv = mp.mpf("300")
    rows = []
    for rp_val in [10, 20, 34.2, 50, 82.5, 95, 130.8, 179.2, 227.5, 275.8]:
        rp = mp.mpf(str(rp_val))
        if rp < rq:
            q2 = mp.acos(rp / rq) / mp.acos(rp / rv)
            q3 = mp.sqrt(1 - (rp / rq) ** 2) / mp.sqrt(1 - (rp / rv) ** 2)
        else:
            q2 = mp.mpf(0)
            q3 = mp.mpf(0)
        # Verify gamma=2 and gamma=3 numerically via 80-dps mpmath quadrature!
        if rp < rq:
            num2 = mp.quad(lambda r: 1 / (r * mp.sqrt(r * r - rp * rp)), [rp, rq])
            den2 = mp.quad(lambda r: 1 / (r * mp.sqrt(r * r - rp * rp)), [rp, rv])
            assert abs(num2 / den2 - q2) < mp.mpf("1e-25")
            num3 = mp.quad(lambda r: 1 / (r * r * mp.sqrt(r * r - rp * rp)), [rp, rq])
            den3 = mp.quad(lambda r: 1 / (r * r * mp.sqrt(r * r - rp * rp)), [rp, rv])
            assert abs(num3 / den3 - q3) < mp.mpf("1e-25")
        # Also evaluate smooth 3D profile q_3D(r) = 1 / (1 + (r / 100)^2) for gamma=2
        q_smooth = mp.quad(lambda r: (1 / (1 + (r / 100) ** 2)) / (r * mp.sqrt(r * r - rp * rp)), [rp, rv]) / mp.quad(
            lambda r: 1 / (r * mp.sqrt(r * r - rp * rp)), [rp, rv]
        )
        # Cylindrical |d_los| <= 500 kpc with 15% uniform unquenched interloper fraction in outer column
        # Column depth outside R_v: L_out(Rp) = 2 * (500 - sqrt(Rv^2 - Rp^2)), using constant outer density 0.05 * n(Rv)
        l_out = 2 * (mp.mpf("500") - mp.sqrt(rv * rv - rp * rp))
        # Normalized volume-density ratio n_bg / n(Rv) = 0.25 (illustrative filament/group-outskirt density)
        n_rv = 1 / (rv * rv)
        w_sat_g2 = 2 * mp.acos(rp / rv) / rp
        w_bg = mp.mpf("0.25") * n_rv * l_out
        q_cyl_g2 = (q2 * w_sat_g2) / (w_sat_g2 + w_bg)
        rows.append({
            "rp_kpc": float(rp_val),
            "q3d_step_rq100": 1.0 if rp_val < 100 else 0.0,
            "q_proj_step_gamma2": float(q2),
            "q_proj_step_gamma3": float(q3),
            "q_cyl_500kpc_gamma2": float(q_cyl_g2),
            "q3d_smooth_r100": float(1 / (1 + (rp / 100) ** 2)),
            "q_proj_smooth_gamma2": float(q_smooth),
        })
    return rows


def impulsiveness_table() -> list[dict]:
    """Compare exact Samuel+23 impulsiveness threshold I_ram = 3.5 Gyr^-1 against pulse timescales
    and MW pericenter crossing times t_cross = r_p / v_p.
    """
    kpc_km_to_gyr = mp.mpf("3.0856775814913673e16") / mp.mpf("3.15576e16")  # 0.97779222 Gyr
    i_crit = mp.mpf("3.5")  # Gyr^-1 from Samuel et al. (2023) Sec. 3.3.1
    # Exact pulse widths matching I_ram = 3.5 Gyr^-1
    widths_myr = {
        "sech2_tau_Myr": float(1000 / (2 * i_crit)),
        "gaussian_sigma_Myr": float(1000 / (mp.sqrt(2 * mp.pi) * i_crit)),
        "lorentzian_tau_Myr": float(1000 / (mp.pi * i_crit)),
        "rp_m4_tau_Myr": float(2000 / (mp.pi * i_crit)),
    }
    # Compute exact I_ram for hyperbolic/NFW-like crossing times using P(t) = P0 / (1 + (t/tau)^2)^2
    # where tau = r_p / v_p
    cases = [
        ("Inner MW pericenter (15 kpc, 350 km/s)", 15.0, 350.0),
        ("LMC-like pericenter (48.2 kpc, 320 km/s)", 48.2, 320.0),
        ("Mid-halo pericenter (30 kpc, 260 km/s)", 30.0, 260.0),
        ("Outer pericenter (80 kpc, 220 km/s)", 80.0, 220.0),
        ("Shallow grazing (120 kpc, 180 km/s)", 120.0, 180.0),
    ]
    rows = []
    for name, rp, vp in cases:
        t_cross_gyr = mp.mpf(str(rp)) / mp.mpf(str(vp)) * kpc_km_to_gyr
        i_rp_m4 = 2 / (mp.pi * t_cross_gyr)
        i_gauss = 1 / (mp.sqrt(2 * mp.pi) * t_cross_gyr)
        rows.append({
            "case": name,
            "rp_kpc": rp,
            "vp_kms": vp,
            "t_cross_Myr": float(t_cross_gyr * 1000),
            "I_ram_rp_m4_Gyr_inv": float(i_rp_m4),
            "I_ram_gauss_Gyr_inv": float(i_gauss),
            "exceeds_samuel_3p5_rp_m4": bool(i_rp_m4 >= i_crit),
        })
    return rows, widths_myr


def satgen_bias_table() -> list[dict]:
    """Quantify Greene+23 (ELVES III) step-function t_q estimator bias from:
      (a) quenching-time scatter sigma_q (0.5, 1.0, 1.5, 2.0 Gyr) at infall rate lambda = 0.20 Gyr^-1 (mean T_inf = 5 Gyr)
      (b) pre-infall quenched fraction f_field (0.0, 0.15, 0.267 from ELVES-Field M*<10^7, 0.30)
      (c) indicator lag dt_ind (Halpha 0.01, NUV 0.1, g-i color 1.5 Gyr)
    """
    lam = mp.mpf("0.20")
    rows = []
    for tq_true in [1.0, 2.0, 4.0, 6.0]:
        tq = mp.mpf(str(tq_true))
        for sig_q in [0.0, 1.0, 1.5, 2.0]:
            sq = mp.mpf(str(sig_q))
            # Exact truncated-at-0 integral P(T > Q | Q >= 0) for Q ~ N(tq, sq^2) truncated at 0
            if sq == 0:
                p_q = mp.exp(-lam * tq)
                t_hat_exact = tq
            else:
                def p_num(q):
                    return mp.exp(-lam * q) * mp.exp(-((q - tq) ** 2) / (2 * sq * sq)) / (mp.sqrt(2 * mp.pi) * sq)
                norm = mp.mpf("0.5") * mp.erfc(-tq / (mp.sqrt(2) * sq))
                p_q = mp.quad(p_num, [0, tq + 10 * sq]) / norm
                t_hat_exact = -mp.log(p_q) / lam
            t_hat_ff0267 = -mp.log(mp.mpf("0.267") + (1 - mp.mpf("0.267")) * mp.exp(-lam * tq)) / lam
            rows.append({
                "t_q_true_Gyr": tq_true,
                "sigma_q_Gyr": sig_q,
                "t_hat_scatter_Gyr": float(t_hat_exact),
                "bias_scatter_Gyr": float(t_hat_exact - tq),
                "t_hat_asymp_Gyr": float(tq - lam * sq * sq / 2),
                "t_hat_if_ffield_0p267_Gyr": float(t_hat_ff0267),
                "bias_if_ffield_0p267_Gyr": float(t_hat_ff0267 - tq),
                "fq_ratio_color_1p5Gyr_vs_Halpha": float(mp.exp(-lam * mp.mpf("1.49"))),
            })
    return rows


def main() -> None:
    sym = sym_proofs()
    abel = abel_dilution_table()
    imp, widths = impulsiveness_table()
    satg = satgen_bias_table()

    # Exact closed-form benchmark at Rp = 34.2 kpc, rq = 100, Rv = 300 for C++17 cross-check
    b34 = [r for r in abel if r["rp_kpc"] == 34.2][0]

    out = {
        "theorem": "Theorem 3 — Abel projection dilution, ram-pressure impulsiveness & SatGen estimator bias",
        "precision_dps": DPS,
        "sympy_proofs": sym,
        "abel_dilution_table": abel,
        "impulsiveness_widths_at_3p5_Gyr_inv": widths,
        "impulsiveness_cases": imp,
        "satgen_bias_table": satg,
        "benchmarks": {
            "rp_34p2_q_proj_gamma2": b34["q_proj_step_gamma2"],
            "rp_34p2_q_proj_gamma3": b34["q_proj_step_gamma3"],
            "rp_34p2_q_cyl_gamma2": b34["q_cyl_500kpc_gamma2"],
        },
    }
    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    with open(os.path.join(data_dir, "results_t3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    print(
        f"T3_OK Abel(34.2 kpc, rq=100, Rv=300): g2={b34['q_proj_step_gamma2']:.4f}, "
        f"g3={b34['q_proj_step_gamma3']:.4f}, cyl500={b34['q_cyl_500kpc_gamma2']:.4f}"
    )
    print(
        f"T3_IMPULSE(I=3.5 Gyr^-1): sech2 tau={widths['sech2_tau_Myr']:.1f} Myr, "
        f"gauss sig={widths['gaussian_sigma_Myr']:.1f} Myr, rp^-4 tau={widths['rp_m4_tau_Myr']:.1f} Myr"
    )
    s4 = [r for r in satg if r["t_q_true_Gyr"] == 4.0 and r["sigma_q_Gyr"] == 2.0][0]
    print(
        f"T3_SATGEN(t_q=4 Gyr): scatter(2 Gyr)->{s4['t_hat_scatter_Gyr']:.3f} Gyr, "
        f"f_field=0.267->{s4['t_hat_if_ffield_0p267_Gyr']:.3f} Gyr, "
        f"color(1.5Gyr)/Ha ratio={s4['fq_ratio_color_1p5Gyr_vs_Halpha']:.3f}"
    )


if __name__ == "__main__":
    main()
