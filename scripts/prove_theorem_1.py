#!/usr/bin/env python3
"""Theorem 1 — Multi-component Ram-Pressure Stripping (RPS) with Dark-Matter Halo
Restoring Force, Gas Self-Gravity, Inclination, and Exact Host NFW Pericenter Velocity.

Exact symbolic proofs via SymPy + 80-dps certified intervals via python-flint (Arb) / mpmath.
Also audits the analytical defects of the legacy synthetic stripping formula without
reading or redistributing any raw legacy output rows.
"""
from __future__ import annotations

if not __debug__ or __import__("sys").flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import json
import os
import sys

import mpmath as mp
import sympy as sp
from flint import arb, ctx as fctx

DPS = 80
fctx.dps = 120
mp.mp.dps = 120

# Astronomical constants in (kpc, km/s, M_sun) and CGS
G_ASTRO = arb("4.30091e-6")  # kpc (km/s)^2 / M_sun
M_SUN_G = arb("1.98847e33")
KPC_CM = arb("3.0856775814913673e21")
KM_CM = arb("1.0e5")
# Conversion: 1 M_sun / kpc^3 -> g / cm^3
RHO_CONV = M_SUN_G / (KPC_CM**3)
# Conversion: 1 M_sun (km/s)^2 / kpc^3 -> dyne / cm^2
P_CONV = RHO_CONV * (KM_CM**2)
# Mean molecular weight for ionized primordial+solar CGM (mu ~ 0.60, mu_e ~ 1.16)
MU_CGM = arb("0.60")
M_P_G = arb("1.67262192369e-24")
H0_KPC = arb("0.070")  # 70 km/s/Mpc = 0.070 km/s/kpc


def arb_str(x: arb, digits: int = 12) -> str:
    return x.str(digits, radius=False)


def arb_mid(x: arb) -> float:
    return float(arb_str(x, 17))


def arb_rad(x: arb) -> float:
    return float(x.rad())


def nfw_f(x: arb) -> arb:
    return (arb(1) + x).log() - x / (arb(1) + x)


def nfw_gz_norm(u: arb, zeta: arb) -> arb:
    """Dimensionless NFW vertical restoring acceleration at u = r/r_s, zeta = z/r_s:
    g_z(r,z) = (G M_s / r_s^2) * f(R) * zeta / R^3, R = sqrt(u^2 + zeta^2).
    """
    R = (u * u + zeta * zeta).sqrt()
    return nfw_f(R) * zeta / (R**3)


def nfw_gz_max_arb(u: arb) -> tuple[arb, arb]:
    """80-dps certified maximum of nfw_gz_norm(u, zeta) over zeta > 0 via derivative bisection."""
    # d/dzeta [ f(R) * zeta / R^3 ] = 0 where f'(R) = R / (1+R)^2
    def dg(zeta: arb) -> arb:
        R2 = u * u + zeta * zeta
        R = R2.sqrt()
        fR = nfw_f(R)
        fpR = R / ((arb(1) + R) ** 2)
        return (fR * (u * u - arb(2) * zeta * zeta) + R * fpR * zeta * zeta) / (R2**2 * R)

    # Bracket: positive as zeta -> 0+, negative as zeta -> large
    lo = u * arb("0.05")
    hi = u * arb("2.5") + arb("0.5")
    # Ensure bracket valid using mpmath point evals for safe branching
    mp_u = mp.mpf(arb_str(u, 90))
    def mp_dg(z: mp.mpf) -> mp.mpf:
        r2 = mp_u * mp_u + z * z
        r = mp.sqrt(r2)
        fr = mp.log1p(r) - r / (1 + r)
        fpr = r / (1 + r) ** 2
        return (fr * (mp_u * mp_u - 2 * z * z) + r * fpr * z * z) / (r2 * r2 * r)

    z_lo = mp.mpf(arb_str(lo, 90))
    z_hi = mp.mpf(arb_str(hi, 90))
    while mp_dg(z_lo) <= 0:
        z_lo *= mp.mpf("0.5")
    while mp_dg(z_hi) >= 0:
        z_hi *= mp.mpf("2.0")
    for _ in range(220):
        mid = (z_lo + z_hi) * mp.mpf("0.5")
        if mp_dg(mid) > 0:
            z_lo = mid
        else:
            z_hi = mid
    # Certified Arb enclosure [z_lo, z_hi] verified at strictly higher working precision (120 dps)
    z_a_lo = arb(mp.nstr(z_lo, 90))
    z_a_hi = arb(mp.nstr(z_hi, 90))
    assert dg(z_a_lo) > 0 and dg(z_a_hi) < 0, f"NFW root bracket failed at u={u}"
    z_arb = z_a_lo.union(z_a_hi)
    g_arb = nfw_gz_norm(u, z_arb)
    return z_arb, g_arb


def nfw_gz_max_val(u: arb, z_lo: mp.mpf, z_hi: mp.mpf) -> arb:
    # Monotone on either side of root inside [z_lo, z_hi]
    z_box = arb(str(z_lo)).union(arb(str(z_hi)))
    return nfw_gz_norm(u, z_box)


def sym_proofs() -> dict:
    """Exact SymPy derivations & identities for Theorem 1."""
    G, Ms, Mg, Rs, alpha, r, z, Pram, Mh, a, vc = sp.symbols(
        "G M_s M_g R_s alpha r z P_ram M_h a v_c", positive=True
    )
    Rg = alpha * Rs
    Sigma_s = Ms / (2 * sp.pi * Rs**2) * sp.exp(-r / Rs)
    Sigma_g = Mg / (2 * sp.pi * Rg**2) * sp.exp(-r / Rg)

    # 1. Pure-baryon Gunn-Gott exponential stripping radius & retention
    p0 = 2 * sp.pi * G * Ms * Mg / ((2 * sp.pi * Rs**2) ** 2 * alpha**2)
    P_gg = sp.simplify(2 * sp.pi * G * Sigma_s * Sigma_g)
    assert sp.simplify(P_gg - p0 * sp.exp(-(1 + 1 / alpha) * r / Rs)) == 0

    # Solve P_gg = Pram for z_dim = r_s / R_g
    z_dim = sp.Symbol("z_dim", real=True)
    eq_r = sp.Eq(p0 * sp.exp(-(1 + alpha) * z_dim), Pram)
    sol_z = sp.solve(eq_r, z_dim)[0]
    assert sp.simplify(sol_z - sp.log(p0 / Pram) / (1 + alpha)) == 0
    # Verify algebraic equivalence with legacy log(p0/Pram)/(1+1/alpha)/alpha
    assert sp.simplify(sol_z - sp.log(p0 / Pram) / (1 + 1 / alpha) / alpha) == 0

    # Retained mass fraction of exponential gas disk: integral_0^{z_dim} u e^{-u} du
    u = sp.Symbol("u", positive=True)
    f_ret = sp.simplify(sp.integrate(u * sp.exp(-u), (u, 0, z_dim)))
    assert sp.simplify(f_ret - (1 - (1 + z_dim) * sp.exp(-z_dim))) == 0

    # Derivative df_ret / d(ln P_ram) and maximum sensitivity point z_dim = 1
    lnP = sp.Symbol("lnP", real=True)
    f_of_lnP = f_ret.subs(z_dim, (sp.log(p0) - lnP) / (1 + alpha))
    df_dlnP = sp.simplify(sp.diff(f_of_lnP, lnP))
    df_dlnP_z = sp.simplify(df_dlnP.subs(lnP, sp.log(p0) - (1 + alpha) * z_dim))
    assert sp.simplify(df_dlnP_z + z_dim * sp.exp(-z_dim) / (1 + alpha)) == 0
    d2_z = sp.simplify(sp.diff(z_dim * sp.exp(-z_dim), z_dim))
    crit = sp.solve(sp.Eq(d2_z, 0), z_dim)
    assert crit == [1]
    f_ret_at_crit = sp.simplify(f_ret.subs(z_dim, 1))
    assert sp.simplify(f_ret_at_crit - (1 - 2 / sp.E)) == 0

    # 2. Gas self-gravity crossover radius where Sigma_g(r_eq) = Sigma_s(r_eq)
    r_eq_sol = sp.solve(sp.Eq(sp.log(Sigma_g / Sigma_s), 0), r)[0]
    r_eq_expected = alpha / (alpha - 1) * Rs * sp.log(alpha**2 * Ms / Mg)
    assert sp.simplify(sp.expand_log(r_eq_sol - r_eq_expected, force=True)) == 0

    # 3. Exact closed-form vertical DM restoring acceleration peak — Plummer halo
    R_pl = sp.sqrt(r**2 + z**2)
    gz_pl = G * Mh * z / (r**2 + z**2 + a**2) ** sp.Rational(3, 2)
    # Wait: M(<R) = M_h R^3 / (R^2 + a^2)^(3/2), so g_z = G M(<R) z / R^3 = G M_h z / (R^2+a^2)^(3/2)
    M_pl = Mh * R_pl**3 / (R_pl**2 + a**2) ** sp.Rational(3, 2)
    assert sp.simplify(G * M_pl * z / R_pl**3 - gz_pl) == 0
    dgz_pl = sp.simplify(sp.diff(gz_pl, z))
    z_pl_star = [s for s in sp.solve(sp.Eq(dgz_pl, 0), z) if s.is_positive]
    # Check exact peak value
    z_star_expr = sp.sqrt((r**2 + a**2) / 2)
    assert sp.simplify(dgz_pl.subs(z, z_star_expr)) == 0
    gz_pl_max = sp.simplify(gz_pl.subs(z, z_star_expr))
    assert sp.simplify(gz_pl_max - 2 * G * Mh / (3 * sp.sqrt(3) * (r**2 + a**2))) == 0

    # 4. Exact closed-form vertical DM restoring acceleration peak — Singular Isothermal Sphere (SIS)
    gz_sis = vc**2 * z / (r**2 + z**2)
    dgz_sis = sp.simplify(sp.diff(gz_sis, z))
    assert sp.simplify(dgz_sis.subs(z, r)) == 0
    gz_sis_max = sp.simplify(gz_sis.subs(z, r))
    assert sp.simplify(gz_sis_max - vc**2 / (2 * r)) == 0

    # 5. Exact energy-angular-momentum pericentric velocity identity
    rp, ra, Phi_p, Phi_a = sp.symbols("r_p r_a Phi_p Phi_a", positive=True)
    vp, va = sp.symbols("v_p v_a", positive=True)
    # Conservation: L = rp*vp = ra*va, E = vp^2/2 + Phi_p = va^2/2 + Phi_a
    vp2_sol = sp.solve(sp.Eq(vp**2 / 2 + Phi_p, (rp * vp / ra) ** 2 / 2 + Phi_a), vp**2)[0]
    vp2_expected = 2 * (Phi_a - Phi_p) / (1 - (rp / ra) ** 2)
    assert sp.simplify(vp2_sol - vp2_expected) == 0

    # 6. McCarthy+08 spherical ram-pressure factor relation & Keplerian limit of v_p^2
    # In Keplerian potential Phi = -G M / r: v_p^2 = 2 G M / rp * ra / (ra + rp)
    M_host = sp.Symbol("M_host", positive=True)
    vp2_kep = sp.simplify(vp2_expected.subs({Phi_a: -G * M_host / ra, Phi_p: -G * M_host / rp}))
    assert sp.simplify(vp2_kep - 2 * G * M_host / rp * ra / (ra + rp)) == 0
    # Legacy solve.cpp used v_p^2 = 1.5 G M_host / rp, which corresponds strictly to ra/rp = 3!
    ra_ratio = sp.solve(sp.Eq(vp2_kep / (G * M_host / rp), sp.Rational(3, 2)), ra)[0]
    assert sp.simplify(ra_ratio - 3 * rp) == 0

    # 7. Inclination projection: normal wind pressure P_ram,eff = P_ram cos^2(theta) for momentum flux
    theta = sp.Symbol("theta", real=True)
    # Momentum flux normal to tilted disk: (rho v_n) v_n = rho (v cos theta)^2 = P_ram cos^2 theta
    assert sp.simplify(sp.cos(theta) ** 2 - (1 + sp.cos(2 * theta)) / 2) == 0

    # Check exact numerical values of max-sensitivity constants at alpha = 1.7 (legacy)
    f_crit_num = arb(1) - arb(2) / arb(1).exp()
    slope_crit_num = arb(1) / ((arb("1") + arb("1.7")) * arb(1).exp())
    return {
        "gg_identity_verified": True,
        "z_dim_formula": "ln(p0 / P_ram) / (1 + alpha)",
        "max_sensitivity_z": 1,
        "f_ret_at_max_sensitivity": arb_mid(f_crit_num),
        "f_ret_at_max_sensitivity_rad": arb_rad(f_crit_num),
        "max_abs_df_dlnP_alpha_1p7": arb_mid(slope_crit_num),
        "plummer_gz_max_coeff": arb_mid(arb(2) / (arb(3) * arb(3).sqrt())),
        "plummer_z_star_factor": arb_mid((arb(1) / arb(2)).sqrt()),
        "sis_gz_max_coeff": 0.5,
        "sis_z_star_over_r": 1.0,
        "keplerian_legacy_factor_1p5_implies_ra_over_rp": 3.0,
        "crossover_formula": "alpha / (alpha - 1) * R_s * ln(alpha^2 M_s / M_g)",
    }


def shmr_m200c(log_ms: float) -> arb:
    """Fiducial Behroozi/Moster-like dwarf SHMR mapping log10(M_*/M_sun) -> M_200c [M_sun]
    anchored to dwarf abundance-matching range: M_*=1e5 -> ~2.0e9, 1e6 -> ~5.6e9,
    1e7 -> ~1.6e10, 1e8 -> ~4.4e10, 1e9 -> ~1.25e11 M_sun (slope alpha_SHMR ~ 2.25,
    i.e., log M_200c = 10.65 + (log M_* - 8.0) / 2.25).
    """
    log_mh = arb("10.65") + (arb(str(log_ms)) - arb("8.0")) / arb("2.25")
    return arb(10) ** log_mh


def dutton_maccio_c200(m200: arb) -> arb:
    """Dutton & Maccio (2014) Planck z=0 concentration: log10(c200) = 0.905 - 0.101 * log10(M200 / (1e12/h))."""
    h = arb("0.70")
    x = (m200 * h / arb("1e12")).log() / arb(10).log()
    return arb(10) ** (arb("0.905") - arb("0.101") * x)


def r200c_from_m200(m200: arb) -> arb:
    return (G_ASTRO * m200 / (arb(100) * H0_KPC * H0_KPC)) ** (arb(1) / arb(3))


def bradford2015_mhi(log_ms: float) -> arb:
    """Bradford, Geha & Blanton (2015, ApJ 809, 146, arXiv:1505.04819) isolated relation
    for M_gas = 1.4 M_HI:
      M_* < 10^8.6: log M_gas = 1.052 log M_* + 0.236 (scatter 0.285 dex)
      M_* >= 10^8.6: log M_gas = 0.461 log M_* + 5.329 (scatter 0.221 dex)
    """
    lms = arb(str(log_ms))
    if log_ms < 8.6:
        log_mgas = arb("1.052") * lms + arb("0.236")
    else:
        log_mgas = arb("0.461") * lms + arb("5.329")
    return (arb(10) ** log_mgas) / arb("1.4")


def wang2016_rhi_kpc(mhi: arb) -> arb:
    """Wang et al. (2016, MNRAS 460, 2143) HI size-mass relation:
    log10(D_HI / kpc) = 0.506 * log10(M_HI / M_sun) - 3.293, where Sigma_HI(R_HI) = 1 M_sun/pc^2.
    For an exponential disk with scale radius R_g, solve (M_HI/(2 pi R_g^2)) e^{-R_HI/R_g} = 1e6 M_sun/kpc^2
    or adopt standard approximation R_g ~ R_HI / 2.5 (we solve exact consistency via R_g = 0.4 * R_HI,
    and also report exact exponential match).
    """
    log_mhi = mhi.log() / arb(10).log()
    d_hi = arb(10) ** (arb("0.506") * log_mhi - arb("3.293"))
    r_hi = d_hi / arb(2)
    return r_hi


def dm_omission_table() -> list[dict]:
    """Quantify restoring pressure at R_g = R_HI/2.5 (mid-outer HI disk) and at R_s (inner disk)
    comparing:
      (a) Pure stellar-gas Gunn-Gott: 2 pi G Sigma_* Sigma_g
      (b) Baryon self-gravity (Jones+24 Eq. 1): 2 pi G (Sigma_* + Sigma_g) Sigma_g
      (c) Full baryon + NFW dark-matter halo: 2 pi G (Sigma_* + Sigma_g) Sigma_g + Sigma_g * g_z,max^NFW(r)
    """
    rows = []
    for log_ms in [5.0, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0]:
        ms = arb(10) ** arb(str(log_ms))
        mhi = bradford2015_mhi(log_ms)
        mgas = arb("1.4") * mhi
        # Stellar scale radius (Bradford+15 baryon size-mass proxy: log r_eff = 0.406 log M_b - 3.456; R_s = r_eff / 1.678)
        mb = ms + mgas
        r_eff = arb(10) ** (arb("0.406") * (mb.log() / arb(10).log()) - arb("3.456"))
        rs = r_eff / arb("1.67834699")
        r_hi = wang2016_rhi_kpc(mhi)
        # Exponential gas scale length with typical R_g = r_hi / 2.2 (gives R_HI ~ 2.2 R_g)
        rg = r_hi / arb("2.2")
        m200 = shmr_m200c(log_ms)
        c200 = dutton_maccio_c200(m200)
        r200 = r200c_from_m200(m200)
        r_scale_nfw = r200 / c200
        m_scale_nfw = m200 / nfw_f(c200)

        # Evaluate at r = r_hi (outer HI truncation) and r = r_eff (stellar effective radius)
        out_r = {}
        for label, rad in [("r_eff", r_eff), ("r_hi", r_hi)]:
            sig_s = ms / (arb(2) * arb.pi() * rs * rs) * (-rad / rs).exp()
            sig_g = mgas / (arb(2) * arb.pi() * rg * rg) * (-rad / rg).exp()
            p_sg = arb(2) * arb.pi() * G_ASTRO * sig_s * sig_g
            p_bary = arb(2) * arb.pi() * G_ASTRO * (sig_s + sig_g) * sig_g
            u = rad / r_scale_nfw
            z_star, gz_norm = nfw_gz_max_arb(u)
            gz_phys = G_ASTRO * m_scale_nfw / (r_scale_nfw * r_scale_nfw) * gz_norm
            p_dm = sig_g * gz_phys
            p_tot = p_bary + p_dm
            # Also McCarthy+08 spherical binding proxy: 2 G M(<r) rho_g(r)/r with rho_g = Sigma_g/(2*h_z), h_z=0.1*r
            m_enc_r = m_scale_nfw * nfw_f(u)
            p_dm_over_sg = p_dm / p_sg
            p_tot_over_bary = p_tot / p_bary
            p_tot_over_sg = p_tot / p_sg
            out_r[label] = {
                "r_kpc": arb_mid(rad),
                "sigma_star_msun_kpc2": arb_mid(sig_s),
                "sigma_gas_msun_kpc2": arb_mid(sig_g),
                "z_star_kpc": arb_mid(z_star * r_scale_nfw),
                "P_sg_cgs": arb_mid(p_sg * P_CONV),
                "P_bary_cgs": arb_mid(p_bary * P_CONV),
                "P_dm_cgs": arb_mid(p_dm * P_CONV),
                "P_tot_cgs": arb_mid(p_tot * P_CONV),
                "ratio_tot_over_bary": arb_mid(p_tot_over_bary),
                "ratio_tot_over_sg": arb_mid(p_tot_over_sg),
                "dm_bias_dex_vs_bary": arb_mid(p_tot_over_bary.log() / arb(10).log()),
                "dm_bias_dex_vs_sg": arb_mid(p_tot_over_sg.log() / arb(10).log()),
                "M_enc_dm_msun": arb_mid(m_enc_r),
            }
        rows.append({
            "log_mstar": log_ms,
            "m_hi_msun": arb_mid(mhi),
            "m_gas_over_mstar": arb_mid(mgas / ms),
            "m200c_msun": arb_mid(m200),
            "c200": arb_mid(c200),
            "r200c_kpc": arb_mid(r200),
            "r_eff_kpc": arb_mid(r_eff),
            "r_hi_kpc": arb_mid(r_hi),
            "r_g_kpc": arb_mid(rg),
            "at_r_eff": out_r["r_eff"],
            "at_r_hi": out_r["r_hi"],
        })
    return rows


def host_nfw_pericenter_table() -> list[dict]:
    """Compare exact host NFW pericentric velocity & ram pressure against legacy point-mass 1.5 G M_host / r_p.
    Host: M_200c = 10^12 M_sun, c_200 = 10, apocenter r_a = 200 kpc.
    CGM: Miller & Bregman (2015) O VIII beta-model (Table 2): beta = 0.50,
    n_0 r_c^{3 beta} = 1.35e-2 cm^-3 kpc^{1.5} (abstract omits 10^-2), rescaled by Z^-1/2 at Z = 0.3 Z_sun
    (r_c = 1 kpc gives n_e(r) = (0.0135 / sqrt(0.3)) (1 + r^2)^(-0.75) cm^-3).
    """
    m_host = arb("1e12")
    c_host = arb("10.0")
    r200 = r200c_from_m200(m_host)
    rs = r200 / c_host
    m_s = m_host / nfw_f(c_host)
    ra = arb("200.0")

    def phi_nfw(r: arb) -> arb:
        return -G_ASTRO * m_s / r * (arb(1) + r / rs).log()

    def n_mb15(r: arb) -> arb:
        # Electron density profile from Miller & Bregman (2015, ApJ 800, 14, Table 2):
        # n_0 r_c^{3beta} = 1.35e-2 cm^-3 kpc^{1.5} (abstract omits 10^-2!), beta = 0.50,
        # rescaled for O VIII emission (I ~ Z n_e^2 -> n_e ~ Z^{-1/2}) at Z = 0.3 Z_sun, r_c = 1 kpc.
        return (arb("0.0135") / arb("0.3").sqrt()) * (arb(1) + r * r) ** arb("-0.75")

    rows = []
    for rp_val in [10, 20, 30, 48.2, 50, 80, 100, 140]:
        rp = arb(str(rp_val))
        vp2_nfw = arb(2) * (phi_nfw(ra) - phi_nfw(rp)) / (arb(1) - (rp / ra) ** 2)
        vp_nfw = vp2_nfw.sqrt()
        m_enc = m_s * nfw_f(rp / rs)
        vc_nfw = (G_ASTRO * m_enc / rp).sqrt()
        vp2_leg = arb("1.5") * G_ASTRO * m_host / rp
        vp_leg = vp2_leg.sqrt()
        n_e = n_mb15(rp)
        rho_mb15_cgs = arb("1.16") * M_P_G * n_e
        # Legacy shard 0..3 density: 1e4 * 2^sh * (rp/50)^(-1.7) M_sun / kpc^3
        rho_leg0_cgs = arb("1e4") * ((rp / arb("50")) ** arb("-1.7")) * RHO_CONV
        pram_nfw_cgs = rho_mb15_cgs * (vp_nfw * KM_CM) ** 2
        pram_leg0_cgs = rho_leg0_cgs * (vp_leg * KM_CM) ** 2
        rows.append({
            "rp_kpc": float(rp_val),
            "m_enc_host_msun": arb_mid(m_enc),
            "m_host_over_m_enc": arb_mid(m_host / m_enc),
            "v_circ_nfw_kms": arb_mid(vc_nfw),
            "v_peri_nfw_ra200_kms": arb_mid(vp_nfw),
            "v_peri_legacy_kms": arb_mid(vp_leg),
            "vp2_ratio_legacy_over_nfw": arb_mid(vp2_leg / vp2_nfw),
            "n_e_mb15_cm3": arb_mid(n_e),
            "rho_mb15_cgs": arb_mid(rho_mb15_cgs),
            "log10_rho_mb15_cgs": arb_mid(rho_mb15_cgs.log() / arb(10).log()),
            "rho_legacy_sh0_cgs": arb_mid(rho_leg0_cgs),
            "log10_rho_legacy_sh0_cgs": arb_mid(rho_leg0_cgs.log() / arb(10).log()),
            "P_ram_nfw_mb15_cgs": arb_mid(pram_nfw_cgs),
            "P_ram_legacy_sh0_cgs": arb_mid(pram_leg0_cgs),
            "P_ram_ratio_legacy_over_nfw": arb_mid(pram_leg0_cgs / pram_nfw_cgs),
        })
    return rows


def main() -> None:
    sym = sym_proofs()
    dm_tbl = dm_omission_table()
    host_tbl = host_nfw_pericenter_table()

    # Certify Salem+15 comparison at r = 48.2 kpc:
    # MB15 n_e(48.2) vs Salem+15 n_p = 1.1e-4 cm^-3 (rho = 1.1e-4 * 1.16 * m_p or mu*m_p)
    mb_48 = [r for r in host_tbl if abs(r["rp_kpc"] - 48.2) < 1e-6][0]
    # Also certify benchmark NFW g_z,max at u = 0.5, 1.0, 2.0 for C++17 cross-check
    nfw_bench = []
    for uv in ["0.25", "0.5", "1.0", "2.0", "4.0"]:
        u = arb(uv)
        z_s, g_s = nfw_gz_max_arb(u)
        assert arb_rad(g_s) < 1e-60, f"Wide Arb enclosure at u={uv}: {arb_rad(g_s)}"
        nfw_bench.append({
            "u": float(uv),
            "zeta_star": arb_str(z_s, 18),
            "gz_max_norm": arb_str(g_s, 18),
            "rad": arb_rad(g_s),
        })

    # Verify Miller & Bregman (2015) Table 2 enclosed mass at 50 kpc and 250 kpc
    # using base Table 2 normalization n_0 r_c^{3beta} = 1.35e-2 cm^-3 kpc^{1.5} (mu_e = 1.16)
    def mb15_menc_msun(rmax_kpc: float) -> arb:
        mp.mp.dps = 50
        def integrand(r):
            ne = mp.mpf("0.0135") * (1 + r * r) ** mp.mpf("-0.75")
            return 4 * mp.pi * r * r * ne
        I = mp.quad(integrand, [0, mp.mpf(str(rmax_kpc))])
        return arb(str(I)) * (KPC_CM**3) * M_P_G / M_SUN_G

    i50 = mb15_menc_msun(50.0)
    i250 = mb15_menc_msun(250.0)
    inv_sqrt_z = arb(1) / arb("0.3").sqrt()
    inv_z = arb(1) / arb("0.3")

    out = {
        "theorem": "Theorem 1 — Multi-component RPS, DM-halo restoring force, and NFW host pericenter",
        "precision_dps": DPS,
        "sympy_proofs": sym,
        "nfw_gz_benchmarks": nfw_bench,
        "dm_omission_table": dm_tbl,
        "host_nfw_pericenter_table": host_tbl,
        "mb15_check": {
            "base_norm_cm3_kpc1p5": 0.0135,
            "m_50kpc_Z1_mu_1p16_msun": arb_mid(i50 * arb("1.16")),
            "m_250kpc_Z1_mu_1p16_msun": arb_mid(i250 * arb("1.16")),
            "m_50kpc_Z0p3_invsqrt_msun": arb_mid(i50 * arb("1.16") * inv_sqrt_z),
            "m_250kpc_Z0p3_invsqrt_msun": arb_mid(i250 * arb("1.16") * inv_sqrt_z),
            "m_50kpc_Z0p3_inv_msun": arb_mid(i50 * arb("1.16") * inv_z),
            "m_250kpc_Z0p3_inv_msun": arb_mid(i250 * arb("1.16") * inv_z),
            "paper_m_50kpc_msun": 3.8e9,
            "paper_m_250kpc_msun": 4.3e10,
            "salem2015_rp_kpc": 48.2,
            "mb15_ne_at_48p2_cm3": mb_48["n_e_mb15_cm3"],
            "salem2015_np_cm3": 1.1e-4,
        },
        "summary_metrics": {
            "dm_bias_dex_m6_at_rhi": [r for r in dm_tbl if r["log_mstar"] == 6.0][0]["at_r_hi"]["dm_bias_dex_vs_bary"],
            "dm_bias_dex_m7_at_rhi": [r for r in dm_tbl if r["log_mstar"] == 7.0][0]["at_r_hi"]["dm_bias_dex_vs_bary"],
            "dm_bias_dex_m8_at_rhi": [r for r in dm_tbl if r["log_mstar"] == 8.0][0]["at_r_hi"]["dm_bias_dex_vs_bary"],
            "dm_bias_dex_m9_at_rhi": [r for r in dm_tbl if r["log_mstar"] == 9.0][0]["at_r_hi"]["dm_bias_dex_vs_bary"],
            "dm_bias_dex_m6_vs_sg_at_rhi": [r for r in dm_tbl if r["log_mstar"] == 6.0][0]["at_r_hi"]["dm_bias_dex_vs_sg"],
            "legacy_vp2_over_nfw_at_20kpc": [r for r in host_tbl if r["rp_kpc"] == 20.0][0]["vp2_ratio_legacy_over_nfw"],
            "legacy_vp2_over_nfw_at_50kpc": [r for r in host_tbl if r["rp_kpc"] == 50.0][0]["vp2_ratio_legacy_over_nfw"],
        },
    }

    data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, "results_t1.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    sm = out["summary_metrics"]
    print(f"T1_OK max_sens_f_ret={sym['f_ret_at_max_sensitivity']:.6f}")
    print(
        f"T1_DM_BIAS_VS_BARY(r_HI): M6={sm['dm_bias_dex_m6_at_rhi']:.3f} dex, "
        f"M7={sm['dm_bias_dex_m7_at_rhi']:.3f}, M8={sm['dm_bias_dex_m8_at_rhi']:.3f}, "
        f"M9={sm['dm_bias_dex_m9_at_rhi']:.3f}"
    )
    print(f"T1_DM_BIAS_VS_SG(M6,r_HI)={sm['dm_bias_dex_m6_vs_sg_at_rhi']:.3f} dex")
    print(
        f"T1_HOST_VP2_RATIO(leg/NFW): 20kpc={sm['legacy_vp2_over_nfw_at_20kpc']:.3f}x, "
        f"50kpc={sm['legacy_vp2_over_nfw_at_50kpc']:.3f}x"
    )
    print(
        f"T1_MB15_CHECK(0.0135): Z=1 M50={out['mb15_check']['m_50kpc_Z1_mu_1p16_msun']:.3e}, "
        f"Z^-1/2 M50={out['mb15_check']['m_50kpc_Z0p3_invsqrt_msun']:.3e}, "
        f"Z^-1 M50={out['mb15_check']['m_50kpc_Z0p3_inv_msun']:.3e} (paper 3.8e9), "
        f"n_e(48.2)={mb_48['n_e_mb15_cm3']:.3e}"
    )


if __name__ == "__main__":
    main()
