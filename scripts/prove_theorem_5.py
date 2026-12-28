#!/usr/bin/env python3
"""Theorem 5 — Microscopic Symplectic NFW-Orbit + Multi-Component Stripping +
Mock-Survey Forward Model (Python Reference + Cross-Check vs Zero-Dep ISO C++17).

Completely replaces the broken legacy synthetic model with:
  - MW-mass NFW host (M_200c = 10^12 M_sun, c_200 = 10)
  - Miller & Bregman (2015) hot CGM beta-profile (n_e = (0.0135 / sqrt(0.3)) (1+r^2)^{-0.75} cm^-3)
  - SHMR-coupled satellites (M_200c(M_*), Dutton-Maccio c_200, Bradford+15 M_HI with scatter)
  - Symplectic Velocity-Verlet orbit integration (verified |dE/E| < 1e-6, |dL/L| < 1e-11)
  - C++17 toy ensemble combining instantaneous peak ram-pressure stripping (with vs without DM halo
    restoring force), independent exponential depletion exp(-t_since / 2.5 Gyr) with t_since ~ U(0.3, 4.0) Gyr,
    baseline M_HI/M* < 0.15 quenching criterion, paired ablations (no RPS, no depletion, M_HI/M* < 1.0),
    and an ALFALFA-like (0.3 Jy km/s at 32 Mpc) mock detection cut.
"""
from __future__ import annotations

if not __debug__ or __import__("sys").flags.optimize != 0:
    raise SystemExit("ERROR: python3 -O / PYTHONOPTIMIZE is refused.")

import json
import math
import os
import subprocess
import sys

G_ASTRO = 4.30091e-6  # kpc (km/s)^2 / M_sun
KPC_PER_KM_S_GYR = 1.0227121650537077  # 1 km/s = 1.022712 kpc / Gyr
M_SUN_G = 1.98847e33
KPC_CM = 3.0856775814913673e21
KM_CM = 1.0e5
RHO_CONV = M_SUN_G / (KPC_CM**3)
M_P_G = 1.67262192369e-24
H0_KPC = 0.070


def nfw_f(x: float) -> float:
    return math.log1p(x) - x / (1.0 + x)


def host_params(m200: float = 1.0e12, c200: float = 10.0) -> tuple[float, float, float]:
    r200 = (G_ASTRO * m200 / (100.0 * H0_KPC * H0_KPC)) ** (1.0 / 3.0)
    rs = r200 / c200
    ms = m200 / nfw_f(c200)
    return r200, rs, ms


def integrate_nfw_orbit(rp: float, ra: float, t_gyr: float, nsteps: int = 4000) -> dict:
    """Symplectic Velocity-Verlet integration in host NFW potential starting at apocenter (ra, 0)."""
    r200, rs, ms = host_params()

    def phi(r: float) -> float:
        return -G_ASTRO * ms / r * math.log1p(r / rs)

    def acc(x: float, y: float) -> tuple[float, float]:
        r = math.hypot(x, y)
        m_enc = ms * nfw_f(r / rs)
        fac = -G_ASTRO * m_enc / (r * r * r)
        # Convert (km/s)^2 / kpc -> kpc / Gyr^2: multiply by KPC_PER_KM_S_GYR^2
        s = KPC_PER_KM_S_GYR * KPC_PER_KM_S_GYR
        return fac * x * s, fac * y * s

    def rho_mb15_cgs(r: float) -> float:
        ne = (0.0135 / math.sqrt(0.3)) * (1.0 + r * r) ** (-0.75)
        return 1.16 * M_P_G * ne

    vp2 = 2.0 * (phi(ra) - phi(rp)) / (1.0 - (rp / ra) ** 2)
    va = (rp / ra) * math.sqrt(vp2)

    x, y = ra, 0.0
    vx, vy = 0.0, va * KPC_PER_KM_S_GYR
    dt = t_gyr / nsteps

    e0 = 0.5 * (vx * vx + vy * vy) / (KPC_PER_KM_S_GYR**2) + phi(ra)
    l0 = (x * vy - y * vx) / KPC_PER_KM_S_GYR
    max_de = 0.0
    max_dl = 0.0
    r_min = ra
    r_max = ra
    p_max = 0.0
    p_int = 0.0

    ax, ay = acc(x, y)
    for _ in range(nsteps):
        vx_h = vx + 0.5 * dt * ax
        vy_h = vy + 0.5 * dt * ay
        x += dt * vx_h
        y += dt * vy_h
        ax, ay = acc(x, y)
        vx = vx_h + 0.5 * dt * ax
        vy = vy_h + 0.5 * dt * ay

        r = math.hypot(x, y)
        v_kms = math.hypot(vx, vy) / KPC_PER_KM_S_GYR
        e = 0.5 * v_kms * v_kms + phi(r)
        l = (x * vy - y * vx) / KPC_PER_KM_S_GYR
        max_de = max(max_de, abs((e - e0) / e0))
        max_dl = max(max_dl, abs((l - l0) / l0))
        r_min = min(r_min, r)
        r_max = max(r_max, r)
        p_ram = rho_mb15_cgs(r) * (v_kms * KM_CM) ** 2
        p_max = max(p_max, p_ram)
        p_int += p_ram * dt

    i_ram = p_max / p_int if p_int > 0 else 0.0
    return {
        "rp_input_kpc": rp,
        "ra_input_kpc": ra,
        "r_min_kpc": r_min,
        "r_max_kpc": r_max,
        "vp_analytic_kms": math.sqrt(vp2),
        "max_rel_energy_err": max_de,
        "max_rel_angmom_err": max_dl,
        "P_ram_max_cgs": p_max,
        "P_ram_int_cgs_Gyr": p_int,
        "I_ram_Gyr_inv": i_ram,
    }


def run_cpp_crosscheck() -> dict:
    """Compile (with -std=c++17 -O2 -Wall -Wextra -Werror) and run scripts/crosscheck.cpp."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = os.path.join(repo, "scripts", "crosscheck.cpp")
    data_j24 = os.path.join(repo, "data", "jones2024_table2.json")
    bin_path = os.path.join(repo, "data", ".crosscheck_bin")
    out_json = os.path.join(repo, "data", "crosscheck_results.json")

    compile_cmd = [
        "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        src, "-o", bin_path,
    ]
    c_res = subprocess.run(compile_cmd, capture_output=True, text=True, check=False)
    if c_res.returncode != 0:
        raise RuntimeError(f"C++17 compile failed:\n{c_res.stderr}")
    assert c_res.stderr == "", f"Unexpected C++17 warnings: {c_res.stderr}"

    try:
        r_res = subprocess.run([bin_path, data_j24, out_json], capture_output=True, text=True, check=False)
        if r_res.returncode != 0:
            raise RuntimeError(f"C++17 runtime failed:\n{r_res.stderr}")
    finally:
        if os.path.exists(bin_path):
            os.remove(bin_path)

    return json.load(open(out_json, encoding="utf-8"))


def main() -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    t1 = json.load(open(os.path.join(repo, "data", "results_t1.json"), encoding="utf-8"))
    t2 = json.load(open(os.path.join(repo, "data", "results_t2.json"), encoding="utf-8"))
    t3 = json.load(open(os.path.join(repo, "data", "results_t3.json"), encoding="utf-8"))

    # Python Velocity-Verlet reference orbits (1 full orbital period / 3 Gyr, nsteps=20000 for <5e-7 energy bound)
    orbits = [
        integrate_nfw_orbit(20.0, 200.0, 3.0, 20000),
        integrate_nfw_orbit(48.2, 200.0, 3.0, 20000),
        integrate_nfw_orbit(80.0, 200.0, 4.0, 20000),
        integrate_nfw_orbit(120.0, 250.0, 6.0, 20000),
    ]
    for o in orbits:
        assert o["max_rel_energy_err"] < 1e-6, f"Energy drift too large: {o}"
        assert o["max_rel_angmom_err"] < 1e-11, f"Angmom drift too large: {o}"

    # Run independent zero-dep ISO C++17 cross-check
    cpp = run_cpp_crosscheck()

    # Quantitative Python vs C++17 cross-check assertions
    max_nfw_diff = 0.0
    for py_b, cp_b in zip(t1["nfw_gz_benchmarks"], cpp["nfw_gz_benchmarks"]):
        assert abs(py_b["u"] - cp_b["u"]) < 1e-12
        diff = abs(float(py_b["gz_max_norm"]) - cp_b["gz_max_norm"])
        max_nfw_diff = max(max_nfw_diff, diff)
    assert max_nfw_diff < 1e-11, f"NFW gz_max mismatch: {max_nfw_diff}"

    u0_py = t2["u0_benchmarks"]
    u0_cp = cpp["u0_censoring_benchmarks"]
    u0_diff = max(
        abs(float(u0_py["imr"]) - u0_cp["imr"]),
        abs(float(u0_py["delta"]) - u0_cp["delta"]),
        abs(float(u0_py["I_full_sig2"]) - u0_cp["I_full_sig2"]),
        abs(float(u0_py["I_det_sig2"]) - u0_cp["I_det_sig2"]),
        abs(float(u0_py["fisher_gain"]) - u0_cp["fisher_gain"]),
    )
    assert u0_diff < 1e-12, f"Theorem 2 u=0 mismatch: {u0_diff}"

    # Tobit slope & intercept cross-check against Jones+24 Table 2
    py_tob = t2["jones2024_tobit"]["tobit_radial"]
    cp_tob = cpp["jones2024_tobit_radial"]
    tobit_diff = max(
        abs(py_tob["beta"][0] - cp_tob["intercept"]),
        abs(py_tob["beta"][1] - cp_tob["slope_per_100kpc"]),
        abs(py_tob["sigma"] - cp_tob["sigma"]),
    )
    assert tobit_diff < 1e-6, f"Tobit MLE mismatch: {tobit_diff}"

    # Abel projection quadrature cross-check
    abel_diff = max(
        abs(t3["benchmarks"]["rp_34p2_q_proj_gamma2"] - cpp["abel_rp34p2"]["q_proj_gamma2"]),
        abs(t3["benchmarks"]["rp_34p2_q_proj_gamma3"] - cpp["abel_rp34p2"]["q_proj_gamma3"]),
    )
    assert abel_diff < 1e-11, f"Abel projection mismatch: {abel_diff}"

    # Velocity-Verlet orbit cross-check
    orb_diff = 0.0
    for py_o, cp_o in zip(orbits, cpp["reference_orbits"]):
        orb_diff = max(
            orb_diff,
            abs(py_o["r_min_kpc"] - cp_o["r_min_kpc"]) / py_o["r_min_kpc"],
            abs(py_o["P_ram_max_cgs"] - cp_o["P_ram_max_cgs"]) / py_o["P_ram_max_cgs"],
            abs(py_o["I_ram_Gyr_inv"] - cp_o["I_ram_Gyr_inv"]) / py_o["I_ram_Gyr_inv"],
        )
    assert orb_diff < 1e-8, f"Orbit cross-check mismatch: {orb_diff}"

    out = {
        "theorem": "Theorem 5 — Microscopic NFW-orbit forward model & zero-dep ISO C++17 cross-check",
        "python_reference_orbits": orbits,
        "crosscheck_diffs": {
            "max_nfw_gz_abs_diff": max_nfw_diff,
            "max_u0_censoring_abs_diff": u0_diff,
            "max_jones24_tobit_abs_diff": tobit_diff,
            "max_abel_projection_abs_diff": abel_diff,
            "max_orbit_rel_diff": orb_diff,
        },
        "cpp_ensemble_summary": cpp["forward_model_ensemble"],
        "cpp_compiler_flags": "-std=c++17 -O2 -Wall -Wextra -Werror",
    }
    with open(os.path.join(repo, "data", "results_t5.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, sort_keys=True)
        f.write("\n")

    ens = cpp["forward_model_ensemble"]
    print(
        f"T5_OK diffs: NFW={max_nfw_diff:.2e}, u0={u0_diff:.2e}, Tobit={tobit_diff:.2e}, "
        f"Abel={abel_diff:.2e}, Orbit={orb_diff:.2e}"
    )
    for k, v in ens["modes"].items():
        print(
            f"  ENSEMBLE[{k}]: n={v['n_sat']}, f_q_true={v['f_q_true']:.4f}, "
            f"f_q_inner100={v['f_q_inner_100kpc']:.4f}, f_q_outer={v['f_q_outer_ge100kpc']:.4f}, "
            f"mean_log_fg_all={v['mean_log_fg_all']:+.3f}, mean_log_fg_det_ALFALFA={v['mean_log_fg_alfalfa_det']:+.3f} "
            f"(det_frac={v['alfalfa_det_frac']:.3f})"
        )
    abl = ens["sensitivity_ablations"]
    for label in ("no_rps_depletion_only", "no_depletion_rps_only", "threshold_mhi_over_mstar_lt_1"):
        for k, v in abl[label].items():
            print(
                f"  ABLATION[{label}/{k}]: f_q_true={v['f_q_true']:.4f}, "
                f"mean_log_fg_all={v['mean_log_fg_all']:+.3f}, det_frac={v['alfalfa_det_frac']:.3f}"
            )
    sr = abl["summary_ratios"]
    print(
        f"  ABLATION_RATIOS: lt0.15(sc={sr['baseline_lt_0p15_scatter_0p5_over_0p3']:.3f}x, "
        f"cgm={sr['baseline_lt_0p15_cgm_plus_0p5_over_0p3']:.3f}x); "
        f"lt1.0(sc={sr['thresh_lt_1p0_scatter_0p5_over_0p3']:.3f}x, "
        f"cgm={sr['thresh_lt_1p0_cgm_plus_0p5_over_0p3']:.3f}x)"
    )


if __name__ == "__main__":
    main()
