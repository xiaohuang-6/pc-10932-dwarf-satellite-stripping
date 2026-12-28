// Zero-dependency ISO C++17 independent cross-check for PC-10932.
// Compiles cleanly with: g++ -std=c++17 -O2 -Wall -Wextra -Werror crosscheck.cpp -o crosscheck
//
// Independently verifies:
//   1. NFW vertical restoring acceleration peaks g_z,max(u) (Theorem 1)
//   2. Left-censored normal u=0 inverse Mills ratio, delta, Fisher info gain (Theorem 2)
//   3. Left-censored Tobit MLE on data/jones2024_table2.json (23 detections, 22 upper limits)
//   4. Abel 3D-to-2D projection integral via singularity-removing r = Rp cosh(t) quadrature (Theorem 3)
//   5. Symplectic Velocity-Verlet NFW orbits + impulsive ram-pressure metrics (Theorem 5)
//   6. Deterministic 4096-satellite toy forward-model ensemble (seed 109320261228ULL):
//        - SHMR + Dutton-Maccio NFW DM halo + Bradford+15 pre-infall M_HI (scatter sigma_0)
//        - Bradford+15 r_eff & Wang+16 R_HI; log-uniform r_p in [15,160] kpc, r_a in [r_p+40,300] kpc
//        - MB15 beta=0.50 CGM (scaled by 10^{cgm_boost_dex}) and inclination max(0.2, cos^2 theta)
//        - 80-point radial Gunn-Gott stripping -> M_HI,post = M_HI,0 * f_ret
//        - Independent post-pericenter depletion: M_HI,final = M_HI,post * exp(-t_since / 2.5 Gyr),
//          t_since ~ U(0.3, 4.0) Gyr; floor max(M_HI,final, 1e-4 M_*) for mean log10(M_HI/M_*)
//        - Baseline quenching criterion: M_HI,final / M_* < 0.15; ALFALFA limit 0.3 Jy km/s at 32 Mpc
//      Baseline modes (baryons_only_no_scatter, dm_no_scatter, dm_scatter_0p3, dm_scatter_0p5,
//      dm_scatter_0p3_cgm_plus_0p5dex) plus paired-satellite sensitivity ablations:
//        - no_rps_depletion_only (RPS switched off, keeping exp(-t_since / 2.5 Gyr))
//        - no_depletion_rps_only (depletion switched off, pure single-pericenter RPS)
//        - threshold_mhi_over_mstar_lt_1 (alternative quenching threshold M_HI,final / M_* < 1.0)

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kG = 4.30091e-6;            // kpc (km/s)^2 / M_sun
constexpr double kKpcPerKmSGyr = 1.0227121650537077;
constexpr double kMSunG = 1.98847e33;
constexpr double kKpcCm = 3.0856775814913673e21;
constexpr double kKmCm = 1.0e5;
constexpr double kRhoConv = kMSunG / (kKpcCm * kKpcCm * kKpcCm);
constexpr double kPConv = kRhoConv * kKmCm * kKmCm;
constexpr double kMpG = 1.67262192369e-24;
constexpr double kH0Kpc = 0.070;

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double normal() {
        double u1 = uniform();
        if (u1 < 1e-15) u1 = 1e-15;
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

double nfw_f(double x) {
    return std::log1p(x) - x / (1.0 + x);
}

double nfw_gz_norm(double u, double zeta) {
    double r = std::hypot(u, zeta);
    return nfw_f(r) * zeta / (r * r * r);
}

double nfw_gz_max_norm(double u) {
    auto dg = [u](double zeta) {
        double r2 = u * u + zeta * zeta;
        double r = std::sqrt(r2);
        double fr = nfw_f(r);
        double fpr = r / ((1.0 + r) * (1.0 + r));
        return (fr * (u * u - 2.0 * zeta * zeta) + r * fpr * zeta * zeta) / (r2 * r2 * r);
    };
    double lo = 0.05 * u;
    double hi = 2.5 * u + 0.5;
    while (dg(lo) <= 0.0) lo *= 0.5;
    while (dg(hi) >= 0.0) hi *= 2.0;
    for (int it = 0; it < 100; ++it) {
        double mid = 0.5 * (lo + hi);
        if (dg(mid) > 0.0) lo = mid; else hi = mid;
    }
    return nfw_gz_norm(u, 0.5 * (lo + hi));
}

double norm_pdf(double x) {
    return std::exp(-0.5 * x * x) / std::sqrt(2.0 * kPi);
}

double norm_cdf(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

double log_norm_cdf(double x) {
    if (x > -6.0) return std::log(norm_cdf(x));
    // Accurate asymptotic Mill's ratio tail for extreme negative x
    double t = -x;
    double mill = 1.0 / (t + 1.0 / (t + 2.0 / (t + 3.0 / (t + 4.0 / t))));
    return -0.5 * x * x - 0.5 * std::log(2.0 * kPi) + std::log(mill);
}

struct ObsRow {
    double x;      // d_proj / 100 kpc
    double y;      // log10(M_HI / M_*)
    bool is_det;
};

std::vector<ObsRow> parse_jones24_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();

    std::vector<ObsRow> out;
    size_t pos = text.find("\"records\"");
    if (pos == std::string::npos) throw std::runtime_error("No records array in JSON");
    while (true) {
        size_t o = text.find('{', pos);
        if (o == std::string::npos) break;
        size_t c = text.find('}', o);
        if (c == std::string::npos) break;
        std::string obj = text.substr(o, c - o + 1);
        pos = c + 1;

        auto get_str = [&](const std::string& key) -> std::string {
            std::string pat = "\"" + key + "\":";
            size_t k = obj.find(pat);
            if (k == std::string::npos) return "";
            k += pat.size();
            while (k < obj.size() && (obj[k] == ' ' || obj[k] == '\t')) ++k;
            size_t e = obj.find_first_of(",}", k);
            std::string v = obj.substr(k, e - k);
            while (!v.empty() && (v.back() == ' ' || v.back() == '\n' || v.back() == '\r')) v.pop_back();
            return v;
        };
        if (get_str("has_hi_measurement") != "true") continue;
        double dproj = std::stod(get_str("d_proj_kpc"));
        double lfg = std::stod(get_str("log_mhi_over_mstar"));
        bool is_ul = (get_str("is_upper_limit") == "true");
        out.push_back({dproj / 100.0, lfg, !is_ul});
    }
    if (out.size() != 45) throw std::runtime_error("Expected 45 HI-covered rows, got " + std::to_string(out.size()));
    return out;
}

struct TobitFit {
    double a;
    double b;
    double sigma;
    double loglik;
};

TobitFit fit_tobit_radial(const std::vector<ObsRow>& rows) {
    auto nll = [&](double a, double b, double log_s) {
        double s = std::exp(log_s);
        double ll = 0.0;
        for (const auto& r : rows) {
            double z = (r.y - (a + b * r.x)) / s;
            if (r.is_det) {
                ll += -0.5 * z * z - log_s - 0.5 * std::log(2.0 * kPi);
            } else {
                ll += log_norm_cdf(z);
            }
        }
        return -ll;
    };

    // Deterministic coordinate + Nelder-Mead-like damped Newton refinement from sensible init
    double th[3] = {-0.2, 0.25, std::log(0.7)};
    for (int it = 0; it < 300; ++it) {
        double g[3]{};
        double H[3][3]{};
        const double e = 1e-5;
        double f0 = nll(th[0], th[1], th[2]);
        for (int i = 0; i < 3; ++i) {
            double tp[3] = {th[0], th[1], th[2]};
            double tm[3] = {th[0], th[1], th[2]};
            tp[i] += e; tm[i] -= e;
            double fp = nll(tp[0], tp[1], tp[2]);
            double fm = nll(tm[0], tm[1], tm[2]);
            g[i] = (fp - fm) / (2.0 * e);
            H[i][i] = (fp - 2.0 * f0 + fm) / (e * e);
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 3; ++j) {
                double tpp[3] = {th[0], th[1], th[2]}; tpp[i] += e; tpp[j] += e;
                double tpm[3] = {th[0], th[1], th[2]}; tpm[i] += e; tpm[j] -= e;
                double tmp[3] = {th[0], th[1], th[2]}; tmp[i] -= e; tmp[j] += e;
                double tmm[3] = {th[0], th[1], th[2]}; tmm[i] -= e; tmm[j] -= e;
                double val = (nll(tpp[0], tpp[1], tpp[2]) - nll(tpm[0], tpm[1], tpm[2])
                            - nll(tmp[0], tmp[1], tmp[2]) + nll(tmm[0], tmm[1], tmm[2])) / (4.0 * e * e);
                H[i][j] = H[j][i] = val;
            }
        }
        double gnorm = std::sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]);
        if (gnorm < 1e-9) break;
        // 3x3 Gaussian elimination for H * d = -g with Levenberg damping
        double damp = 0.0;
        bool accepted = false;
        for (int try_d = 0; try_d < 12; ++try_d) {
            double M[3][4];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) M[i][j] = H[i][j] + (i == j ? damp : 0.0);
                M[i][3] = -g[i];
            }
            bool ok = true;
            for (int p = 0; p < 3; ++p) {
                int piv = p;
                for (int r = p + 1; r < 3; ++r)
                    if (std::fabs(M[r][p]) > std::fabs(M[piv][p])) piv = r;
                if (std::fabs(M[piv][p]) < 1e-12) { ok = false; break; }
                if (piv != p) for (int c = 0; c < 4; ++c) std::swap(M[p][c], M[piv][c]);
                for (int r = 0; r < 3; ++r) {
                    if (r == p) continue;
                    double fac = M[r][p] / M[p][p];
                    for (int c = p; c < 4; ++c) M[r][c] -= fac * M[p][c];
                }
            }
            if (!ok) { damp = damp == 0.0 ? 1e-2 : damp * 10.0; continue; }
            double d[3] = {M[0][3] / M[0][0], M[1][3] / M[1][1], M[2][3] / M[2][2]};
            double step = 1.0;
            for (int ls = 0; ls < 12; ++ls) {
                double fnew = nll(th[0] + step * d[0], th[1] + step * d[1], th[2] + step * d[2]);
                if (fnew < f0) {
                    th[0] += step * d[0]; th[1] += step * d[1]; th[2] += step * d[2];
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if (accepted) break;
            damp = damp == 0.0 ? 1e-2 : damp * 10.0;
        }
        if (!accepted) break;
    }
    return {th[0], th[1], std::exp(th[2]), -nll(th[0], th[1], th[2])};
}

double abel_integral_step(double rp, double rq, double rv, int gamma_pow) {
    // Change variable r = Rp cosh(t) -> dr / sqrt(r^2 - Rp^2) = dt (NO singularity!)
    auto simpson = [&](double tmax, int n) {
        double h = tmax / n;
        double sum = 0.0;
        for (int i = 0; i <= n; ++i) {
            double t = i * h;
            double r = rp * std::cosh(t);
            double w = (i == 0 || i == n) ? 1.0 : ((i % 2 == 1) ? 4.0 : 2.0);
            double integrand = std::pow(r, -(gamma_pow - 1));
            sum += w * integrand;
        }
        return sum * h / 3.0;
    };
    double tq = std::acosh(rq / rp);
    double tv = std::acosh(rv / rp);
    return simpson(tq, 2000) / simpson(tv, 2000);
}

struct OrbitRes {
    double rp, ra, r_min, r_max, p_max, i_ram, max_de;
};

OrbitRes integrate_orbit(double rp, double ra, double t_gyr, int nsteps = 4000) {
    const double m_host = 1.0e12;
    const double c_host = 10.0;
    const double r200 = std::cbrt(kG * m_host / (100.0 * kH0Kpc * kH0Kpc));
    const double rs = r200 / c_host;
    const double ms = m_host / nfw_f(c_host);
    auto phi = [&](double r) { return -kG * ms / r * std::log1p(r / rs); };
    auto acc = [&](double x, double y, double& ax, double& ay) {
        double r = std::hypot(x, y);
        double m_enc = ms * nfw_f(r / rs);
        double s = kKpcPerKmSGyr * kKpcPerKmSGyr;
        double fac = -kG * m_enc / (r * r * r) * s;
        ax = fac * x; ay = fac * y;
    };
    auto rho_mb = [](double r) { return 1.16 * kMpG * (0.0135 / std::sqrt(0.3)) * std::pow(1.0 + r * r, -0.75); };

    double vp2 = 2.0 * (phi(ra) - phi(rp)) / (1.0 - (rp / ra) * (rp / ra));
    double va = (rp / ra) * std::sqrt(vp2);
    double x = ra, y = 0.0, vx = 0.0, vy = va * kKpcPerKmSGyr;
    double dt = t_gyr / nsteps;
    double e0 = 0.5 * (vx * vx + vy * vy) / (kKpcPerKmSGyr * kKpcPerKmSGyr) + phi(ra);
    double ax = 0.0, ay = 0.0;
    acc(x, y, ax, ay);
    double r_min = ra, r_max = ra, p_max = 0.0, p_int = 0.0, max_de = 0.0;
    for (int i = 0; i < nsteps; ++i) {
        double vxh = vx + 0.5 * dt * ax;
        double vyh = vy + 0.5 * dt * ay;
        x += dt * vxh; y += dt * vyh;
        acc(x, y, ax, ay);
        vx = vxh + 0.5 * dt * ax;
        vy = vyh + 0.5 * dt * ay;
        double r = std::hypot(x, y);
        double vk = std::hypot(vx, vy) / kKpcPerKmSGyr;
        double e = 0.5 * vk * vk + phi(r);
        max_de = std::max(max_de, std::fabs((e - e0) / e0));
        r_min = std::min(r_min, r);
        r_max = std::max(r_max, r);
        double pr = rho_mb(r) * (vk * kKmCm) * (vk * kKmCm);
        p_max = std::max(p_max, pr);
        p_int += pr * dt;
    }
    return {rp, ra, r_min, r_max, p_max, p_int > 0.0 ? p_max / p_int : 0.0, max_de};
}

struct ModeStats {
    int n_sat = 0;
    double f_q_true = 0.0;
    double f_q_inner = 0.0;
    double f_q_outer = 0.0;
    double mean_log_fg_all = 0.0;
    double mean_log_fg_det = 0.0;
    double det_frac = 0.0;
};

ModeStats run_ensemble_cfg(
    bool include_rps,
    bool include_dm,
    bool include_depletion,
    double sigma0_dex,
    double cgm_boost_dex,
    double q_thresh,
    int n_sat) {
    SplitMix64 rng(109320261228ULL);
    const double m_host = 1.0e12;
    const double c_host = 10.0;
    const double r200_h = std::cbrt(kG * m_host / (100.0 * kH0Kpc * kH0Kpc));
    const double rs_h = r200_h / c_host;
    const double ms_h = m_host / nfw_f(c_host);
    auto phi_h = [&](double r) { return -kG * ms_h / r * std::log1p(r / rs_h); };
    auto rho_mb = [&](double r) {
        return 1.16 * kMpG * (0.0135 / std::sqrt(0.3)) * std::pow(1.0 + r * r, -0.75) * std::pow(10.0, cgm_boost_dex);
    };

    // ALFALFA-like detection limit: 0.3 Jy km/s at D = 32 Mpc -> M_HI,lim = 7.24e7 M_sun
    const double mhi_lim = 2.356e5 * 32.0 * 32.0 * 0.3;
    int q_tot = 0, n_in = 0, q_in = 0, n_out = 0, q_out = 0, n_det = 0;
    double sum_fg_all = 0.0, sum_fg_det = 0.0;

    for (int i = 0; i < n_sat; ++i) {
        // Stratified stellar mass in log10(M_*/M_sun) in [6.5, 9.0]
        double lms = 6.5 + 2.5 * (static_cast<double>(i % 128) + 0.5) / 128.0;
        double mstar = std::pow(10.0, lms);

        // Bradford+15 pre-infall HI mass with scatter sigma0_dex
        double lmgas0 = (lms < 8.6) ? (1.052 * lms + 0.236) : (0.461 * lms + 5.329);
        double lmhi0 = lmgas0 - std::log10(1.4) + sigma0_dex * rng.normal();
        double mhi0 = std::pow(10.0, lmhi0);
        double mgas0 = 1.4 * mhi0;

        // Bradford+15 stellar r_eff & Wang+16 HI disk radius
        double mb = mstar + mgas0;
        double r_eff = std::pow(10.0, 0.406 * std::log10(mb) - 3.456);
        double rs_star = r_eff / 1.67834699;
        double r_hi = 0.5 * std::pow(10.0, 0.506 * lmhi0 - 3.293);
        double rg = r_hi / 2.2;

        // SHMR + Dutton-Maccio DM halo
        double lm200 = 10.65 + (lms - 8.0) / 2.25;
        double m200 = std::pow(10.0, lm200);
        double c200 = std::pow(10.0, 0.905 - 0.101 * std::log10(m200 * 0.70 / 1.0e12));
        double r200 = std::cbrt(kG * m200 / (100.0 * kH0Kpc * kH0Kpc));
        double rs_dm = r200 / c200;
        double ms_dm = m200 / nfw_f(c200);

        // Orbit geometry (realistic log-uniform rp in [15, 160] kpc, ra in [rp+40, 300] kpc)
        double rp = 15.0 * std::pow(160.0 / 15.0, rng.uniform());
        double ra = rp + 40.0 + (300.0 - (rp + 40.0)) * rng.uniform();
        double vp2 = 2.0 * (phi_h(ra) - phi_h(rp)) / (1.0 - (rp / ra) * (rp / ra));
        // Random inclination factor (cos^2 theta, floor 0.2)
        double cth = rng.uniform();
        double p_ram_cgs = rho_mb(rp) * vp2 * (kKmCm * kKmCm) * std::max(0.2, cth * cth);

        // Present 3D radius sampled independently of t_since + isotropic projection
        double r3d = rp + (ra - rp) * std::sin(0.5 * kPi * rng.uniform());
        double d_proj = r3d * std::sqrt(1.0 - std::pow(rng.uniform(), 2.0));

        // Find stripping radius r_s on radial grid [0.05, 4.0] * r_hi where P_rest(r) >= P_ram
        double f_ret = 1.0;
        if (include_rps) {
            double r_strip = 0.0;
            const int nr = 80;
            for (int j = nr; j >= 1; --j) {
                double rad = r_hi * 4.0 * static_cast<double>(j) / nr;
                double sig_s = mstar / (2.0 * kPi * rs_star * rs_star) * std::exp(-rad / rs_star);
                double sig_g = mgas0 / (2.0 * kPi * rg * rg) * std::exp(-rad / rg);
                double p_rest = 2.0 * kPi * kG * (sig_s + sig_g) * sig_g * kPConv;
                if (include_dm) {
                    double u = rad / rs_dm;
                    double gz = kG * ms_dm / (rs_dm * rs_dm) * nfw_gz_max_norm(u);
                    p_rest += sig_g * gz * kPConv;
                }
                if (p_rest >= p_ram_cgs) {
                    r_strip = rad;
                    break;
                }
            }
            double z = r_strip / rg;
            f_ret = 1.0 - std::exp(-z) * (1.0 + z);
        }
        // Apply modest floor (1e-4 M_*) before log10 representing unresolved dense cores / floor
        double mhi_post = mhi0 * f_ret;
        double log_fg = std::log10(std::max(mhi_post, 1e-4 * mstar) / mstar);

        // Post-pericenter depletion time proxy t_since ~ U(0.3, 4.0) Gyr, tau_dep = 2.5 Gyr
        // Always consume rng.uniform() so paired-satellite RNG stream is identical across ablations.
        double t_since = 0.3 + 3.7 * rng.uniform();
        double mhi_final = include_depletion ? (mhi_post * std::exp(-t_since / 2.5)) : mhi_post;
        double log_fg_final = std::log10(std::max(mhi_final, 1e-4 * mstar) / mstar);
        bool quenched = (mhi_final / mstar < q_thresh);

        sum_fg_all += log_fg_final;
        if (mhi_final >= mhi_lim) {
            ++n_det;
            sum_fg_det += std::log10(mhi_final / mstar);
        }
        if (quenched) ++q_tot;
        if (d_proj < 100.0) { ++n_in; if (quenched) ++q_in; }
        else if (d_proj <= 300.0) { ++n_out; if (quenched) ++q_out; }
        (void)log_fg;
    }

    ModeStats st;
    st.n_sat = n_sat;
    st.f_q_true = static_cast<double>(q_tot) / n_sat;
    st.f_q_inner = n_in > 0 ? static_cast<double>(q_in) / n_in : 0.0;
    st.f_q_outer = n_out > 0 ? static_cast<double>(q_out) / n_out : 0.0;
    st.mean_log_fg_all = sum_fg_all / n_sat;
    st.mean_log_fg_det = n_det > 0 ? sum_fg_det / n_det : 0.0;
    st.det_frac = static_cast<double>(n_det) / n_sat;
    return st;
}

ModeStats run_ensemble(bool include_dm, double sigma0_dex, double cgm_boost_dex, int n_sat) {
    return run_ensemble_cfg(true, include_dm, true, sigma0_dex, cgm_boost_dex, 0.15, n_sat);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: crosscheck <jones2024_table2.json> <out.json>\n";
        return 1;
    }
    const std::vector<ObsRow> rows = parse_jones24_json(argv[1]);
    const TobitFit tob = fit_tobit_radial(rows);

    const std::vector<double> us = {0.25, 0.5, 1.0, 2.0, 4.0};
    const double imr0 = norm_pdf(0.0) / (1.0 - norm_cdf(0.0));
    const double del0 = imr0 * (imr0 - 0.0);
    const double ifull0 = 0.5 + 1.0 / kPi;
    const double idet0 = 0.5 * (1.0 - del0);

    const double q2_34 = abel_integral_step(34.2, 100.0, 300.0, 2);
    const double q3_34 = abel_integral_step(34.2, 100.0, 300.0, 3);

    const std::vector<OrbitRes> orbs = {
        integrate_orbit(20.0, 200.0, 3.0, 20000),
        integrate_orbit(48.2, 200.0, 3.0, 20000),
        integrate_orbit(80.0, 200.0, 4.0, 20000),
        integrate_orbit(120.0, 250.0, 6.0, 20000),
    };

    const int n_ens = 4096;
    const std::vector<std::pair<std::string, ModeStats>> modes = {
        {"baryons_only_no_scatter", run_ensemble(false, 0.0, 0.0, n_ens)},
        {"dm_no_scatter", run_ensemble(true, 0.0, 0.0, n_ens)},
        {"dm_scatter_0p3", run_ensemble(true, 0.30, 0.0, n_ens)},
        {"dm_scatter_0p5", run_ensemble(true, 0.50, 0.0, n_ens)},
        {"dm_scatter_0p3_cgm_plus_0p5dex", run_ensemble(true, 0.30, 0.50, n_ens)},
    };
    const std::vector<std::pair<std::string, ModeStats>> no_rps = {
        {"sigma_0p0", run_ensemble_cfg(false, true, true, 0.0, 0.0, 0.15, n_ens)},
        {"sigma_0p3", run_ensemble_cfg(false, true, true, 0.30, 0.0, 0.15, n_ens)},
        {"sigma_0p5", run_ensemble_cfg(false, true, true, 0.50, 0.0, 0.15, n_ens)},
    };
    const std::vector<std::pair<std::string, ModeStats>> no_dep = {
        {"baryons_only_no_scatter", run_ensemble_cfg(true, false, false, 0.0, 0.0, 0.15, n_ens)},
        {"dm_no_scatter", run_ensemble_cfg(true, true, false, 0.0, 0.0, 0.15, n_ens)},
        {"dm_scatter_0p3", run_ensemble_cfg(true, true, false, 0.30, 0.0, 0.15, n_ens)},
        {"dm_scatter_0p5", run_ensemble_cfg(true, true, false, 0.50, 0.0, 0.15, n_ens)},
        {"dm_scatter_0p3_cgm_plus_0p5dex", run_ensemble_cfg(true, true, false, 0.30, 0.50, 0.15, n_ens)},
    };
    const std::vector<std::pair<std::string, ModeStats>> thr_1 = {
        {"baryons_only_no_scatter", run_ensemble_cfg(true, false, true, 0.0, 0.0, 1.0, n_ens)},
        {"dm_no_scatter", run_ensemble_cfg(true, true, true, 0.0, 0.0, 1.0, n_ens)},
        {"dm_scatter_0p3", run_ensemble_cfg(true, true, true, 0.30, 0.0, 1.0, n_ens)},
        {"dm_scatter_0p5", run_ensemble_cfg(true, true, true, 0.50, 0.0, 1.0, n_ens)},
        {"dm_scatter_0p3_cgm_plus_0p5dex", run_ensemble_cfg(true, true, true, 0.30, 0.50, 1.0, n_ens)},
    };

    auto write_mode_map = [](std::ofstream& os, const std::vector<std::pair<std::string, ModeStats>>& vec, const std::string& ind) {
        for (size_t i = 0; i < vec.size(); ++i) {
            const auto& [name, st] = vec[i];
            os << ind << "\"" << name << "\": {\n";
            os << ind << "  \"alfalfa_det_frac\": " << st.det_frac << ",\n";
            os << ind << "  \"f_q_inner_100kpc\": " << st.f_q_inner << ",\n";
            os << ind << "  \"f_q_outer_ge100kpc\": " << st.f_q_outer << ",\n";
            os << ind << "  \"f_q_true\": " << st.f_q_true << ",\n";
            os << ind << "  \"mean_log_fg_alfalfa_det\": " << st.mean_log_fg_det << ",\n";
            os << ind << "  \"mean_log_fg_all\": " << st.mean_log_fg_all << ",\n";
            os << ind << "  \"n_sat\": " << st.n_sat << "\n";
            os << ind << "}" << (i + 1 < vec.size() ? "," : "") << "\n";
        }
    };

    const double base_sc_ratio = modes[3].second.f_q_true / modes[2].second.f_q_true;
    const double base_cgm_ratio = modes[4].second.f_q_true / modes[2].second.f_q_true;
    const double t1_sc_ratio = thr_1[3].second.f_q_true / thr_1[2].second.f_q_true;
    const double t1_cgm_ratio = thr_1[4].second.f_q_true / thr_1[2].second.f_q_true;

    std::ofstream out(argv[2]);
    if (!out) {
        std::cerr << "Cannot write " << argv[2] << "\n";
        return 1;
    }
    out << std::setprecision(16);
    out << "{\n";
    out << "  \"abel_rp34p2\": {\n";
    out << "    \"q_proj_gamma2\": " << q2_34 << ",\n";
    out << "    \"q_proj_gamma3\": " << q3_34 << "\n";
    out << "  },\n";
    out << "  \"forward_model_ensemble\": {\n";
    out << "    \"alfalfa_limit_msun_at_32mpc\": " << (2.356e5 * 32.0 * 32.0 * 0.3) << ",\n";
    out << "    \"model_parameters\": {\n";
    out << "      \"alfalfa_distance_mpc\": 32.0,\n";
    out << "      \"alfalfa_flux_limit_jy_kms\": 0.3,\n";
    out << "      \"baseline_quench_threshold_mhi_over_mstar\": 0.15,\n";
    out << "      \"depletion_factor_formula\": \"exp(-t_since / 2.5 Gyr)\",\n";
    out << "      \"depletion_tau_gyr\": 2.5,\n";
    out << "      \"inclination_cos2_floor\": 0.2,\n";
    out << "      \"log_fg_floor_mstar_frac\": 0.0001,\n";
    out << "      \"log_mstar_range\": [6.5, 9.0],\n";
    out << "      \"n_mass_bins\": 128,\n";
    out << "      \"n_sat\": " << n_ens << ",\n";
    out << "      \"n_strip_grid\": 80,\n";
    out << "      \"ra_range_formula\": \"[rp + 40, 300] kpc uniform\",\n";
    out << "      \"rng_seed\": \"109320261228ULL\",\n";
    out << "      \"rp_range_kpc\": [15.0, 160.0],\n";
    out << "      \"strip_grid_rhi_range\": [0.05, 4.0],\n";
    out << "      \"t_since_range_gyr\": [0.3, 4.0]\n";
    out << "    },\n";
    out << "    \"modes\": {\n";
    write_mode_map(out, modes, "      ");
    out << "    },\n";
    out << "    \"sensitivity_ablations\": {\n";
    out << "      \"no_depletion_rps_only\": {\n";
    write_mode_map(out, no_dep, "        ");
    out << "      },\n";
    out << "      \"no_rps_depletion_only\": {\n";
    write_mode_map(out, no_rps, "        ");
    out << "      },\n";
    out << "      \"summary_ratios\": {\n";
    out << "        \"baseline_lt_0p15_cgm_plus_0p5_over_0p3\": " << base_cgm_ratio << ",\n";
    out << "        \"baseline_lt_0p15_scatter_0p5_over_0p3\": " << base_sc_ratio << ",\n";
    out << "        \"thresh_lt_1p0_cgm_plus_0p5_over_0p3\": " << t1_cgm_ratio << ",\n";
    out << "        \"thresh_lt_1p0_scatter_0p5_over_0p3\": " << t1_sc_ratio << "\n";
    out << "      },\n";
    out << "      \"threshold_mhi_over_mstar_lt_1\": {\n";
    write_mode_map(out, thr_1, "        ");
    out << "      }\n";
    out << "    }\n";
    out << "  },\n";
    out << "  \"jones2024_tobit_radial\": {\n";
    out << "    \"intercept\": " << tob.a << ",\n";
    out << "    \"log_likelihood\": " << tob.loglik << ",\n";
    out << "    \"sigma\": " << tob.sigma << ",\n";
    out << "    \"slope_per_100kpc\": " << tob.b << "\n";
    out << "  },\n";
    out << "  \"nfw_gz_benchmarks\": [\n";
    for (size_t i = 0; i < us.size(); ++i) {
        out << "    {\"gz_max_norm\": " << nfw_gz_max_norm(us[i]) << ", \"u\": " << us[i] << "}"
            << (i + 1 < us.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"reference_orbits\": [\n";
    for (size_t i = 0; i < orbs.size(); ++i) {
        const auto& o = orbs[i];
        out << "    {\"I_ram_Gyr_inv\": " << o.i_ram
            << ", \"P_ram_max_cgs\": " << o.p_max
            << ", \"max_rel_energy_err\": " << o.max_de
            << ", \"r_max_kpc\": " << o.r_max
            << ", \"r_min_kpc\": " << o.r_min
            << ", \"ra_kpc\": " << o.ra
            << ", \"rp_kpc\": " << o.rp << "}"
            << (i + 1 < orbs.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"u0_censoring_benchmarks\": {\n";
    out << "    \"I_det_sig2\": " << idet0 << ",\n";
    out << "    \"I_full_sig2\": " << ifull0 << ",\n";
    out << "    \"delta\": " << del0 << ",\n";
    out << "    \"fisher_gain\": " << (ifull0 / idet0) << ",\n";
    out << "    \"imr\": " << imr0 << "\n";
    out << "  }\n";
    out << "}\n";
    return 0;
}
