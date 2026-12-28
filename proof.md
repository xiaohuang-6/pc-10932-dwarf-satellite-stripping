# PC-10932 — Certified Analytical, Statistical, and Forward-Model Analysis of Dwarf Satellite Gas Stripping and Quenching

## Scope and Honest Status

This work delivers a **strictly scoped partial result** for **PC-10932** (*Gas stripping and quenching of dwarf satellites in simulations of Milky Way analogs*). Whether cosmological hydrodynamic simulations of a representative population of $M_{\rm halo} \sim 10^{12}\,M_\odot$ hosts systematically strip too much cold gas and over-quench dwarf satellites at $M_* \lesssim 10^8\,M_\odot$ remains **open**:

- Survey completeness and definitions diverge below $M_* \sim 10^{7.5}\,M_\odot$ (SAGA DR3 Gold is restricted to $M_* > 10^{7.5}\,M_\odot$; ELVES-Field reports $\sim 30\%$ quenched isolated dwarfs below $10^7\,M_\odot$).
- Single-dish 21 cm surveys at $D = 25\text{–}40\,\mathrm{Mpc}$ (HIPASS, ALFALFA, FASHI) are strongly left-censored, detecting only gas-rich systems at $M_* \lesssim 10^8\,M_\odot$.
- Published simulations agree qualitatively on the mass-dependent quenched fraction yet diverge in inner radial trends (Mercado et al. 2026: TNG50 declining, FIREbox weak/flat, FIRE-2 paired hosts inverted) and reportedly underpredict SAGA-detected HI gas fractions by $\sim 0.5\,\mathrm{dex}$ (Jones et al. 2024).

This submission contributes **five verified theorems/analyses** (`SymPy 1.14.0`, `python-flint 0.9.0` 80-dps certified Arb enclosures with 120-dps internal root certification, `mpmath 1.4.1`), an **independent zero-dependency ISO C++17 (`-Werror`) cross-check**, a **left-censored Tobit reanalysis of Jones et al. (2024) Table 2 (`CC BY 4.0`)**, and a **primary-source audit** separating arithmetic/algebraic checks on transcribed printed values from manual-reading prose discrepancies and modelling-sensitivity notes (plus a read-only mathematical audit of the legacy synthetic `solve.cpp` model without reusing or redistributing any legacy output rows).

---

## Theorem 1 — Multi-Component Ram-Pressure Stripping with Dark-Matter Restoring Force and NFW Pericenters

Verified in `scripts/prove_theorem_1.py` (`data/results_t1.json`).

### 1.1 Exact Analytic Stripping Relations (SymPy)

For exponential stellar and gas disks $\Sigma_*(r) = \frac{M_*}{2\pi R_*^2} e^{-r/R_*}$ and $\Sigma_g(r) = \frac{M_g}{2\pi R_g^2} e^{-r/R_g}$ with $R_g = \alpha R_*$:

1. **Pure stellar–gas Gunn–Gott stripping.** With $p_0 = \frac{2\pi G M_* M_g}{(2\pi R_*^2)^2 \alpha^2}$, the dimensionless stripping radius $z \equiv r_s / R_g$ satisfies
   $$z = \max\!\left(0,\; \frac{\ln(p_0 / P_{\rm ram})}{1 + \alpha}\right), \qquad f_{\rm ret}(z) = 1 - (1 + z)e^{-z}.$$
   Its logarithmic sensitivity is $\frac{df_{\rm ret}}{d\ln P_{\rm ram}} = -\frac{z e^{-z}}{1 + \alpha}$, attaining its unique maximum magnitude at $z = 1$, where
   $$f_{\rm ret}(1) = 1 - 2e^{-1} \approx 0.26424112, \qquad \left|\frac{df_{\rm ret}}{d\ln P_{\rm ram}}\right|_{\max} = \frac{1}{(1 + \alpha)e} \approx 0.136250 \;\;(\alpha = 1.7).$$
2. **Gas self-gravity crossover radius.** Equating $\Sigma_g(r_{\rm eq}) = \Sigma_*(r_{\rm eq})$ for $\alpha > 1$ yields
   $$r_{\rm eq} = \frac{\alpha}{\alpha - 1}\,R_*\,\ln\!\left(\frac{\alpha^2 M_*}{M_g}\right).$$
3. **Closed-form vertical dark-matter restoring acceleration peaks.** For a spherical potential $\Phi(\sqrt{r^2 + z^2})$, $g_z(r, z) = G M(<R)\,z / (r^2 + z^2)^{3/2}$:
   - **Plummer halo** ($M(<R) = M_h R^3/(R^2+a^2)^{3/2}$): unique maximum at $z^* = \sqrt{(r^2+a^2)/2}$, giving $g_{z,\max}(r) = \frac{2}{3\sqrt{3}}\frac{G M_h}{r^2+a^2}$ ($\frac{2}{3\sqrt{3}} \approx 0.38490018$).
   - **Singular isothermal sphere** ($M(<R) = v_c^2 R / G$): unique maximum at $z^* = r$, giving $g_{z,\max}(r) = \frac{v_c^2}{2r}$.
   - **NFW halo**: no elementary closed form; 80-dps certified Arb enclosures (`rad < 1e-60`) are computed at $u = r/r_s \in \{0.25, 0.5, 1.0, 2.0, 4.0\}$ and independently matched by ISO C++17 to `5.55e-17`.
4. **Exact pericentric velocity and legacy point-mass bias.** Energy and angular-momentum conservation give
   $$v_p^2 = \frac{2\bigl[\Phi(r_a) - \Phi(r_p)\bigr]}{1 - (r_p/r_a)^2}.$$
   In the Keplerian limit, the legacy choice $v_p^2 = 1.5\,G M_{\rm host}/r_p$ corresponds strictly to $r_a / r_p = 3$ and places the entire $10^{12}\,M_\odot$ host inside $r_p$. Normal momentum flux onto a disk inclined by angle $\theta$ scales as $P_{\rm ram,eff} = P_{\rm ram}\cos^2\theta$.

### 1.2 Quantitative Dark-Matter Omission Bias at $R_{\rm HI}$

Using a fiducial dwarf SHMR ($\log M_{200c} = 10.65 + (\log M_* - 8.0)/2.25$), Dutton–Macciò (2014) $c_{200c}$, Bradford, Geha & Blanton (2015) isolated $M_{\rm gas} = 1.4 M_{\rm HI}$ scaling, Bradford et al. (2015) $r_{\rm eff}(M_{\rm baryon})$, and Wang et al. (2016) $D_{\rm HI}(M_{\rm HI})$ with $R_g = R_{\rm HI}/2.2$:

| $\log(M_*/M_\odot)$ | $M_{200c}$ ($M_\odot$) | $c_{200c}$ | $R_{\rm HI}$ (kpc) | $P_{\rm sg}$ (dyn cm$^{-2}$) | $P_{\rm bary}$ (dyn cm$^{-2}$) | $P_{\rm tot}$ (dyn cm$^{-2}$) | DM bias vs bary (dex) | DM bias vs sg (dex) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0 | $2.07\times 10^{9}$ | 15.55 | 0.13 | $1.12\times 10^{-14}$ | $5.74\times 10^{-14}$ | $7.08\times 10^{-13}$ | +1.091 | +1.801 |
| 6.0 | $5.77\times 10^{9}$ | 14.02 | 0.44 | $6.07\times 10^{-15}$ | $4.97\times 10^{-14}$ | $6.64\times 10^{-13}$ | +1.126 | +2.039 |
| 6.5 | $9.62\times 10^{9}$ | 13.31 | 0.82 | $4.06\times 10^{-15}$ | $4.64\times 10^{-14}$ | $6.19\times 10^{-13}$ | +1.125 | +2.183 |
| 7.0 | $1.61\times 10^{10}$ | 12.64 | 1.51 | $2.52\times 10^{-15}$ | $4.36\times 10^{-14}$ | $5.57\times 10^{-13}$ | +1.106 | +2.345 |
| 7.5 | $2.68\times 10^{10}$ | 12.01 | 2.78 | $1.43\times 10^{-15}$ | $4.14\times 10^{-14}$ | $4.83\times 10^{-13}$ | +1.067 | +2.528 |
| 8.0 | $4.47\times 10^{10}$ | 11.40 | 5.13 | $7.41\times 10^{-16}$ | $3.95\times 10^{-14}$ | $4.02\times 10^{-13}$ | +1.007 | +2.734 |
| 8.5 | $7.45\times 10^{10}$ | 10.83 | 9.46 | $3.44\times 10^{-16}$ | $3.80\times 10^{-14}$ | $3.20\times 10^{-13}$ | +0.925 | +2.969 |
| 9.0 | $1.24\times 10^{11}$ | 10.28 | 13.42 | $4.48\times 10^{-16}$ | $3.75\times 10^{-14}$ | $3.11\times 10^{-13}$ | +0.918 | +2.841 |

Omitting the NFW dark-matter halo understates restoring pressure at $R_{\rm HI}$ by **`+0.92` to `+1.13 dex`** (`8.3x` to `13.4x`) relative to full baryon self-gravity (`2 pi G (Sigma_* + Sigma_g) Sigma_g`, as in Jones et al. 2024 Eq. 1) and by **`+1.80` to `+2.97 dex`** relative to pure stellar–gas Gunn–Gott (`2 pi G Sigma_* Sigma_g`).

### 1.3 Host NFW Pericenter vs Legacy Point-Mass Formula

For a MW-mass NFW host ($M_{200c} = 10^{12}\,M_\odot$, $c_{200c}=10$, $r_a = 200\,\mathrm{kpc}$) and a calibrated Miller & Bregman (2015) $\beta = 0.50$ CGM profile ($n_e(r) = (0.0135/\sqrt{0.3})(1+r^2)^{-0.75}\,\mathrm{cm}^{-3}$, $\mu_e = 1.16$, giving $n_e(48.2\,\mathrm{kpc}) = 7.363\times 10^{-5}\,\mathrm{cm}^{-3}$ inside Salem et al. 2015's $1.1_{-0.45}^{+0.44}\times 10^{-4}\,\mathrm{cm}^{-3}$ range):

| $r_p$ (kpc) | $v_{p,\rm NFW}$ (km s$^{-1}$) | $v_{p,\rm leg}$ (km s$^{-1}$) | $v_{p,\rm leg}^2/v_{p,\rm NFW}^2$ | $\log\rho_{\rm MB15}$ (g cm$^{-3}$) | $P_{\rm ram}^{\rm NFW+MB15}$ (dyn cm$^{-2}$) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10.0 | 400.4 | 803.2 | 4.024 | -26.82 | $2.41\times 10^{-12}$ |
| 20.0 | 358.7 | 568.0 | 2.508 | -27.27 | $6.86\times 10^{-13}$ |
| 30.0 | 326.9 | 463.7 | 2.012 | -27.54 | $3.11\times 10^{-13}$ |
| 48.2 | 284.0 | 365.8 | 1.659 | -27.85 | $1.15\times 10^{-13}$ |
| 50.0 | 280.5 | 359.2 | 1.640 | -27.87 | $1.06\times 10^{-13}$ |
| 80.0 | 234.0 | 284.0 | 1.473 | -28.18 | $3.66\times 10^{-14}$ |
| 100.0 | 211.6 | 254.0 | 1.441 | -28.32 | $2.14\times 10^{-14}$ |
| 140.0 | 178.5 | 214.7 | 1.447 | -28.54 | $9.19\times 10^{-15}$ |

At $r_p = 48.2\,\mathrm{kpc}$, $P_{\rm ram}^{\rm NFW+MB15} = 1.15\times 10^{-13}\,\mathrm{dyn\,cm^{-2}}$ exceeds pure-baryon restoring pressure at $R_{\rm HI}$ by $\sim 3\times$ yet sits **`3x–6x` below** full baryon+NFW restoring pressure, demonstrating why deep pericenters ($r_p \lesssim 20\,\mathrm{kpc}$), clumpy CGM density spikes, feedback puffing, or multiple passages are required to strip cold dwarf gas disks instantaneously.

---

## Theorem 2 — Pre-Infall Gas Scatter, Censored HI Bias, Excess-Risk Attribution, and Tobit Reanalysis of Jones et al. (2024)

Verified in `scripts/prove_theorem_2.py` (`data/results_t2.json`).

### 2.1 Exact Symbolic Identities (SymPy)

1. **Non-identifiability ridge from quenched fractions alone.** For $Y_0 = \log_{10}(M_{\rm HI,in}/M_*) \sim \mathcal{N}(\mu_0, \sigma^2)$ and post-infall loss $\Delta = -\log_{10}(M_{\rm HI}/M_{\rm HI,in})$,
   $$f_q = \Phi\!\left(\frac{\log_{10}\tau_q - (\mu_0 - \Delta)}{\sigma}\right) \implies \frac{\partial f_q}{\partial \mu_0} + \frac{\partial f_q}{\partial \Delta} = 0.$$
2. **Truncated-normal upward bias and variance contraction.** Conditioning on HI detections $Y > x_{\rm lim}$ with $u = (x_{\rm lim} - \mu)/\sigma$ and inverse Mills ratio $\lambda(u) = \phi(u)/(1-\Phi(u))$ gives
   $$\mathbb{E}[Y \mid Y > x_{\rm lim}] = \mu + \sigma\,\lambda(u), \qquad \operatorname{Var}(Y \mid Y > x_{\rm lim}) = \sigma^2\bigl[1 - \delta(u)\bigr], \qquad \delta(u) = \lambda'(u) = \lambda(u)\bigl(\lambda(u) - u\bigr).$$
3. **Exact left-censored Fisher information gain.** Comparing the full Tobit likelihood (detections + upper limits) against the detected-only conditional likelihood for $\mu$ gives, at $u = 0$ ($50\%$ censoring),
   $$I_{\rm full}\sigma^2 = \frac{1}{2} + \frac{1}{\pi} \approx 0.818310, \qquad I_{\rm det}\sigma^2 = \frac{1}{2}\!\left(1 - \frac{2}{\pi}\right) \approx 0.181690, \qquad \frac{I_{\rm full}}{I_{\rm det}} = 4.5039\times.$$
   At $u = +1.0$ ($15.9\%$ detected), $I_{\rm full}/I_{\rm det} = 14.886\times$; at $u = +2.0$ ($2.3\%$ detected), $51.432\times$.
4. **Excess-risk attribution identity.** With van den Bosch et al. (2008) environmental quenching efficiency $\eta_{\rm env} = (f_{q,\rm sat} - f_{q,\rm field})/(1 - f_{q,\rm field})$,
   $$f_{q,\rm sat}^{\rm sim} - f_{q,\rm sat}^{\rm obs} = \bigl(1 - f_{q,\rm field}^{\rm obs}\bigr)\bigl(\eta_{\rm env}^{\rm sim} - \eta_{\rm env}^{\rm obs}\bigr) + \bigl(1 - \eta_{\rm env}^{\rm sim}\bigr)\bigl(f_{q,\rm field}^{\rm sim} - f_{q,\rm field}^{\rm obs}\bigr).$$

### 2.2 Left-Censored Tobit Reanalysis of Jones et al. (2024) Table 2

Using `data/jones2024_table2.json` (verbatim from `arXiv:2311.02152v2`, CC BY 4.0; 46 listed satellites, 45 with VLA HI coverage: **23 detections** and **22 upper limits**, 4 bold ongoing-RPS cases), we fit $Y = \log_{10}(M_{\rm HI}/M_*) = a + b\,(D_{\rm proj}/100\,\mathrm{kpc}) + \varepsilon$ (confirmed to 50-dps `mpmath` gradient `< 1e-7` and independently matched by ISO C++17 to `2.69e-10`):

- **Radial regression (`log10(M_HI/M_*)`):** detected-only OLS gives slope $+0.243 \pm 0.078\,\mathrm{dex}/100\,\mathrm{kpc}$; full left-censored Tobit MLE gives **$+0.262 \pm 0.108\,\mathrm{dex}/100\,\mathrm{kpc}$** ($\sigma = 0.489\,\mathrm{dex}$). Adding $(\log M_* - 8.0)$ yields Tobit $D_{\rm proj}$ slope **$+0.235 \pm 0.107$** and $M_*$ slope $-0.103 \pm 0.123$.
- **Inner (`< 100 kpc`, `8/13` detected) vs outer (`>= 100 kpc`, `15/32` detected):**
  - Inner: detected-only mean $+0.038$ vs Tobit **$-0.050 \pm 0.121$** (upward bias **`+0.087 dex`**).
  - Outer: detected-only mean $+0.413$ vs Tobit **$+0.006 \pm 0.140$** (upward bias **`+0.407 dex`**, driven by `17/32 = 53%` outer upper limits).
- **Deficit relative to isolated Bradford et al. (2015) dwarfs (`Delta = log M_HI - log M_HI,B15`):** full Tobit MLE gives **$-0.397 \pm 0.093\,\mathrm{dex}$** ($\sigma = 0.503 \pm 0.075\,\mathrm{dex}$); inner **$-0.334 \pm 0.104$** vs outer **$-0.434 \pm 0.131$**; radial Tobit slope **$+0.174 \pm 0.104\,\mathrm{dex}/100\,\mathrm{kpc}$**.
- **Propagating Jones et al. (2024)'s reported `0.5 dex` simulation gas deficit** at $\log M_* = 7.5$, $\Delta_{\rm obs} = 0.5\,\mathrm{dex}$:
  - At **$M_{\rm HI}/M_* < 1.0$** ($\tau_{\rm gas} = 1$, Jones et al.'s **gas-poor** vs gas-rich dividing line — **not** a quenched fraction $f_q$, since in `data/jones2024_table2.json` `10` HI-covered satellites lie below $M_{\rm HI}/M_* = 1$ with `5` HI detections and `5` upper limits across $\log M_* = 7.56\text{–}10.07$, yet `9/10` have detected NUV star formation and `7/9` with Hα coverage have detected Hα star formation): shifts the **gas-poor fraction** upward by **`+0.438`** (`0.528 -> 0.966`, $\sigma = 0.285\,\mathrm{dex}$), **`+0.358`** (`0.518 -> 0.876`, $\sigma = 0.45\,\mathrm{dex}$), or **`+0.276`** (`0.512 -> 0.788`, $\sigma = 0.65\,\mathrm{dex}$).
  - At **$M_{\rm HI}/M_* < 0.15$** (matching the Theorem 5 baseline quenching cut): shifts the fraction below `0.15` upward by only **`+0.141`** (`0.002 -> 0.143`, $\sigma = 0.285\,\mathrm{dex}$), **`+0.213`** (`0.037 -> 0.250`, $\sigma = 0.45\,\mathrm{dex}$), or **`+0.212`** (`0.108 -> 0.320`, $\sigma = 0.65\,\mathrm{dex}$).

---

## Theorem 3 — Abel 3D-to-2D Projection Inversion, Impulsiveness Scaling, and SatGen Estimator Bias

Verified in `scripts/prove_theorem_3.py` (`data/results_t3.json`).

1. **Exact closed-form Abel projection for a 3D quenched core ($r < r_q$, $R_v = 300\,\mathrm{kpc}$):**
   - For $n(r) \propto r^{-2}$: $q_{\rm proj}(R_p) = \arccos(R_p/r_q) / \arccos(R_p/R_v)$ ($0.8388$ at $R_p = 34.2\,\mathrm{kpc}$, $r_q = 100\,\mathrm{kpc}$).
   - For $n(r) \propto r^{-3}$: $q_{\rm proj}(R_p) = \sqrt{1 - (R_p/r_q)^2}/\sqrt{1 - (R_p/R_v)^2}$ ($0.9459$ at $R_p = 34.2\,\mathrm{kpc}$, $r_q = 100\,\mathrm{kpc}$).
   - Cylindrical projection ($|d_{\rm los}| \le 500\,\mathrm{kpc}$, Mercado et al. 2026 Eq. 6) with illustrative outer background $n_{\rm bg} = 0.25\,n(R_v)$ lowers $q_{\rm proj}(34.2\,\mathrm{kpc})$ further to $0.8279$.
   - Independently matched by singularity-removing $r = R_p \cosh t$ quadrature in ISO C++17 to `2.55e-15`.
2. **Illustrative Samuel et al. (2023) impulsiveness pulse-width scaling.** Samuel et al. (2023, Sec. 3.3.1, Eq. 9) obtain $I_{\rm ram} = P_{\max}/\int P(t)\,dt \approx 3.5\,\mathrm{Gyr}^{-1}$ empirically from cosmological simulations and specify **no** analytic pulse shape in the text. For order-of-magnitude illustration only, mapping $I_{\rm ram} = 3.5\,\mathrm{Gyr}^{-1}$ onto four sample pulse families gives:
   - $\operatorname{sech}^2(t/\tau)$: $I_{\rm ram} = 1/(2\tau)$ ($\tau = 142.9\,\mathrm{Myr}$).
   - Gaussian $e^{-t^2/(2\sigma^2)}$: $I_{\rm ram} = 1/(\sqrt{2\pi}\sigma)$ ($\sigma = 114.0\,\mathrm{Myr}$).
   - Lorentzian $(1+(t/\tau)^2)^{-1}$: $I_{\rm ram} = 1/(\pi\tau)$ ($\tau = 90.9\,\mathrm{Myr}$).
   - $(1+(t/\tau)^2)^{-2}$ pericenter pulse: $I_{\rm ram} = 2/(\pi\tau)$ ($\tau = 181.9\,\mathrm{Myr}$).
   These illustrative widths span `91–182 Myr`, comparable in order of magnitude to a representative MW inner-halo crossing time $30\,\mathrm{kpc}/260\,\mathrm{km\,s^{-1}} = 112.8\,\mathrm{Myr}$.
3. **ELVES III / SatGen step-function estimator bias.** Under exponential infall $T \sim \mathrm{Exp}(\lambda)$ ($\lambda = 0.20\,\mathrm{Gyr}^{-1}$), random quenching-time scatter $Q \sim \mathcal{N}(t_{q0}, \sigma_q^2)$ produces $\hat{t}_q = t_{q0} - \frac{1}{2}\lambda\sigma_q^2$ (exact truncated-at-0 integral at $t_{q0}=4\,\mathrm{Gyr}, \sigma_q=2\,\mathrm{Gyr}$ gives `3.767 Gyr`), pre-infall quenching $f_{\rm field} = 4/15 = 0.267$ biases $\hat{t}_q$ downward to `2.585 Gyr`, and a $1.5\,\mathrm{Gyr}$ optical color vs $\mathrm{H}\alpha$ lag suppresses $f_q$ by $e^{-\lambda\Delta t} = 0.742$.

---

## Theorem 4 — Primary-Source Empirical Synthesis (SAGA IV, ELVES-Field, HI Limits, Jones et al. 2024)

Verified in `scripts/prove_theorem_4.py` (`data/results_t4.json`).

- **SAGA IV Table A.1 (`arXiv:2404.14499v2`, p. 25):** Weighted logistic fit $f_q(x) = [1 + \exp(k(x - x_{50}))]^{-1}$ gives $\log(M_{*,50}/M_\odot) = 7.555 \pm 0.053$, $k = 1.924 \pm 0.201$ ($\chi^2/\mathrm{dof} = 10.01/5$). Five-satellite Milky Way draw probability is `0.182` (binned) / `0.268` (logistic), consistent with Geha et al. (2024)'s reported `0.16`.
- **ELVES-Field baseline (`arXiv:2602.16778v1`):** Applying $f_{\rm field} = 4/15 = 0.267$ (68% Jeffreys interval `[0.170, 0.393]`) to SAGA IV's lowest mass bin ($\log M_* = 6.95$, $f_q = 0.792 \pm 0.026$) lowers the inferred environmental quenching efficiency from `0.792` to **`0.716 ± 0.056`**.
- **SAGA IV Table A.2 (Gold sample, $M_* > 10^{7.5}\,M_\odot$):** Flat null rejected at $\chi^2 = 21.93$ ($5\,\mathrm{dof}$, $p = 5.40\times 10^{-4}$); inner (`34.2 kpc`, `0.518 ± 0.071`) vs outer (`275.8 kpc`, `0.132 ± 0.048`) Wald $z = 4.50$ ($p = 6.67\times 10^{-6}$); exponential fit gives $R_q = 175.0 \pm 42.9\,\mathrm{kpc}$ ($\chi^2 = 3.85/4$); exact $\gamma=2$ Abel 3D quenched-core ($q_{\rm in}=1$) fit gives $r_q = 41.2\,\mathrm{kpc}$, $q_{\rm out} = 0.188$ ($\chi^2 = 3.11/4$).
- **HI detection-limit completeness (`M_HI = 2.356e5 D^2 F_HI`):** At $D = 25\text{–}40\,\mathrm{Mpc}$, ALFALFA (`0.3 Jy km/s`) gives $\log M_{\rm HI,lim} = 7.65\text{–}8.05$ (depletion depth **`-0.19` to `-0.60 dex`** at $M_* = 10^7\,M_\odot$, i.e. blind even to average unstripped isolated dwarfs, and `+0.45` to `+0.86 dex` at $10^8\,M_\odot$). By contrast, GBT LV (`8 Mpc`, `1 mJy` rms, `50 km/s`) reaches $\log M_{\rm HI,lim} = 6.58$ (`+0.88` to `+1.93 dex`), and Local Group limits reach `2.37` (`+5.08` to `+6.13 dex`).
- **Jones et al. (2024) CGM density sensitivity:** Raising $v_{\max}$ from `275` to `350 km/s` lowers median inferred $\log\rho_{\rm CGM}$ by `-0.165 dex` (`-0.169 dex` from $\langle v^2\rangle$); omitting the DM halo restoring force at $M_* = 10^8\,M_\odot, R_{\rm HI}$ is **`+1.007 dex`**.

---

## Theorem 5 — Symplectic NFW-Orbit Forward Model and Zero-Dep ISO C++17 Cross-Check

Verified in `scripts/prove_theorem_5.py` and `scripts/crosscheck.cpp` (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`, zero warnings; `data/results_t5.json`, `data/crosscheck_results.json`).

1. **Symplectic Velocity-Verlet NFW orbits** (4 benchmark orbits, `nsteps = 20000`):
   - `rp=20.0, ra=200.0`: $v_p = 358.7\,\mathrm{km\,s^{-1}}$, $|\Delta E/E|_{\max} = 4.51\times 10^{-7}$, $|\Delta L/L|_{\max} = 3.06\times 10^{-14}$, $P_{\max} = 6.86\times 10^{-13}\,\mathrm{dyn\,cm^{-2}}$, **$I_{\rm ram} = 5.239\,\mathrm{Gyr}^{-1}$** (impulsive regime $> 3.5$).
   - `rp=48.2, ra=200.0`: $v_p = 284.0\,\mathrm{km\,s^{-1}}$, $I_{\rm ram} = 1.856\,\mathrm{Gyr}^{-1}$.
   - `rp=80.0, ra=200.0`: $v_p = 234.0\,\mathrm{km\,s^{-1}}$, $I_{\rm ram} = 0.894\,\mathrm{Gyr}^{-1}$.
   - `rp=120.0, ra=250.0`: $v_p = 206.8\,\mathrm{km\,s^{-1}}$, $I_{\rm ram} = 0.499\,\mathrm{Gyr}^{-1}$.
2. **Python vs ISO C++17 agreement across all 5 theorems:**
   - NFW $g_{z,\max}$: **`5.55e-17`**
   - Theorem 2 $u=0$ censoring: **`8.88e-16`**
   - Jones+24 45-row Tobit MLE: **`2.69e-10`**
   - Theorem 3 Abel projection: **`2.55e-15`**
   - Velocity-Verlet NFW orbits: **`1.32e-15`**
3. **Deterministic 4096-satellite toy forward-model ensemble and sensitivity ablations (`scripts/crosscheck.cpp`).** Every model choice inside `run_ensemble_cfg` (`SplitMix64(109320261228ULL)`, `n_sat = 4096`) is specified as follows:
   - Stratified stellar mass: `128` bins uniformly spanning $\log_{10}(M_*/M_\odot) \in [6.5, 9.0]$ (`32` satellites per bin).
   - Pre-infall HI mass: Bradford et al. (2015) broken power law for $M_{\rm gas,0}$, with $M_{\rm HI,0} = (M_{\rm gas,0}/1.4)\times 10^{\sigma_0 Z}$, $Z \sim \mathcal{N}(0, 1)$, and $M_{\rm gas,0}$ in the size relation set to $1.4 M_{\rm HI,0}$ after scatter.
   - Disk and halo structure: Bradford et al. (2015) stellar $r_{\rm eff}(M_* + M_{\rm gas,0})$ with $R_* = r_{\rm eff}/1.67834699$; Wang et al. (2016) $R_{\rm HI}(M_{\rm HI,0})$ with $R_g = R_{\rm HI}/2.2$; fiducial SHMR $\log M_{200c} = 10.65 + (\log M_* - 8.0)/2.25$ and Dutton–Macciò (2014) $c_{200c}$.
   - Orbit and ram pressure: log-uniform $r_p \in [15, 160]\,\mathrm{kpc}$, uniform $r_a \in [r_p + 40, 300]\,\mathrm{kpc}$, exact MW NFW host $v_p^2$, Miller & Bregman (2015) $\beta = 0.50$ CGM scaled by $10^{\Delta_{\rm CGM}}$, and inclination factor $\max(0.2, \cos^2\theta)$ with $\cos\theta \sim U(0, 1)$ (including the `0.2` floor).
   - Present radius: $r_{\rm 3D} = r_p + (r_a - r_p)\sin(\frac{\pi}{2} u_1)$ and isotropic projection $D_{\rm proj} = r_{\rm 3D}\sqrt{1 - u_2^2}$, drawn independently of the depletion time below.
   - Instantaneous single-pericenter stripping: `80`-point radial grid on $[0.05, 4.0]\,R_{\rm HI}$ (step $0.05\,R_{\rm HI}$), taking the largest grid radius with $P_{\rm rest}(r) \ge P_{\rm ram}$ (with or without NFW $g_{z,\max}(r)$), yielding $M_{\rm HI,post} = M_{\rm HI,0}\,[1 - (1+z)e^{-z}]$ where $z = r_s/R_g$.
   - **Post-pericenter exponential depletion:** $M_{\rm HI,final} = M_{\rm HI,post}\exp(-t_{\rm since}/2.5\,\mathrm{Gyr})$, with $t_{\rm since} \sim U(0.3, 4.0)\,\mathrm{Gyr}$ drawn independently of orbital phase and radius.
   - **Quenching criterion and mock survey cut:** a satellite is counted as quenched in the baseline runs when $M_{\rm HI,final}/M_* < 0.15$. The all-satellite mean applies a floor $\max(M_{\rm HI,final}, 10^{-4} M_*)$ before taking $\log_{10}(M_{\rm HI}/M_*)$; the ALFALFA-like detected subset imposes $M_{\rm HI,final} \ge 7.238\times 10^7\,M_\odot$ (`0.3 Jy km/s` at `D = 32 Mpc`, no floor).

   Paired-satellite ablations (identical `SplitMix64` RNG stream per satellite across every configuration):

   | Mode | Baseline (`RPS + dep`, `<0.15`) $f_q$ | `RPS off` (`dep only`, `<0.15`) $f_q$ | `dep off` (`RPS only`, `<0.15`) $f_q$ | Alt. thresh (`RPS + dep`, `<1.0`) $f_q$ | Baseline $\langle\log(M_{\rm HI}/M_*)\rangle_{\rm all}$ | Baseline detected-only | Det. frac |
   | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | `baryons_only_no_scatter` | 0.0034 | — | 0.0000 | 0.6787 | -0.123 | -0.066 | 41.7% |
   | `dm_no_scatter` | 0.0000 | 0.0000 | 0.0000 | 0.4341 | +0.041 | +0.076 | 48.1% |
   | `dm_scatter_0p3` | 0.0063 | 0.0034 | 0.0000 | 0.4666 | +0.033 | +0.139 | 47.8% |
   | `dm_scatter_0p5` | 0.0518 | 0.0410 | 0.0059 | 0.4763 | +0.026 | +0.263 | 47.3% |
   | `dm_scatter_0p3_cgm_plus_0p5dex` | 0.0127 | — | 0.0000 | 0.5337 | -0.033 | +0.081 | 44.8% |

   (For `RPS off`, `dm_scatter_0p3_cgm_plus_0p5dex` and `baryons_only_no_scatter` coincide identically with `sigma_0p3` and `sigma_0p0`, respectively.)

   **Revision / withdrawal of prior ensemble conclusions.** Earlier text drew two broad conclusions from the baseline `< 0.15` column alone; **both are hereby withdrawn** because the ablations show they are driven by the hardcoded `exp(-t_since / 2.5 Gyr)` depletion draw and the arbitrary `M_HI/M* < 0.15` threshold:
   - *Withdrawn conclusion (i)* (that the ensemble confirms feedback puffing, clumpy CGM shocks, multiple passages, or group pre-processing are required because single-pericenter RPS leaves almost all satellites gas-bearing): the baseline low $f_q$ is not a pure single-pericenter RPS result and depends strongly on the `M_HI/M* < 0.15` cutoff. With depletion removed, $f_q$ is `0.0000` (`0.30 dex`) and `0.0059` (`0.50 dex`); with threshold `M_HI/M* < 1.0` (and depletion retained), `dm_no_scatter` already yields `43.4%` quenched. (Theorem 1's *analytic* pressure comparison at `48.2 kpc` between $P_{\rm ram}^{\rm NFW+MB15}$ and baryon+NFW $P_{\rm rest}$ stands independently of this toy ensemble.)
   - *Withdrawn conclusion (ii)* (that raising pre-infall scatter from `0.30` to `0.50 dex` produces a `4x` larger fractional jump in $f_q$, `8.2x` vs `2.0x`, than a `+0.5 dex` CGM boost): with RPS switched off entirely (depletion only), $f_q$ at `0.30` and `0.50 dex` scatter already reaches `0.0034` and `0.0410` (vs `0.0063` and `0.0518` with RPS on), showing most of the baseline `< 0.15` jump comes from the random depletion factor pushing the lower tail below `0.15`. With threshold `M_HI/M* < 1.0`, raising scatter (`0.4763 / 0.4666 = 1.021x`) matters **less** than the `+0.5 dex` CGM boost (`0.5337 / 0.4666 = 1.144x`).

   This ensemble is retained strictly as an illustrative toy forward model demonstrating, under the stated assumptions, how left-censoring at `0.3 Jy km/s` (`32 Mpc`) biases detected-only mean $\log_{10}(M_{\rm HI}/M_*)$ upward (by `+0.035` to `+0.237 dex` in the baseline runs).

---

## Primary-Source Audit (`data/audit_report.json`)

Strictly separated into four categories so modelling choices and manual prose checks are never conflated with computed source defects:

- **`checked_by_calculation` (`8` entries: `3` pass, `5` flagged):** numeric/algebraic checks applying formulas to values transcribed from inspected PDFs/HTMLs (or legacy `solve.cpp`); `status` is set by numeric thresholds with zero hardcoded `verified`/`confirmed` booleans and zero string self-comparisons.
- **`textual_discrepancies_manual_reading` (`1` entry):** prose contradiction identified by reading printed PDF/HTML pages (not computed programmatically from source files).
- **`modeling_sensitivity_notes` (`2` entries, not flagged as defects):** modelling choices and illustrative order-of-magnitude comparisons.
- **`manual_reading_only` (`23` entries):** bibliographic record of inspected primary sources.

**Flagged in `checked_by_calculation` (`5`):**
1. **`arXiv:2404.14499v2` (Geha et al. 2024, SAGA IV, Sec. 5.3, p. 16):** prints `0.3 mJy km s^-1` ("roughly the flux limit of the ALFAFA survey"), a **1000x unit typo** for `0.3 Jy km s^-1` ($4.42\times 10^4\text{–}1.13\times 10^5\,M_\odot$ vs $4.42\times 10^7\text{–}1.13\times 10^8\,M_\odot$ at $25\text{–}40\,\mathrm{Mpc}$).
2. **`arXiv:2404.14499v2` (Geha et al. 2024, SAGA IV, Sec. III.3 vs Table A.2):** minor text-vs-table mismatch (`15 ± 7%` in Sec. III.3 vs `0.132 ± 0.048` in Table A.2 at `275.8 kpc`, $0.21\sigma$ apart).
3. **`arXiv:2311.02152v2` (Jones et al. 2024, Sec. 4.2, p. 11):** prints *"below a $\log M_{\rm HI}/M_* = 1$"* (ratio `10`) immediately after *"at approximately a gas fraction of unity"* ($\log M_{\rm HI}/M_* = 0$), a **1.0 dex typo**.
4. **`arXiv:1412.3116v2` (Miller & Bregman 2015, *ApJ* 800, 14, Abstract p. 1 & Table 2):** Abstract drops the `10^-2` multiplier present in Table 2's column header (`1.35 ± 0.24 cm^-3 kpc^{3beta}` vs `10^-2 cm^-3 kpc^{3beta}`, confirmed against Sec. 4.3 p. 9 printing `1.3 × 10^-2`). In addition, Table 2 masses (`3.8e9`, `4.3e10 M_sun`) match $Z^{-1}$ scaling of `0.0135` (`3.80e9`, `4.27e10 M_sun`, `<0.7%`) rather than optically thin emission $I \propto Z n_e^2 \implies n_e \propto Z^{-1/2}$ (`2.08e9`, `2.34e10 M_sun`).
5. **Legacy `solve.cpp` read-only audit:** 8 structural defects identified (disconnected `idx%7` $M_{200}$ vs `idx%8` $M_*$; missing DM restoring force; point-mass $M_{\rm host}=10^{12}\,M_\odot$ inside $r_p$ inflating $v_p^2$ by `2.508x` at `20 kpc`; fixed $M_g = 3 M_*$ omitting scatter, mass slope, and He factor; uniform 3D radial draw; arbitrary $f_{\rm ret} < 0.1$ proxy; unused `M200`/`R200`/`c`; zero survey censoring).

**Passing in `checked_by_calculation` (`3`):** `Karunakaran et al. (2022)` Eq. (2) prefactor (`2.356e5 * 5 * 50 = 5.890e7`, exact); `Bradford et al. (2015)` broken power-law continuity (`0.0104 dex` jump at $10^{8.6}\,M_\odot$); `Geha et al. (2024)` MW 5-satellite draw probability (`0.182` binned vs `0.16` reported).

**Manual-reading textual discrepancy (`1`, not a computed source check):**
- **`arXiv:2210.14237v2` (Greene et al. 2023, ELVES III, Sec. 4.2 vs Fig. 10 caption, p. 13):** prose states *"longer quenching times at smaller radial distance"*, contradicting the next sentence (*"quench more quickly when closer to the host"*), Figure 10's plotted curves, and Figure 10's caption (*"shorter/longer quenching times at smaller/larger projected distance"*). Identified by reading the printed PDF/HTML pages, not by automated text comparison.

**Modelling-sensitivity and context notes (`2`, not flagged as defects):**
- **`arXiv:2311.02152v2` (Jones et al. 2024, Sec. IV.4 Eq. 1) — modelling choice:** pure-baryon Gunn–Gott Eq. (1) and `v_max = 275 km/s` (the SAGA satellite velocity cut) are explicit toy-model choices stated in the paper; adding an NFW DM halo restoring force raises $P_{\rm rest}$ at $R_{\rm HI}$ ($M_* = 10^8\,M_\odot$) by `+1.007 dex`, and raising $v_{\max}$ from `275` to `350 km/s` lowers inferred $\log_{10}\rho_{\rm CGM}$ by `-0.165 dex` (median $v$) or `-0.169 dex` (mean $v^2$).
- **`arXiv:2212.07518v2` (Samuel et al. 2023, Sec. 3.3.1 Eq. 9) — illustrative context:** $I_{\rm ram} \approx 3.5\,\mathrm{Gyr}^{-1}$ is obtained empirically from cosmological simulations with no pulse shape specified in the text. Mapping it onto sample pulse families yields `114.0 Myr` (Gaussian), `142.9 Myr` ($\operatorname{sech}^2$), and `181.9 Myr` ($(1+(t/\tau)^2)^{-2}$), all comparable in order of magnitude to an illustrative `30 kpc / 260 km/s = 112.8 Myr` crossing time.
