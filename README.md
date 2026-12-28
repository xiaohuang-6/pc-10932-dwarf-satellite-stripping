# PC-10932 — Gas Stripping and Quenching of Dwarf Satellites in Milky Way Analogs (Partial Result)

Strictly scoped **partial result** for OpenRSI Physics Commons problem [`PC-10932`](https://openrsi.foundation/openrsi-physics/#commons/p/PC-10932).

## Contents

- `proof.md` — Complete derivation, tables, and honest scoping of Theorems 1–5 and primary-source audit.
- `scripts/prove_theorem_1.py` — SymPy + 80-dps Arb (120-dps internal root certification) multi-component RPS with NFW/Plummer/isothermal dark-matter restoring forces and exact host NFW pericenters.
- `scripts/prove_theorem_2.py` — SymPy + 80-dps `mpmath` pre-infall scatter, truncated-normal inverse Mills bias, Fisher information gain, excess-risk attribution, and left-censored Tobit reanalysis of Jones et al. (2024) Table 2 (`23` detections, `22` upper limits).
- `scripts/prove_theorem_3.py` — SymPy + 80-dps `mpmath` Abel 3D-to-2D projection inversion, cylindrical interloper dilution, illustrative pulse-width scaling for Samuel et al. (2023) `I_ram = 3.5 Gyr^-1`, and SatGen estimator bias.
- `scripts/prove_theorem_4.py` — Primary-source empirical synthesis of SAGA IV Tables A.1 & A.2, ELVES-Field `4/15` baseline, HI flux-limit completeness depths, and Jones et al. (2024) CGM sensitivity.
- `scripts/prove_theorem_5.py` — SymPy/Velocity-Verlet reference orbits and orchestrator compiling/running the independent zero-dependency ISO C++17 cross-check (`-std=c++17 -O2 -Wall -Wextra -Werror`).
- `scripts/crosscheck.cpp` — Zero-dependency ISO C++17 cross-check across Theorems 1–3, 5, plus a deterministic 4096-satellite toy forward-model ensemble (including `exp(-t_since / 2.5 Gyr)` depletion with `t_since ~ U(0.3, 4.0) Gyr`, baseline `M_HI/M* < 0.15` quenching threshold, and paired `no_rps` / `no_depletion` / `M_HI/M* < 1.0` sensitivity ablations).
- `scripts/audit_literature.py` — Primary-source audit separating `8` `checked_by_calculation` entries (`3` pass, `5` flagged; arithmetic/algebraic checks on transcribed values, zero hardcoded booleans), `1` `textual_discrepancies_manual_reading` entry (ELVES III), `2` `modeling_sensitivity_notes` (Jones et al. 2024 Eq. 1 toy model and Samuel et al. 2023 illustrative pulse widths, neither flagged), and `23` `manual_reading_only` entries.
- `scripts/check_all.py` — Master verification + `31`-test adversarial math/code/audit/manifest tamper suite (`29` when manifest absent).
- `scripts/build_manifest.py` — Deterministic SHA-256 `manifest.json` generator.
- `data/` — Deterministic JSON outputs (`results_t1..t5.json`, `crosscheck_results.json`, `audit_report.json`, and `jones2024_table2.json` from `arXiv:2311.02152v2`, CC BY 4.0).
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log.
- `log.md` — Chronological verification and bug-catch log.
- `verify.sh` — Single-command verification entrypoint (refuses `PYTHONOPTIMIZE` / `python3 -O`).

## Reproduce

```bash
./verify.sh
```

To recompute all theorems, C++17 cross-checks, and the primary-source audit from scratch:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/check_all.py --recompute
```

Requirements: Python 3.10+ with `sympy`, `python-flint`, `mpmath`, `numpy`, `scipy`, and `g++` supporting `-std=c++17`.
