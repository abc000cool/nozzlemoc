# Research Guide — from this repository to an arXiv submission

This guide maps the 16-week plan (see the research brief in
`compass_artifact_*.md`) onto the code that now exists, tells you exactly
what to run at each stage, and lists what remains **your** work (reading,
writing, judgment calls, and the arXiv endorsement).

The working title from the brief:

> *"Rao Revisited: A Reproducible Pareto Atlas of Supersonic Nozzle Contours
> via the Method of Characteristics with Compressible Boundary-Layer
> Correction"*

---

## 0. What is already done (weeks 0–11 of the plan, code-wise)

* Repo scaffold, MIT license, `pyproject.toml`, pytest suite (50 tests, all
  passing), CI workflow.
* Planar MOC (Anderson-validated to 0.011%), axisymmetric MOC (validated
  against exact source flow, 2nd order), Sauer startline.
* Sharp-corner axisymmetric MLN designer (**headline result already
  visible**: theta_max ≈ 0.55 nu(Me)/2, i.e. the planar half-turning theorem
  fails quantitatively; plus a genuine stability boundary of the naive
  cancellation design above Me ≈ 2.6 — both are *results*, write them up).
* Sivells-type ideal contour (mass-flow method) + TIC truncation family.
* Rao TOP approximate geometry + direct-MOC analysis (relaxed throat arc,
  documented); full Rao 1958 scaffolded in `contours.rao_optimum_moc`.
* Van Driest II + momentum-integral BL, one-shot design correction and
  self-consistent analysis iteration (converges geometrically).
* Atlas + Pareto extraction + SHA-256-manifested datasets; Sobol UQ.
* SU2 v8.5.0 installed under `tools/SU2/`, three verification cases with
  coarse/medium/fine meshes generated under `cfd_cases/`.

## 1. Week 1 — DO THIS FIRST: arXiv endorsement

arXiv tightened endorsement on 2026-01-21. You need an endorser for
`physics.flu-dyn` **now**, not at submission time.

1. Shortlist authors of recent MOC/nozzle papers (Zocca/NIMOC 2023,
   Silva & Brójo 2024, the SU2-COOL authors, compressible-flow faculty you
   know). arXiv author pages show "Which of these authors are endorsers?".
2. Send ONE courteous paragraph: who you are, one-sentence summary, link to
   this repo once public, ask if they would consider endorsing when the
   draft is ready. Do not mass-email.
3. Fallbacks that bypass endorsement: TechRxiv, engrXiv, Zenodo preprint,
   or direct submission to *AIAA J. Propulsion & Power* / *Aerospace
   Science and Technology*.

## 2. Weeks 1–2 — reading + reproduce the validation suite yourself

* Read Anderson Ch. 11 (4th ed.), Zucrow–Hoffman Vol. 2 Ch. 16–17,
  Rao 1958 (doi:10.2514/8.7324), Sauer NACA TM-1147, Sivells AEDC-TR-78-63.
* Run and understand every script:
  ```
  pytest                       # everything must be green
  cd scripts
  python 01_planar_mln.py
  python 02_convergence.py
  python 03_axisym_mln.py
  python 04_ideal_tic.py
  python 05_bl_correction.py
  ```
* Read `docs/DERIVATIONS.md` — it records the numerical-scheme decisions
  AND the rejected alternatives (reviewers ask about these).
* Get a library copy of Anderson 3rd/4th ed. and extract the full
  hand-worked Ch. 11 coordinate table; add it as a pytest fixture
  (`tests/data/anderson_table.csv`) and a digit-level comparison test.

## 3. Weeks 3–5 — external validation against published contours

The internal validation is done; the paper needs EXTERNAL anchors:

1. **Sivells CONTUR**: build/run `github.com/aldorona/contur` (or
   `noahess/conturpy`) on a matched case; compare wall coordinates with
   `design_ideal` (expect agreement at the ~0.1–1% level; document the
   centerline-prescription difference — ours is a quintic smoothstep,
   Sivells uses matched polynomials; implement his matching if the gap is
   too large — extension point marked in `axisym._centerline_quintic`).
2. **UT Austin TIC** (Baars et al., arXiv:1906.08500): r_t=19.0 mm,
   r_e=117.43 mm, L=350.52 mm, Me=5.58, eps=38. Design with
   `design_ideal(gas, 5.58, ...)`, truncate, scale by r_t, compare.
3. **Cresci WADC-TN-58-300** Mach-8 contour, **Beckwith NACA TN-2711**.
4. Cross-run **YangYunjia/AeroMOC** and
   **xavierdechamps/Nozzle_MOC_supersonic** on a shared case.

Each of these becomes a table row + (optionally) a test marked `@slow`.

**Status (2026-07-17): DONE** — see `scripts/10_external_validation.py`,
`tests/test_external.py` (pytest -m slow), and `data/external_validation.csv`:

* CONTUR built (gfortran, `-std=legacy -fallow-argument-mismatch`) and run
  axisymmetric at Mach 4; design-side wall shapes are NOT point-comparable
  (uniform-exit design is non-unique — state this in the paper), so the
  like-for-like check is analysis mode: our direct MOC through CONTUR's
  inviscid contour reproduces its wall Mach to 0.13% RMS / 0.41% max;
  design exit radii agree to 0.06%.
* UT Austin TIC: the paper (Martelli et al. — the arXiv:1906.08500 DDES
  study of the UT-tested NASA-MSFC nozzle) gives only integral geometry.
  A parent Md=6.5 ideal contour with solved centerline length reproduces
  (r_e, L) exactly; the non-fitted result, stable across parents
  Md=6.3–6.8, is wall Mach ~4.99 at the truncation plane.
* Beckwith NACA TN-2711 Mach-10 nozzle: Table V (phi=0) transcribed to
  `tests/data/naca_tn2711_tableV_phi0.csv` (public domain, provenance in
  header). Exit radius vs quasi-1D: +0.013%; analysis march through the
  tabulated wall recovers M=10.059 vs design 10.068 (-0.09%).
* Cross-codes: AeroMOC is planar-only (axisym unreachable; +2% exit-height
  defect documented); Nozzle_MOC_supersonic's MLN has a slope~angle bug
  (16% area error as shipped); with the bug fixed it agrees with ours to
  0.08%. Both defects are paper ammunition for "open AND tested".
* Cresci WADC-TN-58-300 (optional extra; TN-2711 already fills the
  hypersonic slot): DTIC blocks scripted downloads (persistent 429).
  Manual step: open https://apps.dtic.mil/sti/citations/tr/AD0204213 in a
  browser, download to `external/reports/wadc_tn_58_300.pdf`, then
  transcribe the Mach-8 table like TN-2711. Beckwith TN-3322 (planar
  flow-net tables, `external/reports/`) is a further optional anchor.

## 4. Weeks 6–8 — harden the axisymmetric results

* Increase resolution (`n`, `n_axis`) until the atlas quantities move by
  <0.1%; record the convergence table (the paper's verification section).
* Map the sharp-corner MLN **stability boundary**: for each gamma, find the
  max achievable mean exit Mach (`hit_stability_limit`); this is a novel
  quantified statement about naive cancellation designs.
* Optional (stretch): implement Sivells' exact centerline matching and/or
  Hall's transonic solution (extension points marked in the code).

**Status (2026-07-17): DONE** (stretch items not attempted) — see
`scripts/11_convergence_hardening.py`, `scripts/12_stability_boundary.py`,
`data/hardening_convergence.csv`, `data/stability_boundary.csv`,
`figures/fig09_stability_boundary.png`:

* Convergence: all atlas performance quantities (CF, exit radius,
  eta_div, exit-Mach RMS) move <0.01% per mesh doubling by n=160 /
  n_axis=640. The slow quantity is MLN theta_max, converging first-order
  (matching the documented O(1/n) cancellation closure); MLN Me=2.0
  reaches the <0.1% criterion at n=640. Quote theta_max with the observed
  order and a Richardson limit.
* NEW RESULT — the stability boundary is resolution-dependent: at
  gamma=1.4, Me_max = 2.690/2.529/2.438 at n=40/80/160, and Me=2.4
  (stable at n=320) hits the cap at n>=480 (achieved Me 2.379/2.364 at
  n=480/640). First-order decay toward a finite limit ~2.33. Any quoted
  boundary must state its n; the n=80 gamma-map overstates by ~0.2.
* NEW RESULT — at the boundary, theta_max/(nu(Me)/2) = 0.550 for EVERY
  gamma in [1.15, 1.67] (constant to 3 decimals; same 0.55 ratio as the
  converged-design half-turning failure). The boundary rises with gamma:
  Me_max(n=80) = 2.33 (gamma 1.15) -> 2.73 (gamma 1.67).

## 5. Weeks 9–11 — BL + atlas + UQ at paper quality

```
python scripts/06_atlas.py --full     # Me 2..5, gamma {1.2, 1.4}
python scripts/07_sobol.py --full
```
* Decide the paper's UQ input set (suggested: Me, gamma, truncation, p0,
  r_t, Tw/Taw) and rerun with N >= 1024 base samples.
* Check the BL correction against Sivells' reported delta* levels and
  a flat-plate Van Driest II table (White Ch. 7).
* **Stretch goal**: full Rao 1958 — the implementation plan is in the
  `rao_optimum_moc` docstring. Validate against NASA RP-1104 (gamma=1.2).

**Status (2026-07-18): DONE** (White table + Rao stretch pending):

* `06_atlas.py --full` and `07_sobol.py --full` rerun; datasets/manifest
  and figs 6-7 regenerated. Stock-Sobol ranking as predicted (p0, r_t
  split delta* dominance ~0.42 each on a FIXED design; Me dominates
  length ST=0.80 and CF ST=0.76).
* Paper UQ set implemented in `scripts/13_sobol_paper.py`: the suggested
  6 inputs over the COUPLED design+BL pipeline, N=1024 (8192 evals, 11
  min via (Me,gamma) design caching) -> `data/sobol_paper.csv`, fig10.
  Headline: for delta*_exit IN THROAT-RADIUS UNITS, Me dominates
  (ST=0.79), truncation second (0.30), and p0/r_t drop to ~0.02 — their
  dimensional dominance in the fixed-design study is normalization,
  not physics. dCF: Me 0.51, truncation 0.24, gamma 0.19. Present both
  studies; they answer different questions.
* BL vs Sivells: done via CONTUR's own BL table on the identical Mach-4
  contour/conditions (see section 3 status, item (e)): theta -26%;
  delta* +58% traced entirely to the cooled-wall shape-factor closure
  (H 4.62 vs 2.16 at Tw/Taw~0.36; our adiabatic H(M=4)=7.66 is the
  canonical flat-plate value). Drift-guard test in tests/test_external.py.
  REMAINING (needs the book): White Ch. 7 flat-plate Van Driest II table.

## 6. Weeks 12–13 — CFD verification

SU2 v8.5.0 is installed at `tools/SU2/bin/SU2_CFD.exe`. For each case and
each mesh (c/m/f):

```
cd cfd_cases/mln_me24
..\..\tools\SU2\bin\SU2_CFD.exe case_c.cfg
ren surface_flow.csv surface_flow_c.csv
..\..\tools\SU2\bin\SU2_CFD.exe case_m.cfg
ren surface_flow.csv surface_flow_m.csv
..\..\tools\SU2\bin\SU2_CFD.exe case_f.cfg
ren surface_flow.csv surface_flow_f.csv
cd ..\..
python scripts/09_cfd_post.py cfd_cases/mln_me24
```

Targets (from the brief): wall pressure <1–2%, exit Mach RMS <0.5%,
C_F <1%, plus the Richardson order/GCI table for the SU2 baseline itself.

**Status (2026-07-18): DONE** on macOS (SU2 v8.5.0 macos64 x86_64 build in
`tools/SU2/`, runs under Rosetta; gmsh 4.15.2 in .venv). All 9 runs
converged to rms[Rho] < -11. Wall-pressure RMS vs MOC, c/m/f:

* mln_me24:   2.837 / 2.008 / 1.687 %  (monotone, observed order 1.37,
  Richardson-extrapolated 1.48%) -- REPRODUCES the original Windows
  build-session digits exactly, on regenerated meshes.
* tic70_me30: 0.911 / 0.968 / 1.009 %  (reference-limited ~1% plateau:
  SU2 is converged; the gap is the MOC-reference difference).
* top80_me30: 2.828 / 2.442 / 2.479 %  (~2.5% plateau; reference rests
  on the relaxed-arc march near Sauer validity + wall curvature jump).

Verification pitfalls found and FIXED in 08_cfd_setup.py (paper section
material -- we have before/after data for both):
1. Inlet consistency: prescribing the uniform supersonic inlet at the
   startline axis station over-feeds mass flow when the transonic
   startline is curved -> systematic wall-p offsets of 32% (Rc=1) and
   14% (Rc=2) for the TOP bell. Fix: inlet at the geometric throat
   plane, M=1.05, exactly like the MLN case.
2. Fine-mesh convergence: fixed CFL=1.0 limit-cycles on the TOP fine
   mesh (rms[Rho] ~ -2.4, unconverged output looks plausible but is
   garbage, 311% RMS); CFL adaptation reaches -11. ALWAYS check the
   convergence summary line, not just Exit Success.

Exit-Mach-RMS and C_F targets: not yet extracted (needs volume/history
output rather than surface_flow.csv) -- optional follow-up.
Regression bands: tests/test_cfd_verification.py (pytest -m slow; skips
without the gitignored SU2 outputs).

## 7. Weeks 14–15 — freeze data, paper, DOI

1. Rerun everything from a clean clone; `data/manifest.json` hashes are the
   reproducibility contract.
2. Write the paper from `paper/main.tex` (skeleton + full BibTeX included).
   Figure list and section structure follow the brief.
3. `git tag v1.0.0`, push to GitHub, enable the Zenodo integration
   (sandbox first), mint the concept DOI, cite it in the paper.
4. Re-check (brief Week-12 risk item): has NIMOC/Zocca or Somaroutu
   released code? Adjust the novelty framing if so.

**Status (2026-07-19): DONE except the Zenodo steps (need the owner's
account) and the author's revision of the draft:**

1. Clean-clone freeze PASSED: fresh clone from GitHub, fresh venv,
   fast suite green, scripts 01-13 all reproduce; every dataset is
   value-identical, with byte differences only in `wall_time_s`
   columns and the manifest's `generated_utc`/version stamps. The
   reproducibility contract therefore covers all physical content;
   timing columns are explicitly excluded.
2. `paper/main.tex` fully drafted from the generated results (compiles
   with tectonic). TODOs left in the source: author name/email/ORCID,
   Zenodo DOI. Consider citing NAnand-TUD/open-moc in the intro survey.
3. Tagged v1.0.0. Zenodo (owner account required): log in at
   sandbox.zenodo.org -> GitHub -> flip nozzlemoc ON -> create a
   GitHub release from the v1.0.0 tag -> verify the sandbox record;
   then repeat at zenodo.org, cut release v1.0.1 (or re-release), copy
   the CONCEPT DOI (not the version DOI) into paper/main.tex and
   README, commit, and re-tag.
4. Novelty re-check (2026-07-19): NIMOC remains paper-only (no code
   release found); no new tested open MOC reference implementation.
   Framing unchanged.

## 8. Week 16 — submit

* arXiv `physics.flu-dyn` primary, `physics.comp-ph` cross-list.
* Announce; optionally parallel-submit to AIAA JPP / AST.

---

## Known limitations to state in the paper (already documented in code)

* Sauer startline degrades for throat arcs Rc < ~1 r_t (TOP analyzed with a
  relaxed arc; Hall 1962 is the marked upgrade path).
* Sharp-corner MLN wave-cancellation closure is O(1/n)-consistent, not
  exact, in axisymmetric flow; exit nonuniformity ~1–2% RMS is reported,
  and designs above the stability boundary are flagged, not silently wrong.
* Axis unit process uses the stable paired v/r ratio (first-order at the
  axis); the L'Hopital closure is used only where it is feedback-free
  (prescribed-centerline inverse march). See DERIVATIONS.md for the
  stability analysis that forced this choice.
* BL model: turbulent-only, 1/7-power + Crocco-Busemann, adiabatic or
  isothermal wall; no transition modeling.
* Rao TOP theta_n/theta_e table is an approximate chart digitization
  (user-overridable; MOC analysis supplies actual performance).

## Git / publishing checklist

```
git init && git add -A && git commit -m "nozzlemoc v0.1.0: validated MOC solver + atlas + UQ + CFD pipeline"
# create the GitHub repo yourself, then:
git remote add origin <your-repo-url>
git push -u origin main
```
`tools/` and `cfd_cases/*/[restart|flow]*` are gitignored (binaries/outputs).
