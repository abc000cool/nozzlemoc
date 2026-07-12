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

## 4. Weeks 6–8 — harden the axisymmetric results

* Increase resolution (`n`, `n_axis`) until the atlas quantities move by
  <0.1%; record the convergence table (the paper's verification section).
* Map the sharp-corner MLN **stability boundary**: for each gamma, find the
  max achievable mean exit Mach (`hit_stability_limit`); this is a novel
  quantified statement about naive cancellation designs.
* Optional (stretch): implement Sivells' exact centerline matching and/or
  Hall's transonic solution (extension points marked in the code).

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

## 7. Weeks 14–15 — freeze data, paper, DOI

1. Rerun everything from a clean clone; `data/manifest.json` hashes are the
   reproducibility contract.
2. Write the paper from `paper/main.tex` (skeleton + full BibTeX included).
   Figure list and section structure follow the brief.
3. `git tag v1.0.0`, push to GitHub, enable the Zenodo integration
   (sandbox first), mint the concept DOI, cite it in the paper.
4. Re-check (brief Week-12 risk item): has NIMOC/Zocca or Somaroutu
   released code? Adjust the novelty framing if so.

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
