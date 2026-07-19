# nozzlemoc

**Reproducible planar & axisymmetric Method-of-Characteristics supersonic
nozzle design** with compressible boundary-layer displacement correction, a
contour-family Pareto atlas, Sobol global sensitivity analysis, and an SU2
Euler cross-verification pipeline.

> Research framing: *"Despite MOC being a textbook subject, no open, tested,
> MIT-licensed reference implementation exists that validates against the
> Anderson tabulated benchmarks, integrates a rigorous compressible
> boundary-layer displacement correction, and publishes a Pareto atlas with
> formally quantified uncertainty."* This repository is that implementation.
> See `RESEARCH_GUIDE.md` for the full paper plan.

## What is implemented

| Module | Content |
|---|---|
| `nozzlemoc.thermo` | Prandtl-Meyer (+ Newton inverse), Mach angle, isentropic ratios, area-Mach, quasi-1D C_F |
| `nozzlemoc.unit_process` | Planar (`delta=0`) and axisymmetric (`delta=1`) characteristic unit processes in Zucrow-Hoffman (u,v) form: interior, axis, wall (analysis + design), inverse-marching |
| `nozzlemoc.startline` | Sauer (1947) transonic initial-value line |
| `nozzlemoc.planar_mln` | Anderson Ch. 11 sharp-corner planar MLN (exact Riemann invariants) |
| `nozzlemoc.axisym` | Direct (Hartree grid) analysis march; sharp-corner axisymmetric MLN design (theta_max secant iteration); Sivells-type ideal contour from a prescribed centerline via mass-flow wall construction (TIC parent) |
| `nozzlemoc.contours` | Rao TOP (parabolic-bell) geometry, conical reference, full-Rao (1958) control-surface scaffold |
| `nozzlemoc.bl` | Van Driest II (Hopkins-Inouye) + Karman-Schoenherr skin friction, Crocco-Busemann shape factor, axisymmetric momentum integral, delta* design correction and self-consistent analysis iteration |
| `nozzlemoc.performance` | Control-surface mass flow / thrust / C_F, exit-uniformity metrics |
| `nozzlemoc.atlas` | Contour-family sweep + Pareto front extraction |
| `nozzlemoc.uq` | Self-contained Sobol indices (Saltelli sampling, Jansen estimators, bootstrap CIs) |
| `nozzlemoc.dataio` | CSV/HDF5 dataset writing with SHA-256 manifest |
| `nozzlemoc.cfd` | gmsh structured meshing -> .su2, SU2 Euler config generation, Richardson/GCI post-processing |

## Validation status (all enforced by `pytest`)

* Planar MLN: theta_max = 18.373 deg at Me=2.4 (Anderson: 18.375);
  y_e/y_t = 2.4028 vs A/A* = 2.4031 (0.011%); the A/A* = 3 case recovers
  Me = 2.6374.
* Axisymmetric unit processes verified against **exact spherical source
  flow** (second-order convergence) and exact planar line-source flow.
* Sivells-type ideal contour: exit radius within 0.03% of quasi-1D,
  exit Mach RMS ~3e-3, C_F matches quasi-1D to 4 decimals, wall is a
  streamline to 0.0007 rad.
* Sharp-corner axisymmetric MLN: mass conservation across the terminal
  characteristic to <2%; converged theta_max ~ 0.55 nu(Me)/2 — the planar
  half-turning theorem quantitatively fails in axisymmetric flow.
* Van Driest II reduces to Karman-Schoenherr at M->0; H -> 9/7 (1/7-power);
  Sobol implementation reproduces the analytic Ishigami indices.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows; source .venv/bin/activate elsewhere
pip install -e .[hdf5,cfd,dev]
pytest                            # ~2 min, all green expected
```

## Quick start

```python
from nozzlemoc.thermo import Gas
from nozzlemoc.axisym import design_mln_sharp, design_ideal

gas = Gas(1.4)
mln = design_mln_sharp(gas, Me=2.4, n=50)     # seconds
print(mln.theta_max, mln.cf_vacuum, mln.exit_metrics)

ideal = design_ideal(gas, Me=3.0, n_axis=320) # TIC parent
x, r, cf, Mw = ideal.truncate(0.7)            # 70% TIC
```

Reproduce every figure and dataset:

```bash
cd scripts
python 01_planar_mln.py      # Anderson validation + mesh figure
python 02_convergence.py     # grid-convergence studies
python 03_axisym_mln.py      # half-turning-theorem failure (headline result)
python 04_ideal_tic.py       # ideal/TIC family
python 05_bl_correction.py   # delta* correction + self-consistent iteration
python 06_atlas.py [--full]  # Pareto atlas -> data/ (CSV+HDF5+manifest)
python 07_sobol.py [--full]  # Sobol sensitivity indices
python 08_cfd_setup.py       # SU2 meshes + configs -> cfd_cases/
python 09_cfd_post.py cfd_cases/mln_me24   # after running SU2
```

## Conventions

Nondimensional units throughout the solver core: lengths by throat radius
r_t, velocities by the critical speed a*, density by stagnation rho_0,
pressure by rho_0 a*^2 (so p0_bar = (gamma+1)/(2 gamma)). All angles in
radians internally.

## Documentation

* `RESEARCH_GUIDE.md` — the 16-week plan mapped to concrete commands,
  arXiv endorsement strategy, remaining work items.
* `docs/DERIVATIONS.md` — the mathematical derivations and numerical-scheme
  decisions (including the rejected alternatives and why).
* `paper/` — LaTeX skeleton + complete BibTeX reference list.

## Citation

Archived releases: concept DOI
[10.5281/zenodo.21438122](https://doi.org/10.5281/zenodo.21438122)
(always resolves to the latest version; v1.0.0 is
[10.5281/zenodo.21438123](https://doi.org/10.5281/zenodo.21438123)).

## License

MIT (see `LICENSE`).
