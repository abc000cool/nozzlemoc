# Mathematical derivations and numerical-scheme decisions

This file records the mathematics implemented in `nozzlemoc` and — equally
important for the paper's reviewers — the numerical alternatives that were
tested and REJECTED, with the observed failure modes.

## 1. Characteristic formulation (velocity-component form)

Steady irrotational axisymmetric flow of a calorically perfect gas
(x axial, r radial, u, v velocity components, delta = 1 axisymmetric /
0 planar):

    (a^2-u^2) u_x + (a^2-v^2) v_r - u v (u_r + v_x) + delta a^2 v/r = 0
    u_r - v_x = 0

Writing the system as A W_x + B W_r = C with W = (u, v), the characteristic
slopes solve det(B - lambda A) = 0:

    (a^2-u^2) lambda^2 + 2 u v lambda + (a^2-v^2) = 0
    => lambda_pm = tan(theta +/- mu),  mu = asin(1/M).

The left eigenvector l^T (B - lambda A) = 0 gives the compatibility
relation along dr/dx = lambda:

    (a^2-u^2) du - [2 u v + lambda (a^2-u^2)] dv + delta a^2 (v/r) dx = 0.

Planar check (delta = 0, theta = 0): along C+ (lambda = tan mu) this gives
dv/du = cot(mu) = sqrt(M^2-1), i.e. d(theta) = d(nu): the Riemann invariant
K+ = theta - nu is constant, as required; similarly K- = theta + nu on C-.

Nondimensionalization: lengths by r_t, velocity by the critical speed a*,
density by rho0, pressure by rho0 a*^2. Then a^2 = (gamma+1)/2 -
(gamma-1)/2 V^2 and p0_bar = (gamma+1)/(2 gamma).

## 2. Discretization: averaged-coefficient predictor-corrector

Every unit process replaces differentials by finite differences with
coefficients evaluated at the arithmetic mean of the endpoint states and
iterates to a fixed point (modified Euler; second-order). Point positions
come from straight-segment intersections with mean direction angles,
computed in slope-safe parametric form (no tan() blowups).

**Verification**: exact spherical source flow (A/A* = (R/R*)^2) and planar
line-source flow (A/A* = R/R*) are exact solutions of the full potential
equations; single-step probes show O(h^3) local error for interior points
and the marching engines show global second order (fig02).

## 3. The v/r source term near the axis — stability analysis

The source integral over a characteristic segment requires a mean of v/r.

* **Paired (r-weighted) ratio** (vk + v4)/(rk + r4) — IMPLEMENTED. Bounded
  and damped: near the axis it degenerates gracefully to the one-sided
  value v1/r1 (formally first-order at axis segments) and never divides by
  a small radius.
* **Arithmetic mean of endpoint ratios** 0.5 (v1/r1 + v4/r4) — REJECTED for
  general use: near the axis, truncation noise e in v produces source-term
  noise e/r; in space marching this feedback amplified errors by x5-15 per
  step (verified against source flow) and destroyed the solution.
* **L'Hopital closure at axis points**, (dv/dr)|axis =
  (u^2-a^2)/(2a^2) du/dx, with du/dx from backward differences of previous
  axis points — REJECTED at reflection points: the cross-step derivative
  feedback destabilizes the march the same way. It IS used (safely) in the
  inverse-marching designer, where du/dx comes analytically from the
  PRESCRIBED centerline distribution and therefore carries no feedback.

Consequence: axis reflection points are locally first-order; the global
marches remain second-order-dominated at practical resolutions (fig02).

## 4. Axis reflection

An axis point is reached by the C- from the nearest off-axis point and
carries v = 0, r = 0 by symmetry. The mirror-image trick (reflecting the
donor point) reproduces the same update algebraically and was not retained.

## 5. Direct analysis march: Hartree grid scheme

Characteristic-mesh space marching (fronts made of C+/C- nodes) degrades
structurally for long nozzles: the near-axis cell coarsens (or collapses)
as C- feet are consumed at the axis. `march_direct` therefore uses the
classical Hartree semi-characteristic scheme: data lives on vertical lines
with a proportional radial grid r_j = eta_j r_w(x); each new point traces
its two characteristics back to the previous line (quadratic Lagrange
interpolation) and solves the two compatibility relations; the step obeys a
CFL-like domain-of-dependence limit. Uniform resolution at any length;
verified second-order against source flow with a conical-streamline wall.

## 6. Sharp-corner axisymmetric MLN (design)

Kernel (Goursat): the leading fan characteristic is straight and carries
the uniform post-epsilon corner state (the upstream sonic flow is parallel,
so crossing C+ carry v = 0 and the invariants are unchanged along it);
it is discretized with m points. Each subsequent fan characteristic is
marched point-by-point against the previous one — all segments span one
cell. At the corner nu_i = theta_i (locally planar Prandtl-Meyer).

Cancellation region: successive C- lines are emitted from design wall
points. Wall closure: theta_wall = theta of the incoming C+ point (exact in
planar flow; O(1/n)-consistent in axisymmetric flow because the incoming
point approaches the wall as the mesh refines).

Two structural safeguards:
* tail points whose cell collapses (consecutive characteristics merging
  near the axis) are dropped — wall-anchored indexing makes this safe;
* near the lip the residual waves vanish and neighboring characteristics
  become parallel; the march terminates gracefully once the wall is nearly
  horizontal.

**Physics found**: (i) the converged theta_max is ~0.55 nu(Me)/2 — the
planar half-turning theorem fails quantitatively (axis focusing of the
reflected expansion); (ii) the naive cancellation design has a genuine
stability boundary: above Me ~ 2.6 (gamma = 1.4, n = 50) compressions focus
and the mesh folds before the mass-mean exit Mach reaches the target; the
designer returns the best stable design with `hit_stability_limit = True`.
This is consistent with why practical high-Mach nozzles use the
radial-flow + straightening (Foelsch/Sivells) architecture instead.

## 7. Sivells-type ideal contour (mass-flow method)

Centerline M(x) is prescribed: a quintic smoothstep from M0 = 1.15 (placed
at the Sauer station) to Me at x_uniform with zero slope and curvature at
both ends (monotone by construction; slope-matched Sivells polynomials are
a marked extension). The mesh marches OUTWARD from the axis by inverse
interior points (formally ill-posed but the classical method — CONTUR does
exactly this — and benign for smooth prescriptions). The wall is located on
each left-running characteristic where the accumulated mass flux

    mdot = 2 pi INT r rho (u dr - v dx)

equals the choked throat flow pi rho*. The wall-slope-vs-flow-angle
consistency check (streamline property) comes out at ~3e-4 rad, exit radius
within 0.03% of quasi-1D, C_F within 0.01% — the strongest internal
validation in the package.

## 8. Sauer transonic startline

    ub = alpha x + (gamma+1)/4 alpha^2 r^2
    vb = (gamma+1)/2 alpha^2 x r + (gamma+1)^2/16 alpha^3 r^3
    alpha = sqrt(2 / ((gamma+1) Rc)),  x_throat = -(gamma+1) alpha / 8

satisfies the transonic small-disturbance equation and irrotationality
exactly (tests verify by finite differences), with the wall-curvature
condition dvb/dx|throat = 1/Rc fixing alpha. Validity degrades for
Rc < ~1 r_t — hence the TOP bells are ANALYZED with a relaxed Rc = 1 throat
arc (geometry parameter `Rc_throat`), and Hall (1962) is the documented
upgrade path.

## 9. Boundary layer

Momentum integral for a body of revolution:

    d(theta)/ds + theta [ (2+H-Me^2)/ue due/ds + (1/rw) drw/ds ] = Cf/2

* Cf: Van Driest II in Hopkins-Inouye form with the Karman-Schoenherr
  incompressible correlation (exact incompressible limit verified).
* H = delta*/theta by direct quadrature of a 1/7-power velocity profile
  with a Crocco-Busemann temperature profile (H -> 9/7 at M -> 0; the
  quadrature substitutes eta = t^7 to remove the wall singularity).
* Design mode: physical wall = inviscid contour + delta* along the local
  normal (Sivells' practice). Analysis mode: effective contour = physical
  wall - delta*, re-marched to a fixed point (converges geometrically,
  ratio ~0.4/iteration).

## 10. Performance integrals

Any polyline of solution points spanning axis -> lip is a valid control
surface; the marching schemes produce them natively (terminal
characteristics or exit-plane lines), avoiding field interpolation:

    mdot = 2 pi INT r rho (u dr - v dx)
    F    = 2 pi INT r [ rho u (u dr - v dx) + (p - pa) dr ],  C_F = F/(p0 A*)

Running the thrust integral along each characteristic line yields the C_F
of every truncated nozzle in a single design pass (the TIC family curve).

## 11. SU2 verification arrangement

Euler, axisymmetric, JST + implicit, structured quad meshes from gmsh
(c/m/f refinements for Richardson/GCI). The SU2 inlet is uniform, so the
domain starts where the MOC flow is nearly uniform: the sonic throat plane
(M_in = 1.05) for the sharp-corner MLN — SU2 resolves the corner fan
itself — or the Sauer station (M_in = 1.15) for smooth-throat contours.
The first ~0.6 r_t after the inlet (adjustment region) is excluded from
wall-pressure comparisons. Coarse-mesh smoke test: wall-pressure RMS 2.9%
at 100x30 (part of which is the uniform-inlet approximation); the m/f
meshes and the profile-inlet upgrade are the week-12 work items.
