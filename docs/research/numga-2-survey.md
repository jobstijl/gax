# numga 2.0: what changed since the ports' pin (Phase 16, WP1)

The ports in `examples/numga` were numga's examples as of `35797de` (2026-10-31). This survey
compares that revision with numga `6e6dbaa4` (`v2.0.0-54`, 2026-12-01, 390 commits later), the
revision every later work package of Phase 16 refers to. Nothing in gax changed by it, except
the fixtures of section 3.

Contents: (1) the oracle and upstream's own tests; (2) the units, counted; (3) the fixtures;
(4) the pairings, run at both revisions; (5) the library, change by change; (6) the examples
that changed; (7) the new examples; (8) the gax features the ports need.

## 1. The oracle

* **Environments.** `target/numga-venv-6e6dbaa4` (Python 3.14.7; numga 2.0.0 from the clone at
  `6e6dbaa4`, numpy 2.5.5, jax 0.12.1, scipy 1.18.1, matplotlib 3.11.2, pytest 9.2.0, and
  numga's own `examples` extra: wgpu 0.33.0, pillow 13.0.0) and `target/numga-venv-35797de`
  (the same without the extra, numga from a worktree at the old pin) for runs at both
  revisions. numga's renderer is out of the phase's scope, but upstream merged its tests into
  one function per topic that ends by drawing through `numga.wgsl`: without `wgpu` 186 of the
  627 example tests fail at `import wgpu`, each after its numeric assertions or before them.
* **Upstream's tests, once.** `tests/conftest.py` refuses a run of more than 200 tests (the
  whole suite is upstream's own sweep before a push, through a pool of jobs), so the baseline
  ran file by file: `python -m pytest tests/examples/<area>/test_<name>.py -k 'not notebook'`,
  191 files, three at a time under a 10 GB cap. The result is in section 1.1.
* **Scripts.** The fixture scripts in `docs/research/experiments/` take the revision from
  `NUMGA_REV` and run from the repository's root. New: `numga_pairings.py` (section 4).

### 1.1 Upstream's example tests at `6e6dbaa4`

| | files | tests |
|---|---|---|
| passed | 190 | 632 |
| failed | 0 | 0 |
| not finished in 40 minutes | 1 (`math/test_e8.py`) | 1 (`test_e8_root_system_planes_and_renderers`: its numeric part passed in the first run, in 8 s, before `import wgpu` failed) |
| deselected (`-k 'not notebook'`) | | 2 |

Every numeric assertion upstream makes of its examples at `6e6dbaa4` holds on this machine.
The drawing dominates the time: 5 650 s over the 191 files, of which `quantum/test_affine_toda.py`
took 2 246 s and `test_e8.py` its 2 400 s limit, both in their drawing step (in the first run,
without the renderer, the same files took 4 s and 8 s). The next slowest are
`thermodynamics/test_snowflake.py` (84 s), `relativity/test_kerr_coframe.py` (50 s),
`mechanics/test_articulated.py` (22 s). The per-file logs are not kept in the repository.

## 2. The units, counted

An example unit is a directory `examples/<area>/<name>/` (or one of a few single files). At
the pin there are 169, at the head 191: 168 are in both (one of them renamed), 23 are new, and
1 is gone.

* **New (23).** electromagnetism `dynamo`, `induced_charge`, `josephson`,
  `magnetic_materials`, `superconductor`; fluids `convection`, `electrokinetics`,
  `liquid_crystals`, `mhd_sphere`, `saltfingers`, `superfluid`; mechanics `articulated`;
  orientation `spinning_wheel`; quantum `condensate`, `skyrmions`; relativity
  `gravitational_waves`; thermodynamics `flame`, `magnetotransport`, `paramagnetic_salt`,
  `rubber_band`, `semiconductor_devices`, `snowflake`, `thermocouple`. Section 7.
* **Renamed (1).** `mechanics/tippe_top` is `mechanics/hollow_top` (`91719503`).
* **Gone (1).** `util/wgsl`: the dialect is the package `numga.wgsl`.
* **Areas.** At the pin the areas were already upstream's of today (`estimation`, `cyclides`
  in `quadrics`, `qem`, `skinning` and `surface_curvature` in `surfaces`, `jeffery`,
  `vortices` and `wing` in `fluids`): the ports kept older names, nothing moved since.
* **By area, in both revisions:** mechanics 32, math 19, surfaces 19, quantum 13, relativity
  13, quadrics 12, electromagnetism 11, fluids 11, geometry 9, thermodynamics 9, optics 8,
  estimation 6, orientation 6.

## 3. The fixtures, refreshed at `6e6dbaa4`

| fixture | from | moved? | by |
|---|---|---|---|
| `numga_pga2d.txt` | `numga_fixtures.py` | no: the same bits | |
| `numga_pga3d.txt` | `numga_fixtures.py` | `vee` and `dual` negated, on every line; `gp`, `wedge`, `dot`, `commutator`, `reverse` the same bits | numga `93c2ae3` (2026-10, before the old pin): PGA3D's generators became `w x y z`, so its pseudoscalar is `w∧x∧y∧z`, gax's `e0123` |
| `numga_fields.txt` | `numga_fields.py` | the numbers no; the labels of the kernels now name orientations (`extrinsic scalar <- extrinsic vector[4]`) | the type's printed form, numga 2.0.0 |
| `numga_derivatives.txt` | `numga_derivatives.py` | within `4.4e-16` (six of fourteen lines differ in the last bit or two); labels as above | jax 0.12.1 for the old venv's version |

The PGA fixtures had been written from numga `71779db` and never refreshed: the test carried a
factor `σ = −1` on PGA3D's `vee` and `dual` for an orientation numga dropped in October. The
script's own map of numga's blades onto gax's assumed the order `x y z w` and produced wrong
fixtures at the head; it now reads the generators' names from the algebra. With the refreshed
file the factor is gone: gax's regressive product and complement are numga's in PGA3D, bit for
bit on these inputs (`tests/numga_fixtures.rs`).

## 4. The pairings, at both revisions

`docs/research/experiments/numga_pairings.py`, run in both environments: for seven algebras
(VGA2D, PGA2D, VGA3D, PGA3D, STA, a 4D algebra `x+y+n+m-`, 5D Euclidean space), every grade
and both orientations, the same random numbers at both revisions. What moved between `35797de`
and `6e6dbaa4` (`+` unchanged, `−` negated, per grade `k = 0 … n`):

| quantity | where it moved | how |
|---|---|---|
| an element made from a gradient: `slope.adjugate()(unit antiscalar)` for a form `slope: Scalar+ <- K` | `K` extrinsic, in the even-dimensional algebras (VGA2D, PGA3D, STA, the 4D one) | `(−1)ᵏ`: `+ − +` in 2D, `+ − + − +` in 4D |
| the same, `K` intrinsic; any `K` in odd dimensions (PGA2D, VGA3D, 5D) | nowhere | |
| `A.adjugate()` of a map of a kind into itself, either orientation | nowhere | both sides carry the same sign |
| `a.dot(b)`, both extrinsic | nowhere | |
| `a.dot(b)`, both intrinsic | STA and the 4D algebra `+ + + −`: negated on every grade. PGA2D and PGA3D: another quantity (the dot of the complements, which sees the blades holding `w` where the old one saw the others: an intrinsic pseudoscalar has a dot now and an intrinsic scalar none, the reverse of before, and the grades between give other numbers). VGA2D, VGA3D, 5D: unchanged | `dot` of intrinsic values is now the dot of their duals (`e51d487f`) |
| `form.trace(1, 2)` of a form over a kind `K` and its complement | `K` intrinsic of odd grade with an extrinsic complement, in even dimensions: negated | the pairing is read with the extrinsic factor first (`4e5f35cc`) |
| the same with an intrinsic complement, or `K` extrinsic | nowhere | |

**Verdict on H3, first half: confirmed.** The element made from a gradient by `.adjugate()`
is `(−1)ᵏ` times what it was for an extrinsic kind of grade `k` in an even-dimensional
algebra, and nothing else, as ADR-066 derived from upstream's documented swap rule. The two
places the brief names: `camera_fit` takes the gradient of its misfit with respect to a PGA3D
bivector (`slope: Scalar+ <- Bivector+`, `k = 2`), so its element does not move; the hanging
chain exists upstream as a notebook only (no `core.py`, no test), at both revisions.

The second half of H3 (no port's number moves for another reason of the pairings) is decided
in section 5 from the callers: the table above shows two further reasons a number can move,
`dot` on intrinsic values and `trace(1, 2)` with an intrinsic first input.

## 5. The library, change by change

Every commit of `35797de..6e6dbaa4` that touches `numga/` was read (rendering and WGSL apart)
and set against gax's sources. The full table (24 rows, with numga's code, gax's code, the ADR
touched) and the per-call classification of the callers are in
[numga-2-survey/library.md](numga-2-survey/library.md) and
[numga-2-survey/library-callers.md](numga-2-survey/library-callers.md). The verdicts:

| change in numga | gax today | decision |
|---|---|---|
| `adjugate` and `trace(1, 2)` read a pairing with its extrinsic factor first (`4e5f35cc`) | the complement on the left, the pin's rule (`Complement::PAIRS`) | **take** (WP3): the adjugate becomes an involution in every dimension, a positive form pulls back to a positive one |
| `dot` by orientation: of intrinsic operands, the dot of their duals; mixed orientations refused (`e51d487f`) | `metric`: `⟨a ~b⟩₀` whatever the orientations | **keep `metric`**; numga kept the same form as `scalar_product(b.reverse())`, and `norm`, `contract`, law S stand on it. The mapping goes into guide §17 and ADR-009 |
| `antinorm` (`f75cc557`): the size by that `dot`; a point's bulk, a direction's length | `ideal_norm` on PGA points and directions only | **take** as a generated method on every kind (`antinorm`, `antinorm_squared`), `ideal_norm` kept and tied to it by a law |
| the algebra-free `Topology` with `chains`, `loops`, `grid`, `torus`, `rings`, `product`, `cone`, `border`, `subset`, `off` | `Topology<N>` without those constructors and operators | **take** those the examples use, in numga's vertex and simplex order (fixtures match only on the same lists) |
| `Cubical`, `MultiChain`, `ChainMap` | nothing | not now: no example uses them (0 of 191 units) |
| `to_dense` on a sparse map; a field of maps acting as its diagonal on a sparse map; `derive.touching`/`without`; `antidot` and `nullspace(weight)` (both added and withdrawn) | explicit forms exist (`SparseMap::eigh_all`, `BlockMap`, `from_diagonal`) | not taken |
| interned algebras, types without strings, the site-by-site solve, plain-number sparse cells, kept factorizations, `where` with a plain zero, a number scaling a sparse map on either side, the sandwich refusing a versor type of both parities, correlations in `eigh` | all present in another form (types, `Field::map` with `solve`, `SparseLu`/`BlockLu` kept by the caller, `select_lt`, generated `>>` for one parity only) | has |

**What the pairing decision moves in gax** (H3, second half). 89 calls of `adjugate` and
`trace_inputs` in the ports were classified by the types in the code: 75 are unchanged
(an odd dimension, or no extrinsic odd-grade side) and 14 are negated, each a whole map, in
seven files of five ports: `electromagnetism_fresnel` (2; numga's head asserts the same),
`relativity_moving_mirror` (1: the wave operator), `surfaces_dirac_kahler` (4),
`surfaces_regge_calculus` (3, and one test's sign), `surfaces_whitney_forms` (4, and an energy
assertion that loses its minus sign). In the surfaces ports the negated conductances pass
through a solve that accepts either sign, so their results hold. In `crates/`, two assertions
of `tests/adjugate.rs` (`adjugate` twice is now the map, not its negative) and laws F and G
restated. The second reason a number can move, `dot` on intrinsic values, moves nothing in gax
because gax keeps `metric`; the ports whose upstream now calls `dot` on intrinsic values are
in section 6 under F.

**H3, verdict: confirmed with one addition.** The gradient-to-element relation changes by
`(−1)ᵏ` for extrinsic kinds in even dimensions and nowhere else (section 4), and no port's
number moves for another reason of the pairings; the addition is the trace of two inputs,
which changes on the same condition (intrinsic first input, even dimension) and has no caller
in an even-dimensional port.

**The stock shapes** are not in numga's library but in `examples/util/shapes.py`; 38 units
call them. Those built by a listing or by `Simplicial`'s constructors (`disk`, `torus`, `box`,
`flat_torus`, `ball` apart from its sphere) are reproduced by porting the constructors in
numga's order. Those that pass through scipy (`sphere`, `delaunay`, `convex_boundary`, the
polytopes, the three Delaunay disks) have Qhull's face order: a port matches them per vertex
or per face only by reading the mesh from a fixture, and otherwise compares quantities that
do not depend on the order.

## 6. The examples that changed

Every one of the 168 units was read at both revisions (its tests, `core.py`, `scenarios.py`
and other modules that are not drawing) and given letters: **N** names, types, docstrings and
structure only; **S** a scenario changed (a parameter, a size, a scene added or removed); **C**
a check changed (added, dropped, tightened, loosened); **F** the formulation changed (another
algorithm, convention, algebra or product for the same quantity). Then its port was read for
what it would have to do: `none`, `rename`, `test` (assertions to add or retune),
`scenario`, `rewrite`. The details per unit, with the old and new values, are in
[numga-2-survey/](numga-2-survey/), one file per group of areas; the table below has a line
each.

| | units |
|---|---|
| N only | 9 |
| C, a check changed | 155 |
| S, a scenario changed | 77 (in about half of them only the sizes the tests run on) |
| F, the formulation changed | 31 (in about two thirds the rewrite gives the same numbers) |
| S or F | 94 |

| port impact | units |
|---|---|
| none | 115 |
| rename only | 2 (`hollow_top`, `hubbard_dimer`) |
| test | 32 (about half of them optional: a fact upstream now asserts that the port lacks) |
| scenario | 8 |
| rewrite | 11 (large: `photoelasticity`; the others one function or optional) |

**Verdict on H1: refuted as written, confirmed in what it was for.** H1 said that at most a
third of the units changed what they compute, a scenario, a check or a formulation. 159 of
168 did, because the sweep rewrote the tests of nearly every unit: upstream merged its test
functions, moved many mathematical checks from the tests into `scenarios.main()` (which
pytest does not run) or dropped them, shrank the sizes the tests run on, and loosened
tolerances by one to three orders. The ports carry the pin's checks at the pin's sizes and
tolerances, and almost every one of those still holds of the head's code: 117 ports (70 %)
need nothing or a name, 51 (30 %) have work, and in a dozen of those the work is a formulation.

What cuts across the units:

* **Upstream's tests became coverage tests.** Value tests were dropped or reduced to smoke
  tests in, among others, `eddy_brake` (ten tests), `electrostriction` (five), `vortices`
  (five of six), `eigen_fluids` (both: the sphere's spectrum is checked nowhere now),
  `specular_caustics` (all four), the eight thermodynamics units (seven have no assertion
  left in pytest; `state_space`, `heat_cycles` and `phase_change` none anywhere). The ports
  keep them all; for those facts the ports are now the only tests.
* **Tolerances that read tighter than they are.** Many residuals are now tested as
  `norm_squared() < tol`, so `1e-12` is a size of `1e-6` (`second_harmonic`), and in the
  indefinite algebras a one-sided `scalar_norm_squared() < tol²` passes for any residual of
  zero or negative square (`kerr`, `stabilizer`, `twistors`).
* **The stock shapes.** Every meshed example builds its mesh from `examples/util/shapes.py`
  and numga's `Simplicial`. `shapes.sphere` is not the pin's icosphere: it is turned a
  quarter about `z` and numbers its vertices in another order, and `shapes.torus` cuts its
  seam along the other diagonal. Checks that name a vertex or compare vertex by vertex do not
  carry over (`projective_sphere_flow`, `eigen_fluids`, `connections`, whose
  `sphere_corners` kept indices that are no longer antipodal).
* **The pairings.** `dot` changed meaning on intrinsic values and upstream replaced it in
  `jeffery`, `wing`, `vortices` and the tests that read components by it; the adjugate's new
  reading flips pulled-back forms in VGA2D, and upstream moved minus signs in `dirac_kahler`,
  `regge_calculus` and `whitney_forms` to keep its numbers. Sizes of points and directions
  are `antinorm` in about thirty units.
* **Derivatives.** All eight thermodynamics units left JAX and write their derivatives out as
  covectors: the same quantities and numbers, so the jet-based ports need nothing.
  `camera_fit` went from `jax.grad` to `derivative` read back by `adjugate` and `dual`, the
  same six coefficients.
* **Formulations that move something.** `xpbd`: the damping forque is `-inertias(rate) *
  damping` (the pin: `-(rate * damping).dual()`), so the port's fixture numbers of the
  swing change. `photoelasticity`: light as principal-path amplitudes per wavelength, new
  constants (tension 30 → 1.5), two disk scenes, white light over 31 wavelengths, and a pile
  of 180 beads whose light is a shader without a numeric check. `regge_calculus`: corner
  rotors and angle defects turn in each reference face's own plane, with a mirror-covariance
  test the port would fail. `whitney_forms`: the tetrahedral forms moved from VGA3D to PGA3D.
  `two_spins`: a doubled spacetime `t-x+y+z+T-X+Y+Z+`, the numbers unchanged. `ligo`: from
  VGA3D to STA, the numbers unchanged. `heat_cycles`: `cycle(n)` returns `4n` states and
  per-step heat and work. `robot_arm`: the torques changed sign (the load's join is
  reversed, a virtual-power check fixes the sign); the port already has the head's values.
  `kerr`: a third formulation (`coframe.py`, Lie-rotor stepping) beside the two.
* **`hollow_top`.** Upstream withdrew the sentence "Sliding friction at the shell or the tip
  couples spinning to rocking" and the words "tippe" and "chiral", and kept the observation
  that one spin flips onto its stem and the other stays upright. The math and the constants
  are the pin's.
* **Upstream defects seen on the way** (none is copied into a port without a note):
  `kerr`'s CPU path stores an escaped ray's sky direction with the opposite sign, so its CPU
  pictures show the antipodal sky and disagree with its own shader; (`lens_camera`'s
  `cone_section` was listed here as selecting the opposite root by pairing plane-first; the
  oracle showed in WP5 that the head's root is the right one and the pin's the far one, so
  this was no defect;) `sphere_vortices`'
  midpoint step averages weighted bivectors without normalizing (about `1e-5` a step);
  `qem` lost its "no legal contraction remains" guard, so its loop cannot end; `koebe`'s
  "boosted" test frame is the identity boost; `spin_groups` asserts
  `antinorm() >= 0`; `origami` reads a join's `antinorm` as a distance.

| unit | letters | what changed | port |
|---|---|---|---|
| `electromagnetism/beltrami_fields` | C S | tests now build their own small torus (6x4, 4 modes, 4 decay times) instead of the scenario's 16x8; every tolerance loosened 10x-100x; Whitney-2 commutation check dropped with `whitney2`/`gradient` operators … | test |
| `electromagnetism/constitutive` | C | same maps and same facts; tolerances 1e-14→1e-12 and 1e-12→1e-11; fewer random fields (7→5, 17→7, 13→7); stress-energy differences now measured by `svdvals().max()`; `main()` drops the axion check and `axion_coupling` | none |
| `electromagnetism/eddy_brake` | C S | ten tests dropped (refinement convergence, mesh-bias, energy conservation of free/batched/moving braking, coasting, both second-order-in-time tests, both inductive tests); reflection covariance added; test discs shrunk … | test |
| `electromagnetism/electrostriction` | C F | the turning animation now warm-starts each frame's Newton solve from the previous frame (pin: every frame from rest); all five mathematical tests dropped for one smoke test; `main()` gains three facts (transverse strain > 0 … | rewrite |
| `electromagnetism/fresnel` | C S | section circle loses its duplicate closing point (`circle` is now `endpoint=False`, `n_section_samples` 129 → 128); test sphere 7x13 → 5x9 … | scenario |
| `electromagnetism/induced_dipoles` | C | same clusters, coupling, solve and gains; notebook checks loosen 1e-13 → `scalar_norm_squared < 1e-20` (size 1e-10) and 1e-13 → 1e-12 | none |
| `electromagnetism/lie_advection` | C S | same operators; the material-rate half of the Cartan check, the face-flux rate, "velocity lies along the stream levels" and the operator type checks are dropped; tolerances 1e-13..1e-15 → 1e-12; test discs 6/7 divisions → 3 … | none |
| `electromagnetism/magnetic_bottle` | C S | the loss-cone / magnetic-moment test is dropped from the tests (its facts live on in `main()`, which now also asserts the escaped ones lose their moment); Lorentz and speed tolerances 1e-10/1e-11 → 1e-8; test coil 48 → 8 pieces … | none |
| `electromagnetism/moving_charge` | C S | same potentials and fields; the finite-difference check of the field gradient is dropped; Maxwell/Lorenz tolerances 1e-12 → 1e-11; test grids 15x10 → 6x8 and 12x12 → 6x6 … | none |
| `electromagnetism/piezoelectric` | C F S | the material maps now return excitations (the sheet a direction sweeps through time) instead of point directions, so `& time` moved from `enthalpy`, `assemble` and the tests into `constitutive` … | rewrite |
| `electromagnetism/second_harmonic` | C S | same response and growth; every vanishing is now `norm_squared() < tol` (so 1e-12 means a size of 1e-6: a large loosening), except the 110-cut power which tightens 1e-6 → 1e-10; fewer samples (19→7, 23→7, 129→17 headings, 49→13 … | test |
| `estimation/camera_fit` | C | split into `screen_images`, `reprojection_misfit`, `fitted_generator`; the gradient is now `derivative(misfit)` read back by `adjugate` and `dual` instead of `jax.grad` (same six coefficients, checked) … | test |
| `estimation/epipolar` | C | same pose step and triangulation; the noise-free exactness test (cosines 1 within 1e-6, RMS < 1e-3) is dropped for a one-step test on the noisy scene (cosines > 0.9, RMS decreases) … | none |
| `estimation/kalman` | C | same filter; map inverses written as `solve`; the "filter beats dead reckoning (< 0.25)" assertion left the tests (still in `main()`); covariance symmetry 1e-14 → 1e-13, read through a frame | none |
| `estimation/multiview` | C S | the existing solvers are unchanged; two new core functions (`alignment_steps`: a capped, stretched Gauss-Newton stream; `pose_uncertainties`: pinhole ellipsoids and heading spreads from the curvature) with new checks … | test |
| `estimation/odometry` | C | same graph solve (edges now a `Simplicial`); the finite-difference test "uncertainties are the inverse curvature" (1e-5) and the 2-sigma ellipsoid level check (1e-6) are dropped … | test |
| `estimation/pose_diffusion` | C S | same Lyapunov solve and Euler-Maruyama fleet; the two fleets now draw from seeds `seed + index` (pin: one seed for both); new gain sweep (60 gains 0.02..0.5, tolerance 2.0) drawn as a second figure … | scenario |
| `fluids/dec_stokes` | C S | same operators, same saddle solve, same channel (seed 8294, 18 divisions); `Mesh` → `Simplicial` + `shapes.delaunay`; the flow animation (84 frames of timed tracers) is replaced by one static streak figure … | none |
| `fluids/eigen_fluids` | C S | same Laplace eigenmodes, structure constants and RK4 in mode space; both mathematical tests are replaced by one coarse smoke test without assertions: the sphere's spectrum (2, 6) … | scenario |
| `fluids/floating` | N | same buoyancy, Newton heights, tilt stiffness, release; the waterline clipping is rewritten from kernel `argsort` to a three-swap sort by `where` on values (same triangles); hull and box builders moved from core to scenarios … | none |
| `fluids/jeffery` | C | same spin solve, same midpoint step, same constants; the tests read components by `scalar_product(x.reverse())` where the pin used `dot`; the sphere check in `main()` is loosened 1e-14 → 1e-12 | none |
| `fluids/kirchhoff` | C S | same added-mass quadrature, same midpoint glide, same constants; the body outline is 48 open samples (pin: 49 with the first repeated); `main()` checks energy and headings on the drawn frames only (every second step) | none |
| `fluids/projective_sphere_flow` | S | same projective diffusion, same constants and tolerances; the icosphere now comes from `shapes.sphere`, which is the pin's sphere turned a quarter about z with another vertex order … | none |
| `fluids/smoke_rings` | C S | same vortex-filament velocity, Backlund step, Biot-Savart leapfrog, soliton; three tests moved into `main()` only; two checks dropped everywhere: "the discrete flow follows the continuous one within 0.2 of the travel" and "a lone … | scenario |
| `fluids/sphere_vortices` | C F S | a vortex is now one bivector weighted by its circulation (pin: `Vortices(pivots, circulations, core_radius)` with unit pivots); the midpoint step averages the weighted bivectors without renormalizing … | rewrite |
| `fluids/stokes_swimmer` | C | same regularized Stokeslet, same force-free solve, same strokes; net forque tolerance 1e-12 → 1e-9; the self-mobility check (`stokeslet(o, o) = 2 / a`) dropped from `main()` … | none |
| `fluids/vortices` | C | same blob velocity, gradient and RK4; the `Vortices` dataclass is dissolved into arguments; five mathematical tests dropped (finite-difference gradient, swirl = det, leapfrog passes, shear layer rolls up, gas impulses … | none |
| `fluids/wing` | C S | same cylinder flow and Joukowski map with the `Wing` dataclass dissolved and every `dot` replaced by `squared()` / `\\|`; the finite-difference check of the stream function is dropped … | test |
| `geometry/bezier` | C | the test now runs one frame at 4 samples and checks only the curve on its cone (the complement's check left the test, stays in `main()`); `main()` gains "the conic's polarity is symmetric" at 1e-12 | test |
| `geometry/fitting` | C S | tests run on fewer samples (50/50/300/200/300/20/40 → 12/16/30/30/30/10/16); "the fitted line is a line" is read as `(line & line).abs() < 1e-10` where it was `(line ^ line).kernel / max² ` below 1e-13 … | none |
| `geometry/origami` | C F | two math tests dropped (area/lengths/hinge through every fold; shared material points stay joined) and the shading test dropped; the remaining checks are read through other products and are looser (`antinorm` of a join … | none |
| `geometry/projection` | C | tests dropped (`bivector_exponentials…`, `fundamental_form_and_epipolar_geometry`, rank assertions, screen coordinates of the moved rig); tolerances 1e-14 → 1e-12 … | test |
| `geometry/registration` | C S | tests on smaller clouds (20/30/200/30/100 points → 6/8/60); the noisy test now uses noise 0.02 and RMS < 0.04 (was noise 0.05, mean error < 0.03) … | none |
| `geometry/rubiks_cube` | C F | exact equality of sticker states (`assert_array_equal`) became squared difference < 1e-12; the search's state key is the packed bits of `faces & states > 2` instead of rounded coordinates, the `Search` class became functions … | none |
| `geometry/scenegraph` | C | tolerances 1e-12/1e-10 → 1e-9; added `pivots.shape == (4,)`, `(sensor_plane & sensor_hit).abs() < 1e-9`, and in `main()` "traced rays end on the sensor plane" and "swept pixels have weight one" (1e-9); math and scenario unchanged | none |
| `geometry/sundial` | C | the two facts are stated without inverse trigonometry: the noon sun's height `dial & noon` equals `sin(π/2 - latitude + declination)` (was `arcsin` of it equals the angle) … | none |
| `geometry/three_point_pose` | C | the batched test (17 poses; first point and first edge stay fixed along the paths, 1e-10) is dropped; the frame-independence test compares by the distance `(a & b).norm() < 1e-10` (was coefficients at 1e-12) and adds "the last … | none |
| `math/doubled_algebra` | C | exact equalities (`assert_array_equal`) became bounds of 1e-12, read as the largest singular value of a difference of maps (`svdvals().max()`) or a squared norm of a value … | none |
| `math/e8` | C | the test keeps three facts at 1e-6 (was 1e-10: squared length 2, the Coxeter element closes each orbit, rates 1, 7, 11, 13) and one new (two half steps of `step_rotor` reach `roots[1]`); it drops 240 distinct roots … | none |
| `math/e_series` | C | `test_root_closure_and_rotation_planes` (E6, E7, E8: 72/126/240 roots, rates `[1,4,5]`, `[1,5,7]`, `[1,7,11,13]`, span projector, plane frames, the reconstruction of the motion) is dropped entirely … | none |
| `math/eight_conics` | C S | new scenario `double_contact_pair()` (unit circle plus `2.5 ×` the dyad of the plane `0.7 (x - 0.5 w)`) with its own figure and three checks at 1e-9; tests run on 2 frames (was 216) at tolerance 1e-9 (was 1e-12) … | scenario |
| `math/extensor_representations` | C | the construction moved to `core.state_representations(algebra)` unchanged; `main()`'s faithfulness check is now "the trace pairing of the representation, solved against the scalar product … | none |
| `math/fractals` | C | `render.py`: comments only. Notebook code cells: same shaders, same constants; the closing checks read two pixels of the overview image (was two one-pixel renders at centres 0 and 2.5) and add "the first and last slicing … | none |
| `math/g2_rolling` | C | physical rolling is now checked by an exact finite law, `attitude[k+1] == R⁴ · attitude[k]` with `R = (1 + c[k+1].dual() c[k].dual()).normalized()` (squared norm < 1e-10) … | test |
| `math/hopf` | N | names and structure; the same facts at the same tolerances (1e-12, 1e-9, 2e-2, 1e-3; `main()` 1e-9, 1e-2, 1e-4). `linking_number` measures the separation by `antinorm` instead of `norm` (equal for an antivector of VGA3D) … | none |
| `math/invariant_decomposition` | C | the test runs the orbit at 2 samples (was 60) and keeps only "wedge powers agree with the spectrum" (1e-11) and "the placed planes sum to the motion" (1e-10), adding "each placed plane is simple" (`planes ^ planes`, 1e-11) … | none |
| `math/isospectral_drums` | C F S | tests on smaller problems (subdivisions 4 only, was 4..8; eigensolve at 6 subdivisions and 6 modes, was 12 and 10) and looser (1e-10 → 1e-9 and 1e-8); `main()` gains four facts: tiles have unit doubled area … | test |
| `math/klein_quadric` | C | tolerances 1e-12 → 1e-11 and 1e-10 → 1e-9; "the complex transversals are conjugates" is checked by a ratio of one coefficient and the residual of the rest (was the smallest singular value of the stacked pair) … | none |
| `math/octonions` | C | same product, cycles, associator, generators; random batches 12 → 4; exact checks → squared norm / `svdvals` < 1e-10; the G2 generators test now only counts 14 (product rule, bracket and finite rotors dropped) | none |
| `math/pascal` | C S | same quadric, sixth point and Pascal form; test angles 7 → 3; crossings sized by `.norm()` (weight) instead of the coefficient norm; sides read through `Simplicial.loops([6])` | none |
| `math/penrose` | C | same projections, frames, margins, shadows; functions moved from scenarios to core and renamed; shift test lattice radius 2 → 1; golden ratio check relative 1e-12 → absolute 1e-12 | none |
| `math/poncelet` | C S | same ellipse, envelope, tangents and path (rewrites give the same numbers); test starts 7 → 3; on-ellipse 1e-12 → 1e-10; closing gap max coefficient < 1e-11 → `antinorm` < 1e-9 | none |
| `math/reflections` | C | `render.py`: names, and the 600-cell's edges drawn by `numga.render.simplices.tubes` on a `Simplicial` complex (drawing only). Notebook code cells: same mirrors, folds, shaders and constants … | none |
| `math/spherical_synchronization` | C | math and scenario identical (`generator` → `flow_rate`; `synchronization()` takes `n_particles, n_steps`); two of three math tests dropped (reference integration with second-order convergence … | none |
| `math/spin_groups` | C | same table, isoclinic split, flows and linking; the second test lost every scenario check (they stay in `main()`), keeps `left * right == exp(xy + zw)` and a vacuous `antinorm() >= 0`; lengths by `antinorm` … | none |
| `math/triality` | C | core identical; every check moved from kernel `atol 1e-11` to squared norms / traces `< 1e-8`; ranks (28, 14, 7, 7, 14) replaced by Gram matrices by `trace` (= 2·identity) and counts of `svdvals` | test |
| `mechanics/area_transport` | C S | New PGA3D scenario and test: plane transport by `placement.adjugate().solve(planes)` keeps face-corner incidence (1e-12); `main` gains a flux-pullback check over all frames; one drawing test added | test |
| `mechanics/bending` | C S | `test_small_tip_load_deflects_by_the_cantilever_formula` dropped (with its `shear_areas` helper); the remaining tests run the cantilever with 2 pieces (1 in the drawing test) instead of the scenario's 40; math unchanged | none |
| `mechanics/composite_strip` | C | Math and laminate test unchanged; the test gains a drawing tail; `main` gains checks (frame 0 is the rest grid, frame n/2 the peak, extension > 0, width strain < 0, extension of the antisymmetric stack > the symmetric one) | test |
| `mechanics/crystal_waves` | C S | Tolerances loosened (1e-10 → 1e-8 for the constants, 1e-8 → 1e-7 for speeds); the phase-speed and symmetry-direction checks left the tests (they stay in `main`); 64 → 32 random headings; angle test reads cosines … | none |
| `mechanics/earthquake` | C S | Tolerances loosened to 1e-12 everywhere (were 1e-13 / 1e-14); the P-wave test samples a 5×7 grid instead of the 119×121 sphere; `main` drops the trace-zero check, measures map differences by `svdvals()` … | none |
| `mechanics/elastica` | C S | All four math tests dropped (closed curls, Euler pins, helix tips, cord energy); one coverage/drawing test with 2 pieces remains; `main` keeps three of the facts (curls now 1e-10, Euler pins now over the 90 sweep angles … | none |
| `mechanics/foucault` | C | Math unchanged; the test compares directions instead of `sin` of an angle difference (stricter: excludes an opposite direction), and adds one fact: the holonomy rotor's own angle, `turn_angle = 2*(rotor.log() \\| floor)` … | test |
| `mechanics/freeform` | C F | Skinning-mode Gram maps built by `adjugate()` over `Scalar.dual()(evaluation)` / `Vector.dual()(gradient)` instead of `adjoint()`; stretch by `local.symmetric_reverse_product().contract()`; clamp energy by `scalar_norm_squared` … | none |
| `mechanics/hanging_chain` | C | The link operators come from `Simplicial.chains([n_beads + 2])` (`d[0]` times the adjugates of the interior and exterior readings) instead of hand-built sparse incidences; same energy, same Newton iteration … | test |
| `mechanics/hollow_top` | C | Renamed; the claim that sliding friction is what couples spin to rocking (and the "chiral tippe top" naming) dropped from the prose; math and constants unchanged (`Body` tuple dissolved into `contacts, mass, inertia`) … | rename |
| `mechanics/inertia` | C S | The test now asserts both returned motors are unit (1e-10); inside `main` the off-diagonal bound is loosened 1e-12 → 1e-10 and the diagonal comparison is on magnitudes (`abs`) at `1e-8 * max` … | test |
| `mechanics/kepler` | C S | `State`/`BoundOrbit` classes dissolved into functions (same formulas; the clock's overlap term is `spinor.scalar_product(~rate)` for `spinor.dot(rate)`) … | none |
| `mechanics/lie_integrators` | N | Renames of locals only; every integrator is the same expression (`kinetic_energy` pairs `rate & momentum` instead of `momentum & rate`, the same scalar in any dimension) | none |
| `mechanics/manipulability` | C | Math unchanged; the unit-torque identity is written with the pairing the other way round (`force(p) & p == Σtorque² − 1` for `p & force(p) == 1 − Σtorque²`: the same fact, the sign is the order of `&`) … | none |
| `mechanics/modal_xpbd` | C S | Math unchanged (`spdiag` wrappers dropped, `~ends` → `ends.adjugate()`, records and `truss` moved to `scenarios.py`); all four math tests dropped (static sag, hinged-chain energy/flex, buckling with a 1e-6 imperfection … | none |
| `mechanics/modes` | C | Math unchanged (`Suspension`/`ModeCase` records dissolved into `quadrature_points`, `body_inertia`, `spring_stiffness`, `normal_modes`; the animation's phases moved from `render` into `core.mode_oscillation`) … | none |
| `mechanics/odd_elasticity` | C S | Math unchanged (`evolution → velocity_map` without `spdiag`, `integrate_cycle → cycle_states`, `shear_strain` and `lattice_response` named in `core`, `triangular_patch` moved to `scenarios` and returns coordinates) … | none |
| `mechanics/rattleback` | C S | Dynamics unchanged (the RK4 step on the motor is rewritten as a loop over stages, `step → rkmk_step`; `Body` tuple dissolved; `core` no longer a template but fixed to PGA3D; `Plane` is the full vector kind) … | none |
| `mechanics/riccati` | C S | Math unchanged (`scenarios.docking()` dissolved into module-level values; `tracking_cost` and `drag_mobility` named in `core`; pairings written the other way round, same scalars) … | none |
| `mechanics/robot_arm` | C F | The load's forque is built the other way round, `mv.direction(load_force) & mv.point(load_point)` for `mv.point(LOAD_AT) & mv.direction(LOAD)`: the opposite line, so the joint torques change sign, `[-2.0, -2.1374 … | test |
| `mechanics/rolling_ball` | C | Same rolling and same constants; one assertion added (the large loop's shoelace area equals `π·2.5²` as an area element within 1e-3); the small-loop check reads `norm() < 3e-4` instead of per coefficient | none |
| `mechanics/seismic_waves` | C S | `Operators` class dissolved into functions (same expressions; areas by `antinorm`, transposes by `adjugate`, kinetic energy by `scalar_norm_squared`); test sizes shrunk (fixture disk 6 → 5 divisions … | test |
| `mechanics/shells` | C S | `Sheet` dataclass dissolved into explicit arguments; hinge readings split into `hinge_ends` (interior edges' tail and head) and `hinge_corners` (`topology.facet_opposites`), same hinges and same side convention … | none |
| `mechanics/simplex` | C | Math unchanged (locals renamed, `Bivector` named `Rate`); the two tests read their residuals by pairing with the basis planes, `abs < 1e-11` (pin: `rtol=1e-11, atol=1e-11` on kernels) … | none |
| `mechanics/slip_systems` | C S | Math unchanged (`schmid → schmid_factors`, `slipped → turned_axes`, `power_law → core.slip_amounts`, `rotation → core.slip_steps`, `chart → core.disk_directions`); both value tests dropped for one coverage test (a 2×2 chart … | none |
| `mechanics/spinning_top` | C S | The contact core computes the same thing: `lowest_point` and `project_contacts` are the pin's expressions term for term (helpers renamed; the depth's clip to `>= 0` moved from the helper to its one use … | none |
| `mechanics/stress` | C | Math unchanged (renames; the turning sweep became the generator `core.turning_views`); tolerances restated as absolute bounds and loosened: the Lamé test `abs < 1e-12` (was `rtol=1e-12`) … | none |
| `mechanics/symmetry` | C | Math unchanged; the second test now carries five more facts that were only in `main` (tetragonal xx = yy, lattice conductivity 2/3, stiffness 1/2 and 1/3); every rotary-power tolerance loosened 1e-12 → 1e-9 … | none |
| `mechanics/tennis_racket` | C | Math unchanged (`Body` tuple dissolved into four values); four tests dropped: energy blind to the motor step (rtol 1e-11), RKMK4 fourth-order momentum conservation in 3 and 4 dimensions, the same in 5 … | none |
| `mechanics/tides` | C S | Math unchanged (`Masses`, `Stars`, `Shape` classes dissolved into functions; `Shape.rim` and `scenarios.outline` gone from the math, the state carries the predicted spread) … | none |
| `mechanics/tricycle` | C | Math and constants unchanged (`point` → `ground_point`, `run(core, n_steps)` takes the step count); the test no longer asserts that the plane and space drives trace the same track (it runs 2 steps and draws, with no assertion) … | none |
| `mechanics/xpbd` | C F S | The damping forque changed: `-inertias(rate) * damping` (opposes the momentum) where the pin had `-(rate * damping).dual()` (opposes the rate's dual); every trajectory of the damped chain moves. `Chain`/`Joints` tuples dissolved … | rewrite |
| `optics/black_sandwich` | N | same maps, same six + three facts at 1e-12; the scenario became a generator `plate_swing_states(n)` and the tests run it at 5 plate angles instead of the 55 of the animation (the 45-degree angle is still among them) … | none |
| `optics/coating` | C S | classes `Medium`/`Ports`/`Scattering`/`Line` dissolved into free functions with the same equations; two tests dropped (`selected_circular_wave_decays…`, `stepped_pulse_keeps_its_energy…`), a drawing test added … | none |
| `optics/crystal_diffraction` | C S | same scattering sum and same three facts; test lattice shells/orders 2, 2 → 1, 1 and transfer grid 17 → 9 pixels; tolerances loosened 1e-11, 1e-10, 1e-12 → all 1e-6; `main()` phase check 1e-10 → 1e-6 and gains `brightness >= 0` … | none |
| `optics/lens_camera` | C F S | `section` → `cone_section`: the direction circle is sampled with `endpoint=False` (no duplicate closing point) and the quadratic's coefficients are paired plane-first (`cone(d) & d`) … | rewrite |
| `optics/photoelasticity` | C F S | rewritten by the head commit: light is computed as two principal-path amplitudes delayed per wavelength (`principal_paths`, `transmitted`) instead of an optical map (`retarder`, `intensity`, `*_polariscope` removed) … | rewrite |
| `optics/rainbow` | C F | the unit moved from VGA3D unit directions to the spacetime algebra `x+y+t-`: sunlight is the null wavevector `mv.x - mv.t`, refraction is wavevector matching at a face (a plane) … | rewrite |
| `optics/specular_caustics` | C | math and scenario constants identical (renames); all four mathematical tests dropped (Snell and landing, flat surface, derivative vs finite differences … | none |
| `optics/thin_lens` | C S | same lens maps, train and constants; the test walks 4 placements (was 12); incidences are read as pairings (`picture & train(legs[0])`, `focus & axis`) instead of wedges … | none |
| `orientation/conformal_circle` | C S | constructions and motions unchanged (`circle_motions` body moved to `core.circle_motion_states`); sampled loops lose their duplicate closing point (curve 97 → 96, meridians 17 → 16, disk angles 97 → 96, all `endpoint=False`) … | none |
| `orientation/mechanical_work` | N | same crank, same five facts at 1e-12; test times 13 with the end point → 5 without; comparisons by `norm() + antinorm()` / `antinorm()` instead of coefficients … | none |
| `orientation/mirror_energy` | N | same inertia, energies and motion (`(masses * points).regressive(...)`, energy written `rate & momentum`: a bivector with a grade-1 momentum in three dimensions, symmetric) … | none |
| `orientation/normals` | C | scenes identical; every equality is now `d.scalar_norm_squared() + d.dual().scalar_norm_squared() < 1e-12` (size 1e-6; pin: coefficients within 1e-12) and the two side readings `< 1e-6` (pin 1e-12) … | none |
| `orientation/optical_rotation` | N | renames only (`field_along` → `polarization_field`, `out_and_back` → `round_trip_fields`, `through_media` → `media_round_trips`, `isolator` → `isolator_comparison`) … | none |
| `orientation/wu_experiment` | S | `n_directions` 181 with the end point → 180 with `endpoint=False` (the duplicate closing direction is gone); the rate law moved to `core.emission_rates` / `core.parity_cases`; same three test facts (mean over all samples … | scenario |
| `quadrics/cayley_klein` | C S | `triangle` → `triangle_metrics(topology, absolute, vertices)` on a `Simplicial` with the vertices as a field: sides and lengths are now indexed by the corner they face (`sides[0]` is the pin's `sides[1]`; the scene follows … | none |
| `quadrics/cga_spherical_quadrics` | C | shape constructors and the flow unchanged (`make_` prefixes dropped, `flow` → generator `conformal_flow(quadrics, generator, n_frames)`, `point` → `sphere_points`) … | none |
| `quadrics/conformal_elliptical` | C | same thirteen planes; the two cube rotations and their `alignments` moved into core; tolerances `1e-12` → `1e-6`; distinctness as a count (`\\|cos\\| > 1 - 1e-6` exactly 13 times) … | none |
| `quadrics/csg_raytracer` | C | quadrics, placements, camera orbit and every scene number unchanged (`orbit` → `camera_orbit`, `solids` → `scene_solids`, `across`/`along` → `first_stripe`/`second_stripe`); tolerances `1e-12` → `1e-10`; orbit test 6 → 4 cameras … | none |
| `quadrics/cyclides` | C | all scenes and numbers unchanged; lengths of directions by `antinorm` and the bend by `Direction.dot(Direction)` with a plus (pin: `abs()` roots of `\\|` and a hand-written minus): same values … | none |
| `quadrics/elliptic_physics` | C S | same engine (golden-section overlap in 12 steps, midpoint step, elastic impulses) and same scene numbers; dataclasses `Bodies`/`Trajectory` dissolved into tuples and the generator `collision_frames` … | none |
| `quadrics/gaussian` | C S | core identical (`fit_gaussian` → `gaussian_fit`, `density` → `gaussian_density`), scene identical (seed 4, 400 points, spread `[1.5, 0.5]`, shift `(0.6, 0.3)`, turn 0.3); the test fits 8 samples (was 500) … | none |
| `quadrics/glass_cyclide` | C | conformal constructions, scene and shader math unchanged (renames: `outward` → `outward_normal`, `solids` → `scene_solids`, `cameras` → `core.orbit_cameras(target, distance, elevation, azimuths)` … | none |
| `quadrics/quadric_collision` | C | core and scene identical (`ellipsoid` → `rest_ellipsoid`, `motor` → `placement_motor`, `blend` → `quadric_blend`, `pair` → `touching_pair`, `collision` → `posed_pair`, `slide` → `slide_setup`; `origin` written `mv.w.dual()` … | none |
| `quadrics/quadrics` | C | core and scene identical (`support_plane` lost its `infinity` argument, `mv.w` is fixed inside; `body` → `rest_ellipsoid`, `carrier` → `transport_motor`) … | none |
| `quadrics/s3_raytracer` | C S | same outlines, projection, reprojection and scene (the scene's bodies and walk moved into core: `placed_ellipsoids`, `walk_frames`); the pin's hand-written blade layout is gone … | none |
| `quadrics/spherical_quadrics` | C F S | the oval is no longer a coordinate formula in the ellipse parameter (`oval(eigenvalues, t)`: `x0 cos t, y0 sin t, sqrt(1 - x² - y²)`) but is solved from the polarity along each azimuth (`conic_locus(principal … | rewrite |
| `quantum/affine_toda` | C | `test_potential_vacuum_and_derivatives` dropped (only `potential(0)=0` survives, folded into the other test); all tolerances 1e-10 → 1e-8 … | none |
| `quantum/graphene` | C | same math and scenario values; tolerances 1e-12 → 1e-9 (Hamiltonian squares; gapless holonomy = -1) and 1e-10 → 1e-9 (pseudospin along the field); residuals read by `norm()`/`antinorm()` instead of `.kernel` | none |
| `quantum/hubbard_dimer` | N | same math, values and tolerances; renames (`lift` → `pair_extension`, `spin_correlation` → `spin_alignment`, `ground` → `ground_state`, `exchange` → `exchange_parts`, `turn` → `mode_evolution`, now a step-by-step generator) … | rename |
| `quantum/hubbard_ring` | C | same math (hop map now a constant `ring_hopping`, levels/walk moved to core as `spin_excitations`/`spin_walk` generator); the walk test lost the `sin^4(phase/2)` law (atol 0.03 at 9 phases), keeping only "> 0.95 at phase pi" … | none |
| `quantum/kane_mele` | C | Hamiltonian now assembled from two `Simplicial` topologies' unsigned incidence with `adjugate()`, `spdiag` and `~` (provably the pin's operator); both math tests dropped (complex-Hamiltonian oracle 1e-10 on a size-8 flake … | none |
| `quantum/kitaev_wire` | C | same math (class `Wire` dissolved into functions; `from_diagonal` → `spdiag`); three math tests dropped (Cayley convergence to the rotor, slow/fast transport, overlap splitting), replaced by weaker checks in main() … | test |
| `quantum/magnetic_resonance` | C | same generator and scenarios (planes and observer now passed as arguments); main()'s echo checks read the transverse spin by `(s - (xy >> s)).antinorm()` instead of the hypot of two pairings (same number) and compare by absolute … | none |
| `quantum/neutrino_isospin` | C S | same math; tests merged and loosened: vacuum formula 200 steps 1e-5 → 120 steps 1e-4; decoherence 400 steps 1e-3 → 300 steps 2e-3; Sun 600 steps, start = 1 at 1e-12 → 300 steps, start > 0.99 … | none |
| `quantum/particle_charges` | C | same math and same facts; tolerance 1e-12 → 1e-10, and residual maps are compared by their squared norm (`scalar_norm_squared().contract() < 1e-10`, a norm below 1e-5) instead of per coefficient at 1e-12 … | none |
| `quantum/process_tomography` | C S | same channels and reconstruction; tests use 12 random states (were 29 and 37), read sizes by `antinorm()`, add weight-one checks on reconstructed and composed outputs … | none |
| `quantum/stabilizer` | C | same math (scenario functions moved into core); the second-order test (`ratio 4`, `ratio 2`, kept ≤ 1) left the tests: the two ratios survive only in main() with the same widths, `kept <= 1` is gone … | none |
| `quantum/superconductivity` | C S | same math (class `Condensate` dissolved into functions); tests rebuilt on a 16-level sample: dropped the continuum gap (rtol 1e-5), the phase-rotated equilibrium, response = derivative, second-order midpoint … | test |
| `quantum/two_spins` | C F | the algebra is now two copies of spacetime, `Algebra("t-x+y+z+T-X+Y+Z+")` (was `x+y+z+X+Y+Z+`), with every spin kind derived `within` the spatial sub-algebras, so the numbers are unchanged … | rewrite |
| `relativity/curvature` | C F S | the double time integration is a hand-written symmetric cubic rule instead of scipy's `cumulative_simpson`; two tests dropped (packet's second derivative vs finite differences … | none |
| `relativity/dirac` | C S | evolution is stepped (each substep multiplies the positive and negative parts by a step rotor and adds velocity × dt) instead of the closed form at all times, same numbers to rounding … | test |
| `relativity/gps` | C S | math and scene numbers unchanged (renames, types by `derive`); finite-difference test of the cone readouts dropped; noise statistics on 256 trials and 6 probes with wider bounds (was 512, 7) … | test |
| `relativity/gravitational_lensing` | C | math and scene unchanged (renames; `offset.dot(offset)` → `offset \\| offset`, the same number); the local map as derivative of the deflection is no longer checked anywhere (dropped from the test … | none |
| `relativity/impulse` | C | math and scene values unchanged (renames; the kink spacing's denominator `1 + (-before.dual_inverse() & after)` → `1 + (before \\| after)`, the same cosh) … | test |
| `relativity/kerr` | C F S | the gauge (`core.py`) and metric (`metric.py`) mathematics is unchanged line by line (classes dissolved into tuples, disk physics moved to `disk.py`, loops to `plumbing.py`); a third formulation is added … | none |
| `relativity/ligo` | C F | the algebra is spacetime (`STA`, `x+y+z+t-`) instead of space (`VGA3D`): offsets, arms and sky directions are antivectors of spacetime lying in the observer's space … | none |
| `relativity/moving_mirror` | C S | math and scene unchanged (the examples' `Mesh` → the library's `Simplicial`, selections by `topology.reading`, the operators' class dissolved into a function); the two solver tests are dropped: wave operator symmetric … | none |
| `relativity/radar` | C S | math unchanged (renames); the moving-frames animation runs a cosine-eased loop of 196 frames, fraction `(1 - cos(2πk/196)) / 2`, instead of 99 linear fractions played out and back; main() gains checks (pin had none): null rays … | scenario |
| `relativity/spinors` | C S | math and scene unchanged (the scene functions moved into core, `interference` inlined); tests on 8 random spinors (was 24) at 1e-9 (was 1e-11), spinor residuals sized by the observer's density of the difference (a squared size … | none |
| `relativity/terrell` | C | math and scene unchanged (renames; lengths by `antinorm()` for `squared().square_root()`, the same number on spatial antivectors); every tolerance 1e-12 → 1e-8 | none |
| `relativity/thomas_precession` | C S | math unchanged (renames, scene functions moved into core); orbit steps 450 → 448, triangle edges 31 samples without the end (was 32 with), the rapidity swell a full cosine loop of 120 frames (was 61 out and back) … | scenario |
| `relativity/twistors` | C S | math unchanged (renames, types by `derive`, algebra as a product of algebras); fibres sampled at 240 phases without the repeated end (was 241 with both ends) … | none |
| `surfaces/arap` | C S | same local-global iteration (`~X` → `X.adjugate()`, `norm` → `antinorm` on VGA3D points: same numbers; `deform` split into `cotangent_weights`, `local_rotors`, `deformation_states`); the turning-equivariance test is dropped … | none |
| `surfaces/connections` | C F S | tests now run on toy sizes (icosahedron level 0, 4 ring steps, torus 6x3) at 1e-9 and keep only tangency/pairing/residual facts; the solid-angle, random-extra-turn holonomy, unmet-index … | test |
| `surfaces/developability` | C S | same energy, gradient, stiffness and flow step (names changed; the flow runs under `jax.lax.scan` in strides); new fact: the cylinder's energy gradient vanishes (norm < 1e-10); cylinder eigenvalue tolerance 1e-13 → 1e-10 … | test |
| `surfaces/dirac_kahler` | C F S | same operators and same three tests, on coarser test meshes (annulus 7 → 6 rings and 6 → 5 rings; wave 45 → 20 steps) with every tolerance loosened to 1e-12/1e-11 and the vorticity threshold 1e-3 → 1e-4 … | none |
| `surfaces/dirac_waves` | C S | same Dirac operator, leapfrog and standing modes (`spread` → `dirac_system` + `pulse_states`, `modes` → `standing_modes` + `mode_states`) … | test |
| `surfaces/frame_fields` | C S | math unchanged; the Darboux/Whitney/Maurer–Cartan test and the skyrmion test are dropped from pytest (a few of their facts live on in `main()`, the Darboux identity now on one probe direction only) … | none |
| `surfaces/k_surfaces` | S | same normal net, integration and Backlund propagation (`complete` → `quad_normal`, `positions` → `surface_points`, `partner` → `backlund_normals`; the saddle moved from scenarios into `core.saddle_patch`) … | none |
| `surfaces/koebe` | C | same Newton solve, centring and boosts (`koebe` → `koebe_circles`, `touching` → `tangency_points`, `apexes` → `cone_apexes`, `centre` → `balance_centre`; the start caps and the boost rotors moved into core) … | none |
| `surfaces/minimal_surfaces` | C F | all three math tests dropped from pytest (area-gradient identities, finite difference, Enneper conjugate and its double, Bonnet normals); the smoke test asserts only "one Plateau step lowers the area" and "interior flux < 1e-10" … | test |
| `surfaces/motor_loop` | C S | same Loop subdivision of motors against points (`subdivide_motors` → `subdivided_motors`; scenes became generators `winding_states`, `turning_states`); the winding now samples a full period in 72 frames (pin: half a period in 37 … | none |
| `surfaces/projective_loop` | C | identical scenes and constants on `Simplicial(6, octahedron_faces)`; the perspective test is folded into the weights test and loses "positional orders differ by > 1e-2" (kept in `main()`) … | none |
| `surfaces/qem` | C | same quadrics, collapse position, legality trials, greedy selection and contraction on `Simplicial`; in the repeated-collapse test the optimum's stationarity is asserted analytically … | test |
| `surfaces/reciprocal` | C F | same lift, stresses and folds (`slopes` → `face_planes`, `stresses` → `bar_stresses`, `folds` → `edge_folds`, the breathing became the generator `core.breathing_states`) … | none |
| `surfaces/regge_calculus` | C F S | corner rotors and vertex defects now turn in each face's own turning plane (`patches.normalized().dual_inverse()`), not in `mv.xy`: the same numbers on a counter-clockwise mesh, a mirrored sign on a clockwise one … | rewrite |
| `surfaces/skinning` | N S | identical `blend_skin` and `cylinder`; `scenarios.skinning(vertices, weights, twist_angle)` now takes its inputs; the test runs a 3 × 6 cylinder (pin 12 × 24) with the same three radius facts at 1e-12 and the drawing folded in | none |
| `surfaces/spin_transformations` | C S | same Dirac residual, eigenfield, edge turning and least-squares vertices (`spin_transform_deform` → `deformed_surface`, `conformal_smooth` → `curvature_flow_states`, `recentred` → `recentred_vertices` … | test |
| `surfaces/surface_curvature` | C F | the quadric's form is read as `surface(Point) & Point` (plane met with point) where the pin wrote `Point & surface(Point)` with a leading minus in the second fundamental form … | none |
| `surfaces/weighted_dual` | C F | same poles, folds, inside conditions, dual lengths, linear program and nearest rescue (now split: geometry in `core`, `scipy` solves and the hull in the new `numerical.py`) … | test |
| `surfaces/whitney_forms` | C F S | the tetrahedral forms moved from VGA3D (hats, gradients, patches, volume) to PGA3D: `tetrahedral_forms(topology, vertices, degree)` is the join of the corners off a simplex over its join with the simplex … | rewrite |
| `thermodynamics/contact_geometry` | C F | JAX derivatives written out by hand: `equilibrium` in closed form, new `entropy_tangent` and `helmholtz_pushforward` (a map `Ambient <- Ambient`); same numbers; all four math tests dropped … | none |
| `thermodynamics/entropy_production` | C | the math is unchanged (JAX was only the test's `derivative(entropy)`; core is the same closed forms); `heat_flow` and the map `total_energy` removed, `exchange` yields `(state, time)` without the flow; both math tests dropped … | none |
| `thermodynamics/generic` | C | core identical up to names (`energy_gradient` → `energy_potential`, `entropy_gradient` → `entropy_potential`), no `jax.jit`; `scenarios.rates_of` removed (the drawing no longer takes the rates), `start` → `initial_state` … | none |
| `thermodynamics/heat_cycles` | C F S | JAX derivatives written out (T, p, their slopes, the stroke tangents) with the same numbers; the circulations are bivector elements `dT ^ s`, `dp ^ v` instead of two-slot maps … | none |
| `thermodynamics/phase_change` | C F | the two Newton solves use hand-written derivatives instead of JAX: `volume_at` divides by the closed-form slope, `coexistence` solves the new `mismatch_jacobian` (a two-dyad map `State <- State`, by Gibbs-Duhem); same numbers … | none |
| `thermodynamics/property_charts` | C F | the relative humidity's derivative is the hand-written covector `relative_humidity_slope` (was JAX `derivative`, a map); `constrained_direction(constraint)` is `constraint / (t ^ constraint).dual()` retyped to a state (was a … | test |
| `thermodynamics/rendering` | N | drawing module; what carries math is unchanged in value: `gas_points`, the straight isochores and adiabats of `gas_lines`, `relaxing`, `thermal_colour`, the apparatus boxes … | none |
| `thermodynamics/ruppeiner` | C F | metric entries and the curvature's three temperature derivatives written in closed form (were nested JAX derivatives of `helmholtz_energy`, which is removed); same numbers; all three math tests dropped … | none |
| `thermodynamics/state_space` | C F | JAX autodiff of the energy replaced by closed-form covectors (`Vector+` elements paired by `&`, were maps `Scalar <- State`); heating direction by `constraint / (dT ^ constraint).dual()` instead of a stacked two-reading `solve` … | none |

## 7. The new examples

23 units are new at the head (27 directories have no port: the others are `mechanics/hollow_top`,
which is the port `mechanics_tippe_top` under its new name, and `mechanics/lie_integrators`,
`mechanics/simplex` and `thermodynamics/rendering`, modules that the ports hold as shared
files). Each was read whole (`core.py`, `scenarios.py`, other modules that are not drawing, the
test); the readings are [new-NA.md](numga-2-survey/new-NA.md) (electromagnetism, articulated,
spinning_wheel), [new-NB.md](numga-2-survey/new-NB.md) (fluids, quantum) and
[new-NC.md](numga-2-survey/new-NC.md) (thermodynamics, gravitational_waves): what each
computes, its algebra and kinds in gax's terms, numga's features it uses, what gax lacks, its
derivatives, its tests with their tolerances, its size against a named port.

| example | what it computes | algebra | what gax lacks | derivatives | tests, assertions |
|---|---|---|---|---|---|
| electromagnetism/dynamo | a saturating dynamo in a planetary core: Whitney 1-forms on a tetrahedral ball, a modal flow, Crank–Nicolson induction | `sta` | `shapes.ball` (cone, product), the head's `sphere` | none | 1 test, 5 assertions |
| electromagnetism/induced_charge | charge relaxing in two isolated conductors in a turning applied field, Gauss's law on linear triangles | own, `x+y+t-w0` | the grid in numga's order | none | 1, 4 |
| electromagnetism/josephson | the sine-Gordon equation of a wide junction, the phase a unit vector of an internal plane | own, 5D (`x y t` and a plane `a b`) | the grid | none (a torque by hand) | 1, 4 |
| electromagnetism/magnetic_materials | an axial vector potential over a magnet, an iron frame, a ring and coils | `stap` | the grid | none | 1, 6 |
| electromagnetism/superconductor | London electrodynamics on a cross-section: a rod cooled through its transition, fluxoid quanta of a ring | `sta` | nothing | none | 1, 5 |
| mechanics/articulated | Brax's humanoid in reduced coordinates: the joint-rate map forward, its adjugate back | `pga3d` | nothing (`to_dense` is `BlockMap::solve_direct`) | all by hand upstream; here by hand, checked by jets and the tape | 1, 5 |
| orientation/spinning_wheel | momentum, energy, torque and power of a wheel beside its mirror image, in the plane and in space | `vga2d`, `vga3d` | nothing | none | 1, 8 |
| fluids/convection | Rayleigh–Bénard convection in a periodic layer, stream function and temperature | own, R(2,0,4) | the periodic strip (`loops × chains`) | none | 2, 1 |
| fluids/electrokinetics | the double layer at a charged wall, electro-osmotic flow and streaming current | own, R(2,1,2) | the strip | one Newton Jacobian by hand; here checked by jets | 1, 3 |
| fluids/liquid_crystals | a nematic film, the alignment a symmetric traceless map per vertex, Landau–de Gennes energy | `vga2d` | the grid | two by hand; `gradient_of_sum` checks them | 1, 2 |
| fluids/mhd_sphere | incompressible MHD on the sphere, vorticity and flux function | `sta` | nothing | none | 1, 1 |
| fluids/saltfingers | double-diffusive convection, salt fingers | own, R(2,0,5) | the strip | none | 2, 1 (run four times) |
| fluids/superfluid | helium II as two fluids: first and second sound | own, R(2,0,3) | the grid | none | 3, 6 |
| quantum/condensate | a stirred Bose–Einstein condensate, damped Gross–Pitaevskii on a disk | own, R(4,0) | nothing | none | 1, 3 |
| quantum/skyrmions | a chiral magnet on a torus, Landau–Lifshitz–Gilbert as rotor steps | `vga3d` | the torus (`loops × loops`), a count of components | the effective field by hand; `gradient_of_sum` checks it | 1, 3 |
| thermodynamics/thermocouple | a hairpin of two metals: charge and entropy fluxes by a symmetric response map, backward Euler | own, `x+y+t-w0` with `s0` (5D) | nothing | none | 2, 4 |
| thermodynamics/flame | a premixed flame on a disc: Arrhenius burning along a reaction direction | own, 6D (`x y w0`, `v0 f0 h0`) | nothing | none | 2, 1 |
| thermodynamics/rubber_band | an entropic band with a weight, reversible steps and heat exchange | own, 3D (`x y`, `s0`) | nothing | by hand (upstream writes no energy) | 1, 0 |
| thermodynamics/snowflake | a phase-field snowflake with a six-fold edge energy | own, 6D (`x y w0`, `v0 i0 h0`) | nothing | `edge_slope` by hand; `gradient_of_sum` of the written `edge_free_energy` checks it | 2, 1 |
| thermodynamics/paramagnetic_salt | adiabatic demagnetization, two-level spins and a lattice | own, 5D as thermocouple's | the grid | first and second derivative of a cell energy in 2 coefficients: jets | 1, 1 (drawing) |
| thermodynamics/magnetotransport | two carriers under a magnetic field: Hall, Seebeck, Nernst, Righi–Leduc, spin Hall | own, 5D as thermocouple's | nothing (a streak texture, drawing) | none | 6, 17 |
| thermodynamics/semiconductor_devices | drift and diffusion as thermodynamics of parcels: diode, MOSFET, solar cell | own, 7D and 8D from one body | the grid (a streak texture, drawing) | the Newton Jacobian by hand; `jacobian_of_terms` and `jet::jacobian` check it | 3, 3 |
| relativity/gravitational_waves | linear waves of a closed universe: the 600-cell in spherical Regge calculus | R(4,0) | the 600-cell's tetrahedra, a 4D convex hull (both from an oracle fixture), the head's `sphere` | the linearised Regge stiffness by hand; `jet::jacobian` per tetrahedron checks it | no test of the physics (3 checks in `main()`, 4 tests of the shader) |

What holds for all 23:

* **Nothing is missing in gax's algebras, fields, sparse maps or solvers.** Every gap is a mesh
  constructor, a shape or a drawing.
* **None calls an automatic derivative.** Upstream writes every derivative by hand (it left
  JAX's `derivative` in the examples between the pin and the head, section 6). Nine examples
  have one: here jets or sums of local terms take it or check it. None goes through time
  steps or through a solve, so none needs the tape; `mechanics/articulated`, the deepest chain
  (17 hinges and a floating root), carries its Jacobian as the joint-rate map and its adjugate.
* **All run on simplicial meshes**: no cubical mesh, no multichain, no FFT.
* **Fifteen declare an algebra of their own**, twelve of them degenerate (a spacetime or a plane
  with null directions for the thermodynamic quantities), up to eight generators. numga's
  `dual` there is gax's metric-free `dual()` with a sign on blades that hold `t`; whether the
  7- and 8-generator declarations build in reasonable time is to be measured in WP4.
* **Physics in a shader: one example.** `relativity/gravitational_waves` has its interior ray
  walk, camera, retardation and aberration in WGSL only; a port writes them as CPU functions.
  Its only checks of the wave physics are three in `scenarios.main()`.
* **A probable upstream defect, found by reading:** `fluids/convection` and
  `fluids/saltfingers` pair a closed strip with an opened one by face index, while
  `Simplicial.product` sorts the seam's edge, so the `2(m − 1)` seam triangles have mismatched
  corners. No upstream test notices. To be confirmed on the oracle in WP4.

## 8. What the new examples need, by the number that need it

Lacking, in the strict sense:

| feature | layer | examples |
|---|---|---|
| numga's product triangulations in numga's order (`Simplicial.product`: the grid `chains × chains`, the periodic strip `loops × chains`, the torus `loops × loops`; `shapes.box`, `flat_torus`) | gax-core `Topology`, the shapes in the example crate | 11: induced_charge, josephson, magnetic_materials, convection, saltfingers, electrokinetics, liquid_crystals, superfluid, skyrmions, paramagnetic_salt, semiconductor_devices |
| a streak texture for a vector field (upstream's is a WGSL pass) | example crate, drawing only | 5: induced_charge, liquid_crystals, electrokinetics, magnetotransport, semiconductor_devices |
| the sphere as the head builds it (`polytope((3, 5))` subdivided; the ports' icosphere is the pin's) | example crate | 3: dynamo, mhd_sphere, gravitational_waves (no test depends on it; the numbers of `main()` do) |
| the tetrahedral ball (`cone`, `product` of a sphere with a chain) | gax-core `cone` and `product`, the shape in the example crate | 1: dynamo |
| the 600-cell's tetrahedra, and a 4D convex hull | example crate (a fixture from the oracle) | 1: gravitational_waves |
| the count of connected components | gax-core `Topology` | 1: skyrmions (`main()` only) |

Present, but under a longer spelling than numga's, and taken because many examples meet it:

| feature | examples | decision |
|---|---|---|
| `off[n, 0]`, the vertices facing each corner (today by `incidence(n, 0).pick`) | 12 | take (`Topology::off`) |
| `antinorm` outside PGA's points and directions (today `norm()`, `hodge().norm()` or `dual().norm()` by the algebra) | 11, three of them in drawing only | take (generated, section 5) |
| the spatial part of a spacetime's vector as a kind (`within(Algebra("x+y+"))`) | 3 | take with WP2's inclusions |
| `Simplicial.subset` | 3 | take |
| `SparseMap::diagonal()` | 2 | take |
| one body for two algebras (`examples.instantiate`) | 2 | a macro in the port |
| `neighbours` (the simplex across each facet) | 1 | in the port |
| a leading batch axis on fields, maps and solves | most | no: loops and `par_map`, the kinds stay in the types |
| factors cached on the operator | most with a solve | no: `factor()` kept by the caller |

**Verdict on H2: the count confirmed, the half refuted by a little.** H2 said at most 8 new
gax features, and at least half of the 23 needing none. Six things are lacking, and one of them
is in gax itself (the product triangulations, with `cone`): well under 8. But that one is
needed by 11 examples, so 10 of 23 need nothing (superconductor, articulated, spinning_wheel,
mhd_sphere, condensate, thermocouple, flame, rubber_band, snowflake, magnetotransport), not
half. Phase 13's 57 examples needed about 15 features, among them `adjugate`, parts and two
spacetimes; this time the library is ahead of the examples and the meshes are behind.

**The order of WP4** (each feature met by its simplest port first):

1. Nothing lacking: spinning_wheel, mhd_sphere, thermocouple, flame, rubber_band, snowflake,
   superconductor, condensate, magnetotransport.
2. After the product triangulations: skyrmions (torus), superfluid, induced_charge,
   magnetic_materials, josephson, liquid_crystals, paramagnetic_salt (grid), convection,
   saltfingers, electrokinetics (strip), semiconductor_devices.
3. Last: dynamo (the ball), articulated (after the pairings: its signs depend on them most),
   gravitational_waves (the 600-cell from a fixture).
