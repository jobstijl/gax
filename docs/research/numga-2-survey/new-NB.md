# New examples, group NB: what porting each to gax needs

numga at `6e6dbaa4` (`upstream/numga`), gax at `7e7ef0b` (branch `phase-16`). Read only:
nothing was run except `git`, `grep`, `wc`, `sed` and two `python3 -I` scripts that import nothing of
numga (one replays `Simplicial.product` by hand, see convection; one evaluates mesh-size formulas).
Every statement is from the code named beside it; where something was not determined it says so.
"Port" means a binary under `examples/numga/src/bin/`.

Common to the eight examples (stated once):

- **No FFT, no spectral method on a grid.** `grep -i fft` over the eight directories and their
  tests finds nothing. gax has none either (`grep -rli "fft|fourier|rustfft|realfft"` over `crates`,
  `examples`, `docs`, `Cargo.toml` finds only prose about a Fourier series in the eddy brake port
  and a crate list), and none is needed here. The only eigenproblem is superfluid's dense 2 × 2 pencil.
- **Every one runs on a simplicial triangle mesh** (`numga.topology.Simplicial`). None uses
  `Cubical`, a multichain or `numga.chains`, and none treats a regular grid by array stencils.
  (`Simplicial.chains([n])` below is a polyline topology, a constructor of `Simplicial`, not a
  `ChainMap`.) Six take their mesh from the `Simplicial.product` family (`loops × chains`, `grid`,
  `torus`), two from `examples/util/shapes.py` (`sphere`, `concentric_disk`).
- **No shader carries physics.** `core.py` and `scenarios.py` of all eight import nothing of
  `numga.wgsl` or `numga.render`; every number comes from CPU code. WGSL appears in three
  `render.py` files, as drawing: liquid crystals (`numga.wgsl.Shader` with `flow.trace_shader`, a
  line-integral convolution of the director's grain, `render.py:47-103`), mhd_sphere (a
  `meshes.Colour` fragment for current bands and field lines, `render.py:34-45`), electrokinetics
  (`flow.layer` streaks, `render.py:166, 340`). Upstream's tests call these renderers, so they need
  a GPU; the ports draw on the CPU (`examples/numga/src/contour.rs`; streaks are drawn locally in
  `fluids_dec_stokes/main.rs`, `electromagnetism_lie_advection/main.rs`, `fluids_eigen_fluids/main.rs`,
  there is no shared streak layer).
- **No derivative is taken by a tool**: no `derivative(`, no `jax.grad`/`jvp`/`vjp` in any of the
  eight (grep). JAX appears in liquid crystals and skyrmions only as `jax.jit` + `jax.lax.scan`
  (speed) and `jax.random` (skyrmions' thermal noise). What derivatives exist are written by hand
  (section 5 of each).
- **numga's sparse `solve`** is `scipy.sparse.linalg.splu` with the factors kept on the operator
  (`SparseExtensor.factors`, a dict filled at the first `solve`, `numga/sparse/extensor.py:56-70,
  423-435`); a new operator object starts with an empty dict. gax's counterpart is
  `SparseMap::factor()` → `SparseLu::solve` (`crates/gax-core/src/field/direct.rs:316, 132`;
  Gilbert–Peierls LU, minimum-degree order), kept by the caller; symmetric definite systems also
  solve by `SparseMap::solve` (CG).
- **numga's `dual()`** at this revision is the right complement times `(−1)^(negative generators
  in the blade)` (`numga/operator/factory.py:692-700`), with no zero on null blades. So in an
  algebra with null and no negative generators (convection, saltfingers, superfluid) it is gax's
  metric-free `dual()`; in a non-degenerate one (mhd_sphere, condensate, liquid crystals,
  skyrmions) it is gax's `hodge()` (guide §17); with both (electrokinetics, `x+y+t-w0v0`) it is
  `dual()` with the sign of `t` written by hand, as `relativity_radar.rs:76-83` does for
  `-t.dual()`. A custom algebra should list its basis in numga's order so the complements agree.
- **Leading batch axes** (`[n_channels] Scalar+[V]`, `[n_films]`, `[2]` components): gax's `Field`
  has no batch axis; the ports loop, or hold a `Vec`/array of fields (`par_map` in
  `examples/numga/src/parallel.rs` for independent cases).
- Upstream test times are from `…/survey/upstream-tests/STATUS` (seconds, all exit 0).

---

## fluids/convection

**1. What it computes.** Rayleigh–Bénard convection in a layer of unit depth, periodic along its
length (period 4), between a warm floor and a cool ceiling (Rayleigh number 2·10⁴, Prandtl 7). The
state is a stream function and a temperature on the vertices. Assembled once: the kinetic form of
the stream function (`∫ρ|v|²`), a viscous form (the lumped vorticity squared), a conduction form
(the linear-element stiffness, written as a thermal drive mapped to an entropy flux), the lumped
dual areas, the map from stream function to face velocity and the map from a face flux to the
outflow of each dual cell. Each step is an implicit midpoint: buoyancy's work on the corner flows
loads the flow solve, the midpoint flow advects entropy, a second solve conducts heat, and the
kinetic and potential energy, the dissipation, the heat moved and the entropy produced are
accumulated. `main()` runs 300 steps of `5·10⁻⁴` on 96 × 25 vertices and draws the rolls, the
growth of `∫ψ²` and the budget, whose residual stays at round-off.

**2. Algebra and kinds.** numga `Algebra("x+y+w0") * Algebra("v0m0s0")`, R(2,0,4), generators
`x y w v m s`. gax: a custom `algebra!` (`basis ex = 1, ey = 1, ew = 0, ev = 0, em = 0, es = 0`).
Kinds: `Scalar+`; `Point` = `Antivector-` (grade 5, 6 blades, intrinsic): vertices `((x, y) + w).dual()`,
the units `volume`, `mass`, `entropy`, parcels, velocities, corner flows; `Upright` = `Vector+`
on `[ex, ey]` (gradients, the readings `x`, `y`); `Drive` = `Bivector+` on the six blades with one
of `x y` and one of `v m s` (gravity's `−g·ym`, the thermal `−∇λ ∧ s`); `Flux` = `Antibivector-`
(grade 4, intrinsic); `unread = volume & mass & entropy`, `Antitrivector-` (grade 3); `Scalar-`
(the join of three corners with `unread`, twice the area). Maps: `Antivector- <- Scalar+`
(stream velocity), `Antivector- <- Antibivector-` (cell outflow), `Vector+ <- Antivector-`
(inertia), `Antibivector- <- Bivector+` (conductivity).

**3 and 4. Library features, and gax.**

| feature (numga) | gax |
|---|---|
| the product algebra, kinds by `derive.within` / `derive.touching` | has: `gax::algebra!` with null generators (`thermodynamics_contact_geometry.rs:28`, `math_invariant_decomposition.rs:51` declare such), kinds listed by blade, `intrinsic` per kind (ADR-051). numga's `within`/`touching` have no twin, the blades are listed (guide §17). No dense product is used (only `&`, `^`, `commutator`, scalar factors), so `no Multivector;` fits. Build cost of this 6-generator declaration not determined (no build allowed) |
| `mv.w.dual()`, `mv.v.dual()`, … | has: `dual()` (no negative generator here) |
| `Simplicial.loops([n]).product(Simplicial.chains([m]))` and `chains([n+1]).product(chains([m]))` | missing as a shared constructor (example crate): `gax::mesh::Topology::new` takes explicit faces; no port builds numga's staircase product (`surfaces_motor_loop.rs:109` and `electromagnetism_piezoelectric/scenes.rs:70` write open grids locally, with other face orders). The product's vertex numbering (`v_base · V_path + v_path`), diagonal and face order must be reproduced to pair `closed` with `opened` as upstream does (see point 7) |
| `incidence[2, 0]` (batch of three corner maps), `.mean(axis=0)`, `.adjugate()` of it | has: `Topology::incidence(2, 0)` (`map(j)`, `pick`, `assemble`), `means(2)`, the transpose of scalar cells (`transpose_with`, `weigh`) |
| `off[2, 0]` (the two vertices off each corner) | has, differently: read from `incidence(2, 0).pick(k, …)` with numga's local order (`local_complements`: corner 0 → 1, 2; 1 → 0, 2; 2 → 0, 1); no batch of complements. The gradient is a quotient, so the order's sign cancels |
| `boundary[2, 1] * (d[0] * vertices)` (sides) | has: `Topology::d(0)`, `facets(2)` |
| `reading(indices, 0)`, `interior[0]` | has: `SparseMap::selection`, `Topology::interior(0)` |
| `spdiag`, `cornersᵀ · diag(local[3, 3]) · corners` summed | has: `SparseMap::from_diagonal`, `from_triples` (repeated couplings add), `compose` |
| map cells between different kinds, applied to fields | has: `SparseMap::of` on cells `Point<(Scalar,)>`, `Point<(Flux,)>` |
| the dyads `readings * (readings & Point)`, `flux * (Drive & flux)` | has: a value times a scalar-valued slot expression is a map (guide §3, §10) |
| `holding`: `(interior * form * interior.adjugate()) * Scalar`, `.solve` every step | has: `factor()` once per operator, `SparseLu::solve` per step. Two operators (flow, heat), 2 208 free vertices each, 301 solves each. Both are symmetric positive definite, so CG also applies |
| `.sites.sum()`, field arithmetic | has: `Field::sum`, `zip_with`, `+`, `*` |
| `commutator`, `&`, `^`, `cast`, `norm` of a number | has |
| `np.random.default_rng(seed).standard_normal` | has, differently: `src/rng.rs` (`Draw::normal`); numpy's stream is not reproduced (README) |
| implicit midpoint stepping with a budget | written in the port; gax has no stepper for it (the shared `rk4` of `shared/mechanics_lie.rs:30` is explicit) |
| `contours`, `simplices.strokes` | drawing: `src/contour.rs`, canvas |

**5. Derivatives.** None. The forms are bilinear and assembled by hand as pullbacks
(`cornersᵀ · local · corners`); nothing is differentiated through the steps or the solves.

**6. Tests.** 2 functions, 1 assertion (`tests/examples/fluids/test_convection.py`), 2 s upstream.
- `test_gravity_pulls_mass_alone`: `y & (−ym).commutator(part)` is `−1, 0, 0` for `mass`, `volume`,
  `entropy`, `atol 1e-12`.
- `test_the_layer_steps_one_frame_and_draws`: `turning_over(3, 3)`, two states, one frame; no
  assertion (drawing and smoke).
- `main()` asserts nothing; its residual chart is fixed to `1e-15 … 1e-10`.
- The initial noise is a random draw (seed 1); no check depends on it.

**7. Size and difficulty.** `core.py` 185, `scenarios.py` 94 lines. About 0.8 of
`fluids_dec_stokes` (`stokes.rs` 289 + `scenes.rs` 194 + `main.rs` 381 + `tests.rs` 364). The hard
part is the declaration of the six-generator algebra with the right kinds and orientations, and the
strip pair. **Looks wrong upstream:** `layer` says `closed` and `opened` have "matching triangle
order", but `Simplicial.product` sorts each base edge before the staircase (`topology.py:468`), so
the seam edge `[n−1, 0]` of the loop becomes `[0, n−1]` and its quads are cut along the other
diagonal than the opened strip's last column `[n−1, n]`. Replaying lines 462-481 by hand for
`n = 4, m = 3` (script `…/survey/nbwork/strip.py`, no numga import) gives 4 of 16 faces, the
`2(m − 1)` of the seam column, whose closed corner lists are not the opened ones (face 12: closed
`(0,0) (0,1) (3,1)`, opened `(3,1) (3,0) (4,1)`). `forms` takes areas, gradients and flows from the
opened triangle `k` and gathers them with the closed triangle `k`'s corners (`core.py:90-109`), so
in that column the hat functions sit on the wrong vertices. The assembled forms stay symmetric and
their rows still sum to zero, so the budget closes and no test notices. Not confirmed by running
numga. A port has to choose: the same pairing (numga's numbers) or the edge shifts electrokinetics
uses. `saltfingers` has the same construction.

---

## fluids/electrokinetics

**1. What it computes.** Electrokinetic transport in charged channels: the double layer at a
charged wall, the flow an axial pressure drop or an axial electric field drives through it, and the
current each carries. On a periodic triangulated strip (vertex columns along, a chain across) it
solves, in order: the Poisson–Boltzmann equilibrium potential by a damped Newton iteration (20
steps, each a sparse solve); the coupled Stokes flow (stream function, viscous form on the lumped
vorticity) and charge conservation (induced potential) as one symmetric indefinite system with the
lower wall held, the upper wall sharing one unknown (the total flux) and one vertex's potential
pinned; then the period-averaged flux, the heat produced, the body forces, and a dye advected and
diffused by Crank–Nicolson. Three scenarios: three wavy channels with wall-charge waves in three
phases (64 × 41 vertices), a 28 × 32 grid of straight slits for the efficiency of power conversion
(3 × 41 vertices each), and a necked capillary with four dye runs (192 × 121 vertices).

**2. Algebra and kinds.** numga `Algebra("x+y+t-w0") * Algebra("v0")`, R(2,1,2), generators
`x y t w v`. gax: a custom `algebra!` (`basis ex = 1, ey = 1, et = -1, ew = 0, ev = 0`). Kinds:
`Scalar+`; `Point` = `Antivector-` (grade 4, 5 blades): `origin`, `axis`, `across`, `time`,
`volume`, vertices, edge displacements, velocities, parcels (`volume + charge · time`), forces;
`Plane` = `Vector+`, `Upright` = its `[ex, ey]` part (gradients); `Drive` = `Bivector+` on
`[ext, eyt, exv, eyv]` (the experiments `pump = xv`, `battery = xt`, corner drives `−∇λ ∧ t`);
`Rotation` = `Bivector+` on `[exy]`; `Flux` = `Antibivector-` (grade 3, 10 blades): currents,
channel flux, the patch `axis & across`; `unread = origin & time & volume`, `Antitrivector-`;
the join of two sides with `unread`, a number of intrinsic orientation (the source's comment says
`Antiscalar-`). Maps: `Flux- <- Rotation+`, `Plane+ <- Point-`, `Point- <- Plane+`.

**3 and 4. Library features, and gax.**

| feature (numga) | gax |
|---|---|
| the algebra and its sub-kinds | has: `gax::algebra!`, five generators, kinds by blade, `intrinsic` per kind |
| `mv.w.dual()`, `mv.x.dual()`, `mv.v.dual()`, `time = -mv.t.dual()` | has, differently: `dual()`; numga's sign on `t` cancels its own minus, so `time` is `et.dual()` (`relativity_radar.rs:76-83`). No other blade holding `t` is dualized in `core.py` |
| `Simplicial.loops([n]).product(Simplicial.chains([m]))` | missing as a shared constructor (example crate), as convection. Here one closed strip only: the seam is carried by a shift per edge (`strip`, `core.py:61-63`: an edge whose ends are more than one column apart gets `∓period`), so no opened copy is paired |
| `d[0]`, `boundary[2, 1]`, `incidence[2, 0]` with `sum`/`mean`, `interior[0]` | has: `Topology::d(0)`, `facets(2)`, `incidence(2, 0)`, `means(2)`, `interior(0)` |
| `vertex_form`: `cornersᵀ · diag(local[3, 3]) · corners` | has: `SparseMap::from_triples`, or `Incidence::map(a)` transposed and composed |
| Newton's linear solve, a new operator every iteration (`(outflow + dual_areas * susceptibility) * Scalar`) | has: `SparseMap::solve` (CG, the operator is symmetric positive definite) or `factor()` per iteration; 20 per channel |
| `coupled_solution` (`numerical.py`): scipy `bmat` of four blocks reduced by two bases, `spsolve` per case, no factors kept | has: `BlockMap::new((a, b), (c, d))` + `factor()`/`solve_direct` (`field/block.rs:119, 193, 215`; `fluids_dec_stokes` solves a saddle this way). The bases (free vertices plus one shared column; all vertices but one) are scalar `SparseMap`s composed on both sides. numga leaves its own library for this; gax does not. gax can keep the factors over the two drives, upstream refactors per drive |
| Crank–Nicolson dye: `backward_step.solve(forward_step * dye)`, non-symmetric (advection), factors kept, one operator per run | has: `factor()` once per run, `SparseLu::solve` per step (LU of any nonsingular square cells, fields.md) |
| batches: 3 channels; `[28, 32]` slits × 2 drives; 4 dye runs | has, differently: loops or `par_map`; 896 slits × (20 Newton solves + one block solve for two drives) |
| `commutator`, `&`, `^`, the dyads, `norm` of a number, scalar `exp`, `tanh`, `square_root` | has (`f64` for the scalar functions) |
| sizes | not determined: the capillary's block system has 46 080 unknowns (22 848 free + 1 stream, 23 231 potential) and each dye operator 23 232; the largest system fields.md reports for gax's LU is 11 720 unknowns. Whether gax's LU factors these in a time that suits a start-up could not be told without running; the README's "Scale" allows a smaller capillary with the tests at upstream's sizes |
| `flow.layer` streaks, `contours`, `simplices` | drawing |

**5. Derivatives.** One, by hand: the Newton step of the Poisson–Boltzmann residual
`K φ − A Σ z c₀ e^(−zφ) − q` over all vertex potentials (2 624 per wavy channel, 23 232 in the
capillary), whose Jacobian `K + A Σ z² c` is written out (`double_layer`, `core.py:145-149`: a
diagonal added to the stiffness). gax: by hand as upstream (one line); `field::jacobian_of_terms`
over one-site terms would give the same diagonal and is not needed. Nothing is differentiated
through time steps; the Newton iteration differentiates the residual, not a solve.

**6. Tests.** 1 function, 3 assertions (`test_electrokinetics.py`), 3 s upstream. On a strip of
4 × 3 vertices, three channels: heat produced equals electric power, `|ΔP| < 1e-10 · P` for each
channel; every vertex has weight one, `< 1e-12`; one drawn frame is an RGB image
(`frame.ndim == 3 and frame.shape[-1] == 3`, drawing).
The figure `flow_figure` is only built and closed. No random draw. `main()` adds (not in the
tests): osmotic and electric force across the channel cancel to 10 % of the osmotic maximum;
pumped rates `> 0`, `≈ 0` (within 5 % of the first), `< 0` for the three phases; heat equals
electric power to `1e-10`; the largest slit efficiency is `0.064 ± 3e-3`; the dye's total is kept to
`1e-10` relative over 300 steps.

**7. Size and difficulty.** `core.py` 268, `numerical.py` 69, `scenarios.py` 256 lines; the
largest of the eight. About 1.5 of `fluids_dec_stokes`. The hard part is the reduced block system
(the shared upper-wall unknown and the pinned potential) and the sizes of the capillary. Fragile:
the efficiency check compares a 3-column slit at 41 vertices across with a literature number to
5 %; `strip`'s seam test (`|column step| > 1`) fails for two columns, which no scenario uses.

---

## fluids/liquid_crystals

**1. What it computes.** A nematic film in the plane: at each vertex the alignment is a symmetric
traceless map of directions (the mean projector on the molecular axis less half the identity,
scaled by the order), which vanishes at a defect's core. The Landau–de Gennes free energy is a
bulk well `(tr Q² − ½)²` on the dual areas plus an elastic term `tr(Q · K Q)` with `K` the
linear-element stiffness. Three evolutions: a relaxation by local turns only (the energy's slope
with respect to a bivector turn, solved against a rotational friction form, applied as a rotor
to the map: orientation changes, order does not); the full relaxation by the molecular field; and
an active film, where the divergence of the active stress over a substrate drag gives a velocity
that advects and corotates the alignment (explicit midpoint steps, boundary vertices held).
Defects are found as triangles around which `Q(x)` winds, located by linear interpolation.
`main()` shows a pair of opposite half-charge defects under virtual turns, turn relaxation, and
three activities (0, ±0.4); `dense()` a crowded active film from random plane waves.

**2. Algebra and kinds.** numga `Algebra("x+y+")` on `JaxContext` = `gax::vga2d`. `Scalar+`;
`Point` = `Antivector-` = `vga2d::intrinsic::Vector` (vertices as `mv.vector(coordinates).dual()`,
directors, velocities); `Plane` = `Vector+` (gradients, wavevectors); `Turn` = `Bivector+`
(angular velocities, the probe, windings); `Couple` = `Antibivector-` = `vga2d::intrinsic::Scalar`;
`Order` = `Point- <- Point-`, a map as the value at each site; `Slope` = `Scalar+ <- Turn+`; the
pairing `work = Couple & Turn`, `Scalar+ <- (Couple-, Turn+)`; friction, a form
`Scalar+ <- (Turn+, Turn+)`.

**3 and 4. Library features, and gax.**

| feature (numga) | gax |
|---|---|
| a field whose values are maps, `(Point- <- Point-)[V]`, with a scalar sparse map acting on it (`stiffness * order`) | has: `Field<M>` takes any extensor, slots included (`field/mod.rs:105`); `SparseMap::weigh` scales any `X: Extensor` by scalar cells (`field/sparse.rs:392`) |
| composition `order(order)`, `molecular(tangent)`, `.trace()`, `.trace(0, 1)` on a two-slot map, `.contract(1, 2)` | has: `of`, `trace`, `trace_at::<0>()`, `contract()` (guide §3; `crates/gax-core/src/extensor.rs:270, 906`) |
| `order.commutator(Turn)`, `Point.commutator(Turn)`, `Point.reverse()` with open slots | has: operations on maps and slots (`Turn::slot()`), guide §10 |
| `rotor >> order(rotor << Point)` | has: moving a map, `(m >> f).of(m << K::slot())` (guide §10) |
| `.dual()`, `.dual_inverse()` | has: `hodge()`, `hodge_inverse()` (non-degenerate) |
| rotor `log`, bivector `exp`, `normalized` | has (`log` on `Unit` versors, guide §6) |
| `friction.solve(-slope)` (a form on turns against a slope), `work.solve(-slope)` (a pairing, returning the couple) | has: a form's and a pairing's `solve` (`extensor.rs:607, 648`, guide §6); both are 1 × 1 in the plane |
| `shapes.box([axis, axis])` = `Simplicial.grid` + `outward` | missing as a shared constructor (example crate): numga's grid numbering, diagonal and face order; `outward` is a sign test per triangle |
| `d[0]`, `d[1]`, `boundary[2, 1]`, `incidence[1, 0]`, `incidence[2, 0]`, `exterior[0]`, `reading` | has: `Topology::d`, `facets(2)`, `incidence`, `exterior(0)`, `SparseMap::selection` |
| assembly of the stiffness from corner gradients | has: `from_triples`; it is the cotangent stiffness, so `dec::Geometry::stiffness(0)` would also give it (not needed) |
| explicit midpoint steps, `jax.jit` + `jax.lax.scan` | plain loops in the port; a batch of 3 films is 3 fields |
| `np.random.default_rng(7)`: `normal`, `uniform` (the dense film's 32 waves) | has, differently: `src/rng.rs` |
| the grain shader (`numga.wgsl.Shader`, `flow.trace_shader`) | drawing; a CPU drawing of the director texture has to be written (strokes along the axis, or a line-integral convolution on the canvas) |

**5. Derivatives.** Two, both by hand, neither through a step or a solve.
- The molecular field, minus the free energy's derivative with respect to the alignment map at
  each vertex per unit area (`molecular_field`, `core.py:102-107`): 4 coefficients × 2 401 vertices
  (49²; 4 225 for the dense film). Written out: `−2·bulk·(tr Q² − ½) Q − elastic·K Q / A`.
- The slope with respect to a local turn, a form `Scalar <- Turn` per vertex (`turn_slope`,
  `core.py:110-116`): the commutator of the map with the turn on both of its sides, traced
  against the molecular field.
gax: by hand as upstream. To check them, `field::gradient_of_sum` over the per-vertex and
per-triangle terms would give the first (a field energy that is a sum of local terms), and
`gax::jet` on the one angle of a virtual turn the second (upstream only draws that comparison,
`draw_derivative`).

**6. Tests.** 1 function, 2 assertions (`test_liquid_crystals.py`), 7 s upstream. On a 3 × 3 film:
the pair's free energy is finite; a turn-relaxation frame and a driven frame draw as RGB images
(drawing). `windings`, `turn_relaxation` (2 frames, 1 substep) and `evolution` are run without
numeric checks. No random draw in the test. `main()` adds: the turn relaxation's energy never
rises over 61 frames; `tr Q²` is kept to `1e-6` by it; the passive film's energy never rises;
every triangle of the passive film's last state winds less than 0.01 (the pair has annihilated).
`dense()` adds: energies finite, the last state's trace below `1e-6`; it starts from a random draw.

**7. Size and difficulty.** `core.py` 234, `scenarios.py` 179 lines. About 1.2 of
`fluids_projective_sphere_flow` (`flow.rs` 502 + `main.rs` 276 + `tests.rs` 177). The hard part is
typing the maps with open slots (commutators and traces of two-slot maps) so that each lands in a
declared kind of `vga2d`. Fragile: the last `main()` check needs the defect pair to have met by
frame 91 with explicit steps of 0.015; it is deterministic, with no stated margin.

---

## fluids/mhd_sphere

**1. What it computes.** Incompressible magnetohydrodynamics on the unit sphere in the
vorticity–flux form: the state is two vertex functions, the vorticity and the magnetic flux
function (whose contours are field lines). Each rate evaluation recovers the stream function from
the vorticity by a Poisson solve, the current density as the lumped Laplacian of the flux, and
forms the vorticity's rate (advection bracket of stream and vorticity, minus the Lorentz bracket of
flux and current, minus viscosity times the Laplacian) and the flux's rate (advection by the flow,
minus resistivity times the current). The bracket integrates one function's gradient against the
other's tangent flow over each triangle and projects to dual cells. Time stepping is classical RK4.
`main()` starts a degree-three zonal flow and an equatorial dipole on the icosphere of level 5
(10 242 vertices, 20 480 triangles), runs 450 steps of 0.02 and draws the winding of the field
into bands and the two energies.

**2. Algebra and kinds.** numga `STA` (`x+y+z+t-`) = `gax::sta`. `Scalar+` = `sta::Scalar`;
`Plane` = `Vector+` within `x y z` = `sta::Vector` with zero `e4` (gax has no spatial part of STA's
vectors; its parts are `ScreenSlice`, `Screen`, `Phasor`, guide §9); `Point` = `Plane.derive.dual`,
the trivectors `yzt zxt xyt`, intrinsic = `sta::intrinsic::Trivector` with zero `e123` (vertices,
sides, tangent velocities); `Patch` = `Antibivector-` = `sta::intrinsic::Bivector` (the join of two
sides, on `xt yt zt`); `Antiscalar-` = the intrinsic pseudoscalar. Maps: `Plane+ <- Scalar+`
(gradient, cells F ← V), `Point- <- Scalar+` (velocity), `Plane+ <- Point-` (`areas * Point.dual()`),
`Antiscalar- <- Scalar+` (stiffness and mass, correlations V ← V).

**3 and 4. Library features, and gax.**

| feature (numga) | gax |
|---|---|
| `shapes.sphere(5)` | has, differently (example crate): `shared/simplicial.rs::icosphere(levels)` pushes the vertices out after each split as upstream does, from another icosahedron: upstream's is `polytope((3, 5))` (a Coxeter orbit with faces from scipy's `ConvexHull`, `shapes.py:310-340`), so vertex order and the placing in space differ. The initial state reads `z` and `x`, so numbers differ in detail; no check depends on it |
| `Point.dual()`, `Scalar.dual()` as maps | has: `hodge()` of a slot (STA is non-degenerate; guide §17) |
| `patches.antinorm()` on an `Antibivector-` of STA | has, differently: not `ideal_norm` (that is PGA's points and directions only, `crates/gax-core/src/ops.rs:237-261`). The patch lies on `xt yt zt`, where `x ~x < 0`; numga's antinorm is the norm of the dual, gax's `norm()` is `sqrt(|⟨x ~x⟩₀|)` (`ops.rs:228-234`), the same number here; or `patch.hodge().norm()` |
| `(sides \| patches.inverse()) / 2`, `Plane ^ (patches / areas)` | has: `|`, `inverse`, `^` between `sta` kinds, with a slot for the map |
| `spdiag(gradients * Scalar) * incidence[2, 0]` summed; `incidence[2, 0].mean`, its `adjugate` | has: `Incidence::assemble(\|f, k\| cell)`, `means(2)` and its transpose |
| `velocity.adjugate()(momentum(velocity))`: the adjugate of `(Point- <- Scalar+)[F <- V]` is `(Antiscalar- <- Plane+)[V <- F]` | has: `SparseMap::adjugate` (ADR-053) and `compose`; the complements (trivector/vector, scalar/pseudoscalar) are full kinds of `sta` |
| `stiffness.diagonal() * reference` (pin vertex 0 by doubling its diagonal) | has, differently: no `SparseMap::diagonal`; read the `(0, 0)` cell from `couplings()` and add it with `from_triples` |
| `.solve` on correlations `Antiscalar- <- Scalar+` | has: `factor()`/`solve` take a map of a kind to its complement (fields.md, "Solving"; ADR-056) |
| kept factorizations | see below |
| RK4 on a pair of fields | has (example crate): `shared/mechanics_lie.rs:30` `rk4` with `Pair` (`:44`) steps fields |
| `&` of fields with `.sites.sum()` for energies and invariants | has |
| `meshes.Colour` shader, `solids.draw` | drawing: `src/scene3.rs`, contours on the sphere to be drawn on the CPU |

**How it uses kept factorizations.** `Surface` (a `NamedTuple`) holds two operators that are solved
against, `mass` and `pinned_stiffness`, built once in `surface()`. numga's sparse `solve` runs
`splu` at the first call and stores the factors in the operator's `factors` dict
(`numga/sparse/extensor.py:423-435`), so every later call only substitutes. Per `rate`:
`stream_function` is one substitution with `pinned_stiffness`, `laplacian` is one with `mass`,
called twice (current, and the viscous term). Per RK4 step four rates: 4 Poisson substitutions and
8 mass substitutions; over 450 steps 1 800 and 3 600, each on 10 242 unknowns, against two
factorizations in all. `mass` is diagonal (`spdiag(dual_areas * Scalar.dual())`), so its "LU" is a
division per vertex; only the pinned stiffness has real factors. `energies` solves once more with a
batch of 113 right-hand sides in one call, and each drawn frame takes one mass substitution. gax:
`pinned.factor()` kept in the surface struct and `SparseLu::solve` per call; the mass by a
`zip_with` division, or its own `factor()`. Nothing is refactored at any point, and no
factorization is differentiated.

**5. Derivatives.** None.

**6. Tests.** 1 function, 1 assertion (`test_mhd_sphere.py`), 2 s upstream: on the level-1 sphere
(42 vertices) one RK4 step, the energies, one frame and the chart; the assertion is that one frame
came out (drawing and smoke). No random draw. `main()` adds, at a quarter of the run and with
viscosity and resistivity zero: the rates of total energy, cross helicity and mean-square flux
vanish to `1e-11` of the exchange scale `|current · M · {stream, flux}|`; and with dissipation the
total energy falls at every recorded frame.

**7. Size and difficulty.** `core.py` 107, `scenarios.py` 95 lines; the smallest of the eight.
About the size of `fluids_sphere_vortices.rs` (631 lines), or 0.6 of
`fluids_projective_sphere_flow`. The hard part is the orientation and sign bookkeeping of the STA
kinds so that the bracket is exactly antisymmetric (the `1e-11` invariants). Nothing looks wrong;
the explicit RK4 with `dt = 0.02` on thin current sheets has no stated stability margin.

---

## fluids/saltfingers

**1. What it computes.** Double-diffusive convection: warm salty water over cold fresh water in a
tank of unit depth, periodic along its length (period 2). The layering is stable in density, yet
heat leaves a displaced parcel far faster than salt does (salt diffusivity 0.1 of heat's), so the
interface breaks into narrow salt fingers. The state is a stream function, a temperature and a
salinity on the vertices. The operators are convection's, with a salt diffusion form beside the
conduction form. Each step is implicit Euler in three solves: the flow (inertia over `dt` plus
viscosity, loaded by gravity's power on the corner flows of the parcels), then heat and salt, each
loaded by the advected quantity read from one whole-parcel flux `velocity & parcels` through the
dual-cell outflow. `main()` runs 360 steps of `6·10⁻⁵` on 136 × 69 vertices (Rayleigh 5·10⁵,
Prandtl 7, density ratio 2) and draws the fingers.

**2. Algebra and kinds.** numga `Algebra("x+y+w0") * Algebra("v0m0s0n0")`, R(2,0,5), seven
generators `x y w v m s n`. gax: a custom `algebra!` (`ex = 1, ey = 1`, five null). Kinds as
convection, one grade up: `Point` = `Antivector-` (grade 6, 7 blades): vertices, `volume`, `mass`,
`entropy`, `salt`, parcels, velocities, flows; `Upright` = `Vector+` on `[ex, ey]`; `Drive` =
`Bivector+` on the 8 blades with one of `x y` and one of `v m s n`; `Flux` = `Antibivector-`
(grade 5, 21 blades); `unread = volume & mass & entropy & salt` (grade 3, one blade; the source's
comment says `Trivector-`); the join of three corners with `unread`, a number of intrinsic
orientation. Maps: `Point- <- Scalar+`, `Point- <- Flux-` (7 × 21 per cell), `Plane+ <- Point-`,
`Flux- <- Drive+` (conductivity and diffusivity).

**3 and 4. Library features, and gax.** Everything in convection's table applies unchanged
(`tank_operators` is `forms` with one more form; `plumbing.tank` is convection's strip pair, with
`closing`/`opening` readings between the two vertex sets). What differs:

| feature (numga) | gax |
|---|---|
| the seven-generator algebra | has: `gax::algebra!` (up to 32 generators, guide §12), kinds by blade, `no Multivector;`. Only `&`, `^`, `commutator` between the listed kinds are used, no geometric product of full grades. Build cost of this declaration not determined (the guide's figures for 7 generators, 30–60 s and 2.5–4.5 GB, are for dense kinds) |
| `Simplicial.loops([n]).product(chains([m]))` paired with `chains([n+1]).product(chains([m]))` | missing as a shared constructor (example crate), as convection, with the same seam question (below) |
| `wall_solver`: `(interior * form * interior.adjugate()) * Scalar`, solved with held wall values every step | has: `SparseMap::selection` + `compose`, `factor()` once per operator and `SparseLu::solve` per step. Three operators (flow, heat, salt) of 9 112 free vertices, 360 solves each, three factorizations in all. All three are symmetric positive definite, so `SparseMap::solve` (CG) also applies |
| `kinetic * vorticity` (a product of two sparse scalar maps) | has: `compose` |
| `mv.s & outflow`, `mv.n & outflow` (reading two quantities from one flux) | has: `&` of a vector with a field of `Point` |
| `rng.standard_normal` (seed 1) on the salinity | has, differently: `src/rng.rs` |
| implicit Euler stepping | written in the port |

**5. Derivatives.** None.

**6. Tests.** 2 functions, 1 assertion statement run four times (`test_saltfingers.py`), 2 s
upstream.
- `test_gravity_pulls_mass_alone`: `y & (−ym).commutator(part)` is `−1, 0, 0, 0` for `mass`,
  `volume`, `entropy`, `salt`, `< 1e-12`.
- `test_the_tank_steps_one_frame_and_draws`: a 3 × 3 tank, one frame, the still and the animation
  drawn; no assertion (drawing and smoke). Its noise is a random draw; nothing is checked on it.
- `main()` adds the same gravity check, and two facts of the run that depend on the dynamics and
  on the draw: the mid-depth salinity ranges over more than 0.9 of the contrast at the last frame,
  and the temperature's variance there is under a quarter of the salinity's.

**7. Size and difficulty.** `core.py` 157, `plumbing.py` 23, `scenarios.py` 89 lines. On its own
about 0.8 of `fluids_dec_stokes`; sharing a module with convection (algebra aside, the operators
differ by one form and one quantity) about half of that. The hard part is the seven-generator
declaration and its build cost, then the run time of 1 080 solves on 9 112 unknowns. **The seam
mismatch described under convection is here too** (`tank_operators`, `core.py:78-99`: geometry
from `opened`, corners from `closed`, paired by face index). Fragile: the two `main()` checks are
on a noise-seeded instability with numpy's stream, which the port does not reproduce; they are
thresholds with room, not equalities.

---

## fluids/superfluid

**1. What it computes.** Helium II as two interpenetrating fluids in a planar cavity: a superfluid
component that carries mass and no entropy, a normal component that carries the rest of the mass
and all of the entropy. The state is the perturbation of mass and entropy per volume at each
vertex; a thermodynamic stiffness (compression at fixed specific entropy plus heating at fixed
density, two dyads) maps it to chemical potential and temperature; minus their gradient wedged
with the potentials is a bivector drive whose commutator with each component's parcel accelerates
it; the joined flux leaves each dual cell. Without dissipation this carries second sound (a
temperature wave) and, where a porous wall clamps the normal fluid, fourth sound. The sound speeds
come from a 2 × 2 generalized eigenproblem (parcel mobility against compliance) over tabulated
helium data at eight temperatures. `main()` runs a heat pulse and a steady heater (the fountain
effect) on 65 × 33 vertices, 1 400 explicit steps each.

**2. Algebra and kinds.** numga `Algebra("x+y+w0") * Algebra("m0s0")`, R(2,0,3), generators
`x y w m s`. gax: a custom `algebra!` (`ex = 1, ey = 1, ew = 0, em = 0, es = 0`). Kinds: `Scalar+`;
`Point` = `Antivector-` (grade 4, 5 blades): vertices, velocities; `State` = the duals of `m` and
`s`, a two-blade part of the antivectors, intrinsic (state, parcels, supply); `Potential` =
`Vector+` on `[em, es]`; `Upright` = `Vector+` on `[ex, ey]` (gradients); the drive, `Bivector+`
on `xm xs ym ys`; the flux, `Antibivector-` (grade 3); `unread = mass & entropy` (grade 3); the
join of three corners with it, a number of intrinsic orientation. Maps: the stiffness
`Potential+ <- State-`, compliance and mobility `State- <- Potential+`, and the two forms
`Scalar+ <- (Potential+, Potential+)`.

**3 and 4. Library features, and gax.**

| feature (numga) | gax |
|---|---|
| the product algebra and its parts | has: `gax::algebra!`, five generators, parts of a grade listed by blade (`State`, `Potential`, `Upright`), `intrinsic` per kind |
| `mv.w.dual()`, `mv.m.dual()`, `(mv.x + mv.y).dual()` | has: `dual()` (no negative generator) |
| the dyads `m * (m & State)`, `heating * (heating & State)`, `parcels * (Potential & parcels)` | has: a value times a scalar-valued slot expression (guide §3) |
| `stiffness.inverse()` (dense, 2 × 2, between different kinds) | has: `inverse` on a map (guide §6) |
| `(Potential & mobility(Potential)).eigh(Potential & compliance(Potential))`: generalized symmetric eigenvalues of one form against another, ascending | has: `Form::eigh(metric)` (`crates/gax-core/src/extensor.rs:395`, `linalg::eigh_generalized`). The metric (compliance) is definite; the mobility form has rank one for the powder case, which a generalized solve allows |
| batch of 8 temperatures on dense maps | has, differently: a loop over 8 |
| `Simplicial.grid((n_rows, n_columns))` | missing as a shared constructor (example crate): numga's grid numbering, diagonal and face order (the same family as convection's product; `grid` is `chains × chains`). An open grid, no seam |
| `incidence[2, 0]`, its `adjugate`, `off[2, 0]` | has: `Topology::incidence(2, 0)`; `off` read from it as in convection |
| `.cast(Upright)`, `.norm()` of a number | has: `cast::<Upright>()`, `abs` |
| `drive.commutator(parcels)`, `velocities & parcels`, `gradients ^ flux` on fields with a leading axis of 2 components | has: per component, two fields |
| the explicit staggered step | a plain loop; no solve, no factorization |
| `stack`, tables as numpy arrays (Donnelly and Barenghi 1998) | constants in the port |

**5. Derivatives.** None. The stiffness is written as two dyads from tabulated coefficients, not
taken as the second derivative of an energy.

**6. Tests.** 3 functions, 6 assertions (`test_superfluid.py`), 2 s upstream. No random draw.
- `test_drives_push_parcels_by_what_they_hold`: the forces of the drives `−xm`, `−xs` on the two
  parcels are minus their masses and `(0, −ρσ)`, `< 1e-12`; on the whole liquid, force plus
  `(m, s) & liquid` vanishes (Gibbs–Duhem), `< 1e-12`.
- `test_sounds_match_measurements`: over 8 temperatures, the upper bulk eigenvalue is the tabulated
  first sound squared to `1e-8` relative; the lower one the second sound squared to 12 %; the
  powder's upper one the fourth sound squared to 2 %. Then a figure (drawing).
- `test_pulse_steps_one_frame_and_draws`: a 5 × 3 cavity, two states, one frame is an RGB image
  (drawing).
- `main()` adds: mass and entropy totals kept to `1e-10` over the pulse; the fountain pressure
  against the thermometer's mean within 15 % over the second half of the heater run.

**7. Size and difficulty.** `core.py` 109, `scenarios.py` 256 lines (tables and two scenes). About
the size of `fluids_kirchhoff.rs` (605 lines). The hard part is declaring the five-generator
algebra so that `State`, `Potential` and the forms between them are kinds the dense `inverse` and
`eigh` accept. Fragile: the time step is half the first-sound crossing time of a cell
(`courant · Δx / c₁` = `0.5 · 0.25 / 231.3`), an explicit scheme with that one margin; the second-sound tolerance of
12 % is the model's, not a numerical one.

---

## quantum/condensate

**1. What it computes.** A Bose–Einstein condensate in a slightly elliptical harmonic trap,
stirred in a rotating frame: the damped Gross–Pitaevskii equation at unit atom number on a
triangulated disk. The wave at each vertex is a vector of an internal plane `ab` (its two real
components); the imaginary unit is the product with `ab`, and one even element
`(damping − ab) / (1 + damping²)` carries both the phase precession and the dissipation. The
kinetic, trap and rotational-drag terms are assembled once as a sparse operator with
`Wave <- Wave` cells and advanced by Crank–Nicolson (one constant non-symmetric solve per step);
the contact repulsion less the instantaneous chemical potential is explicit, and the wave is
renormalized each step. Vortices are counted as triangles around which the phase winds a whole
turn (logarithms of the edge rotors summed around the boundary). `main()` runs 700 steps of 0.04
on a disk of radius 8 (rotation 0.9, repulsion 200) and compares the vortex count inside radius 4
with Feynman's `Ω r²`.

**2. Algebra and kinds.** numga `Algebra("x+y+") * Algebra("a+b+")`, R(4,0), generators
`x y a b`. gax: a custom `algebra!` (`ex = 1, ey = 1, ea = 1, eb = 1`); no standard algebra has
this split. Kinds: `Scalar+`; `Plane` = `Vector+` (gradients, on `x y`); `Point` = `Antivector-`
(grade 3; vertices and displacements are combinations of `x.dual()` and `y.dual()`, no projective
weight); `Wave` = `Vector+` on `[ea, eb]`; `Turn` = `Bivector+` on `[eab]`; the phase response and
the edge rotors, scalar plus `eab` (`Even+`); `wave_plane = a.dual() & b.dual()`, `Antibivector-`;
twice the area `(side & side) & wave_plane`, a number of intrinsic orientation. Maps:
`mobility = Plane.dual()`, `Point- <- Plane+`; the cells `Wave+ <- Wave+`.

**3 and 4. Library features, and gax.**

| feature (numga) | gax |
|---|---|
| the product algebra with `Wave`, `Turn` as parts within `a b` | has: `gax::algebra!`, four generators (the full multivector has 16 coefficients, so dense kinds cost nothing here), parts by blade |
| `mv.x.dual()`, `Plane.dual()` as a map | has: `hodge()` (non-degenerate, all positive, so it is also `dual()`) |
| `double_areas.antinorm()` on a number of intrinsic orientation; `centroids.antinorm()` on `Point-` of R(4,0) | has, differently: not `ideal_norm` (PGA2D/PGA3D points and directions only, `crates/gax-core/src/ops.rs:237-261`). numga's antinorm is the norm of the dual; in a positive definite algebra the dual keeps the norm, so both are gax's `norm()` (`ops.rs:228-234`; the absolute value for the number) |
| `shapes.concentric_disk([8.0], 36)` | has (example crate): `Mesh::concentric_disk(boundaries, divisions)` (`examples/numga/src/mesh/disks.rs:64`), then `with_vertices` (`mesh.rs:107`) to place the vertices as `Point`s of the custom algebra. The winding check (`−1` on every vortex) depends on the triangles' sense and on the port keeping `a → b` as the positive turn |
| `corner_assembly`: `cornersᵀ · diag(local[3, 3]) · corners` with `Wave <- Wave` cells | has: `SparseMap::from_triples` with map-valued cells (repeats add), or `Incidence::map` composed |
| `kinetic * Wave`, `Wave * mv.ab`, `local_energy * phase_response` (a map times an even element, on the output side) | has: products with an open slot (`Wave::slot() * ab`), a map times a value (guide §10); the product of the `[ea, eb]` part with `[1, eab]` has to close in `Wave`, which the declaration decides (parts land in a part where they close, guide §9) |
| `implicit.solve(forcing)`: one constant operator, non-symmetric (the drag and the `ab` terms), 2 unknowns per vertex, factors kept over 700 steps | has: `factor()` once, `SparseLu::solve` per step (LU of square cells of any kind to itself, fields.md). 3 626 vertices by the shape's ring formula (computed from `shapes.py:177-200` by hand, not run), 7 252 unknowns. CG does not apply |
| `wave.scalar_norm_squared()`, `wave.scalar_product(energy_wave).sites.sum()` | has: `norm_squared`, `|` of two vectors, `Field::sum` |
| `(mv.ab * angle).exp()`, `rotor >> mv.a`, `(tail * head).normalized().log()` | has: a `versor` kind of scalar plus bivector blades gets `exp`/`log` from the generator (`crates/gax-gen/src/emit_values.rs:1039`; `crates/gax/tests/intrinsic_closed.rs:71-74` does it for `[1, e12]` of the plane). For `[1, eab]` inside R(4,0), which declared kind the logarithm lands in (`Turn` or the full bivector) was not determined (no build) |
| `incidence[1, 0] * wave`, `boundary[2, 1] * edge_turns` summed | has: `Topology::incidence(1, 0)`, `facets(2)` (or `d(1)`) |
| `np.random.default_rng(0).standard_normal` (amplitude and phase noise) | has, differently: `src/rng.rs` |
| `render.py`: densities smoothed onto pixels | drawing (canvas) |

**5. Derivatives.** None by a tool. `linear_energy(wave)` plus the repulsion term is the energy's
derivative with respect to the wave, written out as an operator (it is linear but for the density
factor); the chemical potential is its pairing with the wave. Nothing is differentiated through
the steps or the solve.

**6. Tests.** 1 function, 3 assertions (`test_condensate.py`), 5 s upstream. On a disk of 2 rings,
one step: the atom count is 1, `< 1e-10`; two frames come out and the last is
`n_pixels × n_pixels × 3` (drawing); `vortex_counts` and a figure run without checks. The initial
cloud is a random draw (seed 0); the atom count does not depend on it. `main()` adds: atom count 1
to `1e-10` after 700 steps; windings are `−1` on vortex triangles and 0 elsewhere, `< 1e-6`; the
count inside radius 4 is within 20 % of 14.4. The last depends on the draw and on the dynamics.

**7. Size and difficulty.** `core.py` 134, `scenarios.py` 116 lines. About the size of
`quantum_graphene.rs` (621 lines). The hard part is the non-symmetric block operator with
`Wave <- Wave` cells built from products with `ab`, and its kept LU. Fragile: the vortex count
compares a noise-seeded lattice with a continuum estimate at 20 %, and the port's random stream is
not numpy's; the port should state its own count.

---

## quantum/skyrmions

**1. What it computes.** A chiral magnet on a triangular lattice wrapped into a torus: unit spins
at the vertices, coupled along each bond through a carrier rotor that turns the neighbour's spin
about the bond (Heisenberg exchange and the Dzyaloshinskii–Moriya twist in one rotor), plus a
Zeeman field across the film. The dynamics is Landau–Lifshitz–Gilbert as rotor steps: each
substep forms the effective field (the transported neighbour spins gathered at each site), adds a
thermal kick and a current's drift term (the spin field's derivative along the drift, from the
triangles' gradients), adds Gilbert damping as a commutator with the spin's plane, exponentiates
the turning rate and turns the spin, so unit norm holds exactly. The topological charge is the
sum over triangles of the solid angle of three spins, from the logarithm of a product of three
half-turn rotors. `main()` anneals noise into a skyrmion crystal, compares three regimes, sweeps
the field through the phases and drives the crystal with a current, on 48 × 48 sites.

**2. Algebra and kinds.** numga `VGA3D` on `JaxContext` (x64) = `gax::vga3d`. `Scalar+`; `Point`
= `Antivector-` = `vga3d::intrinsic::Bivector` (bond steps, drift); `Spin` = `Antibivector-` =
`vga3d::intrinsic::Vector`; `Field` = `Bivector+` = `vga3d::Bivector` (effective, applied and
thermal fields, turning rates, `film = xy`); `Rotor+` (carriers, step rotors, holonomies);
`Plane` = `Vector+` (gradients). Maps: `exchange = Spin.dual()`, `Field+ <- Spin-`.

**3 and 4. Library features, and gax.**

| feature (numga) | gax |
|---|---|
| `shapes.flat_torus(48, 48)` = `Simplicial.torus((48, 48))` with unit steps per edge by minimum image | missing as a shared constructor (example crate): `torus` is `loops × loops` of the product family (`topology.py:570`). `shared/simplicial.rs:160` `torus` is numga's older torus of revolution, with another vertex order and triangulation, and positions in space. The minimum-image steps per edge are a few lines over the port's own edge list |
| `Spin.dual()` as a map, `spins.dual()` | has: `hodge()` |
| `carriers >> tail_spins`, `carriers << head_spins` on fields | has: `>>`, `<<` (guide §4) |
| `incidence[1, 0] * spins`, `incidence[1, 0].adjugate() * stack(...)` (gather both ends' fields) | has: `Topology::incidence(1, 0)`, `map(j)` and its transpose |
| `(sides[0] & sides[1]) / 2`, `(sides \| patches.inverse()) / 2`, `patches.norm()`, dual areas | has |
| `spins ^ drift_derivatives` (two intrinsic values wedge to an extrinsic bivector), `field.commutator(spins.dual())` | has: orientations multiply (ADR-051) |
| `(turning_rate * (-dt / 2)).exp()`, `rotors >> spins` | has: bivector `exp`, `>>` |
| `((1 + first * third) * (1 + third * second) * (1 + second * first)).normalized().log() & first` | has: products of intrinsic vectors are rotors, `normalized`, `log`, `&` |
| `holonomies` (`where`, `cumprod` over a batch axis) | has: a choice and a product of three rotors per triangle. Only the notebook calls it (`skyrmions.ipynb:169`), no scenario and no test |
| `topology.subset(mask, 2).n_components`: connected pieces of the selected triangles across shared edges (scipy `connected_components`, `topology.py:307-316`) | missing (mesh layer, or the example crate): `Topology::windings` computes exactly these pieces and is private (`crates/gax-core/src/mesh.rs:855`); `betti_numbers()[0]` (`mesh.rs:396`) counts pieces of the whole complex, joining triangles that share only a vertex and counting unused vertices, by exact rank work. A union-find over shared edges is some 20 lines. Used by one `main()` check only |
| `jax.jit`, `jax.lax.scan` | plain loops |
| `np.random.default_rng(seed)` for the initial spins, `jax.random.normal` per frame key for the thermal field | has, differently: `src/rng.rs`; neither stream is reproduced |
| batches of three regimes | three fields, `par_map` |

**5. Derivatives.** One, by hand: `effective_field` is minus the energy's derivative with respect
to each spin (2 304 sites × 3 coefficients), written out as the two transported neighbour spins
per bond plus the applied field (`core.py:50-56`); it is not taken through steps or a solve. gax:
by hand as upstream; `field::gradient_of_sum` over the bond terms (2 sites each) and the site
terms would check it. The drift term's "derivative" is a discrete gradient of the spin field over
the mesh, not a differentiation of code.

**6. Tests.** 1 function, 3 assertions (`test_skyrmions.py`), 19 s upstream (JAX compilation). On
a 4 × 4 torus, 2 frames of one substep at temperature 0.02 with a drift: spins have unit norm,
`< 1e-10`; energies are finite; `|sin(π Q)| < 1e-7` for the total charge of each frame. Then four
drawings. The initial spins and the thermal kicks are random draws; the three facts hold for any
draw (the charge is an integer unless a triangle of spins is degenerate). `main()` adds: the
crystallization's energy never rises (`1e-10` relative; it runs at zero temperature); unit norm to
`1e-9` after the sweep and the drive; total charge plus the number of reversed domains `< 1e-7`;
zero charge on the sweep's last plateau, `< 1e-7`; Heisenberg + Dzyaloshinskii–Moriya + anisotropy
+ Zeeman equals the total energy to `1e-9`.

**7. Size and difficulty.** `core.py` 120, `scenarios.py` 281 lines (four runs and the energy's
decomposition). About the size of `quantum_kane_mele.rs` (764 lines). The hard part is run time:
2 304 rotor exponentials per substep, 12 substeps per frame, 760 frames over the runs (140, 3 × 140,
100, 100), about 21 million site steps, where upstream compiles the frame with JAX. Fragile: the charge-equals-domains check needs every
reversed domain to be exactly one skyrmion after annealing from noise, which depends on the draw of the
initial spins (the anneal itself runs at zero temperature); with another random stream the port
may anneal to a different count, and to merged domains.

---

## What gax lacks, merged over the eight

| feature gax lacks | layer | examples that need it |
|---|---|---|
| numga's product triangulations as a constructor: `Simplicial.product` and what it builds (`loops × chains`, the periodic strip; `chains × chains` = `grid`; `loops × loops` = `torus`), with numga's vertex numbering (`v_base · V_path + v_path`), sorted base edges, staircase diagonal and face order (`numga/topology.py:462-481, 534-580`) | example crate (`examples/numga/src/shared/simplicial.rs`, beside `icosphere` and the old `torus`); it could instead be constructors of `gax::mesh::Topology` (mesh layer), which today is built only from explicit faces | convection, saltfingers, electrokinetics (strip); liquid_crystals, superfluid (grid); skyrmions (torus): 6 |
| connected pieces of the top simplices across shared facets (numga's `n_components`) | mesh layer (the pieces are already computed by the private `Topology::windings`, `crates/gax-core/src/mesh.rs:855`), or a union-find in the example crate | skyrmions: 1 (a `main()` check only, not a test) |
| a CPU drawing of a direction field's texture (upstream draws it in a WGSL shader: the director's grain, flow streaks) | example crate, drawing only (streaks are drawn locally in three ports, there is no shared layer) | liquid_crystals, electrokinetics: 2 |

Nothing is missing in gax-core's algebra, fields, sparse maps or solvers, and nothing in the
generated algebras, for these eight. In particular: no FFT is needed (0 of 8), no cubical mesh,
no multichain, no eigensolver beyond the dense 2 × 2 pencil, no autodiff.

Present under another name or shape (not gaps):

| numga | gax | examples |
|---|---|---|
| `antinorm` outside PGA's points and directions | `norm()` (or `hodge().norm()`): the values are non-null, in STA (a patch on `xt yt zt`) and in R(4,0) (a number, an antivector) | mhd_sphere, condensate |
| `dual()` | `dual()` where there are null and no negative generators, `hodge()` in non-degenerate algebras, `dual()` with a hand sign on `t` | all (see the common notes) |
| sparse `solve` with factors cached on the operator | `factor()` kept by the caller, `SparseLu::solve`; CG `solve` where symmetric definite; `BlockMap` for the coupled system | convection, saltfingers, electrokinetics, mhd_sphere, condensate |
| `SparseExtensor.diagonal()` | `couplings()` read at `(i, i)` | mhd_sphere |
| `off[n, 0]` (the vertices off a corner) | read from `incidence(2, 0)` | convection, saltfingers, superfluid |
| leading batch axes on fields and maps | loops, arrays of fields, `par_map` | electrokinetics, liquid_crystals, superfluid, skyrmions, mhd_sphere (energies) |
| `derive.within`, `derive.touching` | kinds and parts listed by blade in `algebra!` | convection, saltfingers, electrokinetics, superfluid, condensate |
| numpy and JAX random streams | `src/rng.rs`, other streams | convection, saltfingers, liquid_crystals (dense film), condensate, skyrmions |
| `shapes.sphere` (Coxeter icosahedron) | `simplicial::icosphere` (another icosahedron, same refinement) | mhd_sphere |

Not determined (no build or run allowed): the build cost of the six- and seven-generator
declarations (convection, saltfingers), expected small since no dense kind is declared; whether
gax's sparse LU factors electrokinetics' capillary (46 080 unknowns in the block system, 23 232
per dye operator) in acceptable time; which kind the logarithm of condensate's `[1, eab]` rotor
lands in.

One upstream defect found by reading (not confirmed by running): the seam pairing of convection
and saltfingers (see convection, point 7).

## Suggested porting order

1. **fluids/mhd_sphere**: a standard algebra (`sta`), an existing mesh (`icosphere`), nothing
   missing; first use here of adjugate stiffness assembly with a kept factorization, and the
   smallest.
2. **quantum/skyrmions**: `vga3d`, no solve; first meets the product constructor in its simplest
   closed form (`torus`, no geometry to pair) and the component count.
3. **fluids/superfluid**: the first custom degenerate algebra (five generators), on `grid`, with
   no solve: explicit steps and a dense 2 × 2 eigenproblem.
4. **fluids/liquid_crystals**: `vga2d` on `grid`; the work is in maps as field values and their
   traces, and the texture drawing.
5. **quantum/condensate**: custom R(4,0), an existing disk; a non-symmetric kept LU with
   `Wave <- Wave` cells.
6. **fluids/convection**: six generators; first meets the periodic strip and its opened copy, and
   the seam decision.
7. **fluids/saltfingers**: seven generators; convection's module with one more quantity and three
   solves per step.
8. **fluids/electrokinetics**: the largest: a negative and two null generators, Newton, a reduced
   block system, Crank–Nicolson with advection, three scenarios and the largest systems.

The product constructor is thus met first as `torus` (2), then `grid` (3), then the strip (6);
writing all three at step 2 is one function (`product` of two polyline or loop topologies).
