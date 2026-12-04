# New numga examples, group NC: what a gax port needs

Upstream: numga at `6e6dbaa4` . gax: branch `phase-16`.
Read only; nothing was built or run except small text scripts (mesh sizes were recomputed from the scenario
formulas by a small script that imports neither numga nor numpy, so it rounds with
Python's `round`, not `np.rint`).

Sections are in the suggested porting order (simplest first). Names of features follow `new-NA.md`.

## What the seven thermodynamics examples share

- **Algebra**: none is a pure Grassmann algebra any more. Each is `Algebra(space) * Algebra(quantities)`:
  `x`, `y` square to +1, `t` (where present) to −1, `w` and the quantity generators to 0. Five algebras in all:
  `x+y+ | s0` (3D), `x+y+t-w0 | s0` (5D, three examples), `x+y+w0 | v0f0h0` and `x+y+w0 | v0i0h0` (6D),
  `x+t-w0 | n0p0q0l0` (7D) and `x+y+t-w0 | n0p0q0l0` (8D). gax: one `gax::algebra!` each with the generators
  in one list (basis squares `+`, `-`, `0` are all allowed, `docs/guide.md` §9), `no Multivector;`, and each kind
  the code names declared as a `kind`/`part`, with its complement where an `adjugate` is taken (ADR-053).
  The existing thermodynamics ports (`examples/numga/src/bin/thermodynamics_*.rs`) declare 2- to 4-generator
  Grassmann algebras and are not meshed, so they are not the model; the model is
  `examples/numga/src/bin/electromagnetism_piezoelectric/piezo.rs` (its own `algebra!`, `Topology<3>`,
  join-quotient gradients, pairing solve, `SparseMap::from_triples`, `adjugate`, `BlockMap::solve_direct`).
- **Mesh**: all seven run on a `numga.topology.Simplicial` with vertices as intrinsic antivectors
  (`Point-[V]`); six are triangle meshes, `semiconductor_devices` also has a 1-D chain.
- **`examples/thermodynamics/rendering.py`** (599 lines: `Diagram`, strokes, `gas_points`, `gas_lines`,
  `gas_cylinder`): **none of the seven imports it.** Each has its own `render.py` built on `numga.render`
  (camera, contours, simplices, `flow.layer`) and matplotlib. So nothing from `rendering.py` carries math
  into these ports; gax's port of it, `examples/numga/src/shared/thermodynamics_charts.rs`, is not needed.
- **Derivatives**: none of the eight examples calls an automatic derivative. JAX appears in two (flame,
  snowflake) for `jit` and `lax.scan` only. Where a derivative is taken it is written out by hand.
- **`numga.dual()`** (read in `numga/operator/factory.py:666-705`): the right complement of each blade, times
  −1 for each blade holding an odd number of negative generators; defined in every signature, so in these
  degenerate algebras it is gax's metric-free `dual()`/`undual()` with a sign on blades that contain `t`
  (this is why upstream writes `time = -mv.t.dual()`; `relativity_gps.rs:67` already reads `t().dual()` for
  it). gax's `hodge()` is a compile error in degenerate algebras and is not what is meant.
- **The grade-0 join**: joining n antivectors in an n-dimensional algebra gives grade 0 with intrinsic
  orientation (`antipseudoscalar()`, `numga/subspace/factory.py:192`; some comments call it `Antiscalar-`).
  Its `.norm()` is `abs` (numga registers scalar functions on grade-0 kinds). gax: declare the scalar kind
  `intrinsic` too and take `.norm()`/`abs` of the coefficient.

---

## 1. thermodynamics/thermocouple

**1. What it computes.** A hairpin of two metals joined at one end, as a flat triangle mesh. Each metal has
two carriers whose charge, entropy and mobility give a symmetric response map from drives (gradients of the
electrochemical potential and the temperature) to fluxes of charge and entropy. The vertex potentials settle
by backward Euler from equilibrium while one foot is held and a current is fed in. The readings are the
Seebeck voltage between the feet and the Peltier cooling at the junction, which must be equal (Kelvin
relation) at every step.

**2. Algebra and kinds.** `Algebra("x+y+t-w0") * Algebra("s0")`, 5D, NumPy context. `Scalar+`; `Point`
= antivector− (5 blades); `Plane` = vector+; `Parcel` = dual of the vectors in `t, s` (2 blades, −);
`Velocity` = dual of the vectors in `x, y` (2 blades, −); `Force` = vectors in `x, y` (+); `Potential` =
vectors in `t, s` (+); `Drive` = bivectors touching `{x,y}` and `{t,s}` (xt, xs, yt, ys; +); `Flux` =
antibivector− (10 blades); `Response = Flux- <- Drive+`; sparse cells `Parcel- <- Potential+` (2×2) and
`Drive+ <- Potential+`. gax: an `algebra!` with generators `x y t w s` (squares + + − 0 0), `no Multivector;`,
parts for each of the above, and the intrinsic join results on the way to the gradient: grade 3 (a side,
`Flux`), grade 2 (`side & time`), grade 1 (the hyperplane `side & time & entropy`) and grade 0 (the
intrinsic scalar).

**3. Library features used.** Product algebra; `derive.within`, `derive.touching`, `derive.dual`; `dual()`;
join `&`, wedge `^`, quotient of a plane by a grade-0 join, `cast`; `norm()` of the grade-0 join;
`Velocity.regressive(parcels)` as a map; a map times `Force.dual()`; `adjugate()` of maps and of sparse maps;
`topology.incidence[2, 0]`, `topology.off[2, 0]`, `topology.reading(indices, 0)`, `Simplicial.subset`;
`spdiag`; sparse composition and application; sparse `solve` (scipy `splu`, factors cached on the map);
`shapes.delaunay` (scipy); `stack`; a leading carrier axis `[2]` summed away.

**4. gax has / lacks.**
- product algebra, sub-kinds: `has, differently` — one `algebra!` with blades listed per part.
- `&`, `^`, quotient, `cast`, map application, `regressive` as a map, `adjugate`: `has` — the same
  operations as `piezo.rs::triangles` and `piezo.rs`'s assembled maps; `.adjugate()` on maps and `SparseMap`.
- `incidence[2, 0] * vertices`: `has` — `Topology::incidence(2, 0)` then `Incidence::pick(j, &field)`.
- `topology.off[2, 0]`: `has, differently` — by `incidence(2, 0).pick` of the two other corners (NA's name).
- `topology.reading(free, 0)`: `has` — `SparseMap::selection`.
- `Simplicial.subset` (drop the triangles in the slot): `has, differently` — filter the triangle list and call
  `Topology::new`; no `subset` in `crates/gax-core/src/mesh.rs`.
- `spdiag`: `has` — `SparseMap::from_diagonal`.
- sparse `solve` of 2×2 cells, one operator for all steps: `has` — `SparseMap::factor()` once, then
  `SparseLu::solve` per step; the operator is symmetric (upstream says so and tests the response), so
  `SparseMap::solve` (CG) also applies if it is definite on the free vertices (not checked).
- `shapes.delaunay`: `has, differently` — `Mesh::triangulate` (`examples/numga/src/mesh/disks.rs`, own
  Bowyer–Watson); triangle order and the diagonals of the square cells can differ from scipy's.
- a leading carrier axis: a loop (NA: "A leading batch axis on fields through a sparse map or solve").
- `antinorm`: not used.
- Missing: nothing.

**5. Derivatives.** None.

**6. Tests.** `tests/examples/thermodynamics/test_thermocouple.py`: 2 functions, 4 assertions.
(a) `response.adjugate().kernel == response.kernel`, atol 1e-12, and `drive & response(drive) > 0` on the
four basis drives xt, xs, yt, ys. (b) on the coarse hairpin (spacing 0.1, 180 vertices), 2 steps:
`|voltage − cooling| < 1e-9` and `voltage[-1] > 0`; then three drawing calls (no assertion). `scenarios.main()`
adds 2 checks at the full size (spacing 0.05, 623 vertices, 75 frames): final voltage equals final cooling
within 2 % and has settled within 2 % over the last 4 frames. Nothing random. Upstream run time: 5 s.

**7. Size and difficulty.** core.py 97, scenarios.py 132 (render.py 174). About 0.6 of
`electromagnetism_piezoelectric` (1245 lines with tests): same shape, one fewer field. Hard part: declaring
the 5D algebra's parts and their complements so that every join on the way to the gradient and every adjugate
lands in a declared kind. Fragile: the hairpin is a square lattice triangulated by Delaunay, with the slot cut out by triangle
centroid. On a square lattice every cell's diagonal is a tie, which scipy and the crate's triangulator may
break differently, so the triangles will differ (and the cut region too, unless the slot follows cell
boundaries, which I did not check). The 1e-9 test is an identity of the discrete operator and should hold on
any triangulation; the 2 % `main()` checks are loose.

---

## 2. thermodynamics/flame

**1. What it computes.** A premixed flame on an insulated disc. Every vertex carries a parcel with a volume,
a fuel and a heat amount. In each step the fuel burns by an Arrhenius rate at the parcel's temperature (the
loss over the step is the exact exponential decay) and moves the parcel along the reaction direction
`heat − fuel`, and heat and fuel diffuse over the mesh with different diffusivities (Lewis number 0.3), which
makes the front cellular. Three sparks with noise-roughened edges start it; the frames show the temperature
and the reaction rate.

**2. Algebra and kinds.** `Algebra("x+y+w0") * Algebra("v0f0h0")`, 6D, JAX context. `Scalar+`;
`Antiscalar` = `antipseudoscalar()` = grade 0, intrinsic (areas, dual areas, the conduction cells, kept
signed, not normed); `Point` = antivector− (6 blades; vertices use x, y, w, parcels use v, f, h); `Plane` =
vector+; `Upright` = vectors in x, y (+); `Drive` = bivectors touching `{x,y}` and `{f,h}` (xf, xh, yf, yh;
+); antibivector− sweeps (`directions & heat`) and maps `Antibivector- <- Bivector+`. gax: `algebra!` with
generators `x y w v f h` (squares + + 0 0 0 0), `no Multivector;`, declared parts for these, the join grades
on the way (antigrades 2 to 6), and the scalar declared `intrinsic` as well.

**3. Library features used.** Product algebra, `derive.within`, `derive.touching`; `dual()`; `&`, `^`,
quotient, `cast`; maps built as `sum(sweep * (sweep & Drive))`; `incidence[2, 0]`, `off[2, 0]`,
`incidence.adjugate() * field`; `spdiag` of a `[3, 3]` stack of triangle cells and
`(corners[:, None].adjugate() * spdiag(local) * corners[None, :]).sum().sum()` to assemble a `V <- V` map;
sparse map times a field; division of a field by an intrinsic grade-0 field; `exp`; `jax.jit`,
`jax.lax.scan`; `shapes.concentric_disk`; `np.random.default_rng(0).standard_normal`; `stack`.

**4. gax has / lacks.**
- algebra and parts, joins, quotient, `cast`, map sums: `has` (as thermocouple).
- `incidence`, `off`, `adjugate` of incidence: `has` / `has, differently` (as thermocouple); the dual areas
  are `incidence(2, 0).map(j).adjugate()` applied and summed, or a loop over triangles.
- assembling a `V <- V` map from a `[3, 3]` stack of triangle cells: `has, differently` —
  `SparseMap::from_triples` with a loop over corner pairs (as `piezo.rs`), instead of two leading batch axes.
- sparse apply: `has` — `SparseMap::of`.
- `jit` / `scan`: not needed; a Rust loop.
- `shapes.concentric_disk`: `has` — `Mesh::concentric_disk(&boundaries, divisions)`
  (`examples/numga/src/mesh/disks.rs:64`, same ring formula); own Delaunay, so triangle order and diagonals may
  differ (NA's note). Its cost at this size is not measured: `concentric_disk([28.0], 187)` is 95,651
  vertices by my script, and the crate's Bowyer–Watson (`src/mesh/delaunay.rs`) locates by walking from the
  latest triangle; no existing port I found triangulates this many points.
- random normals: `has, differently` — `examples/numga/src/rng.rs`; the stream differs from numpy's (README
  "Differences from numga"), so the roughened spark edges differ in detail.
- `antinorm`: not used.
- Missing: nothing.

**5. Derivatives.** None. The step is explicit; the operators are linear and written directly.

**6. Tests.** `test_flame.py`: 2 functions, 1 assertion. (a) `(energy & reaction) == 0`, atol 1e-15
(`energy = h + f`, `reaction = heat − fuel`). (b) run and draw only: `flame_states(4, n_unshown + 1, 1)` (a
4-ring disc, 56 vertices by the same formula as snowflake's `dish(4)`; 3 frames of 1 step) and one rendered
frame. The random numbers reach only the initial state of (b), which asserts nothing. No `main()` checks.
Upstream run time: 18 s (pytest 15.56 s), which for 3 steps on 56 vertices is JAX compilation, not
arithmetic (inferred, not profiled).

**7. Size and difficulty.** core.py 122, scenarios.py 72 (render.py 95). About 0.4 of
`electromagnetism_piezoelectric`. Hard part: run time and memory at the full size (95,651 vertices, 8300
explicit steps, two sparse products per step) and triangulating that many points with the crate's Delaunay;
the README's "large batches scaled" rule may have to apply. Fragile: `dt = 0.001` is chosen "within the
explicit fuel-diffusion limit" for this mesh, so a coarser or differently triangulated disc keeps it stable
but a finer one would not.

---

## 3. thermodynamics/rubber_band

**1. What it computes.** A hanging rubber band with a weight, as a small triangle mesh whose vertex state is a
point holding a place (x, y) and an entropy. The band is entropic: a triangle's temperature rises with stretch
at fixed entropy and its restoring forces scale with that temperature. Each step is a reversible mechanical
step at fixed entropy (midpoint forces, gravity, air drag, a hand pull, top row clamped) followed by an
irreversible entropy shift from a lamp, Newton cooling to the room and conduction across the band. Two runs
are shown side by side: the lamp-driven engine (a heated band contracts and lifts the weight) and a pull that
warms the band.

**2. Algebra and kinds.** `Algebra("x+y+") * Algebra("s0")`, 3D, NumPy context. `Scalar+`; `Point` =
antivector− (3 blades: the duals of x, y, s); `Plane` = vector+; `Upright` = vectors in x, y; `Drive` =
bivectors touching `{x,y}` and `{s}` (xs, ys; +); antibivector− (= grade 1, intrinsic) sweeps; an intrinsic
grade-0 `double_areas` (comment `Scalar-[F]`); `Elastic = Scalar+ <- (Plane+, Plane+, Point-, Point-)`, a
four-slot map; `Plane+ <- (Plane+, Plane+, Point-)` tractions; cells `Plane+ <- Point-`. gax: a 3-generator
`algebra!` (squares + + 0); the full multivector is 8 blades, so `no Multivector;` is optional.

**3. Library features used.** Product algebra, `derive.within`, `derive.touching`; `dual()`,
`dual_inverse()` on a kind (`Point.dual_inverse()`, a map) and on a field; `&`, `^`, `|` on kinds to build
maps; maps with several slots called with some slots filled by values and others left as kinds;
`(Plane & Point).solve(work)` (solving through the pairing to turn a bilinear form into a map);
`topology.boundary[2, 1]`, `topology.d[0]`, `incidence[2, 0]`, `.mean(axis=0)`, `.adjugate()`,
`topology.reading`; `spdiag`, `[3, 3]` cell stacks summed into a `V <- V` map; `norm()` of the grade-0 join;
`exp`, `log`; `shapes.delaunay`; `NamedTuple` of operators.

**4. gax has / lacks.**
- algebra, parts, `&`, `^`, `|`, slot maps (`K::slot()`, `of`, `at`): `has`.
- `boundary[2, 1] * (d[0] * places)`: `has` — `mesh.d::<Scalar>(0)` then `mesh.facets(2).read_all`, exactly as
  `piezo.rs::triangles`.
- `(Plane & Point).solve(work)`: `has` — `pairing.solve(work)` as in `piezo.rs`.
- `corners.mean(axis=0)` and its adjugate: `has` — `Topology::means(2)` / `incidence(2, 0)` with weights 1/3.
- `dual_inverse()` in a degenerate algebra: `has, differently` — `undual()` (metric-free; `hodge_inverse()`
  does not compile here). numga's rule is "complement with the sign that makes `dual_inverse(dual(x)) == x`"
  (`numga/operator/factory.py:672-705`); there is no negative generator in this algebra, so no extra sign,
  but the blade order of gax's complement against numga's has to be checked on a fixture.
- `(loads / masses).dual()`: `has` — `dual()`.
- `[3, 3]` cell stacks: loops and `SparseMap::from_triples` (as flame).
- `shapes.delaunay`: `has, differently` — `Mesh::triangulate`.
- `antinorm`: not used by name; `offsets.dual_inverse() & offsets` is the squared size of a point's
  place after its entropy part is removed, in gax `offsets.undual() & offsets` (not `IdealNorm`, not `hodge`).
- Missing: nothing.

**5. Derivatives.** One, by hand: `potentials(band, points)` is "the potentials conjugate to the vertex
state", the derivative of the band's energy with respect to each vertex's place and entropy (V = 63 points of
3 coefficients). Upstream writes the result directly (springs from the elastic map, `warmth = exp(...)` per
triangle, a temperature per vertex) and does not write the energy function, so there is nothing to
differentiate as it stands. If a port writes the triangle energy, `field::gradient_of_sum` over the triangles
(`terms: &[[usize; 3]]`) is the tool and gives a check of the hand formula; I did not derive whether upstream's
vertex temperature (an area-weighted mean of triangle temperatures) is the exact entropy derivative of one
energy, so that check may not close. Nothing is differentiated through the time steps; there is no solve.

**6. Tests.** `test_rubber_band.py`: 1 function, 0 assertions: `scenarios.engine_and_pull(1)` and the first
frame of `render.animate_together`. Drawing/run-only. No `main()` checks; nothing random. Upstream run time:
7 s.

**7. Size and difficulty.** core.py 196, scenarios.py 134 (render.py 164). About 0.6 of
`electromagnetism_piezoelectric`, whose `triangles`, pairing solve and assembly it repeats. Hard part: the
four-slot `Elastic` map built from kind expressions (`Plane * (Plane & Point)`, `(Plane | Plane) *
Point.dual_inverse()`) and evaluated on corner-gradient pairs. Fragile: upstream gives no number to compare
with (no assertion, no `main()` check), so a port needs a fixture of states from the oracle or its own
invariants (the full size is 63 vertices, 7000 steps, cheap to dump).

---

## 4. thermodynamics/snowflake

**1. What it computes.** A phase-field snowflake: a seed of ice grows in undercooled water on a disc. Every
vertex has a parcel (volume, ice, heat) and a phase between 0 (water) and 1 (ice). The ice edge has a free
energy: an anisotropic gradient energy over the triangles whose width has a six-fold term (the scalar part of
`(steepness * crystal_axis)^6`, i.e. `|g|^6 cos 6θ`), plus a double well over the vertex cells. Each explicit
step relaxes the phase along the entropy derivative at fixed energy (thermodynamic push to freeze minus the
edge's free-energy slope), releases latent heat along the freezing direction `ice + L * heat`, and conducts
heat. The six arms come from the anisotropy; the mesh is a ring-staggered disc so that it has no six-fold
bias of its own.

**2. Algebra and kinds.** `Algebra("x+y+w0") * Algebra("v0i0h0")`, 6D, JAX context. As flame, plus
`Flux` = antibivectors touching `{x,y}` and `{i,h}` (4 blades, −), `Spreading = Flux- <- Drive+`, `Drive` =
bivectors touching `{x,y}` and `{i,h}`, and an `Even+` kind for `steepness * crystal_axis` (the product of two
`Upright` vectors: scalar + xy) with its powers. The energy and the per-vertex shares are intrinsic grade 0
(`Antiscalar` = `antipseudoscalar()`). gax: `algebra!` with generators `x y w v i h`, parts as flame plus
`Flux`, and a 2-blade `kind` (1, xy) for the turn.

**3. Library features used.** Everything flame uses, plus: the geometric product of two vectors and of a
vector with an even element; integer powers `** 3`, `** 5` of an even element; `scalar_product`; a sparse
gradient map `(Upright+ <- Scalar+)[F <- V]` built as `(spdiag(gradients) * corners).sum(axis=0) * Scalar`;
a map `Flux- <- Drive+` applied per triangle; `.sites.sum()`; `log`.

**4. gax has / lacks.**
- as flame for the algebra, the mesh readings, the assembly, `concentric_disk` (here
  `concentric_disk([4.5], 150)`: 61,625 vertices by my script; same unmeasured Delaunay cost), `jit`/`scan`.
- geometric product, powers by repeated product, `scalar_product`: `has` — the product is generated when
  the result kind (1, xy) is declared; no `powi` on a 2-blade kind was looked for, three and five products
  are written out.
- sparse gradient map: `has` — `Incidence::assemble(|face, corner| gradient)` (as
  `surfaces_regge_calculus/regge.rs::gradient`, which returns `SparseMap<Plane<(Scalar,)>>`).
- `.sites.sum()`: a fold over the field.
- `antinorm`: not used.
- Missing: nothing.

**5. Derivatives.** Two, both by hand.
(a) `edge_slope` is the derivative of `edge_free_energy` (one intrinsic scalar) with respect to the vertex
phases (V scalars: 61,625 at full size). Upstream differentiates on paper: `d(six_fold) = 6 * crystal_axis *
turn^5`, the width's variation `turning`, the flux `pull`, gathered to the vertices by
`incidence[2, 0].adjugate()`; the well's slope is the cubic `2 h φ (1−φ)(1−2φ)`. The energy function itself is
in the file, so in gax `field::gradient_of_sum` fits exactly: one call with the triangles as terms
(`&[[usize; 3]]`, the three corner phases) and one with single-vertex terms for the well. Use: as a test of the
hand-written slope (or instead of it; the cost of jets on 122,000 triangles for 3680 steps is not estimated).
(b) `held_slope = 30 φ²(1−φ)²` is the derivative of `ice_content` (the quintic step) with respect to the
phase; one input; `jet::gradient` or by hand.
`total_entropy` is written out but its derivative is taken through (a) and (b), not separately. Nothing is
differentiated through the time steps; there is no solve.

**6. Tests.** `test_snowflake.py`: 2 functions, 1 assertion. (a) `(energy & freezing) == 0` with `energy =
h − L i`, `freezing = ice + L heat`, atol 1e-15. (b) run and draw only: `dish(4)` (56 vertices), seeded,
`frozen(..., 2, 1)` (2 frames, 1 step between them), one rendered frame. Nothing random. No `main()` checks.
Upstream run time: **84 s (pytest 67.09 s), the slowest of all**.
Why: not the arithmetic, which is one step on 56 vertices. The step is a `jax.jit`-compiled `lax.scan` whose
body is `phase_drive` + `edge_slope`: a chain of numga operators in a 6D algebra (64 blades) with five
geometric products (`turn ** 3`, `turn ** 5`), four applications of `spreading`, sparse products and
gathers, all traced and compiled by XLA on first call, and numga builds each operator's table on first use.
flame, with the same structure and a three-line step, takes 15.6 s. This is an inference from the code and
the two timings; the log has no per-test durations and I did not profile. A Rust port has no such cost.

**7. Size and difficulty.** core.py 219, scenarios.py 163 (render.py 110). About 0.6 of
`electromagnetism_piezoelectric`; flame's port with one more function family. Hard part: `edge_slope` has
many signs and powers, and upstream has no numeric test of it; the port should test it against
`gradient_of_sum` of `edge_free_energy`. Fragile: explicit steps with `dt = 2e-4` on this mesh size; the
shape of the flake depends on the mesh (ring staggering) and on triangle diagonals, so pictures will match
upstream only qualitatively if the Delaunay differs; run time at 61,625 vertices × 3680 steps.

---

## 5. thermodynamics/paramagnetic_salt

**1. What it computes.** Adiabatic demagnetization of a paramagnetic salt. The state of each vertex cell is a
spin moment (in the xy plane's dual) and an entropy; the conjugate potentials are the magnetic field plane and
the temperature, from a two-level spin entropy and a constant lattice heat capacity. A crystal slab is run
through a refrigeration cycle: magnetize in contact with a bath, isolate, demagnetize (it cools far below the
bath), take heat from a load, return. Each step applies the field change at fixed temperature and then solves
one implicit heat balance over the mesh (cell warming = reservoir inflow + conduction − magnetocaloric
heat). An ideal cycle (four corners found by bisection on the spin entropy) and equation-of-state charts
accompany it.

**2. Algebra and kinds.** `Algebra("x+y+t-w0") * Algebra("s0")`, 5D, NumPy context. `Scalar+`; `Point`
= antivector−; `Plane` = vectors in x, y (+); `Magnetic` = the bivector xy (+); `Spin = Magnetic.dual`
(antibivector, 1 blade, −); `Thermal` = the vector s (+); `Quantity = Thermal.dual` (antivector, 1 blade,
−); **mixed-grade** `State = Spin + Quantity` (2 blades, −) and `Potential = Magnetic + Thermal` (2 blades,
+); `Stiffness = Potential+ <- State-`; `heat = scalar.dual()` = the grade-5 antiscalar, intrinsic; sparse
cells `Antiscalar- <- Scalar+`, `Plane+ <- Scalar+`, `Point- <- Plane+`. gax: the same 5-generator `algebra!`
as thermocouple with these parts; a `kind` with blades of two grades is what `State` and `Potential` need.

**3. Library features used.** Product algebra, `derive.within`, `derive.dual`, a kind built as a sum of two
kinds; `dual()`; `&`; dyads `a * (a & State)` as maps; per-site dense `inverse()` of a 2×2 map over a batch
(`.batch().inverse().field()`); map application to a fixed element; the triangle readings as thermocouple
(`incidence`, `off`, join quotient, `cast`, `norm()` of the grade-0 join); `gradient.adjugate()(medium(gradient))`;
`spdiag`; sparse `+`, scalar times sparse; sparse `solve` with a new operator every step; `numga.where`,
comparisons of scalar fields; `tanh`, `arctanh`, `exp`, `log`; `stack`; `shapes.box` (= `Simplicial.grid` +
`outward`); `np.random.default_rng(0).random(V)` (drawing only).

**4. gax has / lacks.**
- algebra, mixed-grade parts, dyad maps, `inverse()` of a map per site: `has` (`.inverse()` on maps;
  per site is a `Field::from_fn` / `map_cells` loop).
- triangle readings, `adjugate`, sparse sums and products: `has` (as thermocouple).
- sparse `solve`, operator rebuilt each step: `has` — `SparseMap::solve_direct` (or `factor()` then
  `solve`) per step; the cells are `Antiscalar- <- Scalar+` with a symmetric conduction plus positive
  diagonals, which is the correlation form `SparseMap::solve` (CG) accepts, if it is definite (not checked).
  153 vertices × 382 steps: cost is negligible either way.
- `where` on fields: `has, differently` — a per-site `if`; `gax::select_lt` (`crates/gax-core/src/kind.rs:163`)
  exists for code that must stay branch-free.
- `shapes.box`: **missing** — "A triangulated grid as a shared constructor, with numga's numbering and
  diagonal" (NA's name; the example crate has only private `grid` helpers in single ports such as
  `surfaces_motor_loop.rs`). Layer: example crate (`examples/numga/src/mesh/` or `shared/simplicial.rs`).
  Needed here because `main()` checks `dual_areas.sites.sum() == length` and the frames' entropies; these do
  not depend on the diagonal, so any grid passes them, but a fixture comparison per vertex needs the numbering.
- uniform random draws: `has, differently` — `src/rng.rs`, another stream; drawing only.
- `antinorm`: not used.

**5. Derivatives.** Two, by hand, of the same function. `potentials(state)` is the first derivative of the
internal energy of one cell with respect to its state (2 coefficients: spin moment and entropy → 2
coefficients: field and temperature); `stiffness(state)` is the second derivative (a 2×2 symmetric map,
written as a sum of two dyads). Upstream writes both results out and does not write the energy. gax tool:
jets, as in the existing thermodynamics ports: `jet::gradient` and `jet::hessian` of a one-line energy
`U(state)` (from the code, `temperature = reference * exp(lattice_entropy / heat_capacity)`, so
`U = heat_capacity * temperature` up to a constant has the right entropy derivative; the spin derivative
follows from `lattice_entropy = S − spin_entropy(share)`; my reading, to be confirmed by a test against the
hand formulas). The hand formula uses `arctanh`; `crates/gax-core/src/jet.rs` has `ln` but no `atanh` (grep), so on jets
it is `ln((1 + x) / (1 − x)) / 2`; the energy itself needs only `ln` and `exp`. Nothing is differentiated through the time step or the solve: the implicit
step is linearised by hand with the per-site inverse stiffness.

**6. Tests.** `test_paramagnetic_salt.py`: 1 function, 1 assertion (`len(rendered) == 2`); it draws the
equation-of-state chart, the cycle chart, the crystal figure, and 2 animation frames on a 3×3 slab. Drawing
and run only. The numbers are in `scenarios.main()`, 10 checks at full size (17×9 = 153 vertices, 382 steps,
98 frames): Curie slope `= moment²` within 1e-3 relative; cycle entropies equal on the two adiabats, 1e-9;
dual areas sum to the slab area, 1e-9; entropy falls in the bath leg; entropy kept over demagnetization
within 1 %; demagnetized temperature below 1/50 of the bath's; entropy rises on the load; load temperature
within 10 %; the cycle closes within 1 %. Random numbers only place drawn spins. Upstream run time: 6 s.

**7. Size and difficulty.** core.py 214, scenarios.py 220 (render.py 244). About 0.8 of
`electromagnetism_piezoelectric`, or one of the existing chart ports (`thermodynamics_heat_cycles.rs`, 413
lines) plus a small meshed solve. Hard part: the schedule in `scenarios.py` (fields per step by logarithmic
interpolation between the cycle's corners, switch conductances, step durations) rather than the algebra.
Fragile: `shares.arctanh()` and `1 / (1 − shares²)` blow up at saturation; the 1 % and 10 % closures in
`main()` are loose and tuned to this step count.

---

## 6. thermodynamics/magnetotransport

**1. What it computes.** Two-carrier transport of charge and entropy in a flat conductor under a magnetic
field: Hall, Seebeck, Nernst and Righi–Leduc effects, and a spin Hall variant. A drive is a bivector (a
spatial gradient wedged with the electrochemical potential `t` or the temperature `s`). For each carrier the
Drude balance is one algebraic line: the commutator of the drive with the carrier's parcel is the push at
rest, and the inverse of a scaled rotor `1 − valence * mobility * B − skew * xy` turns it into the drift. The
response map (drive to flux) is the density-weighted sum plus lattice conduction. On a Hall bar and on a
Corbino ring the steady vertex potentials are solved for a fixed current and for an open-circuit heat flow,
over a sweep of the field and of the carrier densities; readings (resistance, Hall, Seebeck, Nernst,
Righi–Leduc) are taken at probes and compared with the closed-form interior values.

**2. Algebra and kinds.** `Algebra("x+y+t-w0") * Algebra("s0")`, 5D, NumPy context. As thermocouple
(`Scalar`, `Point`, `Plane`, `Parcel`, `Spatial` = thermocouple's `Velocity`, `Upright` = its `Force`,
`Potential`, `Drive`, `Flux`, `Response`), plus `Magnetic` = the bivector xy (+), a rotor kind (scalar + xy)
for `hall_rotors`, `DriftMap = Spatial- <- Drive+`, a dense `Drive+ <- Drive+` map, and in the tests the full
bivector (electric + magnetic field) and a boost rotor (scalar + xt). The file also declares `Antiscalar =
antiscalar()` (grade 5) but the areas it annotates with that name are the grade-0 join. gax: thermocouple's
`algebra!` extended with these parts; `Flux` as the 4-blade complement of `Drive` (that is all the response
fills, and it is the kind `adjugate` needs) with the full antibivector declared for the joins.

**3. Library features used.** As thermocouple, plus: `Drive.commutator(parcels)` (a commutator of a kind
with a value, giving a map between an extrinsic and an intrinsic kind); `inverse()` of a 2-blade rotor times
a map; `map.regressive(value)`; a dense map `solve` (4×4, `conditions.solve(mv.xt)`); `map(Kind)` (a map
applied to a kind, giving a map); sparse `solve` of a non-symmetric operator with two right-hand sides
(a leading `[2]` axis through the solve); leading axes over carriers and over field values (`[3]` fields,
`[..., 2]` carriers, `stack` of maps applied to `[64]` drives); `.kernel` of a map (its coefficient array) in
the tests; `normalized()`, `log()` of a rotor, `scalar_product`, reverse `~`; `exp()` of the bivectors `xt`
(boost) and `xy` (ring placement) and the sandwich `>>` on bivectors, fluxes and points; `.sites.sum()`;
`shapes.delaunay`; `Simplicial.subset`; in `render.py`, `flow.layer` (a GPU streak texture) and
`velocities.antinorm()`.

**4. gax has / lacks.**
- everything of thermocouple: as there.
- `commutator`: `has` — `.commutator(..)` (guide §4 table); a product of an extrinsic and an intrinsic kind
  is intrinsic (guide §5), which is the orientation upstream annotates.
- rotor `inverse()`, map `regressive`, map of a kind: `has` — `.inverse()`, `&` with a slot, `of`.
- dense 4×4 `solve`: `has` — `.solve(..)` on a map with one slot.
- non-symmetric sparse `solve`, two right-hand sides: `has` — `SparseMap::factor()` once per frame, then
  `SparseLu::solve` for each right-hand side. (Under a field the operator is not symmetric: the test asserts
  that reversing the field gives the adjugate, so CG does not apply.) The `[2]` axis is a loop (NA: "A
  leading batch axis on fields through a sparse map or solve").
- `.kernel` comparisons of two maps: `has, differently` — compare the maps' coefficients, or
  `(a − b.adjugate())` applied to the four basis drives.
- `exp` of `xy` and `xt`, `log` of the Hall rotor, `>>`: `has` for kinds declared `versor` in `algebra!`
  (`quadrics_s3.rs`'s `cl4` uses `.exp()`, `.log()`, `.sqrt()` on its `versor Rotor`); that the same holds
  for a 2-blade versor with a negative square (`xt`) in a degenerate 5D algebra I did not verify (no builds);
  the closed forms are two terms each.
- `Simplicial.subset` (ring's hole): `has, differently` — filter and `Topology::new`.
- `antinorm` (one use, `render.carrier_speeds`, on `Spatial-`, the duals of x and y, in a degenerate
  algebra): the size of the x, y vector the value is the dual of. gax spelling: **`dual().norm()`** (the
  metric-free complement, then `norm()`; `undual()` gives the same number). Not `IdealNorm` (PGA only), not
  `hodge()` (does not compile in a degenerate algebra), not `norm()` (the dual blades hold `t`, `w`, `s`).
- `flow.layer`: **missing** — "A shared streak (line-integral) texture for drawing a vector field: ports draw
  their own" (NA's name; grep for `streak` in `examples/numga/src` finds nothing). Layer: example crate.
  Drawing only, no numbers.
- random normals (64 sample drives in one test): `has, differently` — `src/rng.rs`; the assertions hold for
  any drives.

**5. Derivatives.** None. (The response is linear in the drive and is written as a map.)

**6. Tests.** `test_magnetotransport.py`: 6 functions, 17 assertions.
(a) Hall rotor angles `= −valence * arctan(mobility * B)`, 1e-12; at compensation the transverse charge flux
and the longitudinal entropy flux vanish, each `< 1e-12 ×` the other component; entropy across exceeds
charge along.
(b) on a coarse bar (4×12, 67 vertices) solved at compensation: a boost of rapidity 0.3 along x changes the
electric reading by `cosh * E + sinh * B`, 1e-10, and leaves `drive & flux` unchanged, 1e-10.
(c) Hall bar at compensation over 5 field strengths: Hall reading `< 1e-12 ×` the largest resistance;
resistance increases with the field and more than doubles.
(d) response at −B equals the adjugate of the response at +B, and the zero-field response is its own
adjugate, atol `1e-12 × scale`; 64 random drives (`default_rng(0).normal`): dissipation `> 0` for all three
fields, and the antisymmetric part does no work, `< 1e-12 ×` the largest dissipation.
(e) drawing only (bar 2×6, ring 2×8, three figures).
(f) interior readings: Hall `= B / valence` at the single-carrier ends and resistance `= 1`, 1e-9; Hall zero
at the middle, 1e-9; Nernst peaks at the middle; Righi–Leduc zero at three places, 1e-10.
`scenarios.main()` adds 12 checks at full size (bar 409 vertices, ring 336, 75 frames): mesh readings
against the interior values within 1e-2 and 2e-2, exact zeros at 1e-12 and 1e-10, the ring's
magnetoresistance within 0.1, the spin Hall readings within 2e-2. Upstream run time: 8 s.

**7. Size and difficulty.** core.py 135, scenarios.py 251 (render.py 324). About 1.0 of
`electromagnetism_piezoelectric` (short core, many tests and two scenes). Hard part: `response`, where
commutator and regressive pass between extrinsic and intrinsic kinds and numga's `dual` carries a sign on
blades with `t`; the 1e-12 adjugate and compensation identities (tests a, c, d) will fail on any sign slip,
which also makes them a complete check. Fragile: the 1e-2 comparisons of probe readings with interior values
in `main()` depend on the lattice (staggered bar via Delaunay); with another triangulation of the same points
they may move within the tolerance but are not guaranteed to.

---

## 7. thermodynamics/semiconductor_devices

**1. What it computes.** Drift–diffusion semiconductor devices as thermodynamics of parcels. Each vertex has
three potentials (the electrostatic one along `t`, and the electron and hole chemical potentials along `n`
and `p`); carrier densities are Boltzmann exponentials of the chemical potentials; a drive is the mesh
gradient wedged with the potentials; the flux is `Drive.commutator(carrier).regressive(carrier)` weighted by
density and mobility, plus the electric displacement; recombination is mass action. One module body is used
for three devices: a p–n diode on a 1-D chain (junction formation in time, then a bias sweep), a planar
MOSFET on a triangulated grid (gate and drain sweeps, output curves), and a front-contact solar cell
(lighting sweep, and the power against finger spacing, with its peak found by a parabola). Each state is
found by a damped Newton iteration, either one implicit time step or directly the steady state. Entropy
production by transport, recombination and absorption is evaluated and must be non-negative.

**2. Algebra and kinds.** Two algebras from one body, supplied by `examples.instantiate`:
`Algebra("x+t-w0") * Algebra("n0p0q0l0")` (7D, the diode) and `Algebra("x+y+t-w0") * Algebra("n0p0q0l0")`
(8D, MOSFET and solar cell). `Scalar+`; `Point` = antivector− (7 or 8 blades); `Plane` = vector+;
`Potentials` = vectors in `t, n, p` (3 blades, +); `Space` = vectors in `x` or `x, y`; `Drive =
Space ^ Potentials` (3 or 6 bivector blades, +), built at run time from the gradient's kind; `Flux` =
antibivector−; `unread = time & n.dual & p.dual & heat & light` (an intrinsic grade-(n−5) blade, "Span−");
an intrinsic vector on the way to the gradient ("Plane−"); sparse cells `Plane+ <- Scalar+`,
`Drive+ <- Potentials+`, `Point- <- Flux-`, `Flux- <- Drive+`, `Point- <- Potentials+`, and after the row
weights `C(Potentials) <- Potentials` (3×3). gax: two `algebra!` declarations, 7 and 8 generators, `no
Multivector;`, with parts for each of these and for every join on the way (antigrades 5, 6, 7 and the
scalar); 8D is in the range the guide (§9) gives as 30–60 s and 2.5–4.5 GB to compile per algebra when kinds
are dense, so the parts must be kept narrow (single blades for `unread` and its joins where possible).

**3. Library features used.** `examples.instantiate` (one module body for two algebras) and code generic in
the mesh dimension (`topology.incidence[-1, 0]`, `off[-1, 0]`, `reduce(and_, ...)`, `factorial(n_dim)`);
`Simplicial.chains([80])` and `Simplicial.grid`; `derive.within`; a kind computed from another
(`ga.gatype(gradient.gatype ^ Potentials)`); `dual()`; `&`, `^`, quotient, `cast`, `norm()` of the grade-0
join; `commutator`, map `regressive`; sparse map wedge a kind (`gradient ^ Potentials`), `adjugate()` of a
sparse map with extensor cells, sparse map applied to a sparse map (`outflow(drive_response + ...)`,
`(volumes * maps)(drive_map)`, `balance_weights(jacobian)`), `spdiag * incidence-mean * spdiag`; sparse
`solve` (non-symmetric, new operator every Newton iteration); `topology.reading`, `.mean(axis=0)`;
`exp`, `abs`, `.max()`, `.sites.sum()/.mean()`; division by `dt = np.inf` for steady states; a leading
carrier axis `[2]` and a leading frame axis; in `render.py` matplotlib charts, contours, `flow.layer`,
`spatial.antinorm()`.

**4. gax has / lacks.**
- 7D and 8D algebras: `has` — `algebra!` (up to 32D); cost as above, not measured here (no builds).
- one body for two algebras: `has, differently` — NA's "One body for two algebras" (there is no
  counterpart of `examples.instantiate`; `Topology<N>` is generic in the simplex size but the kinds are not).
  Layer where it goes: example crate (a `macro_rules!` body instantiated in two modules, or two thin modules
  over shared dimension-free functions).
- `Simplicial.chains([80])`: `has` — `Topology::<2>::new` on consecutive pairs.
- `Simplicial.grid` (MOSFET 15×19 = 285 vertices, 504 triangles; solar cell 36×27 = 972 vertices, 1820
  triangles, by my script; the solar mesh is rebuilt for each of 50 finger spacings): **missing** — "A
  triangulated grid as a shared constructor, with numga's numbering and diagonal" (as paramagnetic_salt).
  Layer: example crate.
- joins, quotient, `cast`, `commutator`, `regressive`: `has` (as magnetotransport).
- sparse map wedge a kind, adjugate, composition, apply: `has` — `SparseMap::map_cells`, `adjugate`,
  `compose`, `of`; `spdiag * mean * spdiag` is `Topology::means` with `scaled`/`map_cells` or
  `SparseMap::from_triples`.
- non-symmetric sparse `solve` per Newton iteration: `has` — `SparseMap::solve_direct` (or `factor()` +
  `SparseLu::solve`); 3×3 cells, at most 972 vertices.
- Newton with damping: plain code in the port (upstream writes its own loop too).
- leading axes: loops. `dt = inf`: `f64::INFINITY` divides the same way.
- `antinorm` (one use, `render.scaled_flow`, on a `Point-` assembled from the duals of x and y): as
  magnetotransport, **`dual().norm()`**; drawing only.
- `flow.layer`: **missing** — the shared streak texture (as magnetotransport). Layer: example crate.
- matplotlib band diagrams and I–V panels: the crate's own charts (`thermodynamics_charts.rs` has axes and
  curves; which of its functions fit was not checked).

**5. Derivatives.** One, by hand: the Jacobian of the Newton residual. Of what: the vertex balance
`residual` (a `Point-` per vertex: storage change over `dt`, outflow of drift–diffusion flux, recombination
along `pairs`, Gauss's law). With respect to: the vertex potentials (3 coefficients per vertex; 80, 285 or 972
vertices). How upstream takes it: written out term by term as sparse maps (`capacitance` from the exponential
densities, `drive_response` through the drive, `density_response` through the corner-mean densities,
`pair_response` from mass action) and called "the exact tangent map". gax tools: the vertex-local terms are
`jet::jacobian` per site; the flux term fits `field::jacobian_of_terms` with the simplices as terms
(residual per simplex = `volumes * conductance(drive)`, a `Flux`; its Jacobian `(Flux <- Potentials)[F <- V]`
is `drive_response + density_response` in one call), composed with `outflow` by `compose`. Whether to
replace the hand Jacobian or only test it with these is the porter's choice; I did not check that
`jacobian_of_terms` accepts a term function that also reads per-term constants (it receives the term index,
so it should). Not through time steps and not through a solve: Newton is the solve.

**6. Tests.** `test_semiconductor_devices.py`: 3 functions, 3 assertions, all in `test_diode` after one
formation step and one zero-bias steady state: transport entropy production `≥ −1e-12` on every edge,
recombination `≥ −1e-12` on every vertex, absorption `|·| < 1e-12` with no light. `test_mosfet` and
`test_solar_cell` solve one state each and draw one frame, no assertion. `scenarios.main()` has 6 checks
(two lines repeat the entropy signs for the MOSFET and the lit solar cell; the states lists are not empty;
the best finger spacing is interior to the 50 tried and both ends give less than 0.9 of the peak power).
Nothing random. Upstream run time: 10 s (tests only; the full `main()` with 100 + 100 diode frames, 117
MOSFET frames, 53 lighting frames and 50 × 3 finger-spacing solves was not timed by the survey).

**7. Size and difficulty.** core.py 229, scenarios.py 531 (render.py 561). The largest of the seven: about
1.8 of `electromagnetism_piezoelectric`. Hard part: the Newton iteration over densities that span many
orders of magnitude (row scaling by `balance_weights`, damping by the chemical shift), with a Jacobian that
must be exact for it to converge in the scheduled sweeps, in two algebras of 7 and 8 generators. Fragile:
upstream's `while True` has no iteration cap; convergence of each sweep step depends on starting from the
previous state and on the schedules in `scenarios.py`; the tests assert only signs, so a port can pass them
with a wrong Jacobian that still converges slowly; a fixture of converged potentials from the oracle is the
real check.

---

## 8. relativity/gravitational_waves

**1. What it computes.** Linear gravitational waves of a closed universe: a round three-sphere triangulated
by the 600 tetrahedra of the 600-cell (120 vertices, 720 edges), in spherical Regge calculus. The unknowns
are perturbations of the squared edge lengths. Per tetrahedron a cone metric (from the sphere's centre) gives
the dihedral angles, their sums around edges give deficit angles, a hand-linearised stiffness restores the
lengths against the kinetic "supermetric" mass map, and a mass-orthogonal projection removes the
perturbations that are only vertex motions. A projected leapfrog steps the waves from one or two squash
patterns (the slowest mode; a circularly polarised quadrupole from two patterns a quarter period apart) and
measures the frequency (its square must lie between 7.5 and 8; the continuum value is 8). The edge
perturbations are turned into a smooth strain field (blended over each tetrahedron by its simplex gradients,
read in a frame motor field), which then moves things: spring-bonded crystals of test masses, light rays, and
the stretch of Hopf circles projected to the base two-sphere. The pictures are interior views of the
three-sphere, ray traced on the GPU.

**2. Algebra and kinds.** `Algebra("x+y+z+w+")`, R(4,0), NumPy context. `Scalar+`; `Amount` =
antiscalar− (grade 4, intrinsic: action and momenta); `Plane` = vector+; `Through` = vectors in x, y, z;
`Point` = antivector− (points of the unit three-sphere); `Step = Through.dual` (3 trivector blades, −);
`Rate` = bivector+; `Motor` = rotor (even, 8 blades); maps `Translating`/`InverseMetric = Point- <- Plane+`,
`Metric`/`Strain = Plane+ <- Point-`, `Turning`/`Rolling = Rate+ <- Step-`, `Stretching = Step- <- Step-`,
`Moving = (bivectors touching w) <- Step-`; sparse cells `(Plane+ <- Point-)[T <- E]`,
`(Amount- <- Scalar+)[E <- E]`, `(Scalar+ <- Point-)[E <- V]`, `(Plane+ <- Point-)[V <- V]`. gax: the
example crate already declares this algebra with numga's blade orientations, `cl4` in
`examples/numga/src/shared/quadrics_s3.rs` (`versor Vector`, `Bivector`, `versor Trivector ... intrinsic`,
`ScreenPoint [e234, e314, e124] intrinsic`, `Pseudoscalar`, `versor Rotor`; used with `.exp()`, `.log()`,
`.sqrt()` by `quadrics_elliptic_physics`). Missing from it as parts: `Through`, the bivectors touching `w`,
the intrinsic pseudoscalar and scalar (`ScreenPoint` looks like `Step`; not checked blade by blade). Adding
parts to the shared declaration changes which kind results round to in the ports that already use it, so
either a second declaration in this port or a check of those ports.

**3. Library features used.** *Mesh*: `Simplicial` of tetrahedra: `incidence[3, 0]`, `incidence[3, 1]`,
`off[3, 0]`, `d[0]`, `corners[3, 1]`, `complements[3, 1]`, `.mean(axis=0)`, `.adjugate()`, `neighbours`
(the tetrahedron across each facet and the entry facet, for the shader tables), `incidence_indices`,
`Simplicial.loops`; `shapes.cell_600()` = `polytope((3, 3, 5))` (a Coxeter-group orbit, deduplicated with a
k-d tree, tetrahedra from scipy's 4-D `ConvexHull`); `shapes.sphere(3)`; `examples/util/relaxed_sphere.py`
(binary icosahedral turns, random seed orbits, 60 relaxation steps, 4-D hull again);
`shapes.convex_boundary` (3-D hull of 12 points). *Algebra*: `&`, `^`, quotient, `commutator`, `cast`,
`inverse()` of maps (per tetrahedron 4×4, twice), dyad maps, `dot` (`chords.dot(Point)`),
`scalar_norm_squared`, `normalized`, `dual`, geometric product with the pseudoscalar, `exp` of bivectors,
`log` of a motor (`turn.log()`), `>>`, `arccos`, `square_root`, `abs`. *Sparse*: `spdiag`, `[6, 6]` cell
stacks assembled to `E <- E`, adjugate, composition, `solve` (three operators: masses, the projection's
`reach`, each factored once and reused about 490 times by my estimate of the level count), `.cells.kernel`
for the largest entry. *Other*: scipy `cKDTree` (tetrahedron locator `picking`, `vertex_orbits`);
`np.random.default_rng(7).normal`; `numga.wgsl.Shader` and WGSL source strings in `core.py`, `gpu.py`,
`render.py`, `web.py`; time and corner interpolation over a stored history (`Waves`).

**4. gax has / lacks.**
- R(4,0) with numga's orientations, rotors with `exp`/`log`: `has` — `cl4` (above).
- tetrahedral mesh readings: `has` — `Topology<4>`: `incidence(3, 0)`, `incidence(3, 1)`, `d(0)`,
  `means(3)`, `gax::mesh::corners(3, 1)` for the local edge ends; `complements[3, 1]` is the other two local
  indices (a table of 6 pairs); `off[3, 0]` by `pick` (NA's name).
- `neighbours` (tetrahedron across each facet): `has, differently` — from `Topology::faces(3, i)` and the
  two cofaces of each triangle; no function of that name in `crates/gax-core/src/mesh.rs` (function list
  read; `coface_counts` and the private windings are the nearest).
- per-tetrahedron map inverse, dyads, `commutator`, `dot` as a map, `normalized`: `has`.
  `chords.dot(Point)` is the dot of the duals; in R(4,0) that is the Euclidean dot of the coordinates, gax
  `hodge()` of both then `|`, or directly the scalar product of the two trivectors (same number here).
- sparse assembly, adjugate, `solve`: `has` — `SparseMap::from_triples`, `adjugate`, `compose`,
  `factor()` kept by the caller and `SparseLu::solve` per step. The mass map is the kinetic supermetric,
  which need not be definite, so LU rather than CG (definiteness not checked).
- largest entry of a sparse map: `has, differently` — fold over `couplings()`.
- **the 600-cell as a tetrahedral mesh: missing.** The crate has the 120 vertices and the edges
  (`examples/numga/src/bin/math_reflections/six_hundred_cell.rs`, as VGA3D rotors) but no tetrahedra, and no
  `polytope`/Coxeter-orbit builder (grep). Layer: example crate (`shared/simplicial.rs`). A 4-D hull is not
  needed for it: the cells are the sets of four mutually adjacent vertices (20 per vertex, the faces of the
  icosahedral vertex figure; my derivation, not from upstream), then `Topology::coherent()` and one sign
  check. Upstream's vertex and tetrahedron order comes from the orbit and scipy's hull and will not be
  reproduced; per-edge fixtures need the mesh dumped from the oracle.
- **a 4-D convex hull: missing** (`surfaces_hull.rs::hull` is 3-D). Layer: example crate. Needed only for
  `irregular_three_sphere` (one animation and the `main()` check that an irregular triangulation of the round
  sphere has zero deficits, `< 1e-12`); a dumped mesh serves that check as well.
- `shapes.sphere(3)`: **missing** as upstream builds it now — NA's "The sphere as upstream builds it at
  this revision"; here it only supplies sample points and the drawn base sphere, so the crate's `icosphere`
  gives the same pictures up to a turn; the third `main()` check compares two evaluations on the same
  points and does not depend on which sphere.
- k-d tree (`picking`, `vertex_orbits`): `has, differently` — no k-d tree in gax or the crate (grep);
  a brute-force arg-max of `radial & point` over 600 tetrahedra (that is what the lifted nearest-neighbour
  query computes) and nearest of 120 vertices.
- 3-D hull of 12 points (`base_hull`): `has` — `examples/numga/src/shared/surfaces_hull.rs::hull`; face
  order differs, and `scenarios.gauge_faces = [18, 19, 13]` indexes scipy's faces, so the three faces must be
  picked by position.
- `Simplicial.loops([3] * 3)`: `Topology::<2>::new` on three closed triangles.
- shader math on the CPU: `has, differently` — the README's rule ("CPU versions of numga's WGSL tracers");
  nothing shared exists for a three-sphere interior, so `next_leg`/`round_step`/`connection`,
  `camera_step`, `crystal_step`, `record`/`atom_at`, and the sight map are new functions of the port (gax
  can also emit WGSL from traced kernels, guide §11, if a GPU view is wanted; not needed for the numbers).
- `antinorm`: not in the `.py` files of this example (only in `waves.ipynb`, on an `Amount-`: `norm()`).
  Through `shapes.sphere` it is used on Euclidean points: gax `norm()`.
- random normals (5 seed orbits of the irregular sphere): another stream; the check they feed holds for any
  seeds.

**Where the math is.** CPU (`core.py`, `numerical.py`, `scenarios.py`): all of the wave physics (Regge
geometry, stiffness, masses, projection, leapfrog, frequency), the strain field and its interpolation, the
crystals (`massive`, `horizontal_massive`: symplectic Euler on springs in the wave's connection), light
(`light`: midpoint steps), the Hopf base points, lifts, circles and `stretches`. Shader (WGSL strings):
the interior ray tracer that walks a sight line from tetrahedron to tetrahedron (`round_walk_source` on the
round sphere; `wave_legs_source` with `connection`, `round_step`, `heading_change`, `next_leg`, 8 midpoint
substeps per leg through the strain tables), an analytic quadrupole (`quadrupole_source`, frequency √8
exactly), and in `gpu.py` the flying camera (`camera_step`), the page's own crystal stepping
(`crystal_step`), the recording and retarded-time blending of crystal states (`record`, `kept_ball`,
`atom_at`) and the special-relativistic aberration of sight lines (`sight_source`). So the light and the
crystals exist on both sides (CPU for the notebook's precomputed states, shader for the page), and the
picture-forming ray walk, the camera, retardation and aberration exist only as shader code. `web.py` packs
tables and state into an HTML/WebGPU page and scripts flights; apart from `crystal_velocities` and
`crystals_start` it is delivery, not math.

**5. Derivatives.** One, by hand: `Space.stiffness(rest)` is the variation of the dihedral angles (hence of
the deficits and of the Regge action's slopes) with respect to the squared edge lengths, at the rest
lengths: per tetrahedron 6 angles by 6 lengths (`angle_changes`), through the inverse cone metric, assembled
to `E <- E` (720 inputs). Upstream expands it on paper (variation of an inverse map, of a normalised
pairing, `sines` in the denominator) and uses Schläfli's identity to drop the angle derivatives from the
action's slope. gax: `jet::jacobian` per tetrahedron of the six `arccos` angles in the six squared lengths
would reproduce `angle_changes` and is the natural test of the hand formula; it needs jets through a 4×4
map `inverse()` and `acos`, which I did not verify. `field::jacobian_of_terms` does not fit directly (one
residual kind per term, here six angles per tetrahedron gathered to edges). No derivative is taken through
the time steps or through a solve. The spatial derivative of the strain (the connection) is taken with the
simplex gradients, not by differentiation of code.

**6. Tests.** No `tests/examples/relativity/test_gravitational_waves.py`. The file that exists,
`test_gravitational_waves_web.py`, has 4 functions and 6 assertion statements, starts with
`pytest.importorskip("wgpu")`, and **every test constructs `numga.wgsl.Shader` objects, which create a wgpu
device and pipelines (`numga/wgsl/runner.py:208`): all four need a GPU adapter**, and none tests the wave
physics on the CPU.
(a) the page's shaders each use at most 8 storage-buffer bindings (a WebGPU limit; no math).
(b) one step of the `advance` shader from `eye` at speed 0.6, `dt = 0.05`: the camera motor equals
`eye * exp(moving(z.dual() * speed) * (−step / 2))` with `step = dt / sqrt(1 − speed²)`, tolerance 1e-4
(f32 on the GPU against f64 on the CPU).
(c) the page's sight lines equal the notebook's at rest, and at speed 0.7 the angle from the forward axis
obeys `cos' = (cos − v) / (1 − v cos)`, 1e-4.
(d) `atom_at` in the notebook's and the page's shaders returns, for each crystal, the kept states blended
at the time its light left (a normalised linear blend computed on the CPU), 1e-4.
In the survey's run the file gave "2 passed, 2 deselected in 3.89 s" (STATUS 5 s): the runner's
`-k 'not notebook'` filter removed (c) and (d) because their names contain "notebook"; an earlier run
without wgpu skipped the file. `scenarios.main()` has the only physics checks, 3: `7.5 < ω² < 8.0` for the
quadrupole on the 600-cell; deficits `< 1e-12` on the irregular sphere; Hopf-circle stretches from 1 sample
equal those from 7 samples within 1e-6 relative. Random numbers: only the irregular sphere's seeds. A port's
tests would be the three `main()` checks plus CPU forms of (b), (c), (d), which become exact identities of
the port's own functions rather than GPU-against-CPU comparisons.

**7. Size and difficulty.** core.py 655, scenarios.py 397 (numerical.py 71, gpu.py 326, render.py 626 of
which about 300 lines WGSL, web.py 574; `examples/util/relaxed_sphere.py` 201). By far the largest of the
eight: about 2 × `quadrics_elliptic_physics` (1313 lines, the nearest existing port: the same algebra,
motors on the three-sphere), with `surfaces_regge_calculus` (1027 lines) as the model for the Regge part in
one dimension less. Hard part: the interior views, a ray walk through 600 curved tetrahedra with the wave's
connection, exist upstream only as WGSL and must be written again on the CPU (or traced to WGSL), with no
CPU reference for the picture. Fragile or wrong: (i) the test file cannot run without a GPU and tests no
wave physics; (ii) the survey's `-k 'not notebook'` filter silently drops two of its four tests; (iii)
`gauge_faces` indexes scipy hull faces; (iv) `settling = 1e-10` regularises the projection's solve (the
operator is singular on rigid motions without it), so results near that scale depend on the solver; (v) the
frequency check is a bracket (7.5 to 8), not a tolerance, and depends on the step count per swing.

---

## What gax lacks, merged over the eight

Missing in the strict sense (looked for in `docs/guide.md`, `docs/fields.md`, `crates/gax-core/src/mesh.rs`
and `field/`, `examples/numga/src` and the existing ports). All are in the example crate; **nothing is
missing in gax-core, the generated algebras or the mesh/DEC code** for these eight.

| feature gax lacks | layer | examples that need it |
|---|---|---|
| A triangulated grid as a shared constructor, with numga's numbering and diagonal (`Simplicial.grid((n, m))`, `shapes.box`; NA's name; NB counts it under "numga's product triangulations as a constructor", `chains × chains`) | example crate (`examples/numga/src/shared/simplicial.rs` or `src/mesh/`) | paramagnetic_salt (17×9), semiconductor_devices (MOSFET 15×19, solar cell 36×27, rebuilt per finger spacing) (2) |
| A shared streak (line-integral) texture for drawing a vector field (`numga.render.flow.layer`; NA lists it as "ports draw their own", NB as "a CPU drawing of a direction field's texture") | example crate, drawing only | magnetotransport, semiconductor_devices (2) |
| The 600-cell as a tetrahedral mesh (`shapes.cell_600()` = `polytope((3, 3, 5))`): the crate has its 120 vertices and edges only, and no Coxeter-orbit builder | example crate (`shared/simplicial.rs`) | gravitational_waves (1) |
| A 4-D convex hull (the tetrahedra of points on the three-sphere, for `examples/util/relaxed_sphere.py`); the crate's `surfaces_hull.rs::hull` is 3-D | example crate | gravitational_waves (1; one animation and one `main()` check; a mesh dumped from the oracle replaces it) |
| The sphere as upstream builds it at this revision (`shapes.sphere` = `polytope((3, 5))` subdivided; NA's name) | example crate (`shared/simplicial.rs`) | gravitational_waves (1; sample points and a drawn sphere, no check depends on it) |

Present under another name or shape (not gaps), with the names of the earlier readers:

| numga | gax | examples |
|---|---|---|
| `antinorm` outside PGA's points and directions | `dual().norm()` on a `Spatial-`/`Point-` made of the duals of x, y in the degenerate 5-, 7- and 8-generator algebras (drawing code only); `norm()` on Euclidean points (`shapes.sphere`) and on an R(4,0) antiscalar (notebook only) | magnetotransport, semiconductor_devices (render.py); gravitational_waves (via shapes, notebook) (3) |
| `dual()`, `dual_inverse()` in degenerate algebras | `dual()`, `undual()` (metric-free), with a hand sign on blades holding `t`; never `hodge()` | all seven thermodynamics examples (`dual_inverse`: rubber_band) |
| product algebras, `derive.within`, `derive.touching`, `derive.dual`, a kind as a sum of kinds | one `algebra!` with kinds and parts listed by blade; an intrinsic scalar kind for the grade-0 join | all seven thermodynamics examples; parts added to `cl4` for gravitational_waves (8) |
| `topology.off[n, 0]` (the vertices facing each corner) | by `incidence(n, 0).pick` | thermocouple, flame, snowflake, paramagnetic_salt, magnetotransport, semiconductor_devices, gravitational_waves (7) |
| a leading batch axis on fields, cells and solves (`[3, 3]` and `[6, 6]` cell stacks, carriers, right-hand sides, frames) | loops; `SparseMap::from_triples` for the assembled stacks | all eight |
| sparse `solve` with factors cached on the operator | `factor()` kept by the caller and `SparseLu::solve`; `solve_direct` where the operator changes every step; CG `solve` only where symmetric definite | thermocouple, paramagnetic_salt, magnetotransport, semiconductor_devices, gravitational_waves (5) |
| `Simplicial.subset` | filter the simplices, `Topology::new` | thermocouple, magnetotransport (2) |
| `shapes.delaunay` (scipy) and `shapes.concentric_disk` | `Mesh::triangulate`, `Mesh::concentric_disk` (own Bowyer–Watson: other triangle order and diagonals) | thermocouple, rubber_band, magnetotransport; flame, snowflake (5) |
| One body for two algebras (`examples.instantiate`) | a macro body or two modules | semiconductor_devices (1) |
| `topology.neighbours` (the simplex across each facet) | from `Topology::faces` and cofaces | gravitational_waves (1) |
| scipy `cKDTree` | brute-force nearest / arg-max (600 tetrahedra, 120 vertices) | gravitational_waves (1) |
| physics in WGSL shaders | CPU functions of the port (README rule), optionally traced to WGSL | gravitational_waves (1) |
| `jax.jit`, `lax.scan` | a loop | flame, snowflake (2) |
| numpy random streams | `src/rng.rs`, other streams | flame (initial state), paramagnetic_salt (drawing), magnetotransport (one test, holds for any draws), gravitational_waves (irregular sphere) (4) |
| `numga.where` on fields | per-site `if`, or `gax::select_lt` | paramagnetic_salt (1) |

Derivatives, over the eight: no example calls an automatic derivative. Hand-written ones: paramagnetic_salt
(first and second derivative of a cell energy in 2 coefficients: jets), rubber_band (vertex potentials of a
triangle energy that upstream does not write down: by hand, `gradient_of_sum` only if the energy is
written), snowflake (`edge_slope` of the written `edge_free_energy`: `field::gradient_of_sum`, as a test or
as the implementation), semiconductor_devices (the Newton Jacobian: by hand, with `jacobian_of_terms` and
`jet::jacobian` as tests), gravitational_waves (the linearised Regge stiffness: by hand, `jet::jacobian` per
tetrahedron as a test). None goes through time steps or through a solve. thermocouple, flame and
magnetotransport take none.

Solves, over the seven thermodynamics examples: flame, snowflake, rubber_band none (explicit steps);
thermocouple one fixed symmetric operator, backward Euler (linear); paramagnetic_salt one linear sparse solve
per step with a rebuilt operator, plus a 2×2 inverse per vertex (linearised implicit, no Newton);
magnetotransport a non-symmetric linear sparse solve with two right-hand sides per frame, plus dense 4×4
solves; semiconductor_devices damped Newton with a sparse LU per iteration, as implicit time steps and as
steady states. No relaxation loops other than Newton; no eigenproblems; no FFT.

Not determined (no build or run allowed):
- the compile cost of the 7- and 8-generator `algebra!` declarations (semiconductor_devices), and of the two
  6-generator ones;
- whether `exp`/`log` are generated for a 2-blade `versor` (`1, xy` and `1, xt`) in a custom degenerate
  algebra (magnetotransport's tests and ring);
- the run time of the crate's Delaunay on 61,625 (snowflake) and 95,651 (flame) points, and of the two
  explicit runs at full size (3680 and 8300 steps);
- whether jets pass through a map `inverse()` and `acos` (the test proposed for gravitational_waves);
- definiteness of the operators where CG is offered as an alternative;
- gax's complement signs per blade against numga's `dual` in these algebras (to be fixed on a fixture, as
  the earlier readers also say);
- whether `cl4`'s `ScreenPoint` is exactly upstream's `Step`;
- the vertex counts above are from my re-implementation of the scenario formulas with Python's `round`, not
  from running numga;
- why exactly snowflake's test takes 84 s: inferred (JAX compilation), not profiled.

Upstream points that look fragile or wrong (by reading, not confirmed by running):
- `test_gravitational_waves_web.py` needs a GPU for all four tests and tests no wave physics; the survey's
  `-k 'not notebook'` filter drops two of the four by name.
- rubber_band, flame, snowflake and paramagnetic_salt have no numeric assertion on their simulation in the
  test files (flame and snowflake assert one algebraic identity each; rubber_band asserts nothing).
- semiconductor_devices' Newton loop has no iteration cap.
- magnetotransport declares `Antiscalar = antiscalar()` (grade 5) and annotates grade-0 joins with that
  name; harmless, but the comments mislead when declaring kinds for the port.

## Suggested porting order

1. **thermodynamics/thermocouple** — nothing missing; the smallest meshed one. First meets the
   `x y t w | s` algebra, the join-quotient triangle readings with `off`, numga's `dual` sign on `t`,
   `adjugate` assembly and a kept factorization. Its 1e-9 Seebeck–Peltier identity checks all of that.
2. **thermodynamics/flame** — nothing missing; the shortest core. First 6-generator algebra and the first
   large `concentric_disk`; settles the Delaunay cost and the "scale the mesh or not" question before
   snowflake needs it.
3. **thermodynamics/rubber_band** — nothing missing; three generators, 63 vertices, no solve. First meets
   multi-slot maps built from kinds and `dual_inverse`; needs a fixture since upstream asserts nothing.
4. **thermodynamics/snowflake** — nothing missing; flame's port plus the hand-written `edge_slope`, tested
   with `gradient_of_sum`. (It can equally follow flame directly; it shares the algebra's shape and the mesh.)
5. **thermodynamics/paramagnetic_salt** — first meets the **shared grid** in its simplest use (17×9, no
   check depends on the diagonal); thermocouple's algebra again; jets for the cell energy; one linear solve
   per step.
6. **thermodynamics/magnetotransport** — thermocouple's algebra and readings extended; first meets the
   **streak texture** (drawing only); non-symmetric kept LU; 17 sharp assertions.
7. **thermodynamics/semiconductor_devices** — the grid and the streaks again; the largest algebras (7 and 8
   generators), one body for two algebras, damped Newton with an exact Jacobian; the largest of the seven.
8. **relativity/gravitational_waves** — last and largest: the **600-cell's tetrahedra**, the **4-D hull**
   (or a dumped mesh), the **new sphere**, brute-force locators, and the shader math rewritten on the CPU.
   A sensible cut: first the CPU wave physics on the 600-cell with the three `main()` checks, then crystals
   and light, then the interior views.
