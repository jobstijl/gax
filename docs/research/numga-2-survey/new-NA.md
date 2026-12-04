# New examples, group NA: what porting each to gax needs

numga at `6e6dbaa4` (`upstream/numga`), gax at `7e7ef0b` (branch `phase-16`). Read only:
nothing was run except `git`, `grep`, `wc`, `sed`/`cat` and small `python3 -I` scripts over text. Every statement is from the code named beside it; where
something was not determined it says so. "Port" means a binary under `examples/numga/src/bin/`.

Common to the five electromagnetism examples (stated once):

- **No shader carries physics.** None of the five imports `numga.wgsl` in `core.py` or
  `scenarios.py`; all numbers come from the CPU code in `core.py`. `render.py` draws through
  `numga.render` (`contours`, `drawing`, `simplices`, `meshes`, `solids`, `flow`), whose modules are
  GPU passes built on `numga.wgsl` (`numga/render/flow.py:28`): drawing of fields already computed.
  The only CPU numerics in a `render.py` are dynamo's field lines (below).
- **No derivative is taken** in any of the five: no `derivative`, no JAX (grep over the five
  directories finds only the word in a docstring). The operators are bilinear forms assembled by
  hand as `map.adjugate() ∘ diag(material) ∘ map`.
- **All five run on a simplicial mesh** (`numga.topology.Simplicial`); none on a cubical mesh or a
  multichain. Which mesh is in each section.
- numga's sparse `solve` is a sparse LU (`scipy.sparse.linalg.splu`, factors cached on the operator,
  `numga/sparse/extensor.py:423`); its sparse `eigh` is shift-invert `eigsh` near zero
  (`extensor.py:451`); a dense field form's `eigh(metric)` is a generalized dense solve
  (`numga/extensions/fields.py:266`).

---

## electromagnetism/dynamo

**1. What it computes.** A kinematic-then-saturating dynamo in a planetary core. On a tetrahedral
ball (inner core, fluid outer core, weakly conducting mantle) the magnetic field is the curl of
edge potentials (Whitney 1-forms evaluated at tetrahedron centroids). The flow lives in a modal
basis: incompressible eigenmodes of enstrophy against kinetic energy on the fluid shell, built by
projecting seed fields (scalar Laplacian modes at edge midpoints, laid along x, y, z) free of
inflow. Each step solves Crank–Nicolson induction (`conductance − dt/2·(drive − stiffness)`) for
the potentials with an Adams–Bashforth departure term, forms the conduction 4-current, and updates
the mode amplitudes by self-advection, Lorentz braking, stirring towards a helical
Chandrasekhar–Kendall target flow, and viscous damping. `main()` runs 2400 steps on
`ball(2, 6)` (973 vertices, 5120 tetrahedra, 6252 edges by Euler's formula), draws a cutaway and
a field-line animation and the two energies.

**2. Algebra and kinds.** numga `STA` (`x+y+z+t-`) = `gax::sta`. `Scalar+` = `sta::Scalar`;
`Plane+` (vectors within `x y z`) = `sta::Vector` with zero `t` (gax has no spatial part of STA;
the beltrami port uses the full `Vector`); `Point-` (`Plane.derive.dual`, the trivectors `yzt zxt
xyt`) = `sta::intrinsic::Trivector`; `Field+`/`Magnetic+`/`Rate+` = `sta::Bivector`; energy cells
`Antiscalar- <- Scalar+` = `sta::intrinsic::Pseudoscalar<(Scalar,)>`; `time = -mv.t.dual()` is the
beltrami port's `time()` (`-Vector::new(0,0,0,1).hodge()`); `electric_current: Point- <- Field+`.

**3. Library features used (numga).** `Simplicial` of tetrahedra: `d[0]`, `d[1]`, `d[2]`,
`oriented[3, 1]`, `boundary[2, 1]`, `boundary[3, 2]`, `corners[3, 1]`, `incidence[3, 0]` and
`incidence[1, 0]` with `.mean(axis=0)`, `reading(indices, k)`, `elements[3]`, `n_elements`, and a
sub-complex built by `Simplicial(len(used), relabelled)`. Stock shape `shapes.ball(levels,
n_layers)` (`shapes.sphere` coned to the origin plus `shell.product(Simplicial.chains([n]))`,
wound by `outward`); the renderer also uses `shapes.disk` and `shapes.sphere`. Sparse maps:
`spdiag`, products of sparse maps, `.sum(axis=0)` over a leading axis, `.adjugate()`,
`.diagonal()`, application to stacks of fields. Solves: `pinned_pressure.solve` and
`implicit_operator.solve` (sparse LU; the second is not symmetric, `drive` is not). Eigenproblems:
sparse `pressure.eigh(vertex_volumes, n_scalar_modes + 1)` (a singular pencil, the constant
first), and a dense `enstrophy_form.eigh(energy_form)` of size `3·n_scalar_modes` (240 in
`main()`, 12 in the test). `exp` of a spatial bivector (the Bessel phases and the tilt rotor),
`scalar_product`, `commutator`, `antinorm`, `>>`. No `derivative`, no random numbers, no scipy
call of its own. `render.py`: `scipy.spatial.cKDTree` (16 nearest centroids), Gaussian smoothing
and RK4 field-line tracing on the CPU, `numga.render.flow.texture`, `simplices.tubes`,
`meshes.samples`, `solids.draw`, one inline WGSL colour ramp (`strength_shader`): drawing.

**4. Does gax have it?**

| feature | gax |
|---|---|
| tetrahedral topology, `d`, `oriented`, `boundary`, `corners`, `incidence`, means, selections | has: `gax::mesh::Topology<4>`, `d(k)`, `oriented(3,1)`, `facets(n)`, `mesh::corners`, `incidence`, `means(k)`, `SparseMap::selection` (all used by `electromagnetism_beltrami_fields/beltrami.rs`) |
| `whitney_operators` and `magnetic_stiffness` | has, already written: `Operators::new` in `beltrami.rs` is this function (corner gradients from swept face patches, centroid 1-forms, `curl`, `curl.adjugate() ∘ vacuum ∘ curl`); it can be shared |
| sparse LU with reusable factors, non-symmetric, cells `Antiscalar- <- Scalar+` | has: `SparseMap::factor()` / `SparseLu::solve`, `solve_direct` (docs/fields.md, "Solving") |
| sparse `eigh` of a singular pencil of correlations | has: `SparseMap::eigh(&metric, count)` (null space first) |
| dense generalized `eigh` of run-time size | has, differently: `SparseMap::eigh_all(&metric)` on the two reduced forms as fully coupled maps over the `3n` seed sites (as `coexact_helicity_eigh` in `beltrami.rs`); numga takes a Cholesky factor of the metric (`fields.py:275`), so its seed flows must be independent in the kinetic form, where `eigh_all` also accepts a semidefinite metric |
| `.diagonal()` of a sparse map | has, differently: filter `SparseMap::couplings()` (no method) |
| `antinorm` of a spatial STA point | has, differently: `IdealNorm` is implemented for PGA2D/PGA3D points and directions only (`crates/gax/src/extras.rs:117`); on `sta::intrinsic::Trivector` the length is `p.hodge().norm()` (or `p.norm()`, gax's `norm` being `sqrt(abs(x ~x))`) |
| `exp` of an STA bivector, `scalar_product`, `commutator`, `&`, `^`, `hodge` | has |
| `shapes.ball` | missing, example crate: no tetrahedral ball. `shared/simplicial.rs` has `icosphere` (the old golden-ratio table), `midpoint_split`, no `cone`, no `product` (numga's sorted-vertex staircase over a chain), no `outward` for top-dimensional simplices (beltrami's `solid_torus` flips by the sign of the volume, by hand) |
| `shapes.sphere` as upstream builds it now | missing, example crate: upstream's is `polytope((3, 5))` (a Coxeter orbit, faces by scipy `ConvexHull`), a quarter turn about z from the port's `icosphere` with another vertex order (the changed-G1 survey evaluated this). The spheromak axes and the seed field are fixed in space, so `main()`'s numbers depend on it; the test's three facts do not |
| field lines for the drawing | has, differently: `electromagnetism_beltrami_fields/lines.rs` traces RK4 lines through a smoothed field (its own smoothing; no k-d tree in the example crate, a brute-force 16-nearest search is needed or another smoothing) |

**5. Derivatives.** None. Nothing is differentiated through the time steps or the solves.

**6. Tests.** 1 function, 5 assertions; upstream run 3 s (STATUS). On `ball(1, 3)` (127 vertices,
560 tetrahedra, 726 edges), `n_scalar_modes = 4`, `n_modes = 2`, one step:
- `|½ Σ vol·(v.dual() & v) − ½ Σ a²| < 1e-10 ·` kinetic energy (the modes are orthonormal in the kinetic form);
- `|Σ a·advection_rates| < 1e-10 · sqrt(Σ rates² · Σ a²)` (self-advection does no work);
- `|d₂ d₁ potential| < 1e-10 · max|d₁ potential|` per tetrahedron (no monopoles; a topological identity);
- two drawing-only (`lines_animation` and `cutaway_animation` yield a 3-axis frame), two figures closed.
No random draw. `main()` adds `magnetic_energy[-1] > 100·magnetic_energy[0]` and
`kinetic_energy.min() < 0.75·kinetic_energy[0]` after 2400 steps.

**7. Size and difficulty.** `core.py` 147, `scenarios.py` 195 (render 287). About 1.3 times
`electromagnetism_beltrami_fields` (1035 lines, upstream 95 + 153), with the Whitney operators
reused from it. Hard part: the ball mesh and the fluid sub-complex with numga's numbering, and
`flow_modes` (two eigenproblems, a projection solve, a pullback through a dense basis map).
Fragile: the truncations `n_scalar_modes + 1` and `mixtures[:n_modes]` cut eigen-spectra of an
icosahedrally symmetric shell; where a cut falls inside a degenerate multiplet the retained
subspace depends on the eigensolver, and with it `main()`'s two growth thresholds (not determined
whether it does at 80 and 60; the test's facts hold in any basis). `pinned_pressure` pins vertex 0
of the *fluid* numbering by doubling its diagonal entry, a soft pin.

---

## electromagnetism/induced_charge

**1. What it computes.** Charge relaxation in two isolated conductors (a ring and a tilted rod)
inside a square whose boundary potential is an applied uniform field that turns by half a turn.
The state is the integrated charge at each vertex. Gauss's law on linear triangles
(`charge_map = Σ cornersᵀ · ε·area·(E_i & response(E_j)) · corners`) gives the potential on the
interior vertices from the charge and the held boundary voltage; Ohm's law with the same pairing
weighted by conductivity (`outflow_map`) moves the charge by explicit Euler steps. Conductivity is
a smoothstep of the distance to each body's surface, so each body keeps its initial charge
(−1 and +1) while it redistributes to the surfaces. `main()`: 129 × 129 vertices, 100 frames of
2 substeps; an animation, the charge balance, and the charge density along the rod.

**2. Algebra and kinds.** numga `Algebra("x+y+t-w0")`, R(2,1,1), 4D: not a gax standard algebra
(STAP has `z`); a custom `algebra!` with `basis ex = 1, ey = 1, et = -1, ew = 0` in numga's order,
as `relativity_radar.rs` declares numga's `x+t-w0`. Kinds: `Scalar+`; vectors (`mv.x`, `mv.t`,
`mv.w`, the slopes) and the part `Upright+ = [ex, ey]`; `Point-` = antivector (the four
trivectors, intrinsic); `Field+` = bivector (extrinsic); `Excitation-` = antibivector (the same six
blades, intrinsic); the join of four points, an intrinsic scalar (read by `.norm()`). Maps:
`electric_response: Excitation- <- Field+`, the Poisson cells `Scalar+ <- Scalar+`.

**3. Library features used.** `Simplicial.grid((n, n))` (a triangulated square, built in
`scenarios.py`, no stock shape), `incidence[2, 0]` (three corner maps) with `.mean(axis=0)` and
`.adjugate()`, `off[2, 0]` (the two vertices facing each corner), `reading(interior[0], 0)`,
`exterior[0]`. `spdiag`, products and double sums of sparse maps over the `[3, 3]` corner pairs,
`* Scalar` to turn scalar cells into maps. One sparse LU (`poisson.solve`), reused for
`1 + (n_frames − 1)·n_substeps` right-hand sides. `&` (joins of two, three and four points),
`^`, `.cast(Upright)`, `commutator`, `exp` of `xy` and `>>` (the rod's turn, the turning field),
`numga.where`, `.min(axis=0)`, `.squared()`, `antinorm` of a difference of points (and, in the
renderer, of `field.commutator(time)`, typed `Point-`). No eigenproblem, no `derivative`, no
random numbers. `render.py`: `contours.picture` with `Lines` and `Level`, `flow.layer` (the GPU
streak texture of the force field), two matplotlib charts.

**4. Does gax have it?**

| feature | gax |
|---|---|
| the algebra | has: `gax::algebra!`; kinds declared `intrinsic`, the part `Upright`. numga's `dual()` carries the metric's sign on non-null blades (`-mv.t.dual()`), gax's `dual()` is metric-free: `relativity_radar.rs:76` and `relativity_gps.rs:67` show the reading (`t().dual()` for numga's `-t.dual()`) |
| triangle topology, corners, means, interior, exterior, selections | has: `gax::mesh::Topology<3>`, `incidence(2, 0)`, `means(2)`, `interior(0)`, `exterior(0)`, `SparseMap::selection` |
| `off[2, 0]` | has, differently: the other two corners by `incidence(2, 0).pick(k, …)`; no batch of complements |
| `Simplicial.grid` | missing as a shared constructor (example crate): `surfaces_motor_loop.rs:109` (`grid_faces`) has numga's numbering and diagonal locally (vertex `(i, j)` at `i·n + j`, cells cut along `(i, j)–(i+1, j+1)`; the changed-G6 survey read `Simplicial.product` for this); `piezoelectric/scenes.rs::strip` alternates its diagonals |
| assembly `cornersᵀ · diag · corners` | has: `Incidence::assemble`, `SparseMap::compose`, `transpose_with` |
| sparse solve, same operator many times | has: `SparseMap::factor()`; the operator is symmetric positive definite, so `solve` (CG) also applies |
| `antinorm` of a direction in a custom degenerate algebra | has, differently: `d.dual().norm()`; `IdealNorm` is implemented for PGA2D and PGA3D only, and `algebra!` does not generate it (the trait is public, a port can implement it) |
| `cast`, `commutator`, `exp`, `>>`, joins | has |
| `numga.where`, smoothstep, masks | plain `f64` code in the port |
| streak texture, contour lines | drawing: `examples/numga/src/contour.rs`; streaks are drawn locally by ports (`electromagnetism_lie_advection/main.rs`, `fluids_dec_stokes/main.rs`), there is no shared layer |

**5. Derivatives.** None.

**6. Tests.** 1 function, 4 assertions; upstream run 2 s. `conductor_scene(9, 2)` (81 vertices,
two frames, one substep):
- `|Σ_V charge_last − Σ body_charges| < 1e-8` (total charge conserved; the sum is 0);
- `|net_charge[0] − body_charges| < 1e-8` per body (each body's region holds its initial ∓1);
- two drawing-only (one frame, its shape `(320, 320, 3)`), three figures closed.
No random draw. `main()` adds `|net_charge − body_charges| < 0.01` on all 100 frames and
`negative_charge[-1] > negative_charge[0]` for both bodies.

**7. Size and difficulty.** `core.py` 90, `scenarios.py` 102 (render 135). About half of
`electromagnetism_piezoelectric` (1245 lines, upstream 142 + 210), the nearest port (triangles in
a sheet's spacetime, corner gradients, a solve per step). Hard part: declaring the 4D algebra
with the kinds and parts the expressions land in, and carrying numga's duals of `x`, `y`, `t`,
`w` over with their signs. Fragile: `interface_width` is a module constant tied to the default
`n_across = 129`, not to the scene's argument, so on the test's 9 × 9 grid (spacing 0.25) the
transition layer (0.047) is a fifth of a cell and each body is a handful of vertices; a body with
no metal vertex would divide by zero in `parcels / parcels.sites.sum()` (it does not happen at 9,
by hand for the ring; not run).

---

## electromagnetism/josephson

**1. What it computes.** The two-dimensional sine-Gordon equation of a wide Josephson junction,
with the phase difference at each vertex kept as a unit vector in an internal plane `a, b`
orthogonal to the junction's spacetime `x, y, t`, and its rate as a multiple of the bivector
`ab`. Each leapfrog step forms the pull `a − tension·phase` (tunnelling toward the bias axis `a`
plus the neighbours' pull through a linear-triangle stiffness divided by lumped dual areas),
adds the torque `phase ^ pull` to the rate, and turns the phase by `exp(rate·(−dt/2))`, so no
angle is ever unwrapped. A fluxon is set by boosting the junction's events into the kink's rest
frame (`exp(xt·(−rapidity/2)) >> events`) and reading `4·arctan(exp(±x'))`. Four scenes: a
fluxon and an antifluxon colliding on a narrow strip (drawn as a pendulum chain), Lorentz
contraction for five rapidities at once, a ring of flux collapsing under its line tension, and
an oblique fluxon line reflecting at an open edge.

**2. Algebra and kinds.** numga `Algebra("x+y+t-") * Algebra("a+b+")`: R(4,1), 5D, 32 blades,
no null direction. Not a gax standard algebra: a custom `algebra!` with
`basis ex = 1, ey = 1, et = -1, ea = 1, eb = 1`. Kinds: `Scalar+`; `Plane+` = vector (the
gradients, `mv.a`); `Phase+` = the part `[ea, eb]`; `Rate+` = the part `[eab]` of the
bivectors; `Turn` = the rotor `[1, eab]` (declare as a `versor`); `Point-` = antivector (grade
4, intrinsic: junction displacements and events, `x_step = mv.x.dual()`); antibivector-
(grade 3, intrinsic: the triangle patches); spacetime rotors of `xt` and of `xy`. One map:
`supercurrent = Plane.dual()` (`Point- <- Plane+`), the metric dual.

**3. Library features used.** `Simplicial.grid((n_rows, n_columns))` with `np.meshgrid`
coordinates (801 × 3, 97 × 97, 129 × 65 vertices in `main()`), `boundary[2, 1]`, `d[0]`,
`incidence[2, 0]` and its `.adjugate()`. `spdiag`, sparse products and sums over the `[3, 3]`
corner pairs, a sparse map applied to a field with a leading batch axis (`[5] Phase+[V]`, the
five rapidities). `&` (regressive of two antivectors; pairings of a vector with an antivector),
`|` of an antivector with the inverse of an antibivector, `inverse` of an antibivector, `^`,
`exp` of bivectors (`ab`, `xt`, `xy`), `>>` (rotors on phases, a boost and a rotation on
points), `antinorm` of an antibivector (the patches) and of antivectors (vertex distances),
`norm`, `scalar_norm_squared`, scalar `exp`, `arctan`. **No solve, no eigenproblem, no
`derivative`, no random numbers.** `render.py` (94 lines): `contours.picture` of the tunnelling
current, a pendulum drawing, one matplotlib chart.

**4. Does gax have it?**

| feature | gax |
|---|---|
| the product algebra | has: one `algebra!` of five basis vectors, with the parts `Phase`, `Rate` and the versor `Turn` declared by their blades; numga's `within(phase_plane)` has no twin, the blades are listed (guide §17, "numga's sub-kinds") |
| `Plane.dual()` as a map, `mv.x.dual()`, `-mv.t.dual()` | has, differently: numga's `dual` is gax's `hodge()` in a non-degenerate algebra (guide §17); `Vector::slot().hodge()` is the map. Signs per blade to be checked when the algebra is declared |
| orientations of `&`, `\|`, `^` between intrinsic kinds | has: the same rule (a product multiplies orientations, `&` flips once more; guide §5), so `sides[0] & sides[1]` is intrinsic and `sides \| patch⁻¹` extrinsic |
| `inverse` of an antibivector in 5D | has: `inverse()` (closed form where the kind has one, else the general form, guide §9); the patch is a blade, so `~p / (p ~p)` also serves. Which form the generated grade-3 kind of a 5D custom algebra takes was not determined |
| `antinorm` of an antibivector and of antivectors | has, differently: `x.hodge().norm()`, or `x.norm()`, since `norm` is `sqrt(abs(x ~x))` and the Hodge dual keeps `x ~x` up to the pseudoscalar's sign; no `antinorm` by name outside PGA2D and PGA3D |
| `scalar_norm_squared` | has: `norm_squared()` / `metric(x, x)` (guide §17) |
| `boundary[2, 1]`, `d[0]`, corners, lumped dual areas | has: `Topology::d(0)`, `facets`/`incidence(2, 1)`, `incidence(2, 0)`, `Incidence::assemble`, `SparseMap::from_diagonal` |
| `Simplicial.grid` | missing as a shared constructor (example crate), as in `induced_charge`; rows × columns differ here (3 × 801) |
| a sparse map on a batch of fields | has, differently: five fields in a loop (or `par_map`); no leading batch axis on `Field` |
| `exp` of `eab`, `>>` on a part | has: `exp` on bivector kinds returning `Unit` versors; whether `Rate::exp()` lands in the declared `Turn` or in the full even kind (then a `cast`) depends on the declaration |
| scalar `exp`, `arctan` | plain `f64` |
| contour picture, pendulum drawing | drawing: `examples/numga/src/contour.rs`, canvas |

**5. Derivatives.** None. The torque is written by hand (`phases ^ pull`); the gradients are
the linear triangle's closed form.

**6. Tests.** 1 function, 4 assertions; upstream run 2 s. Grids of 41 × 3, 9 × 9, 9 × 5:
- `|‖phase‖ − 1| < 1e-12` at the sampled pendula of the first frame;
- `initial_strengths >= 0` (squared field strengths, five rapidities, one step);
- triangle `areas > 0` on the 9 × 9 grid;
- one drawing-only (`frame.ndim == 3`, three channels); two more renderers are run without an
  assertion.
No random draw. `main()` holds the physics: `|‖phase‖ − 1| < 1e-12` after 1500 steps;
`(a | phase).min() < −0.9` (a pendulum passes the top); the peak field ratio
`peak(0)/peak(rapidity)` within 3 % of `1/cosh(rapidity)` before and after 800 steps; the ring's
radius shrinks by more than 2 between frames 0 and 30; the reflected line's current span changes
sign. A port should carry these as its tests (801 × 3 vertices and 1500 steps are cheap).

**7. Size and difficulty.** `core.py` 84, `scenarios.py` 152 (render 94). About the size of
`electromagnetism_beltrami_fields` (1035 lines, upstream 95 + 153), without its eigensolver;
no linear algebra beyond one sparse product per step. Hard part: the 5D algebra's declaration
(parts, a versor for the phase turn, the hodge signs of `x`, `y`, `t`, `ab`), so that every
expression lands in the small kind and not in a 16-coefficient even multivector. Fragile:
`rest_offsets = mv.x & (boost >> events)` reads a coordinate through numga's dual sign of `x`,
which fixes which way a fluxon of `sense = 1` moves; the 3 % Lorentz check depends on the mesh
(801 columns over 40 lengths).

---

## electromagnetism/magnetic_materials

**1. What it computes.** One axial vector potential (`A = potential · z`, a scalar per vertex)
on a triangulated rectangle that holds a permanent magnet, a soft-iron frame, a copper ring and
a coil pair, each a smoothstep fraction per vertex. The stiffness is the pairing of the corner
fields `gradient ^ z` across the reluctance `magnetic_response / permeability`; the magnet
enters as a load from its remanence (`field & remanence`). The first state is the static solve.
Then a coil pulse drives Crank–Nicolson steps of `σ ∂A/∂t + K A = load`, with the ring
isolated: its net axial current is held at zero by a second solve (`uniform`) and a
normalisation, a rank-one correction written out by hand. Outputs: potential and current per
frame (bound, coil and induced), and the Joule heating `Σ dual_area · (E & (J & time))`.

**2. Algebra and kinds.** numga `Algebra("x+y+z+t-w0")` = `gax::stap` (`e1 e2 e3` space, `e4`
time, `e0` null; the algebra `relativity_gps.rs` uses for the same numga signature). Kinds:
`Scalar+`; `Upright+` = the vectors within `x, y` (stap has no such part: declare nothing, cast
to `OriginHyperplane` or keep `Vector`); `Point-` and `Current-` = antivector (`stap::Event` /
`Quadvector`, intrinsic); `Field+` = `Bivector`; `Excitation-` = antibivector
(`intrinsic::Trivector`, the alias `Forque`); the join of three points with `sweep`, an
antiscalar- (`intrinsic::Pseudoscalar`) read by `.norm()`. Maps: `magnetic_response:
Excitation- <- Field+`, `conduction: Current- <- Field+`, and a field of reluctances per
triangle (`(Excitation- <- Field+)[F]`).

**3. Library features used.** `shapes.box([linspace, linspace])` (97 × 73 vertices; a
triangulated grid with coordinates, oriented by `shapes.outward`), `incidence[2, 0]` with
`.mean(axis=0)` and `.adjugate()`, `off[2, 0]`, `reading(interior[0], 0).adjugate()`. `spdiag`,
sums and scalings of sparse maps (`storage + stiffness/2`), the `[3, 3]` corner assembly,
`* Scalar`. Two sparse LU factorisations (`initial`, `implicit`), the second reused for
`1 + (n_frames − 1)` right-hand sides. A map divided by a scalar field (a field of maps) and
applied per triangle; `&`, `^`, `dual`, `.cast(Upright)`, `where`, `.abs()`, `.squared()`,
scalar `exp`, `isfinite`, `antinorm` of a difference of points (the ring's and the coils'
radii). No eigenproblem, no `derivative`, no random numbers. `render.py` (78 lines): a field
animation and one chart.

**4. Does gax have it?**

| feature | gax |
|---|---|
| the algebra | has: `gax::stap`. numga's `dual()` carries the metric's sign where gax's `dual()` is the metric-free complement; `relativity_gps.rs:67` reads `-mv.t.dual()` as `t().dual()`. Here also duals of vectors (`x`, `z`, `w`) and of bivectors (`xz`, `yz`, `zx`): each blade's sign is to be fixed when porting (not derived here) |
| `Upright` | has, differently: no `[e1, e2]` part in stap; `cast` to `OriginHyperplane` (four coefficients), or leave the slopes as they come |
| a field of maps `(Excitation- <- Field+)[F]` | has: a `Field` of maps, or the scalar `1/permeability` kept outside the constant map (it is a scalar factor) |
| topology, corners, means, interior selection | has: `Topology<3>`, `incidence(2, 0)`, `means(2)`, `interior(0)`, `SparseMap::selection` |
| `off[2, 0]` | has, differently (as `induced_charge`) |
| `shapes.box` / `Simplicial.grid` | missing as a shared constructor (example crate), as `induced_charge`; `outward` for a planar sheet is a sign check of each triangle's area |
| assembly, `storage + stiffness/2` | has: `Incidence::assemble`, `&a + &b`, `scaled` |
| two factorisations reused | has: `SparseMap::factor()` → `SparseLu::solve`; both operators are symmetric positive definite (`interior` rows only), so CG `solve` also fits |
| `antinorm` of a point difference in STAP | has, differently: `IdealNorm` is not implemented for `stap::Direction`; `d.dual().norm()`, or the two coordinates by hand |
| drawing | field lines as contours of the potential: `examples/numga/src/contour.rs` |

**5. Derivatives.** None. The time derivative is the difference quotient of the scheme.

**6. Tests.** 1 function, 6 assertions; upstream run 2 s. A 9 × 7 grid:
- `potentials.isfinite()`;
- `final_field & reluctance(final_field) >= 0` per triangle (the stored energy density);
- `|Σ_V source| < 1e-8` (the bound current of the magnet sums to zero);
- `|Σ_V dual_area · (z & current)| < 1e-8` on every frame (no net axial current);
- `heating >= 0`;
- one drawing-only (`len(frames) == n_frames`); two figures closed.
No random draw. `main()` repeats finiteness, `heating >= 0` and the net current `< 1e-8` on the
97 × 73 grid over 100 frames.

**7. Size and difficulty.** `core.py` 108, `scenarios.py` 109 (render 78). Smaller than
`electromagnetism_piezoelectric` (1245 lines); the solver part is a third of
`electromagnetism_eddy_brake` (2110 lines), which also steps an induction problem with a reused
factorisation, in VGA3D. Hard part: the isolated-ring constraint (a one-off `uniform` solve, then per
step one solve, a weighted mean and a normalisation), whose order of operations must be kept
for the `1e-8` net-current test. Not fragile but worth knowing: `|Σ source| < 1e-8` holds
identically, to rounding, because a triangle's three corner gradients sum to zero. Fragile: on
the 9 × 7 test grid the `interface_width` of 0.035 is far below the spacing (0.41), so each
material is a few vertices, as in `induced_charge`; the test's facts do not depend on it.

---

## electromagnetism/superconductor

**1. What it computes.** London electrodynamics on a planar cross-section, with an axial
potential per vertex. (a) A rod in a disk is cooled through its transition in a uniform applied
field: each step solves `(conduction/dt + Ampère stiffness + London weight) A = rhs` on the
interior vertices, the London weight growing with the superfluid share `1 − T⁴`; two reference
potentials are carried side by side (a superconductor, which expels the flux, and a perfect
conductor, which freezes it in), then the applied field is switched off. (b) A ring with a
hole: the axial field satisfies a screening equation (`λ² · kinetic form + lumped mass`) in the
metal and is constant in the hole; two solves with unit boundary data on the hole and on the rim
give a basis, the fluxoid of each basis field fixes the combination for a given quantum number
and applied field. (c) The retained quantum number after field cooling: the candidate (of six)
with the least sum of magnetic departure and kinetic energy, for 77 cooling fields. Outputs: a
cooling animation, the decay of the field below the rod's surface, trapped-flux pictures, the
staircase of retained flux.

**2. Algebra and kinds.** numga `STA` (`x+y+z+t-`) = `gax::sta` (`e1 e2 e3 e4`, the same blades
and order, guide §17). Kinds: `Scalar+`; `Plane+` = the vectors within `x, y, z` (`sta` has no
such part: the full `sta::Vector`); `Point-` = their duals, the trivectors `e234 e314 e124` (`intrinsic::Trivector`
with a zero `e123`); `Field+` = `sta::Bivector` (alias `Field`); `Excitation-` = antibivector
(`intrinsic::Bivector`, the alias `Forque`); `Current-` = antivector (`intrinsic::Trivector`);
`Scalar-` (the join of four antivectors, `double_areas`: scalar grade, intrinsic). Maps: `vacuum = Field.dual()`
(`Excitation- <- Field+`), `inertia = mv.t | (Current & time).dual()` (`Plane+ <- Current-`).

**3. Library features used.** `shapes.concentric_disk(np.array([1.0, 2.0]), 56)` and
`([0.5, 1.0], 40)` (staggered rings, triangulated by `scipy.spatial.Delaunay`),
`boundary[2, 1]`, `d[0]`, `incidence[2, 0]` with `.mean` and `.adjugate()`,
`reading(interior[0], 0)` and `reading(np.flatnonzero(mask), 0)`, `exterior[0]`,
`elements[2]`, `n_elements`. `spdiag`, sums of sparse maps, a vertex field added to a sparse
map (`screening`; by its comment a diagonal — the addition rule in `numga/sparse` was not
found by grep and is not determined), `* Scalar`. Sparse LU: in (a) a new operator at each of
the 270 steps (the London weight changes), with a `[2]`-batched right-hand side; in (b) one
operator and two right-hand sides, called once per use of `ring_fields`. `&`, `^`, `|`, `dual`,
division by an intrinsic scalar field, `antinorm` of points (centroid radii), `norm`, masks,
`argmin`; in the renderer a `log` fit. No eigenproblem, no `derivative`, no random numbers.
`render.py` (151 lines): contours of the potential (the field lines), four matplotlib figures.

**4. Does gax have it?**

| feature | gax |
|---|---|
| the algebra, `dual` maps | has: `gax::sta`; numga's `dual` is `hodge()` there (guide §17), `Bivector::slot().hodge()` the vacuum map; `-mv.t.dual()`, `mv.z.dual()`, `mv.xy` through `vacuum`: signs per blade to fix when porting |
| spatial part of the vectors, points as trivectors without `e123` | has, differently: the full `Vector` and `intrinsic::Trivector` (a fourth coefficient that stays zero) |
| `shapes.concentric_disk` | has: `Mesh::concentric_disk(&boundaries, divisions)` (`examples/numga/src/mesh/disks.rs:64`), used by `electromagnetism_eddy_brake/scenes.rs:72` and `mechanics_seismic_waves`; triangulated by the crate's own Delaunay (`mesh/delaunay.rs`), so the triangles' order and, on co-circular quads, their diagonals may differ from scipy's. It returns the crate's `Mesh<Vector3>`: lift the positions to STA points and build a `Topology<3>` |
| `boundary`, `d`, corners, interior, exterior, arbitrary vertex selection | has: `Topology::d(0)`, `facets`/`incidence`, `interior(0)`, `exterior(0)`, `SparseMap::selection` |
| assembly, diagonal terms | has: `Incidence::assemble`, `SparseMap::from_diagonal`, `&a + &b` |
| a factorisation per step, two right-hand sides | has: `SparseMap::factor()` once per step and `SparseLu::solve` twice (or CG `solve`: each operator is symmetric positive definite); 270 factorisations (the number of vertices at 56 divisions was not computed) |
| division by an intrinsic scalar | has, differently: read its coefficient, or `inverse()` |
| `antinorm` of an STA spatial point | has, differently: `p.norm()` (the trivectors with `e4` square to one sign) or `p.hodge().norm()`; no `antinorm` by name |
| `argmin` over candidates, masks, `log` fit | plain Rust |
| drawing | `examples/numga/src/contour.rs`, charts by the crate's canvas |

**5. Derivatives.** None. "Energy minimisation" in `equilibrium_quanta` is an `argmin` over six
integer candidates, each a linear solve.

**6. Tests.** 1 function, 5 assertions; upstream run 3 s. Disks of 8 divisions:
- `areas > 0`;
- `‖Σ_corners gradient · height − y‖ < 1e-10` per triangle (the simplex gradients reproduce a
  linear function's slope);
- `depths >= 0` and `strengths > 0` along the radial ray;
- `retained_flux >= −1e-6` for five cooling fields;
- one drawing-only (`frame.ndim == 3`, three channels); four figures closed.
No random draw. `main()` adds (6 assertions, 56 and 40 divisions): the gradient fact; the fitted
decay length of the field below the rod's surface within 10 % of the penetration depth 0.12;
core potentials `< 0.02` (superconductor) and within 0.02 of the heights (perfect conductor);
trapped flux within 2 % of the quanta 1, 2, 3; the set of retained quanta is `{0, 1, 2}`.

**7. Size and difficulty.** `core.py` 168, `scenarios.py` 164 (render 151). Between
`electromagnetism_piezoelectric` (1245 lines, upstream 142 + 210) and
`electromagnetism_eddy_brake` (2110 lines, upstream 333 + 258), nearer the first; the disk and
its selections are as in `eddy_brake`. Hard part: `ring_fields`, where the fluxoid of each basis
field is read from `hole_unit · (screening · basis)` plus the hole's area, and the candidates ×
cooling fields batch (6 × 77 right-hand-side combinations of two basis solves) has to be laid out
by hand without numga's broadcasting. Fragile: the 10 % decay-length fit and the 2 % flux
quanta depend on the mesh (a different Delaunay diagonal changes them in the last digits only,
but the masks `<= 1.0 + 1e-9` on ring radii decide which vertices are metal); `radial_profile`
selects triangles by a strip of half-width 0.06 (0.25 in the test), a count that depends on the
triangulation.

---

## mechanics/articulated

**1. What it computes.** Reduced-coordinate dynamics of Brax's humanoid: a floating root link
and a tree of hinges. The state is the root's motor and rate (a line) and one angle and speed
per hinge. Forward kinematics composes the root motor with each joint's turn
`exp(home_axis · angle/2)` down the tree. The map `joint_rates = paths · diag(axes)` sends
joint speeds to link rates; inverse dynamics (recursive Newton–Euler) runs it forward for rates
and accelerations and its adjugate back for forques (`axis & forque` per joint, the sum of all
link forques for the root). The mass matrix is the pullback of the world link inertias through
the same map, in three blocks (root 6 × 6, coupling, joints), and forward dynamics solves it
by eliminating the root block. `drop_step` is a linearly implicit Euler step in which hinge
damping and stiffness, joint stops and the ground's penalty contact (a spring, a damper and
friction at each ball's lowest point) enter as extra maps, pulled back the same way and scaled
by `dt` and `dt²`. Scenarios: the humanoid dropped on the ground for 60 frames of 4 steps
(`dt = 0.01`), its energy, and a throughput benchmark of free-flight steps over batches of
1 to 4096 robots.

**2. Algebra and kinds.** numga `PGA3D` on a `JaxContext` in float64 = `gax::pga3d`. `Motor`
(`pga3d::Motor`); `Rate+` = bivector (`pga3d::Line`, alias `Twist`): joint axes, link rates and
accelerations; `Forque-` = antibivector (`pga3d::Forque` = `intrinsic::Line`): momenta and
forques; `Force-` = antiscalar (`intrinsic::Pseudoscalar`): a joint's generalised force, paired
with its scalar speed; `Point-` (`pga3d::Point`), `Plane+`; maps `Inertia = Forque- <- Rate+`
(`Forque<(Twist,)>`), `Hinge = Force- <- Scalar+`, `Quadric = Plane+ <- Point-` (the contact
balls). `flip = mv.antipseudoscalar([1.0])` relabels an intrinsic join as an extrinsic line
(gax: `with_orientation()`).

**3. Library features used.** A 1-D `Simplicial` of directed joints as the tree, read only
through `reading(indices, 0)` (root, tails, heads, ball carriers), `elements[1]`,
`n_elements`; `paths` (`Scalar+[V <- E]`) by `n_generations − 1` sparse compositions. Sparse
maps whose cells are maps between different kinds (`(Rate+ <- Scalar+)[V <- E]`), `spdiag` of
a field of maps, `sparse(field)`, `sparse.adjugate()(field)`, `sparse.adjugate()(maps(sparse))`
(the pullback, a sparse `[E <- E]` of `Hinge` cells), `.to_dense()`, dense `solve` of a map
(the 6 × 6 root inertia) and of a dense field system (17 × 17), `.sites.sum()`. `exp` of lines,
`>>` and `<<` of motors on lines, forques and on a map (`motors >> inertias(motors << Rate)`),
`commutator`, `&`, `regressive`, `where`, the quadric's `lowest_point` imported from
`examples/mechanics/spinning_top/core.py`. JAX: `jax.jit` and `jax.lax.fori_loop` only, and a
leading batch axis of robots on every quantity; **no `derivative`, `jax.grad`, `jvp` or `vjp`**
(grep over the example). Random numbers: `np.random.default_rng(7).uniform(-0.5, 0.5, 17)` in
`flight_speeds()`, used by the throughput benchmark and the Brax comparison only. `render.py`
(86 lines): `numga.render.solids` (rods and balls, GPU ray traced); drawing only.

**4. Does gax have it?**

| feature | gax |
|---|---|
| kinds, orientations, `Inertia`, transport of an inertia by a motor | has: `pga3d::{Twist, Forque}`, `Forque<(Twist,)>`, oriented `>>`/`<<` (ADR-051); `mechanics_robot_arm.rs` and `mechanics_manipulability.rs` carry axes down a chain this way, `mechanics_inertia.rs`/`spinning_top` the inertia |
| `Hinge = Force- <- Scalar+`, adjugate of `Rate+ <- Scalar+` | has: maps from `Scalar` slots, `.adjugate()` with the complement tables of `Scalar`, `Line`, `Pseudoscalar` in pga3d (ADR-053) |
| the tree as readings | has, differently: parent and child index arrays; `SparseMap::selection` where a map is wanted. No tree type in gax, and none needed |
| `paths`, `joint_rates` as sparse maps with rectangular cells | has: `SparseMap::from_triples`/`compose`/`weigh`, `of` on a field, `adjugate()`; the cells may be maps (`C: Of<X>`) |
| the pullback `Jᵀ M J` | has: `adjugate().compose(&m.compose(&j))`, or the loops over paths written out (17 joints) |
| dense solve of the 6 × 6 root block | has: a map's `solve`/`inverse` (guide §6) |
| `to_dense()` and the dense 17 × 17 Schur solve | has, differently: no `SparseMap::to_dense`. Either a `BlockMap` of the root (one site, `Line` → `Forque`) and the joints (17 sites, `Scalar` → `intrinsic::Pseudoscalar`) with `solve_direct` — whether `BlockMap` accepts four different kinds was read from its signature, not tried — or the reduced 17 × 17 system filled into an array and solved by `gax::linalg` (`lu` and `lu_solve`, or `cholesky_solve`, over `SquareArr`), which is what upstream does |
| `lowest_point` of a quadric | has: `examples/numga/src/shared/mechanics_contact.rs:84`, the same formula |
| a batch of robots, jit | has, differently: a loop or `par_map` (`examples/numga/src/parallel.rs`); `docs/batch.md` batches kinds, not sparse solves |
| random joint speeds | has, differently: the crate's `rng` (`examples/numga/src/rng.rs`); its stream is not numpy's (README, "Random streams"), and no test depends on the values |
| the ray-traced solids | drawing: `examples/numga/src/scene3.rs` (the crate's 3-D scenes); no capsule primitive was found by grep, so rods as the scene draws them or a few lines of the port's own |

Nothing is missing.

**5. Derivatives.** Upstream takes **none by automatic differentiation**; every derivative is a
map written by hand, and none goes through time steps or through a solve.
- *Link rates with respect to the generalised speeds* (17 joint speeds and the root's 6): the
  geometric Jacobian `joint_rates`, built from the carried axes and the path matrix, through
  chains of up to 7 joints (the tree's depth, counted by hand from the tables: two abdomen
  hinges, a third to the pelvis, three hip hinges, the knee; 18 links, 17 hinges). By hand; it is linear in the speeds, so there is
  nothing to differentiate once the axes are placed. gax: by hand, as `mechanics_robot_arm.rs`;
  to check it, `jet::jacobian` of the forward kinematics in the 17 angles (forward mode, 17 to
  23 inputs).
- *Mass matrix* (23 × 23 in blocks 6 + 17): the pullback of the link inertias, not a Hessian of
  the kinetic energy. By hand. A check by `jet::hessian` of the energy in 23 speeds is possible.
- *Bias forces*: inverse dynamics at zero acceleration, with the commutator terms
  `rate × axis · speed` and `rate × momentum` written out. By hand.
- *Linearisation of the forces for the implicit step*: hinge damping and stiffness (diagonal
  `Hinge` maps), active joint stops, and per ball a contact damping map
  `bottom.regressive(dampers(bottom.commutator(Rate)))` and a stiffness map, at the frozen
  lowest point and frozen contact switch; 6 inputs per link, 1 per joint. By hand, an
  approximation (the lowest point's own motion is not differentiated). gax: by hand with open
  slots (`x.commutator(Twist::slot())`); `jet::jacobian` in a twist (6 inputs) would give the
  exact one, which upstream does not use.
The tape (`gax::tape`, `field::gradient`) has no use here: nothing is a scalar function of
many inputs through a deep computation; a gradient through the 240-step trajectory or through
the chain is not taken.

**6. Tests.** 1 function, 5 assertions; upstream run 22 s (JAX compilation; the log says
`1 passed in 20.80s`).
- `initial_energy.isfinite()`;
- round trip: inverse dynamics at the home state, with `(rate, speeds)` passed as the
  accelerations, then forward dynamics on its forces, recovers them: `norm < 1e-8` for the root
  rate and the joint speeds;
- three drawing-only (`len(figure.axes) == 1`, `len(frames) == 2` after one `drop_step`,
  `len(chart.axes) == 1`).
No test depends on a random draw (the throughput chart is drawn from given numbers).
`main()`: the round trip `< 1e-8` at the last state; `(E[k+1] − E[k]) / |E[0]| < 0.03` on all
60 frames; `E[-1] / E[0] < 0.25`; throughput finite and positive.

`brax_comparison.py` (376 lines, not to be ported) compares free-flight steps
(`core.free_step`: no ground, no joint limits) at `dt = 0.003`, 13 steps per call, for batches
of `4**arange(7)` humanoids from Brax's initial pose with the same `flight_speeds()`: numga
with dense and with sparse execution (float64) against `brax.generalized` in float64 and, in a
subprocess, float32. It records tracing and lowering time, XLA compile time and the best
steady-state steps per second of 5 windows, and counts logical lines per subsystem (spatial
math, model, kinematics, inverse dynamics, mass matrix, forward dynamics, integrator) of
`core.py` against the Brax and MuJoCo sources; three charts. It needs `brax` and `mujoco`.

**7. Size and difficulty.** `core.py` 311, `scenarios.py` 403 (render 86). The largest of the
seven: about 1.5 × `mechanics_rattleback` (1101 lines) and three to four times
`mechanics_robot_arm.rs` (430 lines, upstream 83 + 118), whose serial chain and by-hand
Jacobian it generalises to a tree with a floating root. Hard part: `drop_step`, where the
contact's and the stops' maps are added to the link and hinge maps before the pullback and the
Schur solve, with numga's adjugate pairings (extrinsic factor first) deciding the signs of
`axis & forque` and of the coupling block. Fragile: the two energy thresholds of `main()` depend
on a contact trajectory with `where`/clip switches (a different rounding order can move a
contact by a step); the round-trip test is exact algebra and robust. The humanoid's tables
(masses, capsule sizes, axes, limits) in `scenarios.py` are long and must be carried over
digit for digit. The throughput benchmark has no meaning in a port beyond a timing line.

---

## orientation/spinning_wheel

**1. What it computes.** The angular momentum, kinetic energy, torque and mechanical power of a
wheel of three rim masses turning about its hub, once in the plane and once in space, each
beside its mirror image. Positions and pushes are intrinsic antivectors, the turning rate an
extrinsic bivector; a mass's velocity is `point.commutator(rate)`, the inertia map is the sum
of `point.regressive(point.commutator(Rate) · mass)`, the momentum `inertia(rate)`, the energy
`(momentum & rate)/2`, the torque `handle & push`, the power `torque & rate`. The point of the
example is that one `core.py`, instantiated for `VGA2D` and for `VGA3D`, gives the same numbers,
and that a mirror (`mv.x >> …`) carries momenta and torques to those of the mirrored wheel
while the pairings (energy, power) do not change. `turning` yields the turned wheel for the
drawing.

**2. Algebra and kinds.** numga `VGA2D` (`x+y+`) and `VGA3D` (`x+y+z+`) = `gax::vga2d` and
`gax::vga3d`. `Point-` = antivector: in the plane `intrinsic::Vector`, in space
`intrinsic::Bivector`. `Rate+` = bivector: `vga2d::Twist` (= `Pseudoscalar`), `vga3d::Twist`
(= `Bivector`). `Momentum-` and `Torque-` = antibivector: `vga2d::Forque` (= intrinsic
`Scalar`), `vga3d::Forque` (= intrinsic `Vector`). Inertia `Momentum- <- Rate+`
(`Forque<(Twist,)>`). The mirror is the vector `mv.x` as a versor.

**3. Library features used.** `examples.instantiate(CORE, algebra)` (one module body per
algebra), `commutator` with an open slot, `regressive`/`&`, a map applied (`inertia(rates)`),
batch axes `[n_wheels, n_masses]` with `.sum(axis=-1)`, `exp` of a bivector, `>>` of a rotor
and of a vector (a reflection) on intrinsic kinds, `antinorm` of antibivectors (differences of
momenta and of torques), `dot` of two intrinsic velocities in `main()`'s checks. No fields, no
sparse maps, no solve, no mesh, no `derivative`, no random numbers. `render.py` (102 lines):
one matplotlib figure of the four wheels.

**4. Does gax have it?**

| feature | gax |
|---|---|
| the kinds and their orientations in both algebras | has: `vga2d`/`vga3d` with `Twist`, `Forque`, `intrinsic::*` (ADR-051, ADR-052) |
| inertia of point masses as a map, energy as a pairing | has: `orientation_mirror_energy.rs` builds `Forque<(Twist,)>` in VGA3D and mirrors it (`mirror >> inertia.of(mirror << Twist::slot())`, line 85); `gax::motions::Motions::point_inertia` and `pair` give it for `Vga2d` and `Vga3d` generically |
| one body for two algebras | has, differently: a function generic over `gax::motions::Motions` for the inertia, momentum and energy; the torque `handle & push`, the velocity `point × rate` and the reflection by a vector are not in the trait, so a small trait of the port's own, a `macro_rules!` over the two modules, or two short copies. Rust has no module instantiation |
| reflection `mv.x >> x` on intrinsic values | has: a `Vector` is a versor in both algebras, and `>>` is oriented (guide §5) |
| `antinorm` of an antibivector | has, differently: `norm()` (Euclidean: the norm of the dual is the norm), or for the 2D intrinsic scalar its absolute value; no `antinorm` by name |
| `dot` of two intrinsic values | has, differently: `metric` on the values themselves; in a Euclidean algebra the dot of the duals equals it |
| `exp`, `>>` | has |

Nothing is missing.

**5. Derivatives.** None.

**6. Tests.** 1 function over the two scenes, 4 assertions each (8 evaluated); upstream run 5 s.
- `|energy − Σm · speed²/2| < 1e-9` (masses 1, 1.5, 0.5 on the unit rim, speed 3: 13.5), both
  wheels;
- `|power − push_strength · speed| < 1e-9` (1.5 · 3 = 4.5);
- `antinorm(momenta[1] − mirror >> momenta[0]) < 1e-9`;
- `antinorm(torques[1] − mirror >> torques[0]) < 1e-9`;
- the figure is drawn and closed, without an assertion.
No random draw. `main()` has 8 assertions at `1e-9`: energy against `½ Σ m v·v` from the
velocities, power against `push · velocity`, the mirrored momenta and torques, equal energies
and powers of a wheel and its image, and the plane's numbers equal to space's.

**7. Size and difficulty.** `core.py` 54, `scenarios.py` 103 (render 102). The size of
`orientation_mirror_energy.rs` (330 lines, upstream 57 + 62), whose VGA3D half it repeats with
a torque and a power added; the smallest of the seven. Hard part: writing the body once for two
algebras whose kinds differ in size (a 2D torque is one number), without losing the types that
are the example's subject. Nothing looks wrong; the space scene is the plane's wheel tilted by 0.9 in `yz`.

---

## Closing table: what gax lacks

Missing in the strict sense (looked for in `docs/`, `crates/gax-core/src`, `crates/gax/src`,
`examples/numga/src` and the existing ports). All three are constructors of the example crate;
nothing is missing in gax-core, the generated algebras or the mesh/DEC code.

| feature gax lacks | layer | examples that need it |
|---|---|---|
| A triangulated grid as a shared constructor, with numga's numbering and diagonal (`Simplicial.grid((n, m))`: vertex `(i, j)` at `i·m + j`, each cell cut along `(i, j)–(i+1, j+1)`; `shapes.box` is the same with coordinates and an orientation check). A local copy is `grid_faces()` in `examples/numga/src/bin/surfaces_motor_loop.rs:109`; `piezoelectric/scenes.rs::strip` has another pattern | example crate (`examples/numga/src/shared/simplicial.rs` or `mesh.rs`) | induced_charge, josephson, magnetic_materials (3) |
| A tetrahedral ball, `shapes.ball(levels, n_layers)`: a sphere coned to the origin, shells by the staircase product of the sphere with a chain, tetrahedra wound outward. Needs `cone`, `product` with a 1-D chain, and an orientation pass for top simplices | example crate (`shared/simplicial.rs`) | dynamo (1) |
| The sphere as upstream builds it at this revision (`shapes.sphere` = `polytope((3, 5))` subdivided): the crate's `icosphere` is the older table, a quarter turn about z away with another vertex order | example crate (`shared/simplicial.rs`) | dynamo (1; its test does not depend on it, `main()`'s numbers do) |

Present but spelled differently, met often enough to decide once (not missing):

| feature | layer where a name would go | examples |
|---|---|---|
| `antinorm` (the norm of the dual) outside PGA2D/PGA3D points and directions: `IdealNorm` covers only those. Written as `hodge().norm()` or `norm()` in non-degenerate algebras, `dual().norm()` on a direction of a degenerate one | generated algebras (`gax::IdealNorm` for `stap::Direction`; `algebra!` for custom degenerate algebras), or nothing | dynamo and superconductor (STA spatial points), induced_charge (custom `x+y+t-w0` directions), magnetic_materials (STAP directions), josephson (a 5D antibivector and antivectors), spinning_wheel (VGA antibivectors) (6) |
| `topology.off[n, m]` (the vertices facing each corner): by `incidence(n, 0).pick` | mesh code | induced_charge, magnetic_materials (2) |
| A leading batch axis on fields through a sparse map or solve: a loop, or `par_map` | example crate | josephson (5 rapidities), superconductor (2 references; 6 × 77 combinations), articulated (robots) (3) |
| A sub-kind of a standard algebra's kind (`within(Algebra("x+y+"))` in STAP, the spatial vectors of STA): the full kind, or a cast | generated algebras | magnetic_materials, superconductor, dynamo (3) |
| `SparseMap::diagonal()`: filter `couplings()` | gax-core `field/` | dynamo (1) |
| `SparseMap::to_dense()` and a dense solve of a run-time-sized system of mixed kinds: `BlockMap::solve_direct`, or `gax::linalg` on an array | gax-core `field/` | articulated (1) |
| A shared streak (line-integral) texture for drawing a vector field: ports draw their own | example crate | induced_charge (1; drawing only) |
| One body for two algebras: `gax::motions::Motions` covers inertia and pairing, not the torque join or the reflection | example crate | spinning_wheel (1) |

No example of this group takes a derivative by `derivative` or JAX autodiff; `articulated` writes
its Jacobian, mass matrix and force linearisations by hand. No example carries physics in a
shader. All five electromagnetism examples run on simplicial meshes (three on a grid, one on
`concentric_disk`, one on `ball`).

## Suggested porting order

1. **orientation/spinning_wheel** — nothing missing, no mesh, the size of
   `orientation_mirror_energy.rs`.
2. **electromagnetism/induced_charge** — first to need the shared grid constructor; the smallest
   mesh example (192 lines upstream), one reused factorisation, a custom 4D algebra like
   `relativity_radar.rs`'s with one more direction.
3. **electromagnetism/magnetic_materials** — the same grid and the same corner-gradient geometry
   in the standard `stap`; adds the isolated-conductor constraint.
4. **electromagnetism/josephson** — the same grid; no solve, but a 5D custom algebra with parts
   and a versor for the phase plane.
5. **electromagnetism/superconductor** — no missing feature (`Mesh::concentric_disk` exists);
   larger, with batched solves to lay out by hand.
6. **electromagnetism/dynamo** — needs the ball and upstream's sphere; reuses the Whitney
   operators of `electromagnetism_beltrami_fields`; two eigenproblems.
7. **mechanics/articulated** — nothing missing, but the largest (714 lines upstream without the
   Brax comparison) and the one whose signs depend most on the pairing rule gax is about to
   adopt; best after that change has landed.
