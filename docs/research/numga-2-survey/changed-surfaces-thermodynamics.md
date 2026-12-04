# G6 (surfaces, thermodynamics): what the sweep changed between numga 35797de (the pin) and 6e6dbaa4 (the head)

28 units (19 surfaces, 9 thermodynamics). Decided from the code of both revisions (tests, `core.py`, `scenarios.py`,
`plumbing.py` / `numerical.py` where a unit has them; `thermodynamics/rendering.py` for what carries math) and from the
Rust ports under `examples/numga/src/bin/` and
`examples/numga/src/shared/`. Nothing was run that imports numga, no cargo. Closed-form
derivatives that replaced JAX were checked by hand against the functions they differentiate; meshes were compared by
reading the generators (and, for the sphere and torus, by a numpy-only emulation of the index arithmetic; the
scripts were not kept).
Six units (connections, dirac_kahler, frame_fields, minimal_surfaces, regge_calculus, whitney_forms) were read by one
sub-reader; its S and F conclusions were re-read, and the decisive ones (regge_calculus turning planes and mirror test,
whitney_forms in PGA3D, the `adjugate` docstrings at both revisions, connections' `sphere_corners`) checked against the
code again.

How to read the letters: `F (same numbers)` means the formulation was rewritten and the rewrite gives the pin's numbers
(derived by hand, not evaluated); a bare `F` can move a sign, a kind or a returned shape. `S (tests)` means only the
sizes the tests run on changed; the scenes that `main()` draws kept their constants. Port impact `none` includes the
common case "upstream dropped or loosened checks that the port still has at the pin's sizes and tolerances"; renames are
only noted as optional. `test (optional)` means the head asserts a fact, or reads a statistic, that the port lacks.

## Facts that hold across the group

- The pattern of the sweep in this group: the tests were merged into one or two functions per unit that run toy sizes
  and often assert nothing but that the scenes run and draw; the math checks moved into `scenarios.main()` under
  `# checks` (not run by pytest), mostly loosened (1e-12..1e-14 → 1e-9..1e-10), or disappeared. The ports keep the pin's
  tests at the pin's sizes and tolerances, so for most units the port is now the stricter of the two.
- Thermodynamics left JAX. Every derivative is now a hand-written closed form, typed as a covector element
  (`Vector+`, paired with a state by `&`) where the pin had a map `Scalar <- State` from `derivative(f)`. In all eight
  math units the derivative is the same quantity with the same numbers (checked by hand: state_space, contact_geometry,
  heat_cycles, phase_change, property_charts, ruppeiner; entropy_production and generic used JAX only in tests).
  The ports use gax jets and need no change. The "direction along a constraint with unit rate of another reading"
  is `constraint / (slope ^ constraint).dual()` instead of a stacked two-reading `solve`; its sign is pinned by
  property_charts' head test (`t & directions == 1` at 1e-12).
- `numga.topology.Simplicial` keeps the pin `Mesh`'s conventions line for line (top simplices in the caller's order,
  lower simplices sorted and unique; `boundary`, `incidence`, `d`, `corners`, `split_faces`, `spanning_tree`,
  `circulation`, `vertex_simplices` = pin `vertex_faces`; `facet_opposites[:, 0/1]` = pin `edge_opposites` left/right;
  `Simplicial.grid((r, c))` = pin `grid_faces`, vertex `(i, j)` at `i * c + j`, diagonal `(i, j)-(i+1, j+1)`). A unit's
  mesh changes only through its generator in `examples/util/shapes.py`:
  `shapes.surface` = pin `Mesh.read` (same centring, scaling, outward winding, file order);
  `shapes.convex_boundary` = pin `Mesh.closed(ConvexHull(..))`; `shapes.delaunay` winds every triangle positive (pin
  `Mesh.triangulate` passed scipy's simplices raw); `shapes.triangular_disk`, `shapes.hexagonal_disk` are the pin's
  constructions; `shapes.sphere(levels)` is NOT the pin's icosphere vertex for vertex (midpoint splits of
  `polytope((3, 5))` through a convex hull: the same point set up to a quarter turn about z, another vertex order and
  face order); `shapes.torus` cuts its seam column along the other diagonal.
- `~X` on scalar sparse operators became `X.adjugate()`; for incidence-like maps between scalars this is the transpose,
  as before. But the library's `adjugate` of a map changed its defining pairing (numga/extensions/systems.py; pin:
  `A.adjugate()(c) & x == c & A(x)`, complement on the left; head: the extrinsic factor on the left of each pairing).
  In an even dimension the two differ by -1 for a map with an odd-grade extrinsic output (VGA2D `Plane+ <- Scalar+`),
  in VGA3D they agree. So in the VGA2D units dirac_kahler, regge_calculus and whitney_forms every pulled-back form
  `G.adjugate()(M(G))` has the opposite sign at the head (positive now) and upstream moved explicit minus signs to
  match. No solved quantity changes. The ports rely on gax's adjugate having the pin's reading
  (`surfaces_dirac_kahler/dirac.rs` l.120-123, `surfaces_whitney_forms/tests.rs` l.318-326). Derived from the two
  docstrings and the moved minus signs, not evaluated.
- `norm` → `antinorm` on points: the same number on VGA3D antivector points and VGA2D patches; in PGA3D the `antinorm`
  of a difference of unit-weight points is the Euclidean distance.

## Table

| unit | letters | tests pin → head | what changed (one line) | port impact |
|---|---|---|---|---|
| surfaces/arap | S (tests), C | 2 → 1 (4 assert/allclose → 3) | same local-global iteration (`~X` → `X.adjugate()`, `norm` → `antinorm` on VGA3D points: same numbers; `deform` split into `cotangent_weights`, `local_rotors`, `deformation_states`); the turning-equivariance test is dropped; the pytest scene shrank from the full bend (10 divisions, 48 poses, 6 iterations) to `bending_setup(divisions=2, n_poses=1)` with 2 iterations and checks only "rest stays at rest" (1e-9) and the energy decrease; handle fit and angle preservation live in `main()` only | none (port has both pin tests and the rest check; optional rename `deform` → `deformation_states`, `bending` → `bending_setup`) |
| surfaces/connections | S, C, F | 4 tests (11 allclose + 4 assert) → 1 test (16 asserts: 12 math, 4 drawing) | tests now run on toy sizes (icosahedron level 0, 4 ring steps, torus 6x3) at 1e-9 and keep only tangency/pairing/residual facts; the solid-angle, random-extra-turn holonomy, unmet-index, stripe-mismatch and cross-alignment checks are dropped from pytest (all but the random-turn one survive in `main()`, loosened); sphere is `shapes.sphere` (singular vertices 9, 10 no longer antipodal), torus has another diagonal in its seam column; Laplacian is now `(Plane+ <- Point-)` by `adjugate` and `Point.dual()` (same solutions) | test (optional: three tangency asserts new at head; nothing to drop: the port keeps every pin test and the pin's tighter `main()` tolerances); scenario none unless vertex-for-vertex agreement with the head is wanted |
| surfaces/developability | S (tests), C | 3 → 2 (4 allclose/assert + 1 → 4 + 1) | same energy, gradient, stiffness and flow step (names changed; the flow runs under `jax.lax.scan` in strides); new fact: the cylinder's energy gradient vanishes (norm < 1e-10); cylinder eigenvalue tolerance 1e-13 → 1e-10; the finite-difference gradient test on the bunny is dropped; the flow test shrank from 100 steps (decreasing at 0, 25, .., 100 and below 0.2 of the start) to one step (energy falls) | test (add: cylinder gradient norm < 1e-10; nothing to drop: port has the three pin tests and `main()`'s 0.1 check) |
| surfaces/dirac_kahler | S (tests), C, F | 3 tests (13 assert + 20 allclose) → 3 tests (37 asserts, 4 of them drawing) | same operators and same three tests, on coarser test meshes (annulus 7 → 6 rings and 6 → 5 rings; wave 45 → 20 steps) with every tolerance loosened to 1e-12/1e-11 and the vorticity threshold 1e-3 → 1e-4; `even_divergence` is written with an explicit minus because the library's `adjugate` reads extrinsic-first at the head (the same operator); the `Operators` class is split into functions | none (the port keeps the pin's sizes and tighter tolerances; note for the library: when gax's adjugate takes the head's reading, `even_divergence` needs the minus and `even_laplacian` changes sign) |
| surfaces/dirac_waves | S (tests; sphere renumbered), C | 2 → 1 (5 allclose/assert + 2 → 2 + 2) | same Dirac operator, leapfrog and standing modes (`spread` → `dirac_system` + `pulse_states`, `modes` → `standing_modes` + `mode_states`); mesh `Mesh.icosphere(3)` → `shapes.sphere(3)` (same sphere up to a rigid turn and renumbering); pytest now runs on the bare icosahedron (level 0), one pulse step and one level, asserting only "vertex areas sum to face areas" (1e-12, new) and "the four constant modes have zero frequency" (1e-9); energy conservation, the south-pole focus and the whole-number frequencies (0.03) are in `main()` only, with a new adjointness check (1e-12) | test (optional adds: total vertex area = total face area to 1e-12; `<A f, D probe> = <D~ A f, probe>` to 1e-12 relative; port keeps both pin tests at level 3) |
| surfaces/frame_fields | S (tests), C | 4 tests (16 assert + 27 allclose) → 3 tests (11 asserts: 1 import probe, 9 math, 1 drawing) | math unchanged; the Darboux/Whitney/Maurer–Cartan test and the skyrmion test are dropped from pytest (a few of their facts live on in `main()`, the Darboux identity now on one probe direction only); the harmonic-frames test runs on a coarser saddle (5 → 4 divisions, 12 → 6 relaxation steps) at 1e-12/1e-10; `relax_rotor_frames` → `rotor_relaxation` yields rotors only | none (the port keeps both dropped tests and the pin's tolerances; optional rename `relax_rotor_frames` → `rotor_relaxation`) |
| surfaces/k_surfaces | S (tests) | 3 (one ×2) → 4 (20 allclose + 1 assert → 20 assert + 1) | same normal net, integration and Backlund propagation (`complete` → `quad_normal`, `positions` → `surface_points`, `partner` → `backlund_normals`; the saddle moved from scenarios into `core.saddle_patch`); the tests run on smaller nets: `n_half` [7, 12] → [3, 6] with the diagonal spread bound 0.5 → 0.2, and 12 → 5 in the Backlund and mirror tests; same facts at 1e-10, sizes read by `antinorm` (VGA3D points: same number) | none (port keeps [7, 12], 12 and 0.5: stronger; optional renames) |
| surfaces/koebe | C | 2 → 1 (5 assert + 1 → 2 + 1) | same Newton solve, centring and boosts (`koebe` → `koebe_circles`, `touching` → `tangency_points`, `apexes` → `cone_apexes`, `centre` → `balance_centre`; the start caps and the boost rotors moved into core); same 32-point seeded hull; pytest keeps only "unit circles" and "neighbours touch" (1e-10) and on a frame whose boost is the identity (`boost_states(.., 2)` has turn angles 0 and pi, rapidity factor sin^2 = 0); sphere tangency of both polyhedra and the balance (1e-4) are in `main()` only | none (port keeps both pin tests over the boosted frames) |
| surfaces/minimal_surfaces | C, F (same numbers) | 5 tests (7 assert + 12 allclose) → 2 tests (5 asserts: 1 import probe, 2 math, 2 drawing) | all three math tests dropped from pytest (area-gradient identities, finite difference, Enneper conjugate and its double, Bonnet normals); the smoke test asserts only "one Plateau step lowers the area" and "interior flux < 1e-10"; `main()` loses the three area-gradient identities and gains a curvature bound and a Bonnet isometry check (edge lengths 1e-2, normals 5e-2); the local Laplacian is assembled as `gradients & turned_sides / 2` instead of `(gradients \| gradients) * areas` (the same matrix) | test (optional: `main()`'s new Bonnet edge-length and normal facts and the curvature bound; nothing to drop: the port keeps the three pin tests); rename `relax_plateau` → `plateau_states` |
| surfaces/motor_loop | S (frame sampling, tests), C | 2 → 2 (6 assert + 1 → 3 + 1) | same Loop subdivision of motors against points (`subdivide_motors` → `subdivided_motors`; scenes became generators `winding_states`, `turning_states`); the winding now samples a full period in 72 frames (pin: half a period in 37, played there and back): the same angles; the winding facts (rest equal to 1e-12, points wrung below 0.7, motors not) left pytest for `main()`; the turning test runs on a 3×2 ribbon (span 2.0 × 1.0), 1 Loop step, 4 frames, with the motor-surface bound 0.05 → 0.02 | none (port keeps both pin tests on the full scenes) |
| surfaces/projective_loop | C (minor) | 3 → 2 (6 assert/allclose + 3 → 6 + 3) | identical scenes and constants on `Simplicial(6, octahedron_faces)`; the perspective test is folded into the weights test and loses "positional orders differ by > 1e-2" (kept in `main()`); the Loop-step test's two exact equalities (`assert_array_equal` to 2 and 0) became `< 1e-12` | none (port keeps the pin's facts) |
| surfaces/qem (port `geometry_qem`) | C | 6 (one ×2) → 6 | same quadrics, collapse position, legality trials, greedy selection and contraction on `Simplicial`; in the repeated-collapse test the optimum's stationarity is asserted analytically, `cluster_quadric(optimum).norm() < 1e-9` (the summed initial-plane quadric of the merged cluster sends the optimum to a plane with no normal part), where the pin took a central finite difference (step 1e-4, atol 1e-9); the closed-mesh bookkeeping became `is_closed and is_manifold and euler_characteristic == 2`; the drawing test also runs one bunny collapse; `main()` adds the bunny's face counts and closedness; the "no legal contraction remains" error is gone | test (optional: the analytic stationarity in place of / beside the finite difference; port already has the bunny targets test) |
| surfaces/reciprocal | C, F (same numbers) | 2 → 1 (6 assert + 1 → 0 + 1) | same lift, stresses and folds (`slopes` → `face_planes`, `stresses` → `bar_stresses`, `folds` → `edge_folds`, the breathing became the generator `core.breathing_states`); the hat-function gradients are built from the two vertices off each corner, `sides / (sides & corner)` with `topology.off[2, 0]`, instead of the oriented side over the face's triple join (the same planes); sizes by `antinorm` (VGA3D); every pytest assertion is gone (balance, tension/fold signs, orthogonal duals, cotangent weights, Voronoi centres: all 1e-10), kept only in `main()` | none (port keeps both pin tests at 1e-10) |
| surfaces/regge_calculus | S, C, F | 3 tests (14 assert + 23 allclose) → 2 tests (22 asserts, 3 of them drawing) | corner rotors and vertex defects now turn in each face's own turning plane (`patches.normalized().dual_inverse()`), not in `mv.xy`: the same numbers on a counter-clockwise mesh, a mirrored sign on a clockwise one, with a new mirror-covariance test; the streamfunction is gone and `current` moved to the caller; tests run on a 2-division disk (was 6) at 1e-10/1e-9 and drop the Euclidean-metric, centre-curvature (rtol 4.5e-2), conformal-invariance, cotangent-equivalence, symmetry and centre-speed facts | rewrite (small: turning plane by the reference orientation in `corner_rotors` and the defects) + test (add mirror covariance 1e-10 and `main()`'s reciprocity 1e-10; nothing must be dropped; the streamfunction is now port-only) |
| surfaces/skinning (port `geometry_skinning`) | S (tests); otherwise N | 2 → 1 (3 allclose + 1 → 3 assert) | identical `blend_skin` and `cylinder`; `scenarios.skinning(vertices, weights, twist_angle)` now takes its inputs; the test runs a 3 × 6 cylinder (pin 12 × 24) with the same three radius facts at 1e-12 and the drawing folded in | none |
| surfaces/spin_transformations | S (tests), C | 5 → 2 (5 assert/allclose + 3 → 3 + 5 draws) | same Dirac residual, eigenfield, edge turning and least-squares vertices (`spin_transform_deform` → `deformed_surface`, `conformal_smooth` → `curvature_flow_states`, `recentred` → `recentred_vertices`, `roundness` → `core.surface_roundness`, `spot` → scenarios); cotangents and areas are written `(a \| b) / (a & b).norm()` and `(s0 & s1).norm() / 2` for the pin's `dual_inverse`/`commutator` forms (same numbers); spheres from `shapes.sphere`; pytest keeps only the Dirac = derivative × normals identity (now on level 1, was 3) and gains "zero change leaves the centred sphere" (1e-11, from `main()`); refinement convergence (0.6), dipole angles/correlation and Dirac-sphere energies left pytest; `main()` reads two statistics more strictly (spot: mean instead of median of the cosine change < 0.05; Dirac spheres: more than 65 % of corners within 0.1 instead of median < 0.1) | test (optional retune of the two statistics; nothing to drop: port has all five pin tests) |
| surfaces/surface_curvature (port `geometry_surface_curvature`) | C (minor), F (same numbers) | 4 → 4 (5 allclose + figures → 5 assert + figures) | the quadric's form is read as `surface(Point) & Point` (plane met with point) where the pin wrote `Point & surface(Point)` with a leading minus in the second fundamental form; likewise `-(..) & Direction` for `Direction & (..)` in the confocal form: the two orders differ by a sign in PGA3D and the explicit signs moved with them, so curvatures and confocal parameters are unchanged; tolerances changed from relative to absolute (placement 1e-6, umbilics 1e-8 / 1e-6, tip 1e-8); the figure test runs 16 pixels (48); `view_rays` moved to render | none (port tests are relative, as at the pin; optional renames `quadric` → `central_quadric`, `hit` → `ray_intersections`, `principal` → `principal_curvatures`, `confocal` → `confocal_parameters`) |
| surfaces/weighted_dual | C, F (same numbers) | 4 → 3 (8 assert/allclose → 7) | same poles, folds, inside conditions, dual lengths, linear program and nearest rescue (now split: geometry in `core`, `scipy` solves and the hull in the new `numerical.py`); poles and walls are built from the two vertices off each corner (`topology.off[2, 0]`) and the pole is the sum of the three hat gradients, where the pin took `d[1]` of the edge joins over the triple join (the same plane); pytest loses the whole rescue test (crossings agree with folds, fall steadily to zero, points stay on their rays to 1e-12; the first three live in `main()`, the last nowhere) and gains two facts on the unit-sphere mesh: all dual lengths positive, some face has its pole inside its walls; breath frames tested 3 → 2 | test (optional adds: `dual_lengths > 0` everywhere and a face with `pole_sides > 0` on all sides for points on the sphere; port keeps the rescue test) |
| surfaces/whitney_forms | S, C, F | 4 tests (18 assert + 33 allclose) → 3 tests (37 asserts, 4 of them drawing) | the tetrahedral forms moved from VGA3D (hats, gradients, patches, volume) to PGA3D: `tetrahedral_forms(topology, vertices, degree)` is the join of the corners off a simplex over its join with the simplex, a plane / line / point evaluated by `&`, checked by Kronecker pairings with the simplices' spans and by `edge = v_t ^ v_h`, `face = v_a ^ v_b ^ v_c`; helicity the same number (linking / 6); the streamfunction is gone; `Operators` class split into functions; tests on smaller sizes (triangle 8 → 4, tet 6 → 3, disk 5 and 6 → 2) at 1e-10/1e-9; the negative circumcentric weight on the obtuse diamond is no longer asserted; the Whitney mass is positive without the pin's minus (library adjugate reading) | rewrite (tetrahedral part only, if the port follows the projective formulation and its figure of pages and field lines) + test (new span pairings and wedge identities 1e-10, reciprocity 1e-10; nothing must be dropped; the port's minus on the mass energy stays while gax's adjugate has the pin's reading) |
| thermodynamics/contact_geometry | C, F (same numbers) | 5 (one parametrized ×2) → 1 (15 allclose + 1 assert → 0; 2 allclose moved to `main()`) | JAX derivatives written out by hand: `equilibrium` in closed form, new `entropy_tangent` and `helmholtz_pushforward` (a map `Ambient <- Ambient`); same numbers; all four math tests dropped, two section-contact checks survive in `scenarios.main()` at atol 1e-10 (were 1e-11) | none (port keeps jets and all four tests; optional rename `moving` → `tangent_stages`) |
| thermodynamics/entropy_production | C | 3 → 1 (11 allclose/assert + 1 → 0; 4 checks in `main()`) | the math is unchanged (JAX was only the test's `derivative(entropy)`; core is the same closed forms); `heat_flow` and the map `total_energy` removed, `exchange` yields `(state, time)` without the flow; both math tests dropped, four loose checks in `scenarios.main()` | none (port keeps both tests at 1e-11; optional rename `entropy_gradient` → `entropy_potential`, `energy_gradient` → `energy_potential`) |
| thermodynamics/generic | C | 4 → 1 (9 allclose/assert + 1 → 0; 4 checks in `main()`) | core identical up to names (`energy_gradient` → `energy_potential`, `entropy_gradient` → `entropy_potential`), no `jax.jit`; `scenarios.rates_of` removed (the drawing no longer takes the rates), `start` → `initial_state`; the three math tests dropped, four checks in `scenarios.main()` | none (port keeps the three tests; optional rename) |
| thermodynamics/heat_cycles | S, C, F | 3 → 1 (10 allclose + 1 assert → 0) | JAX derivatives written out (T, p, their slopes, the stroke tangents) with the same numbers; the circulations are bivector elements `dT ^ s`, `dp ^ v` instead of two-slot maps; the cycle's corners are a `Simplicial.loops([4])` complex and `cycle(n)` now returns the 4n stroke-start states (no repeated first state) and per-step heat and work instead of 4n+1 states and running sums; both math tests dropped | none required (port keeps jets, the cumulative `cycle` and both tests); following `cycle`'s new return shape is optional and would cost the port's Carnot test its indexing |
| thermodynamics/phase_change | C, F (same numbers) | 4 → 1 (3 allclose + 5 assert + 1 → 0) | the two Newton solves use hand-written derivatives instead of JAX: `volume_at` divides by the closed-form slope, `coexistence` solves the new `mismatch_jacobian` (a two-dyad map `State <- State`, by Gibbs-Duhem); same numbers; scenario constants moved to module level, unchanged; three math tests dropped, no checks left | none (port keeps `jet::jacobian` and the three tests) |
| thermodynamics/property_charts | C, F (same numbers) | 3 → 1 (10 allclose/assert + 1 → 8 + 1) | the relative humidity's derivative is the hand-written covector `relative_humidity_slope` (was JAX `derivative`, a map); `constrained_direction(constraint)` is `constraint / (t ^ constraint).dual()` retyped to a state (was a stacked two-reading `solve`, and took the state); same numbers; tests merged into one on `conditioning(5)`: direction facts tightened 1e-10 → 1e-12, mass balance 1e-11 → 1e-12, the dry-cooling/dew-point test and the three range checks dropped, `supply < 0.7` instead of `0.5 < supply < 0.6` | test (optional: the port's assertions are a superset except the tolerances 1e-12; port keeps jets and the solve) |
| thermodynamics/rendering | N (math); drawing route changed | no tests of its own | drawing module; what carries math is unchanged in value: `gas_points`, the straight isochores and adiabats of `gas_lines`, `relaxing`, `thermal_colour`, the apparatus boxes; isobars and isotherms are no longer polylines traced by `contourpy` but `Levels` (grid + values + levels) contoured on the GPU; `tangent_lines` solves for the step instead of join-and-meet (same points); `ellipses` (a quadric carried by the placement's adjugate) left the module | none (the port has its own `level_lines` marching, `tangent_points`, `relaxing`, `thermal`; nothing numeric moved) |
| thermodynamics/ruppeiner | C, F (same numbers) | 3 → 1 (7 allclose/assert + 1 → 0; 3 asserts in `main()`) | metric entries and the curvature's three temperature derivatives written in closed form (were nested JAX derivatives of `helmholtz_energy`, which is removed); same numbers; all three math tests dropped, three checks in `scenarios.main()` | none (port keeps jets and its tests; optional rename `approach` → `cooling_path`) |
| thermodynamics/state_space | C, F (same numbers) | 3 → 1 (11 allclose + 1 assert → 0) | JAX autodiff of the energy replaced by closed-form covectors (`Vector+` elements paired by `&`, were maps `Scalar <- State`); heating direction by `constraint / (dT ^ constraint).dual()` instead of a stacked two-reading `solve`; same numbers by hand; both math tests dropped, only a run-and-draw smoke test left | none (port keeps jets, the solve and both dropped tests; optional rename `held` → `constraints`, `heated` → `heating_step`) |

## Per unit

## surfaces/arap  (C S; math N)
- Math, N: `core.deform` → `core.deformation_states` with the same statements in the same order; factored out
  `cotangent_weights(topology, rest_edges)`, `local_rotors(edge_means, edge_weights, rest_edges, edges)`,
  `global_vertices(..)` (defined, not called by `deformation_states`, which repeats its two lines). `~T10` →
  `edge_diffs.adjugate()`, `~A10` → `edge_means.adjugate()`, `~mesh.incidence[2, 1]` → `.adjugate()` (transposes of
  scalar incidence operators). The handle weights `as_scalar(handles * stiffness).field()` →
  `mv.scalar((handles * stiffness)[..., None]).field()`. `corner_cosines` is now arap's own copy (the pin imported
  spin_transformations'), with `antinorm()` for `norm()` on VGA3D points: the same number.
- Mesh: the pin's `spin_transformations.core.cube(divisions)` and `core.bar` became `scenarios.subdivided_cube` and
  `scenarios.square_bar`, the same generator line for line (same `np.unique` vertex order, same triangles), on
  `Simplicial(n, triangles)` for the examples' `Mesh`. One spelling differs: vertices are `mv.vector(unique).dual()
  .field()` (pin: `context.multivector.antivector(unique).field()`); equal if the antivector kernel is ordered as the
  duals of x, y, z (a library question I did not settle; the checks do not depend on it: the handles are picked by
  `mv.x & vertices`, nothing is asserted by vertex index, and the cube is symmetric).
- S: constants unchanged in value (now lower case: `n_divisions = 10`, `bar_length = 6.0`, `stiffness = 1e3`,
  `bend_angle = pi/2`, `end_margin = 1e-6`, `n_frames = 48`, `n_iterations = 6`). `bending()` (which ran everything
  and returned seven values) became `bending_setup(divisions, n_poses)` returning `(topology, rest_vertices, handles,
  poses)`; `far_end_pose` takes the length. The animation streams `deformation_states`; a new still
  `arap_comparison` (rigid against Laplacian) is drawn.
- C: `test_turning_the_bar_and_its_handles_turns_the_answer` (bar(4, 4.0), turn `exp(-0.3 xy) exp(0.2 yz)`, stiffness
  1e3, 4 iterations, atol 1e-9) is removed and has no counterpart. `test_bending_deformation_and_rendering` runs
  `bending_setup(divisions=2, n_poses=1)` (one pose = the full quarter turn in one step) with 2 iterations and asserts:
  rest poses give the rest vertices, `antinorm < 1e-9` (was in the pin's `main()`, atol 1e-9 on the kernel); energies
  non-increasing to `1e-9 * energies[0]` (as before, now over 2 iterations of the coarse bar); one frame; the still
  draws. Not in pytest any more, only in `main()` on the full scene: handles within 1e-3 of the target
  (`antinorm`), corner-cosine change less than half of Laplacian editing's.
- Port (`surfaces_arap.rs`): `turning_the_bar_and_its_handles_turns_the_answer` (1e-9), `the_bending_scene_passes_
  its_checks_and_draws` (energy 1e-9, handles 1e-3, cosines 0.5, rest 1e-9). Nothing to do.
- Features: `Simplicial(n_vertices, triangles)` in place of the examples' `Mesh`; `.adjugate()` as the transpose of a
  sparse operator; `antinorm`.

## surfaces/connections  (S C F)
- C, tests merged and shrunk. Head has one test, `test_connections_math_and_rendering`, `tolerance = 1e-9`, on toy sizes:
  - `scenarios.holonomy_scene(0, 4)` (level-0 sphere, 4 ring steps; pin test used `holonomy()` = level 3, 210 steps):
    `(carried & rings).antinorm() < 1e-9` (pin 1e-12), `|carried.norm() - 1| < 1e-9` (pin: only in `main()`, 1e-12).
    Dropped from pytest: `carried[-1].dot(starts) == cos(2 pi (1 - cos colat))`, atol 2e-3 (still in `main()` at 2e-3,
    written `-(carried[-1] | starts)`, on 210 steps).
  - `scenarios.torus_setup(6, 3)` (pin test: `torus_fields()` = 28x14, 36 heat steps, 4 modes): one heat step
    `core.heat_diffusion(laplacian, areas, source, step_time, 1)` tangent `< 1e-9` (pin 1e-12 over 36 steps);
    `core.low_modes(..., 2)`: `|E0 - E1| < 1e-9` absolute (pin: `energies[0::2] == energies[1::2]` rtol 1e-10 on 4 modes),
    modes tangent `< 1e-9` (pin 1e-11).
  - `scenarios.sphere_field_scenes(0)` (pin: `field_spheres()` level 3 and `field_tori()` 40x20, all scenes): only
    scene 1 (one face of index 2 at vertex 9): `|residuals[1]| < 1e-9`, `|energies[1]| < 1e-9` (pin 1e-12 for all
    sphere and torus designs). New in pytest: the first frame of `core.turned_fields(patches, field, 4)` is tangent,
    `< 1e-9`. Tori are no longer tested. Dropped from pytest: the unmet-index fact (face 0 with index 1 leaves
    `2 pi / F` on every face, rtol 1e-9); still in `main()` as `|unmet - 2 pi / F| < 1e-8` absolute.
  - `scenarios.sphere_stripe_scenes(0)` and `cross_stripe_scenes(0)` (pin: level 4): `|E[:,1] - E[:,0]| < 1e-5`
    absolute for pattern 1 only (pin rtol 1e-6, all patterns); new: `cross_lines` and `cross_stripes` of the first
    cross pattern tangent `< 1e-9`; `len(cross_angles) == 2`. Dropped from pytest: median stripe mismatch `< 0.25`
    and the cross alignment `|m| (1 - |m|) == 0` atol 1e-8 (both still in `main()`).
  - Dropped everywhere: pin `test_extra_turns_add_to_every_face_holonomy` (icosphere level 2, edge angles
    `rng(0).normal * 0.3`: face loop turn == curvature + circulation mod 2 pi, atol 1e-12). No counterpart in the
    head's test or `main()`.
- C, `main()` checks (not run by pytest), old → new: tangent 1e-12 → 1e-10 (carried, diffused, designed fields);
  unit length 1e-12 → 1e-10; modes tangent 1e-11 → 1e-10; mode energy pairs rtol 1e-10 → abs 1e-9; quarter-turned
  Dirichlet energy rtol 1e-10 → abs 1e-9; residuals 1e-12 → 1e-10; parallel energies 1e-12 → 1e-9; curvature sum
  `4 pi` rtol 1e-12 → abs 1e-10; unmet index rtol 1e-9 → abs 1e-8; stripe pairs rtol 1e-6 → `1e-5 * (|E0| + 1)`;
  median mismatch `< 0.25` → "more than half of the edges `< 0.25`" (the same fact); cross alignment 1e-8 → 1e-7;
  `(alignment[0, 0] < 0.5).any()` kept.
- F (same numbers in exact arithmetic), `core.connection_operators` (pin `connection`): pin
  `covariant.adjoint()(spdiag(weights) * covariant)`, a map `(Point- <- Point-)[V <- V]`; head
  `covariant.adjugate()((weights * Point.dual())(covariant))`, a map `(Plane+ <- Point-)[V <- V]`: each edge difference
  is paired with its dual plane and pulled back by the adjugate. The mass is `areas * Point.dual()` likewise, in
  `heat_diffusion` (`(mass + t L).solve(mass(field))`) and `low_modes` (`eigh(spdiag(areas * Point.dual()), n)`), and
  the normal penalty is `normal_stiffness * Point.dual()(normal_part)`. Every term carries the same left factor (the
  Euclidean dual, an isometry), so solves and generalized eigenvalues are the same; the eigenvectors' scale is
  unsure (the mass form changed kind) but every use normalizes them. Same in `cross_stripes`.
- F (same numbers), inner products: pin `a.dot(b)` on directions is head `-(a | b)` (`|` is the grade-0 part of the
  product of two VGA3D bivectors, minus the Euclidean dot); `stripe_family` advance, `cross_stripes` alignment
  (`match` → `alignment`), mirror term `along * along.dot(moved)` → `head_axis * -(head_axis | transport_map)`.
  `cotangent_weights`: pin `-(after.dual_inverse() & before) / after.commutator(before).norm()`, head
  `(tail_edges | head_edges) / (tail_edges & head_edges).norm()`: both minus the dot of the two edge directions over
  the parallelogram's size (the pin's sign taken from its docstring, not evaluated). `vertex_areas`:
  `commutator(...).norm() / 2` → `(e0 & e1).norm() / 2`, the same size.
- F, unsure of a sign, `core.spanning_tree_field` (pin `carried_out`): the seed at vertex 0 was
  `((first * normals) ^ (first_edge * edges).dual_inverse()).normalized()`, is
  `(-(first_edge * edges).commutator((root * patches).dual())).normalized()`. Both are the unit direction across
  edge 0 in the tangent plane at vertex 0 (n x e); whether the explicit minus keeps the pin's sign I could not
  settle without evaluating. A flipped seed flips the whole cross field (a half turn, a symmetry of a cross), so no
  check sees it.
- F, unsure of a sign, `scenarios.stripe_phase_mismatch` (pin `stripe_mismatch`): the phase was
  `arctan2((lines.commutator(stripes) | normals.dual()), stripes.dot(lines))`, is
  `(stripes * lines.reverse()).normalized().log().scalar_product(patches.dual())` (the full angle between the two
  directions, the product of two unit bivectors being `cos + plane sin`); the wrap `|angle(exp(i x))|` is
  `((mv.xy * steps).exp().log() | mv.xy).abs()`. Returns a `Scalar` field, not an array. Same magnitude; the sign of
  the phase against the pin's is unsure, and only `main()` uses it.
- N: `heat_transport` → `heat_diffusion` yields the field only (the unit field is taken in `main()`);
  `transported` → `parallel_transport`; `loop_turn` → `loop_holonomy`; `vertex_normals` → `vertex_patches`
  (kind `Patch- = Plane.derive.flipped_orientation`); `design` → `scenarios.field_design` + `core.parallel_field`;
  `along` → `core.stripe_family`; `turning`/`sliding` → `core.turned_fields(patches, fields, n_frames)` (a generator,
  same angles `linspace(0, 2 pi, n, endpoint=False)`); scenes take their sizes as arguments
  (`holonomy_scene(levels, n_steps)`, `torus_setup(n_major, n_minor)`, `sphere_field_scenes(levels)`,
  `torus_field_scenes(n_major, n_minor)`, `sphere_stripe_scenes(levels)`, `torus_stripe_scenes`, `cross_stripe_scenes(levels)`);
  all constants keep their values (lower-case names now).
- Mesh: (a) Sphere: `Mesh.icosphere(levels)` → `shapes.sphere(levels)`: same subdivision (same `split_faces`, midpoints
  pushed onto the sphere at every level) on another icosahedron (`polytope((3, 5))`, a Coxeter orbit with faces from a
  convex hull): a quarter turn about z, another vertex and face order. By the numpy emulation (assuming `mirror >> point`
  is the geometric reflection) the head's vertices 9 and 10 are `(0, -0.851, -0.526)` and `(0.526, 0, -0.851)`:
  neighbours, not antipodes (dot +0.447; -0.447 under the other sign convention; -1 at the pin, whose comment
  "vertices 9 and 10 are opposite each other" the head dropped). So scene 0 of `sphere_corners = [[9, 10], [9],
  [9, 4, 8, 3]]` is no longer the two-pole field, and scene 2's four vertices are another configuration (pin: 4, 8, 3
  all neighbours of 9). Torus: `Mesh.torus` → `shapes.torus` = `Simplicial.torus((n_major, n_minor))` (a product of two
  loops): same vertices and numbering `u * n_minor + v`, same two triangles per cell `[00, 10, 11]`, `[00, 11, 01]`
  except in the seam column `u = n_major - 1`, where the cells are cut along the other diagonal (`[10, 11, 01]`,
  `[00, 10, 01]`; read from `Simplicial.product`, the wrapped base edge being stored sorted, and confirmed by a numpy emulation,
  `tools/torus.py`: 1560 of the 1600 oriented faces of the 40x20 torus are the pin's, the 40 cells of the seam column differ). Faces are interleaved
  per cell (`2 q` = `[00, 11, 01]`, `2 q + 1` = `[00, 10, 11]`), and the head's singular faces
  `2 * (u * n_minor + v) + 1` are the pin's faces `u * n_minor + v`: the same triangles (none in the seam column).
  (b) Vertex numbering enters through `sphere_corners` (above), the generators `arange(n_minor)`,
  `arange(n_major) * n_minor` (unchanged meaning), the spanning tree's root vertex 0 and seed edge 0 (edge 0 is at
  vertex 0 in both), and face 0 of the unmet-index check (any face would do). No asserted number depends on the
  placement: every fact holds for any indices that add up to the Euler characteristic. The pin's seeded random
  field over edges went with its test.
- Port: `examples/numga/src/bin/surfaces_connections/{tests.rs,scenes.rs,connections.rs}`
  and `examples/numga/src/shared/simplicial.rs` (`icosphere` l.190, `torus` l.160:
  the pin's table and face order). `tests.rs` has all four pin tests (`extra_turns_add_to_every_face_holonomy` with the
  port's own `rng(0)`, 1e-12; solid angle 2e-3; unmet index rtol 1e-9; stripe median 0.25; cross alignment 1e-8) and the
  pin's `main()` checks at the pin's tolerances (`check_holonomy`, `check_torus`, `check_designs`, `check_stripes`,
  `check_crosses`), on the full sizes. Missing against the head's test: tangency of a turned field (the port asserts
  its unit length, l.148), tangency of the cross lines and of the cross stripe fields. `carried_out` seeds with
  `(normals.site(0) ^ edge).normalized()` (connections.rs l.329), the pin's form. `SPHERE_CORNERS` and
  `torus_singulars` (`u * minor + v`) are the pin's and stay right for the port's meshes.
- Features: unified `Simplicial` + stock shapes (`shapes.sphere`, `shapes.torus`); `adjugate` on sparse maps (incidence
  transposes and the covariant derivative's pull-back); a field of maps `weights * Point.dual()` applied to a sparse map
  and used as mass (`(Plane+ <- Point-)`), no `spdiag(weights)`; `antinorm` on the scalar/antiscalar pairings
  `(field & patches)` (in VGA3D the absolute value of the pairing: same number as the pin's `to_array()` compared to 0);
  `|` for the metric pairing of directions; `Plane.derive.flipped_orientation` for the patch kind; `topology.reading(i, k)`.

## surfaces/developability  (C S; math N)
- Math, N: `spread` → `normal_spread`, `gradient` → `energy_gradient`, `stiffness` → `vertex_stiffness`, `flow` →
  `developability_flow(topology, vertices, step_scale, n_states, n_stride)`; new `corner_angles(topology, edges)` holds
  the arccos the pin repeated in the flow and the tests. Statement by statement the same expressions (`~X` →
  `X.adjugate()`; `normals & pulled` is written `weighted_directions & normals`: a vector met with an antivector,
  the same scalar in either order). Still `norm()` here, not `antinorm`. The flow now runs `n_stride` steps per
  yielded state inside `jax.jit(jax.lax.scan(..))` on a `JaxContext` copy of the vertices and yields the vertices at
  the stride's start with that step's smallest eigenvalues (as `.field()`): the same pairs the pin took with
  `islice(flow, 0, N + 1, STRIDE)`.
- Mesh: the bunny, `shapes.surface(bunny_path, 2.0)` for `Mesh.read(BUNNY, 2.0)`: the same parsing, centring on the
  bounding box, scaling of the longest side and outward coherent winding (`closed`), vertices in file order; placed by
  `mv.vector(coordinates).dual()` (pin `mv.antivector(coordinates)`), then `upright_turn = exp(-pi/4 yz)` as before.
  The test cylinder: pin built its faces by hand (`[here, along, along + sectors]`, `[here, along + sectors, here +
  sectors]`); head `Simplicial.chains([6]).product(Simplicial.loops([24]))`, whose diagonals and face order may
  differ; the cylinder's facts (every vertex star's normals in one plane) hold for either diagonal. The dropped
  finite-difference test picked vertices by a seeded `rng.integers` (numbering-dependent); nothing left at the head
  depends on numbering.
- S: constants unchanged (`step_scale = 0.3`, 600 steps, stride 5, 121 states, 40 ms, box 2.0). `flowed()` →
  `bunny_flow(n_kept, n_step_stride)` returning the topology and a stream; `bunny()` → `bunny_surface()`.
- C:
  - `test_cylinder_has_zero_developability_energy_and_gradient` (cylinder 6 × 24): smallest eigenvalues
    `abs < 1e-10` (pin `atol=1e-13`); NEW: `energy_gradient(..).norm() < 1e-10` at every vertex.
  - `test_the_gradient_is_the_energys_derivative` (bunny, 6 seeded vertex/axis nudges of 1e-6, rtol 1e-6 atol 1e-8):
    removed, no counterpart.
  - `test_bunny_flows_one_step_and_renders`: `bunny_flow(n_kept=2, n_step_stride=1)`, second energy < first; one
    figure, one frame. The pin's `test_the_bunny_flow_takes_away_nearly_all_its_energy` took states at steps 0, 25,
    .., 100, required a strict decrease and `energies[-1] < 0.2 * energies[0]`.
  - `main()` as at the pin: energies strictly decreasing over the 121 kept states, last below 0.1 of the first.
- Port (`surfaces_developability.rs`): `a_cylinder_is_developable` (1e-13), `the_gradient_is_the_energys_derivative`
  (1e-6 / 1e-8), `the_bunny_flow_takes_away_nearly_all_its_energy` (0.2), `the_scene_passes_numgas_checks` (0.1). To
  add if wanted: the cylinder's gradient vanishes to 1e-10.
- Features: `Simplicial.chains(..).product(Simplicial.loops(..))` (a product complex as the cylinder);
  `shapes.surface`; `materialize` between contexts and `jax.lax.scan` over extensors.

## surfaces/dirac_kahler  (S C F)
- S (tests only; `main()` constants unchanged: disk 9 divisions, annulus 15 rings, `dt = 0.00533`, 300 steps, stride 5,
  circulation 0.65, pulse width 0.15):
  - `test_interior_decoupling_and_hodge_helmholtz_decomposition_of_a_velocity_on_annulus`: `annulus(0.32, 1.0, 7)` →
    `perforated_annulus(0.32, 1.0, 6)`.
  - `test_skew_adjoint_dirac_kahler_wave_operators_and_boundary_mode_conversion`: annulus 6 → 5 rings;
    `propagate(operators, even, field, 0.01, 45)` (46 states) → `wave_states(even_gradient, even_divergence, even, field,
    0.01, 20, 20)` (20 steps, the states at steps 0 and 20 only). Pulse: centre `(-0.58, 0.18)`, width 0.16, unchanged.
  - `test_mixed_grade_...on_disk`: `scenarios.disk(1.0, 5)` → `shapes.hexagonal_disk(1.0, 5)` (the same disk, see Mesh).
- C, tolerances old → new (head writes vector checks as `scalar_norm_squared() < tol**2`):
  - disk: grade 0/1/2 of `dirac(vertex_multivector)` against div / grad + rot / curl, and grade 1 against
    `even_gradient(scalar + stream)`: 1e-14 → 1e-12 (`abs < 1e-12`, `scalar_norm_squared < 1e-24`); Whitney grade 0 and
    grade 1 selections 1e-15 → 1e-12; Whitney grade 2 against the Dirac curl 1e-13 → 1e-12.
  - annulus: interior stream divergence, potential circulation, harmonic stream Laplacian 1e-13 → 1e-12 (read by
    `topology.reading(interior, 0) * ...`); potential and stream recovery 1e-12 → 1e-11; harmonic flow 1e-12 → 1e-11
    (`< 1e-22` squared); sum of the three parts against the flow 1e-14 → 1e-12; the three energy orthogonalities
    1e-12 → 1e-11.
  - waves: power balance `|power_even + power_field|` 1e-14 → 1e-12; initial vortical energy 1e-16 → 1e-12; final
    vortical energy `> 1e-3` (after 45 steps, 6 rings) → `> 1e-4` (after 20 steps, 5 rings); total energy
    `rtol 1e-4` kept, now over 2 states instead of 46.
  - the `even_divergence.gatype` assert moved from the disk test to the wave test; `whitney2`'s kind is compared by
    `.batch().gatype.derive.structural` (it is a field of maps now, not a sparse map).
  - new drawing asserts in each test (`render.grades_figure` and `hodge_figure` have 4 axes; one frame of
    `waves_animation` has the panel shape and dtype uint8).
  - `main()` checks: same tolerances as the head tests (1e-14/1e-13 → 1e-12, 1e-12 → 1e-11); the energy check runs over
    the recorded frames (every 5th of 300 steps) instead of a second full propagation; new in `main()`:
    `final_vortical_energy > 1e-4`.
- F (the same operator; a library convention moved), `core.wave_divergence`: pin
  `even_divergence = inverse_vertex_mass(even_gradient.adjugate()(isotropic_medium))`, head
  `even_divergence = -inverse_vertex_mass(even_gradient.adjugate()(isotropic_medium))`. numga's `adjugate` of a map changed
  its defining pairing between the revisions (numga/extensions/systems.py): pin `A.adjugate()(c) & x == c & A(x)`
  (complement on the left), head "extrinsic factor on the left of each pairing" (`x & A.adjugate()(c) == A(x) & c`
  between extrinsic spaces). For `even_gradient : Plane+ <- Even+` in VGA2D the two differ by the swap sign of a
  vector with an antivector, -1; so the head's minus restores the pin's operator, and the power-balance test is
  unchanged. Consequences of the same change, invisible in results: `even_laplacian = even_gradient.adjugate()(even_velocity)`
  and the `readings` of `hodge_decomposition` both change sign (the solve's answer is the same; the head's Laplacian is
  the positive one), and `gradient.adjugate()(...)` in the annulus test changes sign (checked against zero).
  `stream_laplacian` (`Point- <- Scalar+`) does not change.
- N: `Operators.__init__` split into `simplex_geometry`, `whitney_maps` (returns `exterior_curl` = pin `d1`),
  `dirac_derivatives`, `medium_operators`, `wave_divergence` (returns `dual_areas` = pin `vertex_areas`);
  `corner_gradients` → `gradients`; `propagate` → `wave_states(..., dt, n_steps, stride)` (the same RK4 step, yields the
  start and every `stride`-th state); `whitney2` and `isotropic_resistance` are fields of maps without `spdiag`;
  `stream = -(mv.xy.dual() & even_potential.select[2])` has its operands swapped (a scalar with an antiscalar: no
  swap sign); the wave energy `dual_areas * even_state.scalar_norm_squared()` is the pin test's `e_phi + e_psi`.
- Mesh: (a) Disk: the pin's own `scenarios.disk` became the stock `shapes.hexagonal_disk`: the same hexagonal rings
  mapped onto circles (`spacing * layers * positions / positions.antinorm()`, pin `.normalized()`; the same in a
  Euclidean plane), centre first, Delaunay. The pin passed scipy's simplices on as they came; the head's
  `shapes.delaunay` turns every triangle to positive area (`outward`). Annulus: the same code (`perforated_annulus`), via
  `shapes.delaunay` and `raw_topology.subset(keep, -1)`; same vertices and order; triangles possibly re-wound, and a
  cocircular tie could in principle be cut the other way (unsure; no check depends on it). Test sizes coarser, above.
  (b) No check depends on vertex numbers beyond `inner_ring` and `interior`, which are computed from the rings; the
  test fields are polynomials of position.
- Port: `examples/numga/src/bin/surfaces_dirac_kahler/{tests.rs,dirac.rs,scenes.rs}`.
  `tests.rs` has the three pin tests at the pin's sizes and tolerances (`disk(1.0, 5)`, `annulus(0.32, 1.0, 7)` and
  `(…, 6)`, 45 steps, 1e-14/1e-13/1e-12/1e-15/1e-16, `> 1e-3`, l.60-66, 86-87, 110-146, 209-227) and the `main()` checks
  (`the_scenes_pass_numgas_checks`, 1e-12, 1e-4). `dirac.rs` l.120-123 builds `even_divergence` as
  `inverse_vertex_mass.compose(&even_gradient.adjugate().compose(&isotropic_medium))` with the pin's comment, so it
  relies on gax's adjugate having the pin's reading. Nothing to add or drop; `main()`'s new `final_vortical_energy > 1e-4`
  is weaker than the port's test.
- Features: the new `adjugate` reading (extrinsic-first, sign differs from the pin's on odd grades in even
  dimensions); `Simplicial` with `shapes.hexagonal_disk`, `shapes.delaunay`, `subset`, `topology.reading(i, 0)`
  with `.adjugate()` for scatter; fields of maps (`mv.xy / (mv.xy & patches) * Scalar`, `Plane.dual().inverse() / areas`,
  `(Plane ^ patches)`) applied to sparse maps without `spdiag`; `antinorm` in the stock disk.

## surfaces/dirac_waves  (C S; math N)
- Math, N: `dirac = (spdiag(sides / (2 areas)) * incidence[2, 0]).sum(axis=0)` (pin: `inverse_face_areas * (spdiag(
  edges) * incidence).sum(axis=0) * 0.5`): the same operator. The leapfrog in `pulse_states` is the pin's `spread`
  (faces first by `dirac * vertices * dt`, then vertices by `-inverse_vertex_areas * (~dirac * (face_areas * faces)) *
  dt`), now for `n_steps` and taking the operators from `dirac_system`. `standing_modes` is the pin's `modes` without
  the phases; `mode_states` multiplies by `cos(phase)`, `sin(phase)` per frame. `~dirac` is still written `~` at the
  head (a multivector-valued operator; only the scalar ones became `.adjugate()`): `corner_mean.adjugate() * areas`.
- Mesh: `core.Mesh.icosphere(3)` → `shapes.sphere(3)` then `mv.vector(coordinates).dual().field()`. Same construction
  idea (icosahedron, `levels` midpoint splits, new vertices pushed to the unit sphere) but the base icosahedron is
  `shapes.polytope((3, 5))` through a convex hull, not the pin's golden-ratio table: other vertex and face numbering,
  and (finding of another reader, not re-derived here) turned a quarter about z. The checks do not depend on
  numbering. The pulse scene is symmetric about z (bump at +z, cap at z < -0.9), so its numbers are the pin's to
  round-off if the turn is about z; the spectrum is invariant under any rigid turn. The standing-wave probe sits at
  +x with bivector `yz + zx + xy`: a quarter turn about z is not a symmetry of this icosahedron, so the drawn modes
  (not any check) are those of the pin's mesh probed from another side.
- S: constants unchanged (`n_subdivisions = 3`, `dt = 0.04`, `bump_width = 0.25`, 84 steps, 5 levels, 4 constant
  modes, 25 phases). `pulse()` / `modes()` became `sphere_bump_setup(subdivisions)` and `sphere_standing_setup(
  topology, vertices, dirac, face_areas, vertex_areas, levels)`; both scenes share one mesh and one operator. A still
  `dirac_waves_bump` is new.
- C: head `test_the_scenes_run_and_draw` on `sphere_bump_setup(0)` (12 vertices): `|sum(vertex areas) - sum(face
  areas)| < 1e-12` (new fact); one pulse step drawn; `sphere_standing_setup(.., 1)`: `squared[:4].abs() < 1e-9`; one
  mode frame. Pin tests ran the whole scenes at level 3: energy constant rtol 1e-12 over 84 states, more than half
  the density in the south cap at step round(pi / 0.04), constant modes atol 1e-9, frequencies = repeat(levels,
  8 levels) rtol 0.03. Those are now in `main()` only (same tolerances), plus NEW in `main()`: for a recorded face
  mode `f` and the probe, `sum(face_areas * <f~, dirac * probe>)` equals `sum(<(~dirac * (face_areas * f))~, probe>)`
  to `1e-12` relative.
- Port (`surfaces_dirac_waves.rs`): `the_pulse_keeps_its_energy_and_gathers_at_the_south_pole` (1e-12, 0.5),
  `the_standing_waves_have_whole_frequencies` (1e-9, 0.03) on `surfaces_sphere::icosphere(SUBDIVISIONS)`. Nothing to
  drop; the two new facts are optional adds. The port's icosphere is the pin's; no reason to change it.
- Features: `shapes.sphere`; `Simplicial`; `spdiag(..).diagonal()`; `.adjugate()` on a scalar operator.

## surfaces/frame_fields  (S C)
- C, dropped from pytest: `test_darboux_whitney_grade_decomposition_and_maurer_cartan` (`single_triangle(8, 8)`). Its facts:
  the six kind asserts; grade 2 and grade 0 of the Darboux derivative equal `whitney_rates` and `chord_stretch` (1e-14,
  as maps); unit rotors (1e-14); at the three corners the chord equals the corner rotor and is unit, and the two
  identities hold (1e-14); in the interior `|chord|^2 < 1 - 1e-3`; `whitney_forms` equal the radial contraction
  `((x - corner) | patch.inverse()) / 2 * orientation` (1e-14); the Maurer–Cartan form against a finite difference
  (step `1e-7 * (0.6 side0 - 0.35 side1)`, 1e-12); constant corner rotors give unit chords, zero rates, zero stretch
  (1e-14). At the head only `main()` keeps: the two grade identities, now applied to ONE direction
  `probe_step = corners[1] - corners[0]` (`scalar_norm_squared < 1e-24`, `abs < 1e-12`; the pin's `main()` compared the
  whole maps at 1e-14), unit rotors (1e-14 → 1e-12), the radial Whitney identity (1e-14 → 1e-12, with
  `triangle.orientation[1]` for `face_edge_orientation`). Corners, interior bound, Maurer–Cartan and constant-rotor
  facts have no counterpart at the head.
- C, dropped from pytest: `test_skyrmion_topological_charge_and_cotangent_trace` (`triangular_disk(1.0, 6)`, twist pi).
  Its facts: four kind asserts; `s^2 + |B|^2 == 1` (1e-14); scalar part 1 at the centre vertex 0 (1e-14) and 0 on the rim
  (1e-13); director `z = +1` at the centre, `-1` on the rim; cotangent energy density equals the orthonormal trace of the
  face rates (1e-13); the charge is closer to 1 on 6 divisions than on 4, and within rtol 1.5e-2; a `2 pi` twist gives
  scalar `-1` and director `+1` on the rim (1e-13). At the head only `main()` keeps the charge (`|Q - 1| < 1.5e-2`, on 12
  divisions, as before) and the unit decomposition (1e-14 → 1e-12).
- S + C, `test_harmonic_rotor_frames_and_projected_relaxation`: `saddle_surface(1.0, 5, 0.28)` → `(1.0, 4, 0.28)`;
  Whitney stiffness against the cotangent Laplacian 1e-14 → 1e-12 (`scalar_norm_squared < 1e-24`), the stiffness now
  written `gradient.adjugate()((areas * Plane.dual())(gradient))` and the scalar Laplacian
  `d0.adjugate() * (spdiag(edge_weights * Scalar.dual()) * d0)` (both land in the antiscalar; pin: `gradient.adjoint()`
  and `~d0`; the same numbers up to the dual of a scalar, and both sides carry it); interior Laplace residual of the
  harmonic chords 1e-11 → 1e-10 (`< 1e-20` squared); boundary frames 1e-13 → 1e-12; unit 1e-14 → 1e-12; relaxation
  `relax_rotor_frames(mesh, vertices, initial, boundary, 0.18, 12)` → `rotor_relaxation(topology, vertices, initial, 0.18, 6)`
  (13 → 7 states), energies strictly decreasing (kept; the test computes them as
  `(edge_weights * rotor_d0(rotors).scalar_norm_squared()).sites.sum() / 2`, the pin generator yielded them), unit
  1e-14 → 1e-12, boundary held 1e-14 → 1e-12. `harmonic_chords.batch().shape == (n_cases, V)` kept (`n_cases = 3` is a
  new name).
- C, new drawing test `test_the_scenes_run_and_draw` (`single_triangle(3, 1)`, `shapes.triangular_disk(1.0, 2)`,
  `saddle_surface(1.0, 2, 0.28)`, one relaxation step): figures close, `len(frames) >= 1`.
- N: `core.py` is the same code on `Simplicial` (`triangle_darboux`, `skyrmion_winding`, `rotor_laplacian_operators`,
  `harmonic_rotor_frames`; `hats` → `corner_weights`, `corner_gradients` → `gradients`, `~incidence` → `.adjugate()`,
  `mesh.interior(0)` → `topology.interior[0]`, `mesh.exterior(0)` → `topology.exterior[0]`). `rotor_relaxation` lost the
  unused `boundary` argument and yields `Rotor+[V]` only; the same projected step. `main()` constants unchanged
  (6 triangle subdivisions, 4 fine levels, 12 skyrmion divisions, 6 saddle divisions, height 0.28, tilt rates
  `[0.35, 0.85, -0.75]`, twist rates `[0, 1.15, -1.15]`, step 0.08, 45 steps); the animation lost
  `forward_then_back=True` (drawing).
- Mesh: (a) `Mesh.triangular_disk(radius, divisions)` → `shapes.triangular_disk`: the same construction (hexagonal rings
  on circles, Delaunay, 20 spring-relaxation steps at rate 0.1 with the rim slid back onto the circle and a new
  Delaunay each step; `antinorm` for `squared().norm().square_root()`, the rim as `topology.exterior[0]` instead of the
  lattice's outer layer: the same vertices). Triangles are wound to positive area by `shapes.delaunay`; the pin took
  scipy's order. `single_triangle` builds the same corners from coordinates and splits with `shapes.midpoint_split`.
  Test sizes: saddle 5 → 4 divisions. (b) No check at the head depends on vertex numbers (the pin's "vertex 0 is the
  centre" went with the skyrmion test; the port still uses it and its disk still has the centre first).
- Port: `examples/numga/src/bin/surfaces_frame_fields/{tests.rs,frames.rs}`. `tests.rs`
  has the three pin math tests in full (`darboux_whitney_grade_decomposition_and_maurer_cartan` l.14-55 with corners,
  interior bound, Maurer–Cartan 1e-12, constant rotors; `skyrmion_topological_charge_and_cotangent_trace` l.64-121;
  `harmonic_rotor_frames_and_projected_relaxation` l.125 on `saddle_surface(1.0, 5, 0.28)`, 12 steps, 1e-14/1e-13/1e-11)
  and the `main()` checks (l.188-207). Nothing to add; nothing must be dropped.
- Features: `Simplicial` + stock shapes (`shapes.triangular_disk`, `shapes.midpoint_split`); `adjugate` for incidence
  transposes and (in the test) for the gradient's pull-back with the field of maps `areas * Plane.dual()`;
  `ga.gatype.antibivector()` names the patch kind; `Vector.derive.within(Algebra("x+y+"))` places planar coordinates
  in VGA3D (a part of the algebra narrowing a type).

## surfaces/k_surfaces  (S in the tests; math N)
- Math, N: bodies of `quad_normal`, `surface_points`, `normal_net`, `backlund_normals` are the pin's `complete`,
  `positions`, `normal_net`, `partner` token for token. `core.saddle_patch` / `core.saddle_states` are the pin's
  `scenarios.saddle` / `deforming_saddle`. `scenarios.backlund_family` (a generator over several starting normals,
  unused by the pin's `main`) is gone; `scenarios.backlund_pair()` holds what `main()` did inline for the one seed.
- Scenario constants unchanged: `n_half = 12`, `extent = 0.8`, 84 frames, neutral angle pi/2, bend amplitude pi/6,
  `seed_azimuth = 1.6`, `seed_turn = 0.65`, 180 orbit frames, elevation 26, azimuth -70 ± 50, `radius = xyz.dual()`.
- Tests (the S): `test_saddle_deformation_preserves_edge_lengths_and_planar_stars` parametrized `n_half` in `[3, 6]`
  (pin `[7, 12]`), extent 0.75, the same three corner angles, the same seven facts at 1e-10, and the last
  `diagonal_lengths.max() - diagonal_lengths.min() > 0.2` (pin `np.ptp(..) > 0.5`). Backlund/Bianchi and the mirror
  test at `n_half = 5` (pin 12), same angles, seeds and facts (the second seed plane is written `xy - zx`, the
  pin's `xy + xz`: the same bivector). Tolerance 1e-10 throughout; where the pin compared kernels to 0, the head
  compares `antinorm()` (points) or `norm()` (normals) to the tolerance. New drawing test
  `test_saddle_and_backlund_renderers_produce_figures_and_frames`. `main()`'s four checks unchanged (1e-10).
- Mesh: none; the nets are arrays `[n_u, n_v]`, no numbering dependence.
- Port (`surfaces_k_surfaces.rs`): `for half in [7, 12]`, `spread > 0.5`, the Backlund and mirror tests, and
  `the_scenarios_bend_rigidly_and_the_partner_is_tangent` (1e-10). Nothing to do.
- Features: `antinorm`.

## surfaces/koebe  (C; math N)
- Math, N: `koebe_circles` is the pin's `koebe` (`~SparseExtensor.selection(ctx, idx, n)` → `Sparse.selection(idx, n)
  .adjugate()`; `jacobian.adjoint()(jacobian(jacobian.adjoint()).solve(residual))` unchanged). `cap_circles` holds
  the start the pin computed in `scenarios.centred`. `boost_rotors` / `boost_states` hold the pin's `boosted()`
  formula (`tilted_plane = exp(tilt/2 zx) >> xw`, `exp(rapidity sin^2(angle)/2 * plane)`).
- Mesh: unchanged. Same Fibonacci spiral, same seeded nudges (`default_rng(0)`, jitter 0.03) and radii
  (`default_rng(57)`, spread 0.06), now computed in VGA3D through `shapes.planes(3)` and read to coordinates, then
  `shapes.convex_boundary(coords * radii)` = `closed(ConvexHull(..).simplices, ..)`, which is the pin's
  `Mesh.closed(ConvexHull(..).simplices, ..)`. Vertex numbering = point index, as before. The directions enter the
  `x+y+z+w-` algebra as `(x a + y b + z c).dual()`.
- C: head `test_koebe_circles_solve_boost_and_render`: on `next(core.boost_states(circles, 0.6, 0.4, 2))`:
  `|circle^2 - 1| < 1e-10`, `|(tail | head) + 1| < 1e-10`; figure and one frame. With `n_frames = 2` the turn angles
  are 0 and pi and the rapidity factor `sin^2` is 0 at both, so the tested frame is the unboosted, centred solution:
  the boost invariance is no longer exercised by pytest. Dropped from pytest: `centre_distances == 1` for the primal
  and for the dual polyhedron over all 96 boosts (1e-10), and `test_the_centred_circles_balance_and_the_figure_draws`
  (balance < 1e-4). `main()` holds all of them on the 96 frames (1e-10; face circles orthogonal to their corners,
  now as a squared ratio `< 1e-20`; the dual's edges through `topology.dual.incidence[1, 0]` where the pin built
  `Mesh(len(faces), edge_faces)`; balance 1e-4).
- Port (`surfaces_koebe.rs`): `circles_touch_along_every_edge_and_both_polyhedra_touch_the_sphere_under_every_boost`
  (1e-10, incl. the face-circle orthogonality), `the_centred_circles_balance_and_the_figure_draws` (1e-4) and its own
  `every_point_is_a_vertex_of_the_triangulation`. Nothing to do.
- Features: `Sparse.selection`, `topology.dual` (the dual complex's incidence), `Plane.derive.flipped_orientation`
  as the declared kind of the face circles (`Patch`), `shapes.convex_boundary`.

## surfaces/minimal_surfaces  (C F)
- C, dropped from pytest (no counterpart in the head's test):
  - `test_turned_sides_area_gradient_and_plateau_relaxation` (`four_arch_dome(1.0, 6, 0.35, 0.55)`):
    `turned_sides == 2 * areas * corner_gradients.dual()` (1e-13); vertex sum of turned sides / 2 equals the dual of the
    area gradient (1e-13) and `laplacian * vertices` (1e-12); central finite difference of the total area at the first
    interior vertex along `1e-7 * (0.4 x - 0.7 z)` equals `area_gradient & step` (1e-12); `relax_plateau(…, 0.25, 16)`:
    areas strictly decreasing, wire held (1e-14), final mean-square curvature `< 1e-2 *` initial.
  - `test_conjugate_minimal_surface_interior_cancellation_and_enneper` (`enneper_disk(0.8, 10)`): interior flux 0 (1e-14);
    centred conjugate equals the centred exact one (atol 2e-2); the conjugate of the exact conjugate is minus Enneper
    (2e-2), its interior flux 0 (1e-14).
  - `test_bonnet_isometric_family_catenoid_to_helicoid` (`slit_catenoid(1.15, 0.85 pi, 22, 44)`): interior flux 0 (1e-14);
    helicoid against the exact one (2e-2); interior vertex normals along Bonnet's family with the EXACT helicoid at 5
    angles in `[0, pi/2]` equal those at angle 0 (atol 5e-4).
- C, the head's only math asserts in pytest, in `test_the_scenes_run_and_draw` (pin `test_render_smoke`, same sizes
  `four_arch_dome(1.0, 4, 0.35, 0.55)`, `enneper_disk(0.8, 4)`, `slit_catenoid(1.0, 0.7 pi, 8, 12)`):
  `plateau_states(topology, initial, 0.3, 1)`: `states[1][1] < states[0][1]` (one step lowers the area; the pin's smoke
  ran 2 steps and asserted frame counts only); interior flux of the film's conjugate `.norm() < 1e-10`.
- C, `main()` checks (not run by pytest), old → new: dropped: the three identities above (1e-13, 1e-13, 1e-12 on the
  10-division dome). Kept: areas strictly decreasing. New: `final_curvature.norm() < 0.1 * initial_curvature.norm().batch().max()`
  at every vertex (40 steps of 0.14). Interior flux of the three conjugates: atol 1e-14 on coefficients → `.norm() < 1e-10`.
  Enneper and helicoid against the exact conjugates: per-coefficient atol 2e-2 → norm of the difference `< 2e-2`
  (slightly stricter); centring by `x - x.sites.mean()`. New: Bonnet's family between the catenoid and the RECOVERED
  helicoid (`bonnet_states[0]`, `[-1]`, 36 angles): edge lengths `|helicoid - catenoid| / catenoid < 1e-2` on every edge,
  and vertex normals `(helicoid_normals - catenoid_normals).norm() < 5e-2` at every vertex (rim included). The pin's
  normal check (exact helicoid, interior only, 5e-4) is gone.
- F (the same matrix, to rounding), `plateau_states` and `conjugate_minimal_surface`: the triangle's local Laplacian was
  `(corner_gradients[:, None] | corner_gradients[None, :]) * areas`, is `(gradients[:, None] & turned_sides[None, :]) / 2`
  with `turned_sides = sides.commutator(normals.dual())`. Since `turned_sides == 2 * areas * gradients.dual()` (the
  identity the pin tested at 1e-13) and `g & h.dual() == g . h` (the pin's own checks fix the sign: `area_gradient & step`
  is the directional derivative and `area_gradient.dual()` equals the cotangent Laplacian's pull), entry `ij` is
  `areas * g_i . g_j` in both. Not evaluated; the entries can differ in the last digits (~1e-13 relative).
  `conjugate_minimal_surface` therefore computes normals and turned sides it did not need before.
- N: `relax_plateau` → `plateau_states` (same damped harmonic step, same yield `(vertices, total area, curvature)`);
  `~X` → `X.adjugate()`; `mesh.interior(0)`/`exterior(0)` → `topology.reading(topology.interior[0], 0)` etc.;
  `Patch = ga.gatype.antibivector()` named; all `main()` constants unchanged (disk 10 divisions, arch 0.35, dome 0.55,
  step 0.14, 40 steps; Enneper 0.8, 10; catenoid 1.15, 0.85 pi, 22 x 44; 36 Bonnet frames). `main()` now collects the
  Bonnet states in a list.
- Mesh: (a) `Mesh.triangular_disk` → `shapes.triangular_disk` (the same construction, see frame_fields; triangles wound
  positive by `shapes.delaunay`); the flat vertices are `mv(Upright, coordinates).dual()` with `Upright` the vector kind
  within the `x+y+` part. `slit_catenoid` builds the same grid and the same two triangles per cell on `Simplicial`.
  Sizes unchanged in `main()`; the only test left runs the smoke sizes. (b) Nothing at the head depends on vertex
  numbers (the pin's finite difference at "the first interior vertex" went with its test).
- Port: `examples/numga/src/bin/surfaces_minimal_surfaces/{tests.rs,minimal.rs}`.
  `tests.rs` has the three pin tests in full (l.54-118: identities 1e-13/1e-13/1e-12, finite difference 1e-12,
  `relax_plateau(…, 0.25, 16)`, wire 1e-14, mean-square curvature 1e-2, Enneper 2e-2 and its double, Bonnet normals
  5e-4) and the pin's `main()` checks (`the_scenes_relax_and_recover_their_conjugates`, l.138-160, flux 1e-14,
  conjugates 2e-2). `minimal.rs::laplacian` (l.84) is `(gradients[i] | gradients[j]) * area`, the pin's form. Missing
  against the head's `main()`: the Bonnet edge-length (1e-2) and normal (5e-2) facts with the recovered helicoid, and
  the pointwise curvature bound (`grep "length\|5e-2"`: nothing). Nothing must be dropped.
- Features: `Simplicial` + `shapes.triangular_disk`; `adjugate` for incidence transposes (`corners[:, None].adjugate()`);
  a metric-free pairing `gradients & turned_sides` in place of the inner product `|` for the stiffness;
  `Vector.derive.within(Algebra("x+y+"))`; `.sites.mean()` for centring; `.norm()` on directions for the tolerances
  (VGA3D: the Euclidean length).

## surfaces/motor_loop  (C S; math N)
- Math, N: `subdivided_motors` (each step `(step * motors).normalized()`), `subdivided_surfaces` (points by
  `topology.subdivision * (motors >> origin)`, motors by the normalised steps), rest motors `exp(z/2 zw) exp(x/2 xw)`,
  twist `exp(-angle * profile / 2 xy) * rest`, local turns `rest * exp(-angle/2 axis)`: the pin's expressions.
- Mesh: `Simplicial.grid((n_along, n_across))` for `Mesh(n, core.grid_faces(..))`. I read `Simplicial.product`: vertex
  `(i, j)` has index `i * n_across + j` and each cell is cut along `(i, j)-(i+1, j+1)`: the pin's numbering and
  diagonal. Face order and winding may differ; Loop weights do not depend on them. `loop_subdivided(pinned, n)` is
  the pin's rule moved into the library (`Subdivided`, `.steps`, `.subdivision`). The pinned corners are by index
  (`corner_indices`), valid for this numbering. The seeded turning axes and phases (`default_rng(2)`, normal then
  uniform, one per control vertex) are drawn in the same order.
- S: constants unchanged (5 × 3, 4.0 × 1.2, twist 3 pi, 72 frames, amplitude pi/3, seed 2, 3 Loop steps, axis 0.3).
  Winding: pin `TWIST * (1 - cos(linspace(0, pi, 37))) / 2` saved with `forward_then_back=True`; head
  `twist_angle * (1 - cos(linspace(0, 2 pi, 72, endpoint=False))) / 2` saved plainly: frame k has the same angle for
  k <= 36, and the peak is still index `n_frames // 2`.
- C: `test_motors_keep_the_twisted_ribbon_wide_where_points_wring_it_thin` is removed from pytest; its three facts are
  in `main()` unchanged (`|points_rest - motors_rest| < 1e-12`, `points_peak < 0.7 * points_rest`, `motors_peak >=
  motors_rest`). `test_only_relative_turns_between_frames_bend_the_motor_surface` builds its own small ribbon:
  `Simplicial.grid((3, 2))`, pinned `[0, 1, 4, 5]`, `loop_subdivided(pinned, 1)`, `ribbon_grid(3, 2, 2.0, 1.0)`,
  `turning_axes` (seed 2 over 6 vertices), 4 frames: point surfaces coincide with the first frame's (`< 1e-12`), some
  motor surface point is off by `> 0.02` (pin `> 0.05` on the full scene), a shared turn of all frames (`exp(-0.35
  yz)`) leaves the motor surface (`< 1e-12`). `main()` keeps `> 0.05` on the full scene. New
  `test_wound_ribbon_frame_draws`.
- Port (`surfaces_motor_loop.rs`): `motors_keep_the_twisted_ribbon_wide_where_points_wring_it_thin` (1e-12, 0.7),
  `only_the_turns_between_frames_bend_the_motor_surface` (1e-12, 0.05, shared turn 1e-12). Nothing to do.
- Features: `Simplicial.grid`, `Simplicial.loop_subdivided` / `Subdivided` in the library.

## surfaces/projective_loop  (C minor; math N)
- Math and scenario, N: every constant and expression is the pin's (`octahedron`, `top_vertex = 4`, the eight faces,
  3 Loop steps, weights 1 / 4 / 0.25, stretch (1, 1, 1.5), offset (0, 0, 1.6), strength 1.0, bounds (0.25, 4.0), 72
  sweep frames). Names: `weighted` → `weighted_cases`, `sweep` → `weight_sweep`, `perspective` → `perspective_orders`,
  `CONTROL_MESH` → `control_topology`.
- Mesh: the explicit octahedron and face list, unchanged; `top_vertex` is an index into that list (numbering-dependent
  by construction, and the numbering did not change).
- C: `test_refining_commutes_with_perspective_for_weighted_points_only` no longer exists; its first fact
  (`(weighted_unit[0] & weighted_unit[1]).norm() < 1e-12`) is the tail of `test_a_heavy_vertex_pulls_the_surface_and_
  a_light_one_releases_it`; its second (`any((positional_unit[0] & positional_unit[1]).norm() > 1e-2)`) is only in
  `main()`. In `test_a_loop_step_keeps_unit_weights_and_splits_every_face_in_four`: each edge borders two faces and
  `d[1]^T 1 = 0` were exact (`assert_array_equal`), now `abs(..) < 1e-12`, written with `.adjugate()` for `~`.
- Port (`surfaces_projective_loop.rs`): has the commuting fact (1e-12) and the positional one (1e-2). Nothing to do.
- Features: `Simplicial(n, faces)`, `loop_subdivided`, `.from_coarser`; `.adjugate()`.

## surfaces/qem  (C; math N)  — port `geometry_qem.rs`
- Math, N: `collapse_position` and `simplify` are the pin's statements. Kind declarations through the library:
  `Spatial = Plane.derive.within(VGA3D)` (pin `gatype.from_blades("x y z")`), `Direction = Spatial.derive.dual` (pin
  `Spatial.dual().output_gatype`): the same subspaces. `failures = ~at_edges * as_scalar(~valid_trials).field();
  failures <= 0` → `at_edges.adjugate()(~valid_trials) <= 0` (a boolean array through the sparse map).
  `plumbing.trials` finds the one face corner that is an end of the trial edge by comparing index arrays
  (`faces[trial_faces, :, None] == edges[trial_edges, None, :]`) where the pin read it off the cells of the
  product `incidence[1, 0].sum * ~incidence[2, 0]`: the same selections. `select_edges`, `contract`: unchanged.
- Dropped guard: the pin raised `ValueError("No legal contraction remains at .. faces before target ..")` when
  `select_edges` returned nothing. The head has no such check: with nothing chosen, `contract` returns the same
  complex and `while F > target` does not end. An upstream regression for meshes that run out of legal collapses.
- Meshes: the ridge (6 explicit vertices, 6 faces, `ridge_edge = [0, 1]`, index lists `incident_a`, `incident_b`,
  `surviving_faces`) unchanged; `ridge.reading(ridge_edge, 0)` takes the dimension explicitly. The bunny through
  `shapes.surface(.., 2)` then `mv.point(coordinates)`: same vertices in file order as `Mesh.read`. The test's skewed
  icosahedron is the same table. Index-dependent: `ridge_edge`, the incident/surviving face lists (explicit meshes,
  same numbering). Which edges the greedy pass picks depends on edge numbering only through exact cost ties.
- C, in `test_repeated_collapses_preserve_closed_surface_and_initial_plane_error` (targets 18, 16, 14, 12 as before):
  - closedness: `new_topology.is_closed and new_topology.is_manifold and new_topology.euler_characteristic == 2`
    replaces five explicit assertions (indices dense, every vertex used, no duplicate or degenerate face, two faces
    at every edge, V - E + F = 2);
  - stationarity: `initial_quadrics = initial_planes * (initial_planes & Point)`; for the merged cluster,
    `cluster_quadric = sum over its original vertices of (incidence[2, 0].sum(axis=0).adjugate() * initial_quadrics)`
    (each face counted once per corner in the cluster, the pin's `multiplicities`); assert
    `cluster_quadric(optimum).norm() < 1e-9` (the norm of a PGA plane: its normal part, i.e. the error's gradient
    along the three directions). Pin: central difference of `sum(multiplicities * (plane & (optimum ± 1e-4 e_i))^2)`,
    `atol = 1e-9`.
  - the rest (weights 1 to 1e-12, exactly two vertices removed and one added, surviving faces map onto the new
    faces, no surviving face flips: `(old_planes | new_planes) > 0`) is unchanged.
- Other tests: same facts at 1e-12; distances between points are read by `antinorm()` (PGA3D: the Euclidean length
  of the difference of two points; the pin compared all four coefficients, and the weight is asserted separately).
  `test_the_scenes_run_and_draw` also runs `simplify(topology, vertices, [F - 2])` on the bunny and expects two
  frames. `main()`: as before, plus face counts `[F, 3500, 1800, 900, 450, 250]` and the last complex
  `is_closed and euler_characteristic == 2`.
- Port (`geometry_qem.rs`): the five math tests with the pin's tolerances; `repeated_collapses_preserve_closed_mesh_
  and_original_plane_error` with the finite difference (`step = 1e-4`, `slope.abs() < 1e-9`) and the explicit Euler
  count; `the_optimum_s_polar_plane_is_at_infinity` (`q_edge.of(v_edge).norm() < 1e-9`, the scene's own analytic
  fact); `the_bunny_simplifies_to_its_targets` with Euler 2. So the head's additions are already covered except the
  analytic stationarity per collapse on the icosahedron, an optional replacement.
- Features: `derive.within(VGA3D)`, `derive.dual` (parts of the algebra narrowing a kind); `Simplicial.is_closed`,
  `.is_manifold`, `.euler_characteristic`, `.subset(mask, -1)`, `.reading(indices, k)`; applying a sparse map to a
  boolean array; `antinorm`.

## surfaces/reciprocal  (C; F with the same numbers)
- F, same numbers: `face_planes`. Pin: `frame = (boundary[2, 1] * (tails & heads)) / (c0 & c1 & c2)`, one oriented
  side per corner over the face's triple join. Head: `facing = topology.off[2, 0] * lifted` (the two vertices of the
  side facing each corner), `sides = facing[0] & facing[1]`, `gradients = sides / (sides & corners)`. Each is the
  plane that pairs to 1 with its own lifted corner and to 0 with the other two, which is unique; the head's form
  does not depend on the order or orientation of the side (numerator and denominator flip together), the pin's
  relied on `boundary[2, 1]`'s side k facing corner k with the induced orientation.
- N: `bar_stresses` (`transverse.antinorm() * bars.antinorm()` for `across.norm() * bars.norm()`: VGA3D points, the
  same lengths), `edge_folds`; `mesh.interior_edges` → `topology.interior[1]`, `mesh.edge_opposites[:, 1]` →
  `topology.facet_opposites[:, 1]` (both: the vertex across the edge in the face that runs against it; I checked the
  two docstrings and helpers), `mesh.interior(0)` → `topology.interior[0]`, `~mesh.d[1]` → `topology.d[1].adjugate()`.
  `breathing_states` computes per frame what the pin computed batched over frames (`angle = 2 pi step / n_frames`).
- Mesh: the same 5 × 5 grid with the same seeded jitter (`default_rng(11)`, 0.08, interior nodes only) and phases
  (`default_rng(3)`, one per vertex, in vertex order). Triangulated by `shapes.delaunay(coordinates)` =
  `outward(Delaunay(..).simplices, ..)`, which flips any clockwise triangle; the pin's `Mesh.triangulate` passed
  `Delaunay(..).simplices` as they came. Vertex numbering is the same; face winding (and so the signs inside `d[1]`)
  may differ on some faces, with no effect on stresses, folds or duals. Nothing asserts by index.
- C: `test_bars_are_in_tension_at_convex_creases_and_every_interior_vertex_balances` and
  `test_on_the_paraboloid_the_reciprocal_is_the_voronoi_diagram_and_the_stresses_the_cotangent_weights` are removed.
  Head `test_one_breath_runs_and_draws` asserts only the frame count. All six facts are in `scenarios.main()` at
  1e-10 over the 96 frames (signs of stresses = signs of folds, some compression; dual edges square to the bars;
  interior vertices balance, by `antinorm`; lifted stresses = cotangent weights, the cotangent written
  `(after | before) / (after & before).antinorm()`; dual vertices equidistant from their face's corners).
- Port (`surfaces_reciprocal.rs`): `bars_are_in_tension_at_convex_creases_and_every_interior_vertex_balances`,
  `on_the_paraboloid_the_reciprocal_is_the_voronoi_diagram_and_the_stresses_the_cotangent_weights` (1e-10). Keep.
- Features: `topology.off[n, m]` (vertices of a simplex off a sub-simplex), `topology.interior[k]`,
  `topology.facet_opposites`, `topology.reading(indices, k)`, `shapes.delaunay`; `antinorm`; `.adjugate()`.

## surfaces/regge_calculus  (S C F)
- F, orientation convention, `core.corner_rotors` and `core.vertex_defects` (pin: inside `triangle_geometry` and
  `mesh_geometry`): pin `corner_rotors = (dots + 2 * intrinsic_area * mv.xy).normalized()` and
  `full_turns = 2 pi * mv.xy` at every vertex; head
  `turning_planes = patches.normalized().dual_inverse()` (`Bivector+[F]`, the reference triangle's own orientation),
  `corner_rotors = (dots + 2 * areas * turning_planes).normalized()`, and
  `full_turns = 2 * np.pi * (corner_mean.adjugate() * turning_planes).normalized()` (the vertex's turning plane from the
  faces around it). On a counter-clockwise reference mesh `turning_planes == mv.xy` (the head still asserts
  `turns.sum() == pi * mv.xy` and `defects.sum() == 2 pi * mv.xy`), so every number is the pin's. On a clockwise
  reference mesh the pin's turns and defects kept the sign `+mv.xy`; the head's flip. `dots`, `intrinsic_areas`,
  `metric_basis` and `triangle_conductivities` are the pin's formulas.
- C, new fact for that convention, in `test_gauss_bonnet_mirror_covariance_and_conduction`: with `mirror = mv.x`,
  `mirrored_vertices = mirror >> vertices`, the same topology and the same `edge_squared_lengths`, the defects of the
  mirrored reference satisfy `((mirror >> defects.batch()) - mirrored_defects.batch()).norm() < 1e-10` (i.e. the
  defects change sign). The pin's formulation would fail it.
- F/S, a quantity removed: pin `core.intrinsic_conduction` returned `(potential, current, streamfunction)`; head
  `core.steady_potential(topology, conductance, free_indices, boundary_potential)` returns the potential only (the
  same pinned solve; the conductance is built by the caller as `gradient.adjugate()(conductivities(gradient))` with
  `core.simplex_gradient`). `current = -conductivities(gradient(potential)) / reference_areas` is computed in
  `main()` and in the test, with `reference_areas = ((s0 & s1) / 2).antinorm()` (pin `patches.norm()`; the same number
  in VGA2D). The streamfunction (quarter-turned flux, a second Poisson solve with vertex 0 pinned) no longer exists
  at the head.
- F (library convention, same results): `conductance = gradient.adjugate()(conductivities(gradient))` in VGA2D has the
  opposite sign of the pin's, because the head's `adjugate` reads extrinsic-first (see dirac_kahler): the head's is the
  positive form. The pin's test wrote the matching cotangent Laplacian with a minus
  (`-d0.adjugate()(spdiag(edge_cotangents * Scalar)(d0))`); that comparison is gone at the head. Potentials, currents
  and the zero checks are unchanged.
- N (looks like S, is not): `edge_stretches` `[1.45, 0.65, 1.25]` → `[1.25, 0.65, 1.45]`. The pin multiplied the sides
  in facing-corner order (sides 0, 1, 2 = edges (1,2), (0,2), (0,1)); the head multiplies the edges in stored order
  ((0,1), (0,2), (1,2)) and builds the metric by `(spdiag(basis) * triangle.incidence[2, 1]).sum(axis=0) * squared_lengths`.
  Edge (1,2) gets 1.45, (0,2) 0.65, (0,1) 1.25 in both. Other constants unchanged (24 triangle subdivisions, disk 9
  divisions, electrode threshold 0.78, radial rates `[0, 3.2, -0.45]`, hoop rates `[0, -0.78, 3.2]`).
- N: `regge_metric_basis(corners)` → `metric_basis(topology, vertices)` (returns the basis only; works on any mesh);
  `triangle_geometry`/`mesh_geometry` split into `intrinsic_areas`, `corner_rotors` (turns are `.log()` at the call),
  `vertex_defects`, `triangle_conductivities`; `curvatures = defects / dual_areas` with
  `dual_areas = incidence[2, 0].mean(axis=0).adjugate() * areas` at the call; `midpoints.dot(edges).squared()` →
  `(midpoints | edges).squared()` (squared, and the same product in VGA2D anyway).
- S + C, `test_regge_metric_basis_heron_and_corner_rotors` (pin `..._side_readings_heron_and_corner_rotors`):
  `single_triangle(8)` → `(4)` (samples are for drawing). Kept, 1e-14 → 1e-10: side readings are the identity; the
  metric reads the prescribed squared lengths; area equals Heron's; rotors unit; turns add to `pi * mv.xy`; the three
  rotors multiply to -1. Dropped (also from `main()`): gradients sum to zero (1e-14); with Euclidean squared lengths
  the metric is `Point.dual_inverse()`, the area is `patch.norm()`, and turns and rotor product as above (1e-14). New:
  a drawing assert (`metric_basis_figure` is a Figure).
- S + C, `test_gauss_bonnet_mirror_covariance_and_conduction` (pin tests 2 and 3 merged): mesh `scenarios.disk(1.0, 6)`
  → `shapes.hexagonal_disk(1.0, 2)` (19 vertices). Kept: Gauss–Bonnet total `2 pi mv.xy` (1e-12 → 1e-10); flat case
  interior defects zero (1e-13 → 1e-10); conductivity is the area-weighted inverse metric, now as
  `metric(conductivity(x, y)) == area * (x, y)` (`.norm() < 1e-10`; pin compared with `metrics.inverse()` at 1e-13);
  free-vertex current balance (1e-11 → 1e-9) and total nodal source zero (1e-11 → 1e-9). From the pin's `main()` into
  the test: centre curvature positive in case 1, negative in case 2 (vertex 0). Dropped: flat interior curvatures zero
  (1e-11); centre curvature equals `radial_rates - 3 * hoop_rates` (rtol 4.5e-2, atol 1e-12); conformal invariance under
  scale 2.7 (areas scale, defects and conductivities invariant, 1e-13); conductance symmetric
  (`conductance - conductance.adjugate()`, 1e-13); conductance equals the intrinsic cotangent Laplacian on
  `x^2 - 0.35 y^2` (1e-13); centre speeds ordered `[1] < [0] < [2]`; streamfunction finite. The electrodes in the test are
  the rim vertices with `|x| > 0.6` (pin test: `scenarios.electrode_threshold = 0.78`, which `main()` still uses).
- C, `main()` checks: triangle facts 1e-14 → 1e-10, Euclidean ones dropped; Gauss–Bonnet 1e-12 → 1e-10; flat interior
  defects 1e-13 → 1e-10; inverse-metric identity 1e-13 → 1e-10 (new form); free-vertex balance 1e-11 → 1e-9; new:
  reciprocity `|(potential & conductance(boundary_potential)).sum() - (boundary_potential & conductance(potential)).sum()| < 1e-10`
  (the symmetry of the conductance, read on two fields).
- Mesh: (a) the pin's own `scenarios.disk` → stock `shapes.hexagonal_disk` (the same construction, see dirac_kahler;
  triangles wound positive by `shapes.delaunay`, which the new convention relies on for `turning_planes == mv.xy`).
  `main()` keeps 9 divisions; the test went from 6 to 2. `single_triangle` builds the same corners from coordinates,
  as a field (`Point-[V]`). (b) Vertex 0 is the centre in both (`curvatures.batch()[1, 0]`); no other index is used.
  The dropped centre-curvature estimate (4.5e-2) held for the 6-division disk only.
- Port: `examples/numga/src/bin/surfaces_regge_calculus/{tests.rs,regge.rs}`. `tests.rs`
  has the three pin tests in full (Euclidean checks l.38-42, centre curvature `Some(4.5e-2)` l.136, conformal scale 2.7
  l.140-149, cotangent equivalence and symmetry l.193-213, streamfunction finite l.172, on `disk(1.0, 6)`) and the pin's
  `main()` checks. `regge.rs::corner_rotors` (l.92) is `Rotor::new(dot, 2.0 * area)`: always `+e12`; the defects come
  from `Geometry::from_squared_lengths(mesh, squared).angle_defects()` as `Bivector::new(..)`: orientation-free. So the
  port has the pin's convention; `grep mirror`, `grep reciproc`: nothing. To follow the head: turn in the reference
  face's plane (sign of the patch) and add the mirror test; `EDGE_STRETCHES = [1.45, 0.65, 1.25]` by side is right as
  it is. `intrinsic_conduction` still returns the streamfunction (l.237-279), which upstream no longer has.
- Features: `Simplicial` + `shapes.hexagonal_disk`; `dual_inverse` of the unit patch as the turning plane (an
  orientation carried by the reference mesh); `adjugate` for incidence transposes and the gradient's pull-back;
  a field of maps (`conductivities`) applied to a sparse map without `spdiag`; `antinorm` for the reference areas;
  `|` for the metric pairing; a reflection `mv.x >> field` in a test.

## surfaces/skinning  (N; test size S)  — port `geometry_skinning.rs`
- `core.blend_skin` and `core.cylinder` are token for token the pin's (a variable `x` is called `weights`, `ridge`
  `meridian`). Scenario constants unchanged (`n_rings, n_around = 12, 24`, twist 150 degrees); `skinning()` took no
  arguments and built the cylinder itself, now `skinning(vertices, weights, twist_angle)`.
- Test: `n_rings, n_around = 3, 6` (pin: the scenario's 12 × 24). Facts unchanged: motor blend and slerp keep radius 1,
  the map blend has radius `sqrt(1 - 2 w (1 - w)(1 - cos(twist)))`, all `< 1e-12`; the radius is written
  `(mv.yz & skin.normalized()).norm()` (pin `(skin.normalized() & mv.yz).norm()`: a norm, so the order cannot matter).
  `main()` repeats them at 12 × 24.
- Mesh: none (a grid of points; no numbering dependence).
- Port (`geometry_skinning.rs`): `motor_blends_keep_the_radius`, `matrix_blend_collapses_as_the_formula_says`,
  `the_blends_agree_at_the_bones` at 1e-12. Nothing to do.
- Features: none.

## surfaces/spin_transformations  (C S; math N)
- Math, N with respellings (all on VGA3D points = bivectors, so each pair is the same number):
  - cotangent: `-(after.dual_inverse() & before) / after.commutator(before).norm()` → `(after | before) /
    (after & before).norm()`; cosine: the same numerator over `after.norm() * before.norm()` (still `norm`).
  - areas: `sides[1].commutator(sides[0]).norm() / 2` → `(sides[0] & sides[1]).norm() / 2`; `mean_curvature` and
    `geometric_derivative` take `patches = (sides[0] & sides[1]) / 2` once.
  - `unit_volume`: pin `context.multivector.antipseudoscalar([1])`, head `mv.xyz.dual()`. Unsure whether these are
    the same sign without running (equal if the dual of the unit pseudoscalar is +1 of the intrinsic scalar). It is
    sign-carrying: `residual = sides / (2 areas) - curvature_change * unit_volume / 3`. A flip would not show in the
    dipole's correlation check (the measured curvature uses `unit_volume` too) but would in the Dirac spheres
    (eigenvalue +1 would act as the excluded -1), which `main()` asserts (`energies.abs() < 0.05`).
  - everything else (`residual`, the generalized `eigh` with vertex areas, the rotor normalisation, `turned_edges =
    ((means * (rotors << Point))(edges) + 2 ((means * rotors) << edges)) / 3`, `lstsq`) is unchanged; `~residual`
    stays `~` (multivector-valued), scalar operators use `.adjugate()`.
- Mesh: `Mesh.icosphere(n)` → `shapes.sphere(n)` + `mv.vector(coordinates).dual().field()` in all three sphere uses
  (dipole level 3, Dirac level 4). Another numbering and, per another reader, a quarter turn about z. The dipole is
  along y: on the turned mesh that is the pin's mesh with a dipole along ∓x, which the icosahedron's own symmetries
  (the three-fold turn about (1,1,1) and the inversion) carry to the pin's case, so the scalar results agree to
  round-off; fields come out permuted. No check uses an index. Spot: `shapes.surface(spot_model, 2.0)`, the same
  upright rotor `exp(-pi/4 xy) exp(-pi/4 yz)`.
- S: constants unchanged (3 subdivisions, dipole 0.5, rate 0.05, 60 steps, Dirac level 4, eigenvalues (1, 2, 3, -2,
  -3), 3 states). `dipole_scene(n_splits)` and `dirac_scene(n_splits, n_modes)` take sizes so the tests can shrink
  them; `rounding_states()` returns a stream; `dirac_scene` returns the energies as a `Scalar` (was a raveled array).
- C, pytest:
  - removed: `test_conformal_error_falls_with_refinement` (levels 2, 3; `errors[1] < 0.6 * errors[0]`),
    `test_a_dipole_change_keeps_angles_and_raises_curvature_where_asked` (cosines atol 0.05; correlation > 0.5),
    `test_the_dirac_spheres_have_fields_of_zero_energy` (`|energies| < 0.05`), `test_the_rounding_animation_draws`
    (one step on Spot).
  - `test_the_dirac_operator_is_the_geometric_derivative_times_the_face_normals` on `shapes.sphere(1)` (pin
    `icosphere(3)`): `normals * derivative + dirac = 0` as `(~difference * difference).diagonal().scalar_norm_squared()
    < 1e-24` (pin cells atol 1e-12); the derivative of the position is 2, as `((derivative * vertices).dual() -
    2).scalar_norm_squared() < 1e-24` (pin kernel `[0, 0, 0, 2]` atol 1e-12); NEW here:
    `deformed_surface(topology, vertices, areas * 0) - (vertices - vertices.sites.mean())` has
    `scalar_norm_squared() < 1e-22` (the pin's `main()` check, atol 1e-11).
  - `test_the_scenes_run_and_draw`: `dipole_scene(n_splits=1)`, `dirac_scene(n_splits=1, n_modes=1)`, one flow step on
    the level-1 sphere (not Spot); figures only.
- C, `main()`: dipole cosines `abs < 0.05` and correlation > 0.5 (written as a centred inner product over the root of
  the two squared sums: the same statistic); Spot `surface_roundness(last) < 0.1 * first`; Spot's cosine change
  `.abs().sites.mean().mean() < 0.05` (pin: `np.median(..) < 0.05`); energies `abs < 0.05`; each Dirac sphere:
  `((|cosine change| < 0.1).mean() > 0.65` (pin: `np.median(|cosine change|) < 0.1`, i.e. more than half).
- Port (`surfaces_spin_transformations.rs`): `conformal_error_falls_with_refinement` (0.6),
  `the_dipole_keeps_angles_and_raises_curvature_where_asked` (1e-11, 0.05, 0.5),
  `conformal_flow_rounds_spot_and_keeps_her_angles` (0.1, median 0.05),
  `dirac_spheres_have_integer_eigenvalues_and_keep_angles` (0.05, median 0.1),
  `the_dirac_operator_is_the_geometric_derivative_divided_by_the_face_planes` (level 3, 1e-12), on the pin's
  `icosphere`. Optional: try the head's stricter statistics (mean < 0.05; share within 0.1 above 0.65).
- Features: `shapes.sphere`, `shapes.surface`; `|` and `&` on intrinsic points in place of `dual_inverse`/
  `commutator`; `.diagonal()` of a sparse product; `.adjugate()`.

## surfaces/surface_curvature  (F same numbers; C minor)  — port `geometry_surface_curvature.rs`
- F, same numbers (argued, not run): three pairings changed their operand order together with an explicit sign.
  - `ray_intersections` (pin `hit`): `form = surface(Point) & Point` (pin `Point & surface(Point)`). A point is a
    3-vector and a plane a 1-vector of a four-dimensional algebra, so the two orders are opposite in sign. All three
    coefficients flip, the discriminant `linear^2 - quadratic * constant` does not, and the two roots swap names;
    `nearest_root` picks the smaller positive of the two either way (I went through its three cases).
  - `principal_curvatures` (pin `principal`): `second_form = (surface(Point) & Point)(projector, projector) / sqrt(
    metric(normal, normal))`; pin `-(Point & surface(Point))(projector, projector) / ..`. The minus is absorbed by
    the order.
  - `confocal_parameters` (pin `confocal`): `confocal_form = -(shape - offset_planes * (offset_planes & Direction)) &
    Direction`; pin `Direction & (shape - offset_planes * (offset_planes & Direction))`. Same absorption.
  If numga's `&` at the head did not anticommute here, the curvatures' sign would flip; pytest would not see it (the
  Gaussian product, the placement invariance and the umbilic equality are all sign-blind) but `main()`'s tip check
  (`principal_curvatures(tip) = a / b^2, a / c^2`, positive) would.
- N: `central_quadric`, `tangent_pair` (pin `pair`), `nearest_root` (argument names), the umbilics, the constants
  (`semi_axes = (3.0, 2.0, 1.2)`, hyperboloid axes (1.6, 1.0, 1.0) signs (1, 1, -1), views, 520 pixels, heights,
  scale 1.2). `core.view_rays` moved to `render.view_rays`.
- C (minor), tolerances from relative to absolute:
  - Gaussian curvature: `abs(K - expected) < 1e-6 * expected` (same as rtol 1e-6);
  - placement: `abs(posed - base) < 1e-6` for curvatures and for confocal parameters (pin `rtol = 1e-6`; the
    confocal parameters are of the order of the squared semi-axes, up to 9, so this is a little tighter for them
    and looser for curvatures below 1);
  - umbilics: `abs(k0 - k1) < 1e-8`, `abs(t0 - t1) < 1e-6` (pin rtol 1e-8, 1e-6);
  - `main()`: tip curvatures `abs < 1e-8` (pin rtol 1e-8).
  - `test_figure_renders` at 16 pixels (pin 48).
- Mesh: none (ray-cast pixels).
- Port (`geometry_surface_curvature.rs`): `tip_and_umbilics` (rel 1e-8, 1e-6), `gaussian_curvature_matches_the_
  ellipsoid_formula` (rel 1e-6), `curvature_and_confocal_parameters_do_not_depend_on_placement` (rel 1e-6),
  `rays_hit_the_surface`. Nothing to do; the port keeps its own operand order.
- Features: none new; the head settles on "plane & point" as the reading order of a quadric's form.

## surfaces/weighted_dual  (C; F with the same numbers)
- F, same numbers (argued):
  - `face_poles` (pin `poles`): pin `planes = (d[1] * (tails & heads)) / (c0 & c1 & c2)`; head, with
    `opposite_corners = topology.off[2, 0] * points`, `edge_planes = o0 & o1`, `gradients = edge_planes / (edge_planes
    & corners)`, the pole is `gradients.sum(axis=0).dual()`. Both are the plane pairing to 1 with each of the three
    corners (the test's own fact, 1e-10).
  - `pole_sides` (pin `sides`), `pole_insides` (pin `insides`): walls from `off[2, 0]` instead of `boundary[2, 1] *
    (tails & heads)`. A wall's sign may differ from the pin's; each result is of even degree in the wall (`(walls &
    duals) * (walls & corners)`, and `.. * facing / |facing|`), so it does not matter. `facing.norm()` → `antinorm()`
    on a join of three points (a grade-0 intrinsic value: the absolute value either way).
  - `dual_lengths`: `toward.norm()` → `right_sense.antinorm()` (same remark); `mesh.edge_opposites` →
    `topology.facet_opposites` (same left/right convention), `~d[1]` → `d[1].adjugate()`.
  - `edge_folds` (pin `folds`): same four volumes and alternating signs; axes of the stack changed, not the sum.
- Moved, N: `scenarios.spiral_directions` → `core.spiral_directions(n_points, jitter, seed)`; `core.hull` →
  `numerical.convex_hull` (`shapes.convex_boundary`, the pin's `Mesh.closed(ConvexHull(..))`); `scenarios.widest` /
  `nearest` → `numerical.widest_margin(fold_columns, inside_columns, weight_bounds)` / `nearest_weights(..)` (same
  `linprog` and SLSQP problems, the condition matrix assembled from the two blocks inside); `core.timing` →
  `scenarios.closing_schedule`; `settle()` → `rescue()`; new generators `core.breath_states`, `core.rescue_states`.
- Mesh: unchanged (same seeded 32 directions, `default_rng(0)` jitter 0.03; hull of the same points; rescue radii
  `default_rng(57)`, spread 0.06; phases `default_rng(3)`). Vertex numbering = point index. No index-based check.
- Scenario constants unchanged (amplitude 0.06, 96 frames, bounds (0.5, 2.0), margin share 0.3, 96 rescue frames).
- C:
  - `test_face_planes_pair_to_one_with_their_vertices`: first 2 breath frames (pin 3); same fact `< 1e-10`.
  - `test_unit_sphere_poles_project_to_triangle_circumcentres`: circumcentre distances equal `< 1e-10` (as before),
    NEW `(core.pole_sides(topology, points, duals) > 0).all(axis=0).sum() > 0` and NEW
    `(core.dual_lengths(topology, points) > 0).all()`.
  - removed from pytest: `test_the_nearest_rescue_unfolds_the_mesh_steadily`. Its facts "crossed edges at the start
    are exactly the folds of even weights", "some crossed at first, none at the end, never more" are in `main()`
    (with `pole_sides(last) > 0` as at the pin); "the points keep their directions" (normalized images equal to
    1e-12) is asserted nowhere at the head.
  - `test_figure_and_single_animation_frames_render` draws one breath frame and one rescue frame (so the linear
    program and SLSQP still run under pytest).
- Port (`surfaces_weighted_dual/{dual.rs,program.rs,tests.rs}`): `poles_have_inner_product_one_with_their_faces_
  vertices_on_a_fixed_mesh` (1e-10), `points_on_the_sphere_give_its_delaunay_mesh_with_poles_as_circumcentres`
  (1e-10), `the_nearest_rescue_unfolds_the_mesh_steadily` (incl. 1e-12 rays), and its own
  `a_mesh_that_is_no_hull_at_any_distances_has_no_rescue`. The two new sphere facts are not there.
- Features: `topology.off[2, 0]`, `topology.interior`, `topology.facet_opposites`, `shapes.convex_boundary`;
  `antinorm`; fields multiplied site-wise (`directions * radii`, `directions / weights`).

## surfaces/whitney_forms  (S C F)
- F, another algebra and kind for the tetrahedral forms. Pin (`space = VGA3D`): `tetrahedral_hats(mesh, vertices, points)`
  → hat values, `gradients = -face_patches / (3 * volume)`, outward face patches, signed volume;
  `tetrahedral_edge_forms` → `(opposite_edge & (x - opposite_tail)) / (6 * volume)` (a `Plane+`) and curls
  `opposite_edges / (3 * volume)`; `tetrahedral_face_forms` → `(x - corner) / (3 * volume)` (a `Bivector+`). Head
  (`space = PGA3D`, vertices `space_mv.point(coordinates)`, unit weight): one function
  `core.tetrahedral_forms(topology, vertices, degree)`:
  `complements = reduce(&, topology.off[3, degree] * vertices)`, `spans = reduce(&, topology.on[3, degree] * vertices)`,
  `forms = complements / (complements & spans)`. So the vertex 0-form is the opposite face's plane (a PGA3D vector),
  the edge 1-form the opposite edge's line (bivector), the face 2-form the opposite corner (trivector), each scaled
  to read one on its own simplex; a form is evaluated at a point by the join `form & point` (weight, plane through
  the point and the opposite edge, line through the point and the opposite corner). No hats, gradients, patches or
  curls are returned any more. The values at points agree with the pin's as geometry (a plane or a line through
  the point instead of a covector or bivector at it); they are not coefficient-for-coefficient the pin's arrays.
- F, `core.tetrahedral_helicity`: pin `centroid_forms = (gradients[heads] - gradients[tails]) / 4`, curls as above,
  `densities & volume`; head `forms = tetrahedral_forms(topology, vertices, 1)`, `curls = 2 * forms`,
  `centroid_forms = forms & corners.mean(axis=0)`, `volume = reduce(&, corners[1:] - corners[0]) / 6`, the same
  symmetrized `(centroid_forms ^ curls)` and `densities & volume`. The asserted number is the same in both:
  `helicity == linking` with `linking = parity / 6` on opposite edges, 0 elsewhere, and equal on the deformed
  tetrahedron (1e-13 → 1e-10). Not evaluated beyond that assertion.
- F (library convention, same results): `edge_conductance` and the vertex conductance are
  `map.adjugate()(weights(map))` in VGA2D with `map : Plane+ <- Scalar+`; the head's `adjugate` reads extrinsic-first
  (see dirac_kahler), so both operators have the opposite sign of the pin's and are positive forms. Hence the obtuse
  diamond's mass check lost its minus: pin `-(obtuse_edge_conductance(unit_edge) & unit_edge).sites.sum() > 0`, head
  `(unit_edge & obtuse_conductance(unit_edge)).sites.sum() > 0`. Potentials and currents are unchanged (both sides
  of each solve change sign).
- F/S, a quantity removed: pin `core.conduction(operators, conductivity, electrodes, prescribed)` returned
  `(potential, current, streamfunction)`; head `core.steady_conduction(topology, vertices, conductivity, electrodes, prescribed)`
  returns `(potential, current)`; the streamfunction solve no longer exists.
- S, new drawing geometry in core and scenarios: `core.tetrahedral_edge_pages(topology, vertices, n_pages)` (triangles
  spanned by the opposite edge and `n_pages` evenly spaced points `k / (n_pages + 1)` on each edge: level surfaces of
  the edge forms), `core.tetrahedral_face_lines(topology, vertices, face_weights)` (segments from each corner to points
  of the opposite face), `scenarios.face_part_middles(n_cuts)` (centres of the `n_cuts^2` equal subtriangles), with
  `n_pages = 5`, `n_face_cuts = 4`. The tetrahedron figure draws these instead of sampled forms. Output name
  `whitney_hat_0form` → `whitney_vertex_0form`. Other constants unchanged (8 triangle subdivisions, 2 star divisions,
  6 tet subdivisions, disk 9 divisions, threshold 0.8, fibre angle pi/6, conductivities `[[1, 1], [10, 1]]`).
- N: `barycentric_hats(corners, points)` → `simplex_gradients(topology, vertices)` + `vertex_whitney_forms(topology, vertices, points)`
  (same formulas, on any mesh); `edge_whitney_forms(topology, vertices, points)` same formula;
  `Operators.__init__` → `simplex_gradient_map`, `cochain_maps` (returns `whitney1, curl, whitney2`),
  `edge_whitney_map(topology, vertices, points)` (pin `midpoint_whitney1` and the tests' hand-built seam/interior maps),
  `edge_conductance(topology, vertices, conductivity)`; the pin's own `complements(mesh, m)` helper →
  `topology.complements[n, m]` / `topology.off[n, m]` / `topology.on[n, m]` (the library's lists are in increasing
  order without the pin's sense correction; the head test applies the sense itself:
  `first, second = np.where(orientation[1] > 0, complements[2, 0], complements[2, 0][::-1])`, and the alternating formula
  carries `triangle.orientation[1]` on `corners[2, 1]`: the same pairs (1,2), (2,0), (0,1)); `areas = patches.antinorm()`
  (pin `.norm()`; the same in VGA2D).
- S + C, `test_vertex_and_edge_whitney_forms_on_triangle_and_diamond` (pin `test_barycentric_hats_and_edge_whitney_forms_...`):
  `single_triangle(8)` → `(4)` (now returns `(topology, vertices, points)`); all 1e-14 → 1e-10 (corner values identity,
  partition of unity, gradients sum, affine interpolation and gradient, alternating formula); the edge readings
  `forms & sides == identity` at one fraction 0.65 (pin: 0.15, 0.5, 0.82); diamond `edge_diamond(6)` → `edge_diamond()`
  (returns no samples): seam reading `== 1` at one point 0.85 along the shared edge (pin: 7 points in `[0.1, 0.9]`,
  1e-14 → 1e-10), normal jump `|left - right| > 0.5` there (pin: the maximum over the 7 points). New: two drawing
  asserts (figures are `Figure`).
- S + C, `test_tetrahedral_whitney_forms_helicity_and_render` (pin `test_tetrahedral_whitney_0_1_2_forms_and_opposite_edge_helicity`):
  `single_tetrahedron(6)` → `(3)`. New facts (1e-10): for degree 0, 1, 2 `forms[:, None] & spans[None, :] == identity`
  (spans = joins of each simplex's vertices); weights `vertex_forms & points` sum to 1;
  `(edge_forms - (vertex_forms[tails] ^ vertex_forms[heads])) & edge_spans == 0`;
  `(face_forms - (v[first] ^ v[second] ^ v[third])) & face_spans == 0`; kinds (`vertex_forms` a vector,
  `edge_forms & points` a vector, `face_forms & points` refines a bivector). Kept: helicity equal on the deformed
  tetrahedron and equal to `linking` (1e-13 → 1e-10). Dropped: corner hats identity, gradients and face patches sum to
  zero, affine interpolation and gradient in space, the alternating formula with hats and gradients for edge forms
  and face forms, `curls == 2 (g_t ^ g_h)`, readings one along the own edge at fractions 0.2, 0.5, 0.85 and through the
  own face at face centres (all 1e-13; the span pairings replace the last two). `main()` adds one more:
  `((edge_forms & points) - (w_t * v_h - w_h * v_t)) & corners == 0` (1e-10).
- S + C, `test_cochain_commutation_midpoint_quadrature_and_conduction` (pin tests 3 and 4 merged): `disk(1.0, 5)` and
  `disk(1.0, 6)` → `shapes.hexagonal_disk(1.0, 2)`. Kept: `d1 d0 == 0` (pin: no nonzero cell at all; head: on one
  potential, 1e-10); `whitney1 d0 == gradient` (1e-14 → 1e-10); `curl == whitney2 d1` on
  `d0(potential) + cos(arange(E))` (1e-12 → 1e-10); `whitney2(c) & patches == c` (1e-13 → 1e-10); midpoint rule equals
  the interior rule `[[2/3, 1/6, 1/6], ...]` (pin: every cell of the two operators, 1e-14; head: their action on the
  one cochain, `antinorm < 1e-10`); pull-back to the vertex conductance on `x^2 - 0.4 y^2` (1e-13 → 1e-10); Whitney mass
  positive on every edge of the obtuse diamond; linear patch test (potential 1e-13 → 1e-10, current 1e-12 → 1e-10);
  electrode solve: free-vertex balance and total source (1e-11 → 1e-9). Dropped: the six kind asserts; symmetry of the
  edge conductance (cells, 1e-14); the circumcentric cotangent weight of the obtuse diamond's shared edge `< -1.0`
  (the contrast the scenario is named for); streamfunction finite. New: a drawing assert.
- C, `main()` checks: all 1e-14/1e-13/1e-12 → 1e-10, 1e-11 → 1e-9; tetrahedral checks replaced as in the test;
  `conductance` symmetric by cells (1e-13) → reciprocity on two fields
  `|(linear & conductance(quadratic)) - (quadratic & conductance(linear))|.sum() < 1e-10`; the seam check at 0.85
  instead of 0.65.
- Mesh: (a) the pin's own `scenarios.disk` → stock `shapes.hexagonal_disk` (the same construction, see dirac_kahler;
  triangles wound positive by `shapes.delaunay`); `main()` keeps 9 and 2 divisions, the test went from 5 and 6 to 2.
  The triangle, the two diamonds and the tetrahedron are the same hand-built simplices on `Simplicial`; the
  tetrahedron's vertices are PGA3D points of the same coordinates. (b) The checks use vertex 0 only for the drawn
  vertex form of the star (the disk's centre, first in both); `cos(arange(E))` is a field indexed by edge number,
  but commutation holds for any cochain. No asserted number depends on the numbering.
- Port: `examples/numga/src/bin/surfaces_whitney_forms/{tests.rs,whitney.rs,scenes.rs}`.
  `tests.rs` has the four pin tests at the pin's sizes and tolerances (l.61-130 triangle and diamond with fractions
  0.15/0.5/0.82 and `edge_diamond(6)`; l.142-241 tetrahedron in `vga3d` with hats, gradients, curls, 0.2/0.5/0.85;
  l.247-326 complex and quadrature on `disk(1.0, 5)`, `weight < -1.0` l.314, the mass energy with its minus l.318-326
  and the comment "The adjugate pairs the current before the gradient: the energy with a minus sign"; l.346-381
  conduction on `disk(1.0, 6)` with the streamfunction), the pin's `main()` checks (l.387-426) and a port-only test
  `gax_whitney_maps_give_the_same_forms`. `whitney.rs` l.105-201 has the tetrahedron in `vga3d` (`Tetrahedron::hats`,
  `edge_forms`, `curls`, `face_forms`, `helicity`). `grep pga`: nothing. Missing against the head: the projective
  `tetrahedral_forms`, its span pairings and wedge identities, `tetrahedral_edge_pages`/`tetrahedral_face_lines`/
  `face_part_middles`, the reciprocity check. Nothing must be dropped.
- Features: PGA3D for the tetrahedron (points of unit weight, forms as planes, lines and points; join `&` as
  evaluation; meet `^` as the wedge of forms); `topology.on[n, m]` / `topology.off[n, m]` / `topology.complements[n, m]`
  (vertex readings of each sub-simplex and of the corners off it); `functools.reduce(and_, ...)` joins over a batch
  of selection maps; the new `adjugate` reading (positive pulled-back forms in VGA2D); fields of maps applied to
  sparse maps without `spdiag`; `antinorm` on areas, currents and antiscalar residuals (VGA2D: the same numbers as
  `norm`/absolute value; no norm is taken in PGA3D); `shapes.hexagonal_disk`; `simplex_parity` from `numga.topology`.

## thermodynamics/contact_geometry  (F C)
- F, same numbers (checked by hand): pin `equilibrium` took T and -p from `derivative(internal_energy)`; head writes
  `T = U/c`, `p = T/V` and builds `state + u* U + t* T + p* p` (same point, same sign of the pressure term).
- New at head `core.entropy_tangent(state, c)` = `s* + u* T + (t* T + p* p)/c`: the pin's
  `derivative(embedding)(states)(s.dual())`. Correct (dT/dS = T/c, dp/dS = p/c at fixed V). There is no volume
  tangent at head (the pin's Legendrian test needed both, and is gone).
- New at head `core.helmholtz_pushforward(point)`: `u* ((u - S t - T s) & Ambient) + s* (t & Ambient) - t* (s & Ambient)
  + v* (v & Ambient) + p* (p & Ambient)`, a map `Ambient- <- Ambient-`; the pin's `derivative(core.helmholtz)(points)`.
  Correct by hand. Two module constants carry the fixed parts (`unchanged_mechanical`, `entropy_temperature_swap`).
  There is no pushforward of `enthalpy`; `enthalpy` itself is kept but unused outside core.
- `scenarios.section` returns the same four values; `moving` → `tangent_stages`; `horizontal_lift` unchanged
  (17 samples, entropy ±0.6, cold 0.5, hot 1.5, initial energy 0.1).
- C: removed `test_ideal_gas_equilibrium_is_legendrian` (contact & tangent = 0, tangent area & contact_derivative = 0,
  u = c t, p v = t, contact volume = 2; atol 1e-11), `test_legendre_change_preserves_contact_away_from_equilibrium`
  (helmholtz, enthalpy: pullback = contact element, the two commute, Gibbs energy), `test_horizontal_lift_gains_the_
  enclosed_area`, `test_section_tangents_preserve_contact_and_trade_slopes`. Head: `test_legendre_runs_and_draws`
  (two entropies, one volume; no assertion) and in `scenarios.main()` (not run by pytest):
  `contact_element(points) & tangents == 0` and the same for the transformed, atol 1e-10.
- Port (`thermodynamics_contact_geometry.rs`): `gax::jet::{gradient, jacobian}`; tests
  `ideal_gas_equilibrium_is_legendrian`, `legendre_change_preserves_contact_away_from_equilibrium`,
  `horizontal_lift_gains_the_enclosed_area`, `section_tangents_preserve_contact_and_trade_slopes` at 1e-11 all there.
  Nothing to do.
- Features: none new that carries meaning (maps built as `element * (covector & Type)`, as before); no JAX.

## thermodynamics/entropy_production  (C; math N)
- Core: `temperatures`, `entropy`, `mobility`, `advance`, `transfer`, `unit_mobility` identical. Renames
  `entropy_gradient` → `entropy_potential`, `energy_gradient` → `energy_potential`, type `Gradient` → `Potential`.
  Removed: `core.heat_flow` and the module-level map `core.total_energy = energy_gradient & State` (spelled
  `core.energy_potential & states` where needed). The pin never differentiated in the math; the only JAX derivative
  was in the test (`derivative(entropy)` against `entropy_gradient & State`). So "left JAX" here is the context only.
- Scenario: same constants (`capacity_a, capacity_b, conductance = 1.0, 2.0, 0.6`, initial temperatures 2.8, 0.6, 135
  frames, 5 relaxation times). `exchange` yields `(state, time)`; the pin yielded `(state, heat_flow, time)`. New
  `entropy_potential_of(states)` handed to the drawing in place of the flow (the drawing derives its arrow from it).
- C: removed `test_differential_and_mobility_generate_physical_heat_flow` (gradient = derivative of entropy, flow =
  transfer * k (Ta - Tb), mobility(energy_gradient) = 0, total_energy(flow) = 0, production = k (Ta-Tb)^2/(Ta Tb),
  mobility symmetric and positive; atol 1e-11) and `test_finite_steps_conserve_energy_increase_entropy_and_reach_
  equilibrium` (12 steps dt 0.5; exponential decay of the temperature difference; relaxed = equilibrium at dt = 100;
  zero conductance leaves the state; atol 1e-11). Head test `test_exchange_runs_and_draws` asserts nothing. In
  `scenarios.main()` (not run by pytest), over the 135 frames: total energy constant atol 1e-6; entropy
  non-decreasing to -1e-6; `mobility(initial_state)(energy_potential) = 0` atol 1e-6; final temperatures = 4/3
  atol 1e-2.
- Port (`thermodynamics_entropy_production.rs`): both pin tests present at `ROUND_OFF = 1e-11`, plus its own
  `the_hill_slope_is_the_difference_of_inverse_temperatures` (jet gradient). `exchange` returns the flow too. Nothing
  required; the four `main()` facts are implied by the port's tests except "final temperature 4/3 to 1e-2" for the
  scenario itself (cheap to add, optional).
- Features: none.

## thermodynamics/generic  (C; math N)
- Core: every function body is the same expression (`temperature`, `kinetic_energy`, `potential_energy`,
  `internal_energy`, `total_energy`, the gradient, `friction_mobility`, `rates`, RK4 `advance`). JAX was used only for
  `@jax.jit` on `advance` and, in the test, `derivative(total_energy)`. The energy "gradient" was already written out
  as a covector at the pin.
- Scenario: constants unchanged (`mass, stiffness, friction = 1.0, 4.0, 0.35`, `thermal_capacity, reference_temperature
  = 2.0, 1.0`, displacement 2.0, 150 frames, 2 steps a frame, dt 0.04). `rates_of` removed; `render.draw` and
  `render.damping` lost that argument (`damping(energies_of, surface_entropy_of, dt, states)`); so the reversible and
  irreversible rate arrows are no longer handed to the drawing by the scenario (drawing; not read).
- C: removed `test_degeneracies_symmetries_and_production` (poisson(entropy_gradient) = 0, Poisson skew, mobility(energy)
  = 0, mobility symmetric and positive, energy & rate = 0, entropy production = friction (p/m)^2/T; atol 1e-12),
  `test_energy_gradient_is_the_energy_derivative` (1e-12), `test_release_conserves_energy_and_heats_the_damper` (total
  = 10 atol 1e-4, entropy non-decreasing to -1e-10, final internal energy > 9.8). Head `test_release_runs` asserts
  nothing. In `scenarios.main()` (not run by pytest): kinetic + elastic + internal = initial energy atol 1e-4 over the
  150 frames; entropy non-decreasing to -1e-8; `poisson_map(entropy_potential) = 0` atol 1e-6; friction mobility of
  the energy potential at frame 1 = 0 atol 1e-6.
- Port (`thermodynamics_generic.rs`): tests `degeneracies_symmetries_and_production`,
  `energy_gradient_is_the_energy_derivative` (jet gradient), `release_conserves_energy_and_heats_the_damper` (1e-4,
  -1e-10, > 9.8) present. Nothing to do.
- Features: none.

## thermodynamics/heat_cycles  (F S C)
- F, same numbers: `temperature_of = U/c`, `pressure_of = T/V` in core (pin: `derivative(energy)` bound to `s.dual()`,
  `v.dual()` under `jax.jit` in scenarios). `exchanges`: `(T s) & tangent`, `(p v) & tangent` (pin: `dU(s*) * entropy`
  and `-dU(v*) * volume` as maps applied to the tangent). Same.
- F, same numbers: the stroke tangents. Pin `core.derivative(strokes)(middles)(1)` (JAX through `lifted`); head
  `stroke_samples` writes `tangent = entropy * dS + volume * V (dS - c dT / T)` with `dS`, `dT` the whole-stroke steps
  (V = exp(S - c ln T), so dV = V (dS - c dT/T): correct).
- F, kind changed: `circulations` returned two maps `Scalar+ <- (State-, State-)` (`temperature_change * entropy -
  entropy * temperature_change`, antisymmetrised by hand; second derivative by nested JAX). Head returns two
  `Bivector+` elements, `temperature_slope ^ mv.s` and `pressure_slope ^ mv.v`, with the slopes from the new
  `core.potential_slopes` (`(T/c)(s - v/V)`, `(p/c) s - p (1 + 1/c)/V v`, the same closed forms as state_space). By
  hand both are `T/(c V) s^v`, the pin's tested value `heat_area(s*, v*) = T/(c V)`. A new module constant
  `unit_patch = entropy & volume` (`Antibivector-`) is what a form is read on. `core.entropy`, `core.volume` are now
  the elements `s.dual()`, `v.dual()` (were the maps `s & State`, `v & State`): same names, other kind.
- S (shape of the scenario's result, not its parameters): constants unchanged (`capacity = 1.5`, `hot, cold,
  entropy_span = 1.5, 1.0, 1.0`, 28 steps). Pin `corners()` gave five corners (first repeated) and `cycle(n)` returned
  `states [4n+1]` (first again at the end), `heat [4n+1]` and `work [4n+1]` as running sums from 0. Head `corners()`
  returns `(Simplicial.loops([4]), corner_entropy[V], corner_temperature[V])` with four corners; `cycle(n)` returns
  `states` at fractions `k/n, k = 0..n-1` of each stroke (`[4n]`, the closing state not repeated) and
  `heat_rate / n`, `work_rate / n` per step (`[4n]`, not summed; midpoint rule as before). Stroke starts and steps are
  read off the complex: `around.incidence[1, 0][0] * corner` (the edge's first vertex) and `around.d[0] * corner`.
  `lifted` → `equilibrium_states`, `strokes` → `stroke_samples`, `running` → `cycle_states`. The animation has 4n
  frames (112) where it had 4n+1 (113).
- C: removed `test_first_law_and_equal_circulations` (pV = T, T dS - p dV = dU, heat area = work area, value
  T/(cV); atol 1e-12) and `test_carnot_cycle_closes_and_turns_a_third_of_its_heat_into_work` (closure 1e-12, first law
  along the cycle 1e-10, hot isotherm, adiabat entropy, work = (hot - cold) span, efficiency 1 - cold/hot at 1e-10).
  Head `test_cycle_runs_and_draws` (`cycle(1)`, one frame) asserts nothing; `main()` has no checks.
- Port (`thermodynamics_heat_cycles.rs`): `gax::jet::{gradient, hessian, jacobian}`, `cycle(steps) -> (Vec<State>,
  Vec<f64>, Vec<f64>)` cumulative with `4 steps + 1` states, both tests present (1e-12, 1e-10). Keep.
- Features: `Simplicial.loops`, `around.reading(indices, 1)` (a gather as a sparse map), `around.incidence[1, 0][0]`,
  `around.d[0]` applied to a field of scalars; fields over sites (`.field()`, `.batch()`); covector wedge as the
  two-form.

## thermodynamics/phase_change  (F C)
- F, same numbers (checked by hand):
  - `core.volume_at`: pin `volume - derivative(gap)(volume).solve(gap(volume))` (a 1×1 map solve, JAX); head
    `volume - gap / slope` with `slope = isobar_pressure - attraction * (volume - 2 * exclusion) / volume ** 3`
    (the derivative of `(p + a/V^2)(V - b)`: `p - a/V^2 + 2ab/V^3`). Same Newton iteration, 8 steps.
  - `core.coexistence`: pin `state - derivative(gap)(state).solve(gap(state))`; head solves the new
    `core.mismatch_jacobian(state, temperature, attraction, exclusion)` =
    `(l* + V_l g*) p'(V_l) * liquid_volume - (l* + V_g g*) p'(V_g) * vapour_volume` (a map `State- <- State-` built
    from two dyads; `d mu/dV = V p'` at fixed temperature) with the new `core.pressure_slope` =
    `-T/(V - b)^2 + 2a/V^3`. Correct by hand. Same starting guess, same 8 steps.
  - `jnp.log`/`jnp.sqrt` → `np.log`/`np.sqrt`; no `jax.jit`.
- Scenario: `capacity, attraction, exclusion = 1.5, 9/8, 1/3`, `n_newton = 8`, boiling 0.85, coldest 0.7, hottest 0.98,
  105 frames: unchanged, now module constants (`boiling_temperature, cold_temperature, hot_temperature`, `n_frames`).
  The gallery cut moved to `pinned()` (`pin_animation`). `heating` unchanged.
- C: removed `test_coexistence_has_equal_pressure_and_chemical_potential_on_distinct_branches` (mismatch = 0 atol
  1e-10 at 9 temperatures 0.6..0.99, liquid < 1 < vapour), `test_latent_heat_is_temperature_times_entropy_jump_and_
  obeys_clapeyron` (1e-10; Clapeyron rtol 1e-6), `test_heating_walks_the_isobar_in_rising_enthalpy`. Head
  `test_heating_runs_and_draws` (3 frames) asserts nothing; `main()` has no checks.
- Port (`thermodynamics_phase_change/{coexistence.rs,tests.rs}`): `gax::jet::jacobian` for both Newton solves; the
  three tests present (`ROUND_OFF = 1e-10`, 1e-6). Nothing to do.
- Features: none new (a map as a sum of dyads `element * reading`, `.solve` on it: both at the pin).

## thermodynamics/property_charts  (F C)
- F, same numbers (by hand): new `core.relative_humidity_slope(state, pressure)` = `d_warmth * t + d_water * w` with
  `d_warmth = -RH * magnus_slope * magnus_offset / (T + magnus_offset)^2`, `d_water = pressure * molar_ratio /
  ((molar_ratio + w)^2 * p_sat)`, a `Vector+`; the pin took `derivative(relative_humidity_of)(outlet)`, a map
  `Scalar+ <- State-`.
- F, same numbers; the head's test asserts the sign: `core.constrained_direction(constraint)` =
  `(constraint / (mv.t ^ constraint).dual()).retyped(State)`; the pin's `constrained_direction(state, constraint)`
  stacked `[temperature, constraint]` as a field of readings and solved for `[1, 0]`. The inlet's constraint is the
  element `core.mv.w` (pin: the map `core.humidity`). The head test checks `t & directions = 1`, `w & directions[0] = 0`,
  `outlet_slope & directions[1] = 0` at 1e-12, which also settles the sign of the same quotient in `state_space`.
- Module maps `core.temperature`, `core.humidity` (`t & State`, `w & State`) are gone; spelled `mv.t & state`,
  `mv.w & state` inline. `relative_humidity` regrouped (`/ ((m + w) * p_sat)` for `/ (m + w) / p_sat`): same to round-off.
- Scenario: constants unchanged (`pressure = 101.325`, inlet 30.0 at 0.7, coil 12.0, supply 22.0, 52 steps).
  `passing` → `air_states`.
- C: head has one test, `test_conditioning_balances_and_renders`, on `conditioning(5)` (pin: 32):
  - `(t & directions) - 1 = 0`, `w & directions[0] = 0`, `outlet_slope & directions[1] = 0`: atol 1e-12 (pin 1e-10,
    the third against the JAX derivative);
  - water balance `w(inlet) - w(supply) - condensate = 0`: atol 1e-12 (pin 1e-11);
  - energy balance, atol 1e-10 (same; the condensate's heat uses `scenarios.coil_temperature` for the pin's
    `core.temperature(cooled)`, the same 12.0);
  - `relative_humidity_of(path) <= 1 + 1e-10` over the scenario's path (new on this path; the pin had it on the test's
    own two-inlet path);
  - `supply < scenarios.inlet_relative_humidity` (0.7); the pin had `0.5 < supply < 0.6`;
  - `directions.kernel.size == 4` (and a vacuous `not np.shares_memory(directions.kernel, np.empty(0))`);
  - one frame: `frame.ndim == 3 and frame.shape[2] == 3`.
  Dropped: the whole `test_dry_cooling_and_condensation_follow_their_constraints` (water constant while dry, never
  rising, final relative humidity 1, dew-point states saturated) and `40 < cooling < 50`, `0.009 < condensate < 0.011`.
  `scenarios.main()` repeats the balance and direction checks at 1e-10/1e-12 on the 52-step run.
- Port (`thermodynamics_property_charts.rs`): `readings.solve(t())`, `gax::jet::gradient(relative_humidity_of, ..)`;
  tests `dry_cooling_and_condensation_follow_their_constraints` and `coil_and_reheater_close_mass_and_energy_balances`
  with the pin's tolerances and ranges. Optional retune only: 1e-10 → 1e-12 on the three direction facts and
  1e-11 → 1e-12 on the water balance (whether the jet path holds 1e-12 is to be tried).
- Features: orientation-typed quotient plus `.retyped(State)`; no JAX.

## thermodynamics/rendering  (drawing; math N)
Only what carries math, per the task:
- Unchanged in value: `chart_points` (origin spelled `mv.w.dual()` for `planar.origin`), `chart_directions`,
  `gas_points`, `thermal_colour`, `relaxing` (same formula: `0.5 clip(share) + 0.5 clip(log10(share + 1e-300)/decades
  + 1)`), the apparatus (`box`, `cylinder`, `load`, `latch`, `fill`, `gas_cylinder`: bodies identical, constants
  `bore, bore_depth, wall, plate = 0.52, 0.43, 0.055, 0.12` and the three resting boxes the same).
- `gas_lines`: isochores and adiabats are the same sampled straight lines. Isobars and isotherms: pin traced
  polylines with `contourpy.contour_generator` over the `[volumes, entropies]` grid and charted them
  (`GasFamily` of polylines); head returns `GasLevels(Levels(grid_on_chart, values, levels), ..)` for each chart and
  the lines are drawn per pixel by `numga.render.contours` over `Simplicial.grid` (triangles with a non-finite corner
  dropped by `known`). Same level sets, no polyline exists any more. New helpers on `Levels`: `crossings` (linear
  interpolation of level crossings on grid edges, for placing names), `furthest`, `sides` (two-region fill at one
  threshold).
- `tangent_lines`: pin `planar.unit((points & directions)[..., None] ^ (x - w * across))` (join, then meet with the
  planes of the across values); head solves `plane & (point + step * direction) = weight * across` for `step` and
  returns `points + directions * steps`. The same points (the head's are not re-normalised, but the weight is that of
  `points`).
- `Diagram`: pin held an affine `placement: Point- <- Point-` on PGA2D and a `planar.Window`; head holds two reading
  `planes` and a `weighing` and builds a `numga.render.Camera`; a diagram can now read a state algebra's own planes
  directly (no copy of the state onto the chart plane) where both axes are direct readings. `Diagram.at`, `.pixels`,
  `.lengths`, `.inside` are new.
- `ellipses(diagram, quadrics)` = `reading.adjugate()(quadrics(reading))` with `reading = placement.solve(Point)` is
  removed; ruppeiner's drawing builds `cost_quadrics` and draws them with `numga.render.quadrics` through a camera.
- `arrows`: tip at fixed pixel length, pin by `along.dual().norm()` in the picture plane, head by
  `diagram.lengths(along)` (root of the squared pixel readings). Same.
- `areas` (polygons) → `area(points, topology)` / `between(curve, feet)` (a triangulated `Simplicial.grid((2, n))`
  strip).
- Port (`examples/numga/src/shared/thermodynamics_charts.rs`): its own `level_lines`/`chain` (marching squares, the
  port's stand-in for contourpy), `tangent_points`, `relaxing`, `thermal`, `gas_points`, `gas_lines`, the apparatus.
  Nothing to follow.
- Features: `numga.render` (`Camera`, `contours`, `simplices`, `quadrics`, `solids`), `Simplicial.grid`,
  `Simplicial.chains`, `.subset`.

## thermodynamics/ruppeiner  (F C)
- F, same numbers (by hand, F = -c T ln T - T ln(V - b) - a/V): head `metric` uses `thermal = c / T^2`
  (= -F_TT / T) and `mechanical = 1/(V - b)^2 - 2a/(T V^3)` (= F_VV / T); the map is the same
  `t * thermal * temperature + v * mechanical * volume` of kind `Potential+ <- State-`. `thermodynamic_curvature` uses
  `slope = 2a/(T^2 V^3)`, `slope_change = -4a/(T^3 V^3)`, `area_change = -2 thermal/T * mechanical + thermal * slope`
  in the same final formula. All correct derivatives of the pin's quantities.
- `core.helmholtz_energy` removed (nothing differentiates it any more). `volume_exclusion` → `exclusion`,
  `heat_capacity` → `capacity` (argument names), `Gradient` → `Potential`, `approach` → `cooling_path`,
  `render.scaling` → `render.draw_scaling`.
- Scenario unchanged: `attraction, exclusion, capacity = 9/8, 1/3, 1.5`, 96 frames from 1.8 to 1.02, 100 offsets
  geomspace(0.002, 0.8).
- C: removed `test_metric_matches_heat_capacity_and_pressure_response` (thermal = 1.5/T^2, mechanical = -p_V/T > 0,
  cross = 0; atol 1e-11), `test_curvature_matches_independent_closed_expression_and_flat_limit` (closed expression
  rtol 1e-8 atol 1e-10; zero for the ideal gas; `|R * 3 (T-1)^2 - 1| < 0.01` at T = 1.002),
  `test_spinodal_is_where_the_mechanical_cost_vanishes_and_frames_are_drawn` (1e-11). Head
  `test_fluctuations_run_and_draw` asserts nothing. `scenarios.main()` (not run by pytest): thermal entry =
  `capacity / T^2` to 1e-12 on the 96 path states; cross entry `(metric(t*) & v*)` = 0 to 1e-12;
  `|curvature(offset 0.002) * 3 * 0.002^2 - 1| < 0.01`.
- Port (`thermodynamics_ruppeiner.rs`): `gax::jet::{gradient, hessian}`; tests `metric_matches_heat_capacity_and_
  pressure_response` (1e-11), `curvature_matches_independent_closed_expression_and_flat_limit` (1e-8 / 1e-10, 0.01),
  `spinodal_is_where_the_mechanical_cost_vanishes` (1e-11) present. Nothing to do.
- Features: none.

## thermodynamics/state_space  (F C)
- F, same numbers: pin `response` = `derivative(energy)` and `derivative(derivative(energy))` (JAX), returning
  `T = dU(s.dual())`, `p = -dU(v.dual())` and the two maps `hessian(s.dual())`, `-hessian(v.dual())` of kind
  `Scalar+ <- State-`. Head `response` writes them out: `T = U/c`, `p = T/V`,
  `temperature_slope = (T/c) (s - v/V)`, `pressure_slope = (p/c) s - p (1 + 1/c)/V v`, of kind `Vector+`
  ("Potential"), read on a state step by `slope & step`. By hand (U = c exp((S - ln V)/c)): dT = dU/c =
  (T/c)(dS - dV/V); dp = dT/V - T dV/V^2 = (p/c) dS - p(1+1/c)/V dV. Identical quantities; only the kind changed
  (map → covector element).
- F, same numbers except possibly a sign I could not confirm without running numga: pin `heating_direction`
  stacks `[dT, constraint]` into a field of readings and `solve`s for `[1, 0]`. Head:
  `direction = constraint / (temperature_slope ^ constraint).dual()` (a `Vector+` divided by the "intrinsic scalar"
  `(..).dual()` gives a `State-`: the orientation-typed division is the new library reading). Up to sign this is
  the same vector (c & c-as-state = 0, dT & it = 1). Unsure of the sign of the dual convention; note the states are
  insensitive to it (the step is `direction * heat / capacity` and `capacity = T (s & direction)` flips with it),
  only the yielded `directions` (drawn arrows) would flip.
- Constraint for the latched cylinder: pin `core.volume` (the map `v & State`), head the element `mv.v`. Same.
- Renames: `held` → `constraints`, `heated` → `heating_step`; `core.entropy`/`core.volume` (maps) are gone, spelled
  `mv.s & state`, `mv.v & state` inline. No `jax.jit`. `NumpyContext` instead of `JaxContext`.
- C: `test_energy_derivatives_and_constrained_heat_capacities` (T = U/c, pV = T, Maxwell relation, dT(direction) = 1,
  constraint(direction) = 0, capacities `[c, c+1]`, all atol 1e-12) and
  `test_equal_heating_conserves_energy_under_both_constraints` (energy + work = 2.4 rtol 1e-3, V_end = 1 atol 1e-12,
  p_end = 1 rtol 1e-3, T_end = [2.6, 1.96] rtol 1e-3, 48 steps) are both removed. Head has one test,
  `test_heating_runs_and_draws`: `equal_heating(2.4, 1)` and one frame, no assertion.
- Scenario unchanged: `thermal_capacity = 1.5`, total heat 2.4, 97 steps, 40 ms.
- Port (`thermodynamics_state_space.rs`): jets (`gax::jet::hessian`), `readings.solve(s())`, both tests present with
  the pin's tolerances. Nothing to do; the port's checks are now stronger than upstream's.
- Features: orientation-typed quotient (covector / intrinsic scalar → intrinsic state step); no JAX.

## Closing list

### Library features new at the head (units that use each)

- `numga.topology.Simplicial` and the stock shapes of `examples/util/shapes.py` in place of the examples' own `Mesh`:
  16 of the 19 surfaces units (k_surfaces, skinning and surface_curvature never had a mesh class) (`shapes.sphere`: connections, dirac_waves, spin_transformations; `shapes.surface`:
  developability, qem, spin_transformations; `shapes.convex_boundary`: koebe, weighted_dual; `shapes.hexagonal_disk`:
  dirac_kahler, regge_calculus, whitney_forms; `shapes.triangular_disk`: frame_fields, minimal_surfaces;
  `shapes.torus`: connections; `shapes.delaunay`: dirac_kahler, reciprocal, and behind the disks). heat_cycles uses a
  `Simplicial.loops([4])` complex for the four strokes (`around.d[0]`, `incidence[1, 0][0]`, `reading`).
- `Simplicial.grid`: motor_loop. `loop_subdivided` / `Subdivided` (Loop's rule in the library): motor_loop,
  projective_loop. `Simplicial.chains(..).product(Simplicial.loops(..))`: developability's cylinder.
- `X.adjugate()` as the transpose of scalar sparse operators (pin `~X`; `~` stays for multivector-valued ones such as
  `~dirac`): arap, developability, dirac_waves, koebe, projective_loop, qem, reciprocal, spin_transformations,
  weighted_dual, connections, frame_fields, minimal_surfaces (and the three units of the next item).
- The new `adjugate` reading (extrinsic factor first; positive pulled-back forms in even dimensions): dirac_kahler,
  regge_calculus, whitney_forms (signs moved), connections (Laplacian as `Plane+ <- Point-`, same solutions).
- `antinorm`: arap, k_surfaces, qem, reciprocal, weighted_dual, connections, regge_calculus, whitney_forms.
- `topology.off[n, m]` / `topology.on[n, m]` / `topology.complements[n, m]` (the vertices off, on and complementary to
  each sub-simplex): reciprocal, weighted_dual (`off[2, 0]`), whitney_forms (all three).
- `topology.interior[k]` / `exterior[k]`: frame_fields, minimal_surfaces, reciprocal, regge_calculus, weighted_dual,
  whitney_forms. `topology.reading(indices, k)` with the dimension explicit: those six and connections, dirac_kahler,
  qem, heat_cycles. `topology.facet_opposites`: reciprocal, weighted_dual.
- `topology.dual`: koebe. `Sparse.selection`: koebe, qem, connections. `derive.flipped_orientation`: koebe, connections.
- `derive.within(..)` (a part of the algebra narrowing a type): qem (`within(VGA3D)`), minimal_surfaces and
  frame_fields (`within(Algebra("x+y+"))`). `derive.dual`, `is_closed` / `is_manifold` / `euler_characteristic`,
  `.subset`: qem.
- Orientation-typed covectors and intrinsic scalars: derivatives as `Vector+` elements paired by `&`, a quotient
  `constraint / (slope ^ constraint).dual()`, `.retyped(State)` (property_charts): state_space, property_charts; closed-form covectors
  in contact_geometry, heat_cycles, phase_change, ruppeiner; the wedge of two covectors as the two-form of a
  circulation (`dT ^ s`, `dp ^ v`): heat_cycles.
- `|` and `&` on intrinsic points in place of `dual_inverse` / `commutator` / `dot` spellings: spin_transformations,
  reciprocal, connections, minimal_surfaces (`gradients & turned_sides`), regge_calculus.
- Fields of maps applied to sparse maps without `spdiag`: dirac_kahler, regge_calculus, whitney_forms, frame_fields.
- PGA3D joins as evaluation of Whitney forms (`functools.reduce(and_, ..)` over selection maps): whitney_forms.
- `dual_inverse` of the unit patch as a turning plane carried by the reference mesh; a reflection `mv.x >> field` in a
  test: regge_calculus.
- `materialize` + `jax.lax.scan` in strides (the one remaining JAX use in the group): developability.
- `numga.render` (Camera, GPU contours `Levels`, quadric marks) in place of `contourpy` polylines: thermodynamics/rendering.
- `.sites.mean()` / `.sites.sum()` for centring and totals: arap, connections, dirac_kahler, dirac_waves, frame_fields,
  koebe, minimal_surfaces, regge_calculus, spin_transformations, whitney_forms.

### Surprising

- thermodynamics pytest is assertion-free for seven of the eight math units (state_space, contact_geometry,
  entropy_production, generic, heat_cycles, phase_change, ruppeiner): one "the scenes run and draw" test each. Their
  facts live in `scenarios.main()` at looser tolerances or nowhere (state_space, heat_cycles, phase_change: no math
  check at all at the head). `surfaces/reciprocal` likewise in pytest (6 asserts → 0; its checks are in `main()`).
  For the three units without any check, the Rust ports are now the only place where the claims are tested.
- regge_calculus: the corner rotors and angle defects changed convention (they turn in each reference face's own
  plane). The head's new mirror-covariance test (1e-10) would fail with the pin's formulation, and with the port's
  (`regge.rs::corner_rotors` l.92 is always `+e12`).
- whitney_forms: the tetrahedral forms moved from VGA3D to PGA3D (planes, lines, points evaluated by joins); the
  scenario's namesake contrast, the negative circumcentric cotangent weight on the obtuse diamond (`< -1.0`), is no
  longer asserted anywhere.
- The `adjugate` reading changed under the examples (see the cross-unit facts): explicit minus signs moved in
  dirac_kahler, regge_calculus and whitney_forms. If gax's adjugate ever takes the head's reading, those three ports
  change sign in the same places.
- connections: `sphere_corners = [[9, 10], [9], [9, 4, 8, 3]]` kept the pin's vertex indices, but on `shapes.sphere`
  vertices 9 and 10 are no longer antipodal (and 4, 8, 3 are other points): the drawn singularity layouts changed
  silently. The checks that survive do not depend on it; the port's scene is the pin's.
- qem: the head dropped the pin's guard `raise ValueError("No legal contraction remains")`; when no legal collapse is
  left, `while F > target` does not end. An upstream regression.
- koebe: the head's only test takes its "boosted" frame from `boost_states(.., 2)`, whose two angles are 0 and pi:
  `sin^2 = 0`, the identity boost. The claim "circles stay unit and tangent under boosts" is not tested by it.
- property_charts: a vacuous assert, `not np.shares_memory(directions.kernel, np.empty(0))`.
- heat_cycles: `cycle(n)` returns the 4n stroke-start states and per-step heat and work (pin: cumulative sums with the
  first state repeated at the end). Anything indexing the pin's arrays (the port's Carnot test does) reads other
  entries if the port follows.
- regge_calculus and whitney_forms lost the streamfunction (the second Poisson solve); it is port-only now.
  regge_calculus's `edge_stretches` `[1.45, 0.65, 1.25]` → `[1.25, 0.65, 1.45]` looks like a scenario change and is
  not: the edges are now listed in stored order instead of facing-corner order.
- Claims dropped with their tests and not kept in `main()`: arap's equivariance under a rigid turn; developability's
  finite-difference gradient on the bunny; spin_transformations' refinement convergence (0.6); weighted_dual's
  "points keep their directions" (1e-12); minimal_surfaces' three
  area-gradient identities (1e-13) and the Bonnet normals against the exact helicoid (5e-4, replaced by 5e-2 against
  the recovered one); frame_fields' Darboux identity is read on one probe direction only; regge_calculus' Euclidean
  case, centre curvature estimate (rtol 4.5e-2), conformal invariance and cotangent equivalence; connections'
  random-extra-turn holonomy.
- Unsure, not decidable without running numga: (1) spin_transformations `unit_volume`, pin `antipseudoscalar([1])`,
  head `mv.xyz.dual()`: the same sign only if the dual of the unit pseudoscalar is +1 of the intrinsic scalar; it
  carries a sign in the residual. (2) arap and others, `mv.vector(coords).dual()` for the pin's `antivector(coords)`:
  equal if the antivector kernel is ordered as the duals of x, y, z. (3) surface_curvature relies on `&` of a point and
  a plane anticommuting in PGA3D (true in 4D for grades 3 and 1); pytest is sign-blind there, `main()`'s tip check is
  not. (4) connections: the sign of the spanning-tree seed and of the stripe phase, and the eigenvector scale, on the
  renumbered sphere; cocircular ties in `shapes.delaunay` for the disks.
- Unused leftovers at the head: arap's `global_vertices`; contact_geometry's `enthalpy`.
