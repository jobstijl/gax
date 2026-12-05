# Derivatives in the numga ports and in numga: a survey (Phase 15, WP1)

The evidence behind ADR-066 (`docs/design.md`): every derivative the 166 ports of
`examples/numga` take, with jets or by hand, and every caller of numga's `derivative` at the
pinned revision `35797de` and at its head on 2026-12-01 (`6e6dbaa`), with what upstream changed
in its pairings in between. Read from the sources on 2026-12-04, the ports at `929c20b`; no
numga code was run. Counts of kernel calls are read off the code, not measured.

Part 1 is the ports, part 2 is numga.

Since the survey (WP5, the commits `8a3a9ca` to `521f7f7`): J16 and J17 (the hanging chain) are
`field::gradient_of_sum` and `hessian_of_sum`, with the whole energy kept as a test's
reference; H1 (koebe's Jacobian) is `field::jacobian_of_terms`; S1 (freeform's L-BFGS) is
`gax::minimize::Lbfgs`; freeform and `geometry_camera_fit` each gained a test that takes the
gradient by `gax::tape`. The tables below are as surveyed.

# Part 1. The ports

Scope: `examples/numga/src/bin/` (166 ports, 306 `.rs` files with the library modules), `examples/numga/src/shared/`, and the helper modules of `examples/numga/src/`. Read-only; nothing was built or run. Branch `phase-15` at `929c20b`.

Paths below are relative to `examples/numga/src/bin/` unless they start with `shared/` or `src/`.

## How to read the tables

- **In / Out**: scalar degrees of freedom of the differentiated function's input and output.
- **Kernels**: rough count of gax kernel calls (products, pairings, sandwiches, exp/log, small solves) on the differentiated path for one evaluation of the function. Order of magnitude only; "≈" marks a count I estimated from the code and did not measure.
- **Class**
  - 1: a function of one small kind or a few loose parameters. Forward mode wins.
  - 2: a sum of local terms over a field (springs, triangles, per-edge or per-face terms, residual fields with a sparse Jacobian).
  - 3: many inputs behind a deep chain (time steps, a joint chain, a solver inside the function).
  - Rule used where two fit: a solver or chain inside a function of a handful of inputs stays class 1 (forward still wins); class 3 needs many inputs as well. The note column says when an entry has the other shape too.
- "(test)" means the call is inside `#[cfg(test)]` or a `tests.rs`.

## Findings that matter for the design

1. **No port uses `gax::calculus` (`nabla`, `divergence`, `curl`, `laplacian`), `jet::variables`, `jet::derivative`, or `Jet<…>` by name.** Jets enter through `jet::gradient`, `jet::hessian`, `jet::jacobian`, `gradient_array`, `jacobian_array`, three hand-seeded `Dual`s, and `field::gradient` / `field::hessian`.
2. **Jets are used almost only on tiny inputs.** 24 of the 42 jet entries are class 1 with at most 6 inputs; 21 of those are the thermodynamics ports with 1 to 5 inputs.
3. **The large class-2 problems are all written by hand.** `surfaces_developability` (10,455 inputs), `mechanics_shells` (≈1,100), `quantum_superconductivity` (720), `mechanics_freeform` (108 inputs, 1,600 samples), `geometry_odometry` (108), `surfaces_koebe` (128). The largest class-2 problem taken with jets is `mechanics_hanging_chain` (62 inputs).
4. **One port already carries a local version of the assembly of WP2.** `electromagnetism_electrostriction/lattice.rs` has a private `Assembly` (`site`, `difference`, `couple`, `finish`) that adds per-term `jet::hessian` results into a gradient field and a sparse curvature. Its header gives the reason: `field::hessian` through the solve costs about 60 ms per Newton step, the hand chain rule about 0.6 ms.
5. **Class 3 is nearly absent.** No port differentiates through a time-stepping loop. The only many-input cases with a solver or chain inside are the electrostriction energy through its dipole solve (38 inputs; `field::hessian` in tests, by hand at run time) and a 9-step costate sweep in a `mechanics_riccati` test (27 inputs, linear dynamics).
6. **Only two headers name JAX upstream**: `geometry_camera_fit` (reverse mode; 6 inputs here, forward jets) and `electromagnetism_electrostriction` (second derivatives with the solve inside).
7. **Finite differences are never the working derivative.** All 32 uses are checks, 30 of them in tests. The two at run time are an assert in `mechanics_robot_arm::statics` and image-space differences for drawing contour lines in `geometry_surface_curvature`.
8. **One local L-BFGS** (`mechanics_freeform/numerics.rs`), plus 15 Newton-type loops (5 Newton, 8 Gauss–Newton or least squares on a Jacobian, 2 scalar Newton), 2 gradient descents and 1 log-barrier interior-point solver. See the last table.

## Table J: derivatives taken with gax's jets (42 entries, 16 files, 15 ports)

| # | File : line, function | What is differentiated | In | Out | Kernels per evaluation | Method today | Class | Note |
|---|---|---|---|---|---|---|---|---|
| J1 | `electromagnetism_electrostriction/lattice.rs:162` `Lattice::elastic_terms` | one bond's stretch energy, by its link vector | 2 (a VGA2D vector) | 1 | ≈3 | `jet::hessian` (second order) | 2 | called for 42 bonds per Newton step; results assembled by hand (H2) |
| J2 | `…/lattice.rs:244` `held_dipole_terms` | one dipole pair's energy, by the separation, dipoles held | 2 | 1 | ≈8 | `jet::hessian` (second order) | 2 | all pairs: 171 for 19 particles; assembled by hand (H2) |
| J3 | `…/lattice.rs:201` `Lattice::response_change` | the response's image of the dipoles, by one site's position | 2 per call, 19 calls (38 in all) | 38 | ≈2,000 (361 dipole-field cells × ≈6, plus one field-map apply) | hand-seeded `Dual<f64, 2>` (first order) | 2 | one Jacobian column pair per site; feeds H3 |
| J4 | `…/tests.rs:80` `through_the_solve` (test) | total energy, elastic plus electrical, with the sparse direct solve for the dipoles inside | 38 (19 sites × 2) | 1 | ≈2,500 plus a 38×38 LU (stored sparse, but every pair of dipoles is coupled: dense) | `field::hessian`, 190 evaluations of all of it on second-order jets | 3 | the header's 60 ms case; class-2 terms around the solve |
| J5 | `…/tests.rs:136` (test) | held electrical energy, by the dipoles | 38 | 1 | ≈2,000 | `field::gradient` | 2 | dense pair coupling, quadratic |
| J6 | `…/tests.rs:238` (test) | response's image of the dipoles, along one displacement field | 38 (one direction) | 38 | ≈2,000 | hand-seeded `Dual<f64, 1>` (first order, a JVP) | 2 | |
| J7 | `…/tests.rs:271` (test) | total energy through the solve | 38 | 1 | ≈2,500 plus LU | `field::gradient` | 3 | |
| J8 | `…/tests.rs:272` (test) | elastic plus held-dipole energy, no solve | 38 | 1 | ≈2,500 | `field::gradient` | 2 | |
| J9 | `…/tests.rs:279` (test) | total energy through the solve | 38 | 1 | ≈2,500 plus LU | `field::hessian` | 3 | |
| J10 | `…/tests.rs:280` (test) | elastic plus held-dipole energy, no solve | 38 | 1 | ≈2,500 | `field::hessian` | 2 | |
| J11 | `…/tests.rs:348` (test) | total energy through the solve, at numga's equilibrium | 38 | 1 | ≈2,500 plus LU | `field::gradient` | 3 | |
| J12 | `geometry_camera_fit.rs:78` `misfit_and_gradient` | mean squared image misfit, by the rig's generator, through `exp`, sandwiches, the bound camera map and unitization | 6 (a PGA3D bivector) | 1 | ≈150 (1 exp, then 30 points × ≈5) | `jet::gradient` (first order) | 1 | 601 calls (600 descent steps). Upstream: JAX reverse mode |
| J13 | `geometry_multiview.rs:1449` (test) | point-free cone misfit of two free cameras, over `SiteField<Line, 2>` | 12 (2 PGA3D twists) | 1 | ≈100 (2 exp, then per landmark 3 conjugated quadrics, a 4×4 solve, 2 pairings) | `jet::hessian` (second order) | 2 | sum over landmarks, each couples both cameras |
| J14 | `geometry_multiview.rs:1474` (test) | the same misfit, by 12 loose coefficients | 12 | 1 | ≈100 | `gradient_array` with `Dual<f64, 12>` (first order) | 2 | reference for J13 |
| J15 | `geometry_multiview.rs:1481` (test) | the same misfit, 12×12 Hessian | 12 | 12×12 | ≈100 | `jacobian_array` of `gradient_array`, `Dual<Dual<f64, 12>, 12>` (second order, nested) | 2 | needs a 256 MiB thread stack |
| J16 | `mechanics_hanging_chain.rs:135` `unbalanced` | spring energy less the weight's work, over the bead field | 62 (31 beads × 2) | 1 | ≈100 (32 links, 31 work pairings) | `field::gradient` | 2 | |
| J17 | `mechanics_hanging_chain.rs:142` `newton` | the same energy | 62 | 1 | ≈100 | `field::hessian` | 2 | 8 Newton steps; numga keeps the 62×62 dense; the port gets the block-tridiagonal map, from 496 evaluations of the whole energy |
| J18 | `mechanics_modal_xpbd/derived.rs:47` `coupling` (rigid cells) | a constraint side's world anchor, by its body's twist at zero | 3 (a PGA2D twist) | 2 | ≈4 (exp, product, sandwich) | `jet::jacobian` (first order) | 2 | one cell per constraint side, placed in a `SparseMap` by `per_side`; used by a test, the run uses H32 |
| J19 | `mechanics_modal_xpbd/derived.rs:57` `coupling` (modal cells) | the same anchor, by one mode's amplitude | 1 | 2 | ≈4 | `jet::jacobian` (first order) | 2 | 8 modes per body |
| J20 | `optics_specular_caustics.rs:115` `landing_and_derivative` | where a refracted ray lands, by the place on the water | 2 | 2 | ≈25 (4 waves, normalize, Snell, intersection) | `jet::jacobian` (first order) | 1 | 192² = 36,864 calls per frame, 126 frames; also 3×3 Newton calls in `three_paths` |
| J21 | `surfaces_koebe.rs:210` `centre` | imbalance `Σ ln(−x̂·p)` of the touching points about a centre | 3 (a VGA3D vector) | 1 | ≈100 (90 points × pairing and log) | `jet::hessian` (second order) | 1 | at most 40 damped Newton steps. Upstream: scipy BFGS |
| J22 | `thermodynamics_contact_geometry.rs:140` `equilibrium` | ideal gas energy, by entropy and volume | 2 | 1 | ≈5 | `jet::gradient` (first order), generic in `T` | 1 | nests under J23 |
| J23 | `thermodynamics_contact_geometry.rs:219` `section` | the equilibrium embedding (which contains J22) | 2 | 5 | ≈15 | `jet::jacobian` over `jet::gradient` (second order, nested) | 1 | |
| J24 | `thermodynamics_contact_geometry.rs:221` `section` | the Legendre change `helmholtz` on the 5-dimensional space | 5 | 5 | ≈10 | `jet::jacobian` (first order) | 1 | |
| J25 | `thermodynamics_contact_geometry.rs:477` (test) | the equilibrium embedding | 2 | 5 | ≈15 | `jet::jacobian` over `jet::gradient` (second order, nested) | 1 | |
| J26 | `thermodynamics_contact_geometry.rs:512` (test, macro `preserves!`) | `helmholtz` and `enthalpy` | 5 | 5 | ≈10 | `jet::jacobian` (first order) | 1 | |
| J27 | `thermodynamics_entropy_production.rs:174` `slope_along_transfer` | total entropy of two bodies | 2 | 1 | ≈4 | `jet::gradient` (first order) | 1 | |
| J28 | `thermodynamics_entropy_production.rs:418` (test) | the same entropy | 2 | 1 | ≈4 | `jet::gradient` (first order) | 1 | checks the hand gradient H30 |
| J29 | `thermodynamics_generic.rs:564` (test) | oscillator's total energy | 3 | 1 | ≈6 | `jet::gradient` (first order) | 1 | checks the hand gradient H29 |
| J30 | `thermodynamics_heat_cycles.rs:94` `differential` | ideal gas energy | 2 | 1 | ≈4 | `jet::gradient` (first order) | 1 | |
| J31 | `thermodynamics_heat_cycles.rs:109` `circulations` | the same energy | 2 | 1 | ≈4 | `jet::hessian` (second order) | 1 | reached from tests only |
| J32 | `thermodynamics_heat_cycles.rs:153` `cycle` | a stroke's state, by its fraction | 1 | 2 | ≈4 | `jet::jacobian` on a `Scalar` (first order) | 1 | 4 strokes × 28 steps |
| J33 | `thermodynamics_phase_change/coexistence.rs:83` `Fluid::volume_at` | an isobar's gap to a temperature, by the volume | 1 | 1 | ≈3 | `jet::jacobian` on a `Scalar` (first order) | 1 | scalar Newton, 8 steps |
| J34 | `thermodynamics_phase_change/coexistence.rs:114` `Fluid::coexistence` | pressure and chemical-potential mismatch of the two phases | 2 | 2 | ≈8 | `jet::jacobian` (first order) | 1 | Newton, 8 steps |
| J35 | `thermodynamics_property_charts.rs:204` `conditioning` | relative humidity, by temperature and water content | 2 | 1 | ≈5 | `jet::gradient` (first order) | 1 | |
| J36 | `thermodynamics_property_charts.rs:529` (test) | the same | 2 | 1 | ≈5 | `jet::gradient` (first order) | 1 | |
| J37 | `thermodynamics_ruppeiner.rs:102` `Fluid::entries` | van der Waals Helmholtz energy | 2 | 1 | ≈5 | `jet::hessian` (second order), generic in `T` | 1 | nests under J38, J39 |
| J38 | `thermodynamics_ruppeiner.rs:125` `Fluid::curvature` | the metric's mechanical entry (itself J37) | 2 | 1 | ≈10 | `jet::hessian` of a `jet::hessian` (fourth order, nested) | 1 | evaluated over a grid for level lines |
| J39 | `thermodynamics_ruppeiner.rs:131` `Fluid::curvature` | product of the two metric entries (each J37) | 2 | 1 | ≈10 | `jet::gradient` of a `jet::hessian` (third order, nested) | 1 | |
| J40 | `thermodynamics_ruppeiner.rs:371` `isotherms` | van der Waals pressure | 2 | 1 | ≈4 | `jet::gradient` (first order) | 1 | |
| J41 | `thermodynamics_ruppeiner.rs:451` (test) | the same pressure | 2 | 1 | ≈4 | `jet::gradient` (first order) | 1 | |
| J42 | `thermodynamics_state_space.rs:74` `response` | ideal gas energy | 2 | 1 | ≈4 | `jet::hessian` (second order) | 1 | |

### Exact recount of jet use

| Function | Call sites | Files |
|---|---|---|
| `jet::gradient` | 11 | 7: `geometry_camera_fit`, `thermodynamics_contact_geometry`, `_entropy_production`, `_generic`, `_heat_cycles`, `_property_charts`, `_ruppeiner` |
| `jet::hessian` | 8 | 6: `electromagnetism_electrostriction/lattice`, `geometry_multiview`, `surfaces_koebe`, `thermodynamics_heat_cycles`, `_ruppeiner`, `_state_space` |
| `jet::jacobian` | 10 | 5: `mechanics_modal_xpbd/derived`, `optics_specular_caustics`, `thermodynamics_contact_geometry`, `_heat_cycles`, `thermodynamics_phase_change/coexistence` |
| `jet::gradient_array` | 2 | 1: `geometry_multiview` (test) |
| `jet::jacobian_array` | 1 | 1: `geometry_multiview` (test) |
| `Dual` seeded by hand | 3 | 3: `electrostriction/lattice` (`Dual<f64, 2>`), `electrostriction/tests` (`Dual<f64, 1>`), `geometry_multiview` (`Dual<f64, 12>` and nested) |
| `field::gradient` | 5 | 2: `mechanics_hanging_chain`, `electrostriction/tests` |
| `field::hessian` | 4 | 2: `mechanics_hanging_chain`, `electrostriction/tests` |
| `calculus::{nabla, divergence, curl, laplacian}`, `jet::variables`, `jet::derivative`, `Jet<…>` by name | 0 | 0 |

Against the first grep of the brief (27 files with jets, about 16 calling a `gradient`, 8 a `hessian`, 6 a `jacobian`, 3 the field versions):

- **Files using jets in code: 16**, in 15 ports. Two more mention them in doc comments only (`electromagnetism_electrostriction/main.rs`, `thermodynamics_phase_change/main.rs`), which gives 18. The rest of the 27 are files where `gradient`, `Jacobian` or `derivative` names a hand-written function, a DEC operator or a velocity gradient.
- **A gradient with jets: 10 files** (7 `jet::gradient`, 2 `field::gradient`, 1 `gradient_array`).
- **A Hessian with jets: 8 files** (6 `jet::hessian`, 2 `field::hessian`). Matches.
- **A Jacobian with jets: 6 files** (5 `jet::jacobian`, 1 `jacobian_array`). Matches.
- **Field versions: 2 files in code**, 3 with the doc mention in `electrostriction/main.rs`.

The 16 files:

1. `electromagnetism_electrostriction/lattice.rs`
2. `electromagnetism_electrostriction/tests.rs`
3. `geometry_camera_fit.rs`
4. `geometry_multiview.rs` (test only)
5. `mechanics_hanging_chain.rs`
6. `mechanics_modal_xpbd/derived.rs`
7. `optics_specular_caustics.rs`
8. `surfaces_koebe.rs`
9. `thermodynamics_contact_geometry.rs`
10. `thermodynamics_entropy_production.rs`
11. `thermodynamics_generic.rs` (test only)
12. `thermodynamics_heat_cycles.rs`
13. `thermodynamics_phase_change/coexistence.rs`
14. `thermodynamics_property_charts.rs`
15. `thermodynamics_ruppeiner.rs`
16. `thermodynamics_state_space.rs`

## Table H: derivatives written by hand (39 entries)

"Open slot" means the derivative is built as a gax linear map with a slot left open, most often `x.commutator(Twist::slot())` for the motion of `x` under a twist.

| # | File : line, function | What is differentiated | In | Out | Kernels per evaluation | How it is written | Class | Note |
|---|---|---|---|---|---|---|---|---|
| H1 | `surfaces_koebe.rs:159` `Equations::jacobian` (used by `koebe`, :173) | residuals `c_a·c_b − target` of the circle equations | 128 (32 circles × 4) | 122 (32 unit + 90 touching) | ≈370 (122 inner products, 244 slot forms) | open slot `c \| Circle::slot()`, a `SparseMap` of forms | 2 | bilinear residual, so exact. Upstream: scipy `least_squares` |
| H2 | `electromagnetism_electrostriction/lattice.rs:258` `Assembly` (`site`, `difference`, `couple`, `finish`), driven by `Lattice::derivatives` (:144) | sum of bond, tether and pair terms into a gradient field and a sparse curvature | 38 | 1 | 42 bond jets + 171 pair jets (J1, J2) + 19 tether forms | chain rule by hand over per-term `jet::hessian`s; a term of `x_i − x_j` is carried to both sites with signs | 2 | this is WP2's assembly, written locally |
| H3 | `…/lattice.rs:175` `Lattice::readjustment_terms` | the softening `−Jᵀ R⁻¹ J` as the dipoles readjust: the implicit derivative through the dipole solve | 38 | 38×38 block | 19 calls of J3, one LU factor, 38 LU solves, 19² × 4 dots | by hand, implicit-function rule around one factorization | 3 | replaces J4 at run time: 0.6 ms against 60 ms |
| H4 | `mechanics_freeform/freeform.rs:307` `Body::potential` | Neo-Hookean energy, base clamp and load of the sampled solid, by the control displacements; returns energy and forces | 108 (36 controls × 3; 4 corners × 9 modes) | 1 | ≈10⁵ (1,600 samples × ≈60: deformation fold over the sample's controls, `constitutive`, one stress apply per control) | by hand: per-sample stress, collected onto the controls through the feature gradients and the sampling's adjugate; bands of 64 samples over the cores | 2 | each sample depends on all its controls, so the coupling is dense in the reduced coordinates. Called at least once per L-BFGS iteration (more when the line search backtracks), at most 30 iterations per step, 200 steps |
| H5 | `mechanics_freeform/freeform.rs:228` `constitutive` | stable Neo-Hookean energy density, by the local deformation map | 9 (a map on directions) | 1 | ≈8 (det, metric, contract, adjoint, adjugate, outermorphism) | by hand: `adjoint().adjugate() μ + cofactor (λ+μ)(J − target)` | 1 | inner kernel of H4 |
| H6 | `mechanics_freeform/freeform.rs:81` `kernels` | corrected Gaussian weights of 96 centres, by the query point, through the 4×4 moment solve | 3 | 96 | ≈400 (96 × 4, two small solves) | by hand: product rule and the differentiated moment equation, open slot | 1 | setup only: 1,600 samples plus the surface vertices |
| H7 | `surfaces_developability.rs:122` `gradient` (with `stiffness`, :165) | sum over vertices of the least eigenvalue of the normals' spread, least direction held fixed | 10,455 (3,485 vertices × 3) | 1 | ≈2·10⁵ (6,966 faces × ≈25, 3,485 3×3 `eigh`) | by hand: turning of each normal plus opening of each corner angle, per face | 2 | 600 descent steps. The largest input count in the ports |
| H8 | `geometry_multiview.rs:150` `step_motors`, `:178` `camera_curvature` (loop `align`, :201) | cone cost, by each camera's pose twist, points held | 3 per camera in PGA2D, 6 in PGA3D; 3 cameras | 1 | ≈100 (6 landmarks × 3 cameras × ≈6) | open slot `motion(local) = −Twist::slot().commutator(local)`; gradient and Gauss–Newton curvature as forms on twists | 2 | block per camera; points re-triangulated between steps |
| H9 | `geometry_multiview.rs:279` `align_jointly` | cone cost, by all cameras' twists, points eliminated by a Schur complement | 9 (3 × 3) in the plane, 18 in space | 1 | ≈300 (per landmark a small solve and N² block updates) | by hand: per-landmark point curvature solved against the cross curvature; form over `Sites<Twist, N>` | 2 | bundle adjustment: sparse coupling through shared points, a small solve per term |
| H10 | `geometry_multiview.rs:454` `align_rays_to_splats` | least value of the other cameras' splat along each sight line, by the camera's twist | 3 per camera | 1 | ≈450 (6 × 3 × ≈25) | by hand: product rule on the polar's meet (`polar_motion`, `ray_motion`) | 2 | slope and curvature both by hand |
| H11 | `geometry_epipolar.rs:164` `step` | epipolar residuals `(r₁ ∧ (M r₂ M⁻¹))*`, by the relative motor's twist | 6 (5 observable) | 22 (one per landmark: 8 wall corners, 2 roof, 12 ground markers) | ≈90 (≈4 per ray pair) | open slot `Line::slot().commutator(moved)`, a form on twists | 1 | 4 Gauss–Newton steps |
| H12 | `geometry_odometry.rs:161` `Problem::gradient`, `:144` `pull`, `:180` `curvature`, `:189` `curvature_alone` | half the squared mismatches `2 log(reading⁻¹ · relative)` of every reading and anchor, by every pose's right twist | 108 in the plane (36 poses × 3), 42 in space (7 × 6) | 1 | ≈250 (37 readings × ≈6: inverse, products, log, weight, sandwich) | by hand: mismatch pulled to head and tail (`relative >> weighted`); Gauss–Newton curvature applied matrix-free | 2 | pose graph: each reading couples two poses. Checked by F8 |
| H13 | `relativity_gps.rs:181` `intervals` (used by `locate`, :212) | each signal's interval `receiver ∨ cone(receiver)`, by the reception event | 4 | 6 (satellites) | ≈20 | quadric polarity: the readout is twice the cone's tangent plane | 1 | exact; checked by F20 |
| H14 | `mechanics_robot_arm.rs:65` `inverse_kinematics`, `:44` `mechanics` | tip position of a three-joint arm, by the joint angles | 3 | 3 | ≈10 (3 exp, 3 sandwiches, 3 commutators) | carried axes: column k is `tip.commutator(frames[k] >> axis[k])` | 1 | has the class-3 shape (a joint chain) at toy size |
| H15 | `fluids_floating/hydro.rs:138` `buoyancy` (the `growth` it returns), used by `afloat` (:150) | the water's push on the hull, by the surface's height | 1 | 1 | hull triangles × ≈4 | by hand: `Σ l · fluid_weight` over the pressed triangles | 1 | scalar Newton, 6 steps cold, 1 warm |
| H16 | `electromagnetism_moving_charge.rs:134` `potential_gradient`, `:143` `field_gradient` | a boosted soft charge's potential and field, by the event | 4 | 4 and 6 | ≈8 | closed form with an open slot, boost sandwiched around the rest-frame map | 1 | evaluated per pixel; checked by F18 |
| H17 | `electromagnetism_moving_charge.rs:225` `orbit_potential_gradient` (with `retarded`, :200) | Liénard–Wiechert potential of a circling charge, by the event, through the retarded time | 4 | 4 | ≈20, plus 12 scalar iterations each with an exp and a sandwich | by hand: the retarded time's change as a form (`emission`), then the product rule; Newton's `rate` by hand | 1 | an implicit scalar solve inside |
| H18 | `mechanics_shells.rs:140` `forces` (energy at :114) | stretching energy of the edges plus bending energy of the hinges (angle from a motor's square root and log) | ≈1,100 for the disc (≈360 vertices × 3), ≈330 for the strip (my estimate from the lattice constants) | 1 | ≈2·10⁴ (≈1,000 hinges × ≈20, plus the edges) | by hand: spring pulls, and per hinge the moment over each corner's distance with the lever rule | 2 | 2,000 explicit steps per sheet; checked by F9 |
| H19 | `mechanics_elastica/rod.rs:142` `joint_loads` | each joint's energy `½ d·K d`, `d = 2 log(rest⁻¹ before⁻¹ after)`, by the frames | ≈180 (30 segments × 6) | 1 | ≈250 (30 joints × ≈8) | by hand through the exponential's derivative, truncated: `1 − ad/2 + ad²/12` | 2 | an approximate derivative (second order in the deviation) |
| H20 | `mechanics_rattleback/rattleback.rs:80` `dynamics` (lines 96 to 100) | the contact's support geometry and the rolling map, along the spin (a time derivative) | 3 (one direction) | a map `Twist <- Spin` | ≈8 | by hand: `normal_rate`, `contact_rate`, `rolling_change` | 1 | 4 calls per RKMK4 step |
| H21 | `quantum_affine_toda.rs:85` `Spectrum::new` (lines 97 to 103) | Toda potential `Σ m (exp(r ∨ φ) − 1)` at the vacuum: second and third derivatives | 8 | 1 | ≈30 (9 roots × 3) | open slots: `Σ m (r∨·)(r∨·)` and the cubic form | 1 | checked by F12 |
| H22 | `quantum_superconductivity.rs:104` `Model::response` | precession rate of every pseudospin about the ground state, with the gap's feedback | 720 (240 levels × 3) | 720 | ≈500 (240 × 2 commutators) | open slot `(−2f).commutator(open())` per level, plus a rank-two mean-field map | 2 | diagonal plus low rank; checked by F13 |
| H23 | `relativity_gravitational_lensing.rs:48` `local_map` | the lens map `observed − Σ m (observed − p)⁻¹` | 2 | 2 | ≈6 | open slot: identity plus each mass's reflection | 1 | per pixel; checked by F14 |
| H24 | `mechanics_tides.rs:68` `Masses::tidal` | Plummer gravity, by the position | 3 | 3 | masses × ≈4 | closed form with an open slot (squeeze plus stretch) | 1 | |
| H25 | `mechanics_vortices.rs:119` `Vortices::gradient` | velocity of regularized vortex blobs and their images | 2 | 2 | vortices × ≈4 | open slot: turning plus spreading | 1 | per pixel; checked by F15 |
| H26 | `mechanics_wing.rs:110` `cylinder`, `:153` `flow` | flow past a cylinder (velocity gradient) and the Joukowski map (its Jacobian and inverse) | 2 | 2 | ≈12 | by hand: the change of an inverse, `−p⁻¹ dp p⁻¹`, with an open slot | 1 | |
| H27 | `relativity_kerr/kerr.rs:154` `field`, `:317` `motion`, `:239` `overlap_gradient`; `relativity_kerr/metric.rs:62` to 110 | Kerr–Schild profile and null direction, by the event; the ray Hamiltonian, by event and momentum; the metric's directional derivatives for the connection | 4 (field), 8 (Hamiltonian) | 1 + 4 (field), 8 (rates) | ≈40 | by hand: `radius_gradient`, `direction_gradient`, `profile_gradient`, `null_curl`, product rule, adjugate | 1 | the ray tracer's inner loop: every Runge–Kutta stage of every ray step of every pixel; checked by F16, F17 |
| H28 | `mechanics_kepler.rs:73` `State::from_spinor` | the placement sandwich `U x ~U`, in both slots, along the spinor's rate | 1 (time) | 3 | 2 map applications | product rule on a map with both slots open | 1 | |
| H29 | `thermodynamics_generic.rs:126` `Oscillator::energy_gradient` | oscillator's total energy | 3 | 1 | ≈5 | closed form | 1 | 4 calls per RK4 step; checked by the jet J29 |
| H30 | `thermodynamics_entropy_production.rs:105` `entropy_gradient` | two bodies' entropy | 2 | 1 | ≈3 | closed form | 1 | checked by the jet J28 |
| H31 | `optics_specular_caustics.rs:62` `rays` (lines 67 to 78) | the water surface's height, by the place | 2 | 1 | ≈8 (4 waves × 2) | by hand, accumulated beside the height | 1 | sits inside J20, so the jets there carry its derivative, the surface's second derivative |
| H32 | `mechanics_modal_xpbd/xpbd.rs:124` `coupling` | each constraint side's anchor, by its body's twist and mode amplitudes | 3 + 8 per body | 2 per side | ≈3 per side | open slot `motor >> anchor.commutator(Twist::slot())`; mode shapes moved into the world | 2 | sparse `[constraints, bodies]`; 4 and 8 girders in the two scenes; the jet twin is J18, J19 |
| H33 | `mechanics_xpbd.rs:81` `project_distance_constraint` (and :106) | a joint's distance, by its two bodies' twists | 12 (2 bodies × 6) | 1 | ≈8 | the constraint line as the forque's line of action; `anchor & anchor.commutator(Line::slot())` | 2 | 10 links, red-black sweeps |
| H34 | `mechanics_modes.rs:97` `spring_stiffness` | each spring's extension, by the plate's twist; the stiffness as the springs' Gauss–Newton curvature | 3 | 2 to 3 springs | ≈6 | open twist paired with the spring's line | 1 | checked by F21 |
| H35 | `surfaces_minimal_surfaces/minimal.rs:113` `area_pull` | total area of the triangles, by the vertices | vertices × 3 (dome mesh, `DISK_DIVISIONS = 10`; not counted) | 1 | faces × ≈3 | by hand: quarter-turned facing sides, halved | 2 | 40 relaxation steps; checked by F19 |
| H36 | `surfaces_weighted_dual/program.rs:53` `Program::newton` | log-barrier objective `½x·Qx + c·x − μ Σ ln(Gx − h)` | 32 or 33 | 1 | sparse products with `G` (rows: conditions + 64 bounds) | by hand: `Qx + c − μ Gᵀ(1/s)` and `Q + Gᵀ diag(μ/s²) G` as field maps | 2 | Upstream: scipy `linprog` and `minimize` (SLSQP) |
| H37 | `geometry_qem.rs:92` `collapse_position` | a quadric's error at a point, by the point | 3 | 1 | ≈3 | quadric polarity restricted to directions, then `lstsq` | 1 | exact and linear; checked by F10 |
| H38 | `relativity_curvature.rs:138` `wave_packet` | a Gaussian strain packet, twice by time | 1 | 1 | scalar | closed form on phasors | 1 | checked by F28 |
| H39 | `mechanics_riccati.rs:434` to 443 (test `riccati_policy_is_optimal_over_the_horizon`) | total cost of a 9-step rollout, by every push: a costate carried back through the dynamics | 27 (9 pushes × 3) | 1 | ≈40 (9 steps × 4 map applications) | a reverse sweep written by hand | 3 | linear dynamics, test only. The one hand-written adjoint in the ports |

Not counted as entries, because nothing is differentiated beyond reading a form:

- Quadric polarity read as a gradient or Hessian: `geometry_surface_curvature.rs:117` (`principal`), `optics_lens_camera.rs:289`, `shared/mechanics_contact.rs:74` (`ground_normal`).
- Quadratic energies built directly as forms, whose equations are linear: `mechanics_composite_strip`, `mechanics_bending`, `mechanics_crystal_waves`, `mechanics_odd_elasticity`, `mechanics_symmetry`, `electromagnetism_piezoelectric`.
- `geometry_kalman`: its header says the EKF's Jacobians are never written; the covariance is moved as a map.
- `dexpinv` in `shared/mechanics_lie.rs:190` and `mechanics_rattleback/rattleback.rs:139` is the library's (`Motions::dexpinv`), not a port's.
- DEC operators named "gradient", "derivative" or "laplacian" (`surfaces_dirac_kahler`, `fluids_dec_stokes`, `surfaces_whitney_forms`, `surfaces_regge_calculus`, `fluids_eigen_fluids`, `relativity_moving_mirror`, `electromagnetism_eddy_brake`, `surfaces_frame_fields`, `src/mesh.rs`, and others) are discrete exterior calculus, and the velocity gradient in `mechanics_jeffery` is an input.

## Table F: finite differences (32 entries, all checks)

Central differences unless noted. The class is that of the function checked.

| # | File : line | What is differenced | Checks | Class |
|---|---|---|---|---|
| F1 | `geometry_camera_fit.rs:253` (test) | misfit along each of 6 coefficients | J12 | 1 |
| F2 | `electromagnetism_electrostriction/tests.rs:219` (test, `Probe`) | energy along a displacement; response image along a displacement | H2 gradient, J6 | 3 |
| F3 | `electromagnetism_electrostriction/tests.rs:252` (test) | the gradient field along a displacement | H2 and H3 curvature | 3 |
| F4 | `mechanics_freeform/tests.rs:74` (test) | kernel weights along a heading | H6 | 1 |
| F5 | `mechanics_freeform/tests.rs:140` (test) | energy density along a change of deformation | H5 | 1 |
| F6 | `mechanics_freeform/tests.rs:208` (test) | potential along a change of the controls | H4 | 2 |
| F7 | `surfaces_developability.rs:399` (test) | energy at 6 random vertex coordinates of the bunny | H7 | 2 |
| F8 | `geometry_odometry.rs:722` (test, `inverse_curvature`) | the hand gradient along each of 42 unknowns: a 42×42 Hessian, then inverted | H12 marginals | 2 |
| F9 | `mechanics_shells.rs:665` (test) | energy per vertex coordinate | H18 | 2 |
| F10 | `geometry_qem.rs:777` (test) | collapse cost along 3 axes | H37 | 1 |
| F11 | `mechanics_robot_arm.rs:147` (`statics`, called at run time, :316) | forward kinematics along the joint rates, one-sided | H14 | 1 |
| F12 | `quantum_affine_toda.rs:417` (test) | second and third differences of the potential | H21 | 1 |
| F13 | `quantum_superconductivity.rs:608` (test) | precession rate about the ground state | H22 | 2 |
| F14 | `relativity_gravitational_lensing.rs:328`, `:405` (tests) | deflection, five-point stencil and central | H23 | 1 |
| F15 | `mechanics_vortices.rs:757` (test) | velocity along a step | H25 | 1 |
| F16 | `relativity_kerr/kerr.rs:627` (test) | profile, null direction and Hamiltonian along 4 directions | H27 | 1 |
| F17 | `relativity_kerr/kerr.rs:858` (test) | frame and metric along each axis, to a Christoffel connection | H27 (connection) | 1 |
| F18 | `electromagnetism_moving_charge.rs:547` (test) | field along each step | H16 | 1 |
| F19 | `surfaces_minimal_surfaces/tests.rs:58` (test) | total area at one interior vertex | H35 | 2 |
| F20 | `relativity_gps.rs:677` (test) | intervals along 4 directions | H13 | 1 |
| F21 | `mechanics_modes.rs:335` (test) | spring lengths under a finite rigid motion | H34 | 1 |
| F22 | `electromagnetism_piezoelectric/tests.rs:386` (test) | electric enthalpy along a displacement and a voltage field | assembled blocks (quadratic) | 2 |
| F23 | `optics_specular_caustics.rs:587` (test) | landing along 3 directions | J20 | 1 |
| F24 | `thermodynamics_phase_change/tests.rs:33` (test) | saturation pressure by temperature, through the Newton coexistence solve | Clapeyron's equation | 1 |
| F25 | `optics_photoelasticity.rs:598` (test) | Kirsch stress, for its divergence | closed-form stress | 1 |
| F26 | `relativity_twistors/twistors.rs:556` (test) | hopfion field, fourth-order centred | Maxwell's equations | 1 |
| F27 | `relativity_twistors/scenes.rs:148` (test) | sampled flow lines, for tangents | Robinson congruence | 1 |
| F28 | `relativity_curvature.rs:764` (test) | strain packet, five-point second difference | H38 | 1 |
| F29 | `electromagnetism_lie_advection/tests.rs:15` (test, `material_rates`) | line integrals over a moved triangle | Cartan's formula | 1 |
| F30 | `mechanics_kepler.rs:662` (test) | velocity through the bisection-inverted clock | inverse-square acceleration | 1 |
| F31 | `math_g2_rolling.rs:569` (test) | contact point and attitude along a roll | rolling without slipping | 1 |
| F32 | `geometry_surface_curvature.rs:281` (run time, drawing) | curvature-line parameters between neighbouring pixels (as `numpy.gradient`) | nothing: contour line width | n/a |

## Totals

### Entries per class

| Class | Jets (J) | By hand (H) | J + H | Finite differences (F) | All |
|---|---|---|---|---|---|
| 1 | 24 | 22 | 46 | 22 | 68 |
| 2 | 14 | 15 | 29 | 7 | 36 |
| 3 | 4 | 2 | 6 | 2 | 8 |
| n/a | 0 | 0 | 0 | 1 | 1 |
| Total | 42 | 39 | 81 | 32 | 113 |

### Entries per method

| Method | Entries | Which |
|---|---|---|
| Forward jets, first order | 21 | J3, J6, J12, J14, J18, J19, J20, J22, J24, J26, J27, J28, J29, J30, J32, J33, J34, J35, J36, J40, J41 |
| Jets, second order or higher | 12 | J1, J2, J13, J15, J21, J23, J25, J31, J37, J38 (fourth), J39 (third), J42 |
| Field versions | 9 | `field::gradient`: J5, J7, J8, J11, J16. `field::hessian`: J4, J9, J10, J17 |
| By hand | 39 | H1 to H39 |
| Finite differences | 32 | F1 to F32, all checks |

Of the 42 jet entries, 18 are in tests (J4 to J11, J13 to J15, J25, J26, J28, J29, J36, J41, and J31 which only tests reach), and J18, J19 are run only by a test.

### Largest input counts seen

| Class | With jets | By hand |
|---|---|---|
| 1 | 6 (`geometry_camera_fit`, a PGA3D bivector); then 5 (`thermodynamics_contact_geometry`, the Legendre map) | 9 (`mechanics_freeform` `constitutive`); then 8 (`quantum_affine_toda`; `relativity_kerr` Hamiltonian) |
| 2 | 62 (`mechanics_hanging_chain`, 31 beads × 2); then 38 (`electromagnetism_electrostriction`) and 12 (`geometry_multiview` test) | 10,455 (`surfaces_developability`, 3,485 vertices × 3); then ≈1,100 (`mechanics_shells`, estimated), 720 (`quantum_superconductivity`), ≈180 (`mechanics_elastica`), 128 (`surfaces_koebe`), 108 (`mechanics_freeform`, over 1,600 samples; `geometry_odometry`) |
| 3 | 38 (`electromagnetism_electrostriction`, energy through the dipole solve; tests only) | 38 (the same, H3, at run time); 27 (`mechanics_riccati` costate, test) |

## Local minimizers and solvers that use derivatives

| # | Solver | File : line | Derivative it consumes | Upstream, if the header says |
|---|---|---|---|---|
| S1 | Limited-memory BFGS, memory 10, backtracking line search (sufficient decrease 1e-4, at most 40 halvings), first inverse-curvature guess the control-space mass's inverse through a sparse LU, `ftol` and `gtol` stops | `mechanics_freeform/numerics.rs:40` `minimize_state` | H4, by hand | scipy's L-BFGS-B in coordinates whitened by the control-space mass |
| S2 | Gauss–Newton with least-norm sparse least squares, at most 40 steps | `surfaces_koebe.rs:173` `koebe` | H1, by hand | scipy's `least_squares` |
| S3 | Newton with step halving, at most 40 steps | `surfaces_koebe.rs:206` `centre` | J21, `jet::hessian` | scipy's BFGS |
| S4 | Newton on a whole field, sparse direct solve, 8 steps | `mechanics_hanging_chain.rs:141` `newton`, `:149` `iterates` | J17, `field::hessian` | numga notebook: Newton with the dense 62×62 |
| S5 | Newton, sparse direct solve, 4 steps | `electromagnetism_electrostriction/lattice.rs:219` `newton_step`, `:229` `equilibrium` | H2, H3 over J1 to J3 | Newton, the energy differentiated twice with the solve inside (jax) |
| S6 | Gradient descent, fixed step 0.25, 600 steps | `geometry_camera_fit.rs:83` `descend` | J12, `jet::gradient` | gradient from JAX's reverse mode |
| S7 | Gradient descent preconditioned by a per-vertex stiffness, step 0.3, 600 steps | `surfaces_developability.rs:194` `flow` | H7, by hand | not stated |
| S8 | Gauss–Newton per camera, alternating with triangulation, damped, `lstsq_with` cutoff 1e-4 | `geometry_multiview.rs:201` `align`, `:150` `step_motors` | H8 | not stated |
| S9 | Joint Gauss–Newton with a Schur complement and depth reweighting | `geometry_multiview.rs:279` `align_jointly` | H9 | not stated |
| S10 | Newton-type steps on sight lines against splats | `geometry_multiview.rs:454` `align_rays_to_splats` | H10 | numga's `align_rays_to_splats` |
| S11 | Gauss–Newton, least squares measured by a kinetic-energy form, cutoff 1e-4, 4 steps | `geometry_epipolar.rs:164` `step`, `:201` `reconstruct` | H11 | numga's `curvature.lstsq(descent, energy, rcond=1e-4)` |
| S12 | Damped Gauss–Newton with matrix-free preconditioned conjugate gradients | `geometry_odometry.rs:240` `gauss_newton_step`, `:202` `conjugate_gradients` | H12 | not stated |
| S13 | Gauss–Newton on one event | `relativity_gps.rs:212` `locate` | H13 | not stated |
| S14 | Least-squares steps on a Jacobian, two per target, 72 targets | `mechanics_robot_arm.rs:65` `inverse_kinematics` | H14 | not stated |
| S15 | Newton in two unknowns, and scalar Newton, 8 steps each | `thermodynamics_phase_change/coexistence.rs:107` `coexistence`, `:80` `volume_at` | J34, J33 | not stated |
| S16 | Newton in two unknowns, 3 steps from 3 seeds | `optics_specular_caustics.rs:223` `three_paths` | J20 | not stated |
| S17 | Scalar Newton, 6 steps cold and 1 warm | `fluids_floating/hydro.rs:150` `afloat` | H15 | not stated |
| S18 | 6 contracting steps, then 6 scalar Newton steps | `electromagnetism_moving_charge.rs:200` `retarded` | by hand, inside H17 | not stated |
| S19 | Log-barrier interior point: Newton steps with a sparse LU and a halving line search, barrier weight shrinking by 0.2 per round; one linear and one quadratic program | `surfaces_weighted_dual/program.rs:93` `Program::solve` (`newton` at :53) | H36 | scipy's `linprog`, and `minimize` with SLSQP |
| S20 | Damped harmonic relaxation (Pinkall and Polthier): one sparse Laplacian solve per step, 40 steps | `surfaces_minimal_surfaces/minimal.rs:138` `plateau_states` | H35 (reported; the step itself solves the Laplacian) | not stated |
| S21 | Damped explicit relaxation under the forces, 2,000 steps | `mechanics_shells.rs:193` `relax` | H18 | not stated |
| S22 | XPBD projections: per joint, and one sparse LU per step for the modal chain | `mechanics_xpbd.rs:81`, `mechanics_modal_xpbd/xpbd.rs:306` `step` | H33, H32 (or J18, J19) | numga's `derived.py` for the differentiated couplings |

By kind (22 rows): 1 L-BFGS (S1); 5 Newton (S3, S4, S5 on a Hessian; S15, S16 on a Jacobian for a root); 8 Gauss–Newton or least-squares-on-a-Jacobian loops (S2, S8, S9, S10, S11, S12, S13, S14); 2 scalar Newtons (S17, S18; S15 holds a third); 2 gradient descents (S6, S7); 1 interior point (S19); 2 relaxations (S20, S21); 1 constraint projection family (S22).

Solvers in the ports that use no derivative, for completeness:

- Bisection: `src/measure.rs:52` `bisect`, used by `mechanics_hanging_chain` (catenary), `mechanics_kepler` (clock), `geometry_cyclides` (roots), `quadrics_cayley_klein`, `fluids_dec_stokes`.
- Fixed-point iteration: `quantum_superconductivity` (ground state and implicit midpoint), `fluids_sphere_vortices` (midpoint sweeps).
- Linear solves by conjugate gradients or least squares: `fluids_stokes_swimmer`, `surfaces_connections`, `surfaces_spin_transformations`, `geometry_fitting`, `mechanics_inertia`, `math_invariant_decomposition`, `optics_coating`, `electromagnetism_eddy_brake/inductive`.
- `mechanics_riccati`: the Riccati recursion (`:38`, 72 steps at run time) is a backward sweep of value forms in closed form, with a solve per step, and no derivative is taken of it; only its test carries the costate sweep (H39), and that checks optimality, it optimizes nothing. `geometry_kalman` (`:63`) and `geometry_pose_diffusion` (`:123`) carry a covariance forward through each step's linear map: also by hand, also no jets.
- `shared/mechanics_lie.rs:160`: one Newton step towards `m ~m = 1` when renormalizing a motor.

## Caveats

- Kernel counts are read off the code, not measured. Sizes marked "≈" (the shells' vertex counts, the elastica's input count) are my estimates from constants; `surfaces_minimal_surfaces`' dome mesh size was not counted.
- The hand-written list was found by reading every hit of a wide grep (`gradient`, `hessian`, `jacobian`, `derivative`, `lineari`, `newton`, `Gauss`, `descent`, `minimi`, `scipy`, `jax`, `by hand`, `differentiat`, `commutator` with an open slot in solver contexts, finite-difference patterns) across all 306 files. A hand derivative that uses none of those words and no difference quotient could have been missed; the open-slot linearizations in rigid-body ports (`commutator(Twist::slot())` used to build an inertia or a stiffness) are listed only where they serve as the derivative of a residual or an energy.
- Upstream attributions are only what the port headers say. Where a header does not name numga's method the table says "not stated".

# Part 2. numga, at the pin and at its head

Source: `https://github.com/EelcoHoogendoorn/numga`, cloned outside the repository and read only with
`git show` / `git grep` / `git log` (no numga code was run; one JSON-only helper printed notebook code cells).
Everything below is quoted from the two revisions; what I derived rather than read is marked **(derived)**, what I
could not settle is marked **(unsure)**. Quoted code is verbatim except for elisions (`...`) and for trailing
comments that start with `# <-`, which are my annotations.

| | hash | date | note |
|---|---|---|---|
| pin | `35797deb5a226b45a71740fc357f46742f07757e` | 2026-10-31 10:41:55 +0100 | `pyproject.toml` version `2.0.0a0` |
| tag `v2.0.0` | commit `3cd4ea1499c1253a59fec7a7e60d9cf83c742156` | 2026-11-16 10:35:13 +0100 (tagged 10:45:23) | 336 commits after the pin |
| HEAD (`main`) | `6e6dbaa4ecdffbd641f32e1e89395c678babf203` | 2026-12-01 21:18:22 +0100 | `git rev-list --count 35797de..HEAD` = **390**; 54 commits after `v2.0.0`; version `2.0.0` |

## Summary of findings

1. `derivative` is **byte-for-byte the same algorithm** at the pin and at HEAD (only docstring, comments and two type
   annotations differ). The rule is `image_count < count` → reverse (`jax.vjp`), otherwise forward (`jax.jvp`); a tie
   goes forward; there is no tunable threshold.
2. Upstream uses `derivative` **less** at HEAD than at the pin: 14 example `.py` files in 10 examples at the pin, 4
   files in 4 examples at HEAD (with notebooks: 12 examples → 5). All eight thermodynamics examples dropped autodiff
   and JAX altogether and now write their derivatives out in closed form on `NumpyContext`. `camera_fit` went the
   other way (`jax.grad` → `derivative`).
3. No example at either revision differentiates through a loop of time steps or a chain of joints. The deepest thing
   differentiated is an energy with a dense linear solve inside (electrostriction, 38 DOF).
4. The only L-BFGS in the repository is SciPy's `L-BFGS-B` in `examples/mechanics/freeform/numerics.py`, unchanged
   between the revisions, fed a **hand-written** gradient (no autodiff). No `optax`, `jaxopt`, `least_squares`,
   `root` anywhere at either revision.
5. Pairings: three library changes, all on 2026-11-05 — `adjugate`/`trace` read extrinsic-first (`4e5f35cc`), `dot`
   dispatches by orientation (`e51d487f`), `antinorm` added (`f75cc557`). **None changes how a gradient form
   `Scalar <- (A,)` is applied to a step** (that is binding, `gradient(step)`), nor the Newton solve
   `curvature.solve(gradient)`. What changes is the sign of a gradient *turned into an element* by
   `.adjugate()(antiscalar)` when `A` is extrinsic, of odd grade, in an even-dimensional algebra (derived, §4.6).
6. 2.0.0 is not "in preparation": it was tagged and released on 2026-11-16. The release notes do not mention
   derivatives or optimizers; there is no changelog file.

---

## 1. `derivative`: implementation

Location at both revisions: `numga/backend/jax.py` (pin lines 126–236, HEAD lines 148–246). It is the only
definition in the library (`git grep "def derivative"`); the other `def derivative` hits at the pin are unrelated
local functions in examples (see §2.4). There is **no** `gradient`, `jacobian`, `hessian`, `value_and_grad` helper
in `numga/`; higher derivatives are `derivative(derivative(f))`. `exp_derivative` (an analytic method on bivectors,
`numga/extensions/logexp.py`) exists at both revisions and is unrelated.

History: the reverse branch was added before the pin, in `cbdfc58b` (2026-10-22): "A derivative with fewer
coefficients out than in, a scalar function's above all, is one reverse pass per output coefficient, so a second
derivative is forward over reverse; electrostriction's Newton step compiles once." Commits touching the file after
the pin: `f3699fd3` (docstrings), `1b555076` (docstring paths), `7871f64d` (registers `MultiChain` as a pytree).

### 1.1 Signature

```python
# pin  numga/backend/jax.py:126
def derivative(function: Callable[[Any], Extensor]) -> Callable[[Any], Any]:
# HEAD numga/backend/jax.py:148
def derivative(function: Callable) -> Callable:
```

`derivative(f)` returns `at(value)`. `value` is one nullary `Extensor` or any JAX pytree of them; for a pytree the
result is the same pytree of partial derivatives, each leaf differentiated on its own with the others held, by a
separate call of `along` (so the mode is chosen per leaf, and nothing is shared between leaves) —
HEAD 166–176 (pin 153–163):

```python
def at(value: Any) -> Any:
    if isinstance(value, Extensor):
        return along(function, value)
    leaves, structure = jax.tree_util.tree_flatten(value, is_leaf=lambda leaf: isinstance(leaf, Extensor))
    def holding(index: int) -> Callable:
        def varied(leaf: Extensor) -> Extensor:
            return function(jax.tree_util.tree_unflatten(structure, leaves[:index] + [leaf] + leaves[index + 1:]))
        return varied
    return jax.tree_util.tree_unflatten(structure, [along(holding(index), leaf) for index, leaf in enumerate(leaves)])
```

A value with inputs is refused (HEAD 179–180): `raise TypeError(f"derivatives are taken with respect to values, not
to maps of type {value.gatype}")`.

### 1.2 The rule (identical at both revisions)

HEAD 185–205 (pin 172–193):

```python
image = function(value)
value_batch, result_batch = value.shape, image.shape
axis = value.gatype.structural_shape            # <- the value's site axes, then its blade axis
sites = len(axis) - 1
image_sites, image_blades = len(image.gatype.site_shape), len(image.gatype.subspaces)
shared_value = set()
for dimension, (value_size, result_size) in enumerate(zip(value_batch, result_batch)):
    if value_size != result_size:
        break
    shared_value.add(dimension)
coupled = [dimension for dimension in range(len(value_batch)) if dimension not in shared_value]
coupled_shape = tuple(value_batch[dimension] for dimension in coupled)

shared_shape = value_batch[:len(shared_value)]
image_shape = image.kernel.shape[len(shared_value):]
count = int(np.prod(coupled_shape + axis, dtype=int))
image_count = int(np.prod(image_shape, dtype=int))
if image_count < count:       # <- reverse
    ...
else:                         # <- forward
    ...
```

* **Shared ("copies")**: the longest *leading prefix* of batch dimensions on which the value's and the result's
  batch sizes agree (the loop stops at the first mismatch; it compares sizes only, so two unrelated axes of equal
  size count as shared). Each result element is differentiated with respect to the matching value element only.
  Docstring (pin 141–142): "Copies are taken to be independent; a function that couples them has its cross terms
  summed into the diagonal."
* **Coupled**: every remaining batch dimension of the *value* (all those after the shared prefix), plus — always —
  the value's field sites, which live in its structural shape, not its batch (pin 144–147: "A field's sites lie
  inside its axis, not in its batch: they are always coupled").
* `count` = input coefficients per case = `prod(coupled batch sizes) × prod(site sizes) × n_blades(value)`.
* `image_count` = output coefficients per case = everything in the result's kernel past the shared prefix: the
  result's unshared batch dimensions, its site axes and **all** its blade axes (output and, for a map-valued result,
  inputs too).
* **Decision**: `image_count < count` → reverse; otherwise (including equality) → forward. Shapes are static, so
  the choice is made at trace time, per call. Module docstring at HEAD (lines 17–18): "each call selects reverse
  pullbacks or forward pushforwards from the ratio of output to coupled input degrees of freedom" — "ratio" means
  only this comparison with 1.
* Note that `function(value)` is evaluated once eagerly for `image` (shapes and type), in addition to the trace
  inside `jax.vjp` / `jax.jvp`.

Reverse branch, HEAD 208–217 (pin 197–206): one `jax.vjp`, then the pullback `vmap`ped over one unit cotangent per
output coefficient, each cotangent broadcast over all shared batch elements at once:

```python
basis = jnp.eye(image_count, dtype=value.kernel.dtype).reshape((image_count,) + image_shape)
for dimension in range(len(shared_value)):
    basis = jnp.expand_dims(basis, 1 + dimension)
cotangents = jnp.broadcast_to(basis, (image_count,) + image.kernel.shape)
_, pullback = jax.vjp(result, value.kernel)
pulled = jax.vmap(lambda cotangent: pullback(cotangent)[0])(cotangents)
pulled = pulled.reshape(image_shape + value_batch + axis)
r, s = len(image_shape), len(shared_shape)
changes = jnp.transpose(pulled, tuple(range(r + s, pulled.ndim)) + tuple(range(r, r + s)) + tuple(range(r)))
```

Forward branch, HEAD 221–225 (pin 210–214): one unit tangent per coupled input coefficient, broadcast over the
shared batch elements, `vmap` of `jax.jvp`:

```python
basis = jnp.eye(count, dtype=value.kernel.dtype).reshape((count,) + coupled_shape + axis)
for dimension in sorted(shared_value):
    basis = jnp.expand_dims(basis, 1 + dimension)
tangents = jnp.broadcast_to(basis, (count,) + value_batch + axis)
changes = jax.vmap(lambda tangent: jax.jvp(result, (value.kernel,), (tangent,))[1])(tangents)
```

where `result(kernel)` rebuilds the value from its raw kernel and returns the result's raw kernel
(HEAD 182–183, pin 169–170): `return function(Extensor._from_prepared_kernel(value.context, value.gatype, kernel)).kernel`.

Consequences **(derived from the rule)**:

* scalar function of `N` coefficients: `1 < N` → reverse for every `N ≥ 2`, forward only for `N == 1`;
* its second derivative `derivative(derivative(f))`: the inner result (the form) has `N` coefficients, `N < N` is
  false → **forward over reverse**, `N` tangents;
* a square map `T → T` (Newton on a residual): tie → forward;
* a scalar read off an inner derivative (`derivative(lambda v: derivative(f)(v)(direction))`): reverse over reverse
  — this occurred at the pin (heat_cycles, ruppeiner) and no longer occurs in any example at HEAD.

### 1.3 What it returns

HEAD 227–244 (pin 217–234):

```python
changes = changes.reshape(coupled_shape + axis + image.kernel.shape)
c, r = len(coupled_shape), len(result_batch)
start = c + sites + 1 + r
order = (
    tuple(range(c + sites + 1, start))                                         # <- result batch
    + tuple(range(c))                                                          # <- coupled value batch
    + tuple(range(start, start + image_sites))                                 # <- result sites
    + tuple(range(c, c + sites))                                               # <- value sites
    + tuple(range(start + image_sites, start + image_sites + image_blades))    # <- result blade axes
    + (c + sites,)                                                             # <- value blades, last
)
step = tuple((len(image.gatype.subspaces), number) for _, number in value.gatype.fields)
gatype = value.algebra.gatype.oriented(
    image.gatype.subspaces + (value.gatype.output_subspace,),
    image.gatype.orientations + (value.gatype.orientation,),
    fields=image.gatype.fields + step,
)
return Extensor._from_prepared_kernel(value.context, gatype, jnp.transpose(changes, order))
```

* Type: for a result of type `S <- (I...)` at a value of type `T`, an extensor `S <- (I..., T)`: the result's own
  axes, then **one new last input axis** with the value's subspace **and the value's orientation**; the value's
  field sites are attached to that new axis. A scalar function gives the linear form `Scalar <- T` ("the gradient
  as the form it is, never as an element of `T`", pin docstring 131–132); nesting appends one more axis each time
  (`Scalar <- (T, T)`).
* Kernel axis order (comment at HEAD 226): `[result_batch..., coupled..., result_sites..., value_sites,
  result_blades..., value_blades]`. Batch shape of the returned extensor = result batch + coupled value batch.
* Same context as the value (`value.context`), i.e. a `JaxContext`.
* The step is paired with the form by **binding**: `gradient(step)`; tests check exactly this against `jax.jvp`
  (`tests/test_jax_derivative.py` HEAD 30–34).

### 1.4 What changed between pin and HEAD

Stripping comment lines, `diff` of the two function bodies shows only two annotation changes
(`Callable[[Extensor], Extensor]` → `Callable` on `holding` and `along`). The signature annotation was loosened,
the docstring rewritten (same content, shorter; the sentence "as `jax.grad` takes the gradient of a pytree" was
dropped), comments reworded, and a module docstring added. **No behavioural change.**
`tests/test_jax_derivative.py` has 14 `derivative(` calls at both revisions (at HEAD several are wrapped in
`jax.jit`, commit `e1f677cf`).

---

## 2. Callers

Counting rule: a "caller" is a call of numga's `derivative` (imported from `numga.backend.jax`), found with
`git grep -P "(?<![A-Za-z_])derivative\("` and checked against the imports. DOF are read from the code and scenario
constants, not measured. "Mode" is what the rule of §1.2 gives **(derived)**. Classes: (1) function of one small
kind; (2) sum of local terms over a field/mesh; (3) deep chain / solver inside.

### 2.0 Exact counts

| | pin `35797de` | HEAD `6e6dbaa` |
|---|---|---|
| example `.py` files calling numga `derivative` | **14** | **4** |
| example directories (by `.py`) | **10** | **4** |
| notebooks calling it | 11 | 3 |
| example directories, `.py` or notebook | **12** | **5** |
| example `.py` files with any `derivative(` token (incl. local names) | 23 | 7 |
| test files calling it (besides `tests/test_jax_derivative.py`) | 9 | 1 (`tests/test_fields.py`) |
| example directories with any `derivative(` token, `.py` or notebook | **18** | 7 |
| direct `jax.grad` / `jax.jacfwd` in examples | 2 (`camera_fit.py`, `lie_integrators.py`) | 1 (`lie_integrators.py`) |

The brief's first grep counted "about 18" and "about 8": that is the row before the last, every directory with a
`derivative(` token, whatever it names (18 at the pin; 7 at HEAD, 8 with `numga/backend/jax.py`). Of the 18, six are local functions or variables
named `derivative` (§2.4): eddy_brake, vortices, wing, tides, rattleback, lie_integrators. Of the 7 at HEAD, two are
(eddy_brake, vortices).

### 2.1 Pin `35797de`

| # | File : line | What is differentiated | Input DOF per case | Output DOF | Mode by the rule | Class |
|---|---|---|---|---|---|---|
| 1 | `examples/electromagnetism/electrostriction/core.py`:105 | lattice energy (springs + tethers + polarization, with `response(positions).solve(applied)` inside) w.r.t. `Point-[19]`; batch `[25]` or `[126]` shared | 19×2 = 38 | 1 | reverse (1 < 38) | 2 + 3 (dense solve inside) |
| 1b | same :106 | `derivative(derivative(energy))`, Hessian `(Scalar <- (Point, Point))[19,19]`, then `curvature.solve(gradient)`, 4 Newton steps | 38 | 38 | forward over reverse (38 < 38 false) | 2 + 3 |
| 2 | `examples/electromagnetism/electrostriction/scenarios.py`:77 | same energy at the last field, a convergence check | 38 | 1 | reverse | 2 + 3 |
| 3 | `examples/mechanics/modal_xpbd/derived.py`:69 | constraint gaps `Displacement-[constraints]` w.r.t. a record `Coordinates(twists: Twist+[bodies], amplitudes: [modes] Scalar+[bodies])`; called once per time step, not through the steps | twists ≈ 5×3 = 15; amplitudes ≈ 8×5 = 40 (hinged chain, `N_LINKS = 4`, `N_MODES = 8`) | ≈ 4×2 = 8 | reverse for each leaf (8 < 15, 8 < 40) | 2 (each gap touches two bodies) |
| 4 | `examples/optics/specular_caustics/scenarios.py`:69 | ray landing map `Horizontal- -> Horizontal-`, then `.det()`; batch `[192,192]` shared | 2 | 2 | forward (tie) | 1 |
| 4b | same :85 | same map, Newton `derivative(landing)(trial).solve(...)`, 3 iterations, batch `[3]` | 2 | 2 | forward | 1 |
| 5 | `examples/thermodynamics/contact_geometry/core.py`:46 | internal energy of a `State-` (algebra `u0s0v0t0p0`, 2 coefficients) | 2 | 1 | reverse (1 < 2) | 1 |
| 6 | `examples/thermodynamics/contact_geometry/scenarios.py`:29, :30 | `embedding = lambda state: core.equilibrium(state, heat_capacity)`, `State -> Ambient` (itself containing #5); Legendre map `core.helmholtz`, `Ambient -> Ambient`; batch `[samples]` shared | 2; 5 | 5; 5 | forward (over reverse for :29); forward | 1 |
| 7 | `examples/thermodynamics/entropy_production/render.py`:111 | entropy of a state (algebra `a0b0`) | 2 | 1 | reverse | 1 |
| 8 | `examples/thermodynamics/heat_cycles/core.py`:54, :63–65 | energy of a `State-` (`s0v0`); then the derivative of `differential(value)(mv.s.dual())` | 2 | 1 | reverse; :64–65 reverse over reverse | 1 |
| 9 | `examples/thermodynamics/heat_cycles/scenarios.py`:32, :43, :48 | stroke curve `Scalar -> State`, batch `[4, n_steps]` shared; energy | 1; 2 | 2; 1 | forward; reverse | 1 |
| 10 | `examples/thermodynamics/phase_change/core.py`:74, :101 | Newton residuals `Scalar -> Scalar` and `State -> State` (`l0g0`), `.solve(gap(...))` in a fixed-count loop under `jit` | 1; 2 | 1; 2 | forward; forward | 1 |
| 11 | `examples/thermodynamics/property_charts/scenarios.py`:36 | relative humidity of a `State-` (`t0w0`) (`core.py` imports `derivative` but does not call it) | 2 | 1 | reverse | 1 |
| 12 | `examples/thermodynamics/ruppeiner/core.py`:53, :71–73 | Hessian of the Helmholtz energy (`t0v0`); then first and second derivatives of an entry of the metric built from that Hessian (so up to 4th order) | 2 | 1 (2 for the outer of each Hessian) | forward over reverse; reverse and forward-over-reverse on top of it | 1 |
| 13 | `examples/thermodynamics/ruppeiner/render.py`:115 | pressure of a state | 2 | 1 | reverse | 1 |
| 14 | `examples/thermodynamics/state_space/core.py`:43, :44 | energy of a `State-` (`s0v0`), gradient and Hessian, under `jit` | 2 | 1; 2 | reverse; forward over reverse | 1 |
| N1 | `examples/mechanics/hanging_chain/hanging_chain.ipynb` (notebook only; cells at JSON lines 171–177, 223) | spring + gravity energy of `Point-[31]` (VGA2D); Hessian; Newton `beads - curvature.solve(gradient)`, 8 steps; gradient of a batch `[9]` of iterates, then `.adjugate()(antiscalar)` → `Force+[beads]` | 31×2 = 62 | 1; 62 | reverse; forward over reverse | 2 (chain of springs) |
| N2 | `examples/thermodynamics/generic/generic.ipynb`:212, `entropy_production.ipynb`:188 | check of a hand-written gradient against `derivative(total)`, `derivative(entropy)` | small state | 1 | reverse | 1 |
| — | other notebooks (electrostriction, specular_caustics, contact_geometry, heat_cycles, phase_change, property_charts, ruppeiner, state_space) | copies of the `.py` calls above | | | | |
| J1 | `examples/estimation/camera_fit.py`:56 | `jax.grad(loss)(generator)`: mean squared reprojection misfit of 30 points w.r.t. a PGA3D `Bivector+` generator (through `exp`, sandwich, camera map, `normalized`); 600 fixed steps of size 0.25 | 6 | 1 | `jax.grad` = reverse (the rule would also say reverse) | 1 (one small kind; 30 terms summed) |
| J2 | `examples/mechanics/lie_integrators.py`:56 | `jax.jacfwd(residual)` on the raw kernel of an implicit integrator's rate residual (`Bivector -> Bivector`), `jnp.linalg.solve`, in `jax.lax.fori_loop` of `N_NEWTON_STEPS` | 3 or 6 | 3 or 6 | forward (`jacfwd`; the rule's tie also says forward) | 1 |

Library and tests at the pin:

| File : line | What | In → out | Mode |
|---|---|---|---|
| `numga/backend/jax.py`:201, :214 | the only `jax.vjp` / `jax.jvp` in the library | | |
| `docs/fields.md`:98–100 | spring energy of `vector[4]`, gradient, Hessian, `step = -curvature.solve(gradient)` | 12 → 1 | reverse; forward over reverse |
| `docs/extensors.md`:429 | excerpt of phase_change's Newton step | 2 → 2 | forward |
| `tests/examples/electromagnetism/test_electrostriction.py`:47–112 (11 lines) | energies of dipoles/positions `Point-[19]`, their Hessians (`.eigvalsh()`), and :80 `derivative(model.response)(position)`, a map-valued function `(Field+ <- Point-)[19 <- 19]` | 38 → 1; 38 → 19·19·2·2 = 1444 | reverse / forward over reverse; **forward** for :80 |
| `tests/examples/estimation/test_multiview.py`:266–267 | point-free misfit of `Twist+[2]` with `fused_splats.solve(w)` inside; checked at :270 against `jax.hessian` / `jax.grad` on flat coefficients | 12 → 1 | reverse; forward over reverse (class 3: solve inside) |
| `tests/examples/optics/test_specular_caustics.py`:57, 83, 107, 109 | landing map | 2 → 2 | forward |
| `tests/examples/thermodynamics/test_{contact_geometry,entropy_production,generic,heat_cycles,property_charts,ruppeiner}.py` | the examples' functions | 2 (5) → 1 (5) | as in the table above |
| `tests/test_jax_derivative.py` (14 calls) | unit tests of `derivative`; `jax.jvp` ×2, `jax.grad` ×2, `jax.jacobian` ×1 as references | small | both |
| `tests/test_jax_backend.py`:145 | `jax.jvp` through `exp` | | |

### 2.2 HEAD `6e6dbaa`

| # | File : line | What is differentiated | Input DOF per case | Output DOF | Mode by the rule | Class |
|---|---|---|---|---|---|---|
| 1 | `examples/electromagnetism/electrostriction/core.py`:103, :144 | `total_energy` (springs + tethers + `dipole_response(...).solve(applied_field)`) w.r.t. `Point-[V]`, V = 19; batch `[25]` shared in `mechanical_equilibrium`, none in `turning_states` | 38 | 1 | reverse | 2 + 3 |
| 1b | same :104, :145 | Hessian, `positions - curvature.solve(gradient)`, `n_newton_steps = 4` (in `turning_states` the 4 steps are unrolled inside one `jax.jit`, warm-started frame to frame) | 38 | 38 | forward over reverse | 2 + 3 |
| 2 | `examples/estimation/camera_fit.py`:57 | `reprojection_misfit` w.r.t. a `Bivector+` generator (PGA3D), 30 points; `slope.adjugate()(unit_antiscalar).dual()` turns the form into a `Bivector+` step (:59); 600 steps in `jax.lax.scan` (the derivative is per step, not through the scan) | 6 | 1 | reverse (1 < 6) | 1 |
| 3 | `examples/mechanics/modal_xpbd/derived.py`:69 | `constraint_gaps` w.r.t. `Coordinates(twists, amplitudes)`, as at the pin | ≈ 15; ≈ 40 | ≈ 8 | reverse per leaf | 2 |
| 4 | `examples/optics/specular_caustics/scenarios.py`:80, :95 | landing map, `.det()` over `[192,192]`; Newton, `n_iterations = 3` | 2 | 2 | forward (tie) | 1 |
| N1 | `examples/mechanics/hanging_chain/hanging_chain.ipynb` (JSON lines 175–181, 224) | as at the pin, the chain now built from `Simplicial.chains` | 62 | 1; 62 | reverse; forward over reverse | 2 |
| — | notebooks of electrostriction and specular_caustics | copies of #1 and #4 | | | | |
| J2 | `examples/mechanics/lie_integrators.py`:46 | `jax.jacfwd(residual)`, as at the pin | 3 or 6 | 3 or 6 | forward | 1 |

Library, docs and tests at HEAD:

| File : line | What | In → out | Mode |
|---|---|---|---|
| `numga/backend/jax.py`:212, :225 | the only `jax.vjp` / `jax.jvp` in the library | | |
| `docs/fields.md`:108–110 | as at the pin, types now printed `Scalar+ <- (Vector+[4], Vector+[4])` | 12 → 1 | reverse; forward over reverse |
| `docs/extensors.md`:651 | phase_change excerpt still shows `derivative(gap)(state).solve(gap(state))` although the example no longer does this — a stale excerpt | 2 → 2 | forward |
| `tests/test_fields.py`:160–161 (new, `29c049d5`, 2026-11-04) | `slope = derivative(lambda turns: (weights * metric(turns, turns)).sites.sum() / 2)(turns)` on `Bivector[4]`, then `metric.solve(slope)`: a metric **form** solved against the gradient **form**, site by site, gives the steepest step | 12 → 1 | reverse |
| `tests/test_jax_derivative.py` (14 calls) | as at the pin, more under `jax.jit` | small | both |
| `tests/test_jax_backend.py`:129 | `jax.jvp` through `exp` | | |

`optax`, `jaxopt`, `jax.value_and_grad`, `jax.linearize`, `custom_jvp`/`custom_vjp`, `stop_gradient`: no hit at
either revision.

### 2.3 Examples that stopped calling `derivative`, and what they do at HEAD

| Example (pin caller) | At HEAD | Commit |
|---|---|---|
| `thermodynamics/contact_geometry` (`core.py`, `scenarios.py`) | `NumpyContext`; temperature and pressure in closed form (`temperatures = energies / heat_capacity`, `pressures = temperatures / (mv.v & state)`); new hand-written `entropy_tangent` and `helmholtz_pushforward` (`Ambient- <- Ambient-`) replace `derivative(embedding)` and `derivative(core.helmholtz)` | `1e94072d` (2026-11-13) |
| `thermodynamics/ruppeiner` (`core.py`, `render.py`) | `NumpyContext`; metric entries and the curvature's derivatives written out (`slope = 2 * attraction / (t.squared() * v ** 3)` etc.) | `1e94072d` |
| `thermodynamics/property_charts` (`scenarios.py`) | hand-written `core.relative_humidity_slope(outlet, pressure)` returning a `Potential+` (a `Vector+` covector) | `1e94072d` |
| `thermodynamics/generic` (notebook and test check) | check against `derivative` removed | `1e94072d`; test in `226b4458` (2026-11-05) |
| `thermodynamics/state_space` (`core.py`) | `NumpyContext`; `temperature_slope`, `pressure_slope` written out as `Potential+` covectors; the heating direction is `constraint / (temperature_slope ^ constraint).dual()` instead of a solve against a stacked field of forms | `e99640be` (2026-11-13) |
| `thermodynamics/heat_cycles` (`core.py`, `scenarios.py`) | `NumpyContext`; `temperature_of`, `pressure_of`, `potential_slopes` in closed form; stroke tangents written out ("Differentiating V = exp(S - c ln T) ... gives dV = V * (dS - c dT / T)"); circulations are `temperature_slope ^ mv.s` | `e99640be` |
| `thermodynamics/phase_change` (`core.py`) | `NumpyContext`; Newton with hand-written `slope` and `mismatch_jacobian` (`State- <- State-`) | `e99640be` |
| `thermodynamics/entropy_production` (`render.py`) | `NumpyContext`; `core.py` has a hand-written `entropy_potential(state, ...) -> Potential` covector; how `render.py` draws the tangent from it I did not trace | `e99640be` |
| `electromagnetism/electrostriction/scenarios.py` (the convergence check) | check dropped from `scenarios.py`; `core.py` still calls `derivative` | `215fbf2d` (2026-11-14) |

In all the thermodynamics cases the pattern is the same: the gradient is no longer a form `Scalar+ <- State-` from
autodiff but a hand-written **covector element** `Potential = ga.gatype.vector()` (`Vector+`) that pairs with a
`State-` step by `&` (e.g. `heat_form & tangents`, HEAD `heat_cycles/core.py`:79). Tests of these examples were
also reduced to coverage tests (`226b4458`, `3de976c1`, both 2026-11-05), which removed every `derivative` call
from `tests/examples/`.

Going the other way: `examples/estimation/camera_fit.py` replaced `jax.grad` by `derivative` (`6d6b895f`,
2026-11-14). `examples/quantum/skyrmions` was added after the pin with a `derivative` check (`4db2d855`) and lost
it the same day (`89cbb910`, "the effective field written out without a check against JAX's derivative").

### 2.4 Hits that are not numga's `derivative`

| File | What it is | HEAD |
|---|---|---|
| `examples/electromagnetism/eddy_brake/core.py` (pin :321, HEAD :112) | a local variable `derivative`, the mesh's exterior derivative, applied to a potential | unchanged |
| `examples/fluids/vortices/core.py` (pin :73, HEAD :60) | local `def derivative(gradients)`, the geometric derivative by contraction | unchanged |
| `examples/fluids/wing/core.py`:108 | local `def derivative(gradient)` | renamed `geometric_derivative` (`3afc86df`) |
| `examples/mechanics/tides/core.py`:136 | local `def derivative(tides)` | renamed `gravity_derivative` (`a674a0d5`) |
| `examples/mechanics/rattleback/core.py`:124, `examples/mechanics/lie_integrators.py`:145 | local RK stage functions | renamed (`a674a0d5`) |
| `tests/examples/optics/test_photoelasticity.py`:83 (pin) | a finite-difference variable | |

---

## 3. SciPy optimizers

`scipy.optimize` is imported in exactly three places at each revision.

| Example | Pin | HEAD | Call and options |
|---|---|---|---|
| `mechanics/freeform` | `examples/mechanics/freeform/numerics.py`:28–29, `minimize_state` | same lines, renamed `minimized_state` | `minimize(evaluate, lower.T @ initial.kernel.reshape(count), jac=True, method="L-BFGS-B", options={"maxiter": n_iterations, "ftol": tolerance, "gtol": tolerance})`; `N_ITERATIONS = 30`, `TOLERANCE = 1e-7` (pin `scenarios.py`:38–39; HEAD `n_iterations = 30`, `tolerance = 1e-7`, :40–41); no bounds; one solve per implicit time step, 200 steps; 4 corners × 9 modes × 3 = 108 variables |
| `surfaces/weighted_dual` | `scenarios.py`:71 and :83 | moved to `numerical.py`:41 and :69 | `linprog(c, A_ub=..., b_ub=..., A_eq=..., b_eq=[n], bounds=[(0.5, 2.0)] * n + [(None, None)])` (default method); `minimize(f, start, jac=lambda w: 2 * (w - start), method="SLSQP", constraints=[LinearConstraint(rows, margin, np.inf)], bounds=[(0.5, 2.0)] * n)`, n = 32. Plain arrays, "outside the algebra" |
| `mechanics/hanging_chain` (notebook) | `brentq` | `brentq` | `brentq(lambda radius: 2 * radius * np.sinh(span / (2 * radius)) - length, span / 20, 100 * span)` for the reference catenary only; the chain itself is solved by Newton with `derivative` |

Details of the freeform L-BFGS boundary (identical at both revisions apart from names):

```python
matrix = metric.kernel.transpose(0, 2, 1, 3).reshape(count, count)     # <- Mass: (Vector+ <- Antivector-)[controls <- controls]
lower = np.linalg.cholesky(matrix)
def evaluate(coordinates):
    values = np.linalg.solve(lower.T, coordinates).reshape(shape)       # <- x = L^-T y
    state = initial.context.extensor(initial.gatype, values)
    energy, gradient = objective(state)                                 # <- (Scalar+, Vector+[controls])
    return float(energy.to_array()), np.linalg.solve(lower, gradient.kernel.reshape(count))   # <- g_y = L^-1 g
```

* The metric is `mass / TIME_STEP**2`, so L-BFGS runs in mass-whitened coordinates; the state is
  `Antivector-[controls]`, the gradient is passed as the **covector element** `Vector+[controls]` (a force), and
  the two are contracted coefficient by coefficient. That equals `force & displacement` here because the states are
  built as duals of vectors (`mv.vector(...).dual()`) in VGA3D **(derived)**.
* The gradient is hand-written in `core.potential` (elastic stress pulled back by `sampling.field(0).adjugate()`);
  **no autodiff**. At HEAD the objective is `jax.jit`-compiled and values are moved with `.materialize(context)`
  (`scenarios.py`:68–89), still without `derivative`.

The other examples asked about use no SciPy optimizer at either revision:

| Example | Solver |
|---|---|
| `electromagnetism/electrostriction` | Newton, 4 steps, gradient and full Hessian from `derivative`, `curvature.solve(gradient)` |
| `estimation/camera_fit.py` | fixed-step gradient descent, 600 steps, step 0.25 (`jax.grad` at the pin, `derivative` + `adjugate` at HEAD) |
| `estimation/multiview` | hand-written Gauss–Newton: `curvature = (cones(motion) & motion).sum(axis=0)`, `slope = (cones(local_centres) & motion).sum(axis=0)`; pin `core.py`:74 `step = curvature.lstsq(-slope, rcond=1e-4) * free_cameras`; HEAD `core.py`:73 `step = curvature.solve(-slope) * free_cameras * stretch` with a step cap; a joint variant eliminates landmarks by a Schur complement. Autodiff only in the pin's test |
| `surfaces/koebe` | hand-written Gauss–Newton, 6 steps, minimum-norm step `circles - jacobian.adjoint()(jacobian(jacobian.adjoint()).solve(residual))` (metric adjoint; pin `core.py`:77, HEAD :54); then a fixed-point iteration, 8 steps. `scipy.spatial.ConvexHull` only |
| `mechanics/hanging_chain` | Newton, 8 steps, with `derivative` (above) |

`least_squares`, `root`, `fsolve`, `minimize_scalar`: no hit at either revision.

---

## 4. Pairings: `adjugate`, `trace`, `dot`, `antidot`, `antinorm`

Commits on `numga/extensions/{systems,trace,_linalg,norms}.py` since the pin: `f75cc557`, `e51d487f`, `4e5f35cc`
(all 2026-11-05, merged by `ae50f718`, `a48743ba`, `bec30a4f`), then docstring-only `88888774`, `f3699fd3`,
`1b555076`. Docs: `d46177d7` (2026-11-05, "the dot by orientation and the antinorm in the conventions"),
`1f8c41f0` (2026-11-06, concept pages moved to `articles/`), `1d82415f`/`1d4a9089` (house style).

### 4.1 `adjugate` — commit `4e5f35cc` "The adjugate and the trace read every pairing with its extrinsic factor first"

Pin, `numga/extensions/systems.py`:69–97 — one formula, complement on the left of both pairings:

```python
"""The map on complements that incidence carries over: A.adjugate()(c) & x == c & A(x).
...
Applied twice it returns A up to the swap signs of the two pairings: c & x and x & c differ by a
sign in even dimensions for odd grades, so in PGA3D the adjugate of the adjugate of a
`Point <- Twist` is its negative. ..."""
on_input, output_complement = _adjugate_pairing(value.gatype)
return on_input.solve((output_complement & value).cast(value.algebra.subspace.scalar()))
```

HEAD, `numga/extensions/systems.py`:87–110 — four cases, keyed by the orientations of the map's two axes:

```python
"""... `A.adjugate()(c) & x == c & A(x)` between intrinsic spaces,
`x & A.adjugate()(c) == A(x) & c` between extrinsic spaces,
`A.adjugate()(c) & x == A(x) & c` from intrinsic to extrinsic, and
`x & A.adjugate()(c) == c & A(x)` from extrinsic to intrinsic.

In even dimensions swapping complementary grades flips sign on odd grades, so fixing
extrinsic-first pairings ensures `A.adjugate().adjugate() == A`, keeps pulled-back positive
forms `G.adjugate()(M(G))` positive, and needs neither a metric nor a non-null pseudoscalar."""
on_input, on_output = _adjugate_pairings(operator.gatype)
return on_input.solve(on_output.bind({1: operator}))

def _adjugate_pairings(gatype):
    return tuple(_reading(_complement(space), space) for space in (gatype.derive.axis(1), gatype.derive.output))
def _complement(space):
    return space.algebra.gatype.oriented((space.output_subspace.complement(),), (space.orientation.flipped,))
```

with the pairing itself in `numga/extensions/_linalg.py`:22–36 (new):

```python
def _reading(first: GAType, second: GAType) -> Extensor:
    """Complementary nullary types pair via `&` with the extrinsic factor placed on the left when
    orientations differ, ...; matching orientations keep the given argument order."""
    if first.orientation is Orientation.extrinsic or second.orientation is Orientation.intrinsic:
        return (first & second).cast(scalar)
    swapped = (second & first).cast(scalar)        # <- then its two inputs are transposed back to (first, second)
```

`docs/conventions.md` at HEAD, lines 93–104, gives the swap rule and the relation to the pin's definition `L`:

```python
b & a == a & b                  # n odd
b & a == a.involute() & b       # n even
```

"In general, `T.adjugate()` equals `L` composed with the grade involute on every extrinsic side of `T` (on the
output of `L` when `T`'s input is extrinsic, and on the input of `L` when `T`'s output is extrinsic). In even
dimensions the two therefore differ by a sign whenever `T` has an odd number of odd-grade extrinsic sides: for a
planar gradient `Vector+ <- Scalar+`, `L == -T.adjugate()`".

Stated invariants at HEAD (line 100): `T.adjugate().adjugate() == T`; **`T(S).adjugate() == S.adjugate()(T.adjugate())`**;
a form symmetric under the reading is its own adjugate; a positive form pulls back to a positive one. All four are
tested over odd and even, degenerate and non-degenerate algebras in `tests/test_adjugate_parity.py` (new, 237
lines), in the single form `reading(A.adjugate()(c), x) == reading(c, A(x))`.

Result type is unchanged ("axes swapped and complemented, each orientation flipped", `docs/orientation.md`:135 at
HEAD, :141 at the pin). Field maps and sparse maps follow the same rule with sites/rows-columns exchanged
(`numga/extensions/fields.py`:195, `numga/sparse/extensor.py`:406, `numga/sparse/numeric.py`:98).

### 4.2 `trace` — same commit `4e5f35cc`

* Pin `docs/conventions.md`:74: "`T.trace(1, 2)` is the trace of the map `M` with `T(x, y) == M(x) & y`".
  Code, pin `numga/extensions/trace.py`:123: `incidence = algebra.operator.regressive(first_axis, second_axis)`.
* HEAD `docs/conventions.md`:112: "the trace of the map `M` defined by `T(x, y) == M(x) & y`, or
  `T(x, y) == y & M(x)` when only `y` is extrinsic, so a form traces to the same value with its inputs in either
  order." Code, HEAD `trace.py`:117: `pairing = _reading(first_axis, second_axis)._kernel.values[0]`.
* Output-against-input trace (the matrix trace of `V <- V`) is unchanged. The lift identity changed side:
  pin `f.trace() == (Antivector & f).trace(1, 2)`, HEAD `f.trace() == (f & Antivector).trace(1, 2)`.
* `contract` (the metric pairing of two inputs of one space) is **unchanged in code** (`first.metric.default`, the
  symmetric reverse product, both revisions); only its description changed from `M(x).dot(y)` to
  `M(x).scalar_product(y.reverse())`, because `dot` no longer means that on intrinsic spaces.

`trace` pairs two inputs of *complementary* spaces, so it does not apply to a Hessian `Scalar <- (A, A)`; that
needs `contract` or a metric partner.

### 4.3 `dot` — commit `e51d487f` "Dot reads its operands by their orientation"

* Pin `numga/operator/factory.py`:193–198 and `docs/conventions.md`:36: "`a.dot(b)` is the scalar part of
  `a * ~b`", for any operands, no orientation check.
* HEAD `numga/operator/factory.py`:244–284:

```python
if left.orientation is not right.orientation:
    raise GATypeError(
        f"dot takes operands of one orientation; got {left.orientation.name} and {right.orientation.name}: "
        "an extrinsic value and an intrinsic one pair by the regressive product, extrinsic & intrinsic")
if left.orientation is Orientation.extrinsic:
    return self._dot(left, right)             # <- scalar part of left * reverse(right), as at the pin
return self._dual_dot(left, right)            # <- left.dual().dot(right.dual())
```

  `docs/conventions.md`:46–52 at HEAD: "`a.dot(b) == a.dual().dot(b.dual())    # a, b intrinsic` so that a
  direction's dot with itself is its squared length in space, spacetime and projective algebras alike. An extrinsic
  value and an intrinsic one have no dot; they pair by `&`." The docstring adds: metric dual in a non-degenerate
  algebra, complement in a degenerate one; the two readings "differ by the sign of the antiscalar's own reverse
  product, agreeing in space and opposing in spacetime". Result orientation: extrinsic (`docs/orientation.md`:76).
* So `dot` is **changed for two intrinsic operands** (and now refuses mixed orientations, which the pin accepted).
  Example follow-up `09940cfe`: `Point.dot(Point)` / `Antivector.dot(Antivector)` as the metric forms of
  crystal_waves, earthquake, curvature.

### 4.4 `antidot` — added and withdrawn the same day

`f75cc557` (12:17) added `antidot`, "the dot of the operands' duals as one operator"; `e51d487f` (13:57) folded it
into `dot`: "The antidot goes as a name of its own; antinorm is the root of a value's own dot." At HEAD there is no
`antidot` method; the word survives only as an internal operation label in `numga/wgsl/dialect.py`:1276
(`lambda x: x.dot(x)`). Not present at the pin.

### 4.5 `antinorm` — added by `f75cc557`, redefined by `e51d487f`

Not present at the pin. HEAD `numga/extensions/norms.py`:59–63:

```python
@Extensor.antinorm.register(GATypePattern(arity=0))
def antinorm(value: Extensor) -> Extensor:
    """The antinorm is the scalar square root of `value.dot(value)`, ... returning `NaN` where `value.dot(value)` is negative."""
    return value.dot(value).square_root()
```

`norm`, `norm_squared`, `normalized` are unchanged (symmetric reverse product `value * ~value`). On a projective
point `norm` is the weight and `antinorm` the bulk; on a direction `antinorm` is its length
(`docs/conventions.md`:70–80). Examples switched lengths of directions to `.antinorm()` (e.g. electrostriction
HEAD `core.py`:75–76 `(bond_ends * positions).antinorm()` where the pin had `.squared().square_root()`).

### 4.6 What this means for a gradient and a step

**The pairing between a kind and its complement at HEAD.** The complement of a kind `A` is the complementary blades
with the orientation flipped (`_complement`, `GAType.derive.dual`). The two pair by the regressive product, read
**with the extrinsic factor first**, to a `Scalar+`: `extrinsic & intrinsic` (`docs/orientation.md`:104:
"Complementary elements pair by the regressive product, extrinsic first (`rate & momentum`), producing `Scalar+`").
No metric enters. At the pin the adjugate and the trace instead put the *complement* first whatever its
orientation (`c & x`); the two conventions agree in odd dimensions and differ by the grade involute of a factor in
even dimensions.

**A gradient form applied to a step: unchanged.** `derivative` returns the form `Scalar <- (A,)` whose last axis
carries `A`'s subspace and orientation; a step is paired with it by binding, `gradient(step)`, a contraction of
coefficients along that axis. Neither `&`, nor `dot`, nor `adjugate` is involved, and the code is identical at both
revisions. Likewise unchanged:

* Newton: `curvature.solve(gradient)` — `solve_form`, "Solve value(x, y) == rhs(..., y) for all y"
  (pin `systems.py`:146–149, HEAD :147–152), a coefficient system built from the forms' kernels;
* steepest step under an explicit metric form: `metric.solve(slope)` (`tests/test_fields.py`:160–161 at HEAD; the
  site-by-site broadcast of this solve is new, `29c049d5`, 2026-11-04);
* the metric adjoint: `T.adjoint()(b).scalar_product(a) == b.scalar_product(T(a))` at both revisions.

**A gradient turned into an element: sign changes in one case (derived, not executed).** Upstream's idiom is
`gradient.adjugate()(antiscalar)` with `antiscalar = mv.scalar([1]).dual()` (hanging_chain notebook at both
revisions; `camera_fit.py`:59 at HEAD). For `g : Scalar+ <- A` and the resulting element `f` in the complement of
`A`:

| `A` | pin | HEAD | difference |
|---|---|---|---|
| intrinsic (points, directions, `Point-`) | `f & x == g(x)`, `f` extrinsic | `f & x == g(x)` (case "extrinsic <- intrinsic": `T.adjugate()(c) & x == T(x) & c`) | none |
| extrinsic, grade `k` | `f & x == g(x)`, `f` intrinsic, intrinsic factor first | `x & f == g(x)` (case "extrinsic <- extrinsic") | `f_HEAD = (-1)^k f_pin` in an even-dimensional algebra; none in an odd-dimensional one |

This uses `s & I == I & s == s` for a scalar `s` and the unit antiscalar `I` (from `a ^ b == (a & b) * antiscalar`)
and the documented swap rule; it agrees with the documented relation to `L` quoted in §4.1. So forces from an
energy of positions (`force & displacement == work`, hanging_chain) are the same at both revisions; a gradient with
respect to an extrinsic *vector* in VGA2D, PGA3D or STA would flip sign; with respect to an extrinsic *bivector*
(twists, generators) it would not. `camera_fit` at HEAD then applies `.dual()` to get a `Bivector+` step; I did not
verify the sign of that last step (the example asserts that the descent converges) **(unsure)**.

**Transpose of a product.** HEAD documents and tests `T(S).adjugate() == S.adjugate()(T.adjugate())` and
`T.adjugate().adjugate() == T` in every dimension. At the pin the reversal of composition also held for its
one-sided definition **(derived: both pairings were read the same way)**, but the adjugate was an involution only
up to sign ("in PGA3D the adjugate of the adjugate of a `Point <- Twist` is its negative"), and a symmetric form
equalled its adjugate only "up to that swap sign". A reverse-mode sweep built on pullbacks through `&` should use
the HEAD reading if it wants `adjugate` to be its transpose with no dimension-dependent signs; a sweep built on
binding into forms (as `derivative` is, through raw kernels) is indifferent to the change.

**Metric choices that did change meaning.** Any code that takes `x.dot(y)` of two intrinsic values (e.g. a
line-search or L-BFGS inner product on positions) gets the dual's metric at HEAD instead of the scalar part of
`x * ~y`; mixed orientations now raise. `contract` and the default partner of `eigh` still use the symmetric
reverse product.

### 4.7 Other documentation on orientation and pairings since the pin

* `docs/conventions.md` (95 → 124 lines): Dot by orientation, a Norms section with `antinorm`, the four-case
  adjugate, extrinsic-first trace, contraction and spectra phrased by `scalar_product(... .reverse())`.
* `docs/orientation.md`: new rows "`a.dot(b)`, `a.antinorm()` | equal orientations required; extrinsic output",
  `rate.dot(momentum)  # GATypeError`, a "Pairings and sizes" paragraph, `.derive.dual`.
* `docs/fields.md`:74: "`.adjugate()` does the same with `&` read extrinsic first"; :82, table row "`metric.solve(slope)` | solves `Scalar+ <- Bivector+[n]` site by site against `metric`".
* `articles/regressive_product.md`:91: "Differentiating the extrinsic-first quadratic energy `(a & map(a)) / 2`
  (for extrinsic inputs) or `(map(a) & a) / 2` (for intrinsic inputs) gives `((map + map.adjugate()) / 2)(a)`,
  which reduces to `map(a)` when `map` equals its adjugate, and both pullback `T.adjugate()(map(T))` and
  pushforward `T(map(T.adjugate()))` preserve that symmetry". `articles/complementarity.md`:29–37 states the same
  congruences and `measurement & T(variation) == T.adjugate()(measurement) & variation`.
* `9e3b2e65` (2026-11-02) "Pairings in house style: stiffness, kinetic and Laplacian forms read by the regressive
  product and pulled back by adjugates" — e.g. `examples/mechanics/freeform/weights.py`: pin :57
  `gradients_at_samples.adjoint()(...)`, HEAD :58–61 `.adjugate()` of forms into `Antiscalar- <- Scalar+`.
* Sparse plain-number maps are transposed with `.adjugate()` at HEAD (`numga/sparse/numeric.py`:98) where the pin's
  examples wrote `~SparseExtensor.selection(...)` (koebe pin `core.py`:64 vs HEAD :43).

---

## 5. The 2.0.0 release

* Already released: commit `6c352d80` (2026-11-15) "Prepare 2.0.0 release metadata and PyPI distribution builder"
  (`pyproject.toml` `2.0.0a0` → `2.0.0`, `CITATION.cff`, `CONTRIBUTING.md`, `.github/workflows/publish.yml`,
  `tools/package.py`); annotated tag `v2.0.0` on `3cd4ea14` (2026-11-16); GitHub release "numga 2.0.0" published
  2026-11-16.
* The release text (GitHub API, public) lists extensors with orientation tracking, "linear solvers, eigensolvers,
  adjoints and metric-free adjugates", backends, topology, docs. It mentions **neither derivatives nor
  optimizers**.
* There is no changelog, release-notes or migration file in the repository (`git ls-tree -r HEAD`), and
  `README.md` / `CONTRIBUTING.md` say nothing about derivatives.
* Dependency floors moved: `jax>=0.4` → `jax>=0.5`, `scipy>=1.10` → `scipy>=1.13`.
* In the 54 commits after the tag, the only change to `numga/backend/jax.py` is `7871f64d` (2026-11-29), which
  registers `MultiChain` as a JAX pytree; `derivative` is untouched. The only docs describing `derivative` are its
  docstring, the module docstring and `docs/fields.md` "Derivatives with respect to a field".
* All the pairing changes of §4 (2026-11-05) are **inside** 2.0.0; the pin predates them.

---

