# numga's examples in gax

The examples of [numga](https://github.com/EelcoHoogendoorn/numga) (Eelco Hoogendoorn's Python
geometric algebra library), ported to gax: all of them as of numga `6e6dbaa4`, 189 binaries, each a small
animation, each with numga's tests and the numeric checks of its scenarios. The math of each example is a module that does not
touch the drawing code (numga checks the same of its own).

```sh
cargo run --release --bin mechanics_spinning_top          # a window; space pauses, r restarts
cargo run --release --bin mechanics_spinning_top -- --gif top.gif
cargo run --release --bin mechanics_spinning_top -- --png top.png --at 2.5
cargo test --release                                       # every example's tests
```

The shared drawing code (`src/`) draws with light, as `examples/warp` does (the shared
`gax-colour` crate): every colour is a light, a PGA3D point whose weight is its intensity; strokes
add their light with a glow, fills and images cover by their opacity, and the canvas is shown
through AgX. It is gax down to the pixels: pixels and rectangles are PGA2D points, axes and views
are point maps, a camera projects by meeting its rays with the image plane, and distances are the
norms of joins. On top: plot axes with contours and OkLab colormaps, a depth-sorted 3D scene, and
cameras posed by gax motors.

| area | examples |
|---|---|
| mechanics | `area_transport`, `articulated`, `bending`, `composite_strip`, `crystal_waves`, `earthquake`, `elastica`, `foucault`, `freeform`, `hanging_chain`, `hollow_top`, `inertia` (with `simplex`), `kepler`, `manipulability`, `modal_xpbd`, `modes`, `odd_elasticity`, `rattleback`, `riccati`, `robot_arm`, `rolling_ball`, `seismic_waves`, `shells`, `slip_systems`, `spinning_top`, `stress`, `symmetry`, `tennis_racket`, `tides`, `tricycle`, `xpbd` (the Lie-group steppers are `src/shared/mechanics_lie.rs`) |
| fluids | `convection`, `dec_stokes`, `eigen_fluids`, `electrokinetics`, `floating`, `jeffery`, `kirchhoff`, `liquid_crystals`, `mhd_sphere`, `projective_sphere_flow`, `saltfingers`, `smoke_rings`, `sphere_vortices`, `stokes_swimmer`, `superfluid`, `vortices`, `wing` (the periodic strip is `src/shared/fluids_strip.rs`, the forms of a liquid layer on it `src/shared/fluids_layer.rs`) |
| optics | `black_sandwich`, `coating`, `crystal_diffraction`, `lens_camera`, `photoelasticity`, `rainbow`, `specular_caustics`, `thin_lens` |
| geometry | `bezier`, `fitting`, `origami`, `projection`, `registration`, `rubiks_cube`, `scenegraph`, `sundial`, `three_point_pose` |
| estimation | `camera_fit`, `epipolar`, `kalman`, `multiview`, `odometry`, `pose_diffusion` |
| quadrics | `cayley_klein`, `cga_spherical_quadrics`, `conformal_elliptical`, `csg_raytracer`, `cyclides`, `elliptic_physics`, `gaussian`, `glass_cyclide`, `quadric_collision`, `quadrics`, `s3_raytracer`, `spherical_quadrics` |
| surfaces | `arap`, `connections`, `developability`, `dirac_kahler`, `dirac_waves`, `frame_fields`, `k_surfaces`, `koebe`, `minimal_surfaces`, `motor_loop`, `projective_loop`, `qem`, `reciprocal`, `regge_calculus`, `skinning`, `spin_transformations`, `surface_curvature`, `weighted_dual`, `whitney_forms` (numga's simplicial mesh is `src/shared/simplicial.rs`) |
| math | `doubled_algebra`, `e8`, `e_series`, `eight_conics`, `extensor_representations`, `fractals`, `g2_rolling`, `hopf`, `invariant_decomposition`, `isospectral_drums`, `klein_quadric`, `octonions`, `pascal`, `penrose`, `poncelet`, `reflections`, `spherical_synchronization`, `spin_groups`, `triality` |
| relativity | `curvature`, `dirac`, `gps`, `gravitational_lensing`, `gravitational_waves`, `impulse`, `kerr`, `ligo`, `moving_mirror`, `radar`, `spinors`, `terrell`, `thomas_precession`, `twistors` (the 600-cell of `gravitational_waves` is scipy's hull upstream and is read from the oracle's fixture; its shaders' ray walk, camera, aberration and retardation run on the CPU in gax's kinds) |
| quantum | `affine_toda`, `condensate`, `graphene`, `hubbard_dimer`, `hubbard_ring`, `kane_mele`, `kitaev_wire`, `magnetic_resonance`, `neutrino_isospin`, `particle_charges`, `process_tomography`, `skyrmions`, `stabilizer`, `superconductivity`, `two_spins` |
| electromagnetism | `beltrami_fields`, `constitutive`, `dynamo`, `eddy_brake`, `electrostriction`, `fresnel`, `induced_charge`, `induced_dipoles`, `josephson`, `lie_advection`, `magnetic_bottle`, `magnetic_materials`, `maxwell`, `moving_charge`, `piezoelectric`, `second_harmonic`, `superconductor` |
| orientation | `conformal_circle`, `mechanical_work`, `mirror_energy`, `normals`, `optical_rotation`, `spinning_wheel`, `wu_experiment` (intrinsic and extrinsic elements under a mirror, ADR-051) |
| thermodynamics | `contact_geometry`, `entropy_production`, `flame`, `generic`, `heat_cycles`, `magnetotransport`, `paramagnetic_salt`, `phase_change`, `property_charts`, `rubber_band`, `ruppeiner`, `semiconductor_devices`, `snowflake`, `state_space`, `thermocouple` (Grassmann algebras, every generator squaring to zero; the charts are `src/shared/thermodynamics_charts.rs`; the transport on a sheet and the salt have spacetime with a degenerate direction for entropy, `src/shared/thermodynamics_transport.rs`; the flame and the snowflake have the projective plane with degenerate directions for a parcel's volume, its fuel or ice, and its heat; the devices have the projective spacetime of a line and of a plane with null directions for electrons, holes, heat and light, one body of math on both algebras) |

Binaries are named `<area>_<example>`, the area numga's at `6e6dbaa4`. `maxwell` is numga's of `7dff347`:
numga has since folded its stress-energy into `constitutive` (6e38d341).

## Differences from numga

* **Conventions.** gax's dual and regressive product are metric-free (ADR-009), and numga's
  regressive product is too since `f9ced1bf`. numga's `dual()` is gax's `hodge()` in a
  non-degenerate algebra and gax's `dual()` in PGA (in a degenerate spacetime `dual()` with
  a sign on the blades that hold `t`: guide section 17). numga's `adjugate()` and
  `trace(1, 2)` are gax's, both reading a pairing with its extrinsic factor first (ADR-075),
  its `antinorm` is gax's (ADR-076), and its `dot` is `metric` for extrinsic operands, which
  gax keeps for all (ADR-073). Since numga `93c2ae3` its PGA3D has gax's basis and no sign
  differs; ports written before that note the signs of their time (joint torques, the
  orientation of a joined axis).
* **STA's signature.** numga's STA was `t+x-y-z-` when most spacetime ports were written, and
  is `x+y+z+t-` since f9ced1bf; gax's `sta` followed (ADR-055), with numga's blades in numga's
  order. The older ports compute numga's physics of then in the new signature: a timelike
  vector squares to `−1`, and the comments say where a sign or a reading changed.
* **Random streams.** numpy's streams cannot be reproduced; the ports draw from `rand`'s seeded
  generator (`src/rng.rs`), and where a check depends on the draw (epipolar, three S³ scenes of
  elliptic physics, the tides' stars) the seed is chosen and the reason given in a comment.
* **Algebras beyond gax's.** numga's STA2D `x+y+t-` is gax's `sta2d` (`x y t` are `e1 e2 e4`,
  its ports read points as antivectors in a small module of their own), its diagonal CGA3D
  `src/shared/quadrics_diagonal_cga.rs`, E8's R(8,0) `src/shared/math_e8.rs`; particle charges'
  Cl(10,0), above gax's nine dimensions, runs in its even subalgebra Cl(0,9).
* **Meshes.** numga's `examples/mesh.py` is `src/mesh.rs`: meshes whose vertices and quantities
  are gax fields and whose incidence operators are sparse field maps. Where numga calls scipy,
  the ports use gax: the disks' Delaunay triangulation and the convex hull of koebe and weighted
  dual are written with gax's orientation predicates; koebe's `least_squares` and BFGS are
  Gauss-Newton steps of sparse least-squares solves and Newton's method on gax's derivatives;
  weighted dual's `linprog` and SLSQP are a log barrier on gax's sparse solves.
  numga's stock shapes at its head (`examples/util/shapes.py`) are `src/shapes.rs`: `box2`,
  `box3`, `disk`, `torus`, `flat_torus`, `sphere`, `ball`, on gax's constructors
  (`Topology::grid`, `torus`, `rings`, `cone`, `product`), which number vertices and simplices
  as numga's `Simplicial` does, so a port on one of them compares with a fixture entry by entry
  (`fixtures/numga_shapes.txt`). The shapes whose simplices come out of scipy (the Delaunay
  disks, the convex hulls, the polytopes) keep the ports' own order; the sphere's icosahedron
  is listed as the oracle printed it.
* **Missing tools in gax** are written locally: polynomial roots (cyclides), quadrature (lensing,
  curvature, spin transformations), an L-BFGS and a Halton sequence (freeform); TODO.md's
  Phase 13 lists what gax should take over. Taken over since: Kirchhoff's Gauss–Legendre rule
  (`gax::quadrature`), the Beltrami fields' dense Jacobi eigensolver (`SparseMap::eigh_all`),
  DEC Stokes's and piezoelectricity's flattened saddle points (`BlockMap`), connections' shift-
  invert iteration (the sparse `eigh`), epipolar's least squares in a metric (`Form::lstsq_in`),
  and the correlations solved through `undual()` (field solves in the cells' pairing). Generalized eigenproblems against a singular metric are
  solved exactly with the forms' roles swapped in `eigh`. Complex coefficients and the
  eigenvalues of non-symmetric maps, first written locally, are now gax's (`gax::Complex`,
  `eigvals`; ADR-042).
* **Found on the way.** numga `7dff347`'s table of turn senses in Kane-Mele gave every turn the
  sign opposite to its geometry (numga's newer bond commutator has it right; the port follows).
  numga's constitutive renderer animates the waves `s t − z` along `+z`; in numga's own algebra
  they travel along `−z`, and the port draws them so.
  numga `6e6dbaa4`'s convection and salt fingers pair a closed strip with an opened one by the
  index of the triangle, and the two cut the squares of the seam along different diagonals:
  the seam's triangles get another triangle's geometry, and a linear temperature conducts
  there (0.47 on 5 by 4 vertices, where the form's largest coupling is 5.6). The ports pair the
  strips by position (`src/shared/fluids_strip.rs`) and keep numga's numbers in a test each.
  numga `6e6dbaa4`'s vortices on the sphere carry their circulation as the bivector's size, and
  its midpoint step takes the flow of the plain average of a vortex and its successor, which is
  shorter than either by the cosine of half the angle between them: during a step the vortices
  induce a little less than their circulation (1e-5 after a step of the leapfrogging pairs,
  6e-4 after a hundred). The port scales the middles back to the circulations and keeps
  numga's numbers for both in a test.
  numga's odometry writes its Jacobian out without the logarithm's derivative, so its
  Gauss-Newton steps end 9e-4 of a standard deviation (the planar lap) and 3e-4 (the spatial
  one) from where the objective's gradient vanishes. The port takes the Jacobian from the
  mismatches themselves (`gax::field::jacobian_of_terms`) and keeps numga's in a test, where it
  reproduces numga's iterates on numga's graphs (`fixtures/numga_odometry.txt`).
  numga `6e6dbaa4`'s pile of photoelastic beads leaves a stretch in the friction spring of
  every pair that does not touch (`pile.contacts`, whose description says "nothing where
  nothing touches"), so a contact that forms has no damping along it in its first step. The
  port keeps a stretch only where two surfaces touch; on a pile of five beads the two agree to
  round-off until a contact forms and are 0.09 mm apart 950 steps later
  (`fixtures/numga_photoelasticity.txt`). numga sums the beads' stress deviators in a shader
  with no reference on the CPU; the port's sum is gax, held in a test against the principal
  stresses of the disk's stress for the same contacts.
  numga's lens camera up to `35797de` traced the blur outline against its directions: the
  cone's form paired point first negates the quadratic's coefficients in PGA3D, so its
  `(root - b) / a` was the step to the far side. `6e6dbaa4` pairs plane first and its samples
  lie along their directions; the port takes the positive step whatever the pairing's sign,
  and a test holds both roots against numga's numbers (`fixtures/numga_lens_camera.txt`).
  numga's rainbow calls its `time` the direction "pairing to +1 with unit-frequency
  sunlight"; `sunlight_wave & time` is −1 (`fixtures/numga_rainbow.txt`), which nothing
  depends on, the frequency entering squared.
* **Scale.** Large batches are scaled to stay interactive (crystal waves' headings, the
  dispersion scans, Kane-Mele's mass sweep), with the tests at numga's sizes where it matters;
  independent scans and runs at start-up are spread over the cores (`par_map`).
