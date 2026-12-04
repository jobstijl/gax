# TODO

Status of the work plan. `[x]` done, `[~]` in progress, `[ ]` open.

## Phase 0: research and design
- [x] Research log (`docs/research.md`) with appendices
- [x] Design record (`docs/design.md`)
- [x] Evidence for hypotheses 5 and 7 (unroll threshold, IEEE folding, generic straight-line codegen)

## Phase 1: vertical slice (PGA2D)
- [x] Exact blade products for any integer metric, with an independent oracle
- [x] Exact rational polynomials; layouts and operation tables
- [x] `gax-core`: `Coef`/`Real`, tuple `Slots` with the `HasCat` law, `Kind`, `Extensor`, `SlotArr`
- [x] Spec format and parser; emitter; regeneration tool plus the `--check` mode for CI
- [x] Binding (`of`), identity `slot()`, the generic `S: Slots` function
- [x] Simplifier: CSE, kernel extraction, square-sum completion, Gröbner verification
- [x] Tier-2 fused sandwiches (value and matrix paths, `Unit` variants)
- [x] Oracle tests for every generated kernel; hand-written extensor tests
- [x] First benchmark against glam

## Phase 2: broaden
- [x] PGA3D, VGA2D, VGA3D, STA, CGA3D pre-generated; STAP and CSTA behind their own features; CGA2D
- [x] `Sym`, the tracer with bounded expansion, `examples/traced` (build.rs)
- [x] SIMD lanes (`wide`), SoA benchmark
- [x] Solvers (LU, Cholesky, Jacobi eigh, generalized eigh, SVD), property-tested, branch free
- [x] Map/form methods: inverse, det, solve, svd, trace, eigh (a map's own, a form's against a metric), pairing solve
- [x] Value methods: norm, inverse, normalized, exp, log, sqrt (Study-number calculus)
- [x] `at::<I>`, `swap`, `fill` (type-level kind equality)
- [x] `algebra!` proc macro (STAP, CSTA tested)
- [x] exp/log for 5D algebras (CGA3D, STAP): Study functions with a general 4-vector direction
- [x] exp for 6D and up (CSTA): scaling and squaring in the product closure
- [x] exp in closed form from 6D to 9D (ADR-035, docs/log6d.md §12): `C (1 + T + T∧T/2 + …)` with `T` an interpolant of `tanh(√λ)/√λ` at the invariants, the log's root groupings over any analytic data, rotations beyond a quarter turn turned back; 9x to 90x faster from 7D on
- [x] exp in closed form in WGSL (6D, 7D): `study_exp6`, `study_exp6_turn` and `study_exp6_reach` next to `study_log6`, composed by `bivector_exp_closed` (halving, turning, squaring); 10–20x as accurate as scaling and squaring on a GPU but 6x slower (10 ns against 1.8 ns), so `bivector_exp` stays scaling and squaring in `f32`; in `f16` it is the closed form (scaling and squaring there is off by up to `4·10⁻²`)
- [x] exp and log of CSTA Poincaré motors (`Twist` to `Motor`): closed forms, since `Q²` is a scalar there
- [x] log for the full 6D conformal group (CSTA `Unit<Even>` to `Bivector`): in closed form through the cubic invariants (ADR-033, docs/log6d.md), 17x faster than inverse scaling and squaring; near a half turn it turns planes first (see Phase 5); for every 6D algebra (tested: R(6,0), R(3,3), R(5,0,1)) and in WGSL (`unit_even_log`)
- [x] Algebras up to 9D (ADR-034): plain sandwiches for versors over 32 coefficients, products over 4096 terms as table loops, long programs in blocks (rustc's debug info overflowed its stack), GPU layouts up to 64 coefficients
- [x] log in closed form in 7D (the cubic of 6D) and 8D/9D (a quartic: four groupings of the roots from the resolvent cubic, Newton steps on the factors, Chinese remaindering; turning up to four planes), tested on three algebras each in `gax-highdim-tests`, 7D in WGSL
- [x] Fixes found on the way: the 6D pair's product from the stable side (two planes near a half turn and a third gave a wrong log), series in a scaled variable (they overflowed f32 near a half turn, in Rust and WGSL)
- [x] Faster PGA3D exp/log: a real-trig path when the scalar part of `B²` is provably ≤ 0
- [x] Compact principal-inertia representation (`pga3d::PrincipalInertia`)
- [x] Prepared sparse sandwich maps; balanced summation trees
- [x] `mul_add` fusion in emitted programs (hardware FMA when available)
- [x] Multi-slot `trace_at::<I>`; outermorphism (wedge and vee, symbolic minors)
- [x] Better line sandwich kernel: investigated, kept at 58 mul (the rotate-then-translate factorization breaks the degree-2 homogeneity of drift-tolerant kernels, and restoring it costs the saving; performance.md)
- [x] Early exit in the Jacobi solvers and cheaper pivoting (eigh and SVD now faster than nalgebra)
- [x] A cheaper map inverse: scalar LU pivots with branches (`Real::SCALAR`), shared pivot reciprocals (now 0.6x nalgebra)
- [x] Emit fused code in a shape LLVM's SLP vectorizer handles well: the cause was `mul_add` (scalar FMA chains are not packed); `Tracer::fma(false)` emits plain products and sums, 15.5 ns against 24 ns fused and 21 ns generic for the rigid step; `mul_add` stays the default for loops and lanes (performance.md)
- [x] Division `a / b` (`DivBy`), embeddings between kinds (`From`, `Unit::widen`), `Motor::between` as `sqrt(b / a)` (ADR-029)
- [x] The generator runs its jobs in parallel: regenerating went from about 8 minutes to 34 s (ADR-030)
- [x] Compile time: one closure per product (CSTA 16.3 s to 13.9 s, release code unchanged), line tables in dev builds of gax (ADR-031)
- [x] Fuzzing: the solvers (inverse, det, solve, SVD, eigh) and the tracer (random programs against the generic code), as fuzz targets in CI and as fixed-sample tests
- [x] `Motor::between` on SIMD lanes and in WGSL (traced; the traced example's WGSL now links and validates with naga)
- [x] Tracer bugs found by the fuzzing: a reciprocal of zero made the relations inconsistent (a kernel returned the zero motor and verified); Gröbner bases and expansions without a work bound (a kernel never finished, one took 10 GB); the size cap now covers every strategy
- [x] CI records quick criterion runs on main (not gating)
- [x] Division by a `Unit` versor (its reverse), the division law in every symbolic law suite, `gax::select_lt` for any value or map, `ApproxEq`
- [x] Homomorphisms between the standard algebras as `From` (twelve, proved exactly), `Widen` for the ones that keep units, `from_images` for maps between any kinds, CGA `up`/`down`/`sphere` (ADR-032)

## Phase 2b: batch kernels
- [x] `batch` feature: runtime dispatch with fearless_simd 1.0 (SSE2, SSE4.2, AVX2, AVX-512, NEON, SIMD128, portable)
- [x] Lane types as `Coef`/`Real`; sound token handling through a private proof type
- [x] Vectorized f32 sin, cos, sinh, cosh, atan2, ln (bit-identical to the scalar `batch::math`)
- [x] Per-kind `Soa` storage (blocks of 16), AoS slice functions, uniform and per-element sandwiches
- [x] `Map`, `Kernel`, and batch forms of traced kernels (`Tracer::batch`), with broadcasting
- [x] Lane-for-lane tests on every level with remainders; benchmarks (default and native builds)
- [x] Built maps on batches: `BatchOf::of_slice` and `of_soa` for any one-slot extensor, as fast as a prepared motor

## Phase 3: quality and documentation
- [x] trybuild compile-fail tests (slot mismatch, wrong kind bound, non-square inverse)
- [x] numga fixtures cross-check
- [x] Property tests of algebraic laws on the generated types
- [x] Fuzz the spec parser (cargo-fuzz)
- [x] clippy (pedantic) clean; cargo-deny config; miri on core
- [x] CI workflow: stable plus MSRV on Linux/macOS/Windows, regen check, tests, clippy, deny, miri, fuzz, the example game (green on GitHub Actions)
- [x] README, guide (doctested)
- [x] Runnable rustdoc examples on more public items: every helper in `extras` (PGA2D, PGA3D), `Unit`'s methods, `NewtonStep`, `Prepare`, `Of`, `Log`, `Outermorphism`, the Study functions (75 doctests between gax-core and extras)
- [x] Examples: scene graph and camera; rigid body inertia and vibration modes; CGA/STA; spacetime (STAP, CSTA); inverse kinematics; batch particles
- [x] A small windowed game (`examples/asteroids`, its own crate)
- [x] `docs/performance.md` (first version)

## Phase 4: laws
- [x] `reassoc` (ADR-003 amended); the matrix is `v >> X::slot()`, no `to_matrix` (ADR-013 amended)
- [x] `Sym` law harness and `law_suite!`, generated per algebra: multicategory, linearity, lifting, versor action, outermorphism, trace, fill, tiers
- [x] Equivariance modulo the versor ideal, with the scale-factor table (`docs/law-factors.md`) and negative controls per algebra
- [x] Conjugation laws (ADR-026: spelled with existing operators); the slow ones `#[ignore]`d and run in CI
- [x] Adjoint through a signed-permutation pairing matrix; `Pairing::solve` property test
- [x] Suites for all standard algebras, STAP/CSTA behind features, PGA4D through `algebra!` (test-only spec)
- [x] `docs/laws.md` (each law linked to its test or marked [doc]), ADR-025, guide section "Laws you can rely on"
- [x] Law-based rewrites in the tracer measured (performance.md: none pays off)
- [x] Laws for versors with more than 8 coefficients: checked exactly on sampled unit versors (products of rational unit vectors), law L in laws.md; symbolic proofs over all of them stay out of reach
- [x] ...and proved by randomized identity testing over the prime field ℤ/(2⁶¹ − 1) (`gax::fp::Fp`, Schwartz–Zippel): eight uniform samples per law leave a failure unnoticed with probability below 2⁻⁴⁴⁰; the same for the plain sandwiches and composition of the 7D to 9D test algebras

## Phase 5: numerics
- [x] `docs/numerics.md`: the guarantee per tier, drift, determinism, transcendental edges, solvers, what is documented rather than fixed
- [x] Drift-tolerant `Unit` kernels (homogeneous again; +6% multiplications), ADR-020 amended
- [x] `Unit::renormalize_fast`, `Unit::mul_renormalized`, `NewtonStep`; the Newton identity proved symbolically
- [x] `check-units` feature (asserts unit inputs to certified kernels); CI runs the tests with it
- [x] Error-bound tier tests (`Program::error_bound`); the bound as a tiebreak in `compile_best`
- [x] `deterministic` feature (no FMA, pure-Rust elementary functions), ADR-027; bit-equality across SIMD levels in CI
- [x] Edge-case property tests for exp, log and normalize; fixed the `log` series (second-order error), the cancellation at the series boundaries, and the branch near a full turn
- [x] CSTA `exp`: squarings chosen from the norm, Newton renormalization; measured across norms
- [x] Solver agreement: LU bit-identical scalar vs lanes on nearly singular maps; eigh/svd within gap-scaled bounds
- [x] SIMD-friendly layouts for single values: lane-grouped products measured (the PGA3D motor product: a fifth faster with FMA and AVX2, half again slower without); not adopted, performance.md
- [x] Re-measure the timings in performance.md after the drift-tolerant kernels and the longer series (2026-09-29, idle machine: native runs of every benchmark)
- [x] Solver agreement on the native SIMD lane types: LU bit-identical on every level (`tests/solver_levels.rs`, through `batch::map`), eigh and svd within `c · n · ε · ‖A‖`
- [x] 6D log near and past half turns: planes near a half turn are turned by a quarter turn before the closed form (`log_turn_6d`), replacing inverse scaling and squaring, which missed by a central element (±1, ±I) or found no root (docs/log6d.md §5)
- [x] One-sided Jacobi (SVD, `pinv`, `lstsq`) leaves pairs of columns that are already orthogonal alone: found by the `solve` fuzz target, a rank-deficient map whose orthogonal pair of equal length was turned by an eighth of a turn every sweep kept singular values near 100 that should be zero; the SVD's convergence test is relative now, as the least squares' was

## Phase 6: shaders (WGSL/WESL)
- [x] WGSL target for the straight-line-program printer (`fma`, reversed `select`, abstract-float constants), golden tests
- [x] Language-neutral kernel records (`gax_gen::kernel`); WGSL modules per algebra (`gax::wgsl`, feature `wgsl`), plain WGSL and valid WESL; `wesl_public()` for `wesl` 0.5 visibility
- [x] GPU layouts: `{Kind}Gpu` and `GpuMat` with `bytemuck::Pod` (feature `bytemuck`), generated `const` layout assertions, naga layout test
- [x] `Tracer::wgsl`: traced kernels as WGSL (`FUSED_WESL`); `Traceable` WGSL spellings (kinds, units, scalars, arrays, tuples)
- [x] Tests: naga validation, WESL imports with stripping, CPU evaluation within error bounds, wgpu execution (lavapipe in CI)
- [x] `examples/wgpu`: instanced motors, traced particle kernel, GPU/CPU cross-check, benchmarks; ADR-028, docs/shaders.md, guide section
- [x] WGSL kernels for kinds over 16 coefficients (every kind; all nine modules evaluated on the CPU and eight on the GPU, within their error bounds)
- [x] Every `exp` and `log` in WGSL: the general and 5D Study functions, and CSTA's scaling-and-squaring `exp`; a cancellation in the complex square root fixed on the way (numerics.md)
- [x] WGSL modules for `algebra!` algebras (`WGSL_MODULE`, `WGSL_MODULE_F16`), and WGSL forms of their traced kernels (`package::{algebra}::Kind`)
- [x] `f16` variants: every WGSL module in `f16` (`gax::pga3d_f16`), `{Kind}Gpu16` with correctly rounded conversion, Study functions and norms in `f32`; every kernel checked on the GPU
- [x] Re-measure the CPU columns of the GPU benchmark on an idle machine (2026-09-29, load 0.4)

## Phase 7: warp, the game (examples/warp)
- [x] M0: Bevy as plumbing (dependency contract script, clippy disallowed types), own wgpu surface, fixed-step pure simulation, input boundary, CI job
- [x] M1: renderer core: SDF lines placed by motors in the vertex shader, HDR, bloom mip chain, AgX tonemapping, stroke font, GPU timestamps
- [x] M2: Plane vertical slice: ship, bullets, drifter/chaser/singularity (+ motes), warped-space lattice and particles as traced kernels on the GPU with a CPU twin, synthesized effects, drone/pulse music (plus soft percussion), offline music renders
- [x] M2 gate: the owner played it: fun (2026-09-28)
- [x] M3a: the full roster (evader, splitter, serpent, warden, carrier) with director formations
- [x] M3b: replays (quantized inputs, per-second state hashes), high scores with initials, menus, settings (shake, flashes, colour-blind schemes, volumes, full screen)
- [x] M3c: music layers from the multiplier (fragments, texture, octave doubling), effects on the beat
- [x] M4: Tunnel slice: a track of PGA3D screw motions, a PGA3D lattice on the wall, flight (reticle, barrel roll, throttle), a level camera with an FOV setting, drones, mines and turrets, shadow and lock/lead indicators
- [x] M4 gate: the owner played it: fun (2026-09-28)
- [x] M5: Tunnel complete (serpents, bonus gates, singularities that pinch the tunnel, replays and a table for the Tunnel, its own tempo), polish, attract mode, accessibility
- [x] M6: VERIFY.md complete, performance numbers (the Plane's and the Tunnel's CPU and GPU numbers, friction 1-18, the playtest verdict)
- [x] gax friction fixed from the game: ideal norms, sign-correct reflections, rotations between directions and look-at, the tracer's constant folding and two tracer bugs (VERIFY.md 4, 7, 8-11)
- [x] warp in gax throughout: lights as points, traced line shaders, the Tunnel and the Plane rewritten, phasor audio, a clippy ban on geometry by hand
- [x] The Tunnel renders through camera maps: one 4x4 per object and per wall ring (`Track::placement`), the frame interpolated once per object
- [x] More extensor use in warp: AgX's outset is `inset.inverse()` (folded when traced), OkLab's way out is the inverse maps, one `colour_map`; `across()` is the exact differential of the screen-to-section map
- [x] Tracer: solvers fold on constants (`all_lt` answers when nothing depends on the inputs), and arithmetic on named constants folds before the expansion limit makes it a node
- [x] gax friction: a tracer warning when a `Unit` argument's renormalization simplifies away (VERIFY.md 2); maps between algebras and `select_lt` (VERIFY.md 16, 17)

## Phase 8: matching numga's reach
- [x] Kind tables (ADR-036): `cast::<K>()` (projection and embedding by blade), `grade::<G>()`, and binding a smaller kind into a slot (`SubKind`), proved for every standard algebra (law M); slot lists up to 12
- [x] General inverse (ADR-037): Shirokov's characteristic-polynomial method in the product closure, for every kind without a closed form that has invertible values (CGA's and CSTA's `Even`, every `Multivector`); its degree counts null directions (`Algebra::signature`) (law N)
- [x] Least squares (ADR-038): `pinv` and `lstsq` on maps of any shape by one-sided Jacobi, and `lstsq` for the first slot of maps with several slots; Penrose conditions in the solver checks and fuzz target, per-lane and per-level agreement
- [x] Dual numbers (ADR-039): `gax::jet::Dual<T, N>` as a coefficient type, with `derivative`, `gradient` and `jacobian`; through closed-form exp and log, solvers and sandwiches, exact over `Fp`
- [x] Value methods as traits (`Exp`, `Inverse`, `Norm`, `Normalize`, `Sqrt`), so `extras` has one body for PGA2D and PGA3D
- [x] Determinism per value (ADR-040): `Strict<T>` coefficients, on scalars and every SIMD level; the lanes' `exp` made the scalar's (a determinism bug with the feature)
- [x] Mass properties (ADR-041): `pga3d::Moments` and `pga2d::Moments` from boundary meshes and polygons, after *Clean up your Mesh!*; the asteroids example breaks rocks into the pieces of their outlines with momentum conserved
- [x] Generated algebras as directories of parts under 400 KB (GitHub highlights them), `.gitattributes` for generated files
- [x] numga's examples ported (`examples/numga`): 52 animated binaries with numga's tests; the port's findings below
- [x] Complex coefficients and general eigenvalues (ADR-042): `gax::Complex<T>` as a `Coef`, `eigvals`/`eig` on square maps (Hessenberg and double-shift QR, inverse iteration), `eigh` on maps, `map_coefs`
- [x] The Hodge dual `hodge()` (`~x I`, numga's `dual`) beside the metric-free `dual()`; `Sum` for values and maps; `Motor::look_at` built from its frame (an f32 camera looking along `up` faced away)
- [x] Open-slot products of large kinds compiled very slowly (a 6D signature's sandwich and product maps over 15 minutes, 12 GB for twelve): above 4096 terms times slot entries they run as the value product per pair of slot entries (`slots::by_entries`, ADR-034); a CSTA probe 128 s to 4 s
- [x] Extra kinds in the standard algebras as `part`s (kinds never chosen as a result type, so no existing type changes): PGA ideal points (`Direction`), VGA3D `Paravector`, STA `Phasor` (since a full kind: phasor products stay phasors); `exp` of any kind spanning 1 and one blade with a constant square (the STA pseudoscalar's lands in `Phasor`)
- [x] An algebra trait for code written once over PGA2D and PGA3D or VGA2D–5D: `gax::motions::Motions` (roles `Motor`, `Twist`, `Forque`, `Point` and their maps), `gax::motions!` for declared algebras; the numga mechanics examples use it instead of macros
- [x] `Motions` for CGA2D/CGA3D (rigid motions), STA (the Lorentz group), STAP and CSTA (the Poincaré group); the conformal ones invert the inertia on the forques proper (a quotient of the trivectors, projected by `dual().cast::<Twist>()`), and one law checks every implementation: an inertia pairs a twist to the same multiple of `⟨v, v⟩`
- [x] The study series written once (`taylor_shift`, `derivative`, `integral`, `f_maclaurin`, `reduce_pair_cx`, `horner16`), guards that hold in `f32` (`tiny`), an `f32` test of the 6D log; the generator's Study-method emitters share `study_method` (output unchanged)
- [x] Grade-preserving sandwiches of certified versors in 5D and up (`Unit<Even> >> Vector` is a `Vector` in CGA3D, STAP and CSTA; `tests/unit_versors.rs`)
- [x] `normalized`, closed-form `inverse` and `renormalize_fast` for 5D even and odd versors (`x ~x` a scalar plus a 4-vector); the Newton step moved to the left, where odd kinds in 4D need it
- [x] `of_both` (both slots filled with maps), `svdvals` and `svd_thin` for maps of any shape, `as_map` for forms, `eigh_semidefinite` (generalized eigenproblems against a semidefinite metric, infinite modes last)
- [x] `lstsq_pair` and `of_pair`: least squares for an unknown in a map's first two slots, columns kept nested (`linalg::Columns`); pose diffusion's Lyapunov unknown and inertia's second moment use it
- [x] Gax types at every API, not float arrays: numga's drawing code, asteroids, wgpu and warp take points and directions; numga's binaries under the clippy ban on float trigonometry
- [x] `gax-light` (warp's light model, shared) and `gax-colour` (after bevy_color: colour spaces as gax maps, exact HSV, HSL and HWB, chromaticity, colour temperature); numga draws with light, like warp
- [x] numga's canvas in canvas units (540 tall at any size), mapped to pixels by one gax dilation: the binaries lay out once, the frames at 960x540 unchanged, smaller ones true miniatures
- [x] Benchmarks re-measured on an idle machine (2026-10-05); the drift of single-call `exp` traced to code placement, not to a change in its code (performance.md)
- [ ] Not planned: batch axes with reductions (Rust's slices and the SIMD lanes take their place), product algebras, algebras beyond 9D

## Phase 9: after a review with numga's author (2026-10)
- [x] Compile errors that explain themselves: `log` on a plain versor names `Unit`, a non-square `inverse`/`solve` names the sizes and `pinv`/`lstsq`; `reassoc` documented where generic bracketing fails; MSRV table in ADR-002
- [x] numga examples: reductions as `.map(..).sum()` (bit-identical)
- [x] Typed derivatives (ADR-043): `jacobian`, `gradient`, `hessian` return extensors, on `Jet<T, D>` (a dual number over a kind's own array); checked against numga's JAX `derivative`
- [x] Structured maps (ADR-044): `LinearMap` beside `Extensor`, `SquareLinearMap` fast paths without specialization; `PrincipalInertia` and `PrincipalMobility` compose, bind and solve without `to_dense()`; dense code unchanged (release instructions and build times measured)
- [x] Fields over run-time sites (ADR-046, docs/fields.md): `Field`, `SparseMap` (CSR, typed cells), solves (preconditioned CG, sparse LU), derivatives with respect to a field, sliced-ELLPACK batch products; numga's bead string matched
- [x] Fields over a fixed number of sites as kinds (ADR-045): `Sites<K, N>` with a flat view (`FlatKind`, checked under miri), field maps that bind, compose and solve as extensors, products site by site; numga's bead string matched against the sparse solvers
- [x] Sparse direct solves on field maps: sparse LU (Gilbert–Peierls, threshold pivoting) after a minimum-degree ordering, reusable factors, singularity reported
- [x] Sparse least squares (LSQR) and generalized eigenproblems (shift-invert block Lanczos, Rayleigh–Ritz on the pencil) on field maps
- [x] Faster sparse products in `f64`: measured and left as is. A packed CG and consecutive-column loads were both slower (ADR-046), and a mesh's rows are nearly equal in length, so sorting them (SELL-C-σ) has little padding to remove
- [x] All of numga's examples ported (`examples/numga`, 104 binaries with every numga test): a mesh module with a gax Delaunay, scipy's optimizers replaced by gax solvers. Fixed in gax on the way: sparse `eigh` on indefinite pencils (Rayleigh–Ritz on the inverted operator), its stopping test (the backward error), its scale (∞-norms) and a final inverse-iteration step; jets' second derivatives where a first derivative is zero; `det` of a singular matrix; gax-colour's gamut mapping (keeps luminance); `Field::norm`
- [x] gax-gen derived the outermorphism from every full grade-1 kind to every single-grade kind eagerly: an 8D algebra declaring a 4-vector kind exhausted 6 GB at compile time (the Hubbard ring port split its orbitals by spin to avoid it). Now up to 16 384 terms of minors (`OUTER_MAX_TERMS`, twice the largest pair any algebra here declares, 7D trivectors; ADR-034): larger extensions are built with `from_images`, and the `Outermorphism` error says so. Extensions to kinds missing blades of their grade, which never had an impl, are no longer derived
- [x] An algebra with an empty basis, Cl(0,0): `basis;` declares it, and the extensor-representations port uses it
- [ ] Proven rounding bounds from gax-bend: parked (its kernels' term order and fusion differ from gax's; gax-gen would have to export its trees)

## Phase 10: geometric calculus (ADR-047 to ADR-050)
- [x] M0: design. ADR-047 (multivector derivative), ADR-048 (simplex integration), ADR-049 (complexes and meshes), ADR-050 (discrete exterior calculus); Hirani's PyDEC as an outside reference (`target/pydec-venv`, from GitHub: the `pydec` on PyPI is an unrelated package)
- [x] M1: `Reciprocal` frames generated for every kind with an invertible Gram matrix, an explaining compile error elsewhere; `nabla`, `divergence`, `curl`, `laplacian`; `jacobian`, `gradient`, `hessian` relaxed from `Real` to `Coef`; the ∇ laws on `Fp`, an STA plane wave; guide section
- [x] M2: `Simplex<P, N>`, the `Position` and `Measure` traits (VGA, STA, PGA, CGA models); Grundmann–Möller rules to degree 15, the `dyads` rule; `mean`, `directed`, `integral`; `Moments` rebuilt on it, bit for bit; the monomial and fundamental-theorem laws on `Fp`; rule errors in numerics.md
- [x] M3: `Complex<N>` and `Mesh<V, N>` in `gax_core::mesh`; construction errors, pseudomanifold and orientation queries, boundary, Euler characteristic, Betti numbers over `Fp`; `d∘d = 0`; `Moments::of_mesh(&Mesh)`; the 19 numga ports on `gax::mesh` with unchanged output; a fuzz target
- [x] M4: the intrinsic metric (`Distance`; volumes, circumcentres, gradients from edge lengths); diagonal and Galerkin (Whitney) Hodge stars; the de Rham map and the Whitney map on edges; Stokes on `Fp`, `R ∘ W = id`, the Galerkin stiffness as linear finite elements (the circumcentric one agrees on triangles only, a finding); PyDEC fixtures in 2D and 3D
- [x] M5: `δ`, `Δ`, the Dirac operator `d + δ` on all degrees; Galerkin stiffness pencils; `D² = Δ`, Hodge decomposition, harmonic dimensions as Betti numbers, sphere spectra; the mesh ports on the library operators
- [x] M6: `docs/calculus.md`; examples (`heat_tetrahedra`, `hodge_torus`, `cavity_modes`: Maxwell's `∇F = 0` in STA and the DEC frequencies); benchmarks of assembly and solves (performance.md); top simplices found by a sorted index; miri, MSRV, docs.rs in the CI run
- [x] Later: cache circumcentres per face in `Geometry::new` (about half its cost on solids): each face's index and circumcentre once per top simplex, and the flag points' distances without allocating; bit-identical, 17.4 to 13.8 ms on the icosphere, 55.6 to 29.5 ms on the cube (the allocation was the cost, the circumcentres alone gained nothing)

## Phase 11: orientation types (ADR-051)
- [x] Research: numga upstream `7dff347` (`docs/why_orientation.md`, `docs/orientation.md`, the four orientation notebooks), Dorst 2024, the Discord thread (Hamish Todd: CGA wedges of points reflect by the twisted sandwich); decision recorded in ADR-051
- [x] gax-core: the markers `Extrinsic`, `Intrinsic`, the `Orientation` trait (product, flip, sign), `Reorient`, `Kind::Orientation` and `Kind::DEFAULT_INTRINSIC`
- [x] gax-gen: an orientation parameter on every kind with the spec's default (`intrinsic` keyword, also on aliases); products, unary operations, casts, kind tables, sandwiches (the odd-versor sign), batch, GPU conversions, tracer (the orientation printed where it is not the default); regenerated
- [x] The library migrated: `Motions` (`Forque` intrinsic), `reflect` without hand-written signs (and for mirrors of either orientation), `Point::position()`; tests, examples, warp, asteroids, colour
- [x] Laws: every versor law factor `‖m‖²` (derived with the oriented sandwich), the Hodge dual commuting with reflections, the issues' examples, compile-fail refusals (twist + momentum, `exp` of a join, a join into a twist slot); guide §5 and §10, laws.md, ADR-051 implemented
- [x] The numga ports migrated to orientations (105 bins; reflections re-checked against upstream `7dff347`)
- [x] Ergonomics found in the migration: a short spelling for a slot kind of the other orientation (`Line<(intrinsic::Line,)>`, ADR-052 batch 1); orientation arithmetic that reduces for generic `O` (batch 1); an intrinsic line-direction helper (`Line::direction`), a PGA2D extrinsic line through a point along a direction (`Line::through`), a VGA3D rotation about an axis of either orientation (`Rotor::rotation`; batch 3)
- [x] The numga ports synced to upstream `7dff347` (its newer content), with its four orientation examples ported (normals, mechanical work, mirror energy, conformal circle)

## Phase 12: API consolidation (ADR-052)
- [x] Internal cleanups: the generator (output byte-identical: shared emission helpers, split modules, data structures) and gax-core (one SVD, the study series over `Channel`, shared sparse and DEC kernels, iterator style)
- [x] Batch 1, generator and types: orientation by name (`oriented::`, `intrinsic::`, `extrinsic::`), orientation arithmetic that reduces, `f64` default, `gx::Slot`, `Oriented<K, O>`, `Log` with an associated output, `normalized()`/`unit()`; everything migrated
- [x] Batch 2, names and linear algebra: `of` (and `of_into`) to apply every map, `to_dense` to densify (`Prepared` a `LinearMap`), one `gax::trace`, `jet`, `SimplicialComplex`, one `svd` for every shape returning `Svd { values, inputs, outputs }`, `eigh_with` for every metric eigenproblem, `solve_pairing`, `of_dyad`/`lstsq_dyad`, generated-code internals in a hidden `gx::__private`; everything migrated
- [x] Batch 2 names shortened: one `eigh` with the metric as an argument (`form.eigh(metric)`, `SparseMap::eigh(metric, count)` and `eigh_block`; the identity-metric form `eigh()` gone for `form.eigh(Scalar::identity())`), `solve` on pairings, `mesh::Topology` (with `Mesh::topology()`) for the simplicial complex; everything migrated
- [x] `try_*` methods (an `Option` on failure) beside the plain ones that return NaN: `try_inverse` (values and maps), `try_solve` (dense and pairings), sparse `try_solve` and `try_solve_direct` (ADR-052's failure policy)
- [x] Batch 3, geometry: gax types in constructors (`Motor::translation(d)`, `rotation_about(d, angle)`, `Plane::with_normal(n, d)`, `Twist::translation(v)` and `Twist::rotation(axis, ω)`, CGA `sphere(centre, r)`), helpers with sign-pinning doctests (`Line::direction`, `Plane::normal`, PGA2D `Line::with_normal`/`normal`/`through`, `Point::distance`, `Unit::identity()` and `Default`, VGA3D `Rotor::rotation(axis, angle)`, VGA2D `Rotor::rotation(angle)`/`angle()`, `Rotor::interpolate`, `Between` for VGA vectors and planes), either orientation where one was taken (`orthogonal_to`, `rotation_between`, `look_at`'s `up`, CGA `from_point`), `Motor::from_rotor` and `Moments::moved` gone (`widen()`, `m >> moments`), the roles `Twist`, `Forque`, `Even`, `Odd` in every spec; gax, gax-core, gax-bench and the docs migrated by the batch's rewriter
- [x] The example crates (numga, warp, asteroids, colour, wgpu) migrated to batch 3 (the old float constructors are gone, so nothing compiles otherwise; the cleanups then moved the examples onto the new helpers)
- [x] Geometry beyond batch 3: CGA motor constructors (`Motor::translation`, `rotation_about`, `rotation` about a line or a round point, `Even::dilation`; pinned to PGA's through the homomorphism), STA boosts (`Even::boost(direction, rapidity)`, `Even::boost_between(from, to)`; STA's rotor kind is `Even`), PGA3D `Line::moment` left out as ADR-052 decided (no use needed it)

- [x] The core blanket impls of `Form` and `Pairing` accept non-scalar output kinds through the trait and use coefficient 0 only: a const assert, as `FormAsMap` has (pinned by `compile_fail` doctests)
- [x] A value's geometric `inverse()` has a `try_` twin, generated and on `Inverse` (closed forms: `x ~x` against `‖x‖²` and the cancellation of its norm; the general inverse: its residual against `√ε`; ADR-052)
- [x] The example crates cleaned up after ADR-052 (audits of warp, numga, asteroids and colour: new helpers, duplicated helpers into the shared libs, iterator style, dead code)
- [x] numga structure left from the cleanup: the overlong `draw` functions (one function per panel) and the 74 `static OnceLock` data globals (a `run_with(anim, setup, draw)` in app.rs)
- [x] Library friction from the cleanups (ADR-052): `ConstCoef` and the consts `Point::ORIGIN`, `Plane::INFINITY`, PGA2D `Line::INFINITY` (no const versor identity: `Unit::new_unchecked(Motor::new(..))` is const); `IdealNorm` for the PGA directions of both dimensions (`with_ideal_norm`, `clamp_ideal_norm`); VGA3D `Rotor::rotation_in(plane, angle)`; `ApproxEq::abs_diff_eq`; `Unit::orbit(start, n)`
- [x] The examples moved onto them: warp's `geom::{Direction, with_length, clamp_length, orbit}` gone for `IdealNorm` and `Unit::orbit`, its and numga's origins the library's consts, numga's `near` and asteroids' `close` `abs_diff_eq` (colour's `near` compares colours, kept)

- [x] Friction from the numga sync: a plain (non-`Unit`) versor's `>>` is the sandwich of any element of its kind, so a CGA3D `Even >> Quadvector` is an `Even` (correct: `⟨x ~v v⟩₀`; guide §5 says to sandwich with units); CGA points need `hodge()`, not `dual()` (guide §17); `cast::<K>()` takes only the kind from `K` (its doc and §17; a return type cannot infer it); a PGA2D problem stated with 3D joins is solved in 3D (homomorphisms keep products, not joins or duals: guide §12, which claimed joins); `Point::ideal_dot` in both PGAs (directions' inner product is 0 under the metric)
- [x] numga's spin transformations on Spot, 88 s of tests to 32 s: `matching` by conjugate gradients to `10⁻¹²` (the Laplacian is symmetric, the divergence in its range; 1.1 s to 55 ms a step, LSQR squares the condition; `solve`'s `16 ε` is out of reach of a singular map, which made CG break down on one step), and sparse `eigh` moves its shift neither on a first estimate it cannot trust nor while the space is settling (2.2 s to about 0.6 s a step; ADR-046's shift moves)

## Phase 13: numga `35797de` (324 commits after `7dff347`)
Surveyed 2026-10-31: 57 new examples (two new areas, fluids and thermodynamics), about 30 ported
examples with new scenarios or checks, and library changes. Oracle venv `target/numga-venv-35797de`.

gax features, by how many new ports need them:
- [x] `adjugate()` on maps and `SparseMap` (revisits ADR-014): the transpose through `&`, kinds swapped to their complements (`Plane<(Point,)>` ↔ `Point<(Plane,)>`), defined for singular maps; numga moves strains, stresses, tides, cones and every mesh operator by it (about 20 new ports). Done (ADR-053): `adjugate()` through a generated `Complement` table, `adjoint()` through the scalar product (`Reciprocal::GRAM`), both on `SparseMap`; laws G, `tests/adjugate.rs`; not yet on maps over `Sites<K, N>`
- [x] Parts on the standard algebras, and `outermorphism::<B>()` onto them: PGA3D moments `[e01, e02, e03]`, spins `[e23, e31, e12]`, origin planes `[e1, e2, e3]`; PGA2D origin lines `[e1, e2]`; STAP readouts `[e1..e4]`; or user-declared parts on a standard algebra (rattleback, floating, kirchhoff, stokes swimmer, gps, specular caustics). Done (ADR-054) as named parts, each the complement of another kind: PGA3D `Spin`, `Moment`, `OriginPlane`; PGA2D `OriginLine`; STAP `Direction`, `OriginHyperplane`; VGA3D `Horizontal`, `Tilt`; outermorphisms from part bases (`Direction` to `Moment`, `OriginPlane` to `Spin`)
- [x] STA as `x+y+z+t-` (numga's, and gax's own STAP and CSTA): opens STA → STAP and STA → CSTA homomorphisms; the STA ports migrate. Done (ADR-055): basis `e1, e2, e3, e4` with numga's blades in numga's order (`xt` is `e14`), homomorphisms `sta → stap`, `sta → csta` and `vga3d → sta` by `eₖ e4`; the ten older STA ports migrated (same checks and tolerances, pixel-identical frames), and the six ports on a local `x+y+z+t-` now share `gax_numga_examples::shared::spacetime` over `gax::sta`
- [x] An STA2D `x+y+t-` (numga's `STA2D`, electromagnetism in a sheet), split out of the STA switch. Done (ADR-055 amended): `gax::sta2d` (feature `sta2d`) as STA's subalgebra of `e1, e2, e4` (time keeps STA's name), numga's blades in numga's order, the parts `Spatial` and `Temporal`, boosts, `Motions`, positions, WGSL, and `sta2d → sta`; lie advection and piezoelectricity migrated, `shared/sta2d.rs` deleted
- [x] Inclusion between algebras by generator names (numga's `from_subalgebra`): extrinsic values keep their blades, intrinsic ones their complements, so joins and pairings carry over (a PGA2D point is the PGA3D point at z = 0), unlike the homomorphisms (guide §12). Done (ADR-057): `gax::FromSubalgebra` for the 25 pairs of standard algebras, `pga3d::Point::from_subalgebra(p)` and `p.include()`, landing in the smallest kind holding the image (parts included), maps' outputs carried; the generator proves the meet, the join, the pairing with the extrinsic value first, every `>>` and the duals (laws.md K, `tests/inclusions.rs`, `tests/subalgebra.rs`); bending (a section's points in space) and photoelasticity (VGA2D's cuts in STA) migrated
- [x] Meshes and DEC: Whitney forms of every degree with their derivatives, valued in any kind (done: `Topology::whitney`, `whitney_d`, `dec::Form`, `Geometry::form_inner`, against PyDEC's `whitney_innerproduct`); ~~`Geometry` from squared edge lengths (Regge); corner angles and angle defects; a Whitney mass with a material map per simplex; coherent re-orientation (numga's `Mesh.closed`); a cycle basis of H₁ with circulation; corner batches (numga's `incidence`, `oriented`, `corners`) and selection maps~~ Done (ADR-058): `Geometry::from_squared_lengths` (against PyDEC), `angles` and `angle_defects` (Gauss–Bonnet, flat solids), `mass_with` (a stretched mesh's mass), `Topology::coherent`, `turned` and `Mesh::outward`, `cycles` (a basis of H₁ by elimination modulo a spanning tree, tree–cotree on surfaces) and `circulation`, `incidence`, `oriented`, `facets`, `mesh::corners`, `exterior`, `interior`, `SparseMap::selection`; 19 ports moved off `shared/simplicial.rs`'s copies, Regge's areas and defects and Whitney's fibred conductance checked against them
- [x] Block sparse systems (`SparseMap::block`) for saddle points over two fields (dec_stokes, piezoelectric). Done (ADR-056): `BlockMap::new((a, b), (c, d))` and `BlockMap::saddle`, each block with its own cells, one sparse LU (`BlockLu`); dec_stokes (a correlation stiffness, pressures as amounts) and piezoelectric (four typed blocks) migrated
- [x] A dense `eigh` of run-time size with the full spectrum, against a semidefinite metric (beltrami_fields). Done (ADR-056): `SparseMap::eigh_all(metric)`, the pencil on the metric's range; beltrami's Jacobi retired (tests 3.7 s to 1.4 s)
- [x] A name for numga's `dot`, `⟨a ~b⟩₀` (gax's `.dot()` is `|`, negative on Euclidean bivectors), and a guide §17 line; laws for `a ^ b == (a & b) I` and `a & b.hodge() == ⟨a ~b⟩₀`. Done (ADR-009 amended): `a.metric(b)`; law S (`a & b.hodge() == a.metric(b)` holds in every algebra, degenerate and null bases included); the ports' stand-ins migrated
- [x] A trace over two inputs through a pairing (numga's `trace(i, j)`; ADR-014 declined it): freeform, piezoelectric. Done (ADR-014 amended): `m.trace_inputs()` through `&` on a kind and its complement, `m.contract()` through the metric `⟨a ~b⟩₀`, each on the first two slots (laws F against a map's trace); piezoelectric's enthalpy and freeform's stretch migrated
- [x] `exp` of a single-grade kind whose square is a scalar (vectors; triality). Done (ADR-019 amended): every kind `z + V` with a central `z` and `V²` a Study number (vectors, paravectors, even kinds, VGA2D/VGA3D multivectors), a plain value; triality and smoke rings migrated
- [x] Outermorphisms of correlations, `C(p & q) = C(p) ^ C(q)`; `eigh` of a correlation through `&`. Done (ADR-014 amended): `c.outermorphism::<B>()` for maps from vectors to antivectors and back, each side by its own product, in up to five dimensions (laws E: functor and two factors); `c.eigh_in(metric)` (`gax::Correlation`) through `Complement::PAIRS`, equal to numga's form route (`tests/correlations.rs`); fresnel's `volumes` migrated
- [x] Gauss–Legendre rules (kirchhoff). Done (ADR-056): `gax::quadrature::gauss_legendre(n)` and `gauss_legendre_on(n, a, b)`, within 2 ε (nodes) and 8 ε (weights) of the exact rule for n ≤ 100; kirchhoff migrated
- [x] `Scalar::sqrt()` in a custom `algebra!` is the versor root `normalize(1 + x)`, so `Scalar::new(2.0).sqrt()` is 1 (a Thomas precession test caught it): a scalar's square root, or a refusal, and a guide line — done: a scalar kind's `sqrt` is its number's (NaN below zero), `Sqrt` with `Output = Self`, in every algebra; versors keep `normalize(1 + R)` (`tests/scalar_sqrt.rs`)
- [x] `hodge_inverse()` (numga's `dual_inverse`): the ports write `-x.hodge()` per grade. Done (ADR-009 amended): in the non-degenerate algebras, a compile error saying why in degenerate ones; eight ports migrated
- [~] Findings of the math ports: ~~`hodge()` in a custom `algebra!` only when a one-blade pseudoscalar kind is declared (generate it, or say so)~~ (done: generated for every kind, ADR-009 amended; penrose and G₂ rolling dropped their pseudoscalar kinds); ~~`angle_between` for custom algebras (ports read angles through PGA2D points)~~ (done, ADR-022 amended: generated for the vector kinds of every algebra of a positive semidefinite metric, PGA's planes and lines included; no port at HEAD reads a custom algebra's angle by hand, so none migrated); ~~`SiteField`'s coefficient defaults to `f32` while kinds default to `f64`~~ done (ADR-058: `f64`); a rank helper (`svdvals` counted); large dense maps live on the stack (Cl(4,4)'s 256×256 form and its LU overflow a 2 MB test thread)
- [~] Findings of the small ports: ~~`exp` of a VGA3D `Multivector` (a paravector boost times a turn; smoke rings write it by hand)~~ (done, ADR-019 amended); ~~`SparseMap::solve` only for cells from a kind to itself (the swimmer's `Direction <- OriginLine` mobility goes through the dual)~~ done (ADR-056: solves in the cells' pairing, `CellPairing`; the swimmer's mobility is a correlation solved by CG); ~~a PGA3D `Tilt` part `[e23, e31]` (floating reads a block of a `Spin` form)~~ (done as the slot `Tilt` with its complement `TiltMoment`, ADR-054 amended; floating migrated); spectral colours in gax-colour (the rainbow carries the CIE 1931 fit)
- [x] Findings of the re-syncs: ~~a kind declared `intrinsic` and closed under the product does not compile (its generated inverse mixes orientations, `emit_values.rs`; twistors declare it extrinsic)~~ (done, `tests/intrinsic_closed.rs`; twistors' `Twistor` is intrinsic now); ~~outermorphisms from vectors to antivectors (fresnel's `volumes`)~~ (done with the correlations' outermorphisms, ADR-014 amended; fresnel migrated); ~~`eigh` against an indefinite metric (photoelasticity pulls back to VGA2D)~~ (declined: numga refuses an indefinite partner too, and its photoelasticity solves on the sub-kind `x y`, which in gax is VGA2D's vectors in STA by inclusion), ~~and a VGA2D → STA map~~ (done: the inclusion, ADR-057; photoelasticity migrated)
- [~] Friction with the new parts (ADR-054), from the rigid ports: ~~a part is never a result type, so products, sums and sandwiches land in the full kind and ports `.cast::<Direction>()` often; `Point + Direction` has no `Add`; numga's `Horizontal` is gax's `intrinsic::Tilt` and numga's `Wavevector` gax's `Horizontal` (names to reconsider)~~ (done, ADR-054 amended: operations of parts land in parts where they close, a part adds into its kinds, the names kept with a guide §17 note); STAP has no event constructors or `unitized`; `Motions` methods need the trait imported
- [x] Findings of the surfaces ports: ~~sparse `eigh` is slow on connection Laplacians (18 s with the default blocks of 8, 2.6 s with 2, on 800 vertices where the LU takes 54 ms; connections uses a local shift-invert subspace iteration, 50 ms)~~ done (ADR-056: a re-shift on the start's Ritz values; now 0.08 s, the local iteration retired); ~~sparse solves of correlations (`Amount- <- Scalar+` cells read through `undual()`, negative definite so CG fails)~~ done (ADR-056; regge, whitney, dirac_kahler, projective_sphere_flow, moving_mirror migrated); ~~a `Form` as multivectors beyond degree 1 (`Σ c_I ∧∇λ` written locally)~~ done (ADR-058: `Form::vector`, `bivector`, `trivector`; Whitney's tests migrated); ~~`mass_with(material)`~~ done (ADR-058); ~~`dec::Distance` for intrinsic positions~~ done (ADR-058: the plane's intrinsic vectors and space's intrinsic bivectors are positions with measures; Whitney's tests build their metric on them); ~~a small dense eigensolver of run-time size~~ done (`eigh_all`); ~~`mechanics_lie::rk4` needs `Copy` states (fields are not)~~ done (ADR-058: `Field * number`, the examples' `rk4` takes `Clone` states and `Pair` two types; Dirac–Kähler's waves step through it); ~~eigen fluids' eigenproblem through `undual` (a correlation stiffness against a scalar mass)~~ done (ADR-058: the mass the same correlation)
- [~] Findings of the mechanics ports: ~~`SparseMap` has no `Neg` or scalar `Mul` (`map_cells`)~~ done (ADR-056: `-&m`, `&a - &b`, `&m * c`, `scaled`; seismic, freeform, drums, lie_advection, induced_dipoles migrated); ~~a scalar `SparseMap` on a `Field<Direction>` gives points~~ done (ADR-058: `SparseMap::weigh` keeps the field's kind; shells migrated; products of parts landing in the whole kind stay the parts line's); ~~a join of a line and a point is an intrinsic plane where numga's face planes are extrinsic (`with_orientation`)~~ (no change: numga's rule is gax's, `(o₁ o₂)` flipped, so its `line & corner` is intrinsic as well; its shells annotate the face `Plane+`, and the port's relabel reads it so); VGA2D `Pseudoscalar` has no `.s()`; `line | line` trips `clippy::eq_op`; an L-BFGS and a low-discrepancy sampler (freeform, local); sparse `eigh` on seismic waves' 22.7k unknowns: 17.7 s for 43 modes, scipy 47 s
- [x] Findings of the second re-syncs: ~~`lstsq` against a metric (epipolar, local through `eigh`)~~ done (ADR-056: `Form::lstsq_in`; epipolar migrated); ~~jets over site fields (multiview's autodiff test not ported)~~ done (they ran already, `Sites<K, N>` being a kind; `tests/jet.rs` against central differences, and multiview's coupled Newton step over the free cameras ported against nested duals on the twelve coefficients; second-order jets of twelve directions overflow a debug test thread's 2 MB stack); ~~a starting vector for sparse `eigh` (spin transformations' 60 steps of about 1 s each took its tests from 30 s to 70 s: warm starts would cut that)~~ done (ADR-056: `eigh_from`; spin transformations' tests 70 s to 39 s)
- [x] Findings of kerr and particle charges: ~~STA parts for a screen (numga's `Screen`, `ScreenSlice`)~~ (done as STA slots, ADR-054 amended: 6.5 % where parts would cost 29 %; kerr's frame and coherency migrated); ~~`Scalar - Even` needs a cast~~ (done, ADR-054 amended: the scalar kind adds into every kind holding the scalar, not other sub-kinds; kerr migrated); ~~`algebra!` always adds a `Multivector` (no opt-out, the 9D cost)~~ (done, ADR-022 amended: `no Multivector;`; particle charges computes in its multivector and keeps it); ~~a kind alias's `State::zero()`/`::slot()` cannot infer (`<State>::slot()` works)~~ (not fixable in gax: Rust applies an alias's defaults in type position only; guide §17 says so)
- [ ] Refresh: numga fixtures at HEAD (PGA3D σ = +1), ADR-009's last bullet and the README's sign note (both from before 93c2ae3); guide §17 on numga's `dual` on null blades (`w & w.dual() == 1`), "axes" for slots, its diagonal CGA3D
- [ ] Later: reverse-mode derivatives (koebe, freeform), oriented WGSL sandwiches, merging repeated sparse couplings with pairwise sums, an L-BFGS minimizer
- [x] The Cl⁰(p,q) ≅ Cl(p,q−1) route above 9D in the guide (particle_charges, R(10,0)): done with Phase 14 (guide §9, "Above 9 dimensions"; `gax-highdim-tests/tests/r100.rs` checks R(10,0)'s bivectors against Cl(0,9))

All 57 new ports done 2026-10-31, 166 binaries (example-crate work: `bunny.obj`, numga's per-level icosphere, a thermodynamics chart module, CPU versions of numga's WGSL tracers):
- [x] electromagnetism: beltrami_fields, lie_advection, magnetic_bottle, piezoelectric
- [x] fluids: dec_stokes, eigen_fluids, floating, kirchhoff, projective_sphere_flow, smoke_rings, sphere_vortices, stokes_swimmer
- [x] math: doubled_algebra, e8, e_series, eight_conics, g2_rolling, isospectral_drums, penrose, spherical_synchronization, triality
- [x] mechanics: freeform, odd_elasticity, rattleback, seismic_waves, shells, tippe_top
- [x] optics: black_sandwich, rainbow, specular_caustics
- [x] orientation: optical_rotation, wu_experiment
- [x] quadrics: csg_raytracer, glass_cyclide
- [x] quantum: affine_toda, particle_charges
- [x] relativity: gps, moving_mirror, radar, terrell, thomas_precession
- [x] surfaces: connections, developability, dirac_kahler, frame_fields, k_surfaces, minimal_surfaces, regge_calculus, whitney_forms
- [x] thermodynamics: contact_geometry, entropy_production, generic, heat_cycles, phase_change, property_charts, ruppeiner, state_space

Ported examples with new scenarios or checks upstream (origami, rubiks_cube and conformal_elliptical already matched):
- [x] constitutive, fresnel, moving_charge; epipolar, multiview; fitting, origami, registration, rubiks_cube; spinning_top (contacts rewritten; tippe_top builds on it), xpbd, modal_xpbd, symmetry, vortices, tricycle; elliptic_physics, conformal_elliptical, quadric_collision, quadrics; hopf; coating, photoelasticity; kane_mele, kitaev_wire, process_tomography, superconductivity; kerr (gauge-theory gravity now the main formulation), twistors; qem, spin_transformations, weighted_dual (upstream dropped a round-off test)
- [x] README: jeffery, vortices and wing moved to fluids upstream (names kept, as before); maxwell removed upstream (6e38d341, kept at 7dff347)

## Phase 14: beyond 9D, and the matrix representation (brief `.claude/briefs/phase-14.md`)
Merged into `main` on 2026-12-04 (built on the branch `phase-14`). Hypotheses H1 to H5 with their verdicts are in design.md, "Hypotheses"; timings in performance.md, "High dimensions".

- [x] WP1, blade products on demand (ADR-059): a closed form for diagonal metrics, the Chevalley recursion remembered per pair otherwise; the eager table kept as the test oracle; every generated module byte-identical (`gax-regen --check`, and the 75 `algebra!` declarations of the repository before and after)
- [x] WP2, the dimension limited by what is declared (ADR-060): `MAX_DIM` 9 → 32; a budget of 2¹⁸ terms per product kernel, over it a compile error naming the kinds; no implicit `Multivector` above 9D; closures and structure tests that stop early (a refutation modulo `p` before any symbolic expansion); large sandwich kernels not forced inline (the debug stack); `gax-probe`; test algebras R(10,0) (against the Cl(0,9) route), Cl(9,1), Cl(10,1), Cl(11,3), R(16,0) in `gax-highdim-tests`, their laws exact over `ℤ/p`
- [x] WP3, the matrix representation and the inverse by LU (ADR-061): `gax-gen/src/representation.rs` (every Cl(p,q) and even part as real, complex or quaternion matrices, proved as it is built), `gax-core`'s `division` (LU over the three fields, the lane contract of `linalg`), the statement `matrix inverse;`; H3 confirmed (CSTA `Multivector` 14.6 µs → 282 ns, accurate to the condition)
- [x] The gate after WP3: approved by the owner (2026-12-03). CGA3D and CSTA declare `matrix inverse;` and are regenerated with it: the inverses of CGA3D's `Multivector` and of CSTA's `Bivector`, `Trivector`, `Quadvector`, `Even`, `Odd` and `Multivector` by LU
- [x] WP4, opt-in geometric products through the matrix representation (ADR-062): the statements `matrix products;` (by a rule fitted to the timings: from about 256 terms, the whole algebra of 4D and the even part of 5D) and `matrix products always;`; `φ⁻¹` onto a part of the represented blades, proved against `φ` as it is built; the rounding bound `K u ‖a‖₁ ‖b‖₁` with its tests (numerics.md); open slots entry by entry; the same bits in every lane and with `Strict`; `Sym` traces through it. H4: the even part of R(9,0) 41.2 µs → 1.16 µs, the crossover lower than guessed (performance.md, "Products in matrices"). No standard algebra declares it; CGA3D's and CSTA's dense products would gain 5 to 15 times (**open: the owner's call**, the rounding changes in kind)
- [x] WP5, design only (ADR-063, a proposal with sizes at 10D to 16D): rotations above 9D by `so(n)` matrices; `spinor` kinds on the minimal left ideal of ADR-061; dense kinds above 9D kept in matrix form; degenerate algebras as `Cl(p,q) ⊗̂ Λ(ℝʳ)`. What numga's quantum examples would use of it is in the ADR
- [x] WP6, lower bounds on the multiplications of every sandwich kernel (ADR-064): `gax-gen/src/bounds.rs`, the ranks over `ℤ/p` of the five flattenings of a kernel's coefficient tensor and the least number of multiplications they allow, for programs of degree at most two in the versor and one in the passenger (the model is stated, and checked of every program); the last column of docs/kernel-costs.md and its closing section, generated by `gax-regen` and under `--check`, which asserts that no generated program is under its bound (as the parser's fuzz target does on small algebras). 798 kernels: 329 matrices and 36 value paths have exactly their bound, the medians 1.14 and 2.5 times it; farthest above, the large versors of CGA3D and CSTA (252 multiplications against 20). No kernel is changed. The measurement showed the generator's speed to depend on how the crate splits into codegen units (30 % in the laws); `gax-gen` is one unit in release builds now, 5 to 7 % faster than before with the bounds included
- [x] WP7, schemes of fewer multiplications by coefficient type (ADR-065, an experiment): `gax-gen/src/schemes.rs` recognizes the complex numbers (3 multiplications for 4), the quaternions (8 for 16) and the dual quaternions (24 for 48, three products of quaternions) from a kind's table, in any order and orientation, and takes a scheme only if its program expands into the table's polynomials; `Coef::MUL_COST` and an `if const` choose per coefficient type under the statement `schemes;` (`schemes always;` for the tests and the benchmark). H5: the schemes lose on `f32` and `f64` (0.23 to 0.92 of the table's speed) and on `Dual<f64, 6>` do not gain; they gain on `Complex<f64>` (1.3 to 1.4), second-order jets (1.4 to 1.8) and `Fp` (1.05 to 1.27), and on polynomials only where sums do not grow them. Their rounding bounds are 12 to 14 times the tables'. Adopted nowhere: no standard algebra declares the statement (performance.md, "Fewer multiplications")
- [x] CI on Rust 1.100 (main last ran on 1.99, 2026-11-02): four `needless_range_loop` lints of clippy 1.100 rewritten as iterators (7d7ef60); the lint job passes again

## Phase 15: derivatives of many inputs (brief `.claude/briefs/phase-15.md`)
On the branch `phase-15`, not merged: the owner reviews first. Hypotheses H1 to H6 with their verdicts are in design.md, "Hypotheses"; timings in performance.md, "Derivatives of many inputs".

- [x] WP1, the survey and the baseline (ADR-066): `docs/research/derivatives-survey.md` (every derivative of the 81 ports by method and shape, the solvers that use them, and numga's own derivatives at the pin `35797de` against its head `6e6dbaa`); `gax-bench`'s `benches/derivatives.rs` (a misfit of cameras by the number of inputs, a chain by the number of sites). H1 confirmed: 6 of 81 derivatives are deep functions of many inputs
- [x] WP2, sums of local terms (ADR-067): `field::gradient_of_sum`, `hessian_of_sum`, `hessian_of_sum_by_columns` (terms of more than 12 directions) and `jacobian_of_terms`, the terms as lists of site numbers, each term on jets along its own sites; the layout is the terms' and the same on every run; `field::gradient` and `field::hessian` lost a `Real` bound they did not use and are the exact oracle over `Fp` (law U). H2: 10 to 15 energies a gradient at every size (a little over the 10 hoped for), 2.8 times faster than `field::gradient` at 8 sites and 178 at 512; the Hessian 37 000 times faster than `field::hessian` at 512
- [x] WP3, a tape (ADR-068): `gax::tape`, reverse mode as the coefficient type `Var<V>`, a thread-local tape per value type (`f32`, `f64`, `Strict`, `Fp`, `Dual<_, 1>` of them), 32 bytes an operation in `f64`, a capacity in bytes; `gradient`, `field_gradient`, `jacobian`, `pullback`, `hvp`, `field_hvp`; law T (the tape's derivative of every kernel of every standard algebra is the jets', over `Fp`) and the rounding bound of numerics.md. H3 refuted on its factor (28 to 37 values on scalar code, 115 to 122 on vectorized kernels; forward jets win below about 27 inputs), H4 confirmed (a Hessian on a step costs 1.35 to 1.68 gradients)
- [ ] The gate after WP3: reported, waiting for the owner. Proposed: `field::gradient` and `field::hessian` keep their method, their bits and their signatures (their closures are typed on jets, so another method is another function), and their docs name the crossovers (below, "Decisions for the project owner")
- [ ] WP4, a minimizer in gax (ADR-069): limited-memory BFGS from freeform's `minimize_state`, the gradient a form and the step a value
- [ ] WP5, four ports: freeform, koebe, `mechanics_hanging_chain`, `geometry_camera_fit`; the others listed for the re-sync
- [ ] WP6, generated adjoint kernels (ADR-070, an experiment behind a statement)
- [ ] WP7, design only (ADR-071): solvers by implicit rules, checkpoints, coloured Hessians, lanes
- [x] CI: the lint job's clippy at two jobs (`gax` with every algebra takes 6 GB in clippy, its unit tests 6 GB, the `products` bench 4.7 GB: four at once do not fit the runner's 16 GB, and the step was killed on the first push of the branch; two peak at 11.7 GB); the tape's unit test exact without transcendental functions (Miri perturbs them on purpose)
- Finding: `jet`'s docs say that `Dual<f64x4, N>` differentiates four problems at once, and no test checks it (no port and no test combines lanes with jets)

## Decisions for the project owner
- The gate of Phase 15 (after WP3; ADR-068, "Choosing the mode"): proposed that `field::gradient` and `field::hessian` keep their method, bits and signatures (their closures are typed on jets, so a tape behind them would be another function), stay the general path and the exact oracle, and say in their docs where the new functions win: `gradient_of_sum` and `hessian_of_sum` for a sum of local terms at any size (2.8 to 178 times and 9.9 to 37 000 times faster on a chain of 8 to 512 sites), `tape::field_gradient` for a coupled function from 8 sites (1.14 times at 8, 66 at 512), jets for one kind up to about 27 inputs. Open with it: whether to build a whole Hessian by columns of `tape::field_hvp` (it would pass `field::hessian` between 8 and 32 sites), with or without colouring (ADR-071).
- `matrix products;` for CGA3D and CSTA (Phase 14, WP4, ADR-062): their dense products would be 5 to 15 times faster (performance.md, "Products in matrices"), and coefficients the table leaves exactly zero would become rounding noise (numerics.md, the tier of the matrices). Off as merged.
- Publishing to crates.io (later). Ready as of 2026-10-06: the names `gax`, `gax-core`, `gax-gen` and `gax-macros` are free; the four crates package and build from their packages (`cargo package -p gax-core -p gax-gen -p gax-macros -p gax`; gax is 3.7 MiB compressed, under the 10 MB limit); each has a README, keywords and categories; docs.rs's feature set documents in 44 s with rustdoc at 2.6 GB. Publishing is `cargo publish -p gax-core -p gax-gen -p gax-macros -p gax` (in dependency order, one command), after `cargo login`.
