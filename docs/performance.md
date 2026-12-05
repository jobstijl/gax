# Performance

All measurements are on an AMD Ryzen 7 5800X with rustc 1.99.0, taken again on 2026-10-05 (the
transform, compare and batch benches; the 7D to 9D rows earlier) on an otherwise idle
machine (load average below 0.5 before the runs, 1 to 2 during them: the
benchmarks themselves). Outliers were re-run in isolation. A single call of a few nanoseconds
moves by 10–25% between runs and between compiler versions (code placement and inlining in the
benchmark loop), so compare such rows within one run. They use `--release`, and
`-C target-cpu=native` (AVX2 and FMA) where stated. Assembly counts come from the
`#[inline(never)]` probes in `crates/gax-bench/src/lib.rs`
(`cargo rustc -p gax-bench --release --lib -- --emit asm`).

Reproduce the timings with:

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench transform
```

## Common PGA3D operations against glam (f32, `-C target-cpu=native`)

Run with `RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench transform`.

| operation | gax | glam 0.30 |
|---|---|---|
| transform one point: `Unit<Motor> >> Point` (fused, FMA) | 4.0 ns (4.7 in a second run) | `Affine3A::transform_point3a`: 1.3 ns; `Quat * Vec3A` (rotation only): 2.4 ns |
| transform one point: prepared sparse map `m.prepare::<Point>() >> p`, by value / read from memory | 7.7 / 3.1 ns | |
| transform one point: dense map `Point<(Point,)>::of`, by value / read from memory | 3.2 / 2.4 ns (5.7 by value in one run) | |
| transform 1024 points, AoS: direct / prepared / dense map | 1.50 / 1.10 / 1.14 µs | `Affine3A` loop: 0.72 µs |
| transform 1024 points, SoA `f32x8`: direct / **prepared** | 0.47 / **0.25 µs** | (2.9x faster than glam) |
| compose motors `Unit<Motor> * Unit<Motor>` | 5.2 ns | `Affine3A * Affine3A`: 3.2 ns; `Quat * Quat`: 1.2 ns |
| invert a unit motor (the reverse) | **1.2–1.5 ns** | `Affine3A::inverse`: 8.4 ns |
| normalize a motor (Study-number `rsqrt`) | 4.4 ns | `Quat::normalize`: 1.8 ns |
| motor exponential `Line::exp` (rotation and translation): one call / per argument over 256 | 18 / 9.2 ns | `Quat::from_scaled_axis` (rotation only, the same work of finding the angle): 5.0 / 4.6 ns; `Quat::from_axis_angle` (angle given): 2.8 ns |
| motor logarithm `Unit<Motor>::log`: one call / per argument over 256 | 17 / 16 ns | — |
| build the point map: `m.prepare::<Point>().to_dense()` / `m >> Point::slot()` | 4.6 / 9.7 ns | `Affine3A::from_rotation_translation`: 5.0 ns |

**The prepared map passed by value** takes 7.7 ns, and 3.1 ns read from memory (from an array,
or through a reference). Its 13 entries (52 bytes) are passed through memory, and the kernel,
which LLVM vectorizes by columns, reads them with loads that straddle the stores that just wrote
them (offsets 12, 28 and 44), so the processor cannot forward the stored values and waits for
them to reach the cache (store-forwarding stalls). Only a map stored right before each use pays
this: a non-inlined call taking a `Prepared` by value, or this benchmark, which passes it through
`black_box` on every iteration. In loops and in batches the prepared action is the fastest form
(1.03 µs per 1024 points in AoS form, 0.24 µs in SoA form). A layout the column loads could
forward from would be the padded 4×4 matrix, which is the dense map. (With rustc 1.98.1 the by-value
row measured 3.5 ns: how the compiler copies the map decides whether the stall happens.)

### Where gax is faster

* **Batches in struct-of-arrays form.** A `Point<(), f32x8>` holds eight points, and every generated
  kernel runs on it unchanged. The prepared action of a unit motor needs 12 multiplications per
  eight points, with no structural zeros. That transforms 1024 points 2.8x faster than a glam
  `Affine3A` loop (hypotheses 6 and 9).
* **Inverting a unit motor** costs only negations: the certificate in `Unit` makes the inverse the
  reverse.

### Where gax is slower, and why

* **Single operations in array-of-structs form** take 2–6x as long as glam (3x for the motor
  sandwich on a point):
  * gax's kernels are generic over the coefficient type, so they are scalar code, and LLVM only partly
    recovers SIMD from them;
  * glam writes the same operations by hand with SSE shuffles on 4-lane registers, and stores
    matrices column-major for broadcasts.
* **A motor holds a rotation and a translation in 8 numbers.** Composing, normalizing and
  exponentiating it do more work than the quaternion alone, which is what glam's `Quat` timings
  measure. `Affine3A` is the fair comparison for rigid motions: gax is at 1.6x for composition and
  5.6x faster for inversion.
* **exp and log** go through closed forms with a series near zero (ADR-019). They take 18 and 17 ns
  for one call, 9.2 and 16 ns per argument over 256 arguments, against glam's 3–5 ns for building
  a quaternion from an axis and angle. A motor's exponential also produces its translation part
  and needs the square root of the bivector's norm.
* **The single-call exp moves with code placement.** It took 15.2 ns on 2026-10-02 and takes
  18.0 ns now, but measured commit by commit in between it reads 15.4, 15.9, 17.0, 17.2, 16.0,
  17.0, 16.8 and 18.0 ns, mostly at commits that do not touch its code. The one that does (scalar
  branches in exp and log, 4521125) costs it 0.5 ns and takes log from 27.9 to 16.8 ns. The
  256-argument rows are steadier, so compare those.

**Changes that closed part of the gap:**

* balanced summation trees (floating-point sums cannot be reassociated by the compiler), which took
  motor composition from 12.6 ns to 7.6 ns;
* real-trigonometric fast paths when the generator proves the square of a bivector is non-positive
  (a rotation), which took `exp` from 174 ns to 24 ns, `log` from 61 ns to 24 ns and `normalized`
  from 20 ns to 5.8 ns;
* prepared sparse maps.

Fused kernels emit `mul_add` for every product that feeds a single sum. It is a hardware fused
multiply-add when the target has FMA (for example with `-C target-cpu=native`), and `a*b + c`
otherwise. It took the single fused sandwich from 6.3 ns to 5.3 ns and the SoA direct batch from
0.66 µs to 0.51 µs.

**SIMD-friendly layouts for single values: investigated, not adopted (2026-09-30).** glam's
kernels are written per operation on 4-lane registers. The generator's analogue would emit a
product "lane-grouped": each group of four outputs sums the same number of isomorphic terms, a
broadcast of one left coefficient times a shuffle of the right, as elementwise code for LLVM's
SLP vectorizer. The PGA3D motor product has that shape exactly (outputs 0–3 take one term per
left coefficient 0–3, outputs 4–7 one per 0–7, each slot one shuffle of one register), so it is
the best case:

| `Motor * Motor` (f32) | default target | `-C target-cpu=native` |
|---|---|---|
| generated (balanced sums, as now) | 12.2 ns | 6.6 ns |
| lane-grouped, signs as a factor | 18.6 ns | **5.3 ns** |
| lane-grouped, signs as add/sub | 17.2 ns | 14.7 ns |
| glam `Affine3A * Affine3A` | 4.3 ns | 4.2 ns |

With FMA and AVX2 it saves a fifth; without them LLVM does not pack it well and it costs half as
much again. Adopting it would take per-target code paths (`cfg(target_feature)`) for products,
while the kernels that matter most for single values, the simplified sandwiches, are
straight-line programs without this structure. glam's remaining lead comes from layouts chosen
per type (a 3×4 matrix, whose product is broadcast-shaped) and hand-written shuffles; the batch
kernels (struct of arrays) are where gax is faster instead.

## Against nalgebra, ultraviolet and `geometric_algebra` (`benches/compare.rs`)

| operation | gax | others |
|---|---|---|
| transform a point by a rigid motion (f32) | 4.0 ns | `geometric_algebra` 0.3 `Motor::transformation`: 7.4 ns; nalgebra `Isometry3 * Point3`: **3.2 ns** |
| eight points at once (SoA `f32x8`) | 4.9 ns (rotation and translation; prepared: 5.8 ns) | ultraviolet `Rotor3x8 * Vec3x8` (rotation only): 3.7 ns |
| compose a chain of 5 rigid motions | 28 ns | glam `Affine3A`: 9.5 ns; nalgebra `Isometry3`: 19 ns |
| 6x6 map inverse (f64) | **101 ns** | nalgebra `Matrix6::try_inverse`: 211 ns |
| 6x6 solve | **101 ns** | nalgebra LU solve: 125 ns |
| 6x6 generalized eigenproblem (vibration modes) | **1.15 µs** | nalgebra Cholesky + `SymmetricEigen`: 1.30 µs |
| 4x4 SVD | **0.60 µs** | nalgebra `Matrix4::svd`: 0.88 µs |
| CGA3D `Unit<Motor> >> point` (f32) | 5.7 ns | — |
| CGA3D general even versor `>> point` | 25.9 ns | — |
| CGA3D `Twist::exp` | 10.5 ns | — |
| CSTA (6D) vector product | 12.9 ns | — |
| CSTA `Unit<Even>::log` (f64): closed form (log6d.md) / near a half turn (turned) / inverse scaling and squaring (before, not measured again) | **2.7 µs** / 6.6 µs / 50.7 µs | — |
| 7D / 8D / 9D `Unit<Even>::log` (f64, `R(4,3)`, `R(4,4)`, `R(5,4)` declared with `algebra!`): closed form / turned | 2.9 / 3.0 / 4.0 µs; 8.0 / 10 / 27 µs | — |
| CSTA `Bivector::exp` (f64): closed form (log6d.md §12) / beyond a quarter turn (turned) / scaling and squaring (before) | **3.4 µs** / 4.2 µs / 4.1 µs | — |
| general `inverse`: PGA3D `Multivector` (Shirokov, ADR-037) / CGA3D `Even` (closed form) / CGA3D `Multivector` / CSTA `Even` / CSTA `Multivector` (these three by LU in matrices since Phase 14, ADR-061, from `benches/matrix.rs`; 2.2 / 2.7 / 15 µs by Shirokov's before) | 0.26 / **0.061** / **0.13 / 0.13 / 0.27** µs | — |
| `pinv` of a 6 × 4 map (one-sided Jacobi, ADR-038) / `lstsq` against a value / LU `inverse` of a 6 × 6 map for scale | 1.01 / 1.01 / 0.13 µs | — |
| `Unit<Motor> >> Point` and `Line::exp`, `f64` / with six derivatives (`Dual<f64, 6>`, ADR-039) | 4.5 / 40 ns; 18 / 47 ns | — |
| typed derivatives (ADR-043): `jacobian` of `Line::exp` (a `Motor <- Line`) / `hessian` of a coordinate of `exp(B) >> p` (`Scalar <- (Line, Line)`, jets of jets) | 44 ns / 1.9 µs | — |
| 7D / 8D / 9D `Bivector::exp` (f64): closed form / scaling and squaring (before) | **4.3 / 6.7 / 10 µs**; 35 µs / 0.24 ms / 0.95 ms | — |
| 7D / 8D / 9D even product (4096 terms unrolled; 16384 and 65536 as table loops, ADR-034) | 1.7 / 11 / 43 µs | — |

**nalgebra's `Isometry3 * Point3`** took 11.5 ns in the earlier measurement (rustc 1.98.1) and
takes 3.2 ns with rustc 1.99.0, faster than gax's motor sandwich for a single point. The 7D to
9D rows come from a separate harness with `algebra!` declarations (building 9D algebras is too
heavy for the benchmark crate); the rest from `benches/compare.rs`. CGA3D's general `Even::inverse`
went from 373 to 61 ns when 5D even elements got their inverse in closed form (2afe3a2).

**The solvers are branch free per lane** (ADR-017), so they run unchanged on SIMD lanes. Two
lane-wide exits, `Real::all_lt`, keep them competitive for single matrices:

* **Jacobi sweeps** stop once every lane has converged. This took the 6x6 generalized eigenproblem
  from 5.6 µs to 1.5 µs and the 4x4 SVD from 1.11 µs to 0.72 µs.
* **LU skips work** it does not need: pivot swaps when no lane needs one, and the permutation gather
  when it is the identity in every lane.

* **Scalars pivot with branches.** `Real::SCALAR` tells the LU that it has a single number, which
  then swaps rows the ordinary way instead of with lane-wise selects. The inverse also shares the
  pivot reciprocals across its columns, so its only divisions are those `n` reciprocals. Together
  these took the 6x6 inverse from 458 ns (1.4x nalgebra) to 118 ns (0.6x).

(The solver rows were measured again for this change: the earlier eigh and SVD numbers were 1.5 µs
and 0.72 µs against nalgebra's 2.1 µs and 1.35 µs, on a busier machine.)

**A motor chain costs more than an `Affine3A` chain.** A motor product is 48 scalar mul and 40 add,
while glam's affine product is a SIMD 3x3 product plus a translation.

## Build-time tracing: arithmetic against wall time (`benches/compare.rs`, rigid-body step)

An explicit Euler step of a free rigid body in PGA3D (motor, twist, principal inertia,
renormalization), with the body's constants known at build time:

| | arithmetic | one body (f32), two runs | eight bodies (`f32x8` lanes) |
|---|---|---|---|
| generic code | 113 mul, 70 add, 5 div | 21.1 / 21.3 ns | 28.6 ns |
| fused at build time | 98 mul, 70 add, 1 div | 22.9 / 17.9 ns | 24.1 ns |
| fused, without `mul_add` (`Tracer::fma(false)`) | the same | 22.0 / 23.2 ns | **22.4 ns** |

* **Batches.** In SoA lanes the arithmetic count is what runs: the fused kernel is 16% faster than
  the generic code, and 22% without `mul_add`.
* **Single values.** The three variants are within the spread between runs (18 to 24 ns). An
  earlier measurement (rustc 1.98.1, 2026-09-29) found the fused kernel without `mul_add` 35%
  faster than the generic code (15.5 ns against 20.8 ns): with FMA each single-use product
  feeding a sum became a scalar `vfmadd`, which LLVM's SLP vectorizer did not pack, while it
  packed the plain products. With rustc 1.99.0 that no longer reproduces.
* **Loops.** In a scalar loop of 1024 steps (`benches/batch.rs`) the fused kernel takes 18.2 µs
  and the generic code 16.2 µs; on `f32x8` lanes the fused kernel takes 2.56 µs.
* **Why it moves with the compiler.** For single values, LLVM's SLP vectorizer decides whether a
  kernel runs packed or scalar, and it changed its mind between versions. The probes
  `probe_rigid_fused` and `probe_rigid_generic` (`--emit asm`, `target-cpu=native`): with rustc
  1.98.1 the fused kernel is 147 instructions, packed (`vmulps`, `vfmadd213ps`) with 2 stack
  accesses, and the generic code 189, mostly scalar with 13 (spills); with 1.99.0 it is the other
  way round, the fused kernel 160 instructions, mostly scalar (`vfmadd231ss`) with 14 stack
  accesses, and the generic code 165, packed with 2. Only explicit SIMD per target would pin
  this down, and lanes and batches, where gax's speed comes from, do not depend on it.
* **What it means:**
  * `mul_add` stays the default: it rounds each multiply-add once, and the variants are within
    10% of each other on lanes;
  * for a hot single-value kernel, measure `Tracer::fma(false)` against the default on the target;
  * tracing pays off whenever constants remove work, and a fused kernel's operation count is what
    runs on lanes.
* **Two experiments, measured and not merged** (2026-10-03, idle machine, each against its own
  base commit, `benches/transform.rs` twice and `benches/batch.rs` once):
  * *Explicit SIMD for the PGA3D motor sandwich and product* (`std::arch` per target): a single
    `Unit<Motor> >> Point` on the default target went from 6.5 to 4.7 ns, but with
    `target-cpu=native` it was within noise (4.6 against 4.7 ns), and the loop over 1024 points
    went from 1.42 to 3.81 µs (native) and 1.70 to 4.84 µs (default): the explicit kernel keeps
    LLVM from vectorizing across points, where the scalar kernel is vectorized.
  * *16-byte alignment of the kind structs*: no change on 69 batch rows (median +0.1%), the SoA
    point transform 11–12% slower, single values within noise.
  * Noise: the same binary measured twice moved single-value rows by up to 50% (and an inverse
    from 1.2 to 3.0 ns), which is larger than most effects under test; rows over 1 µs agree to
    within a few percent.

## Fused sandwich kernels (op counts from the generator)

The full list, for every algebra and both paths, is generated into
[kernel-costs.md](kernel-costs.md) and checked by CI.

**Why the line sandwich stays at 58 mul.** A unit PGA3D motor factors as `m = T r`: its rotor
part `r` (the blades without `e0`) is itself unit, and `T = m ~r` is a translator with scalar
part exactly 1. Rotating a line and then translating it would cost about 52 mul: 34 to rotate
(a rotation matrix shared by the direction and the moment), 12 to extract `T`, 6 for the cross
product. But a `Unit` kernel must be homogeneous of degree 2 in the versor, so that a drifted
motor scales results uniformly instead of distorting them (ADR-020). The factored form is of
degree 4 once reduced, and restoring degree 2 costs a division or about 10 multiplications for
the norm, which is the whole saving. Plain motors cannot factor at all without dividing by
`r ~r`. The generator's single-expression kernel is therefore kept (investigated 2026-09-29).

| kernel | gax | reference |
|---|---|---|
| `Unit<Rotor> >> Point` (PGA3D) | 26 mul, 15 add (18 mul, 12 add before) | the quaternion formula (not homogeneous): 18 mul, 12 add |
| `Unit<Motor> >> Point` (PGA3D, general weight) | 33 mul, 21 add (25 mul, 18 add before) | GAmphetamine, weight fixed at 1: 21 mul, 18 add |
| `Motor >> Point` (not unit) | 38 mul, 32 add | GAmphetamine, weight fixed at 1: 28 mul, 21 add |
| `Unit<Motor> >> Plane` | 36 mul, 21 add (28 mul, 18 add before) | — |
| `Unit<Motor> >> Line` | 58 mul, 45 add | rotating, then translating: about 52 mul, but not homogeneous (above) |
| `Unit<Motor> >> Point` (PGA2D) | 16 mul, 8 add (15 mul, 7 add before) | hand-derived: 16 mul, 7 add |

**The `Unit` kernels are drift-tolerant** (ADR-020, [numerics.md](numerics.md)). The simplifier
reduces a `Unit` kernel modulo `u ~u = 1`, which makes it cheaper but no longer homogeneous in `u`,
so a drifted versor (`u ~u = (1 + δ)²`) distorted shapes by about `2δ`. The kernels are now made
homogeneous again: a pass over the simplified program multiplies by `‖u‖²` where the reduction
had substituted 1 (`cse::repair_degree`), and the generator verifies the result exactly. The
"before" numbers above are the non-homogeneous kernels.

* **Cost.** Over all 314 `Unit` sandwich kernels, multiplications went from 19,895 to 21,146
  (+6%); the plain kernels total 22,703.
* **Why not free.** In the quadratic slice, the only homogeneous representatives of a `Unit`
  kernel are the plain kernel plus multiples of the Study condition. So re-expanding and
  simplifying afresh gives back the plain kernel's cost (38 mul for motor on point). Repairing
  degrees in place keeps most of the reduced structure (33 mul).

Run `cargo run -p gax-gen --bin gax-regen -- --verbose` to list every kernel's cost.

## Build-time traced kernels

Examples from `examples/traced`, as reported by the tracer. Each fused kernel is checked against the
generic code's cost at run time, with every operation performed and no constant folded:

| kernel | fused | generic code at run time |
|---|---|---|
| move a point, join with a light, meet a given plane | 49 mul, 32 add | 49 mul, 32 add |
| the same onto the floor `z = 0` (a constant) | **31 mul, 21 add** | 46 mul, 32 add |
| compose two unit motors, then apply | 73 mul, 58 add | 73 mul, 58 add |
| normalize a point's weight | 3 mul, 1 div | 3 mul, 1 div |

## IEEE semantics (hypothesis 7)

These results come from the assembly, at x86-64-v3:

* `x + 0.0` compiles to `vaddss` with a zeroed register;
* `x + (-0.0)` compiles to nothing;
* `0.0 * x` compiles to `vmulss`.

Structural zeros therefore never reach runtime arithmetic in gax:

* products are emitted term by term, each accumulator starting from its first term;
* fused kernels drop zero matrix entries;
* traced constants fold.

The one exception is a product whose result is rounded up to a larger kind (ADR-021): the extra
coefficients are zeros.

## Constant-table loops are not unrolled (hypothesis 5)

* A loop over a constant table of sparse terms unrolls fully at 16 terms (32 FP ops, no branches).
* At 20 terms or more it stays a runtime loop with five jumps per call.

Most GA products have more terms than that, so the generator emits straight-line code instead
(ADR-006).

## Batch kernels (`benches/batch.rs`)

1024 elements, f32, Ryzen 7 5800X. The default build targets baseline x86-64, and
`batch::run` dispatches to AVX2 at run time. The native build adds `-C target-cpu=native`, which
gives `wide`, glam and scalar gax AVX2 and FMA too. "wide" is the same generic kernel on
`wide::f32x8` lanes, with the inputs packed beforehand, so it pays no transposes.

| operation | build | scalar gax | wide f32x8 (SoA) | glam | batch AoS | batch SoA |
|---|---|---|---|---|---|---|
| one motor, 1024 points | default | 1.12 µs | 0.49 µs | 0.73 µs | 0.93 µs | **0.32 µs** |
| | native | 1.05 µs | **0.26 µs** | 0.71 µs | 0.96 µs | 0.28 µs |
| 1024 motor-point pairs | default | 2.76 µs | 1.28 µs | 0.74 µs¹ | 2.25 µs | **0.53 µs** |
| | native | 2.49 µs | **0.48 µs** | 0.78 µs¹ | 2.34 µs | 0.57 µs |
| exp of 1024 twists | default | 28.5 µs | 4.26 µs | 24.9 µs² | 3.51 µs | **1.83 µs** |
| | native | 11.6 µs | 1.94 µs | 6.95 µs² | 3.54 µs | **1.83 µs** |
| rigid-body step, traced (1024 bodies) | default | 18.6 µs | 6.70 µs | — | 6.99 µs | — |
| | native | 16.6 µs | **2.60 µs** | — | 7.05 µs | — |
| rigid-body rate, traced (1024 bodies)³ | default | 4.79 µs | 1.96 µs | — | 2.95 µs | **0.99 µs** |
| | native | 4.64 µs | **0.67 µs** | — | 2.90 µs | 0.85 µs |

¹ `Affine3A::transform_point3a` per pair, with the affines built beforehand (9 multiply-adds,
against the motor sandwich's 24 multiplies and 14 adds per point).
² `Quat::from_scaled_axis`: rotations only, where the motor exponential includes translations.
³ The velocity half of the step, `Line` to `Line`, which has a struct-of-arrays form (`name_batch_soa`);
the full step returns a tuple and is batched in AoS form only.

The default build was measured on 2026-10-02, the native one again on 2026-10-05. The native
scalar rigid-body step took 14.0 µs with rustc 1.98.1, 18.2 µs with 1.99.0 on 2026-10-02 and
16.6 µs now. In a
native build the "portable" batch path is compiled for AVX2 and FMA too, so it matches the AVX2
dispatch (SoA with one motor: 0.23 µs portable, 0.25 µs AVX2, 0.41 µs on SSE2 and SSE4.2).

A built map applied to many values (`BatchOf`) runs at the same speed as the prepared
motor action: the dense 4x4 of `m >> Point::slot()` takes 1.01 µs in AoS form and 0.31 µs in SoA
form, against 0.93 µs and 0.32 µs for `transform_slice` and `transform_soa` measured in the same
run (default build, AVX2). At this size, both are bound by memory, not arithmetic. So any composed
map (a camera and a projection, a lens) gets the SIMD path that a single motor gets.

Per level, in the default build, SoA with one motor takes 0.47 µs portable, 0.48 µs on SSE2 and
SSE4.2, and 0.32 µs on AVX2.

* **In a default build, the dispatched kernels are the fastest option.** They use AVX2 and FMA,
  which statically compiled code cannot assume.
* **With `target-cpu=native`, `wide` catches up** on the same generic kernels, and it wins where
  the batch form works on arrays of structs. The traced rigid step is batched only in AoS form,
  and five transposes per batch cost more than the kernel. The SoA form of the traced rate kernel
  comes within 15% of `wide`, and it beats `wide` by 2x in the default build.
* **The vectorized elementary functions are fast.** `exp` on SoA is 16x faster than scalar gax and
  2.3x faster than `wide` in the default build, and it still beats `wide` natively.
* **Arrays of structs cost transposes.** The AoS forms beat scalar loops but not glam's
  single-point affine transform, whose data layout is its SIMD layout. Keep hot data in `Soa`.

How the kernels stay vectorized (inlining, `Coef::vectorize`, the block layout) is in ADR-023 of
the [design record](design.md).

## Field maps (`benches/batch.rs`, groups `fields`)

A string of 1024 sites; rustc 1.99.0 on an idle machine (ADR-046).

| | default target | `target-cpu=native` |
|---|---|---|
| `SparseMap::of`, 3070 couplings, each its own `Point <- Point` (`f32`): scalar loop | 7.04 µs | 7.98 µs |
| the same, `packed()` (sliced ELLPACK, one row per lane) | **5.44 µs** | **5.23 µs** |
| the dense batch path, one map `of_slice` over as many values | 2.85 µs | 2.94 µs |
| one product of the string's stiffness (`f64`): scalar / packed | 8.30 / 8.51 µs | 7.83 / 8.89 µs |
| `SparseMap::solve` (Jacobi-preconditioned CG, 33 iterations), `f64` / `f32` | 452 / 138 µs | 449 / 146 µs |

The sparse LU (`SparseMap::factor`, `f64`, minimum-degree ordering) against conjugate
gradients:

| | `solve` (CG) | `factor` and solve | solve with the factors |
|---|---|---|---|
| the string, 1024 sites (3072 unknowns) | 467 µs | 601 µs | **18 µs** |
| a 64 × 64 grid of points (16384 unknowns, fill 0.56 M) | 3.9 ms | 53 ms | **0.24 ms** |

A factorization costs about two CG solves on a chain and about 14 on a grid; every solve after
it is 16 to 26 times faster, and it solves the non-symmetric, indefinite and saddle-point
systems that CG cannot. Minimum degree leaves about a third of the fill of a banded (reverse
Cuthill–McKee) order on the grid, and factors in about half the time.

`SparseMap::eigh` (shift-invert block Lanczos, Rayleigh–Ritz on the pencil): 12 modes of the
anchored 64 × 64 grid of points in 1.9 s; 12 and 30 modes of a free grid of vectors (12288
unknowns) in 0.32 s and 1.1 s, residuals near `10⁻¹²`.

A packed solve was measured and dropped: 15–22% slower in `f64` and even in `f32`, because the
CG's vector arithmetic weighs as much as its products.

## Meshes and DEC (`benches/dec.rs`)

Measured in `f64` on this machine (one core), on a level-4 icosphere (2562 vertices, 7680 edges,
5120 triangles) and a unit cube of 8³ small cubes cut into 3072 tetrahedra (729 vertices):

| operation | icosphere 4 | cube 8 |
|---|---|---|
| `Topology::new` (every face, orientations, the sorted index) | 3.4 ms | 5.0 ms |
| `Geometry::new` (volumes and circumcentric duals) | 13.8 ms | 29.5 ms |
| `mass(1)` (the Whitney mass on edges) | | 32.5 ms |
| `laplacian_form(0)` (the cotangent Laplacian) | 0.78 ms | |
| one implicit heat step, `(M₀ + dt K) u = M₀ u` by CG | | 0.82 ms |
| 16 Laplacian modes, `eigh` on `(⋆₀Δ₀, ⋆₀)` | 191 ms | |

The construction and the operators are linear in the mesh. The geometry is the one that costs:
about 10 µs per tetrahedron, from the dual volumes, which walk every flag of faces in each top
simplex (41 visits per tetrahedron). Each face's index and circumcentre are found once per top
simplex, in buffers kept across them, and the squared distances between a flag's points are
computed once per pair, without allocating; the results are bit for bit those of the plain walk
(2026-10-19: 17.4 ms and 55.6 ms before, measured the same day; the table's earlier 109 ms was
on a busier machine). A top simplex is found by
its vertices through a sorted index (binary search): an early version scanned the top simplices,
which made the geometry quadratic in their number.

## GPU (`examples/wgpu -- --bench`)

These were measured on an AMD RX 6900 XT (RADV, Vulkan), with `2²⁰` instances or particles, on
an idle machine (measured again on 2026-10-02). See [shaders.md](shaders.md).

**Instancing: a motor per instance against a matrix per instance.** `2²⁰` PGA2D triangles are
drawn into a 1920x1080 target, each placed either by a unit motor (the vertex shader runs
`unit_motor_sandwich_point`) or by the motor's matrix `m >> Point::slot()` (a `mat3x3`,
computed on the CPU). Times are per frame:

| per instance | bytes (with colour) | CPU preparation | upload + draw | draw only |
|---|---|---|---|---|
| unit motor | 32 | 3.7 ms | 7.3 ms | 5.7 ms |
| matrix | 64 | 7.9 ms | 10.4 ms | 5.7 ms |

* The draw costs the same either way; the sandwich in the vertex shader is free here, since
  the frame is bound by rasterization.
* The motor saves half the upload and most of the CPU work: the matrix has to be built from
  the motor for every instance.
* A PGA2D motor is one `vec4`; a 2D affine matrix needs three in WGSL's layout.

**The particle step on the GPU and on the CPU.** One step of `particle_step` (`m exp(dt B)`
followed by a Newton renormalization, traced from `src/kernels.rs`) for `2²⁰` particles:

| where | per step |
|---|---|
| CPU, the fused kernel in a scalar loop | 5.9 ms |
| CPU, its batch form (SIMD, one thread) | 4.1 ms |
| GPU, the same kernel in a compute shader (pipelined) | 0.12 ms |
| GPU, submit and wait | 0.16 ms |

It is the same program on both sides, so moving an effect to the GPU changes nothing in what
it computes. `--check` compares GPU particles with their CPU twins after up to two seconds of
flight: they agree to `7·10⁻⁶`.

**CSTA's two bivector exponentials on the GPU** (`crates/gax-gpu-tests`, `csta_exp_timing`,
ignored by default; `2¹⁸` invocations of 32 dependent exponentials each, bivectors with entries
up to 1):

| | per exponential | within, of the Rust `f64` exp: entries up to 1 / up to 3 / a half turn and a boost of 12 |
|---|---|---|
| `bivector_exp` (scaling and squaring in the even kind) | **1.8 ns** | `2·10⁻⁵` / `8·10⁻⁵` / `3·10⁻⁵` |
| `bivector_exp_closed` (the closed form, log6d.md §12) | 10 ns | `2·10⁻⁶` / `4·10⁻⁶` / `3·10⁻⁵` |

On the CPU, in `f64`, the closed form is the faster one (3.4 µs against 4.1 µs, and 35 µs to
4.3 µs in 7D). On a GPU it is not: its series (16 terms) and tables (24) are local arrays, which
a GPU keeps in memory rather than registers, while scaling and squaring is uniform multiply-adds.
Two changes brought it from 40 ns to 10 ns: `bivector_exp_from` called once instead of in both
branches of the turning test (invocations of one wavefront that differ in turning ran both;
19 ns), and tables of 24 terms instead of 40, which `f32` does not need (the shift to a centre
is the helper's main cost). Computing the invariants once instead of twice would not pay: the
kernels that compute only them (`bivector_exp_reach`, `bivector_exp_turning`) take under 0.1 ns.
In the `f16` module, `bivector_exp` is the closed form, within `4·10⁻³` of the Rust exp where
scaling and squaring in `f16` is off by up to `4·10⁻²` (`f16_exponentials_on_the_gpu`).

## Law-based rewrites in the tracer

The laws license rewrites (docs/laws.md §4), such as folding a versor chain
`a >> (b >> x)` into `(a * b) >> x`, or reassociating a composition. At run time Rust executes
the expression as written, so a rewrite would have to happen in the tracer. Expanded polynomials
do not depend on bracketing, so the only place a rewrite can matter is the low expansion limits
of the portfolio (ADR-010), where the traced DAG keeps the shape as written.

`crates/gax/tests/trace_rewrites.rs` traces each pair of equivalent kernels and prints the cost at
every limit. The kept kernel is the cheapest; "—" means the strategy was skipped (too many
terms) or overflowed. PGA3D, `Unit` motors unless marked plain:

| kernel | kept | limit 0 | limit 8 | unbounded |
|---|---|---|---|---|
| `a >> (b >> (c >> p))` | **99 mul, 63 add** | 99m 63a | — | 1167m 870a |
| `(a * b * c) >> p` | 129 mul, 101 add | 129m 101a | 375m 291a | 1167m 870a |
| `a >> (b >> p)`, plain | **76 mul, 64 add** | 76m 64a | 118m 72a | 390m 312a |
| `(a * b) >> p`, plain | 86 mul, 72 add | 86m 72a | 113m 89a | 390m 312a |
| `((a * b) >> Point::slot()).of(p)` | 92 mul, 72 add | 92m 72a | 116m 84a | 172m 129a |
| `f.of(g.of(h.of(p)))`, maps of motors | **132 mul, 96 add** | 132m 96a | — | 1167m 870a |
| `f.of(g).of(h).of(p)` | 186 mul, 132 add | 186m 132a | — | 1167m 870a |
| `(m * b) · s` | 42 mul, 28 add | 44m 28a | 42m 28a | 42m 28a |
| `m * (b · s)` | 42 mul, 28 add | 42m 28a | 42m 28a | 42m 28a |

**The result is negative, so no rewrite pass was built.**

* **Folding a versor chain costs more for a single object.** The product of the versors (48 mul
  per motor product) and one sandwich cost more than two sandwiches. Folding pays only when the
  product is reused across many objects, which is visible to the user (prepare it once, as the
  batch kernels do) and not to a trace of one application.
* **Composing maps before applying them** costs more for the same reason.
* **Pulling scalars through products** is found by the portfolio at higher limits anyway.
* **Trace cyclicity and outermorphism fusion** were not tried: no benchmark motivates them, and
  `emit_outer` already derives the minors symbolically.

These numbers are for the drift-tolerant `Unit` kernels. With the earlier kernels the nested unit
chain was 75 mul, and the conclusions were the same.

## Compile time and code size

These are debug builds of the library alone; generic code is compiled only when used.

| algebra | generated lines | product impls | sandwich kernels | debug build |
|---|---|---|---|---|
| VGA2D | 10k | 190 | 20 | 0.4 s |
| VGA3D | 21k | 363 | 42 | 0.9 s |
| PGA2D | 34k | 602 | 108 | 1.4 s |
| STA | 34k | 470 | 48 | 1.6 s |
| PGA3D | 54k | 733 | 140 | 2.5 s |
| CGA2D | 47k | 739 | 80 | 2.3 s |
| CGA3D | 112k | 889 | 88 | 6.3 s |
| STAP | 65k | 571 | 54 | 3.7 s |
| CSTA | 120k | 1044 | 48 | 11.6 s |

Measured on 2026-10-02 with rustc 1.99.0, rebuilding `gax` alone with one algebra (its
dependencies built). With rustc 1.98.1 the same builds took 2 to 3 times as long (CSTA 31.7 s,
CGA3D 14.4 s), with fewer generated lines.

A release build with the first six algebras takes 10.4 s (27 s with rustc 1.98.1).

**Regenerating** all nine standard algebras (`gax-regen`) takes 48 s on 16 cores (34 s when
the generator was first parallelized, before the kind tables, the general inverse and the
closed-form WGSL kernels). It took
about 8 minutes when it ran on one core: CSTA 205 s, CGA3D 173 s, STAP 63 s, STA 23 s,
CGA2D 13 s, and the rest a few seconds. The generator's jobs are pure functions of the
algebra (ADR-030), so it now runs them in parallel and writes their output in order:

* the sandwich kernels, heaviest first, and in each the value path beside the map path;
* the outermorphisms, beside the sandwiches;
* the value methods of each kind;
* the law derivations, one per versor and product;
* the strategies of the compiler's portfolio, for programs over 2000 terms.

Its output is byte for byte the sequential one: `gax-regen --check` passes. What remains is
the longest single jobs, 13 s each: CGA3D's unit sandwiches on a whole multivector and CSTA's
outermorphism from vectors to quadvectors. `gax-regen --verbose --only <algebra>` times one
algebra's phases, and `GAX_GEN_PROFILE=1` lists every job over half a second.

**Building the library** is type checking, not code generation (the code is generic). With
every algebra, rustc 1.98.1 spent 39 s: 20.7 s type checking, 10.3 s borrow checking, 2.3 s writing
metadata, 1.9 s on coherence (`-Z time-passes`). Binding each product's term operator once,
as a closure (ADR-031), cut CSTA alone from 16.3 s to 13.9 s, with the release code
unchanged. Line tables instead of full debug info in the dev profile halve a test binary
(45 MB to 22 MB for `ops_pga3d`).

* **Why generated code costs nothing unused.** Every generated function is either generic (over slots
  and coefficients) or `#[inline]`, so machine code exists only for what a program uses.
* **What does cost.** The cost is in parsing and type-checking the generated impls. That is why the
  algebras are separate cargo features.

## High dimensions (Phase 14)

Measured on 2026-12-03 on the same machine (Ryzen 7 5800X, rustc 1.99.0), with the editor's
analyzer running (load average 2 to 5 before the runs), every run under the memory cap the
project's builds use. Hypotheses H1 and H2 (design.md).

**Blade products on demand (ADR-059).** One product costs 5 ns on demand, on a diagonal metric
(closed form) and on a null basis (a slot per pair) alike, against 1 ns from the table that
was built for every algebra before (`gax-gen/tests/on_demand.rs`, `timings`, 6D).
Regenerating the nine standard algebras, `gax-regen --check` on all 16 threads, the generator
of `main` and of this phase run in turn, five times each (mean, and the range):

| | wall | CPU | peak memory |
|---|---|---|---|
| before (the eager table) | 37.1 s (31.7 to 44.8) | 227.6 s (209.6 to 236.8) | 1094 MB (1050 to 1161) |
| after (on demand) | 36.6 s (32.2 to 40.7) | 230.4 s (218.5 to 246.2) | 1088 MB (1011 to 1144) |
| ratio after / before, mean ± standard deviation of the five pairs | 1.01 ± 0.19 | 1.014 ± 0.064 | 0.996 ± 0.060 |

Two runs of the same generator differ by 6 % here, so the full run does not resolve the
difference. One algebra on one thread does (`GAX_GEN_THREADS=1 gax-regen --check --only`,
five pairs in turn):

| | before | after | ratio |
|---|---|---|---|
| `cga2d` (a null basis: the remembered recursion) | 4.23 s | 4.28 s | 1.013 ± 0.002 |
| `sta` (diagonal: the closed form) | 7.49 s | 7.60 s | 1.015 ± 0.003 |

The generator is 1.3 to 1.5 % slower, the price of a product that costs 5 ns where a lookup
cost 1 ns. (A first version, with a lock around a map of remembered products and the sign by
a loop over the factors, cost 8.5 ns and 26 ns a product and 3.5 % ± 5 % of the full run.)

The output is the same, byte for byte. So are the modules of the 75 `algebra!` declarations
in the tests, benches and examples (up to 9D), emitted by both generators: over the thirty of
them that take more than a second of CPU, the median ratio of CPU time is 1.01 (0.67 to 1.30,
on a machine in use), of peak memory 1.00. The table itself was never the cost below 10D: a
9D algebra's is 262 144 lists, about ten megabytes (8 MB less at the peak for `pga8d`).

**The lower bounds of kernel-costs.md (ADR-064), and the generator as one codegen unit.** The
ranks cost the emission little: at most a tenth of a second of STA's second, and no kernel's
take half a second (`GAX_GEN_PROFILE=1`). Yet the first build with them regenerated STA in
9.8 s where it had taken 7.4 s, and CGA2D in 5.5 s against 4.3 s (CGA3D as before, 31.6 s
against 31.4 s): all of it in the laws, which the change does not touch (STA's 6.3 s →
8.7 s). The new module had changed how the crate is split into its 16 codegen units, and with
that what is inlined into the laws' loops. Built as one unit
(`[profile.release.package.gax-gen]` in the workspace's `Cargo.toml`), the same source is
faster than the generator was before it. One thread, three pairs in turn
(`GAX_GEN_THREADS=1 gax-regen --check --only`; the three runs of a kind within 1 %):

| | before (16 units, no bounds) | the bounds, one unit | ratio |
|---|---|---|---|
| `cga2d` | 4.26 s | 3.95 s | 0.93 |
| `sta` | 7.44 s | 6.91 s | 0.93 |
| `cga3d` | 30.8 s | 29.3 s | 0.95 |

All the standard algebras on 8 threads, three pairs in turn on a machine in use: 33.9 s of
wall time before (32.7 to 35.4) and 35.6 s after (32.1 to 40.3), 231 s of CPU before (220 to
249) and 214 s after (206 to 223): the full run does not resolve the difference, as above.
The generator builds in 29 s as one unit, against 10 s on 16 cores.

**Algebras above 9D (ADR-060).** Vectors (a versor), bivectors, their complements and the
scalars, `no Multivector;`, as the tests of `gax-highdim-tests` declare them. Generation is
`gax-probe` (the best of three); the builds are `cargo test --test <file>` of that crate with
its dependencies built, wall time and the peak memory of rustc (the generator runs inside
it); the kernels are in `f64`, a release build without `target-cpu`, the best of seven
batches (`timings` in each test file).

| | R(10,0) | Cl(9,1), null basis | Cl(10,1) | Cl(11,3) | R(16,0) |
|---|---|---|---|---|---|
| coefficients of a vector / a bivector | 10 / 45 | 10 / 45 | 11 / 55 | 14 / 91 | 16 / 120 |
| generated code | 1.4 MB | 1.4 MB | 1.8 MB | 1.5 MB | 2.0 MB |
| generation | 0.21 s, 68 MB | 0.41 s, 55 MB | 0.32 s, 87 MB | 0.53 s, 0.3 GB | 1.1 s, 0.4 GB |
| debug build and tests | 4.8 s, 0.8 GB | 4.8 s, 0.8 GB | 5.6 s, 1.2 GB | 3.8 s, 0.8 GB | 5.5 s, 1.0 GB |
| release build and the timings | | 36 s, 0.8 GB | 41 s, 1.2 GB | 30 s, 0.8 GB | 53 s, 1.0 GB |
| `a.commutator(b)` of bivectors, so(n)'s bracket (terms) | 163 ns (720) | 200 ns (720) | 286 ns (990) | 725 ns (2184) | 1.03 µs (3360) |
| `a.commutator(v)`, a bivector on a vector | 29 ns | 28 ns | 30 ns | 44 ns | 55 ns |
| `u ^ v` of vectors | 21 ns | 21 ns | 26 ns | 33 ns | 54 ns |
| `u \| v` of vectors | 2.8 ns | 3.0 ns | 11 ns | 8.9 ns | 4.7 ns |
| `a.dual()` of a bivector | 14 ns | 14 ns | 17 ns | 28 ns | 37 ns |
| `Unit<Vector> >> Vector` | 7.3 ns | 7.9 ns | 9.3 ns | 11 ns | 14 ns |
| `Unit<Vector> >> Bivector` | 62 ns | 67 ns | 75 ns | 134 ns | 186 ns |

(R(10,0)'s release build was the first of the session and built the crate's dependencies
with it, 62 s; its test file also declares Cl(0,9), which generates in 7 ms.) A 9D algebra of
this crate with its dense kinds takes minutes and 2.5 to 4.5 GB to compile; these take
seconds, since nothing in them is larger than so(16)'s bracket. A 12D and a 32D declaration of
the same kinds generate in 0.4 s and 4.9 s (0.17 and 0.45 GB); 16D with trivectors added
(560 coefficients) in 1.5 s. A 10D even kind declared explicitly, 512 coefficients and a
product of 262 144 terms, is at the budget: 4.7 s and 17 MB of code to generate.

Before the generator's searches were cut short (ADR-060's table), the same six kinds took
1.0 s in 10D, 26 s in 12D, 77 s in 14D and 353 s (1.2 GB) in 16D to generate, nearly all of it
in the symbolic square of a general 4-vector and the closure of the bivectors under the
product.

**The stack in a debug build.** rustc inlines `#[inline(always)]` functions without
optimization too, each copy with its own temporaries: about 56 bytes per term of a product
and 110 per entry of a sandwich's map. The largest frames of the test binaries, read from
their prologues:

| | R(10,0) | Cl(10,1) | Cl(11,3) | R(16,0) |
|---|---|---|---|---|
| the reflections' test, every sandwich forced inline | 0.84 MB | | 2.0 MB | 3.0 MB (overflows) |
| the same, kernels over 1024 entries as functions (ADR-060) | 0.84 MB | 0.29 MB | 0.27 MB | 0.34 MB |
| the largest single kernel, `Unit<Vector> >> Bivector` (entries) | inlined (765) | 0.12 MB (1045) | 0.25 MB (2275) | 0.39 MB (3480) |

Each test file passes on a thread of 1 MiB, half a test thread's stack; a debug build of the
14D file went from 6.4 s and 1.2 GB to 3.8 s and 0.8 GB with the kernels out of line.

## The inverse in matrices (Phase 14, ADR-061)

`benches/matrix.rs`: Shirokov's method with a Newton–Schulz step (ADR-037), the general inverse
of CGA3D and CSTA until Phase 14's gate, against the inverse by LU that they have since
(`matrix inverse;`). The tables were measured before the switch: the standard algebras
against copies declared with the statement (the same kinds, the same blades in the same
order), in one binary, each pair in turn. The bench now has it the other way round, the
standard algebras against copies without the statement. Hypothesis H3 (design.md).

Ryzen 7 5800X, rustc 1.99.0, `-C target-cpu=native`, one thread. Three repeats of the whole
bench, each started with the 1-minute load below 1.5 (1.3 to 1.5 at the six readings before and
after; a desktop session, otherwise idle). The mean of the three with their range, and the ratio
taken per repeat. (An earlier run is not in the tables: the editor's analyzer started a build
during its second repeat, at a load of 14.)

| `f64` | Shirokov | LU | Shirokov / LU |
|---|---|---|---|
| CGA3D `Multivector::inverse` | 2.31 µs (2.30 to 2.31) | 128 ns (128 to 129) | 18.0 (17.9 to 18.0) |
| CGA3D `Multivector::try_inverse` | 2.73 µs (2.73 to 2.74) | 222 ns (218 to 230) | 12.3 (11.9 to 12.5) |
| CSTA `Even::inverse` | 2.65 µs (2.64 to 2.66) | 121 ns (119 to 126) | 21.9 (20.9 to 22.4) |
| CSTA `Even::try_inverse` | 3.10 µs (3.10 to 3.11) | 209 ns (207 to 213) | 14.8 (14.5 to 15.0) |
| CSTA `Multivector::inverse` | 14.6 µs (14.6 to 14.6) | 282 ns (275 to 286) | 51.8 (51.1 to 52.9) |
| CSTA `Multivector::try_inverse` | 16.2 µs (16.1 to 16.2) | 599 ns (598 to 601) | 27.0 (27.0 to 27.1) |

| `f32` | Shirokov | LU | Shirokov / LU |
|---|---|---|---|
| CGA3D `Multivector::inverse` | 2.32 µs (2.30 to 2.34) | 115 ns (115 to 116) | 20.1 (20.0 to 20.3) |
| CGA3D `Multivector::try_inverse` | 2.77 µs (2.76 to 2.78) | 188 ns (186 to 188) | 14.8 (14.6 to 15.0) |
| CSTA `Even::inverse` | 2.55 µs (2.55 to 2.55) | 104 ns (104 to 104) | 24.5 (24.5 to 24.6) |
| CSTA `Even::try_inverse` | 2.97 µs (2.96 to 2.99) | 181 ns (179 to 182) | 16.5 (16.3 to 16.5) |
| CSTA `Multivector::inverse` | 13.2 µs (13.2 to 13.2) | 213 ns (212 to 216) | 61.7 (61.0 to 62.1) |
| CSTA `Multivector::try_inverse` | 14.7 µs (14.6 to 14.7) | 393 ns (391 to 395) | 37.3 (37.1 to 37.5) |

The dense kinds above 6D, on test algebras declared in the bench (their even parts: 8 × 8 real
matrices, and two of them):

| `f64` | Shirokov | LU | Shirokov / LU |
|---|---|---|---|
| R(7,0) `Even::inverse` (64 coefficients) | 22.8 µs (22.7 to 22.8) | 263 ns (260 to 265) | 86.6 (85.7 to 87.3) |
| R(7,0) `Even::try_inverse` | 24.1 µs (23.9 to 24.2) | 549 ns (546 to 550) | 43.9 (43.8 to 44.0) |
| R(8,0) `Even::inverse` (128 coefficients) | 178 µs (177 to 178) | 700 ns (691 to 707) | 254 (252 to 257) |
| R(8,0) `Even::try_inverse` | 188 µs (187 to 188) | 1.20 µs (1.19 to 1.20) | 157 (156 to 158) |

H3's targets (CSTA `Multivector` under 1 µs, CSTA `Even` and CGA3D `Multivector` under 0.5 µs)
are met four times over. `try_inverse` costs up to twice `inverse`: its test is the residual
`φ(x) φ(x)⁻¹ − 1`, one more product of the matrices and one more change back. Where the time
goes, for CSTA's `Multivector` (8 × 8 real): the two changes of basis are 3 × 64 sums each, the
factorization and the two triangular solves about 2 × 8³ multiply-adds.

Measured again after the gate, with the bench the other way round (three repeats, the
1-minute load 1.0 to 1.1 at every reading): the standard algebras' own `inverse` in `f64`
takes 134 ns (133 to 135) for CGA3D's `Multivector`, 127 ns (127 to 128) for CSTA's `Even` and
267 ns (265 to 267) for CSTA's `Multivector`, against 2.29, 2.70 and 14.5 µs for the copies
with Shirokov's: 17.1, 21.2 and 54.4 times. `try_inverse`: 215, 201 and 565 ns (10.4, 15.2
and 28.5 times). In `f32`: 115, 106 and 216 ns (19.0, 24.2 and 60.9 times), and 184, 184 and
417 ns for `try_inverse` (14.9, 16.0 and 35.1 times). The tables above stand within a few
percent, but for Shirokov's `try_inverse` of CGA3D's `Multivector` in `f64`, 2.24 µs in the
copy (2.16 to 2.31) where the standard algebra's took 2.73.

**Accuracy against the condition number.** Values of known inverse: `x = r (1 + a b) s` with
`r` and `s` products of random vectors, `b` a blade of square `+1` and `a = 1 − 2⁻ʲ`, so that
`x⁻¹ = s⁻¹ (1 − a b) r⁻¹ / (1 − a²)` and the condition (here `max|x| max|x⁻¹|` over the
coefficients, the median of the 200) grows as `2ʲ`. The error is `max|x⁻¹ − reference| / max|reference|` over the
coefficients, the median of 200 values (the largest in parentheses); in `f32` the reference is
the `f64` inverse by LU of the rounded value. The last columns count the values of the 200
that `try_inverse` rejects (`GAX_ACCURACY=1` with the bench, which prints every row):

| CGA3D `Multivector`, condition | `f64` Shirokov | `f64` LU | `f32` Shirokov | `f32` LU | rejected: `f64` Shirokov, LU; `f32` Shirokov, LU |
|---|---|---|---|---|---|
| 4.1 | 2.3 × 10⁻¹⁵ (1.8 × 10⁻⁷) | 2.3 × 10⁻¹⁵ (5.0 × 10⁻¹³) | 4.9 × 10⁻⁶ (8.8) | 8.2 × 10⁻⁷ (1.6 × 10⁻⁴) | 2, 0; 87, 0 |
| 28 | 2.1 × 10⁻¹⁴ (3.0) | 1.6 × 10⁻¹⁴ (7.8 × 10⁻¹²) | 0.98 | 5.8 × 10⁻⁶ (5.9 × 10⁻⁴) | 25, 0; 187, 1 |
| 5.2 × 10² | 1.5 × 10⁻⁷ (10³) | 3.7 × 10⁻¹³ (2.2 × 10⁻¹¹) | 1.0 | 1.2 × 10⁻⁴ (2.5 × 10⁻²) | 141, 0; 200, 30 |
| 9.1 × 10³ | 1.0 | 6.1 × 10⁻¹² (4.9 × 10⁻¹⁰) | 1.0 | 1.9 × 10⁻³ (0.1) | 200, 0; 200, 167 |
| 1.1 × 10⁵ | 1.0 | 6.9 × 10⁻¹¹ (8.4 × 10⁻⁹) | 1.0 | 2.2 × 10⁻² (2.6) | 200, 0; 200, 200 |
| 2.8 × 10⁷ | 1.0 | 1.9 × 10⁻⁸ (2.3 × 10⁻⁶) | 1.0 | 0.96 | 200, 59; 200, 200 |
| 7.7 × 10⁹ | 1.0 | 5.2 × 10⁻⁶ (3.5 × 10⁻³) | 1.0 | 0.99 | 200, 200; 200, 200 |
| 4.2 × 10¹⁴ | 1.0 | 0.32 (4.7) | 1.0 | 1.0 | 200, 200; 200, 200 |

| CSTA `Multivector`, condition | `f64` Shirokov | `f64` LU | `f32` Shirokov | `f32` LU | rejected: `f64` Shirokov, LU; `f32` Shirokov, LU |
|---|---|---|---|---|---|
| 22 | 2.0 × 10⁻¹⁴ (0.99) | 1.8 × 10⁻¹⁴ (3.3 × 10⁻¹²) | 0.84 | 5.6 × 10⁻⁶ (2.4 × 10⁻³) | 27, 0; 167, 1 |
| 1.6 × 10² | 8.3 × 10⁻¹⁰ (1.6) | 1.6 × 10⁻¹³ (4.7 × 10⁻¹¹) | 1.0 | 5.5 × 10⁻⁵ (6.0 × 10⁻³) | 106, 0; 200, 11 |
| 2.8 × 10³ | 0.38 (9.7) | 3.1 × 10⁻¹² (1.3 × 10⁻⁹) | 1.0 | 9.2 × 10⁻⁴ (0.24) | 191, 0; 200, 112 |
| 3.8 × 10⁴ | 1.0 | 4.6 × 10⁻¹¹ (1.1 × 10⁻⁸) | 1.0 | 1.6 × 10⁻² (6.7) | 200, 0; 200, 197 |
| 4.6 × 10⁵ | 1.0 | 5.1 × 10⁻¹⁰ (1.6 × 10⁻⁷) | 1.0 | 0.17 | 200, 1; 200, 200 |
| 1.9 × 10⁸ | 1.0 | 2.1 × 10⁻⁷ (6.0 × 10⁻⁵) | 1.0 | 1.1 | 200, 163; 200, 200 |
| 5.0 × 10¹⁰ | 1.0 | 5.3 × 10⁻⁵ (6.9 × 10⁻³) | 1.0 | 1.0 | 200, 200; 200, 200 |
| 1.4 × 10¹⁴ | 1.0 | 0.16 (17) | 1.0 | 1.1 | 200, 200; 200, 200 |

CSTA's `Even` reads like CGA3D's `Multivector` (the same 4 × 4 complex matrices): at a
condition of 8.7 × 10², 3.6 × 10⁻⁶ by Shirokov's and 5.9 × 10⁻¹³ by LU; at 1.5 × 10⁴, 1.0 and
1.1 × 10⁻¹¹. The error by LU is `ε` times the condition, times 2 to 5 at the median (a few
hundred times the median at the worst of 200), to the end of the range in both precisions.
Shirokov's with one Newton–Schulz step is as accurate at the median up to a condition of
about 30, not at the worst (3.0 against 7.8 × 10⁻¹² at 28), and has no correct digit from 10⁴
in `f64` (30 in `f32`): the step squares a residual that is by then above one. `try_inverse` by LU accepts values up to a condition of 10⁶ to 10⁷ in `f64` and 10² to 10³ in
`f32`, where the residual of the matrices passes `√ε`; Shirokov's rejects most values from
10² to 10³ in `f64` and from about 10 in `f32`, by the same test.

On 1000 random values the residual `max|x x⁻¹ − 1|` is the same for
both: a median of 2.2 × 10⁻¹⁶ in `f64` for CGA3D's `Multivector` and CSTA's `Even`
(the largest 8.4 × 10⁻¹⁵ and 1.4 × 10⁻¹⁴ by Shirokov's, 1.4 × 10⁻¹⁴ and 8.9 × 10⁻¹⁵ by LU),
3.9 × 10⁻¹⁶ against 4.2 × 10⁻¹⁶ for CSTA's `Multivector` (2.8 × 10⁻¹³, 2.3 × 10⁻¹³), and
1.2 × 10⁻⁷ to 2.4 × 10⁻⁷ in `f32` (the largest 1.8 × 10⁻⁵ to 6.4 × 10⁻⁴ by Shirokov's,
4.8 × 10⁻⁶ to 1.1 × 10⁻⁴ by LU).

## Products in matrices (Phase 14, ADR-062)

`benches/products.rs`: the geometric product of two dense values as a table of terms against
the same product through the matrix representation (`matrix products always;`), for the even
part and the whole algebra of R(n,0), `n` from 4 to 9, each algebra declared twice so that
both run in one binary, in turn; and the dense kinds of CGA3D and CSTA, the standard algebras'
own products against copies declared with the statement. Hypothesis H4 (design.md).

Ryzen 7 5800X, rustc 1.99.0, `-C target-cpu=native`, one thread. Three repeats of the whole
bench, each started with the 1-minute load below 1.5 (0.9 to 1.3 at their starts and 1.1 to
2.2 at their ends; a desktop session, otherwise idle). The mean of the three with their range,
and the ratio taken per repeat. (A first repeat is not in the tables: something else on the
machine took the load above 5 during it, and its 8D and 9D rows came out up to four times
slower.)

The columns of counts are what the generator weighs (`ProductCost`): the terms of the table,
and for the matrices the multiply-adds of the matrix products and the sums and scalings of the
three changes of basis.

| `f64` | the algebra as matrices | terms | multiply-adds, sums | table | matrices | table / matrices |
|---|---|---|---|---|---|---|
| R(4,0) `Even * Even` | H ⊕ H | 64 | 32, 32 | 12.8 ns (11.8 to 13.4) | 18.5 ns (17.6 to 19.0) | 0.69 (0.67 to 0.71) |
| R(4,0) `Whole * Whole` | M₂(H) | 256 | 128, 64 | 50.8 ns (47.7 to 55.5) | 35.6 ns (34.7 to 37.2) | 1.43 (1.32 to 1.60) |
| R(5,0) `Even * Even` | M₂(H) | 256 | 128, 64 | 50.5 ns (48.0 to 53.0) | 39.0 ns (38.5 to 39.8) | 1.30 (1.25 to 1.37) |
| R(5,0) `Whole * Whole` | M₂(H) ⊕ M₂(H) | 1024 | 256, 224 | 348 ns (345 to 353) | 73.9 ns (70.6 to 78.3) | 4.72 (4.41 to 4.89) |
| R(6,0) `Even * Even` | M₄(C) | 1024 | 256, 224 | 306 ns (305 to 308) | 44.3 ns (42.7 to 47.4) | 6.92 (6.46 to 7.18) |
| R(6,0) `Whole * Whole` | M₄(H) | 4096 | 1024, 448 | 1.35 µs (1.35 to 1.35) | 161 ns (159 to 165) | 8.40 (8.23 to 8.49) |
| R(7,0) `Even * Even` | M₈(R) | 4096 | 512, 640 | 1.34 µs (1.34 to 1.34) | 130 ns (126 to 133) | 10.3 (10.1 to 10.7) |
| R(7,0) `Whole * Whole` | M₈(C) | 16384 | 2048, 1280 | 10.3 µs (10.2 to 10.5) | 446 ns (444 to 448) | 23.1 (22.9 to 23.4) |
| R(8,0) `Even * Even` | M₈(R) ⊕ M₈(R) | 16384 | 1024, 1664 | 10.3 µs (10.2 to 10.5) | 565 ns (564 to 565) | 18.3 (18.1 to 18.5) |
| R(8,0) `Whole * Whole` | M₁₆(R) | 65536 | 4096, 3328 | 41.7 µs (41.3 to 42.2) | 1.11 µs (1.11 to 1.12) | 37.4 (36.8 to 38.1) |
| R(9,0) `Even * Even` | M₁₆(R) | 65536 | 4096, 3328 | 41.2 µs (40.7 to 41.7) | 1.16 µs (1.16 to 1.16) | 35.5 (35.1 to 35.9) |
| R(9,0) `Whole * Whole` | M₁₆(R) ⊕ M₁₆(R) | 262144 | 8192, 8192 | 166 µs (165 to 168) | 4.34 µs (4.26 to 4.48) | 38.3 (36.8 to 39.4) |

| `f32` | table | matrices | table / matrices |
|---|---|---|---|
| R(4,0) `Even * Even` | 6.57 ns (6.44 to 6.71) | 9.18 ns (8.21 to 11.0) | 0.73 (0.61 to 0.80) |
| R(4,0) `Whole * Whole` | 51.5 ns (48.5 to 55.0) | 41.1 ns (39.3 to 44.7) | 1.26 (1.08 to 1.40) |
| R(5,0) `Even * Even` | 44.4 ns (43.2 to 45.9) | 34.8 ns (32.5 to 39.0) | 1.28 (1.18 to 1.34) |
| R(5,0) `Whole * Whole` | 294 ns (289 to 296) | 60.9 ns (59.8 to 61.5) | 4.82 (4.81 to 4.83) |
| R(6,0) `Even * Even` | 310 ns (309 to 311) | 41.0 ns (40.1 to 41.8) | 7.57 (7.43 to 7.71) |
| R(6,0) `Whole * Whole` | 1.29 µs (1.29 to 1.30) | 103 ns (101 to 107) | 12.5 (12.0 to 12.7) |
| R(7,0) `Even * Even` | 1.45 µs (1.45 to 1.46) | 87.4 ns (86.5 to 89.0) | 16.6 (16.4 to 16.8) |
| R(7,0) `Whole * Whole` | 10.4 µs (10.3 to 10.5) | 342 ns (338 to 345) | 30.3 (29.8 to 30.6) |
| R(8,0) `Even * Even` | 10.9 µs (10.8 to 11.0) | 438 ns (433 to 446) | 25.0 (24.7 to 25.2) |
| R(8,0) `Whole * Whole` | 43.3 µs (43.0 to 43.8) | 916 ns (909 to 931) | 47.3 (47.0 to 47.4) |
| R(9,0) `Even * Even` | 43.1 µs (42.6 to 43.5) | 1.03 µs (1.02 to 1.03) | 41.9 (41.6 to 42.2) |
| R(9,0) `Whole * Whole` | 167 µs (164 to 169) | 3.56 µs (3.56 to 3.57) | 46.8 (46.0 to 47.3) |

The standard algebras' dense kinds, on their null bases:

| `f64` | the algebra as matrices | terms | multiply-adds, sums | table | matrices | table / matrices |
|---|---|---|---|---|---|---|
| CGA3D `Even * Even` | M₂(H) | 256 | 128, 96 | 44.7 ns (42.4 to 47.8) | 43.8 ns (43.1 to 44.7) | 1.02 (0.97 to 1.07) |
| CGA3D `Multivector * Multivector` | M₄(C) | 1024 | 256, 288 | 271 ns (268 to 273) | 50.9 ns (47.7 to 53.5) | 5.34 (5.00 to 5.73) |
| CSTA `Even * Even` | M₄(C) | 1024 | 256, 288 | 306 ns (301 to 311) | 51.1 ns (50.1 to 51.8) | 5.99 (5.97 to 6.01) |
| CSTA `Multivector * Multivector` | M₈(R) | 4096 | 512, 768 | 1.62 µs (1.62 to 1.63) | 141 ns (137 to 148) | 11.5 (11.0 to 11.9) |

| `f32` | table | matrices | table / matrices |
|---|---|---|---|
| CGA3D `Even * Even` | 44.5 ns (42.3 to 48.7) | 39.2 ns (38.1 to 39.7) | 1.14 (1.07 to 1.23) |
| CGA3D `Multivector * Multivector` | 310 ns (309 to 311) | 44.1 ns (43.7 to 44.5) | 7.03 (6.99 to 7.08) |
| CSTA `Even * Even` | 308 ns (307 to 309) | 48.8 ns (48.7 to 49.1) | 6.31 (6.27 to 6.36) |
| CSTA `Multivector * Multivector` | 1.46 µs (1.46 to 1.46) | 96.4 ns (96.1 to 96.6) | 15.2 (15.1 to 15.2) |

* **H4's target**, the even part of 9D under 5 µs, is met four times over (1.16 µs), and the
  whole algebra of 9D is under it too.
* **The crossover is lower than H4 guessed** (a loss below about 6D): the matrices lose only
  for the even part of 4D, two quaternions against a table of 64 terms, and win from 256
  terms on. Tables above 4096 terms are loops over a static table (ADR-034), which is where
  the ratio jumps (7D's whole algebra, 8D's even part).
* **The rule** of `matrix products;` is fitted to these rows: matrices when
  `4 T > 3 (M + S) + 200`, for `T` terms, `M` multiply-adds and `S` sums. It takes the table
  for the first row and the matrices for every other row here; the 16 terms of R(3,0)'s even
  part and the 64 of its whole algebra keep their tables too
  (`gax-gen/tests/matrix_products.rs`).
* **On a null basis** the changes of basis have more sums. CGA3D's `Even`, 16 coefficients,
  is as fast either way (the rule takes the matrices for it); the larger kinds gain as their
  orthonormal cousins do. No standard algebra declares the statement: the gain is real, and
  so is the change in rounding ([numerics.md](numerics.md), "Products in matrices"), where a
  coefficient that the table leaves exactly zero becomes rounding noise.

## Fewer multiplications (Phase 14, ADR-065)

`benches/schemes.rs`: the product of two complex numbers, two quaternions and two dual
quaternions (the even parts of R(2,0), of R(3,0) and of PGA3D) as their tables of terms
against schemes of fewer multiplications (`schemes always;`), over six coefficient types and
over the generator's own polynomials. Each algebra is declared twice, so both run in one
binary, in turn. Hypothesis H5 (design.md).

Ryzen 7 5800X, rustc 1.99.0, `-C target-cpu=native`, one thread. Three repeats of the whole
bench, each started with the 1-minute load below 1.5 (1.2 to 1.5 at their starts and 1.2 to
1.7 at their ends; a desktop session, otherwise idle). The mean of the three with their
range, and the table's time over the scheme's per repeat: above one the scheme is faster.
"The same as three calls" is a dual quaternion kept as two quaternions, its product three
calls of the quaternions' product (not inlined), by the table and by the scheme.

| coefficients | product | table | scheme | table / scheme |
|---|---|---|---|---|
| `f64` | complex numbers, 3 for 4 | 0.867 ns (0.859 to 0.875 ns) | 1.14 ns (1.12 to 1.17 ns) | 0.76 (0.75 to 0.77) |
| `f64` | quaternions, 8 for 16 | 3.45 ns (3.43 to 3.47 ns) | 6.86 ns (5.85 to 7.8 ns) | 0.51 (0.44 to 0.59) |
| `f64` | dual quaternions, 24 for 48 | 10.5 ns (9.51 to 12.4 ns) | 11.4 ns (11.4 to 11.5 ns) | 0.92 (0.84 to 1.08) |
| `f64` | the same as three calls | 11.9 ns (11.8 to 11.9 ns) | 13.8 ns (13.7 to 14 ns) | 0.86 (0.85 to 0.86) |
| `f32` | complex numbers, 3 for 4 | 0.841 ns (0.839 to 0.843 ns) | 0.955 ns (0.954 to 0.956 ns) | 0.88 (0.88 to 0.88) |
| `f32` | quaternions, 8 for 16 | 1.95 ns (1.94 to 1.97 ns) | 8.51 ns (8.48 to 8.57 ns) | 0.23 (0.23 to 0.23) |
| `f32` | dual quaternions, 24 for 48 | 5.24 ns (5.19 to 5.28 ns) | 12.1 ns (12.1 to 12.2 ns) | 0.43 (0.43 to 0.44) |
| `f32` | the same as three calls | 8.03 ns (7.96 to 8.07 ns) | 15.1 ns (14.4 to 15.6 ns) | 0.53 (0.51 to 0.56) |
| `Dual<f64, 6>` | complex numbers, 3 for 4 | 10.9 ns (10.8 to 11 ns) | 11.6 ns (11.5 to 11.6 ns) | 0.94 (0.93 to 0.95) |
| `Dual<f64, 6>` | quaternions, 8 for 16 | 24.8 ns (24.7 to 25 ns) | 30.2 ns (29.9 to 30.5 ns) | 0.82 (0.81 to 0.83) |
| `Dual<f64, 6>` | dual quaternions, 24 for 48 | 71.7 ns (65.7 to 82.1 ns) | 66.7 ns (62.7 to 69.5 ns) | 1.08 (0.95 to 1.21) |
| `Dual<f64, 6>` | the same as three calls | 86.1 ns (80.6 to 96.7 ns) | 97.7 ns (91.1 to 109 ns) | 0.88 (0.87 to 0.89) |
| `Dual<Dual<f64, 3>, 3>` | complex numbers, 3 for 4 | 20.5 ns (20.4 to 20.7 ns) | 27.5 ns (27.1 to 27.8 ns) | 0.75 (0.74 to 0.76) |
| `Dual<Dual<f64, 3>, 3>` | quaternions, 8 for 16 | 148 ns (145 to 150 ns) | 80.8 ns (80.6 to 80.9 ns) | 1.84 (1.79 to 1.87) |
| `Dual<Dual<f64, 3>, 3>` | dual quaternions, 24 for 48 | 408 ns (407 to 409 ns) | 285 ns (282 to 287 ns) | 1.43 (1.43 to 1.44) |
| `Dual<Dual<f64, 3>, 3>` | the same as three calls | 373 ns (367 to 383 ns) | 251 ns (247 to 257 ns) | 1.49 (1.44 to 1.55) |
| `Complex<f64>` | complex numbers, 3 for 4 | 3.57 ns (2.97 to 3.89 ns) | 2.55 ns (2.31 to 2.69 ns) | 1.39 (1.29 to 1.45) |
| `Complex<f64>` | quaternions, 8 for 16 | 13.2 ns (13 to 13.3 ns) | 9.45 ns (9.42 to 9.48 ns) | 1.40 (1.38 to 1.41) |
| `Complex<f64>` | dual quaternions, 24 for 48 | 27.5 ns (27.2 to 27.6 ns) | 21 ns (20.7 to 21.2 ns) | 1.31 (1.30 to 1.32) |
| `Complex<f64>` | the same as three calls | 32.8 ns (32.7 to 32.9 ns) | 28.7 ns (28.5 to 28.9 ns) | 1.14 (1.13 to 1.15) |
| `Fp` | complex numbers, 3 for 4 | 7.91 ns (7.91 to 7.91 ns) | 4.74 ns (4.73 to 4.76 ns) | 1.67 (1.66 to 1.67) |
| `Fp` | quaternions, 8 for 16 | 17.2 ns (17.1 to 17.2 ns) | 16.3 ns (15.9 to 17.1 ns) | 1.05 (1.00 to 1.08) |
| `Fp` | dual quaternions, 24 for 48 | 49.9 ns (47.3 to 51.3 ns) | 39.4 ns (39.3 to 39.5 ns) | 1.27 (1.20 to 1.30) |
| `Fp` | the same as three calls | 55.4 ns (55.3 to 55.4 ns) | 49.2 ns (49.2 to 49.3 ns) | 1.12 (1.12 to 1.13) |

What one sum and one product of a coefficient type take (with the cost of passing the values
in and out, about 0.6 ns, which is all the first two rows show):

| one operation | sum | product |
|---|---|---|
| `f64` | 0.623 ns (0.62 to 0.628 ns) | 0.624 ns (0.62 to 0.629 ns) |
| `f32` | 0.619 ns (0.619 to 0.619 ns) | 0.619 ns (0.619 to 0.619 ns) |
| `Dual<f64, 6>` | 2.03 ns (2.02 to 2.05 ns) | 2.04 ns (2.02 to 2.05 ns) |
| `Dual<Dual<f64, 3>, 3>` | 4.86 ns (4.58 to 5.02 ns) | 8.8 ns (8.76 to 8.89 ns) |
| `Complex<f64>` | 0.623 ns (0.621 to 0.626 ns) | 0.643 ns (0.64 to 0.644 ns) |
| `Fp` | 0.629 ns (0.627 to 0.632 ns) | 1.25 ns (1.24 to 1.25 ns) |

Polynomials are not a coefficient type of the generated code: the two programs the generator
would emit are run by a small interpreter on `gax_gen::poly::Poly`.

| polynomials | product | table | scheme | table / scheme |
|---|---|---|---|---|
| ten terms in three shared variables | complex numbers, 3 for 4 | 40.5 µs (40.5 to 40.5 µs) | 36.2 µs (36.1 to 36.4 µs) | 1.12 (1.11 to 1.12) |
| ten terms in three shared variables | quaternions, 8 for 16 | 165 µs (164 to 166 µs) | 114 µs (114 to 115 µs) | 1.45 (1.44 to 1.45) |
| ten terms in three shared variables | dual quaternions, 24 for 48 | 503 µs (501 to 504 µs) | 352 µs (349 to 355 µs) | 1.43 (1.42 to 1.44) |
| a variable per coefficient | complex numbers, 3 for 4 | 587 ns (586 to 590 ns) | 1.03 µs (1.01 to 1.06 µs) | 0.57 (0.55 to 0.58) |
| a variable per coefficient | quaternions, 8 for 16 | 3.32 µs (3.31 to 3.34 µs) | 8.77 µs (8.72 to 8.87 µs) | 0.38 (0.37 to 0.38) |
| a variable per coefficient | dual quaternions, 24 for 48 | 12.1 µs (11.9 to 12.3 µs) | 29.7 µs (29.5 to 29.8 µs) | 0.41 (0.40 to 0.41) |

Rounding in `f32`, on 20 000 random products with coefficients in `[-1, 1)`, against the same
product in `f64`; the bound is `Program::error_bound` of the program for coefficients of
magnitude at most one (`tests/schemes.rs`, `rounding_within_the_bounds`):

| product | bound of the table | bound of the scheme | largest error, table | largest error, scheme |
|---|---|---|---|---|
| complex numbers | 4 u | 25 u | 1.89 u | 6.48 u |
| quaternions | 12 u | 162 u | 3.49 u | 7.77 u |
| dual quaternions | 32 u | 372 u | 5.87 u | 8.62 u |

* **`f32` and `f64` lose,** as H5 says: 0.23 to 0.92 of the table's speed. Their product
  costs what their sum does, the table's terms vectorize, and a scheme has more operations.
* **`Dual<f64, 6>` does not gain** (0.82 to 1.08). By count its product is 19 operations
  against 7 for a sum, but its seven parts take the lanes of the machine and one product
  takes what one sum does.
* **`Complex<f64>`, the jets of jets and `Fp` gain** on the quaternions and the dual
  quaternions: 1.40 and 1.31, 1.84 and 1.43, 1.05 and 1.27. The jets of jets are the
  second-order jets of the numga ports (16 numbers, 82 operations for a product against 16
  for a sum).
* **Karatsuba's 3 for 4 follows no cost**: a gain on `Complex<f64>` (1.39) and `Fp` (1.67),
  a loss on the jet of jets (0.75), whose product is the dearest. Under `schemes;` no type
  takes it.
* **Polynomials gain where sums do not grow them** (every coefficient in the same few
  variables: 1.12 to 1.45) and lose where they do (a variable per coefficient, as in a
  traced kernel: 0.38 to 0.57). The tracer's `Sym` keeps the table.
* **One function or three calls.** The dual quaternions' scheme is three products of
  quaternions. Emitted as one function of 24 products, it took 707 ns on the jets of jets,
  2.5 times its 285 ns as three calls; on `Dual<f64, 6>` three calls took 114 ns, 1.7 times
  the 66.7 ns of one function, and on `Fp` 51 ns against 39 (single passes of earlier
  builds of the bench against the table above). The generated code calls for a coefficient
  type of more than 64 bytes and inlines for a smaller one. The table's own 48 terms on the
  jets of jets are faster as three calls of 16 terms too (373 ns against 408).
* **Between builds** of the bench single rows moved more than between repeats: the
  quaternions' table on the jets of jets took 96 to 110 ns in three earlier builds and 148 ns
  in this one (its scheme 80 to 84 ns in all four), so that ratio is 1.1 to 1.8.
* **Not adopted.** Where a scheme is faster, the bound on its rounding is 12 to 14 times the
  table's (6 for Karatsuba's), the errors seen 1.5 to 3.4 times, and a coefficient that the
  table leaves exactly zero is rounding noise ([numerics.md](numerics.md), "Products by a
  scheme"). `schemes;` is a statement for who needs it; no standard algebra declares it.

## Derivatives of many inputs (Phase 15, ADR-066 to ADR-068)

`benches/derivatives.rs`: what a gradient costs against its function, by the number of
inputs and by the method, every method in the one binary. Hypotheses H2 to H4 of Phase 15
(design.md).

Ryzen 7 5800X, rustc 1.99.0, `-C target-cpu=native`, one thread, commit `4298aad`. Three
repeats of the whole bench, each started with the 1-minute load below 1.5 (1.06, 1.41 and
1.46 at their starts, 1.41 to 1.55 at their ends: a desktop session, the bench itself one of
it). The mean of the three with their range, and each ratio per repeat, its mean and range.
(An earlier set of repeats was dropped whole: the editor's own workspace check ran through
the second.)

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench derivatives
```

**A deep function of few inputs: a misfit of cameras** (numga's `estimation/camera_fit`). Per
camera, the exponential of a bivector, and for each of thirty points a map, a sandwich, a
unitization and a squared distance. The inputs are the first `N` coefficients of the
cameras' generators, six a camera, so 12, 24 and 48 inputs are 2, 4 and 8 cameras. "Recorded"
is the tape's entries, 32 bytes each in `f64` and 8 more while the sweep runs.

| inputs | value | forward jets | tape | recorded | forward / value | tape / value | tape / forward |
|---|---|---|---|---|---|---|---|
| 1 | 151 ns (150 to 151) | 435 ns (434 to 438) | 18.4 µs (18.2 to 18.6) | 3 170 | 2.88 (2.88 to 2.89) | 122 (121 to 123) | 42.3 (42.0 to 42.6) |
| 3 | 156 ns (154 to 157) | 1 µs (0.98 to 1.02) | 18.4 µs (18.1 to 18.6) | 3 178 | 6.44 (6.23 to 6.63) | 118 (117 to 119) | 18.3 (17.7 to 18.8) |
| 6 | 161 ns (158 to 167) | 1.59 µs (1.58 to 1.61) | 18.5 µs (18.4 to 18.6) | 3 184 | 9.85 (9.64 to 9.99) | 115 (111 to 117) | 11.6 (11.5 to 11.7) |
| 12 | 321 ns (319 to 323) | 11.5 µs (10.6 to 12.6) | 37.3 µs (37.1 to 37.6) | 6 367 | 35.7 (33.0 to 39.3) | 116 (116 to 117) | 3.28 (2.97 to 3.50) |
| 24 | 639 ns (630 to 652) | 66.8 µs (61.9 to 72.2) | 76.3 µs (74.8 to 77.9) | 12 733 | 105 (98 to 114) | 119 (118 to 121) | 1.15 (1.04 to 1.23) |
| 48 | 1.25 µs (1.23 to 1.27) | 230 µs (228 to 232) | 150 µs (149 to 152) | 25 417 | 184 (181 to 189) | 121 (119 to 122) | 0.65 (0.64 to 0.67) |

| second order, 6 inputs | time | over the tape gradient |
|---|---|---|
| tape gradient | 18.7 µs (18.5 to 18.8) | 1.00 (1.00 to 1.00) |
| Hessian on a step, forward over reverse (`tape::hvp`) | 25.3 µs (25 to 25.6) | 1.35 (1.35 to 1.37) |
| Hessian on a step, reverse over forward (jets inside the tape) | 58.8 µs (57.7 to 59.5) | 3.15 (3.12 to 3.18) |
| the whole Hessian, jets of jets (`jet::hessian`) | 72.1 µs (71 to 74.3) | 3.86 (3.77 to 4.02) |

* **The value runs twenty operations a nanosecond** (3 170 in 151 ns): the generated
  kernels are straight-line code that the compiler packs into vector registers. The tape
  records one entry per operation and reads it back: 5.8 ns an operation for the two
  passes, so a gradient costs 115 to 122 values whatever the number of inputs.
* **Forward jets cost more than their count** from one camera to two: 2.9, 6.4 and 9.9
  values at 1, 3 and 6 inputs, then 36, 105 and 184 at 12, 24 and 48: every camera's work
  carries every camera's directions, and a jet of 13 numbers costs more than 13/7 of one
  of 7 (11.5 µs at 12 inputs, where twice the work on jets twice as long would be 5.9).
* **The tape passes the jets between 24 and 48 inputs** (the tape over forward: 1.15 at 24,
  0.65 at 48), near 27. At the port's six inputs forward mode is 11.6 times faster.
* **A Hessian on a step** costs 1.35 tape gradients forward over reverse (a tape of dual
  numbers) and 3.15 reverse over forward (jets inside the tape: three entries where the
  other has one of 48 bytes). At six inputs the whole Hessian by jets of jets costs 3.9
  tape gradients, less than three steps' worth.

**A sum of local terms over many inputs: a chain** (numga's `mechanics/hanging_chain`, in
space). Beads on stiff springs under their weight: `n − 1` springs of two sites and `n`
weights of one.

| sites (inputs) | energy | `field::gradient` | `gradient_of_sum` | `tape::field_gradient` | recorded | assembled / energy | tape / energy | `field::gradient` / assembled | tape / assembled |
|---|---|---|---|---|---|---|---|---|---|
| 8 (24) | 14.9 ns (14.9 to 14.9) | 625 ns (616 to 633) | 221 ns (206 to 229) | 546 ns (541 to 553) | 124 | 14.9 (13.9 to 15.4) | 36.7 (36.4 to 37.2) | 2.83 (2.74 to 2.98) | 2.47 (2.37 to 2.62) |
| 32 (96) | 72.8 ns (72.7 to 72.8) | 9.41 µs (9.33 to 9.54) | 822 ns (800 to 846) | 2.24 µs (2.19 to 2.29) | 532 | 11.3 (11.0 to 11.6) | 30.7 (30.1 to 31.5) | 11.5 (11.0 to 11.9) | 2.72 (2.64 to 2.79) |
| 128 (384) | 316 ns (316 to 316) | 147 µs (145 to 149) | 3.28 µs (3.21 to 3.42) | 8.8 µs (8.69 to 8.96) | 2 164 | 10.4 (10.2 to 10.8) | 27.8 (27.5 to 28.4) | 44.7 (42.4 to 46.3) | 2.68 (2.55 to 2.78) |
| 512 (1 536) | 1.29 µs (1.28 to 1.29) | 2.33 ms (2.33 to 2.33) | 13.1 µs (12.8 to 13.7) | 35.5 µs (34.8 to 36.3) | 8 692 | 10.2 (10.0 to 10.6) | 27.6 (27.1 to 28.2) | 178 (170 to 181) | 2.71 (2.54 to 2.81) |

| sites (inputs) | `field::hessian` | `hessian_of_sum` | by columns | `tape::field_hvp`, one step | `field::hessian` / assembled | columns / assembled | assembled Hessian / assembled gradient | Hessian on a step / tape gradient |
|---|---|---|---|---|---|---|---|---|
| 8 (24) | 14.6 µs (14.5 to 14.8) | 1.48 µs (1.46 to 1.5) | 2.39 µs (2.35 to 2.4) | 903 ns (897 to 909) | 9.87 (9.67 to 10.14) | 1.61 (1.61 to 1.62) | 6.70 (6.46 to 7.09) | 1.65 (1.63 to 1.67) |
| 32 (96) | 865 µs (856 to 870) | 5.79 µs (5.65 to 5.96) | 9.96 µs (9.82 to 10) | 3.67 µs (3.64 to 3.7) | 149 (144 to 154) | 1.72 (1.68 to 1.78) | 7.04 (7.03 to 7.05) | 1.64 (1.60 to 1.69) |
| 128 (384) | 54.9 ms (54.5 to 55.3) | 23.4 µs (22.7 to 24.1) | 40.4 µs (40 to 40.7) | 14.6 µs (14.5 to 14.7) | 2 348 (2 259 to 2 439) | 1.73 (1.68 to 1.80) | 7.13 (7.05 to 7.28) | 1.66 (1.64 to 1.69) |
| 512 (1 536) | 3.49 s (3.48 to 3.52) | 94.4 µs (92 to 96.8) | 163 µs (160 to 165) | 59.8 µs (59.7 to 59.9) | 37 043 (35 913 to 38 246) | 1.73 (1.69 to 1.80) | 7.19 (7.08 to 7.32) | 1.68 (1.65 to 1.72) |

* **`field::gradient` grows with the square of the field and `field::hessian` with its
  cube** (one evaluation of the whole energy per site, and per pair of sites): 2.3 ms and
  3.5 s at 512 sites.
* **Assembled, the gradient costs 10 to 15 energies at every size** (14.9, 11.3, 10.4, 10.2)
  and the Hessian 7 gradients. Against the general functions that is 2.8 times at 8 sites
  and 178 at 512 for the gradient, 9.9 and 37 000 for the Hessian. The assembled gradient
  moved most between repeats (7 % at 8 sites, 3 % above).
* **By columns** (the path for terms of more than twelve directions) costs 1.6 to 1.8 times
  the jets of jets on a spring of six.
* **The tape costs 28 to 37 energies** (4.1 ns an operation: the energy does not vectorize
  as the camera's kernels do), 2.5 to 2.7 assembled gradients, and beats `field::gradient`
  from the smallest field measured: 1.14 times at 8 sites (24 inputs), 4.2 at 32, 16.7 at
  128, 66 at 512.
* **A Hessian on a step** costs 1.64 to 1.68 tape gradients. The whole Hessian of a coupled
  function by such columns would be `3 n` of them: 21.7 µs at 8 sites against 14.6 µs for
  `field::hessian`, 352 µs against 865 µs at 32, 92 ms against 3.5 s at 512.

### The ports (WP5)

Four ports of `examples/numga`, old and new in the same test binary while both existed
(release, no `-C target-cpu`; Ryzen 7 5800X, rustc 1.99.0; 1-minute load 1.5 to 1.8, a build
having just ended; each time the best of nine batches, three repeats unless said). The
commits: `8a3a9ca`, `415880f`, `d904e95`, `521f7f7`.

| Port | What | Before | After | Ratio | Kept? |
|---|---|---|---|---|---|
| `mechanics_hanging_chain` (62 inputs) | a Newton step | 1.09 ms (`field::hessian`) | 20.7 to 20.9 µs (`hessian_of_sum`, 6.2 µs of it the derivatives) | 52× faster | migrated |
| | the force | 32.6 to 34.0 µs (`field::gradient`) | 0.92 to 0.95 µs (`gradient_of_sum`) | 35× faster | migrated |
| `surfaces_koebe` (122 residuals of 32 circles) | residuals and Jacobian | 2.55 to 2.84 µs (by hand) | 1.04 to 1.07 µs (`jacobian_of_terms`), equal in every cell | 2.6× faster | migrated |
| | a Gauss-Newton step | 0.29 to 0.55 ms, nearly all the least-squares solve | the same | 1 | |
| `estimation_camera_fit` (6 inputs) | the gradient | 2.78 to 2.80 µs (jets, 10.1 to 10.6 values) | 19.1 to 19.4 µs (tape, 69 to 73 values; 3,166 operations) | 6.8 to 7.0× slower | jets kept; the tape is a test |
| `mechanics_freeform` (108 inputs, 1,600 samples) | a time step, the minimizer swapped | 6.27 to 6.49 ms (the port's loop; 1,935 evaluations in 200 steps) | 6.17 to 6.41 ms (`gax::minimize`; 1,905) | 1 | migrated |
| | a time step, the forces from the energy by the tape | 6.29 to 6.43 ms (stress by hand) | 20.2 to 20.6 ms (`tape::field_gradient` per band of 64 samples) | 3.2× slower | by hand kept; the tape is a test |
| | the same by sums of terms | | 224.5 ms (`gradient_of_sum`, each sample on jets along its 36 controls; two runs) | 35× slower | no |

* The hanging chain's force costs more in the port (33 µs) than the bench's chain of 32
  sites (9.4 µs): the port's whole energy builds its links through two sparse maps.
* Koebe's Jacobian from the residuals equals the formula `c | Vector::slot()` written out
  (the residuals and the maps compared with `==` at every one of the twenty steps), and is
  faster than
  it: `SparseMap::from_columns` with a closure per cell against one evaluation of two
  products on jets of eight directions.
* Freeform after 200 time steps differs by `2.6e-3` (of a bunny 2.2 high) between the two
  minimizers, the first step being the same bit for bit and the second differing by
  `1.1e-16`. That is the port's own sensitivity: its own minimizer with its start scaled by
  `1 + 4e-16` differs by `3.1e-3` at step 200, along the same growth (`1e-11` at step 40,
  `3e-7` at step 80: a stop at `1e-7` that flips). The forces by tape and by terms agree
  with the forces by hand the same way (bit for bit at step 1).
* Freeform's potential runs its bands on threads it starts at every evaluation, so every
  evaluation allocates its tapes anew (the tape is per thread); the 3.2 includes that.

### A field's Hessian on the tape (ADR-072)

After the gate `field::gradient` and `field::hessian` are the tape's, and the jets' are
`field::gradient_forward` and `field::hessian_forward`. (The tables above keep the names of
their commit: their `field::gradient` and `field::hessian` are the forward ones, and their
`tape::field_gradient` and `tape::field_hvp` are today's `field::gradient` and
`field::hvp`.) The chain of `benches/derivatives.rs` again, every method in the one binary:
commit `13aa734`, three repeats, the 1-minute load 1.41, 1.28 and 1.38 at their starts and
1.89, 1.84 and 2.04 at their ends (a desktop session; the bench itself is one of it).

| sites (inputs) | energy | `field::gradient` (tape) | `gradient_forward` (jets) | forward / tape |
|---|---|---|---|---|
| 8 (24) | 15 ns (14.9 to 15.2) | 586 ns (542 to 667) | 626 ns (619 to 634) | 1.08 (0.94 to 1.15) |
| 32 (96) | 72.9 ns (72.4 to 73.4) | 2.23 µs (2.17 to 2.3) | 9.32 µs (9.29 to 9.34) | 4.19 (4.04 to 4.29) |
| 128 (384) | 316 ns (316 to 317) | 8.89 µs (8.83 to 9) | 146 µs (146 to 147) | 16.5 (16.4 to 16.5) |
| 512 (1536) | 1.3 µs (1.29 to 1.31) | 35.6 µs (35.4 to 35.8) | 2.33 ms (2.32 to 2.35) | 65.5 (65.1 to 66.3) |

| sites (inputs) | `field::hessian` (tape, a sweep per input) | `hessian_forward` (jets of jets) | forward / tape | `hessian_of_sum` (the terms at hand) | tape / assembled | a sweep / `field::hvp` |
|---|---|---|---|---|---|---|
| 8 (24) | 20.5 µs (20.1 to 20.9) | 14.7 µs (14.7 to 14.7) | 0.72 (0.70 to 0.73) | 1.6 µs (1.58 to 1.63) | 12.8 (12.3 to 13.2) | 0.90 (0.83 to 0.96) |
| 32 (96) | 331 µs (325 to 334) | 864 µs (858 to 869) | 2.61 (2.59 to 2.64) | 6.36 µs (6.29 to 6.46) | 52.0 (51.3 to 53.0) | 0.92 (0.91 to 0.93) |
| 128 (384) | 5.18 ms (5.13 to 5.22) | 55.5 ms (54.7 to 56.6) | 10.7 (10.5 to 10.9) | 25.6 µs (25.3 to 26.1) | 202 (197 to 205) | 0.89 (0.88 to 0.90) |
| 512 (1536) | 84.4 ms (83.1 to 85.8) | 3.49 s (3.46 to 3.53) | 41.4 (41.0 to 42.0) | 103 µs (100 to 105) | 821 (804 to 842) | 0.90 (0.89 to 0.92) |

* The gradient: the tape and the jets meet at 8 sites (24 inputs), and the tape's cost per
  input stays where it is (23 to 24 ns) while the jets' grows with the field.
* The Hessian: a recording and a sweep per input, each 0.9 of a `field::hvp` (which is
  60.8 µs at 512 sites, 1.7 gradients). The jets of jets are faster at
  8 sites (1.4 times) and slower from about a dozen: 2.6 times at 32, 41 times at 512.
* Where the terms are at hand `hessian_of_sum` does not grow with the field and is 13 to
  820 times faster than the tape's columns: `field::hessian` is for the function that is
  not a sum of local terms, or whose terms nobody has written apart.
* On electrostriction's energy through its dense solve (38 inputs, in the port's test
  binary, release, three runs): the gradient 0.38 to 0.40 ms on the tape and 2.65 to
  2.78 ms forward; the Hessian 21.6 to 22.0 ms and 77.6 to 81.7 ms; the chain rule the port
  writes by hand (one factorization, 38 solves) 0.60 to 0.64 ms; one recording is 54 234
  operations, 2.2 MB.

### Adjoint kernels (ADR-070, an experiment; deleted in Phase 16)

The tape's gradient with every multiplication of a kernel recorded (`tape`) against the
same with a kernel as one call whose adjoint is generated code (`calls`, the statement
`adjoint kernels;`). PGA3D's kinds and CGA3D's even part were declared twice in one binary
(`benches/adjoint_kernels.rs`), without the statement and with it, and each function was
written once for both. It was measured twice. The second measurement decided the
experiment, and the statement, the generator's module, the tests and the bench are deleted:
the last commit that has them is `3083427`.

**Phase 15: the products and the sandwiches of values as calls.** The working tree after
`13aa734`, criterion, three repeats, the 1-minute load 1.27, 1.43 and 1.17 at their starts
and 1.69, 1.17 and 1.04 at their ends.

| function | value | tape | calls | tape / calls | tape / value | calls / value | recorded: tape | calls | bytes: tape | calls | bytes, tape / calls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a camera's misfit, 6 inputs | 184 ns (183 to 185) | 18.4 µs (18.4 to 18.5) | 13.1 µs (13.1 to 13.2) | 1.40 (1.40 to 1.41) | 100 (100 to 101) | 71.5 (70.8 to 72.0) | 3 184 | 2 074 | 127 360 | 88 000 | 1.45 |
| eight cameras' misfit, 48 inputs | 1.47 µs (1.46 to 1.48) | 148 µs (148 to 149) | 105 µs (105 to 105) | 1.41 (1.41 to 1.42) | 101 (100 to 102) | 71.6 (71.0 to 72.0) | 25 417 | 16 537 | 1 016 680 | 701 800 | 1.45 |
| a thousand PGA3D motors' product, 8 000 inputs | 6.15 µs (6.15 to 6.15) | 521 µs (520 to 521) | 92.8 µs (92.2 to 93.2) | 5.61 (5.59 to 5.65) | 84.7 (84.6 to 84.8) | 15.1 (15.0 to 15.2) | 95 928 | 17 007 | 3 837 120 | 896 064 | 4.28 |
| a thousand CGA3D even versors' product, 16 000 inputs | 35.8 µs (35.7 to 35.9) | 3.4 ms (3.38 to 3.44) | 282 µs (281 to 282) | 12.1 (12.0 to 12.2) | 95.1 (94.6 to 95.8) | 7.87 (7.84 to 7.88) | 511 536 | 33 015 | 20 461 440 | 1 728 192 | 11.84 |

**Phase 16, the deciding measurement: also a map applied (`of`) and the sandwiches of maps
as calls**, a call per slot entry (commit `3083427`). The value, the tape and the calls are
timed in turn, 50 rounds of 20 ms each, and a time is the median of its 50; three repeats,
each started with the 1-minute load under 1.5: 1.42, 1.33 and 1.35 at their starts, 1.33,
1.35 and 1.42 at their ends. A number is the middle repeat, with the smallest and the
largest. Ryzen 7 5800X, rustc 1.99.0, `-C target-cpu=native`.

| function | value | tape | calls | tape / calls | tape / value | calls / value | recorded: tape | calls | bytes: tape | calls | bytes, tape / calls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a camera's misfit, 6 inputs | 184 ns (184 to 184) | 18.75 µs (18.70 to 18.80) | 9.57 µs (9.565 to 9.574) | **1.96 (1.955 to 1.963)** | 102 (102 to 102) | 52.0 (52.0 to 52.1) | 3 184 | 1 054 | 127 360 | 57 520 | 2.21 |
| eight cameras' misfit, 48 inputs | 1.465 µs (1.465 to 1.465) | 150.4 µs (150.1 to 150.5) | 75.18 µs (75.14 to 75.24) | **2.00 (1.998 to 2.002)** | 103 (102 to 103) | 51.3 (51.3 to 51.3) | 25 417 | 8 377 | 1 016 680 | 457 960 | 2.22 |
| a thousand PGA3D motors' product, 8 000 inputs | 6.156 µs (6.154 to 6.156) | 522.0 µs (522.0 to 522.9) | 93.01 µs (92.99 to 93.02) | 5.61 (5.61 to 5.62) | 84.8 (84.8 to 84.9) | 15.1 (15.1 to 15.1) | 95 928 | 17 007 | 3 837 120 | 896 064 | 4.28 |
| a thousand CGA3D even versors' product, 16 000 inputs | 35.96 µs (35.90 to 35.96) | 3.511 ms (3.500 to 3.511) | 261.7 µs (261.7 to 261.9) | 13.4 (13.38 to 13.42) | 97.6 (97.5 to 97.7) | 7.29 (7.28 to 7.29) | 511 536 | 33 015 | 20 461 440 | 1 728 192 | 11.84 |

The camera's misfit of 6 inputs, repeat by repeat: the tape 18.80, 18.70 and 18.75 µs, the
calls 9.574, 9.565 and 9.566 µs, the ratio 1.963, 1.955 and 1.960.

* **H6 of Phase 16 is refuted: 1.96 times, where adopting the statement asked for 3** (1.40
  in Phase 15). The value has the same bits with the statement as without it, and the
  gradients agree to `1e-12`.
* **The record shrank three times and the time two.** With the maps applied and the
  sandwiches of maps as calls the camera records 1 054 entries for 3 184; what is left is
  the exponential, the division by the weight, the scalar multiple and the distances, and
  about seventy calls (two a point and a dozen for the maps, counted in the function's
  text). A call does not cost what its entries cost: the chain's motor
  product takes 93 ns as a call, whatever is inside it (the record of a call is a function
  of its own that borrows the thread's tape and extends three lists, and its pullback goes
  through a function pointer), and an entry of the plain tape takes 5.9 ns here. A motor
  product is 88 entries, and gains 5.6 times; a 4 × 4 map on a point is 28, and a sandwich
  of a point about 40: kernels of that size gain two times, not five. This is an estimate
  from the totals, not a profile.
* **A chain of products is where it gained**: every operation but the last sum inside a
  call. A PGA3D motor product is 88 entries on the tape and 9 as a call (8 outputs and the
  call), 5.6 times faster for the whole gradient; a product of CGA3D's even versors (16
  coefficients, 256 multiplications) is 496 entries or 17, 12 to 13 times faster. In bytes
  the PGA3D chain is 4.3 times smaller, not 9.8: a call keeps its sixteen inputs' values
  and entry numbers beside the entries (192 bytes), and the entries are 40 bytes with the
  sweep's adjoint. No port has such a function (ADR-071, section 5).
* **The price grew with the calls.** The module of the standard PGA3D with the statement
  was 6.54 MB of source for 4.08 MB in Phase 15 (1.60 times: 506 of its 1 315 products and
  176 of its 196 sandwiches with an adjoint) and 7.76 MB for 4.10 MB in Phase 16 (1.89
  times: a second kernel for each of the 176 sandwiches, on a map's slot entry, and 39
  sizes of a map applied); CGA3D's 13.20 MB for 5.72 MB (2.31 times: 577 of 889 and 87 of
  88) and then 17.43 MB for 5.74 MB (3.04 times). Generating PGA3D's took 1.7 s for 0.2 s
  (a debug build of the generator, the second emission in one process), CGA3D's 11.1 s
  after 8.6 s. A binary that declares the algebra, takes one gradient through a product
  and prints it, built three times each at four jobs (rustc 1.99.0; the load 1.0 to 4.1 in
  Phase 15, 1.3 to 3.1 in Phase 16):

  | the algebra declared | measured | debug, without | with | release, without | with |
  |---|---|---|---|---|---|
  | PGA3D's ten kinds | Phase 15 | 3.9 s (3.88 and 3.88; a first build with the dependencies left out) | 10.0 s (9.91 to 10.05) | 4.2 s (4.09 to 4.40) | 9.5 s (9.28 to 9.85) |
  | | Phase 16 | 3.8 s (3.83 to 3.94) | 14.3 s (14.29 to 14.33) | 3.9 s (3.83 to 3.87) | 13.0 s (12.94 to 13.02) |
  | CGA3D's even part (five kinds) | Phase 15 | 14.0 s (13.97 to 14.05) | 17.5 s (17.34 to 17.59) | 13.2 s (12.97 to 13.52) | 15.6 s (15.28 to 15.87) |
  | | Phase 16 | 13.9 s (13.85 to 13.98) | 19.8 s (19.78 to 19.84) | 11.8 s (11.76 to 11.84) | 17.2 s (16.96 to 17.20) |

  2.6 and 2.3 times the build for PGA3D in Phase 15 and 3.7 and 3.4 times in Phase 16;
  1.25 and 1.2 times for CGA3D's even part, then 1.4 and 1.45 times. Every user of the
  algebra would pay it, with a tape or without.

## The ports at numga 2.0 (Phase 16)

Measured by the agents that wrote the ports, each in its own build directory under the
12 GB cap with four jobs (release, no `-C target-cpu`; Ryzen 7 5800X, rustc 1.100.1), on a
machine where two other builds waited for the same lock: the 1-minute load was 1.3 to 6, so
these are sizes, not benchmarks. Where a line says "numga", it is numga `6e6dbaa4` on the
same machine.

### What a declared algebra costs a build

| Declaration | Generators | Kinds and parts | Added to a release build |
|---|---|---|---|
| the transport on a sheet (`shared/thermodynamics_transport.rs`) | 5 (two null) | 17 now (measured with the thermocouple's, fewer) | 4.6 s (18.8 to 23.4 s for the crate's library) |
| induced_charge's `x+y+t-w0` | 4 | | 2 to 4 s |
| the junction's `x+y+t-` times `a+b+` | 5 | | 4 to 5 s |
| saltfingers' `x+y+w0` times `v0 m0 s0 n0` | 7 | | the port builds and tests in 21 s |
| the devices' bar, `x+t-w0` times `n0 p0 h0 l0` | 7 | 10 | **13.0 s** |
| the devices' sheet, `x+y+t-w0` times the same | 8 | 11 | 1.0 s |

The 7-generator bar costs thirteen times the 8-generator sheet that has the same kinds and
one more. The cause is not measured (`TODO.md`, Phase 16, has a suspect in the generator's
kernel extraction). A port's first build from nothing (gax with the features the example
crate uses) takes 2 to 3.5 minutes at four jobs.

### The new ports, a step or a run

| Port | Size | Time |
|---|---|---|
| `thermodynamics_thermocouple` | 623 vertices | 75 frames under 20 ms |
| `thermodynamics_rubber_band` | | 9 µs a step |
| `thermodynamics_magnetotransport` | 409 vertices, a sparse LU and two right-hand sides | 1 ms a steady state |
| `thermodynamics_flame` | 95 651 vertices | 3.2 ms a step |
| `thermodynamics_snowflake` | 61 625 vertices | 4.3 ms a step |
| `thermodynamics_semiconductor_devices` | MOSFET, 285 vertices; solar cell, 972 | 73 ms and 136 ms a steady state, numga's times |
| `electromagnetism_superconductor` | 8 382 unknowns | 0.15 s a factorization, 122 of them in the schedule (19 s) |
| `electromagnetism_dynamo` | numga's ball | 7.0 ms a step |
| `fluids_mhd_sphere` | 10 242 vertices | 7.5 ms a Runge-Kutta step |
| `fluids_convection` | 96×25 strip | 0.80 ms a step |
| `fluids_saltfingers` | | 7.1 ms a step |
| `fluids_electrokinetics` | 64×41 | a Newton step 30 ms, the coupled factorization 0.55 s, 1.1 ms a drive |
| `fluids_superfluid` | 65×33 | twice 1 400 steps in 0.2 s |
| `quantum_condensate` | 3 626 vertices | 700 steps in 0.6 s (numga 3.6 s) |
| `quantum_skyrmions` | 48×48 | five checks in 0.6 s |
| `mechanics_articulated` | 17 joints | 47 µs a step in flight, 55 µs on the ground |

* **The sparse LU is the cost of the larger ports.** It takes 0.9 s for a Laplacian of
  23 000 vertices and 17 s for electrokinetics' coupled system of 46 000 at numga's size,
  and it cannot factor again on a kept ordering, so a schedule of 122 solves with changing
  cells orders 122 times. The superconducting rod's default test runs at half numga's size
  for it (2 s), the full size is `#[ignore]`d.
* **`mechanics_articulated` keeps its derivatives by hand.** The 17 joint forces take
  3.4 µs by hand, 19.9 µs as the tape's gradient of the potential energy and 26.9 µs by
  jets (`gradient_forward`); the energy alone takes 0.71 µs. The tape and the jets are the
  tests of the hand-written ones.

### The ports on Phase 15's tools (WP6)

Each in its own test binary (release), before and after, by the agent that made the change;
the load was 1.3 to 1.5 for electrostriction (best of 7×200, interleaved) and not recorded
for the others, which ran while other builds waited.

| Port | What | Before | After | Ratio | Kept? |
|---|---|---|---|---|---|
| `electromagnetism_electrostriction` (38 inputs; 42 bonds, 19 tethers, 171 pairs) | a Newton step | 742 to 748 µs (its own `Assembly`; 598 to 600 µs of it the derivatives) | 783 to 790 µs (three `hessian_of_sum` calls; 665 to 670 µs) | 1.06 (derivatives 1.11) | migrated |
| `estimation_multiview` (12 directions at second order through a 4×4 solve per landmark) | the coupled-Newton test | 4.08, 4.48, 4.26 ms (nested jets on a 256 MiB thread) | 4.37, 3.39, 4.04 ms (twelve `tape::hvp`; passes on 128 KiB) | 1 | migrated |
| `estimation_odometry` (108 inputs) | a Gauss-Newton step, the planar lap | 173 to 178 µs (loops by hand, the Jacobian without the logarithm's derivative) | 223 µs (`jacobian_of_terms`, exact; 214 µs with numga's Jacobian in the same sparse maps) | 1.26 | migrated; numga's Jacobian is a test |
| | the spatial lap | 54 to 58 µs | 74 µs (60 µs) | 1.3 | |
| | the linearization alone | 5.5 µs and 2.7 µs | 13.5 µs and 15.2 µs | 2.5 and 5.6 | |
| `mechanics_elastica` (30 segments, 31 joints) | a step of the cord | 3.4 µs (forques written out) | 49.8 µs (`gradient_of_sum` of an energy per joint) | 15× slower | migrated: the written-out forques are not the energy's derivative |
| `mechanics_shells` (disc: 367 vertices, 1 056 edges, 1 014 hinges) | the forces | 0.21 ms (by hand) | 0.93 ms (two `gradient_of_sum` calls) | 4.4× slower | by hand kept; the gradient is their test |
| (strip: 127, 324, 270) | | 0.056 ms | 0.25 ms | 4.4× slower | |

* **Elastica's forces by hand differed from the energy's gradient in the fourth order**
  (`ad⁴/720`; the third-order term vanishes), not in the second as Phase 15 wrote: 1.8e-3 of
  the load at a joint turned about a radian, 16 times less at half the turn, 1.3e-3 of the
  largest forque on the pulled cord, whose points move by up to 6.8e-6. numga writes the
  same series, so the checks against numga's numbers run the cord under the written-out
  forques (kept as a test, equal to numga's to 2e-14) and bound the scene against that run.
  The scene's 2 800 steps take 0.14 s where they took 0.01 s.
* **The shells run 4 000 force calls**: 0.5 s by hand, 2.4 s by the gradient. The gradient
  replaced the central differences of the forces' test (they agree to 1e-12).
* **Odometry's cost is the matrix-free information product**, four `SparseMap::of` calls
  where the port had loops (175 to 214 µs), more than the exact Jacobian (214 to 223 µs).

### Derivatives through a direct solve (WP7, ADR-079)

A direct solve on the tape is one call with its implicit rule (ADR-079), and
`field::hessian_at_equilibrium` takes the Hessian of an energy at a solved equilibrium from
the solve's factorization. Measured on `electromagnetism_electrostriction` (19 dipoles, 38
inputs; the response couples every pair, so its factorization is a dense 38 × 38 LU), at the
strongest field's equilibrium, in the port's test binary
(`time_the_derivatives_through_the_solve`, `--ignored`; release, no `-C target-cpu`; Ryzen 7
5800X, rustc 1.99.0, built under the 12 GB cap with four jobs). Old and new run in one
binary, interleaved: seven batches of each in turn (200 calls a batch, 3 for the tape's
Hessians), the best batch kept, and that three times over; the "old" gradient and the "old"
tape Hessian are the same code with the rules switched off (`tape::set_rules(false)`), the
"old" Hessian is the port's rule written out by hand, kept in its tests. The timing waits
for a 1-minute load under 1.5 before it starts and prints it: 1.15 at the start of this run
and 1.20 to 1.22 at the end of each repeat. An earlier run of the first six columns, started
at a load of 1.39 (1.33 to 1.36 during), is the second line of each row.

| What | Old (three repeats) | New (three repeats) | Old over new |
|---|---|---|---|
| the gradient of the energy through the solve, `field::gradient` | 357.4, 357.5, 356.8 µs (the elimination recorded) | 220.2, 224.7, 220.2 µs (the rule) | 1.62, 1.59, 1.62 |
| | 351.7, 349.1, 348.4 µs | 216.4, 215.8, 218.7 µs | 1.63, 1.62, 1.59 |
| the Hessian at the equilibrium | 744.5, 676.9, 675.9 µs (the port's rule by hand) | 694.7, 635.0, 632.5 µs (`field::hessian_at_equilibrium`) | 1.07, 1.07, 1.07 (new over old: 0.93, 0.94, 0.94) |
| | 684.1, 673.4, 681.7 µs | 632.6, 641.7, 634.2 µs | 1.08, 1.05, 1.07 (0.92, 0.95, 0.93) |
| the Hessian through the solve by the tape's columns, `field::hessian` | 20.53, 20.64, 20.62 ms (the elimination recorded) | 10.86, 10.93, 10.94 ms (the rule) | 1.89, 1.89, 1.88 |
| | 20.69, 20.77, 20.78 ms | 10.73, 10.80, 10.85 ms | 1.93, 1.92, 1.92 |
| one recording of the energy | 54 252 entries, 2.17 MB | 14 965 entries, 0.63 MB | 3.6 |

Beside them, in the same run: the energy's value in `f64` 82.1, 81.6, 82.3 µs, of which the
dipoles' solve (the factorization and one substitution) 80.5, 80.2, 80.0 µs; the Hessian of
the energy with the dipoles held, by the tape's columns, 5.76, 5.76, 5.75 ms; a Newton step
771 µs, of which its derivatives 645 µs (best of 7 × 200, load 1.15).

* **H5, the gradient: refuted.** 1.6 times faster (1.59 to 1.63), not 3. The entries fall to
  28 %, but the function's own value is 82 µs and nearly all of it is the factorization,
  which the rule runs once, on tape values without history, at the cost it has in `f64`:
  the gradient is now 2.7 values (4.4 with the elimination recorded), and a third of the
  recorded time would be 1.45 values. What is left of the 220 µs is the 15 000 entries of
  the response's cells and of the elastic energy (some 100 µs at the tape's 6.5 ns an
  entry) and the rule's own work (the factors copied to the tape, the transposed solve, the
  pass over 1 444 entries): some 40 µs.
* **H5, the Hessian: confirmed.** `hessian_at_equilibrium` takes 0.93 of the time of the
  port's rule by hand (0.92 to 0.95): both evaluate the response on jets once per site and
  solve 38 columns by the one factorization, and the library's pairs the upper triangle
  only. It is 17 times faster than the tape's Hessian by the rule, which factors once per
  column, and 32 times faster than the tape's with the elimination recorded. The port takes
  it; the rule by hand is its test.
* **Why the explicit part is an argument.** The energy with the dipoles held, differentiated
  twice by the tape's columns, takes 5.8 ms: nine times the whole of
  `hessian_at_equilibrium` with the explicit part from three `hessian_of_sum` calls.
* **The sparse LU is the cost that is left**, here as in the larger ports: 80 µs for a dense
  system of 38 unknowns.
