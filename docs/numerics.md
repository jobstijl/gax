# Numerics

[laws.md](laws.md) proves that every tier computes the same *polynomial*. This page is about
what happens in floating point, where the tiers may differ: what gax guarantees, how it is
measured, and what it does not fix. Each claim links to the test that checks it.

## The guarantee per tier

The tiers are not bit-identical, and this is not a goal. They differ in expression shape
(common subexpressions, kernel extraction, balanced trees), in reduction modulo an ideal, and in
where `mul_add` is used. Instead, each of them has a computed error bound.

| tier | what it is | guarantee |
|---|---|---|
| 1 | the products as the tables give them (ADR-006) | each output is a sum of products; forward error `≤ γₙ Σ|terms|` (standard running-error analysis) |
| 1, in matrices | a geometric product as a product of matrices, where an algebra declares `matrix products;` (ADR-062) | the same polynomial as tier 1 (proved when it is generated); each coefficient within `K u ‖a‖₁ ‖b‖₁` of it, a bound on the whole product and not per coefficient (see "Products in matrices") |
| 1, by a scheme | the product of two quaternions or dual quaternions in fewer multiplications, where an algebra declares `schemes;`, for the coefficient types whose multiplication is dear; never for `f32`, `f64` or their lanes (ADR-065) | the same polynomial as tier 1 (proved when it is generated); error within the bound of its own straight-line program, 12 to 14 times the table's, on the whole product and not per coefficient (see "Products by a scheme") |
| 2 | fused sandwiches, their matrices, prepared maps (ADR-011) | the same polynomial as tier 1 (proved); error within the bound of its own straight-line program |
| 2, `Unit` | kernels reduced modulo `u ~u = 1`, made homogeneous again | equal to the plain sandwich for a unit `u`; for a drifted `u`, equal up to a uniform scale (see "Drift") |
| 3 | user kernels traced in `build.rs` (ADR-010) | as tier 2, for the program the tracer emitted |
| a derivative, forward | jets (`gax::jet`, ADR-039, ADR-043; the assembled sums of ADR-067 are jets term by term) | the value has the bits of the plain function; each derivative is the program of the product rule on the same kernels, and exact over `Fp` |
| a derivative, in reverse | the tape (`gax::tape`, ADR-068) | the value has the jets' bits; each derivative is within `4 (d + 2) ε A` of the forward one, `A` the sum over all chains of operations of the products of their derivatives' sizes and `d` the longest chain; through a direct solve of `n` unknowns (one call, ADR-079) within `64 n ε κ` of the largest derivative; exact over `Fp` (see "Reverse mode") |

**The bound.** Every emitted kernel is a straight-line program whose DAG the generator has.
`Program::error_bound(mag, u)` propagates a first-order bound through it:

* a sum adds its operands' bounds plus `u` times the magnitude of the result;
* a product adds each operand's bound times the other's magnitude, plus `u` times the result;
* a `mul_add` rounds once;
* a non-dyadic constant such as `1/3` adds its own rounding.

The magnitudes are those of the inputs, so the bound holds wherever the polynomial cancels.

**The test** (`gax-gen/tests/error_bounds.rs`) evaluates, in `f32`, the tier-1 program and the
fused tier-2 program of every plain sandwich kernel of PGA2D, PGA3D, VGA3D, STA and CGA3D on
random inputs. It requires their difference to be within the sum of the two bounds, not within
an ad hoc tolerance. The largest difference observed is 0.49 of the bound. A second test checks
the bound on a known cancellation, `x² − y²` at `x ≈ y`.

**The bound as a tiebreak.** When the simplifier chooses between equivalent programs
(`cse::compile_best`), it takes the cheapest by weighted operation count, unless a candidate
within one operation of it has less than half its error score. No standard kernel changed cost
because of this rule. Square-sum completion is the interesting case:

* `1 − 2(c² + d²)` is more accurate than `a² + b² − c² − d²` near the identity;
* but it is not homogeneous in the versor, which matters once the versor drifts (next section).

gax now prefers homogeneity for `Unit` kernels (ADR-020).

**Products in matrices** (`matrix products;`, ADR-062; no standard algebra declares it). The
product is `φ⁻¹(φ(a) φ(b))`: both factors changed to `blocks` matrices of `N × N` entries of
`d` real numbers (1, 2 or 4: real, complex, quaternion), multiplied, and changed back. The
changes of basis are sums and powers of two, each coefficient or entry a signed sum of
`2ᵏ = N · blocks` others in `k` levels; a null basis adds one level per null pair, `p` of
them, with a factor of two that the way back divides out again.

* **The bound.** Every coefficient of the result is within `K u ‖a‖₁ ‖b‖₁` of the exact one,
  with `K = (N + d − 1 + 3 (k + p)) 8ᵖ`, `u` the unit roundoff and `‖·‖₁` the sum of the
  magnitudes of a value's coefficients. `K` is 4 for a rotor of R(3,0) (one quaternion), 28
  for the even part of R(9,0) (16 × 16 real), and on CGA3D's null basis 88 for the even part
  and 112 for the whole algebra. The table's own bound for a coefficient with `n` terms is
  about `n u Σ|terms|` summed in a loop (the tables above 4096 terms) and
  `(1 + ⌈log₂ n⌉) u Σ|terms|` as a balanced tree: 256 and 9 for that even part of R(9,0).
* **What differs in kind: the zeros.** The table's bound is per coefficient, on the terms of
  that coefficient. The matrices' is on the whole product. A coefficient whose terms cancel
  exactly in the table (`a a` of a vector has no bivector part, bit for bit; a product of
  two values in a common subalgebra has nothing outside it) is rounding noise of up to
  `K u ‖a‖₁ ‖b‖₁` through the matrices, and a small coefficient beside large ones has the
  absolute error of the large ones.
* **Measured** (`tests/matrix_products.rs`, `the_bound`: 2000 random pairs per product, half
  of them with coefficients spread over a factor of 2²⁴, in `f32` against the product in
  `f64`): the worst error is 2.5 of the 4 allowed for the rotors of R(3,0), 2.4 of 5, 1.6 to
  2.2 of 6 to 8 and about 1 of 11 to 13 on the other orthonormal bases, and 1.6 to 3.0 of 88
  to 112 on CGA3D's null basis, where the bound's `8ᵖ` is far from reached. The same file has
  the two paths equal exactly on small integers and at random points of `ℤ/p`.
* **`Unit` and `check-units`.** A product of two `Unit`s keeps its certificate on either path,
  and drifts by its rounding: `K u` a product in place of the table's. A thousand unit rotors
  of R(3,0) multiplied up leave `|P ~P − 1|` at 3.3e-15 through the matrices and 1.6e-15
  through the table in `f64`, 3.8e-6 and 2.6e-6 in `f32`, far inside the `√ε` of
  `check-units` (1.5e-8 and 3.4e-4). The check's own `u ~u` is a product too where the versor
  is too large for a fused kernel (ADR-034), and then goes through the matrices: its noise is
  of the same size, `K u` against `√ε`.
* **Lanes and `Strict`.** The matrix product multiplies and adds in one fixed order and fuses
  nothing: the bits are the same on a scalar and in every lane, with and without
  `deterministic`, and `Strict<T>` has the bits of `T` (tested on every SIMD level).

**Products by a scheme** (`schemes;`, ADR-065, an experiment; no standard algebra declares
it). The product of two quaternions in 8 multiplications instead of 16, of two dual
quaternions in 24 instead of 48, and under `schemes always;` of two complex numbers in 3
instead of 4. Each product of a scheme is of sums of coefficients, and each result a signed
sum of those products (the quaternions' also halve one sum, exactly).

* **The bound** is `Program::error_bound` of the scheme's program, as for a fused kernel.
  For coefficients of magnitude at most one, in units of `u`: 25 against the table's 4 for
  the complex numbers, 162 against 12 for the quaternions, 372 against 32 for the dual
  quaternions.
* **What differs in kind,** as for the matrices: the table's bound is on the terms of one
  coefficient, a scheme's on the whole product. `(a₀ + a₁)(b₀ + b₁) − a₀ b₀ − a₁ b₁` is
  `a₀ b₁ + a₁ b₀` with the rounding of `a₀ b₀` and `a₁ b₁` in it: a small coefficient beside
  large ones has the absolute error of the large ones (the bivector part of a rotor near the
  identity), and a coefficient whose terms are all zero is rounding noise.
* **Measured** (`tests/schemes.rs`, `rounding_within_the_bounds`: 20 000 random products
  with coefficients in `[-1, 1)`, in `f32` against the product in `f64`): no coefficient of
  either path is outside its bound; the largest errors are 6.5 `u` against the table's 1.9
  for the complex numbers, 7.8 against 3.5 for the quaternions and 8.6 against 5.9 for the
  dual quaternions.
* **Who takes it.** Under `schemes;` only the coefficient types whose `Coef::MUL_COST` is 3
  or more: `Complex<f64>`, `Fp` and jets of jets among the library's, where it is faster
  (performance.md, "Fewer multiplications"). `f32`, `f64`, their SIMD lanes, `Strict` of
  them and `Dual<f64, N>` compile the table (its bits, tested for `f32` and `f64`). In `Fp` and in the
  tracer's symbols nothing rounds, and the two paths are equal.
* **Lanes and `Strict`.** A scheme is plain products and sums, nothing in it is fused: under
  `schemes always;` the bits are the same on a scalar and in every lane, and `Strict<T>` has
  the bits of `T` (tested).

**Reverse mode** (`gax::tape`, ADR-068). A tape value computes its number as a jet computes
its real part, operation for operation: the two are equal to the last bit, with `Strict`,
`deterministic` and the fused multiply-adds of the kernels as they are (tested:
`tests/tape.rs`, `within_the_bound_in_floats`, `strict_values_are_never_fused`). The
derivatives are the same polynomial of the same local derivatives and differ in the order of
summation only.

* **Why they differ.** A derivative of the output along an input is a sum, over every chain
  of operations from the input to the output, of the product of the chain's local
  derivatives. Forward mode multiplies each chain up from the input and adds the chains
  where they meet on the way; the tape multiplies them down from the output and adds them
  where they part. Each local derivative is computed once, with the same bits in both.
* **The bound.** Let `A` be that sum with every local derivative replaced by its absolute
  value, and `d` the number of operations on the longest chain. Each mode makes at most
  `d + 1` rounded operations along a chain (a product per entry, or one fused
  multiply-add, and the sum it joins), so each is within `(d + 2) ε A` of the exact sum to
  first order, and the two within `2 (d + 2) ε A` of each other; the test allows twice
  that for the second-order terms. `A` is not the gradient's size: where chains cancel
  (`x − x`), the gradient is small and `A` is not, as for any sum.
* **Tested** (`within_the_bound_in_floats`): on a misfit through `exp`, five sandwiches,
  distances (a square root each) and their sum, at 200 twists, `d` between 20 and 400:
  `|g_tape − g_jet| ≤ 4 (d + 2) ε A` for every coefficient, with `A` from a second sweep of
  the same tape on absolute values (`tape::gradient_with_bound`). What is seen is far
  inside: the worst is under `8 ε A`.
* **Through a rule's call** (ADR-079; the direct solves record one each) the bound above is
  not computed: the sweep on absolute values passes through a call with the call's signs,
  and the longest chain counts a call as one operation. A rule states its own bound; the
  solves' is next. (The tape has no other call: that of the generated adjoint kernels,
  ADR-070, was deleted with them in Phase 16.)
* **Through a direct solve** (ADR-079: a map's `solve`, `SparseMap::solve_direct`, a kept
  factorization's `solve`) the tape holds one call and not the elimination. The
  factorization runs on the same numbers in the same order with or without the rule, so the
  solution, and the value of the function, keep the jets' bits (tested). The derivative is
  no longer the elimination's chains: for the solution's adjoint `w` it is one more
  substitution through the transposed factors, `λ = A⁻ᵀ w`, and the products `−λᵢ xⱼ` on
  the map's entries. That is the solver's forward error on the transposed system, where the
  jets and the recorded elimination carry the derivative through the elimination's own
  operations with an error of the same kind. **The bound:** each derivative is within
  `64 n ε κ∞(A)` times the largest derivative of the jets' and of the recorded
  elimination's, `n` the unknowns of the solve ("Solvers" has the same constant for the
  solution). Tested (`tests/solve_rules.rs`): sparse maps of 12 to 80 unknowns and dense
  ones of 4, at conditions from 2 to `3·10⁷`; what is seen is under `2 ε κ` (1.5 through
  the sparse factorization, 0.4 through the dense one), and a smaller part of `ε κ` as the
  condition grows. The sweep on absolute values (`gradient_with_bound`) passes through a
  solve's call with the call's signs, as said above. A singular map is reported as
  in floats (`factor`, `try_solve_direct`, `try_solve`); a map's `solve`, which gives
  non-finite coefficients there, gives non-finite derivatives along the map's entries
  with them. `field::hessian_at_equilibrium` takes a solve by the kept factors for every
  coefficient of the field: its cells are within `10⁻¹²` of the largest cell of the Hessian
  through the solve, by jets of jets and by the tape, on well-conditioned responses (tested).
* **Exact where nothing rounds.** Over `Fp` the tape's derivative is the jets', for every
  product, sandwich, cast and unary operation of every standard algebra, and a solve's rule
  is the recorded elimination's derivative (laws.md, law T).
* **Special points.** The functions of `Real` have the jets' derivatives at zeros,
  infinities and NaN (every one tested at 18 arguments, the functions of two variables at
  every pair: the same numbers, and NaN where the jets have NaN). `select_lt` passes the
  chosen operand on and records nothing; `max` and `min` are selections, and `abs` takes
  the jets' side at zero. A function whose derivative is
  infinite (`√`, `ln`, `recip` at zero) is guarded on both sides: a jet keeps a tangent that
  is exactly zero at zero (ADR-039), the tape keeps an adjoint that is exactly zero at
  zero. The two guards see different zeros, and so the modes differ, in a NaN against a
  number and never in two numbers, in these cases (all tested):
  * `√(x²)` at 0 (no derivative): the jet's tangent of `x²` is zero and it gives 0; the
    tape's adjoint of the root is one and it gives NaN.
  * `b √c` at `b = c = 0` (zero for every `c`): the tape's adjoint of the root is `b = 0`
    and it gives 0; the jet multiplies the root's infinite tangent by `b` and gives NaN.
  * A quotient by zero, or one whose reciprocal or value overflows, and a product or
    `atan2` with an infinite operand: a jet multiplies an infinite local derivative by the
    zero tangent of the other variable and gives NaN, where the tape gives the derivative
    (`1 / 0` along its numerator: `∞`).
* **Second order.** `tape::hvp` records dual numbers, so its gradient is the tape's and its
  Hessian applied to the step is the forward derivative of that sweep: the same bound, with
  the chains of the gradient's program.

## Drift

`Unit * Unit` keeps the certificate without renormalizing, as nalgebra and glam do. So a long
chain of products drifts to `u ~u = (1 + δ)²`.

**The problem.** The `Unit` kernels had been simplified modulo `u ~u = 1`, and so were not
homogeneous in `u`. Drift then showed up as *distortion* rather than scale. Measured in PGA3D
(f64), by scaling a unit motor by `1 + δ` and moving four points:

| drift δ | `Unit` kernel before | `Unit` kernel now | plain kernel |
|---|---|---|---|
| 1e-3 | 2.6e-3 | < 1e-12 | < 1e-12 |

The numbers are the worst relative change of a pairwise distance. Before the fix the distortion
was proportional to δ; the test now asserts `< 10⁻¹²` for δ = `10⁻³`, `10⁻⁶` and `10⁻⁹`.

**The fix.** Every `Unit` kernel is homogeneous of degree 2 in `u` again. The generator
multiplies by `‖u‖²` where the reduction had substituted 1, and asserts both properties of the
result: it equals the sandwich modulo the unit condition, and it is homogeneous. Drift is now a
uniform scale:

* In projective algebras the scale cancels. Points, lines and planes keep their shapes and
  incidences (`tests/numerics_drift.rs`).
* In VGA it is one length factor for every vector, so angles are kept.

The kernel costs are in [performance.md](performance.md). `Unit<Motor> >> Point` went from 25 to
33 multiplications; the plain kernel has 38.

**Renormalization.**

* **`Unit::renormalize_fast()`** is one Newton step, `(3 − u ~u) u / 2`, with no square root.
  * The identity `r ~r = n (3 − n)² / 4`, with `n = u ~u`, is proved on symbolic coefficients,
    so an error `e` in `n` becomes `¾ e²`. It holds for Study numbers too (the pseudoscalar part
    of a PGA motor's norm), and for a 5D norm's 4-vector part.
  * The factor goes on the left. `n` need not commute with `u`: the pseudoscalar anticommutes
    with an odd element in 4D, and on the right (`u (3 − n) / 2`, as before 2026-10) a drifted
    PGA3D flector's error doubled instead of squaring.
  * `tests/numerics_renormalize.rs` checks it and measures quadratic convergence.
* **`Unit::mul_renormalized`** multiplies and renormalizes in one call. Over 100 000 products it
  keeps `u ~u − 1` below `10⁻¹³`.
* **`normalized()`** is the exact path, with a square root.
* **Policy:** renormalize after each integration step, or after every few products.
* **`check-units`.** This opt-in feature asserts, in every certified kernel that consumes a
  `Unit`, that `u ~u` is 1 within `√ε`, Study part included. Off, it costs nothing. CI runs the
  test suite with it, and it caught a hand-written "unit" motor with a nonzero Study part in an
  old test.

## Determinism (ADR-027)

By default, `mul_add` is a fused multiply-add where the build has FMA:

* scalar code when compiled with `target_feature = "fma"`;
* batch lanes on the detected level (AVX2, AVX-512, NEON).

So the default build and a `target-cpu=native` build differ in the last bits, and so do the
scalar and batch paths.

With the **`deterministic`** feature:

* `mul_add` is `a * b + c`, never fused, in scalar code, `wide` lanes and batch lanes;
* the elementary functions are pure Rust everywhere: `gax::math` (the batch polynomials) for
  `f32`, and the `libm` crate for `f64`;
* the summation trees are the generated ones in every path.

`tests/determinism.rs` runs exp, sandwich and log through the `Map` pipeline, `transform_each`
and `transform_slice`. The results must be bit-equal to the scalar path on every available
level (portable, SSE2, SSE4.2, AVX2 here), and CI runs it. The cost is the lost FMA: the fused
sandwich took 6.3 ns without FMA and 5.3 ns with it ([performance.md](performance.md)).

**Per value: `Strict<T>`** (ADR-040). A cargo feature is on for the whole build, so the feature
cannot make a simulation deterministic and leave the renderer fused. `gax::strict::Strict<f32>`
and `Strict<f64>` are coefficient types that compute as the feature does (no fused
multiply-add, `gax::math` and `libm` for the elementary functions), on scalars, `wide` lanes and
the batch lanes of every level, while plain `f32` and `f64` beside them keep FMA and the
platform's functions. `Strict::wrap` and `Strict::unwrap` convert values and maps at the
boundary. `tests/strict.rs` requires every level to give the scalar `Strict` bits without the
feature, and with the feature plain `f32` gives exactly the bits of `Strict<f32>`. Use `Strict`
for lockstep networking and replays, the feature when the whole program must be deterministic.

The lanes' `exp` is the scalar's: it was built from `sinh` and `cosh`, which differs from
`gax::math::exp` in the last bits, so with the feature a kernel calling `exp` directly (the 6D
to 9D closed forms do) gave other bits on SSE2 than on scalars. The determinism test now calls
`exp`, and fails with the old lanes.

## Transcendental functions

`exp`, `log`, `normalized` and `sqrt` go through Study numbers (ADR-019). The edge cases are
property tests in `tests/numerics_edges.rs`, sampled log-uniformly near each edge rather than
uniformly.

**Small angles and the series boundaries.** The rotation fast path (PGA) switches to a series
near `a = 0`. The tests check `log(exp B) = B` to 16 ε of `|B|` for half-angles from `10⁻¹²` to
1, with translations up to `10³`. They also check `exp(B) = exp(B/2)²` straddling each boundary,
which compares the two branches. This found three defects, now fixed:

* **`log`'s series was wrong at second order.** It used `(1 + s²/6)/c` for `θ/s`, where the
  correct series is `(1/c)(1 − t²/3 + …)` with `t = s/c`. Below the threshold (`s < 10⁻³`),
  `log(exp B)` was off by up to `3·10⁻⁷`.
* **The `I` parts cancel.** Those are the coupling of rotation and translation: in `exp`,
  `(S − C)/(2a²)`; in `log`, `(θ − cs/n)/(2s³)`; and `atanh(t)/t` in the general `log`. Their
  direct forms lose `ε/a²` near 0, so a series threshold of `10⁻⁴` left about `10⁻¹²` relative
  error. The series now run to about 10 terms and cover `a² < 1/4`, `t² < 1/25` and `|t²| < 1/100`
  respectively, and both branches are within a few ulps at the boundary.
* **Near a full turn, the series silently changed branch** (see below).

**The complex square root cancelled** (found porting the 5D functions to WGSL, 2026-09-29). The
general Study functions evaluate `f(a ± √q)` and take the `I` part from the difference, which
lives in the small imaginary part of `√(a + iw)` when `|w| ≪ |a|`. The complex square root (now
`Channel::sqrt` for `Complex`) computed that part as `√((|z| − a)/2)`, which cancels there: in
`f32` a CSTA twist's `exp` was off by 0.2% (and `f64` lost about five digits). It now computes the larger part `t = √((|z| + |a|)/2)` and the
other as `b/(2t)`, without cancellation, in Rust and in WGSL alike.

**Pure translations** (`B² = 0`, a degenerate Study number): `exp(B) = 1 + B` and
`log(1 + B) = B` exactly, for any size.

**The branch of `log`.**

* **The general rule.** The rotation part of `log R` has half-angle `θ ∈ [0, π]`, so
  `exp(log R) = R`.
  * A versor with a negative scalar part is a rotation by more than a half turn, and gets the
    long way round.
  * For the shortest motion, negate `R` first (`R` and `−R` are the same motion).
* **Exactly at `R = −T`** (a translation `T` times −1, including `R = −1`), no unique logarithm
  exists: any axis parallel to the translation works. `log` returns `log(−R)`, the same motion,
  and there `exp(log R) = −R`.
* **Near a full turn** (`θ = π − δ`) the axis is the direction of a part of size `sin δ`, and the
  pitch divides by it. So the error of `log R`, and of `exp(log R)`, grows like `ε/δ`. The test
  asserts exactly that bound.
* **At a half turn of the motion** (`θ = π/2`) nothing is special.
* **The general `log`** (STA, CGA3D) is stable up to, but not including, `θ = π`.
* **CSTA's `Even`** (the full 6D conformal group, whose bivectors split into three commuting
  parts), and the full even kind of every 6D to 9D algebra, has its `log` in closed form: the
  invariants `cosh² μⱼ` of the three or four planes are the roots of a cubic or quartic in scalar
  parts of `R`'s grade parts squared, and the log is an interpolant of one scalar function at
  those roots applied to bivectors built from `R`. The derivation, how coinciding roots are
  handled, the branch and the validation are in [log6d.md](log6d.md). Near and past a half turn
  (`⟨R⟩₀ ≤ 1/16`), where the closed form loses `ε/⟨R⟩₀` (or, for `⟨R⟩₀ < 0`, returns a log of
  `−R`), it first turns the planes near a half turn by a quarter turn, and applies the closed
  form to the result. What stays ill-conditioned is so largely in itself: two or three planes
  near a half turn together, where `R` fixes only their product (within `δ` of it, `exp(log R)`
  is within about `2·10⁻¹⁵/δ²` of `R`), a plane near a full turn, and a loxodromic pair of
  invariants on the branch cut of `√u` (log6d.md §11).

**`normalized`.**

* **Scale.** It is scale-invariant down to a norm of `10⁻¹⁵⁰` in f64, where `u ~u` underflows;
  at zero the result is not finite.
* **Large Study part.** The inverse square root of a Study number `s + pI` with `I² = 0` is
  exact in form (`s^(−1/2) − (p/2) s^(−3/2) I`). So normalizing `R (s + pI)` returns `R` with an
  error that grows only with `p/s`, the size of the input (tested up to `p/s = 10⁶`).

**The 6D to 9D exponential** of a full bivector is a closed form (log6d.md §12, ADR-035):
within `5·10⁻¹³` of a Taylor series in `f64`, and of the `f64` result within `10⁻⁴` in `f32`
(up to `10⁻³` for large boosts). Its `C = ∏ cosh μⱼ` is the exponential of a trace of
`ln cosh √λ`, since `∏(1 − tanh² μⱼ)^(−1/2)` cancels for large boosts and made `f32`
inaccurate there.

**Scaling and squaring** remains for other bivector kinds from 6D on and for `exp` in WGSL. It
was CSTA's `exp` before the closed form, in the product closure:

* It halves `B` `s` times, until `‖B/2^s‖₁ ≤ 1/16`. The count is chosen from the norm, per
  call.
* A Taylor series of degree 10 then gives `exp(B/2^s)` to below `10⁻²⁰`.
* A Newton step renormalizes it while it is near 1.
* `s` squarings follow.
* A second Newton step is applied where the result is small (`‖r‖₁ < 4`). Only there is it
  well-conditioned: for a large boost, `~r r − 1` cancels at the scale of `cosh²`.

The previous version used a fixed `B/256`, 8 terms and no renormalization.
`‖exp(B) exp(B)~ − 1‖∞`, relative to `‖exp B‖²` and worst of 8 directions per row:

| `B` | ‖B‖₁ | adaptive | fixed `1/256` |
|---|---|---|---|
| rotation | 0.001 | 1.1e-16 | 2.8e-14 |
| rotation | 1 | 3.5e-16 | 9.2e-14 |
| rotation | 64 | 2.2e-16 | 1.0e-10 |
| boost | 1 | 1.5e-16 | 5.3e-14 |
| boost | 64 | 2.6e-16 | 1.7e-16 |
| general | 1 | 2.2e-16 | 3.7e-14 |
| general | 4 | 7.7e-14 | 7.7e-14 |
| general | 64 | 1.6e-15 | 9.9e-16 |

On the Poincaré bivectors the result also agrees with the closed form of `Twist::exp`. For a
general bivector of moderate size, where neither Newton step applies at the end, the rounding
of the squarings remains, about `2^s ε`; the test asserts that bound.

## Solvers

The scalar LU pivots with branches (`Real::SCALAR`), and the lanes pivot with selects. Both use
the same rule (the first row with the strictly largest magnitude) and the same operation order.
So `det`, `inverse` and `solve` are **bit-identical per lane**, even on nearly singular maps
where the pivot choice is ill-determined (`gax-core/tests/solver_lanes.rs`, with condition
numbers up to `10¹⁴`, and exact ties). Their accuracy is a property of the one algorithm: the
forward error of `solve` is within `64 n ε κ∞(A)`.

The Jacobi methods (`eigh`, `svd`) iterate until every lane has converged, so a lane can get a
few extra, tiny rotations. So they are not bit-identical, but:

* eigenvalues and singular values agree within `16 n ε ‖A‖`;
* vectors agree within that divided by the gap to the nearest other value;
* order and signs are the same (they are not realigned in the test).

This holds on spectra with gaps down to `10⁻¹⁴`. Singular vectors of a singular value within
rounding of zero are arbitrary, and are not compared.

**Least squares** (`pinv`, `lstsq`, ADR-038) run the same one-sided Jacobi on a map's columns,
for any shape. Singular values at most `rcond · σ_max` count as zero (default: machine epsilon
times the larger dimension, as `numpy.linalg.lstsq`), so the answer is continuous in the map
except where a singular value crosses that cutoff: near it, a tiny change in the map can drop a
direction from the solution. The Penrose conditions hold within `10⁻¹²` times the condition of
the kept singular values; per lane, solutions agree with the scalar path within
`10³ (m + n) ε κ²`, on exactly rank-deficient maps and on ones with singular values down to
`10⁻⁶` (`solver_lanes`). A zero map gives zero, not `NaN`.

**The general inverse** (Shirokov, ADR-037) is the Faddeev–LeVerrier recursion, which is not
backward stable in general: its scalars `Cₖ` are sums of powers of the eigenvalues of left
multiplication, and lose digits when those spread widely (`10⁻⁶` to `10⁻⁴` at degree 32, 9D) or
repeat in Jordan blocks (every digit, for some values, with a null direction). The second is
avoided by running the recursion on the part of `x` free of null directions and adding the
nilpotent rest by a finite series; the first is repaired by Newton–Schulz steps. Random values
come back within `10⁻⁹` times the condition `‖x‖ ‖x⁻¹‖` in the standard algebras (law N) and
within `4·10⁻¹¹` in 7D to 9D. Kinds with a closed form keep it, and CGA3D and CSTA take the
inverse in matrices of the next paragraph instead. The repair has a limit: a
Newton–Schulz step converges only from a residual below one, and on values of growing
condition (`r (1 + a b) s` with `b² = 1` and `a → 1`, whose inverse is known) the recursion
passes that at a condition of `10³` to `10⁴` in `f64` and near 10 in `f32`: the error is then
of order one, and `try_inverse` returns `None` (performance.md, "The inverse in matrices").

**The inverse in matrices** (`matrix inverse;`, ADR-061; CGA3D and CSTA declare it) is LU
with partial pivoting on the kind's matrix representation, `N ≤ 16`. The change to matrices and back is exact but for
rounding in its sums: every matrix entry is a sum of `2ᵏ` coefficients with signs (and halves
on a null basis), `k ≤ 5`, so it adds at most `2ᵏ ε` relative to the largest coefficient. The
factorization is the solvers' above, with the same lane contract (each lane has the scalar's
bits, `solver_lanes`), and is backward stable in practice: the forward error is a small
multiple of `ε κ`, measured as `3 ε κ` to `5 ε κ` at the median up to a condition of `10¹⁴`
(`κ` the product of the largest coefficients of `x` and of `x⁻¹`). `try_inverse` therefore
accepts values up to a condition of about `10⁷` in `f64` and `10²` to `10³` in `f32`, where
the residual it tests reaches `√ε`, and rejects zero divisors, whose computed inverse leaves a
residual of order one. Quaternion entries keep the order of their
products; an entry's inverse scales by its largest part, so values of any scale invert
(`tests/matrix_inverse.rs`, at `10^±150`).

**Derivatives** (`gax::jet`, ADR-039) are exact to rounding for the computation as written:
`Dual<T, N>` differentiates every operation, so a series or a select differentiates as the
series or the selected branch, not as the function it approximates. Where a closed form switches
between a series and a direct formula, the derivative switches with it (both approximate the
same derivative to the method's accuracy). A derivative that is exactly zero stays zero through a
function singular at the value (`√x` at `0`), which plain forward mode turns into `NaN`.

## Quadrature on simplices

`gax::simplex` integrates with Grundmann–Möller rules (ADR-048). Their nodes and weights are
rational and exact on the prime field, but from degree 3 the weights alternate in sign, so in
floating point the rules cancel. The cancellation grows with `Σ |w|`, the sum of the absolute
weights. Measured in `f64`, on every barycentric monomial of a rule's degree over simplices of
dimension 1 to 4:

| degree | worst relative error | in ulps | `Σ |w|` on tetrahedra |
|---|---|---|---|
| 1 | 0 | 0 | 1.0 |
| 3 | 1.1·10⁻¹⁵ | 5 | 2.6 |
| 5 | 1.6·10⁻¹⁵ | 7 | 5.6 |
| 7 | 1.2·10⁻¹⁴ | 56 | 11.9 |
| 9 | 5.8·10⁻¹⁴ | 260 | 25.4 |
| 11 | 1.4·10⁻¹³ | 608 | 54.1 |
| 13 | 3.1·10⁻¹³ | 1409 | 116 |
| 15 | 9.7·10⁻¹³ | 4374 | 251 |

The rules stop at degree 15 (`Rule::MAX_DEGREE`), where the error is near `10⁻¹²`. The test
`rounding_stays_within_the_documented_bound` keeps them under these figures (with a factor of
about two of headroom). `Rule::VerticesAndCentroid` has positive weights and does not cancel; it
is exact to degree 2 (Simpson's rule, degree 3, on an edge).

## Documented, not fixed

**`f32` with large coordinates.** A point's error grows with its distance from the origin,
about 2 ulp of that distance after a rigid motion:

| distance from the origin | 1 | 10² | 10⁴ | 10⁶ |
|---|---|---|---|---|
| absolute error of `m >> p` (f32) | 2.7e-7 | 2.0e-5 | 1.9e-3 | 0.22 |

This is not specific to gax: the coordinates themselves carry that error. Use `f64`, or rebase
the origin near the objects of interest (a floating origin).

**Geometric ill-conditioning.** Some constructions are inherently ill-conditioned, and PGA
degrades gracefully rather than failing:

* **The join of two nearly coincident points** is a line whose direction part has the size of
  their separation. Its direction is accurate to about `ε/separation` (measured: exact at
  `10⁻⁸`, `10⁻⁶` at `10⁻¹¹`). At zero separation it is the zero line.
* **The meet of two nearly parallel planes** is a line, and its meet with a third plane is a
  point whose weight is the sine of the angle. `to_euclidean` divides by it, so the position is
  accurate to about `ε/angle` (measured: `10⁻⁸` at `10⁻⁸`). Exactly parallel planes meet in an
  ideal line, and its points have weight 0: they are directions, and `to_euclidean` is not
  finite.

Check the weight (or the norm of the Euclidean part) before dividing, when inputs can be
degenerate.
