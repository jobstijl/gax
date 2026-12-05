# Design

This document records the architecture of `gax` as a series of decisions. Each has a status:
*accepted*, *proposed* (planned, not yet backed by an implementation), or *superseded*. The nine
design hypotheses from the project brief are tracked in [§ Hypotheses](#hypotheses) with their
verdict and evidence. The prior art behind each decision is in [research.md](research.md).

> **Name.** `gax`: "geometric algebra, extensors". Licensed MIT OR Apache-2.0.

## Overview

```text
algebra description ──► gax-gen ──► exact tables ──► Rust source ──► gax (standard algebras, committed)
   (text / macro)        │                                         └─► algebra! (user algebras, proc macro)
                         └─► Sym (symbolic coefficient) ──► simplifier ──► fused kernels
                                                                           ├─ tier 2: sandwich, its matrix, norms, inverse, exp/log
                                                                           └─ tier 3: user kernels traced in build.rs
gax-core: Slots, Kind, Coef/Real, binding machinery, linear-algebra core (no_std)
```

## Crates

| crate | role | depends on |
|---|---|---|
| `gax-core` | slot lists, kinds, coefficient traits, binding and composition machinery, math core; `no_std` | none (`libm` without `std`, `wide` optional) |
| `gax-gen` | algebra → exact tables and typed layouts; symbolic polynomials (`Sym`); simplifier; Rust emission; the regenerate tool | `gax-core` |
| `gax-macros` | the `algebra!` proc macro: parses the declaration and calls `gax-gen` | `gax-gen` |
| `gax` | facade: pre-generated standard algebras behind features, re-exports, the tracing API (feature `trace`) | `gax-core`, `gax-macros`, (`gax-gen` with `trace`) |
| `gax-bench` | criterion benchmarks against glam, ultraviolet, nalgebra; `publish = false` | all |

---

## ADR-001: Workspace of core, generator, macro and facade crates
*Status: accepted.*

This follows the brief's suggested architecture. The generator is a plain library, so three consumers
share one implementation:

1. the proc macro;
2. build-time tracing, which runs in `build.rs`;
3. the regeneration tool that writes the committed standard algebras.

Users of the standard algebras compile no proc macro: the pre-generated algebras are ordinary source
files in `gax/src/algebras/`, behind cargo features. Each algebra is an index file
(`algebras/pga3d.rs`) that `include!`s its parts (`algebras/pga3d/kinds.rs`, `products_gp.rs`,
`sandwiches_motor.rs`, …), each at most 400 KB, cut at item boundaries (`gax_gen::split`): the
compiled module is the same as one file, and every part stays small enough for GitHub to
highlight. `gax-regen --check` also reports part files no longer generated.

## ADR-002: MSRV 1.89, edition 2024
*Status: accepted.*

* **Why 1.89:** each requirement below was checked by building with the release before it
  (amended 2026-10-12):

  | needs | what | where |
  |---|---|---|
  | 1.65 | GATs | `Kind::Arr`, `Slots::Arr`, `HasCat::Cat` |
  | 1.79 | associated type bounds | `Extensor<Coef: Real>` |
  | 1.85 | edition 2024 | every crate |
  | 1.87 | `cast_signed`, `cast_unsigned` | `gax-core` (`math.rs`) |
  | 1.88 | let chains | `gax-gen`, so the default feature `macros` and `trace` |
  | 1.89 | `wide` 1.7, `safe_arch` 1.2, `fearless_simd` 1.0 declare it | features `wide` and `batch` |

  Without `wide` and `batch`, the library builds on 1.88. Cargo's `rust-version` is per crate,
  not per feature, so every crate declares 1.89. That is also the only old release CI tests.
* **Enforcement:** CI builds and tests on 1.89 and on stable. The two test crates that need the
  `wesl` crate (`gax-wesl-tests`, `gax-highdim-tests`) declare 1.97.1, as `wesl` does; they are
  never published.

## ADR-003: Slot lists are tuples, with the right identity stated as a trait law
*Status: accepted. Evidence: [research/typelevel.md](research/typelevel.md) §2.5, §2.8.*

* **Spelling:** a multivector type is generic over its open slots, `Point<S>`:
  * `Point<()>` is a value;
  * `Point<(Point,)>` is a map;
  * `Scalar<(Twist, Twist)>` is a bilinear form.

  Slot lists are tuples because the brief allows no macros in user code, which rules out a
  `slots![..]` type macro.
* **Operators:** a binary operation between `A<S1>` and `B<S2>` returns `C<Cat<S1, S2>>`.
* **The open problem, `S ++ () = S` for generic `S`,** is solved by keeping concatenation in a GAT on a
  helper trait:

  ```rust
  pub trait HasCat { type Cat<R: Slots>: Slots; }
  pub trait Slots: HasCat<Cat<()> = Self> + Copy + 'static { ... }
  ```

  * The supertrait equality lets any generic `S: Slots` normalize `Cat<S, ()>` to `S`.
  * The compiler checks that every tuple impl satisfies it.
  * `Cat<(), S>` normalizes to `S` directly from the `()` impl.
  * So `fn f<S: Slots>(p: Point<S>) -> Point<S> { (LIGHT & p) ^ GROUND }` compiles with no other bound.
* **Non-empty tuples:** these define `Cat` through a `Prepend` GAT. The nested array type then needs a
  `prepend_arr` witness, which is the identity at run time.
* **Maximum length:** tuples have a maximum length of 12 (`slots::MAX_SLOTS`). A longer concatenation maps to a sentinel type
  whose witness fails in a `const` block, so it is a compile error only if it is actually used.
* **Associativity** (`Cat<Cat<A,B>,C>` against `Cat<A,Cat<B,C>>`) is not known for generic lists. It only
  matters when a generic signature brackets differently from the expression that produces it.
  `gax::slots::reassoc::<A, B, C, _>(m)` rebrackets a value, map or form (amended: it now exists).
  * It is the provided method `Slots::reassoc`: both lists hold the same slots in the same order, so
    it copies the coefficients through their row-major flat index. There is no per-tuple impl.
  * A doctest brackets a generic function differently from its expression. A compile-fail test
    shows the error without the witness, and the law suite checks that it is the identity on
    coefficients.

## ADR-004: One struct per kind; the bare type name is the slot marker
*Status: accepted.*

* **One struct per kind:** each typed subspace (kind) of an algebra is its own generic struct,
  `pub struct Point<S: Slots = (), T: Coef = f32> { pub c: [S::Arr<T>; 4] }`.
* **Canonical slot marker:** the canonical instantiation `Point` (that is, `Point<(), f32>`) implements
  `Kind`, so the element of a slot list is written exactly as the bare type name: `Point<(Point,), f64>`.
  Writing `Point<(), f64>` in a slot list is rejected with "not a `Kind`", which keeps one spelling per
  slot type.
* **Default coefficient `f32`:** this matches glam and the graphics use case.
* **Why not one generic `Mv<K, S, T>` struct with aliases:** error messages would print
  `Mv<PointKind, (Mv<PointKind, (), f32>,), f32>`. Readable types matter for a type-heavy API.
* **What it costs:** library-internal generic machinery goes from a kind to its struct family through a
  GAT, `Kind::Mv<S, T>`, and from a struct back to its kind through `Multivector::Kind`.
* **Arithmetic:** the standard operators are implemented per struct by the generator, since the orphan
  rule forbids a blanket impl.

## ADR-005: Output-first nested arrays through GATs
*Status: accepted (hypothesis 1, storage part).*

* **Layout:** coefficients are stored output-first. Each output coefficient is an array over the slots,
  `[S::Arr<T>; N]`, where
  * `(A, B)::Arr<T> = A::Arr<B::Arr<T>>`, and
  * each kind sets `Arr<X> = [X; n]` with a literal `n`.

  This needs no `generic_const_exprs`, and concrete types normalize fully: a `Scalar<(Twist, Twist)>`
  stores `[[[f32; 6]; 6]; 1]`.
* **Why output-first:** it makes a map's column for one output coefficient a single slot array. That is
  what the generic outer product in the generated kernels works on.

## ADR-006: Tier 1 is emitted straight-line code, generic over slots
*Status: accepted. Changes hypothesis 5 (tier 1).*

* **What the experiment showed:** LLVM fully unrolls a loop over a constant term table only up to about
  16 terms ([research.md §6](research.md#6-own-experiments-evidence-for-hypotheses-5-and-7)). Most GA
  products are larger, and a dense table multiplies structural zeros in.
* **What the generator does instead:** for each (operation, left kind, right kind) with a nonzero result,
  it emits one function. The function is written with generic slot-array helpers:
  `out[o] = mul(a[i], b[j]) + ... - ...`, where `mul` is the outer product over the two slot lists.
* **One function serves values, maps and forms:**
  * for values it compiles to exactly the scalar products, with no zeros and no loops;
  * for maps it compiles to vector loops over the slot arrays.
* **The accumulator** starts from the first term, never from `0.0`.
* **Code size:** generic functions are compiled only when used, so code size is paid only per use.
  Compile time is dominated by parsing and type-checking the generated impls. It is tracked in
  [performance.md](performance.md).

## ADR-007: Structural zeros live in code and types, never in runtime data
*Status: accepted. Confirms hypothesis 7.*

* **IEEE semantics:** under IEEE rules `x + 0.0` and `0.0 * x` are not folded, and `x + (-0.0)` is. So:
  * no generated kernel ever touches a coefficient that is structurally zero;
  * a kernel that does start from a zero accumulator starts from `-0.0`.
* **Where the zero pattern lives:** it is carried by kinds (the blade set of each type) and by the
  generated code of specialized kernels, such as the sparsity of a motor's point matrix.

## ADR-008: Algebras with any integer metric, via the Chevalley recursion
*Status: accepted. Evidence: `gax-gen/tests/oracle.rs`.*

* **Products:** blade products are computed in the wedge basis by the Chevalley recursion
  `(e_i ∧ A') X = e_i (A' X) − (e_i ⌋ A') X`. This holds for any symmetric integer bilinear form: diagonal,
  degenerate (PGA) or non-diagonal (the CGA null basis `eo·ei = −1`).
* **Every coefficient is an integer,** so all tables are exact.
* **The oracle** is an independent naive implementation: rational congruence diagonalization, then the
  bitmask rule, then an outermorphism back. It checks every blade pair of PGA2D, PGA3D, VGA3D, STA, STAP,
  CGA2D, CGA3D, CSTA and a mixed non-diagonal metric.
* **Naming:** basis vectors are named `e` plus one character (`e0`, `e1`, `eo`, `ei`), and a blade is
  written by listing its factors in any order. `e031` is `−e013`.
* **Layouts:** a kind is a layout, a list of oriented blades, which reproduces the bivector.net layouts
  (`e31`, `e021`, `e032`) exactly.

## ADR-009: Products and duality conventions
*Status: accepted.*

* **Operators:**
  * `*` geometric product;
  * `^` wedge;
  * `&` regressive (vee);
  * `|` symmetric ("fat dot") inner product;
  * `<<` and `>>` versor transport (see ADR-013).
* **Named methods:** `lc`, `rc`, `scalar`, `commutator`, `anticommutator`.
* **The regressive product** is `a ∨ b = J_L(J_R a ∧ J_R b)`, with `J_R` the right complement
  (`a ∧ J_R a = I`) and `J_L` its inverse (Lengyel's antiwedge).
  * It is metric free, so it works in PGA and in null bases.
  * It gives `e123 ∨ e032 = +e23`, like GAmphetamine and kingdon. ganja and bivector.net have the
    opposite sign for this pair.
  * Why this sign: the join and the meet agree on every line.
    * The join of the origin and a point on `+x` is `+e23`, the same bivector as the meet
      `e2 ∧ e3` of the planes `y = 0` and `z = 0`.
    * The rotation `exp(-θ/2 · p ∨ q)` is right handed about the direction from `p` to `q`.
    * Planes and volumes come out with the right-hand rule: `O ∨ X ∨ Y = +e3`, and
      `O ∨ X ∨ Y ∨ Z = +1`.
    * ganja's join, `UnDual(Dual b ∧ Dual a)`, swaps its operands. The line from the origin to
      `+x` then comes out as `-e23`, the opposite of the meet that makes the same axis. Both
      conventions agree on planes through three points and on `plane ∨ point`, because the two
      sign changes cancel there.
    * The successors of ganja by its own author (GAmphetamine) and kingdon (Roelfs) use the sign
      chosen here.
* **Duality:** `dual()` is `J_R` and `undual()` is `J_L`. Both are metric free.
* **The Hodge dual** `hodge()` is `~x I`, with the metric: numga's `dual`, and what Maxwell's
  equations and constitutive maps in STA need. It agrees with `dual` where every basis vector
  squares to `+1`, flips sign on blades with an odd number of negative squares (STA, R(4,1)), and
  vanishes on blades containing a null vector, where `dual` does not (so PGA keeps `dual`). It
  is generated for every kind whose image is not zero, values and maps alike (found porting
  numga's electromagnetism and cyclide examples, where the metric-free dual gave wrong results).
  * *Amended (2026-11-01, Phase 13): the Hodge dual without a pseudoscalar kind, its inverse,
    and numga's `dot`.* `hodge()` was `Gp` with a declared one-blade pseudoscalar kind, so an
    `algebra!` without one had none (the Penrose and G₂ ports declared one for it). It is now
    emitted per kind as the linear map on blades `b ↦ ~b I` (a signed permutation in a diagonal
    metric, sums in CGA's null basis), landing in the smallest declared kind holding the image,
    which for every standard kind is the kind the product gave (checked when it changed: the
    generated code changed in form only). The alternative, a clear error asking for the
    declaration, was declined: the map needs nothing the generator does not know, and `algebra!`
    always declares a `Multivector` to land in. `hodge_inverse()`, numga's `dual_inverse`, is
    `x ↦ ~(x I⁻¹)`, so `x.hodge().hodge_inverse() == x` both ways; per blade of grade `g` it is
    `(−1)^(g(n−g)) / (I ~I)` times the dual (`-x.hodge()` on STA's even grades and on the
    plane's vectors, where the ports wrote that by hand). It exists in the non-degenerate
    algebras; in a degenerate one the dual drops the null blades and cannot be inverted, and a
    hidden method's bound (`HodgeNeedsMetric`) says so and points to `dual`/`undual`. numga's
    `a.dot(b)`, the metric on every grade `⟨a ~b⟩₀`, is `a.metric(b)` (gax's `dot` is `|`, which
    numga calls `inner` and which is negative on Euclidean bivectors): a generated method over
    the scalar product and the reverse, with no tables of its own. Law S proves
    `a & b.hodge() == a.metric(b)` on blades of one grade in every algebra (degenerate and
    null bases included: the metric vanishes where the dual does), `a ^ b == (a & b) I` on
    complementary grades, and `hodge_inverse` on both sides.
* **Standard PGA layouts:** these are the bivector.net layouts:
  * PGA3D: `1,e0,e1,e2,e3,e01,e02,e03,e12,e31,e23,e021,e013,e032,e123,e0123`;
  * PGA2D: `1,e0,e1,e2,e01,e20,e12,e012`.

  Types are subsets of these, so a PGA3D point is `[e032, e013, e021, e123]`, as in the cheat sheet.
* **Plane before point:** as numga recommends, pairings are written plane first (`plane & point`), and
  the examples follow this.
* **Pseudoscalar orientation: numga's is gax's since its `93c2ae3`.** The PGA3D pseudoscalar
  is oriented as in bivector.net, `e0123`. numga oriented it as `x∧y∧z∧w = −e0123` until
  October 2026, and the regressive product and the complement flipped sign with that; since
  `93c2ae3` its basis is `w x y z` and `a & b` and `dual` agree with gax's in PGA3D as they
  always did in PGA2D. The fixture test (`tests/numga_fixtures.rs`, numga at `6e6dbaa4`) pins
  this without a sign table (Phase 16, ADR-073).
* **numga's `dot` and `antinorm`** (numga 2.0): `metric` stays `⟨a ~b⟩₀` for any orientations;
  numga's `dot` of intrinsic operands is the metric of their duals, and its `antinorm` is
  gax's `antinorm` (ADR-076).

## ADR-010: The symbolic coefficient `Sym` is a `Copy` handle to hash-consed polynomials
*Status: accepted, implemented (`gax-gen/src/sym.rs`).*

* **Why `Copy`:** tracing runs ordinary generic user code with `T = Sym`, so `Sym` must satisfy the same
  `Coef` bound as `f32`, including `Copy`.
* **What it is:** `Sym` is a `u32` handle into a thread-local arena of expanded polynomials with exact
  rational coefficients. The arena is hash-consed, so two handles are equal exactly when their polynomials
  are.
* **Non-polynomial operations** (`recip`, `sqrt`, `sin`, `cos`, ...) create *atoms*: fresh variables that
  carry their definition. Because atoms are hash-consed, a reciprocal of the same denominator is created
  once. That is reciprocal hoisting at the source.
* **Branches cannot be traced.** `select_lt` on `Sym` panics with a message that names the kernel, so a
  traced kernel must be branch free.
* **Bounded expansion (added during implementation).** Expanding a whole chain of products into flat
  polynomials destroys its factored structure. The first version made the fused kernel for "move,
  join, meet" cost 163 mul against 49 for the generic code. A sum or product whose expanded result
  exceeds a term *limit* therefore becomes an opaque node variable defined by its operation, so the
  trace keeps its DAG structure.
  * The tracer runs the closure under the limits `0, 1, 8, 32, 128, ∞`, compiles each result, and keeps
    the cheapest verified program.
  * Limit 0 is the computation as written, with constants folded and common subexpressions shared, so
    a fused kernel is never worse than the generic code.
* **Runtime model.** A second trace with every operation a node and every constant opaque gives the
  cost of the generic code *as it runs*: IEEE forbids folding `0 * x`. This is the baseline the tracer
  reports against.

## ADR-011: The simplifier: ideal reduction plus a verified CSE portfolio
*Status: accepted, implemented (`gax-gen/src/cse.rs`, `groebner.rs`).*

1. **Type conditions.** A kind can carry conditions: `unit` means `x ~x = 1`, and fixed coefficients such
   as `e123 = 1` can also be declared. The tracer turns the conditions of each input into polynomial
   identities, and every output coefficient is reduced to a normal form modulo their ideal: a reduced
   Gröbner basis, which is tiny for these cases. Square-sum completion is the cost-driven choice between
   equivalent representatives (`a² + b² − c² − d²` against `1 − 2(c² + d²)`).
2. **CSE.** Several strategies run and the cheapest result wins under the cost model
   `mul = add = 1, div = 4`:
   * factoring by the linear "passenger" variables (the matrix-then-apply shape);
   * shared residual sums;
   * Horner isolation;
   * greedy frequent-pair extraction.

   Every rewrite is exact by construction, and the emitted DAG is re-expanded and compared with the input
   polynomials in tests.
3. **Regression targets** are GAmphetamine's measured op counts
   ([research/codegen.md §1.10](research/codegen.md)).
4. **What was built:**
   * **Kernel extraction.** A Brayton–McMullen style pass looks for sums shared across outputs under
     different co-kernels, up to a rational factor, trying every subset of each residual. It brought
     the unit motor–point sandwich from 39 mul / 30 add to 25 / 18. GAmphetamine's 21 / 18 is for a point
     with the fixed coefficient `e123 = 1`; in `gax`, fixed coefficients come from constants in traced
     code.
   * **Three reduction strategies** compete in the portfolio: none, greedy term reduction (square-sum
     completion), and the normal form modulo a Gröbner basis (Buchberger, grevlex).
   * **Exact verification.** Every winning program is expanded back to polynomials. Its difference from
     the traced polynomials must have Gröbner normal form zero, modulo the type conditions and the atom
     identities `r·x = 1` and `s² = x`.

## ADR-012: The value/map tier dispatch is a method on `Slots`
*Status: accepted. Changes the mechanism of hypothesis 5.*

* **What didn't work:** stable Rust has no specialization, and impls that are disjoint only by an
  associated type value are rejected.
* **What the library does instead:** the case analysis is a method on `Slots` with one impl for `()` and
  one per non-empty tuple:
  * `as_value(&S::Arr<X>) -> Option<X>`;
  * `from_value(X) -> Option<S::Arr<X>>`.
* **How a kernel uses it:** it tries the value path first. For `()` the `Some` branch is taken, and for a
  tuple the `None` branch; both fold away at compile time.
* **Scope:** this chooses between the direct sandwich (values) and matrix-then-apply (maps) with no bound
  beyond `S: Slots`.

## ADR-013: Versor transport: `v >> x` pushes forward, `v << x` pulls back
*Status: accepted, implemented.*

* **The operators:** `v >> x` is `v x ~v`, following numga, and `v << x` is `~v x v`.
* **Value versor:** when `v` is a value, `>>` dispatches (ADR-012) as follows:
  * a value `x` uses the tier-2 fused sandwich;
  * a map `x` uses the tier-2 matrix of `v`'s action and composes it into the output of `x`.
* **Open versor:** when `v` has open slots, `>>` falls back to tier-1 products.
* **The matrix itself** is spelled `v >> X::slot()` (there is no separate `to_matrix` method, so there is one
  spelling for one thing). It is generated directly with its structural zeros known. Applying a runtime `Point<(Point,)>` is dense; the crossover against the direct sandwich
  is measured (hypothesis 6).

## ADR-014: Binding and composition API
*Status: accepted, implemented.*

* **`m.of(x)`:** binds the first slot. `x` can be a value, which fills the slot, or a map, which composes
  it: the slot is replaced by `x`'s own slots, spliced in place.
* **`m.at::<I>()`:** moves slot `I` to the front. `m.at::<1>().of(x)` binds slot 1.
* **`.swap()`:** exchanges the two slots of a form.
* **`m.trace_at::<I>()`:** contracts the output against input slot `I`, which must be the output's own kind.
  For a map from a kind to itself, `trace()` is the matrix trace.
  This is a blade-matching contraction with no metric (numga's `trace(slot)`). A contraction between two
  *inputs* needs a pairing and is written with `&` or `|`. That is why the brief's
  `.trace::<I, J>()` is not provided.
  * *Amended (2026-11-01, Phase 13): traces of two inputs, through a named pairing.* numga
    `35797de` traces two inputs (`trace(i, j)`), and its piezoelectric enthalpy and freeform
    stretch need it: an elastic form `Scalar <- (Point, Plane, Point, Plane)` takes a whole
    deformation map into each displacement–gradient pair, and the ports summed over a basis and
    its dual by hand. The objection stands in part: the pairing must be named. So two methods,
    one per pairing, as for the transposes (ADR-053), each on the first two slots (others are
    brought there with `at`; a pair of const indices would need `I + 1` in a const generic):
    * `m.trace_inputs()` (`gx::TraceInputs`, numga's `trace(1, 2)`): slots `(A, C(A))` of
      complementary kinds, opposite orientations, summed as `Σₖ m(eₖ, eᵏ)` with
      `⟨eₗ ∨ eᵏ⟩₀ = δₗₖ`, the first slot on the left as numga pairs them; read from the
      generated `Complement::PAIRS` of the second kind, a signed sum, no metric, so it exists in
      PGA.
    * `m.contract()` (`gx::Contract`, numga's `contract`): two slots of one kind, summed against
      the reciprocal frame of the metric `⟨a ~b⟩₀` (numga's choice, positive on Euclidean
      bivectors; the scalar product's `Reciprocal::FRAME` times each blade's reverse sign), so
      it needs the metric non-degenerate on the kind.
    The output kind and the other slots are kept. Laws F prove both against a map's trace,
    `(C(K)::slot() & f).trace_inputs() == f.trace()` and `K::slot().metric(f).contract() ==
    f.trace()`, exactly in every algebra; the piezoelectric and freeform ports use them.
* **Adjoints: amended by ADR-053.** `m.adjugate()` (through `&`) and `m.adjoint()` (through the
  scalar product) are methods now; the pairing solve below still works and agrees with them.
  The original decision, for the record: no `m.adjoint()` method; an adjoint is written as numga writes it, as a pairing solve.
  For example, `(Plane::slot() & Point::slot()).solve(Plane::slot() & t)` is the map on planes induced by
  a point map `t`, and it satisfies `induced(l) & p == l & t(p)`. It exists even when `t` is singular.
  * `Pairing::solve` accepts a right-hand side with leading slots, which become slots of the solution.
  * We dropped the dedicated method because the pairing has to be named anyway (`&` or `|`), and the
    solve says which one.
  * **Laws (amended).** For pairings whose matrix `P` is a constant signed permutation (the join of
    planes and points in PGA3D, the inner product of vectors in a non-degenerate metric), the
    adjoint has the closed form `P tᵀ Pᵀ`. The law suite proves exactly that it satisfies the
    defining identity, reverses composition, fixes the identity, and returns `t` when applied twice
    with the flipped pairing. It also checks that `Pairing::solve` agrees in f64. The inner
    product `|` is degenerate in PGA (`e0 · e0 = 0`), so the join `&` is the pairing there.
* **Maps (`K<(A,), T>`):** `inverse`, `det`, `solve` (right-hand sides keep their slots), `svd` (typed
  singular vectors) and `trace`.
* **Forms (`Scalar<(A, A)>`):** `eigh(metric)`, which returns the modes as values of the slot kind
  (`Scalar::identity()` is the coefficient metric, for orthonormal layouts).
* **Outermorphisms:** `t.outermorphism::<B>()` extends a map on vectors by `∧`, or a map on antivectors
  (PGA points) by `∨`, to every homogeneous kind `B`. The generator derives the extended matrices
  symbolically, as minors; on the top grade the result is the determinant. This is numga's extension
  operator, after Fernández, Moya & Rodrigues. It is derived up to a size (ADR-034); above it, the
  map is built from its images.
  * *Amended (2026-11-01, Phase 13): correlations.* A correlation, a map from vectors to
    antivectors or back (a polarity `Plane <- Point`, PGA2D's stiffness and inertia from twists
    to forques, fresnel's potentials to currents in STA), extends too: numga's rule, each side
    multiplying by its own exterior product, so `C(p & q) = C(p) ^ C(q)` and `V(a ^ b) = V(a) &
    V(b)`. `c.outermorphism::<B>()` names the kind of the inputs' products, as for a map on one
    kind; the images' kind is the declared kind holding every product of as many of the output
    base's factors (a part where the output base is one: `Plane <- Direction` takes `Line` to
    `Moment`). The orientations follow ADR-051 per side. They are derived as before, the
    columns' factors multiplied by the output's product, for every pair of bases of the two
    grades, in algebras of up to five dimensions: CSTA's would add 19 k lines (15 %) and an
    `algebra!` of up to nine dimensions more, for no known use; above, `from_images`. The laws
    (laws.md E) prove the functor law against the input's own extension and the two-factor
    products. Maps between two bases of one grade (a part to its kind) are not extended: none
    is asked for.
  * *Amended (2026-11-01): the eigenproblem of a correlation.* A correlation has no spectrum of
    its own (ADR-051): an endomorphism's `eigh` read its coefficients as a symmetric matrix,
    which for a correlation depends on the layouts. `c.eigh_in(metric)` (`gx::Correlation`)
    solves `c(x) = λ metric(x)` for a definite correlation `metric` of the same kinds, on the
    forms `⟨c(x) ∨ y⟩₀` and `⟨metric(x) ∨ y⟩₀` through the generated `Complement::PAIRS` (the
    pairing the sparse solves use, ADR-056). The ratio does not depend on the pairing's order or
    sign, so the result is numga's `(Twist & k).eigh(Twist & m)`; a metric negative in this
    pairing (in even dimensions the order flips the sign) is taken as its negative. Named
    `eigh_in` because a map's `eigh()` (no metric) is taken. numga's dense ports build the
    forms, which still works; `tests/correlations.rs` checks the two against each other.
* **Values:** `inverse`, `normalized` (returns `Unit<K>`), `norm`, `exp`, `Unit<K>::log` and `sqrt`.
  Each is emitted only where the kind has the structure its closed form needs (ADR-019).

## ADR-015: Equal slots are grouped by kind by default
*Status: accepted, implemented; explicit labels not implemented. Changes hypothesis 3.*

* **Why not labels per call:** Rust cannot create a fresh type for each call of `Motor::slot()`.
  Type-level labels would need either a closed family of label types or type equality, which stable Rust
  lacks for arbitrary types.
* **What the generator provides instead:** algebras are closed families, so the generator emits
  type-level kind equality (`KindEq`) for each pair of kinds.
* **`m.fill(x)`:** binds *every* slot of `x`'s kind. It is the natural equality group, as in
  `Point<(Motor, Point, Motor)>.fill(motor)`.
* **Explicit labels, not implemented.** The plan was `Motor::labelled::<L1>()` from a small provided
  family `L1..L8`, for when two slots of the same kind must stay independent. Every use case so far is
  served by kinds plus `at::<I>()`, which binds one slot of a kind while leaving the others open. The
  machinery (`KindEq`, `FillList`) extends to a label family unchanged if one is needed.
* **Where the performance comes from instead:** symmetrizing tables over equal slots is left to tier 2
  and tier 3. There the symbolic tracer sees the repeated variables directly, which subsumes it.

## ADR-016: Build-time tracing through a shared module
*Status: accepted, implemented (`examples/traced`).*

* **Where the user writes kernels:** in an ordinary module, `src/kernels.rs`. It holds generic functions
  over `T: Coef` and `S: Slots`.
* **The build script:**
  * includes that same file with `#[path = "src/kernels.rs"] mod kernels;`;
  * instantiates the functions with `T = gax::trace::Sym`;
  * simplifies them;
  * writes `fused.rs` to `OUT_DIR`.
* **The crate** uses `include!(concat!(env!("OUT_DIR"), "/fused.rs"))`.
* **Why this shape:** no user macro is needed, and the traced function is the very function the crate
  compiles, so they cannot drift apart.
* **Type conditions.** A `Unit<K>` argument contributes `x ~x = 1`. The tracer computes it by running the
  library's own generated products on symbolic coefficients, so it needs no algebra metadata.
* **Measured.** In the example, "move a point by a motor, cast its shadow on the floor `z = 0`":
  * fused: 31 mul / 21 add;
  * the generic code at run time: 46 / 32.

  Without build-time constants the fused kernels match the generic code, which is the guarantee the
  limit-0 trace gives.
* **Arithmetic is not wall time.** For the rigid-body step with constants traced, the fused kernel
  does 98 mul and 1 div against the generic code's 113 and 5. On eight bodies in `f32x8` lanes it is
  26% faster. On one body in f32 it is 35% *slower*, because LLVM's SLP vectorizer handles the regular
  generic code better. Hypothesis 4 holds for batched and scalar execution, not for single values on
  SIMD targets. performance.md has the details.

## ADR-017: Own small-matrix math core, generic over `Real`
*Status: accepted, implemented (`gax-core/src/linalg.rs`, `extensor.rs`).*

* **Solvers:** unrolled Cholesky/LDLᵀ, partial-pivot LU, cyclic Jacobi eigen and one-sided Jacobi SVD.
  They are written over `[[T; N]; N]` with const `N`; sizes are small and known per algebra.
* **Branch free:** all use `Real::select_lt` instead of branches, so they batch over SIMD lanes. Jacobi
  runs a fixed number of sweeps.
* **No glue needed.** The solvers are generic over `SquareArr`, which is implemented for `[[T; N]; N]`.
  The extensor methods require `Coeffs<Self>: SquareArr<T>`, so a non-square map simply has no
  `inverse()`: a compile-time shape check, with no per-kind glue and no `generic_const_exprs`.
* **Closed forms by type:**
  * a unit versor (`Unit<K>`) inverts by its reverse (implemented);
  * a versor's matrix inverts by the matrix of the reverse, `m << X` (implemented; the inverse test
    checks that it equals the LU inverse);
  * a compact principal-inertia representation (not yet implemented).
* **Generalized symmetric eigenproblems** go through a Cholesky reduction.
* **exp/log:** closed forms for PGA2D/3D (De Keninck & Roelfs 2022), and the invariant decomposition
  elsewhere.

* **Scalars may branch (added later).** `Real::SCALAR` is `true` for `f32` and `f64`, and the LU
  then pivots with ordinary row swaps instead of lane-wise selects. That and shared pivot
  reciprocals make the 6x6 inverse 1.7x faster than nalgebra's (it was 1.4x slower).

## ADR-018: Batching through SIMD coefficient types
*Status: accepted, implemented. See [performance.md](performance.md).*

* **Lanes are coefficients:** `wide::f32x8` and `f64x4` implement `Coef` and `Real` (feature `wide`), so
  `Point<(), f32x8>` is eight points in SoA form. Every kernel, including solvers, runs unchanged.
* **Slices:** helpers convert between `&[Point<(), f32>]` and lane chunks.
* **Runtime dispatch** of the same kernels, independent of `wide`, is ADR-023.

## ADR-019: Exponentials, logarithms, inverses and normalization through Study numbers
*Status: accepted, implemented (`gax-core/src/study.rs`, `gax-gen/src/emit_values.rs`).*

* **The common structure.** In an algebra of dimension at most 4, `x ~x` of a versor and `B²` of a
  bivector are Study numbers `a + bI`, with `I²` in `{0, +1, −1}`. Every analytic function extends to
  them through two channels:
  * real `a ± b` when `I² = 1`;
  * complex `a + ib` when `I² = −1`;
  * dual `f(a) + b f'(a) I` when `I² = 0`.
* **Written once.** `exp` (`C = cosh√x`, `S = sinh√x/√x`), `log` (`2 atanh(t)/(t(1+c))` with
  `t = √u/(1+c)`, stable near the identity), `rsqrt` and the inverse are written once over complex and
  dual-complex numbers. They cover PGA (dual), STA boosts and rotations (complex) and Euclidean rotors
  alike.
* **Generation checks the structure first.** The generator verifies it symbolically per kind and emits
  the method only when it holds, so a kind without it has no method.
* **5D (added later).** In CGA3D and STAP, `B²` is a scalar plus a 4-vector `Q` with several
  components, but `Q² = q` is still a scalar. `gax_core::study::study_q` evaluates functions of such
  a pair through a complex root `w = √q`:
  * `f₀ = (f(a+w) + f(a−w))/2` and `f₁ = (f(a+w) − f(a−w))/(2w)`;
  * duals near `q = 0`.

  exp is `c₀ + c₁Q + (s₀ + s₁Q)B`. log recovers `B² = acosh(C)²` from the versor's scalar-plus-4-vector
  part and divides out `S(B²)`. Both are tested as round trips: CGA3D `Bivector ↔ Even` and
  `Twist ↔ Motor`, and STAP.
* **Rotation fast paths.** When the generator proves the scalar part of `B²` is non-positive (minus a
  sum of squares), it emits real-trigonometric closed forms instead. See performance.md.
* **6D and up (CSTA).** A bivector there splits into three or four commuting parts. At first `exp`
  fell back to scaling and squaring in the smallest kind closed under the product; for the full
  bivector of a 6D to 9D algebra it is now a closed form (ADR-035). The fallback remains for
  other kinds of bivectors and is correct in any algebra.
  * **Amended.** The first version used a fixed `B / 256`, 8 Taylor terms and no renormalization,
    so its unit error grew with `‖B‖` (to `10⁻¹⁰` at `‖B‖₁ = 64`).
  * Now the number of halvings is chosen from `‖B‖₁` (Higham's scheme), the series has degree 10,
    and Newton steps renormalize before squaring and, where it is well-conditioned, after it.
  * The unit error is a few ε at every norm, except for mixed bivectors where the squarings'
    rounding remains. See [numerics.md](numerics.md).
* **Branch and series (amended).**
  * `log` returns the rotation half-angle in `[0, π]`, so `exp(log R) = R`, and a versor with a
    negative scalar part gets the long way round.
  * At `R = −T` (a translation times −1) the log is not unique, and it returns `log(−R)`, the same
    motion.
  * Edge-case property tests found three defects, now fixed:
    * a wrong second-order term in the `log` series;
    * cancellation near the series thresholds of the translation coupling;
    * a branch switch near a full turn.
  * The series now reach far enough that both branches are within a few ulps at the boundary.
    See [numerics.md](numerics.md), "Transcendental functions".
* **6D log:** at first by inverse scaling and squaring, now in closed form up to 9D (ADR-033).
* *Amended (2026-11-01, Phase 13): exponentials beyond bivectors.* numga exponentiates any value
  whose square is simple, and three ports wrote theirs by hand: triality the half-angle turn
  `cos + u sin` of an octonion unit vector, the smoke rings a Lorentz fold as a paravector
  boost times a turn, Thomas-like boosts as `cosh + sinh v̂`. The scope chosen is every closed
  form of the same shape as the bivectors': a kind whose values are `x = z + V`, with a central
  part `z = a + b J` (the scalar, and a blade `J` of the kind that squares to a scalar and
  commutes with every other blade of it, or no `J`) and a rest `V` whose square is a Study
  number `λ + μ J'`, gets `exp(x) = exp(z) (C(V²) + S(V²) V)`, `C` and `S` from
  `study::exp_coeffs` and `exp(z)` folded in (`exp_coeffs_central`). That takes every kind of
  vectors (`v²` a scalar of either sign: `cosh |v| + sinh |v| v̂` or `cos` and `sin`, numga's
  `x.exp()` for a timelike `x`), paravectors, scalar-plus-bivector kinds (`e^a exp(B)`),
  STA's and PGA's even kinds (`e^(a + b I) exp(B)`), VGA2D's and VGA3D's multivectors
  (`(v + I w)² = v² − w² + 2 (v·w) I` with `I = e123` central), and so the smoke rings'
  paravector-plus-bivector. Not a general `exp` by scaling and squaring of any kind: where no
  such split exists (STA's or CGA's multivectors) there is no method, as for the inverse
  without a Study number. The result is a plain value (`exp(v) ~exp(v) = exp(2v)`), not a
  `Unit`, in the smallest declared kind holding it with parts included (`exp` of a VGA3D vector
  is a `Paravector`; the method is new, so no existing result type changes); bivector kinds
  keep their unit exponentials, and STA's `Phasor`-like kinds `a + b B` theirs. Tested against
  the power series (`tests/exp_closed_forms.rs`).

## ADR-020: Certification by a wrapper type, `Unit<M>`
*Status: accepted.*

* **The choice.** numga attaches traits such as "certified unit versor" to its runtime types. Here the
  certificate is a wrapper, `Unit<M>`, in the style of `nalgebra::Unit`, rather than a second kind with
  the same blades.
* **What `Unit` provides:**
  * its inverse is its reverse;
  * the product of units is a unit;
  * its sandwiches use kernels simplified with `x ~x = 1`;
  * its sandwiches keep the passenger's grades: `Unit<Even> >> Vector` is a `Vector` in CGA3D,
    STAP and CSTA, where the plain sandwich of an even element widens to the odd kind. The
    terms of other grades vanish only on unit versors, and not by the degree-2 relations
    `u ~u = 1` alone: in 5D the pseudoscalar part lies in the radical of their ideal, not in the
    ideal. The generator therefore drops them rather than deriving them. Up to 5D every even
    element with `u ~u = 1` is a versor (the Lipschitz group equals the even Clifford group,
    Lounesto), so the rule holds for every value a `Unit` can carry. CSTA's `Motor` is 6D but
    lies in the even algebra of spacetime and `ei` alone, a degenerate 5D algebra, which rules
    out the 6D counterexample `cos θ + I sin θ` (its sandwich turns vectors into grade 5);
    CSTA's full `Even` is not a versor kind. `tests/unit_versors.rs` checks the rule on random
    elements projected onto `u ~u = 1`;
  * `normalized()`, `inverse()` and `renormalize_fast()` also where `x ~x` is a scalar plus a
    4-vector `X` with `X²` scalar (5D even and odd kinds, CSTA's motor and twist):
    `x⁻¹ = ~x (a − X) / (a² − X²)` and `(a + X)^(-1/2) x` in closed form (De Keninck and Dorst,
    2022), the factor on the left since `X` does not commute with `x`;
  * tracing adds the condition to the ideal.
* **Why a wrapper:** kinds stay plain subspaces, and the number of generated pairs does not double.
* **Drift (amended).** `Unit * Unit` keeps the certificate without renormalizing, as nalgebra and
  glam do, so a long chain drifts to `u ~u = (1 + δ)²`.
  * **The problem.** The simplified `Unit` kernels were reduced modulo `u ~u = 1`, and so were no
    longer homogeneous in `u`. A drifted versor then *distorted* shapes: in PGA3D, a drift of
    `10⁻³` changed pairwise distances between moved points by `2.6·10⁻³`. The plain kernel,
    homogeneous of degree 2, only scales the result, which cancels projectively.
  * **The fix.** Every `Unit` kernel (the value path, the matrix path and the prepared action) is
    made homogeneous of degree 2 again. `cse::repair_degree` multiplies by `‖u‖²` where the
    reduction substituted 1, and falls back to re-expansion when that is cheaper. The generator
    asserts that the result equals the sandwich modulo the unit condition and is homogeneous.
  * **The effect.** Drift is now a uniform scale:
    * points, lines and planes keep their incidences and shapes exactly
      (`tests/numerics_drift.rs`);
    * in non-projective algebras (VGA), all lengths scale by the same factor.
  * **The cost.** `Unit<Motor> >> Point` (PGA3D) went from 25 to 33 multiplications (the plain
    kernel has 38); over all kernels the multiplications went up 6%.
  * **Renormalization.** `Unit::renormalize_fast()` is one Newton step, `(3 − u ~u) u / 2`,
    with no square root. It turns an error `e` in `u ~u` into `O(e²)`: the identity
    `r ~r = n (3 − n)² / 4` is proved on symbolic coefficients, and the convergence measured.
    The factor is on the left, so the identity holds whether or not `n` commutes with `u` (it
    does not for odd kinds in 4D, nor in 5D).
    `Unit::mul_renormalized` composes and renormalizes in one call; `normalized()` stays the
    exact path.
    * Suggested policy: renormalize after every integration step, or after every few products.
  * **Types are unchanged.** `Unit * Unit` still returns a `Unit`. Returning a plain versor would
    lose the cheap inverse and the simplified kernels for every composition chain.
  * **Debug check.** The opt-in `check-units` feature asserts, whenever a certified kernel
    consumes a `Unit`, that `u ~u` is 1 within `√ε` of the coefficient type. With the feature
    off it costs nothing.

## ADR-021: Output kinds
*Status: accepted.*

* **The rule.** The output kind of a product is the declared kind that contains the support of the
  result, chosen as follows:
  1. prefer one that adds no grade the result lacks (a bivector stays a bivector kind);
  2. then the smallest;
  3. then the first declared.
* **Structural zeros.** Rounding a result up to a larger kind introduces zero coefficients. These are
  the only structural zeros that reach runtime data. Fused kernels (tier 2 and 3) avoid them.

## ADR-022: User algebras through `algebra!`, with the generator optimized at build time
*Status: accepted.*

* **One text format.** `algebra!` parses the same format as the committed `.gax` files and emits the
  same code. Missing `Scalar` and `Multivector` kinds are added in canonical order, so a user only
  declares the kinds they want.
* **Build time.** The generator runs inside the proc macro. Unoptimized it is slow, so the workspace sets
  `[profile.dev.build-override] opt-level = 3`, and the macro documents the same setting for users.
  Re-expanding STAP (5D) and CSTA (6D) then takes about 6 s.
* *Amended (2026-11-01, Phase 13): `no Multivector;`.* A declaration without a full kind got
  one, so that every product, dual and inverse had a kind to land in. A large algebra whose
  operations close in its declared kinds pays for the full kind's products (numga's particle
  charges, 9D, found it; that port uses the multivector and keeps it). `no Multivector;` leaves
  it out; an operation whose result no declared kind holds is then not generated (the generator's
  `expect("a full kind exists")` became a skip, and the unary methods gained the bound that
  says so), and using it is the trait's compile error. Tested on a 3D algebra of vectors and
  rotors alone (`tests/macro_algebras.rs`). Also: `angle_between` on every vector kind of an
  algebra whose metric is positive semidefinite, `atan2(‖a ∧ b‖, a · b)`, generated from the
  products (the hand-written VGA ones retired), so an `algebra!` of such a signature has it and
  PGA's planes and lines measure the angle between their normals; not where a square is negative,
  where it is not an angle.
* *Amended (2026-12-03, Phase 14): above 9D the full kind is not added.* A declaration of ten
  or more dimensions without a full kind must say `no Multivector;` (ADR-060): the error says
  so, with the size of what would have been generated.

## ADR-023: Runtime-dispatched batch kernels (`batch`)
*Status: accepted, implemented (`gax-core/src/batch`). See [batch.md](batch.md).*

* **Goal.** One binary that uses AVX2 and FMA where the CPU has them, without
  `-C target-cpu=native`, for the kernels gax already generates.
* **Dispatch.** `fearless_simd` 1.0 detects the level and compiles each kernel once per level: SSE2,
  SSE4.2, AVX2 or AVX-512 on x86, NEON on Arm, SIMD128 on WebAssembly, and portable code otherwise.
  `batch::run` takes a `Kernel`, whose `run<L>` method is generic over the lane type, and calls it
  inside `Simd::vectorize` for the detected level.
* **Lane types are coefficients.** The generated kernels are generic over `T: Coef`, so nothing
  is generated twice:
  * on detected levels, the lanes are `fearless_simd` vectors (`f32x8`, `f64x4`);
  * the portable lanes are plain arrays.
* **Soundness.** A `fearless_simd` vector needs its level's token, and `Coef::zero()` has no
  argument to take one from. The lane types therefore carry a proof type, `Proof<S>`, that is
  private to gax-core. Only the dispatcher instantiates it, after detection. User code can reach
  the lane types only as the parameter `L` of `Kernel::run`, so a lane value cannot exist before
  the level has been detected in the process. Their constructors then assume the token.
* **Inlining is the whole game.** A function that is not inlined into the dispatched function is
  compiled for the baseline, and every vector operation in it becomes a call. So:
  * everything on the hot path is `#[inline(always)]`;
  * generated code avoids `core::array::from_fn` and `map` there, spelling the arrays out, and uses
    loops in `slots::values`;
  * large functions (exp, log, the solvers) wrap their bodies in `Coef::vectorize`, which re-enters
    the level's target features when the compiler keeps them out of line (`fearless_simd`'s own
    remedy).

  Before these changes, batched `exp` on AVX2 was 8× slower than on SSE2.
* **Layouts.**
  * `Soa<K>` stores blocks of 16 values, coefficient-major within a block (AoSoA), so loads sit at
    offsets known at compile time with no bounds checks. Plain columns were 2× slower on SSE.
  * The array-of-structs forms transpose through small buffers: scalar moves plus one vector load
    per coefficient. Chains of lane inserts were slower than scalar code.
  * Remainders go through padded buffers, so the kernel body is inlined once and always sees full
    batches.
* **Sandwiches.** `SandwichKernel<X, Plain | Certified>` is implemented per pair on the versor's kind
  marker by generated code (the orphan rule rules out a shared marker type). `BatchTransform`
  builds the uniform (prepared once) and per-element forms on it, for both layouts.
* **Traced kernels.** `Tracer::batch(true)` emits two forms. `name_batch(&a0, ..., &mut out)`
  gathers lanes, calls the fused `name::<L>` and scatters the results. `name_batch_soa` loads
  arguments of one kind from `Soa` storage, for kernels whose result is a value of one kind. Both
  broadcast length-1 arguments. Tracing now supports `select_lt` as a data-flow stage, so `exp` can be traced.
* **Elementary functions.** `f32` lanes have vectorized sin, cos, sinh, cosh, atan2 and ln (Cephes
  polynomials, Cody–Waite reduction). They match the scalar `batch::math` versions bit for bit,
  and those are within 2 to 3 ulp of `std`. `f64` lanes evaluate them per lane.
* **Verification.** Every level the CPU runs, and the portable path, is checked against the scalar
  kernels lane for lane with lengths that leave remainders: `gax/tests/batch.rs` and
  `examples/traced/tests/batch.rs`.

## ADR-024: STAP and CSTA are pre-generated, behind their own features
*Status: accepted.*

* **Signatures.** Both follow the signatures as stated, `R(3,1,1)` and `R(4,2)`: space `e1, e2, e3`
  squares to `+1` and time `e4` to `−1`. The STA module first kept its own `(+,−,−,−)`
  convention with `e0` as time; since ADR-055 it has the same basis, `e1, e2, e3, e4`.
  * STAP adds the degenerate `e0`: vectors are hyperplanes and quadvectors are events, as in PGA.
    `Motor` is the even subalgebra (Poincaré motions).
  * CSTA uses the null basis `eo`, `ei` with `eo · ei = −1`, as `cga3d` does. `Motor` is the
    16-component Poincaré subgroup, and `Twist` its bivectors.
* **Size.** With 32 blades, STAP generates 2.5 MB of code in 13 s. CSTA has 64 blades. With `Even`
  and `Odd` declared as versors it produced 14.7 MB in 15 minutes, almost all of it fused sandwiches
  of the 32-component versors. As plain kinds (products only; `Motor` and `Vector` keep fused
  sandwiches) it is 6.7 MB in 100 s. Neither algebra is in the default feature set.
* **Tests.** The generated oracle tests found that random unit Poincaré motors cannot be sampled by
  normalizing random elements. The harness now also builds them as products of simple factors
  `1 + c B`.

## ADR-025: The laws are proved on symbolic coefficients
*Status: accepted, implemented. See [laws.md](laws.md).*

* **Method.** `gax_gen::sym::Sym` is a coefficient type whose values are exact polynomials over ℚ,
  hash-consed, with unbounded expansion. On `Sym`, `==` is polynomial identity. So a law that
  holds for fresh symbolic inputs is proved, for that algebra and those kinds and slot shapes.
  * Conditional laws (unit versors, the conditions that make an element a versor) are checked
    modulo a Gröbner basis of the condition. Its generators come from the library's own products
    on the symbolic input.
* **One suite per algebra, generated.** `gax-regen` writes `tests/laws_{alg}.rs` as one
  `law_suite!` invocation. It lists every product, unary operation, sandwich, outermorphism and
  signed-permutation pairing that the emitter produced among the small kinds (at most 8
  coefficients). The suite then covers exactly what exists.
  * The versor laws carry factors (`±‖m‖^2k`). The generator derives them from its own tables and
    emits them as expected values, so the library's kernels are checked against an independent
    derivation. `docs/law-factors.md` publishes them.
  * Every suite has negative controls: the equivariance law without its factor must fail.
* **Scope and cost.**
  * Versor laws use versors with at most 8 coefficients, and outermorphism laws maps on kinds
    with at most 5. A 16-component motor makes the free polynomials explode, and so does the
    determinant of a product of free 6x6 maps.
  * Two conjugation laws are degree 8 in a free versor (or degree 4 in two). They take minutes
    in non-degenerate metrics, so they are `#[ignore]` and a CI job runs them.
  * `gax-gen` is compiled with `opt-level = 3` in dev and test builds, which makes the suites
    about 8x faster.
* **Coverage.** The suites cover the eight standard algebras (STAP and CSTA behind their
  features) and PGA4D declared through `algebra!`. They replace the earlier f64 property tests of
  algebraic laws; the f64 tests left are about floating point: exp and log, normalization,
  solvers and lanes.

## ADR-026: Conjugation of maps is spelled with the existing operators
*Status: accepted.*

* **What it is.** Moving a map `f: K<(K,)>` by a versor means moving both its output and its
  input: `conj_m(f) = (m >> f).of(m << K::slot())`. numga writes
  `motor >> inertia(motor << Bivector)`.
* **Laws.** They are proved in the law suites, and their factors are in `law-factors.md`:
  * `conj_m(f).of(m >> x) == ‖m‖⁴ · (m >> f.of(x))`: it is `‖m‖⁴`, not `‖m‖²`, because
    `~m (m x ~m) m = (~m m) x (~m m)`;
  * `conj_m(f) ∘ conj_m(g) == ‖m‖⁴ · conj_m(f ∘ g)`;
  * `conj_{ab} == conj_a ∘ conj_b` exactly;
  * for `Unit` versors the factors are 1.
* **Decision: no new method.**
  * The expression is already short, and each side of it is a fused tier-2 matrix
    (`m >> f` transports the output, `m << K::slot()` is the inverse action's matrix), so a
    dedicated kernel would not save work.
  * Rust has no free operator left for it.
  * A method name would compete with `Conjugate`, the Clifford conjugation. The guide shows the
    idiom instead.
  * If a benchmark shows a fused conjugation kernel paying off (for example for inertia tensors
    moved every frame), a `Unit`-only method can be added then.

## ADR-027: Determinism is a feature, not the default
*Status: accepted, implemented. See [numerics.md](numerics.md).*

* **The problem.** The same program can give different last bits:
  * scalar `mul_add` is a hardware FMA only when compiled with `target_feature = "fma"`, so the
    default and `target-cpu=native` builds differ;
  * batch lanes pick FMA at run time from the detected level, so the scalar and batch paths
    differ too.

  That is fine for most uses, but it breaks lockstep networking and replays, which games need.
* **Options.**
  * Document "no cross-build determinism", and stop there.
  * An opt-in feature that makes every path compute the same bits.
* **Decision: the feature, `deterministic`.**
  * `Coef::mul_add` is `a * b + c`, never fused, for `f32` and `f64`, in the `wide` lanes and in
    the batch lanes on every level.
  * The elementary functions (`sin`, `cos`, `sinh`, `cosh`, `atan2`, `ln`) come from pure Rust
    everywhere:
    * `gax::math` (the polynomials the batch lanes vectorize) for `f32`;
    * the `libm` crate for `f64`.

    So they no longer depend on the platform's C library either.
  * The summation trees are already fixed: they are the generated straight-line programs, the same
    in scalar and lane code.
* **Why not the default.**
  * FMA is faster (the fused sandwich takes 5.3 ns with it and 6.3 ns without) and slightly more
    accurate.
  * The platform `libm` is faster than the portable functions for `f64`.
  * Most users never compare results across machines.
* **Verification.** `tests/determinism.rs` runs `exp`, the sandwich and `log` through the `Map`
  pipeline, `transform_each` and `transform_slice`, and requires bit equality with the scalar path
  on every SIMD level the machine has. CI runs it.
* **Not covered.** Different compilers may still differ where Rust itself does not specify the
  result:
  * the bits of NaN payloads;
  * `f64` transcendental functions from the standard library when the feature is off.

## ADR-028: WGSL modules by text emission, with plain GPU layouts
*Status: accepted, implemented. See [shaders.md](shaders.md).*

* **Printing, not a second implementation.** Every fused kernel is a `gax_gen::slp::Program`,
  verified exactly before any text is written (ADR-011). A WGSL printer
  (`Target::Wgsl`) renders the same programs:
  * `mul_add` becomes `fma`;
  * `select_lt(a, b, x, y)` becomes `select(y, x, a < b)`, since WGSL takes the false value
    first;
  * exact constants become abstract-float expressions such as `(1.0 / 3.0)`, which the shader
    compiler rounds to `f32` once.

  The emitters record each kernel's programs, and the Study-number helper between them, in a
  language-neutral form (`gax_gen::kernel::Kernel`). The WGSL module only renders those. The
  Rust output is unchanged, byte for byte.
* **Text only, no runtime dependencies.**
  * The modules are `&'static str` in `gax::wgsl` (feature `wgsl`), each with its module path
    (`gax::pga3d`).
  * gax depends on neither `wesl` nor `naga` nor `encase`. So no version conflict with an
    engine is possible: Bevy pins `wesl` 0.4 while 0.5 is current.
  * `wesl` and `naga` are dev-dependencies, used for validation only.
* **Plain WGSL, valid WESL.** Each module is self-contained: the Study helpers it uses are
  included, prefixed `study_`. It is plain WGSL, which can be prepended to a shader, and a WESL
  module, which can be imported with stripping.
  * WESL 0.5 added visibility, and imports across packages need `public` declarations, which
    older parsers reject. The source has none; `Module::wesl_public()` adds them.
* **The layout.**
  * A kind of N coefficients is a struct of `ceil(N/4)` `vec4<f32>` fields `c0, c1, …`, in the
    Rust blade order, zero-padded. It works in uniform, storage and vertex buffers (one
    location per field) without special cases. Only PGA3D `Line` (6 → 8 floats) wastes much.
  * The Rust side is a generated `{Kind}Gpu`: `#[repr(C, align(16))]` with
    `[[f32; 4]; ceil(N/4)]`, lossless `From` conversions both ways, and `bytemuck::Pod`
    (feature `bytemuck`).
  * The generator writes both sides, so it also writes `const` assertions of size, alignment
    and field offset (the idea of `const_shader_layout`, without the dependency). A test compares
    naga's layout of every struct with the Rust types.
* **Maps.**
  * WGSL matrices are column-major, and gax maps are stored output first. So a map between
    kinds of 3 or 4 coefficients converts to `GpuMat<C>` by transposing: column `i` is the
    image of input coefficient `i`.
  * Shaders apply it as `m * x`, and the generated `{v}_matrix_{x}` functions return it in the
    same orientation.
* **What is emitted, and its names.** WGSL has no overloading, and the full product set is
  large, so each algebra gets a curated set of functions, for every kind:
  * `motor_new` and `motor_from_rotor` (embeddings between versor kinds);
  * `motor_reverse`, and `motor_mul_point` (geometric products of versor kinds);
  * `motor_sandwich_point` and `unit_motor_sandwich_point`;
  * `motor_matrix_point` and `unit_motor_matrix_point`;
  * `motor_normalized`, `motor_renormalize_fast` and `motor_norm_squared`;
  * `line_exp` and `unit_motor_log`, on the real-trigonometric paths only.

  Solvers stay on the CPU.
* **Traced kernels.** `Tracer::wgsl(true)` writes `{stem}.wesl` next to the Rust kernels, from
  the same program, and adds a `{STEM}_WESL` constant. One traced function then drives CPU
  gameplay and GPU work, and the two cannot drift apart (the argument of ADR-016, extended).
  Kinds are written as WESL paths (`gax::pga3d::Point`).
* **Numerics.**
  * WGSL is `f32` only.
  * Its elementary functions may be less accurate than a CPU's, and whether `fma` fuses is up to
    the implementation.
  * Cross-GPU determinism is out of scope.
  * The drift-tolerant `Unit` kernels and `renormalize_fast` matter more here: renormalize
    motors integrated on the GPU every frame.
* **Testing, in layers.**
  1. Golden strings from the printer.
  2. naga validates every module with no GPU, and `wesl` compiles cross-package imports with
     stripping.
  3. naga's layouts are checked against Rust's.
  4. `wesl`'s evaluator runs every kernel on the CPU, compared with the exact value within the
     kernel's computed error bound.
  5. A wgpu harness runs every kernel on a GPU (lavapipe in CI), and checks the matrix
     orientation, a layout round trip and a traced kernel.
* **Every `exp` and `log`.** The general Study helpers (`study_exp_split`, `study_log_q`, …)
  are ports of `gax_core::study` over a small complex and dual-number library (`CHANNELS`),
  with their direct forms evaluated at a stand-in argument wherever the series is selected, so
  no discarded branch divides by zero. CSTA's bivector `exp` is scaling and squaring there, a
  loop emitted as text (`fallback_exp`), and the closed form of ADR-035 is `bivector_exp_closed`
  (`closed_exp`: recorded kernels `bivector_exp_reach`, `_from`, `_turning` composed by a loop
  that halves and squares), both tested against the Rust `exp`, within `2⁻¹²` on the CPU
  evaluator.
* **`f16`.** Every module has an `f16` twin (`gax::pga3d_f16`, `{Kind}Gpu16`), printed from
  the same programs with a precision parameter. Its Study helpers and the programs that feed
  them (norms) stay in `f32`, converted at the boundary, because `f16`'s range (2⁻¹⁴ to 65504)
  cannot hold a sum of squares. Tested on the GPU: the straight-line kernels against their
  error bound at unit roundoff `2⁻¹¹`, the others within `2⁻⁷` relative.
* **Declared algebras.** `algebra!` emits the same modules (`WGSL_MODULE`, `WGSL_MODULE_F16`,
  paths `package::{algebra}`), and the tracer names their kinds `package::{algebra}::Kind`
  (`Kind::MODULE` tells a standard algebra from a declared one). Tested by linking a traced
  kernel over a declared algebra and validating it (`gax-wesl-tests/tests/user_algebra.rs`).

## ADR-029: Division, embeddings, and the motor between two elements
*Status: accepted, implemented.*

* **The idiom.** In plane-based GA, the motion that carries an element `a` onto `b` of the same
  kind is `sqrt(b / a)`: for planes, `b / a` is two reflections, a rotation about their meet by
  twice their angle. The same formula works for lines (a screw) and points (a translation). This
  is how De Keninck, Roelfs and Todd teach PGA, and it needs division and a square root.
* **Division.**
  * `a / b` is `a b⁻¹`, right division as in ganja.js.
  * It is the trait `DivBy`, emitted for every coefficient and for every pair where `b` is a
    value of a kind with a closed-form inverse and the product `a b⁻¹` exists. `a` may carry
    slots, `b` may not, because the inverse is not linear.
  * Why a trait per pair, not a blanket `Div<R> where R: Invert`: with a blanket, a float
    literal on the right (`v / 2.0`) could be either `f32` or `f64`, and Rust falls back to
    `f64`. With one impl per right-hand kind, only the coefficient impl accepts a float, so
    inference works as it does for `*`.
* **Embeddings.** `From<A> for B` is emitted whenever every blade of `A` is in `B`, with the sign
  for blades that `B` stores with the other orientation. `Unit::widen` carries the certificate
  across, because an embedding keeps `x ~x = 1`. The WGSL modules already had
  `motor_from_rotor`; now the Rust side has the general form.
* **`Motor::between(a, b)`**, for PGA3D planes, lines and points and PGA2D lines and points:
  * It is computed as `exp(log(normalize(b / a)) / 2)`, not `normalize(1 + b / a)`.
  * Near a half turn, `1 + b / a` cancels, which gives an angle error of about `ulp/δ²` at `δ`
    from the half turn: O(1) in `f32` by `δ = 1e-4`. Going through the logarithm (with
    `atan2`) keeps the error at about `ulp/δ`, which is the conditioning of the problem itself,
    since nearly opposite planes meet far away.
  * `(b / a).sqrt()` stays available as the cheap literal form for unit elements.
  * Points are unitized first. No motor carries `p` to `-p`, because motors keep the sign of the
    weight.
  * `b = -a` is undefined: a half turn about any of infinitely many axes.
* **Verification.** `tests/between.rs` has property tests for every kind (unnormalized inputs,
  both algebras), the square-root identity, division undoing the product (maps included), the
  embeddings, and the `f32` precision near a half turn against the `ulp/δ` bound.

## ADR-030: The generator runs its jobs in parallel
*Status: accepted, implemented (`gax-gen/src/par.rs`).*

* **The problem.** Regenerating the standard algebras took about 8 minutes on one core, and
  the `algebra!` macro runs the same generator at compile time.
* **What is parallel.** Every job is a pure function of the algebra: a sandwich kernel, an
  outermorphism, a kind's value methods, a law. `par::map` runs them on all cores, taking the
  next job from a shared counter, heaviest first where a cost estimate exists, and returns the
  results in order. The emitter then writes them sequentially, so the output is byte for byte
  the sequential one, and `gax-regen --check` guards that.
* **Why no dependency.** `std::thread::scope` and an atomic counter are enough, and the
  generator is also a proc-macro dependency, where every crate adds build time.
* **Nesting.** Inside a job, the value path and the map path compile side by side, and the
  compiler's portfolio of strategies runs in parallel for programs over 2000 terms. Below that
  size, threads cost more than they save. Running whole algebras side by side as well was
  slower (39 s against 34 s), because it only oversubscribes the cores.
* **The tracer's `Sym` is thread-local.** The emitters use `SymMv`, plain data, so they are
  safe to run anywhere. Traced kernels still run on one thread each.
* **Result.** 34 s on 16 cores (ADR measurements in performance.md). The rest is the longest
  single jobs, which only a faster compiler (CSE) can shorten.

## ADR-031: Compile time: one closure per product, and line tables in test builds
*Status: accepted, implemented.*

* **Where the time goes.** gax is all generic code, so building it is parsing and checking,
  with no code generation. With every algebra, rustc spent 20.7 s type checking and 10.3 s
  borrow checking, out of 39 s. Every term of a product, `a[i] * b[j]`, was a separate
  operator to resolve, with the slot list of its result, `Cat<S1, S2>`, to normalize.
* **The change.** Each product impl now binds `let p = move |i, j| a[i] * b[j];` once and
  writes the terms as `p(i, j)`.
  * CSTA alone: 16.3 s to 13.9 s (type checking 9.1 s to 6.4 s, borrow checking 4.3 s to
    5.1 s).
  * A closure that borrows `a` and `b` instead (not `move`) makes borrow checking dearer than
    the saving. Closures for the sums as well (`add`, `sub`) made it slower overall, at 19.3 s.
  * The release code is identical: the product, rigid-body, matrix and motor-to-matrix probes
    of `gax-bench` have the same instruction counts.
* **Rejected: fewer, more generic impls.** A single blanket impl per product family (or
  products through constant tables) would type-check faster, but it gives up either the exact
  output kinds or straight-line code (hypothesis 5).
* **Debug info.** `gax` and `gax-core` build with `debug = "line-tables-only"` in the dev
  profile:
  * a test binary drops from 45 MB to 22 MB, and the target directory by a third;
  * backtraces and `file:line` stay;
  * only a debugger's view of locals inside generated code is lost.

## ADR-032: Homomorphisms between the standard algebras
*Status: accepted, implemented (`gax-gen/src/emit_homs.rs`).*

* **What.** A homomorphism is declared by the image of each basis vector. When the images
  keep the metric, it extends to the whole algebra and keeps every product. The generator:
  * checks the metric;
  * derives every blade's image, by the wedge of the images when vectors go to vectors, and
    by the geometric product otherwise (the spacetime split, on an orthogonal source);
  * **proves** `φ(a b) = φ(a) φ(b)` exactly, for every pair of source kinds;
  * emits `From<src::A<S, T>> for tgt::B<S, T>`, with `B` the smallest target kind that holds
    the image.

  A generated test (`tests/homs.rs`) checks the emitted code on random values.
* **Which.** Fourteen natural, injective ones (the table in the guide, section 12; `sta` to
  `stap` and `csta` since ADR-055).
  * `pga3d` to `cga3d` sends `e0` to `-ei`, so that a plane `ax + by + cz + d = 0` becomes the
    dual plane with `X · π` its signed distance. `e0` to `+ei` is a homomorphism too, but it
    would flip the side.
  * Quotients (PGA to VGA, `e0` to `0`) keep products too, but they lose information, so they
    are not `From`. None is shipped yet.
* **`From`, generic over slots.** A map converts like a value, and `B::from(A::slot())` is the
  homomorphism as a map. Maps between algebras need nothing new: `Of` is generic over the slot
  kind. `from_images` builds any linear map from the images of its input's basis blades.
* **Units.** `Unit::widen` now requires `Widen<N>`, which is emitted only where the generator
  proves `φ(~a) = ~φ(a)`:
  * for every embedding inside an algebra;
  * for grade-preserving homomorphisms;
  * for scalars, bivectors and rotors under the spacetime split, but not its vectors, which go
    to bivectors with `B ~B = -1`.

  The earlier bound, `N: From<M>`, would have certified those.
* **Not homomorphisms, so functions.** The round point `up` (quadratic) and `down` in
  `cga2d`/`cga3d`, spheres, and a round point's PGA point.

## ADR-033: The logarithm of a 6D to 9D even versor in closed form
*Status: accepted, implemented (`gax_core::study::{log_coeffs_6d, log_turn_6d}` for three
invariant planes, `{log_coeffs_8d, log_turn_8d}` for four; derivation in log6d.md).*

* **The problem.** CSTA's even versors had a logarithm only by inverse scaling and squaring
  (50 µs, loops). Robust closed forms were published below six dimensions; in any dimension,
  Roelfs and De Keninck factor a rotor root by root through its tangent decomposition. A 6D
  bivector splits into three commuting parts (a cubic), an 8D or 9D one into four (a quartic).
* **The closed form.** The invariants `uⱼ = cosh² μⱼ` of the planes are the roots of a
  polynomial whose coefficients are the scalar parts of `R`'s grade parts squared.
  `log R = r₀⁻¹ Σ αᵢ Qᵢ`, with bivectors `Q` from products of consecutive grade parts (through
  a matrix of determinant ±1) and `α` interpolating `φ(u) = √u · asinh(√(u−1))/√(u−1)` at the
  roots. The planes are never separated.
* **Why it is robust.** Coinciding roots (one plane, translations, isoclinic planes, the
  identity) are the common case, and divided differences through them would divide by zero.
  The interpolant is built from factors of the polynomial whose roots are apart, each through
  `φ`'s Taylor series at its roots' mean (a symmetric function of them, exact where they
  coincide) or its roots' values, joined by Chinese remaindering. Three planes: the most
  isolated root and the remaining pair. Four: whichever of all four, an isolated root and a
  cubic, two real pairs or two conjugate pairs separates best, from the resolvent cubic with
  Euler's form of the roots, refined by Newton steps in `u` and deflated from the stable side.
  Series are computed in a scaled variable, so they do not overflow `f32` near a half turn.
* **What the generator emits.** The invariants and the bivectors as one straight-line program
  from exact polynomials, the interpolant, and the combination.
* **Near and past a half turn** (`⟨R⟩₀ ≤ 1/16`), where the formula loses `ε/⟨R⟩₀`, or is wrong
  for `⟨R⟩₀ < 0`, the lanes there first turn the planes near a half turn by a quarter turn:
  `log R = log(R E) + (π/2) Z`. `Z` is the sum of those planes' unit bivectors, an interpolant
  applied to the same bivectors. `E = ∏(−b̂)` is a polynomial in `Z` (degree up to 4). The
  planes are chosen by an error estimate among those making `⟨R E⟩₀` positive
  (`log_turn_6d`, `log_turn_8d`). Orienting each plane by its weight in `⟨R⟩₂` makes that
  positive for any odd number of turned planes.
* **Not inverse scaling and squaring**, the earlier fallback. In 6D its channel-principal
  square root can leave the spin group, where rotation angles add up past a half turn; its log
  then misses `R` by a central element (`±1`, `±I`). With boosts it can also find no real root.
* **The branch.** Every invariant plane below a half turn (`cⱼ` with non-negative real part)
  where `⟨R⟩₀ > 0`: the geometric principal logarithm, idempotent under `log ∘ exp`.
* **Everywhere.** The generator emits it for the full even kind of every 6D to 9D algebra
  (tested for CSTA, `R(6,0)`, `R(3,3)`, `R(5,0,1)`, and in `gax-highdim-tests` for three algebras
  each in 7D, 8D and 9D). In WGSL (kinds up to 64 coefficients: 6D and 7D) it is
  `unit_even_log`: recorded kernels with the Study helpers `study_log6` and `study_log6_turn`.
* **Result.** 2.6 µs (6.6 µs turned) in CSTA against 50.7 µs; 2.5 to 3.8 µs (7 to 31 µs
  turned) in 7D to 9D. Right near and past half turns, where the old fallback was wrong or NaN
  for 7% of such versors; on 175,000 random versors in 6D to 9D, no NaN and no log that misses
  `R` (log6d.md §6).

## ADR-034: Algebras of 7 to 9 dimensions
*Status: accepted, implemented (`gax_gen::emit`: `FUSED_MAX`, `PLAIN_MAX_TERMS`, `MAP_MAX`,
`UNROLL_MAX`, `INLINE_MAX`; `gax_gen::slp::LETS_MAX`; `gax_gen::emit_outer::OUTER_MAX_TERMS`;
`algebra::MAX_DIM` was 9 until ADR-059 and ADR-060, which lift the limit for algebras that
declare few grades).*

The generator's approach (every product unrolled, every sandwich simplified symbolically) was
built for the standard algebras, whose largest kinds have 64 coefficients. A 7D algebra's even
kind has 64, 8D's 128, 9D's 256, and its full multivector 512: the symbolic sandwiches ran out
of memory (16 GB) in 7D, and the generated code overflowed rustc's stack and a debug build's.
Four changes make them work, each above a size no standard algebra reaches, so the standard
algebras' kernels are unchanged:

* **Plain sandwiches for versors over 32 coefficients.** `(v x) ~v` as two products straight
  from the tables, without symbolic simplification (whose cost grows with the cube of the
  versor's size), and the map computed at run time by applying the kernel to the passenger's
  basis. A `Unit` kernel keeps the passenger's grades and is homogeneous of degree 2, so
  drift-tolerant (ADR-020) with nothing to repair. A sandwich is not generated where its kernel
  has more than 2¹⁶ terms or its map more than 2¹⁴ entries (a 9D even versor on another):
  `v * x * v.reverse()` remains.
* **Products over 4096 terms as loops** over a static table of their terms, grouped by output
  and accumulated in a register (8D's even product: 11 µs; unrolled it is megabytes of code).
  The unrolled products over 1024 terms are `#[inline]` rather than `#[inline(always)]`, so a
  debug build does not give every inlined copy its own stack slots.
* **Long straight-line programs in blocks.** Every `let` opens a scope that lasts to the end of
  the function, and rustc's debug info recurses once per level: a few thousand overflowed its
  stack. Programs over 512 statements are written in blocks that hand their live values on as
  one tuple; the expressions and their order are unchanged (this also changed the layout of
  CGA3D's, STAP's and CSTA's largest kernels).
* **GPU layouts only up to 64 coefficients,** the WGSL modules' limit.
* **Products of large maps per pair of slot entries** (added after porting numga's spin groups,
  whose 6D sandwich maps took minutes each to compile). A product is generic over its operands'
  slots, and unrolled it multiplies whole slot arrays term by term: a CSTA `Even` times a
  `Bivector` slot is some 7000 array operations for LLVM. Above `SLOT_UNROLL_MAX` (4096) terms
  times slot entries, the generated product calls `slots::by_entries`, which splits both operands
  into slot arrays of plain values, runs the value product on every pair (`Slots::outer`), and
  reassembles the coefficients. The choice is an `if const` on the slot sizes, so values and
  small maps compile only the unrolled code. A probe with three such maps in CSTA went from
  128 s to 4 s in a release build (5 s with the same products on values).
* **Outermorphisms up to 16 384 terms** (added after porting numga's Hubbard ring, whose 8D
  algebra with a kind of 4-vectors ran out of memory). The extension of a map on `n` vectors
  (or antivectors) to blades of `k` factors has `C(n, k)²` entries, each a minor of `k!`
  terms; it was derived from every kind holding all vectors (or antivectors) to every kind
  of one grade. Measured in those terms, with the generator's time and code for the pair
  alone, and a debug build of a crate declaring the algebra's vectors and that grade, with the
  extension and without:

  | Extension | Terms | Generator | Code | Build with / without |
  |---|---|---|---|---|
  | 7D trivectors (numga's octonions; the largest anywhere in the repository) | 7 350 | 0.7 s | 0.4 MB | 4.0 s, 0.9 GB / 2.7 s, 0.6 GB |
  | 8D trivectors | 18 816 | 2.8 s | 1.1 MB | 10.7 s, 2.9 GB / 5.1 s, 1.0 GB |
  | 7D 4-vectors | 29 400 | 91 s | 1.7 MB | 78 s, 1.8 GB / 2.6 s, 0.6 GB |
  | 9D trivectors | 42 336 | 12 s | 2.7 MB | not built |
  | 8D 4-vectors (the Hubbard ring's states) | 117 600 | 436 s, 2.2 GB | 7.8 MB | killed at 10 GB after 6.5 min / 4.7 s, 1.0 GB |

  After the octonions' trivectors, the largest in the standard algebras, the tests and the
  examples are CSTA's 4-vectors and 5-vectors (6D: 5400 and 4320) and 9D's bivectors (2592). No
  extension of up to 9 dimensions lies between 7350 and 18 816, so every limit in that gap
  admits the same ones; `OUTER_MAX_TERMS` = 2¹⁴ admits every extension declared today
  (generated code unchanged): every one up to 6D; in 7D, those to 2, 3 and 7 factors; in 8D
  and 9D, to 2. Larger ones are not emitted. The `Outermorphism`
  trait's `on_unimplemented` note says so, and names what to do instead: build the map with
  `B::<(B,), T>::from_images`, the image of each basis blade the wedge of its factors' images
  (the Hubbard ring port builds its maps on 4-vectors from images too). The 8D test algebra in
  `macro_algebras.rs` checks that construction against the generated bivector extension.
  The extension to a kind missing some blades of its grade is now skipped before it is derived:
  a general map's extension fills the grade, so it never had an impl (CSTA's
  `Quintvector -> Twist`, 3600 terms, was derived and dropped).

  No switch to raise the limit: the next extension above it already costs two gigabytes, and
  `from_images` builds the same map at run time from `C(n, k)` wedges. No switch to turn
  outermorphisms off either: below the limit they cost seconds (CSTA's, the most, 12 s of
  generator time, beside its sandwiches).

Compiling a 7D, 8D or 9D algebra takes 30 to 60 s and 2.5 to 4.5 GB in a release build. `exp`
there was scaling and squaring (0.24 ms in 8D, 0.95 ms in 9D) until ADR-035.

## ADR-035: The exponential of a 6D to 9D bivector in closed form
*Status: accepted, implemented (`gax_core::study::{exp_weights_6d, exp_turn_6d, exp_reach_6d}`
and their `_8d` twins, `h_weights`; derivation in log6d.md §12).*

* **The problem.** `exp` of a 6D to 9D bivector was scaling and squaring in the even kind: fine
  in CSTA (4.1 µs, 32 coefficients), but 35 µs in 7D, 0.24 ms in 8D and 0.95 ms in 9D, where an
  even product has up to 65,536 terms.
* **The closed form.** `exp B = C (1 + T + T∧T/2 + …)` with `T = Σ tanh(μⱼ) b̂ⱼ` and
  `C = ∏ cosh μⱼ`. The `μⱼ²` are the roots of a polynomial whose coefficients are `⟨Wₘ²⟩₀`,
  `Wₘ = B^∧m/m!`; `T` is an interpolant of `tanh(√λ)/√λ` at the roots applied to bivectors
  `⟨Wₘ Wₘ₋₁⟩₂` (through a triangular matrix with ±1 on its diagonal), and `ln C` the trace of
  an interpolant of `ln cosh √λ` (`∏(1 − tⱼ²)^(−1/2)` cancels for large boosts). The planes are
  never separated.
* **Shared with the log.** The interpolants reuse ADR-033's groupings of the roots, rewritten
  over a trait of analytic data (values, a Taylor series at a centre, the distance to a
  singularity), so `exp` and `log` cannot drift apart in how they treat coinciding roots.
* **Rotations near a half turn**, where `tanh` has a pole: rotation planes beyond a quarter turn
  are turned back by one, `exp B = exp(B − (π/2) Z) · ∏ êⱼ` (ADR-033's polynomial in `Z`), only
  where some rotation is beyond `1.1 π/4`. A rotation beyond `3π/4`, or a loxodromic pair's
  beyond `π/4`, halves `B` and squares the result.
* **Fixes found on the way,** in the log too: a root divided out backward only when it is larger
  than its cofactor (a quotient `0/tiny` made the 8D PGA `exp` wrong by `10⁴⁶`, and an `f32`
  turn count 1.55), and a Newton step on the cubic's root kept only when it lowers the residual
  (at a triple root it created a fake separation: 8D PGA's log was wrong at three planes of
  1.2 rad plus a translation; regression test `equal_planes_below_a_sixteenth`).
* **WGSL** (added later): the helpers `study_exp6`, `study_exp6_turn` and `study_exp6_reach`,
  ports in `f32` next to `study_log6`, whose root finding and series arithmetic they reuse;
  the module's `bivector_exp_closed` halves, turns and squares as the Rust `exp` does. On a GPU
  it is 10 to 20 times as accurate as scaling and squaring for typical bivectors but 6 times
  slower (10 ns against 1.8 ns: local arrays live in memory on a GPU, and dense products are
  uniform multiply-adds), so `bivector_exp` stays scaling and squaring in `f32`. In `f16`,
  where scaling and squaring is off by up to `4·10⁻²`, `bivector_exp` is the closed form.
* **Result.** 3.5 µs in CSTA (4.3 µs turned), 4.0 / 6.8 / 10 µs in 7D / 8D / 9D: 9x to 90x
  faster from 7D on. Within `5·10⁻¹³` of a Taylor series in `f64` on random bivectors of seven
  algebras, no NaN (log6d.md §12).

## ADR-036: Kind tables: casts, grade parts, and binding a smaller kind
*Status: accepted, implemented (`gax_core::cast::{Cast, SubKind, GradePart}`, emitted per
algebra; `Of` accepts sub-kinds; `slots::MAX_SLOTS` = 12).*

* **The problem.** numga's types are arbitrary sets of blades, so it projects onto any subspace
  (`select_grade`, `cast`) and binds a vector into a slot of the full multivector by embedding it.
  gax had `From` between kinds whose blades nest, but no projection, no grade part, and binding
  required the slot's exact kind.
* **Not a `Multivector` trait.** A trait on values ("anything that converts to the full
  multivector") would route every bind through the largest kind and lose the zeros. The relation
  that matters is between kinds, and kinds are a closed family per algebra, so the generator
  emits it as tables: `Cast<B> for A` lists the blades `A` shares with `B` (positions and
  orientation), `SubKind<B> for A` marks `A ⊆ B`, and `GradePart<G> for A` names the declared kind
  holding `A`'s grade-`G` part (a kind of exactly that grade where one is declared). `cast`,
  `grade` and binding are loops over these constant tables; nothing is searched at run time.
* **Binding.** `Of<X>` requires `X::Kind: SubKind<Head>` instead of `X::Kind = Head`. For the
  slot's own kind the table is the identity, decided in a `const` block, and the code is the
  previous contraction unchanged (checked: same arithmetic, same timings, 21.8 ns for a CGA3D
  even-versor slot). A smaller kind is first placed in the slot's layout. Composing a smaller
  kind's slot into a larger one narrows the slot (`act.of(Rotor::slot())`).
* **What stays exact.** A product's result is still the smallest declared kind holding its
  support (ADR-007's zeros live in the code, not the type); declaring a kind gives a set of
  blades a type of its own. Exact result types per expression would need kinds as const
  bitmasks with computed result types (`generic_const_exprs`, unstable).
* **More slots.** Slot lists go up to 12 (was 8; Rust has no variadic generics, so tuples are
  expanded by macros). A dense extensor has the product of its slots' sizes per output
  coefficient, so the practical limit is that product, not the count.
* **Laws** (law M, every standard algebra, exact): a cast is the projection by blade name and
  orientation (computed independently from the blade names), on values and maps; a sub-kind's
  round trip is the identity and equals the generated `From`; binding a sub-kind equals binding
  its embedding, and narrowing a slot composes; a grade part is the value with its other grades
  zeroed. Compile-fail tests cover a cast with no shared blade, a missing grade, and a value
  that does not fit a slot.

## ADR-037: The inverse of any kind, by Shirokov's method
*Status: accepted, implemented (`emit_inverse_general`; `Algebra::signature`).*

* **The problem.** `inverse()` existed only where a kind's `x ~x` is a Study number (ADR-019),
  so CGA's and CSTA's `Even`, every `Multivector`, and most mixed-grade kinds had none.
* **The method.** Shirokov (2021): the Faddeev–LeVerrier recursion on left multiplication,
  `U₁ = x`, `Cₖ = (N/k) ⟨Uₖ⟩₀`, `Uₖ₊₁ = x (Uₖ − Cₖ)`, and `x⁻¹ = (U_{N−1} − C_{N−1}) / C_N`.
  It needs only products and scalar parts, and stays in the smallest kind closed under the
  product (the inverse is a polynomial in `x`). `x` is scaled to its largest coefficient first,
  so the scalars stay near 1.
* **The degree, and null directions.** The recursion needs a faithful representation whose
  trace is its dimension times the scalar part: for `R(p, q)` both half-spinor modules,
  `N = 2^⌈(p+q)/2⌉`. With `r` null directions Shirokov's degree `2^⌈n/2⌉` (counting them) is
  not always enough: checked exactly on random values, it holds for PGA2D, PGA3D and STAP but
  fails for `R(2,0,2)`, which needs 8, not 4. `2^r` times the non-degenerate degree always
  suffices (the Grassmann algebra acting on itself), but there left multiplication has repeated
  eigenvalues in Jordan blocks, which cost the recursion every digit for 5 to 9% of random values
  in 7D and 8D PGA (degree 32). So `x` is split instead: `x = a + n` with `a` free of null directions and `n`
  nilpotent (`(a⁻¹ n)^(r+1) = 0`, a null direction squaring to zero), the recursion runs on `a`
  at degree `2^⌈(p+q)/2⌉`, and `x⁻¹ = Σₖ (−a⁻¹ n)ᵏ a⁻¹` for `k ≤ r` is exact. (Where the null
  directions are not basis vectors the full degree is used.) The signature comes from the
  metric by Sylvester's law of inertia over the rationals (CGA's null basis included).
* **Only where something is invertible.** A kind whose values are all nilpotent (a degenerate
  pseudoscalar) gets no method: the generator evaluates `C_N` at random points modulo
  `2⁶¹ − 1`, and a nonzero residue proves the polynomial nonzero.
* **Refinement.** The recursion still loses digits as its degree grows (`10⁻⁶` to `10⁻⁴` at
  degree 32, 9D), so Newton–Schulz steps `y ← y (2 − x y)` follow, each squaring the residual:
  one up to degree 16, two at 32.
* **Accuracy and cost.** Within `10⁻⁹` times the condition `‖x‖ ‖x⁻¹‖` on random values in every
  standard algebra (law N), and within `4·10⁻¹¹` on 200 random even values in each 7D to 9D test
  algebra. PGA3D's `Multivector` takes 0.36 µs (degree 4, 7 products of 16 coefficients in all),
  CGA3D's `Even` 0.43 µs and `Multivector` 2.2 µs, CSTA's `Even` 2.2 µs and `Multivector` 14 µs
  (f64, Ryzen 7 5800X).
* **Not done.** WGSL modules keep their closed-form inverses only.

## ADR-038: Least squares and the pseudo-inverse on maps
*Status: accepted, implemented (`gax_core::linalg::{orthogonalize, pinv_weights, pinv_apply}`,
`gax_core::extensor::{LeastSquares, PseudoInverse}`).*

* **The problem.** `solve` and `inverse` need square, regular maps. numga has `pinv` and `lstsq`
  on maps and forms, including solving for one slot of a multi-slot map.
* **One algorithm for every shape.** One-sided (Hestenes) Jacobi on the columns, as `svd`
  already did for square maps: it works for tall and wide matrices alike, is accurate, and with
  a fixed number of sweeps branch free. The columns are an extensor's coefficient arrays (the
  `Column` trait), so a map with several slots is never flattened into one array (which would
  need `generic_const_exprs` for its size).
* **Semantics as numga's and NumPy's.** Coefficient norms, not the algebra's metric; singular
  values at most `rcond` times the largest count as zero, by default machine epsilon times the
  larger dimension (`numpy.linalg.lstsq`); `pinv_with`/`lstsq_with` take another. A one-slot
  map's right-hand side may have slots (kept) and be of a smaller kind (embedded, ADR-036); a
  multi-slot map's right-hand side has exactly the remaining slots, and the solution is a value
  of the first slot's kind (`at::<I>()` for another slot).
* **Checks.** The four Penrose conditions on random, rank-deficient and badly scaled square,
  tall and wide maps (`support/solver_checks.rs`, shared with the `solve` fuzz target), per-lane
  agreement with the scalar path, and on every SIMD level. The fuzz target found that a summed
  convergence test stops too early when singular values spread from `10⁶` to `10⁻²` (large
  columns hide a small pair that is not yet orthogonal; `A⁺ A` was off by `10⁻³`): each pair is
  now tested against its own lengths, and the input is a regression test. It later found that rotating such a pair does harm: two orthogonal columns of equal length were turned by an eighth of a turn every sweep, however small their dot product, which on a rank-deficient map undid the progress against longer columns parallel to them; singular values that should be zero only halved per sweep and ended at `2·10⁻⁵` of the largest. Pairs already orthogonal are no longer rotated (as in LAPACK's `dgesvj`), in the least squares and in `svd`, whose convergence test is now the same per-pair one. Cost: 0.93 µs for the pseudo-inverse of a 6 × 4 map (Jacobi sweeps until every column pair is orthogonal), against 0.17 µs for LU on a 6 × 6 map; a map whose columns are already orthogonal stops after the first convergence test.

## ADR-039: Dual numbers for derivatives
*Status: accepted, implemented (`gax_core::dual`).*

* **The problem.** numga differentiates through JAX. gax had no derivatives, though every
  kernel is generic over its coefficient type.
* **Forward mode as a coefficient.** `Dual<T, N>` carries `N` derivatives; it implements `Coef`
  and `Real`, so products, sandwiches, maps, solvers, `exp` and `log` (the 6D–9D closed forms
  included) run on it unchanged. `derivative`, `gradient` and `jacobian` set up the variables
  (amended: the typed derivatives of ADR-043 take the names `gradient` and `jacobian`; the
  array forms are `gradient_array` and `jacobian_array`, and `Dual<T, N>` is `Jet<T, Params<N>>`).
  Forward mode suits gax's sizes: a motor has 8 coefficients, and the costs scale with the
  number of inputs, which is small for rigid motions.
* **Selects and zero tangents.** `select_lt` chooses on the values and carries the chosen
  derivatives, so branch-free piecewise code differentiates the piece it uses. A derivative that
  is exactly zero stays zero through a function singular at the value: the closed forms compute a
  rotation's angle as `√(−B²)`, whose derivative is infinite at `B = 0` while its input's tangent
  is zero there; plain forward mode gives `0 · ∞ = NaN` for the (smooth) `exp` at zero.
* **Exactness.** `Dual<Fp, N>` differentiates polynomial kernels exactly (the product rule
  holds coefficient for coefficient). `Dual<f64x4, N>` differentiates four problems per lane.
* **Cost.** A unit-motor sandwich of a point with six derivatives takes 77 ns (12 ns in `f64`); the exponential of a line with its full 8 × 6 Jacobian 88 ns (16 ns): about `N + 1` times the arithmetic, as forward mode costs.

## ADR-040: Determinism per value: `Strict<T>`
*Status: accepted, implemented (`gax_core::strict`). Refines ADR-027.*

* **The problem.** The `deterministic` feature (ADR-027) makes every `f32` and `f64` computation
  in the build deterministic. Cargo features are additive across the dependency graph, so a
  program cannot keep a deterministic simulation and a fused renderer side by side, and one
  dependency turning the feature on changes every other user's results.
* **Not a second crate.** A `gax-deterministic` with its own generated types would duplicate
  every algebra, and its values would not mix with `gax`'s.
* **A coefficient type.** Everything is generic over the coefficient, as `Dual` (ADR-039)
  already uses: `Strict<T>` wraps `f32`, `f64` or a lane type, never fuses a multiply-add, and
  takes its elementary functions from `StrictElementary`, pure Rust per number type
  (`gax::math` for `f32`, its vectorized twin for the `f32` SIMD lanes, `libm` for `f64`, lane by
  lane). The batch kernels get `Strict` lanes from each level's, so `batch::map` and the batch
  sandwiches run on `Strict` data at full width. `repr(transparent)`, with `wrap`/`unwrap` for
  whole values and maps.
* **The feature stays,** for programs that want everything deterministic without changing a
  type; it and `Strict` compute the same bits (tested).
* **Found on the way.** The batch lanes built `exp` from `sinh` and `cosh` while the scalars
  called `gax::math::exp`: with the feature, kernels calling `exp` directly differed between
  scalar and SIMD in the last bits. Every lane type's `exp` is now its scalar's.

## ADR-041: Mass properties as one form (`Moments`)
*Status: accepted, implemented (`gax::pga3d::Moments`, `gax::pga2d::Moments`).*

* **The source.** De Keninck, Roelfs, Dorst and Eelbode (*Clean up your Mesh! Part 1*, 2025)
  write a simplex as a join of its vertices and a mesh as a sum, and get size and centre of mass
  from the Euclidean and ideal norms of joins with an apex. For the inertia they leave PGA: a
  frame of three vectors, diagonalized by Jacobi rotations of their own.
* **One form.** The second moments are a bilinear form on planes,
  `M(P, Q) = ∫ (P & x)(Q & x) dV`, a `Scalar<(Plane, Plane)>`. It holds the zeroth and first
  moments too (a point's pairing with the plane at infinity is its weight), so volume, centre of
  mass and inertia are its pairings with four fixed planes, and the type is a plain extensor:
  the moments of parts add, and a motion `m` moves them by composing both slots with
  `m << Plane::slot()`.
* **Exact from the boundary.** Over a simplex, the integral of a product of linear functions is
  `V/((k+1)(k+2)) (Σᵢ f(vᵢ) g(vᵢ) + f(Σ vᵢ) g(Σ vᵢ))`, so each cone from the apex to a boundary
  triangle contributes a sum of dyads `(P & x)(Q & x)` of its vertices. Written once
  (`simplex_dyads`) for 2D and 3D; only the joins (two points or three) are per algebra. The
  apex is arbitrary for a closed boundary, and closes a boundary cut by a plane through it.
* **The principal frame** comes from the existing symmetric eigensolver, then a rotation from the
  eigenvector frame (Shepperd's quaternion, then axis and angle into `Motor::rotation_about`),
  into `PrincipalInertia` and the rigid-body dynamics.
* **Checks.** Boxes, the unit tetrahedron and a triangulated sphere against closed forms; the
  apex's independence; additivity; equivariance (`moved` against moving the mesh); a cut mesh;
  the frame diagonalizing the inertia at half turns; polygons against the shoelace formula and
  known polar moments; `f32`.

## ADR-042: Complex coefficients and general eigenvalues
*Status: accepted, implemented (`gax::Complex`, `SquareMap::{eig, eigvals, eigh}`, `map_coefs`).*

* **The need.** Porting numga's examples, nine of them needed eigenvalues of maps that are not
  symmetric (rotations, boosts, stress-energy tensors, generalized problems against singular
  metrics) or complex numbers outright (the complex transversals of four lines, spin groups'
  eigenvalues `±i`); each wrote its own solver.
* **`Complex<T>` is a `Coef`, not a `Real`.** The generated products need only a ring, so
  complex multivectors and maps work unchanged; what needs an ordering (norms, solvers,
  `exp`) stays real, and `Complex` has its own `sqrt`, `exp`, `ln` and division.
* **`eigvals`** reduces the coefficient matrix to Hessenberg form by Householder reflections
  and runs the double-shift QR iteration with EISPACK's exceptional shifts (`hqr`, as in JAMA);
  eigenvalues come sorted, conjugate pairs adjacent. **`eig`** adds an eigenvector per
  eigenvalue by inverse iteration on `A − λI` with complex Gaussian elimination, returned as a
  value of the input kind with complex coefficients. Unlike the symmetric solvers they branch
  on the data, so they are for scalar coefficients, not SIMD lanes.
* **`eigh` on a map** takes the coefficient matrix as symmetric: numga's semantics, for maps
  self-adjoint under the coefficient inner product. A map self-adjoint under another metric is
  paired with it as a form first (`Form::eigh`), as before.
* **`map_coefs`** (on `Extensor`) converts the coefficients of a value or map, to `Complex`,
  `Dual` or `f32`; `Strict`'s wrapping was the private version of it.
* **Checks.** Rotations give `e^{±iθ}` and 1, boosts `e^{±φ}` and 1, and 200 random 6×6 maps
  satisfy `A v = λ v` with their eigenvalues multiplying to the determinant and adding up to the
  trace.

---

## ADR-043: Typed derivatives through jets over a kind
*Status: accepted, implemented (`gax_core::dual`). Amends ADR-039.*

* **The problem.** `jacobian` returned `([T; M], [[T; N]; M])`: plain arrays, where numga returns
  extensors. The gradient of a scalar function of `A` is the form `Scalar <- (A,)`, the
  Jacobian of `f: A -> B` the map `B <- (A,)`, the Hessian the form `Scalar <- (A, A)`, and a
  Newton step is `hessian.solve(gradient)`. The obstacle was `Dual<T, N>`'s const `N`: a
  function generic over `A` needs `Dual<T, { A::N }>`, which takes `generic_const_exprs`
  (ADR-005 keeps gax on stable without it).
* **Options considered.**
  1. *A function per kind, generated.* Every kind of every algebra gets its own
     `jacobian`/`gradient`/`hessian`, with `N` written out. More generated code and compile
     time for every algebra, and generic code over the kind would still have no single
     function to call.
  2. *A GAT on `Kind` for its dual type* (`type Dual<T>: Real` = `Dual<T, 4>` for `Point`). It
     works, but changes the trait every generated kind implements, for one feature, and the
     derivatives arrive as `[T; N]` that must be copied into kind arrays.
  3. *Run `f` once on the slot-generic `A::slot()`.* The derivative of a linear `f` is `f`
     itself on the slot, but a nonlinear `f` is not one map: `x * x` on a slotted `x` has two
     slots, `x * x * x` three, and their sum does not type-check. It covers linear maps only,
     which need no derivative.
  4. **Chosen: index the derivatives by a set of directions, not a count.**
     `Jet<T, D>` holds `re: T` and `du: D::Arr<T>`, for `D: Directions`. Every kind is a
     direction set, with its own coefficient array (`Kind::Arr`, which exists already), so
     `Jet<T, A>` carries one derivative per coefficient of `A` with no const arithmetic.
     `Params<N>` is the direction set of `N` loose parameters, `[X; N]`, and
     `Dual<T, N>` is now an alias for `Jet<T, Params<N>>`: one implementation of the
     arithmetic, and the existing code with `Dual` unchanged.
* **The typed functions.**
  * `jacobian(f, x)` evaluates `f` once at `variables(x)` (each coefficient its own
    direction) and reads `Df` off the coefficients. The derivative's coefficients for output
    `o` and step direction `i` are `y.c[o].du[i]`, which is the storage of `B <- (A,)` as it
    stands (output first). A map-valued `f`, `B <- (S…)`, gets `A`'s slot after its own, as in
    numga's `derivative`.
  * `gradient(f, x)` returns the form `Scalar <- (A,)` (of `A`'s algebra), and accepts a
    coefficient or a scalar-kind value from `f` (`IntoScalar`).
  * `hessian(f, x)` evaluates `f` once on jets of jets, `Jet<Jet<T, A>, A>`, and returns the
    value, the gradient and the form `Scalar <- (A, A)`. Nested forward mode costs
    `(1 + A::N)²` numbers per coefficient (49 for a twist); reverse mode would cost less, but
    gax's kinds are small and the nesting needs no new machinery.
  * The results are ordinary extensors: `of`, `solve`, `inverse`, `lstsq` and `eigh` take
    them. A Newton step is `x - hessian.solve(gradient)`.
* **Writing `f`.** `f` sees `A` with jet coefficients, so it is written generic over
  `T: Real` (the same function then serves values, gradients and Hessians), with constants
  lifted by `map_coefs(T::from_f64)`. Closures work where their argument type is inferred.
  The array forms are renamed `gradient_array` and `jacobian_array` (`derivative` of one
  variable is unchanged).
* **Checks.** `tests/derivatives.rs` compares every typed derivative with central
  differences, the gradient with `gradient_array` (identical numbers), the Hessian with the
  difference of the gradient, a Newton step on a quadratic with its exact minimizer, and the
  gradient, Hessian and Jacobian of `exp` with numga's `derivative` on JAX
  (`docs/research/experiments/numga_derivatives.py`, VGA3D, where numga's blade order and
  orientation are gax's).

## ADR-044: Structured maps beside dense extensors (`LinearMap`)
*Status: accepted (2026-10-13), implemented for `pga3d::PrincipalInertia` and
`PrincipalMobility`.*

* **The problem.** numga's `PrincipalInertiaPGA3` is a `Bivector <- Bivector` stored as four
  numbers, with a fast apply and a fast inverse; it subclasses `Extensor`, so generic code takes
  it as an ordinary map and every other operation rebuilds the dense 6 × 6 on demand. gax's
  `pga3d::PrincipalInertia` had `of`, `inverse_of` and `to_map()`, but it was a separate struct:
  composing, binding and solving needed `to_map()` first. It cannot implement `Extensor`, whose
  `coeffs(&self)` lends out stored dense coefficients that a compact struct does not have, and
  whose `from_coeffs` builds one from any dense coefficients.
* **Options.**
  1. *`Extensor` with its coefficients by value*, and structured maps as `Extensor`s. Every
     blanket method (`solve`, `eigh`, `lstsq`, binding) would accept them through the dense
     form, but `from_coeffs` would have to leave the trait, and no fast path could be added:
     the map methods are blanket impls over `Extensor`, and stable Rust has no specialization.
     Every generated type would change its core trait, and every use of a large map's
     coefficients would copy them in debug builds.
  2. *A representation enum inside the generated types* (dense or structured, chosen at run
     time). Every map pays a branch and the size of its largest variant; it defeats the
     straight-line kernels (ADR-006).
  3. **Chosen: a second trait beside `Extensor`.** `Extensor` stays the dense storage that every
     generated type implements, unchanged. `map::LinearMap` is any representation: kind, slots,
     coefficient type, and `to_dense()`, the dense coefficients by value. Every `Extensor`
     implements it by a blanket impl (`to_dense` is a copy). A structured type implements it
     itself. This is coherent because the structured type is not an `Extensor`. The blanket impl
     in gax-core and the impl for a gax type do not overlap, which a two-crate experiment
     confirmed.
* **Fast paths without specialization.** `map::SquareLinearMap` (`apply`, `solve`, `inverse`,
  with an associated `Inverse` representation) is what generic code over square maps is
  written against. Dense maps implement it through `SquareMap` (LU), and a structured map
  implements it with its own paths. Neither overrides the other: they are different types, so
  each has its own impl, and the choice is made at compile time.
* **Binding.** `Of<X>` now takes any `X: LinearMap` and binds its dense form, so a dense map
  composes with a structured one (`m.of(inertia)`), and forms bind it (`pairing.of(inertia)`).
  For a dense `X` the dense form is the value itself, and the release code is unchanged
  (below). A structured map that is the *outer* map composes by its own `Of` impl, column by
  column: `inertia.of(m)` scales and permutes `m`'s columns and never builds the 6 × 6.
* **The spike.**
  * `PrincipalInertia` (mass and three moments) and `PrincipalMobility`, its inverse in the same
    four numbers, implement `LinearMap`, `SquareLinearMap` and `Of`.
  * `of` and `inverse_of` take maps as well as values.
  * `tests/structured_maps.rs` checks against the dense form:
    * composition either way round;
    * binding into forms;
    * the energy form;
    * solve and inverse;
    * one function written against `SquareLinearMap`, called with either representation.
* **Scope, decided after the spike.**
  * `SquareLinearMap` stays at `apply`, `solve` and `inverse`: the operations where a
    representation can be faster than its dense form. The rest (`eigh`, `svd`, `lstsq`, `det`)
    goes through `to_dense()`, as numga rebuilds the dense map for everything but apply and
    inverse. Generic code with concrete kinds can call them on `m.to_dense()` with no extra
    bound.
  * Operators stay dense-only. Products are generated per pair of dense kinds; an impl per
    product per structured type, or a blanket impl over `LinearMap` that would collide with the
    generated ones, costs more than `.to_dense()` at the call site. The products' error note
    now names `.to_dense()`.
  * `motions::Motions::Inertia` stays a dense `Line <- Line`: a general inertia, about axes that
    are not principal, has all 36 numbers.
  * Concrete signatures: a function that takes `Line<(Line,), T>` still takes only the dense
    type. Rust has no subclassing, so "accepted as an ordinary map" means accepted by code
    written against `LinearMap` and `SquareLinearMap`. These are exported at the crate root.
* **Measurements** (rustc 1.99.0, against the commit before the spike):
  * *Release code of dense maps is unchanged.* The `#[inline(never)]` probes in `gax-bench`
    (`-C target-cpu=native`) have the same instruction counts before and after:
    | probe | instructions |
    |---|---|
    | `Line <- Line` bound to a value | 81 |
    | two such maps composed | 77, with its two callees |
    | a form bound with a map | 280 |
    | `solve` | 423 |
    | point map applied | 37 |
    | motor sandwich | 52 |
    | point map built | 115 |
  * *Debug build time is unchanged.* Builds of `gax` alone, per algebra, interleaved base and
    spike, three of each, have medians within the noise of one another:
    | algebra | base | spike |
    |---|---|---|
    | VGA2D | 0.57 s | 0.55 s |
    | PGA3D | 3.25 s | 3.27 s |
    | CGA3D | 7.06 s | 6.98 s |
    | CSTA | 12.43 s | 12.15 s |

    A first, sequential run had the spike 0.2–0.8 s slower; it ran while the machine was still
    loaded from the release build before it (load average 6.8), and the interleaved runs do
    not reproduce it.
  * *Compile errors.* The eleven existing compile-fail messages are byte for byte the same.
    * A structured map bound to a slot of the wrong kind gets the same message as a dense
      one, naming the map: "a `Line` does not fit a slot of kind `Point`, required for
      `Point<(Point,)>` to implement `Of<PrincipalInertia<f64>>`"
      (`structured_wrong_slot`).
    * A structured map in a product gets the generic "no regressive product (`&`) of
      `Line<(Line,)>` and `PrincipalInertia`", whose note now also names `.to_dense()`
      (`structured_operator`).

## ADR-045: Fields over a fixed number of sites, as kinds
*Status: accepted, implemented (`gax_core::sites`, `docs/fields.md`, `tests/sites.rs`).*

* **The problem.** numga's fields put the sites in the type, `vector[4]`, and a field map
  `vector[4] <- vector[4]` couples them: binding sums over the paired sites, composition over
  the shared ones, and `solve` solves the whole coupled block system. A fixed count fits Rust
  as a const generic, `Sites<K, N>`, stored nested, `[K::Arr<X>; N]`, with no arithmetic on
  `N` in any type. The snag is `Kind::Arr<X>: AsRef<[X]>`: every solver, binding and cast
  reads coefficients through a flat slice, and a flat `[X; K::N * N]` would need
  `generic_const_exprs` (ADR-005).
* **Options, measured.**
  1. *Relax the bound* (`Arr<X>: Elem` only, a flat index through methods). Removing it breaks
     129 places in gax-core alone: `extensor.rs` (the solvers, 124 with `linalg.rs`'s
     `Columns`), `slots.rs` 13, `bind.rs` 4, `dual.rs` 8, `trace.rs` 3, `fill.rs` 2,
     `cast.rs` 2. Each would become an index method call. That is mechanical, but it touches
     every algorithm, and gax would then compile and test only fields through those methods.
  2. *A separate trait beside `Kind`.* Nothing existing breaks, but a field is then not a
     kind. It cannot fill a slot, so `Vector<(Sites<Vector, 4>,)>` does not exist, and field
     maps would need their own types and every map method again: binding, composition,
     solve, eigenproblems.
  3. **Recommended: a field is a kind, with a flat view of its nested array.** `Sites<K, N>`
     implements `Kind` with `N = K::N * N` (an associated const, which needs no const
     generic arithmetic) and `Arr<X> = SiteArr<K, X, N>`, a wrapper around
     `[K::Arr<X>; N]`. The wrapper implements `AsRef<[X]>` by viewing its `N` arrays as one
     slice. That is sound when `K::Arr<X>` is exactly `[X; K::N]`, which an `unsafe trait
     FlatKind` states and the generator emits for its kinds (arrays have no padding between
     elements). The solvers' `SquareArr` gets one impl for `SiteArr<K, SiteArr<K, T, N>, N>`,
     square without naming `K::N * N`.
* **Built as recommended (option 3), and nothing existing changed.**
  * `Sites<K, N>` is a kind, `SiteArr<K, X, N>` its array, `SiteField<K, N, S, T>` its
    extensor. The generator emits `unsafe impl FlatKind` for every kind (its `Arr<X>` is
    `[X; N]`). The flat view is the module's one `unsafe` block; a unit test of it runs under
    miri in CI.
  * A field kind fills slots: `SiteField<Vector, 4, (Sites<Vector, 4>,)>` is a field map. `of`
    binds and composes over the sites through the generic `Of`, and `solve`, `inverse`, `det`,
    `eigh` and `svd` come from the `SquareMap` blanket through one `SquareArr` impl. On
    numga's bead string they agree with the sparse map's `solve_direct` and `eigh` to 10⁻¹⁴.
  * A field over four sites in a slot of `Sites<K, 3>` does not compile, with the binding's own
    message (`compile_fail/sites_wrong_count.rs`).
  * `Cast` of a field kind to itself slices a static identity table, which bounds a field
    kind at 4096 coefficients. That is no loss: the dense block solvers are for small systems,
    and larger fields belong to ADR-046's sparse maps (`from_field`, `to_field` and
    `from_sparse` convert).
* **The products, site by site.** Each of the 11 products has four blanket impls in gax-core,
  none generated: field with value, value with field, unit versor with field
  (`turn >> positions`), and field with field over the same `N`. They never overlap because a
  field kind is not `FlatKind`, and the generated impls are untouched.
  * The first form of value-with-field, `impl<L: Gp<K::Mv<S, T>>> Gp<SiteField<…>> for L`,
    broke existing code: any `x.gp(c)` with `c`'s type not yet inferred (generic `T`
    coefficients in `extras.rs`) made the compiler try `L: Gp<SiteField<?…>>`, then
    `L: Gp<?K::Mv<…>>` with `?K` unknown, recursing to the overflow limit.
  * The fix asks the bound of the right operand: `K::Mv<S, T>: RightOf<L, GpOp>`, implemented
    for every value `X` of a flat kind with `L: Gp<X>`. With `X` unknown the compiler finds
    the goal ambiguous and waits, instead of recursing.
  * The markers are `GpOp`, `WedgeOp` and so on. Markers named `Gp`, `Wedge`, … made rustc
    print every product trait by its full path in unrelated errors, which the compile-fail
    tests caught.
  * `Unit`'s and `Prepared`'s `>>`/`<<` forwarding now names its trait fully
    (`<Self as Transform<R>>::transform`) for the same reason.

## ADR-046: Fields over a run-time number of sites, and sparse field maps
*Status: accepted, implemented (`gax_core::field`, `docs/fields.md`).*

* **The problem.** Meshes have their site counts at run time, and their couplings are sparse: a
  vertex feels its edges. numga's `SparseExtensor` stores typed cells with row and column
  indices; `~ends * ends` is a mesh Laplacian. gax had only the batch side (`Soa`, slice
  kernels), with no sites in any type and nothing that couples them.
* **Types.**
  * `Field<M>`: a value (or map, or form) of type `M` at each site, in a `Vec`.
    * Site by site: `map`, `zip_with`, and `+`, `-` and unary `-` on owned and borrowed fields.
    * Over the sites: `sum`, `mean`, and `dot`, the coefficient inner product.
  * `SparseMap<C>`: cells of type `C`, each with a column, stored by row (compressed sparse
    rows, the order within a row kept), with a shape `(output sites, input sites)`. Repeated
    couplings add.
* **Operations, after numga.**
  * Multivector cells multiply:
    * `&ends * &positions`, each cell with the value at its column, summed at the rows;
    * `&ends.reverse() * &ends`, the cells along every path through the shared sites, summed
      per pair of sites;
    * `&cells * Vector::slot()`, which turns the cells into maps;
    * `&a + &b`, which adds couplings.
  * Map cells:
    * `apply` and `compose` go through `Of`, so the cell type is checked as binding checks it;
    * `transpose` runs the couplings back with the cells transposed: the adjoint under the
      fields' coefficient inner product.
* **Checks.**
  * The cell type is checked at compile time. Map cells `Point <- Point` applied to a field of
    lines fail with the binding's own message.
  * The site counts are checked at run time, with both counts in the message: "a field map with
    4 input sites applied to a field over 3 sites".
* **Solving.** Two methods, for two kinds of system.
  * `solve` is conjugate gradients with a diagonal (Jacobi) preconditioner, iterated to a
    relative residual of `16 ε`. CG is the right method for the symmetric positive definite
    couplings of physics (stiffness, mass, anchored Laplacians): it needs only the product and
    no more memory than the map. If it fails, because it meets non-positive curvature or its
    residual stays above `√ε`, it panics with a message that names `solve_direct`. A silent
    wrong answer would be worse.
  * `cg(b, tolerance, max_iterations)` returns the iterate with its iterations, residual and
    whether it converged.
  * `factor` is a sparse LU of the block matrix, and `solve_direct` is `factor` followed by a
    solve. It covers every nonsingular map: non-symmetric couplings, indefinite ones, and
    saddle-point systems of constraints, where CG fails.
    * The method is the left-looking LU of Gilbert and Peierls, as in Davis's CSparse
      (`cs_lu`). Each column comes from a sparse triangular solve whose pattern a depth-first
      search finds, so the work follows the arithmetic.
    * The columns are taken in a minimum-degree order of the sites: one at a time, the site
      with the fewest neighbours left in the elimination graph, its neighbours then joined
      into a clique. It is exact minimum degree on the explicit graph, which is fine for the
      site graphs of meshes. On a 64 × 64 grid of vectors it leaves 0.42 M stored entries
      against 1.08 M for a reverse Cuthill–McKee order (banded), and factors in about half the
      time; the first version used RCM.
    * The rows are pivoted by threshold partial pivoting. The diagonal is kept while it is
      within a factor of 10 of the column's largest candidate, as in UMFPACK.
    * A column with no nonzero pivot is reported as `Err(Singular { site, blade })`.
    * The factors (`SparseLu`) solve again for each right-hand side.
    * Measured (`f64`):
      * on the string of 1024 sites, factor and solve take 601 µs against CG's 467 µs, and a
        solve with the factors 18 µs;
      * on a 64 × 64 grid of points (16384 unknowns), factor and solve take 53 ms against CG's
        3.9 ms, and a solve with the factors 0.24 ms.
      * A factorization pays after about two solves on a chain and about 14 on a grid.
  * Considered and left out:
    * Approximate minimum degree (AMD) with quotient graphs scales to millions of sites; the
      explicit elimination graph is simpler and fast on meshes up to about 10⁵ sites.
    * A supernodal or multifrontal factorization pays from about 10⁵ unknowns.
  * `lstsq` is LSQR (Paige and Saunders), which converges from zero to the least-norm
    least-squares solution, for maps of any shape, iterating with the map and its transpose:
    numga's `lsqr` with its gauge left at zero. `lsqr` reports iterations and residual.
  * `eigh(metric, count)` gives the `count` eigenpairs nearest zero of `A x = λ M x`, after
    numga's `eigsh(…, sigma = −√ε · scale)`:
    * The search space is grown by block Lanczos on `(A − σM)⁻¹ M`, with one sparse LU of
      `A − σM` and full reorthogonalization in the metric.
    * The pairs are taken from `A` itself on the space (Rayleigh–Ritz on `Qᵀ A Q`, which needs
      no solves), and the space grows until each pair's backward error, its true residual
      `‖A x − λ M x‖` relative to `‖A‖ + |λ| ‖M‖` (∞-norms), is at `ε^¾`. It also stops at
      `√ε` once the residual stops improving: it has a floor of rounding near `10⁵ ε` on small
      dense spectra. (The first version divided the residual by `1 + |λ|` and compared it with
      `ε^¾` times the pencil's scale, scaling twice: a girder of stiffness `10¹¹` stopped with
      its eighth mode `5·10⁻⁴` off. The backward error does not change when the pencil is
      scaled.)
    * (ADR-056 amends the shifts, the last step and the blocks below: no move on the first
      check, bounds in `M⁻¹`, moves taken back; block inverse iteration instead of the last
      Lanczos step; blocks of `count + 2`.)
    * A converged eigenvector's error is its residual over the gap to the next eigenvalue,
      which is a small part of the scale on a fine mesh: `(π/n)²` above a free chain's rigid
      shift. So the converged pairs get one more step of inverse iteration, their own images
      `(A − σM)⁻¹ M x` added to the space, and Rayleigh–Ritz once more. On a free chain of 400
      sites, the first wave's distance from its exact eigenspace fell from 1.5·10⁻¹¹ to
      1.1·10⁻¹², for `count` more solves with the factors in hand. (Found by the
      spin-transformations port, which needs the constant field to 10⁻¹¹.)
    * An indefinite pencil (a Hamiltonian, whose levels nearest zero lie around its gap) needs
      the pairs chosen differently. Rayleigh–Ritz with `A` is reliable only at the ends of a
      spectrum; inside it, it finds spurious values near zero, mixtures of eigenvectors on both
      sides, with residuals near 1. The Kane–Mele port's 32 levels of a 620-unknown flake grew
      the space to nearly all of it. Once the space shows a negative Ritz value (and, by
      interlacing, it then stays indefinite), the pairs are chosen on the inverted operator
      `Qᵀ M (A − σM)⁻¹ M Q`, assembled from the images the Lanczos steps take anyway, where the
      wanted values are the largest. Rayleigh–Ritz with `A` on the chosen vectors' span then
      gives the values.
    * A pencil with a null space (a free mesh's rigid motions, a field's constants) is chosen on
      the inverted operator too, as ARPACK's shift-invert mode does. Rayleigh–Ritz with `A` sees
      a vector through its Rayleigh quotient, which is quadratic in the error: a null vector
      polluted at `10⁻⁸` has a quotient near `10⁻¹⁶`, rounding's own size, so `A` cannot tell
      it from an exact one, and the search stalls there. On the inverted operator a null vector
      stands out by `1/σ`. The spin-transformations port measured it: its constant field (an
      exact null space, 4-fold, with the next eigenvalue only `2.5·10⁻⁵` of the energy's scale
      above it) came back `3·10⁻⁹` off with `A`'s choice, `2·10⁻¹⁴` with the inverted operator's;
      numga asks for `10⁻¹¹`. The switch is made once the space shows a Ritz value zero to
      rounding (within `√ε` of the largest).
    * On the inverted operator each candidate's eigenvalue is estimated as `σ + 1/θ`, and the
      candidates nearest zero are chosen. Choosing the largest `θ` instead chooses the nearest to
      the *shift*, which is the same only while the shift is at zero: past a re-shift on a
      spectrum that seemed to start above zero, it picked the bulk modes just above the shift
      over the Kitaev wire's Majorana pairs at `10⁻¹⁴` below it.
    * Tried and dropped: a tolerance option for the backward error (`EighOptions`). Its only
      motivation was the spin-transformations gap, which was the choice of vectors above, not
      the stopping test; with the choice fixed, even a loose tolerance gives eigenvectors to
      `10⁻¹³` on a free chain. Iteratively refined solves in the last inverse-iteration step did
      not help either: the solves were not what limited the vectors.
    * The shift is scaled by the pencil's ∞-norms (the largest absolute row sums, which bound
      the spectral radii), not by its diagonals: a Hamiltonian of hops alone has none, and its
      shift was zero, on a singular pencil.
    * Each check of the space costs a dense eigenproblem of its size, so the space is checked
      only after it has grown by a quarter since the last check. With these three changes the
      Kane–Mele port's tests went from 88 s to 11 s.
    * Why not the Lanczos recurrence's own estimates, as ARPACK uses: with a null space (a free
      mesh) the shift is within `√ε` of the spectrum, a solve's error in every other direction
      is the null space's amplified size times `ε κ`, and the recurrence's residual estimates
      then claim `10⁻¹²` where the true residuals are `10⁻⁵`. That was measured; the
      projection on `A` restores the precision to about `10⁻¹²`.
    * A spectrum that starts well above zero (an anchored mesh) makes the shift below zero a
      poor one: the wanted cluster's inverted values crowd together (1 and 0.9976 on a 64 × 64
      grid), and the space grows slowly. So once the Ritz values show the cluster, the shift
      moves to just below it (one spread below the lowest), and moves again whenever it can
      come at least twice as close. Each move costs one factorization; the space is kept,
      since the pairs come from the pencil whatever shift built it. On the anchored 64 × 64
      grid of points this took 12 modes from 57 s to 1.9 s.
    * The move waits for estimates it can trust: the estimates' error bound, the backward
      error times the pencil's scale at the value, counts in the spread (2026-10-19). A first
      estimate from a small space can be far above the cluster: Spot's spin transformation
      (11720 unknowns) estimated 8.3 for a lowest value of 0.0045 from its first ten vectors,
      moved there, and then grew its space to 240 vectors favouring the values around 8.3;
      with the bound, it moves after the second check and stops at 40 to 50 (2.2 s to 0.9 s a
      solve). The anchored grid and the icosphere's modes are unchanged, within the noise.
    * Nor does the shift move while the space is settling: when, at the last check's rate, the
      strict tolerance is two checks away. A move costs a factorization and the images of the
      whole space again, more than two checks of growth. Spot's solves then keep their first
      factorization and stop at 40 to 50 vectors (0.9 s to about 0.6 s a solve). A rate read from an
      untrustworthy first check can only delay a move by a check: the rule is asked again at
      the next one.
    * Single-vector Lanczos finds one vector per eigenspace, and a field map of isotropic
      cells repeats every value `K::N` times. The blocks have `2 K::N + 2` vectors, which also
      covers a doubling by a symmetry of the sites (a square grid); `eigh_block` takes
      more.
    * Measured: on a free 64 × 64 grid of vectors (12288 unknowns), 12 modes in 0.32 s and 30
      in 1.1 s; on an anchored grid of points (16384 unknowns), 12 modes in 1.9 s; residuals
      near `10⁻¹²`.
  * Not here: a sparse SVD, and a non-symmetric sparse eigensolver.
  * An earlier `solve_dense` (LU on the assembled dense block matrix) is replaced by
    `solve_direct`, which is exact on the same maps and sparse.
* **Derivatives with respect to a field** (with ADR-043's jets):
  * `field::gradient` evaluates the function once per site, with jets seeded on that site, and
    gives a field of forms `Scalar <- A`.
  * `field::hessian` evaluates it once per pair of sites, `n (n + 1) / 2` times on jets of
    jets, and gives a sparse map of form cells `Scalar <- (A, A)`. Blocks that come out exactly
    zero are not stored, so the coupling structure is found, not declared.
  * That cost suits small fields. For energies that are sums of local terms, the documented
    path is the chain rule through the sparse map `D` to the terms' arguments: the gradient
    `~D * g` and the Hessian `~D * diag(H) * D`, with ADR-043's `hessian` on each term.
  * Both paths match numga's `derivative` on the bead string exactly.
* **Storage: an array of structs.** A field map reads its input at the columns of its cells, an
  arbitrary order: in a `Vec` each read is one contiguous value, in a `Soa` one strided read
  per coefficient. `Soa` stays the layout of independent copies.
* **Batch kernels: sliced ELLPACK.** The spike's batch apply put lanes on couplings. It gathered
  each cell and each input, then scattered the products into the rows one by one, because rows
  repeat; it was slower than the scalar loop. `SparseMap::packed()` builds a
  `PackedSparseMap` once instead:
  * The rows go in slices of 16, each slice padded to its longest row. A slice's `j`-th
    couplings are stored coefficient by coefficient, 16 rows side by side, as `Soa` stores
    values.
  * A lane works on one row. Each cell coefficient is a vector load, only the values at the
    columns are gathered, and a row's sum stays in its lane, so the result is written once per
    row.
  * Padding couplings are masked by comparing `j` with the row's length, not multiplied by a
    zero cell, so a non-finite value at a padding column cannot leak into a row
    (`packed_padding_is_masked`).
  * `PackedSparseMap` has `apply` only. A packed `cg` and `solve` were built and measured, and
    then removed. In conjugate gradients the vector arithmetic weighs as much as the products,
    and with 4 `f64` lanes the gathers eat the gain: the packed solve was 15–22% slower in
    `f64` and even in `f32`. A fast path that is slower does not belong in the API. The CG's
    dot products use four accumulators instead of one chain, which made every solve about 30%
    faster.
  * Also tried and dropped (2026-10-13): reading the input coefficient by coefficient, so that a
    lane group whose columns are consecutive loads them with one vector load. Columns are
    consecutive in 100% of lane groups on the string and 95% on a naturally ordered grid, but
    the per-apply transpose of the input and the per-coupling check cost more than the loads
    save. `f32` slowed from 5.4 to 6.6 µs and `f64` from 8.2 to 12.1 µs on the string.
* **Performance** (`benches/batch.rs`, groups `fields`; rustc 1.99.0, idle machine): a string
  of 1024 sites.

  | | default target | `target-cpu=native` |
  |---|---|---|
  | `apply`, 3070 couplings, each its own PGA3D `Point <- Point` (`f32`): scalar loop | 7.04 µs | 7.98 µs |
  | the same, packed (sliced ELLPACK) | **5.44 µs** | **5.23 µs** |
  | the dense batch path: one map, `of_slice` over as many values | 2.85 µs | 2.94 µs |
  | one product of the string's stiffness (`f64`): scalar / packed | 8.30 / 8.51 µs | 7.83 / 8.89 µs |
  | `solve` the stiffness, `f64` (33 iterations) | 452 µs | 449 µs |
  | `solve` the stiffness, `f32` | 138 µs | 146 µs |

  The sparse map costs 1.9× the dense batch path per coupling. That is the cost of a distinct
  cell per coupling: the dense path loads its one matrix once. The spike's first batch form put
  lanes on couplings and scattered into the rows; it ran at 10.3 µs, slower than the scalar
  loop.
* **Not here.**
  * A sparse SVD and a non-symmetric sparse eigensolver.
  * Batch products for multivector cells. Through `&cells * K::slot()` they become map cells,
    which `packed()` takes.

## ADR-047: The multivector derivative, through reciprocal frames
*Status: accepted, implemented (`gax_core::calculus`, `docs/calculus.md`). Phase 10, M1.*

* **The problem.** Geometric calculus differentiates with respect to a multivector:
  `∂_X F = Σ_J e^J ∂_J F` over the blades `e_J` of `X`'s kind, with `e^J` the reciprocal blades
  (`e^J ∗ e_K = δ^J_K`, `∗` the scalar product). For a vector `x` it is the vector derivative
  `∇F = ∇·F + ∇∧F`, which holds the divergence and the curl and writes Maxwell's equations as
  `∇F = J`. gax's derivatives (ADR-043) are forms, `Scalar <- (A,)`, never elements of `A`, as in
  numga. Turning a form into an element takes the metric, so it must be explicit, and it is
  impossible where the metric is degenerate.
* **Reciprocal frames, generated.**
  * gax-gen computes, for each kind, the Gram matrix of its blades under the scalar product and
    inverts it exactly, in rationals. Off-diagonal metrics (CGA's `eo`, `ei`) and the metrics of
    `algebra!` declarations are covered the same way.
  * Where the matrix is invertible, the kind implements `Reciprocal`: a table `FRAME` of
    `(coefficient, numerator, denominator)` terms per reciprocal blade, which `reciprocal(i)`
    turns into the value `e^i` with `Coef::from_ratio` (exact on `Fp`). The impls carry
    `#[diagnostic::do_not_recommend]`, so the error does not list them: the list would depend
    on which algebras are enabled. Where it is singular, there is no impl, and `#[diagnostic::on_unimplemented]`
    says why: the kind holds a null direction (PGA's `e0`), so it has no reciprocal frame, and
    `gradient` gives the derivative as the form it is.
  * Every kind of VGA and STA has a reciprocal frame, and so does every kind of CGA and CSTA
    that holds `eo` and `e∞` together (one with only one of them has none). In PGA, no kind
    with `e0` in a blade has one (`Plane`, `Line`, `Point`), and `Rotor` does; STAP likewise.
* **The functions** (`gax_core::calculus`; they read the derivative off the jets, as `jacobian` does).
  * `nabla(f, x)` returns `f(x)` and `∂_X f = Σ_J e^J ∂_J f`, with `e^J` on the left (Hestenes).
    It is `jacobian` contracted with the frame. Its kind is that of `X * F`, which the products
    already give. Called on a vector kind it is `∇`; on any other kind with a frame it is the
    multivector derivative.
  * `divergence(f, x)` and `curl(f, x)`: the same contraction with `⌋` and with `^`. They are the
    two grade parts of `nabla` for vector `x`, and that is a law.
  * `laplacian(f, x)`: `∇·∇f`, from the nested Jacobian (jets of jets, as `hessian`).
  * The functions are generic over the coefficient, so `f` runs on jets of `f32`, `f64` or the
    prime field.
* **Bounds relaxed.** `variables`, `jacobian`, `gradient` and `hessian` are bounded by
  `Real` today, though they never take a root or a transcendental. They are relaxed to `Coef`,
  so the laws below are proved on `Fp` (law L) and not only sampled in `f64`.
* **Laws.** [sample] on `Fp`, for polynomial fields, and [prop] in `f64` for transcendental ones:
  * `∇x = n` and `∇·x = n`, `∇∧x = 0` (the identity field), `∇(x²) = 2x`;
  * `∂_X (X ∗ A) = A` for `A` of `X`'s kind (Hestenes and Sobczyk, ch. 2);
  * `∇∧(∇∧f) = 0` for a scalar field, `∇·(∇·B) = 0` for a bivector field;
  * `nabla == divergence + curl` for vector `x`;
  * covariance under a unit versor `R`: the derivative of `x ↦ R F(~R x R) ~R` at `R x ~R` is
    `R (∂F)(x) ~R`;
  * STA: a plane wave `(k ∧ a) φ(k · x)` satisfies `∇F = 0`; VGA3D: a point charge's field is
    free of divergence and curl away from the charge [prop];
  * the frames of an `algebra!` declaration with an off-diagonal metric;
  * in laws.md, section O.
* **Not covered.** PGA and STAP (degenerate). The Euclidean `∇` inside CGA, where a position is a
  conformal point, not a vector: differentiate with respect to VGA coordinates there. numga has
  no `∇`, so the checks are the laws and central differences (as in ADR-043).

## ADR-048: Integration over simplices
*Status: accepted, implemented (`gax_core::simplex`, `gax/src/positions.rs`,
`docs/calculus.md`). Phase 10, M2.*

* **The problem.** Geometric calculus integrates over oriented chains, with a directed measure
  `dX`, a blade, and its fundamental theorem `∫ dX ∇F = ∮ dS F` contains Stokes, Gauss and
  Green. A mesh is a chain of simplices. gax integrated over simplices only inside `moments`:
  one rule, exact for products of two linear forms.
* **Simplices.** `Simplex<P, N>` holds `N` vertices of a position kind `P` (`N = k + 1` for a
  `k`-simplex; stable Rust has no `[P; K + 1]`). What a position is depends on the model of space,
  so two traits in `gax-core` give each model's operations, implemented in `gax` for the
  standard models (`positions.rs`, the way `Motions` is):
  * `Position`: the affine combination of positions, which forms the rules' nodes. In CGA it
    combines the Euclidean parts and lifts the result, since a combination of null vectors is
    not null.
  * `Measure<N>`: the directed measure of `N` vertices, a blade whose norm is the volume.
    * VGA2D, VGA3D, STA: `(v₁−v₀)∧…∧(v_k−v₀)/k!`.
    * PGA2D, PGA3D: the join of the points of weight one over `k!`: an edge's line, whose norm
      is its length; a triangle's plane in 3D; a scalar for the full dimension.
    * CGA2D, CGA3D: `P₀∧…∧P_k∧e∞` over `k!`.
    * A single vertex measures the scalar one.
    * The full-dimensional measures are signed as VGA's pseudoscalar coefficient in every model
      (which took a minus on CGA3D's tetrahedra, none elsewhere), a law below.
  * An `algebra!` declaration implements the two traits for its own position kind.
* **Rules.** `Rule::GrundmannMoller { s }`, of degree `2s + 1` in any dimension, and
  `Rule::degree(d)`, the cheapest exact on degree `d`.
  * Their nodes are rational barycentric points and their weights rationals, so a rule runs on
    any `Coef` and is exact on `Fp`. Gauss–Jacobi (Stroud) rules have positive weights but
    irrational nodes, which would put every law about integrals out of reach of law L.
  * A weight is built as a product of small factors (`mᵈ`, then `1/j` over the factorials, `4⁻ˢ`),
    each exact in every coefficient type. (The first version folded `mᵈ` into the loop over
    `(d+k−i)!`, which has fewer than `d` factors once `i > k`: the monomial law caught it.)
  * The nodes are visited by a callback over fixed buffers (`for_each_node`, up to
    `MAX_VERTICES = 9`), so the module needs no allocation and stays in `no_std`.
  * The weights alternate in sign from `s = 1`, and rounding grows with `Σ |w|`. The rules are
    offered to degree 15, about `10⁻¹²` relative; numerics.md has the measured table.
  * `Rule::VerticesAndCentroid` has positive weights and is exact to degree 2 (on an edge it is
    Simpson's rule, exact to degree 3).
  * `simplex::dyads` is the same rule in the homogeneous form `moments` uses, the centroid's
    weight folded into a quadratic form's homogeneity (`dyad(Σ vᵢ) = (k+1)² dyad(c)`). `moments`
    calls it, so its results are bit for bit what they were.
* **The integrals.** For an integrand `f: Fn(P) -> F`, with `F` any value or map that adds and
  scales:
  * `mean(rule, f)`, the mean of `f` over the simplex;
  * `measure()`, the directed measure;
  * `directed(rule, f)`, `∫ dX F`, which on a flat simplex is the measure times the mean;
  * `integral(rule, f)`, `∫ F dV`, which takes the measure's norm and so needs `Real`.
* **The fundamental theorem's form.** The operator that pairs with the boundary map
  `∂σ = Σ (−1)ⁱ ∂ᵢσ` is the measure contracted by the derivative from the left,
  `(∇ ⌋ dX) F = Σⱼ (eʲ ⌋ dX) ∂ⱼ F`. With the right contraction `dX ⌊ ∇` the sign alternates
  with the dimension, as `dX ⌊ v = (−1)^{k−1} v ⌋ dX`; the exact test found it on the first
  triangle. `gax::calculus::contract` (now public) computes it: the derivative combined with
  the reciprocal blades by any product.
* **Laws** (laws.md, section P).
  * Every rule is exact on the barycentric monomials up to its degree: `∫ λ^α dV` is
    `k! α! / (|α| + k)!` times the volume, on `Fp`, for every monomial; one degree higher
    each fails.
  * The fundamental theorem on one simplex, `∫_σ (∇ ⌋ dX) F = Σᵢ (−1)ⁱ ∫_{∂ᵢσ} dS F`, exact
    for cubic `F` on `Fp`, in VGA2D, VGA3D and STA.
  * Covariance: the measure and the mean position of a simplex moved by a rational motor are
    the moved ones (PGA3D, on `Fp`).
  * The models agree: VGA, PGA and CGA give the same volumes, and the same signed volumes at
    the full dimension.

## ADR-049: Simplicial complexes and meshes
*Status: accepted, implemented (`gax_core::mesh`, `docs/calculus.md`). Phase 10, M3. Amended by
ADR-058 (batches, the boundary and interior, winding, `H₁`).*

* **The problem.** The numga ports carry an oriented triangle mesh (`examples/numga/src/mesh.rs`,
  numga's `mesh.py`). It derives edges from faces, and its incidence operators `d0` and `d1`
  are field maps: the discrete exterior derivative. 19 ports use it, 6 its `d0` and `d1`, so its
  API has been tried. It handled triangles only, `f64` only, and lived outside the library.
  `Moments` took raw vertex and face slices.
* **Two types** (`gax_core::mesh`, feature `std`).
  * `Complex<N>`: topology alone, built from top simplices `[usize; N]` over a number of
    vertices (some may be in no simplex).
    * Every `k`-face is derived. Faces below the top are stored with their vertices sorted, in
      lexicographic order. That is numga's edge order, and it is canonical.
    * Top simplices keep the order they were given, which is their orientation.
    * Each simplex stores its faces, opposite each vertex in turn, with the orientation it
      induces on them: `(−1)ⁱ` times the sign of the permutation that sorts the face.
    * `d(k)`, from `k`-cochains to `(k+1)`-cochains, is a `SparseMap` of `±1` cells of a scalar
      kind. A bound `Kind<Scalar = Self>` would say "scalar", but generic code over a vertex
      kind `V` cannot prove it of `V`'s scalar kind, so it is a compile-time
      `const { assert!(N == 1) }` on the cell kind instead (the examples' generic `Mesh<V>`
      needed this).
    * `d∘d = 0` holds by construction, and it is a law.
    * The cells of a row keep numga's order, so the ports keep their bits: an edge lists its
      ends in its order (the first `−1`), a simplex of two or more dimensions the face opposite
      each vertex in turn.
    * `means(k)`: the mean over each `k`-simplex's vertices, in its order.
    * `index_of(k, vertices)`: a simplex by its vertices, by binary search, below the top in
      the stored order and at the top through a sorted index the construction keeps (a linear
      scan there made `Geometry::new` quadratic in the number of top simplices).
  * `Mesh<V, N>`: a complex with its vertices, a `Field<V>` of any kind (VGA vectors, PGA
    points), generic over the coefficient type, with `d`, `means` and `with_vertices`. Metric
    quantities are ADR-050's.
* **Checks.**
  * Construction returns a `MeshError`, not a panic: a vertex index out of range, a simplex
    that repeats a vertex, a top simplex given twice (as a set of vertices).
  * Queries, since non-manifold complexes are valid inputs:
    * `is_pseudomanifold`: each `(N−2)`-face in at most two top simplices. The name is the
      precise one: two surfaces meeting at a vertex pass, since it checks faces, not the stars
      of vertices (the design said `is_manifold`);
    * `is_oriented`: neighbours induce opposite orientations on the face they share;
    * `boundary()`: the `(N−2)`-faces of one top simplex, by index;
    * `coface_counts(k)`: the valences, for `k = 0`;
    * the Euler characteristic, and the Betti numbers.
  * The Betti numbers are `dim C_k − rank d(k) − rank d(k−1)`, the ranks exact on `Fp` by sparse
    elimination of the rows. Over ℤ/p they equal those over ℚ unless the homology has torsion of
    order `p`, impossible for `p = 2⁶¹ − 1` at any mesh size this library handles. (A Klein
    bottle's `ℤ/2` torsion is invisible, as over ℚ.)
* **Moments.** `pga3d::Moments::of_mesh` takes a closed surface as a `&Mesh<Point, 3>`, and
  `pga2d::Moments::of_mesh` a closed curve as a `&Mesh<Point, 2>`. The slice form of 3D is
  renamed `of_faces`; `of_polygon` stays. The mesh forms give the slice forms' numbers bit for
  bit.
* **The numga ports.** The examples' `Mesh` keeps its public fields (19 ports read `edges` and
  `faces` directly) and derives them, and `d0`, `d1` and the means, from a `Complex<3>`. A test
  keeps the old construction as a reference and checks every edge, orientation and coupling bit
  for bit on the three disks and a Loop-refined mesh.
* **What stays in the examples.** Loop subdivision, the disks, the Delaunay triangulation, the
  per-corner couplings: mesh making and processing, not calculus. gax has no mesh generation,
  and the tests use structured meshes.
* **Laws and checks** (laws.md, section Q).
  * `d(k+1) ∘ d(k) = 0` and Euler–Poincaré on random complexes of 2 to 5 vertices per simplex,
    and in the fuzz target `mesh_complex` on arbitrary input (shared checks,
    `tests/support/complex_checks.rs`).
  * The Betti numbers of a disk, a cylinder, a Möbius strip, a torus, a Klein bottle, the
    octahedron, a cube of six tetrahedra, the boundary of a 4-simplex, and two pieces.

## ADR-050: Discrete exterior calculus
*Status: accepted, implemented (`gax_core::dec`, `docs/calculus.md`). Phase 10, M4 and M5. Amended
by ADR-058 (Regge geometry, angles and defects, materials, forms as multivectors).*

* **The problem.** The metric half of calculus on meshes: Hodge stars, the codifferential, the
  Laplace–de Rham operator and the Dirac operator. The numga ports carried a triangle-only
  version (cotangent weights, hat gradients, the Whitney reconstruction, the spin Dirac
  operator of `surfaces_dirac_waves`) assembled by hand.
* **The metric is intrinsic** (changed from the design, which gave each model circumcentres and
  barycentric-gradient covectors of its own).
  * A model gives one thing, the squared distance between two positions (`Distance`): VGA's
    `|a − b|²`, PGA's squared norm of the direction between two points of weight one, CGA's
    `−2 A ∗ B`. STA is left out (its distances are not Euclidean).
  * Everything else follows simplex by simplex from the Gram matrix of its edges from the first
    vertex, `Gᵢⱼ = ½(d₀ᵢ + d₀ⱼ − dᵢⱼ)` in squared distances:
    * volumes, `√det G / k!`;
    * circumcentres in barycentric coordinates, `G x = ½ diag G`, `λ = (1 − Σx, x)`;
    * distances between barycentric points, `|Σ wᵢ vᵢ|² = −½ Σ wᵢ wⱼ dᵢⱼ` for `Σ w = 0`;
    * the inner products of the barycentric gradients, `G⁻¹` (and `dλ₀ = −Σ dλᵢ`).
  * So one implementation serves every model, and a user algebra needs only `Distance`; the
    three models give the same numbers (a law). It is how DEC is usually stated (the metric as
    edge lengths).
* **Two Hodge stars** (`Geometry::new(&mesh)` computes the volumes once).
  * Diagonal (circumcentric): `⋆_k = |σ*| / |σ|`. The dual volumes follow PyDEC's algorithm
    intrinsically: in each top simplex, along every flag of faces down to `σ`, the volume of the
    simplex of the flag's circumcentres, signed by the side of each face its parent's
    circumcentre falls on (the parent's barycentric coordinate at the opposite vertex; PyDEC's
    fix of June 2025). Positive on well-centred meshes (`is_well_centered`); signed elsewhere.
    The top simplices' primal volumes are unsigned (PyDEC signs them by orientation when they
    fill their space).
  * Galerkin (Whitney): `M_k = ∫ Wᵢ · Wⱼ dV`, `W = k! Σ (−1)ⁱ λᵢ dλ₀∧…∧dλ̂ᵢ∧…∧dλ_k` in each
    face's own vertex order (sorted below the top, as given at the top). The products are
    quadratic in the barycentric coordinates with constant gradient parts, so the entries come
    exactly from `∫ λₐ λ_b dV = (1 + δₐ_b) V / ((n+1)(n+2))` and determinants of the gradients'
    inner products.
  * **A finding.** The design claimed both stars give the same stiffness on 0-forms in any
    dimension. On triangles they do (`d₀ᵀ ⋆₁ d₀ = d₀ᵀ M₁ d₀`, the cotangent formula, for any
    triangle). On tetrahedra the circumcentric one agrees with linear finite elements only on
    symmetric ones: `2·10⁻¹⁶` off on a regular tetrahedron, 0.02 on a near-regular one, 0.17 on
    a random one, about 25 % on a jittered grid (PyDEC gives the same circumcentric numbers). The
    Galerkin stiffness is the finite-element one in every dimension, which is the law kept.
* **The maps.**
  * The de Rham map `de_rham(&mesh, rule, F)`: the integral of a `k`-vector field over each
    `k`-simplex against its measure, `∫_σ F ∗ ~dX`, by `gax::simplex`'s rules. It needs no metric,
    so it runs on any `Coef`, and Stokes's theorem is exact on `Fp`.
  * The Whitney map on edges, `Geometry::whitney_1`: `Σ c_e (λₐ ∇λ_b − λ_b ∇λₐ)` in a top
    simplex, the gradients the reciprocal frame of its edges in the model
    (`∇λᵢ = Σⱼ (G⁻¹)ᵢⱼ (vⱼ − v₀)`, vectors in VGA, directions in PGA).
  * *Amended (2026-10-31, Phase 13): Whitney forms of every degree.* `Topology::whitney(k, c,
    top, at)` is `Σ c_σ W_σ` with `W_σ = k! Σ (−1)ⁱ λ_{σᵢ} dλ_{σ₀} ∧ … dλ̂_{σᵢ} … ∧ dλ_{σ_k}`, and
    `whitney_d` its exterior derivative `(k+1)! Σ c_σ dλ_σ`, as a `dec::Form<S>`: coefficients on
    the barycentric basis `dλ_I`, `I ⊂ 1..=n` (`dλ₀ = −Σ dλᵢ` eliminated, so they are unique).
    That basis is dual to the top simplex's edges, so the forms need no metric and no kind per
    degree: a model's `k`-vectors would need wedges typed by degree (`V`, `V ∧ V`, …, and joins
    of directions in PGA), while a form's value on a face (`Form::on_face`) and its inner
    product (`Geometry::form_inner`, the Gram determinants of the gradients) are all that the
    de Rham map, Stokes and the Galerkin star need. The cochain takes values in any kind, so
    vector-valued forms come for free. On a top simplex the forms are on the faces in their
    own orientation (sorted vertices below the top), the same faces `mass` iterates, which now
    share one helper.
* **Operators** (M5).
  * With the diagonal star: `δ_k = ⋆_{k−1}⁻¹ d_{k−1}ᵀ ⋆_k`, `Δ_k = d δ + δ d` (positive
    semidefinite), and the Dirac operator `D = d + δ` on the cochains of every degree at once,
    one field over all simplices. All are `SparseMap`s. Eigenproblems take the symmetric pencil
    `(⋆Δ, ⋆)` to `eigh`.
  * With the Galerkin star: the stiffness `d_kᵀ M_{k+1} d_k` against the mass `M_k`, a
    symmetric pencil for `eigh` and `solve`. The mixed Hodge Laplacian of finite element exterior
    calculus needs `M⁻¹` (a saddle-point system) and is left out until an example needs it.
  * The inverse diagonal star panics on a zero dual volume (a circumcentre on a face: a right
    triangle's hypotenuse), naming the dimension, rather than producing infinities.
  * `Geometry::from_parts(&complex, &vertices)` builds the metric without a `Mesh`: the numga
    ports keep their vertices in their own mesh type, which the ports may change.
  * The ports' `edge_ratio` and `laplacian` are now the library's `⋆₁` and `⋆₀Δ₀`.
* **Laws and checks** (laws.md, section R).
  * Hirani's PyDEC, as fixtures (`docs/research/experiments/pydec_fixtures.py`, its own venv from
    GitHub; the `pydec` on PyPI is another package): every volume, dual volume and star of every
    dimension on jittered 2D and 3D grids, within `10⁻¹²`.
  * The three models agree; the Galerkin stiffness is linear finite elements (gradients from
    GA reciprocal frames, independently); Stokes for the de Rham map exactly on `Fp`;
    `R ∘ W = id` and `W₁ d₀ = ∇ W₀`; the numga ports' hand-built metric is the library's.
  * `δ` adjoint to `d`, so the Hodge decomposition is orthogonal; `D² = Δ`; the harmonic
    dimensions are the Betti numbers on a sphere and a torus; on subdivided icosahedra the
    vertex Laplacian's spectrum converges to `ℓ(ℓ+1)` at second order with both stars.
* **Scope.** Euclidean models only: VGA2D, VGA3D, PGA2D, PGA3D, CGA2D, CGA3D. Meshes in
  spacetime, whose stars are indefinite, are left out. The spin Dirac operator stays an example,
  built from these pieces.

## ADR-051: Orientation types: intrinsic and extrinsic
*Status: implemented (2026-10-18). Phase 11.*

* **The problem.** gax's `>>` is the plain sandwich `v x ~v`. It commutes with the geometric,
  outer and inner products, but under an odd versor (a reflection) not with the join:
  `(m >> a) & (m >> b) == −(m >> (a & b))` in even dimensions (law-factors.md). So a reflected
  momentum, forque or plane comes out negated (ganja.js#180, kingdon#154, the workaround in
  guide §10). Dorst (2024) explains why: every element carries one of two orientations, a sense
  within itself (intrinsic: a point's weight, a join's direction along a line, a triangle's
  winding) or a sense in the space around it (extrinsic: a plane's side, a meet's turn about a
  line). A mirror reverses the space around things, so the two kinds reflect with opposite
  signs, and no single sandwich serves both. numga adopted the distinction (upstream `7dff347`,
  `docs/why_orientation.md`, `docs/orientation.md`): an orientation on every type, propagated by
  the products, checked on sums and bindings, choosing the sign of `>>`.
* **The rules** (numga's, which are Dorst's; reading extrinsic as `+` and intrinsic as `−`):
  * `*`, `^`, `|`, `⌋`, `⌊`, the scalar product, the commutator and anticommutator, `a / b`: the
    product of the signs. `&`: minus the product (it is the outer product of the duals,
    dualized: three flips). `dual`, `undual`, `hodge`: flipped. `~a`, `a.involute()`, `-a`, `a * t`
    for a number `t`, `a.inverse()`, casts: kept. `a + b`: equal orientations required.
  * `versor >> x` keeps `x`'s orientation. An even versor is the sandwich. An odd versor is the
    sandwich of the involute, negated for an intrinsic `x`: `±m x̂ m⁻¹`. Then every versor commutes
    with every product, the join included, and (in a non-degenerate algebra) with the dual. The
    versor's own orientation does not matter (it appears twice).
  * Relative to gax's plain sandwich, the new `>>` of an odd versor multiplies a blade of grade
    `k` by `(−1)ᵏ` for an extrinsic passenger and by `−(−1)ᵏ` for an intrinsic one: a sign per
    blade, decided at compile time. Even versors are unchanged.
  * Which orientation an element has is set by how it is made, not by its meaning. Vectors and
    everything built from them by products are extrinsic; a dual of an extrinsic element is
    intrinsic. In PGA the vectors are planes, so meets are extrinsic, and points, made as the
    complements of coordinates, are intrinsic, and so are their joins. In gax's CGA the points are
    null vectors, so they are extrinsic, and so are the circles wedged from them, which then
    reflect by the twisted sandwich as Hamish Todd argues; their duals, the spheres-meet forms,
    are intrinsic. In numga's plane-based CGA the encodings swap, and the same rules give the
    same geometry.
* **Options for carrying it in Rust.**
  1. *Twin kinds* (`Line` and `Spear`) declared in the specs. Every result needs both twins, and
     the product impls grow up to fourfold; cga3d and csta are already the slowest to compile.
  2. *A run-time bit* on each value (Gunn's "complementarity bit"). Mixing kinds would be a
     run-time panic, and every kernel would branch or multiply.
  3. **Chosen: an orientation type parameter on every kind**, `Line<S, T, O>`, with `O` one of the
     zero-sized markers `Extrinsic` and `Intrinsic`. One generated impl covers both orientations,
     generic over them, with the result's orientation computed by a type-level product
     (`<O1 as Orientation>::Times<O2>`), so compile time and code size barely move. The sign of a
     reflection is a constant of the monomorphized impl. Mixing them is a type error: `twist +
     momentum` does not compile, nor does binding a momentum into a slot that takes a twist, nor
     `momentum.exp()`.
* **Defaults.** numga's types carry no default; Rust needs one for writing types at all. Each
  kind's default is the orientation of its own constructors, declared in the spec
  (`kind Point = [...] intrinsic`): PGA's `Point` and `Direction` are intrinsic (`Point::xyz`,
  `Point::direction`), everything else extrinsic. So `Point<(), f64>` is what `Point::xyz` returns,
  and the meet of three planes is a `Point<(), f64, Extrinsic>`. A wrong default cannot pass
  silently: every mismatch is a type error. `algebra!` declarations take the same keyword; without
  it every kind is extrinsic.
* **Relabelling.** Coefficients alone do not say which kind they hold. `x.with_orientation::<O>()`
  keeps the coefficients and declares their orientation, for data from outside (a file, a GPU
  buffer, a raw `new`).
* **What follows from the types, with no extra code.**
  * Sums need equal orientations (they need equal types already).
  * Binding needs the slot's orientation: a slot is a kind, and the kind includes `O`.
  * `det`, `eigh`, `solve` and the other square-map operations need an endomorphism, output and
    slot of the same kind and orientation: an inertia `Line<(Line,), T, Intrinsic>` (twists to
    momenta) is a correlation and has no eigenvalues of its own, as in numga.
  * `exp`, `log`, `sqrt` exist for extrinsic kinds only: a force generates no motion.
* **The rest of the library.**
  * `Motions`: `Twist` stays `Line`; `Forque` becomes the intrinsic `Line`.
  * `Plane::reflect` and `pga2d::Line::reflect` lose their hand-written signs: they become `>>`.
    `tests/reflections.rs` becomes the orientation laws, and guide §10 the rules above.
  * Batch kernels (`Soa<K, E>`): `K` includes `O`, and the sandwich kernels apply the sign.
  * GPU layouts and WGSL modules carry no orientation: the conversions accept either, and the WGSL
    odd-versor sandwiches stay the plain sandwich, documented, with the CPU's `>>` the reference.
  * The tracer prints `O` where it is not the kind's default (`Kind::DEFAULT_INTRINSIC` says
    which that is): `Line<(), T, ::gax::Intrinsic>` in a fused kernel's signature, bare `Line`
    otherwise, so traced code for default orientations reads as before.
* **Laws.**
  * Every versor law factor becomes `‖m‖²` for every product, `&` included: the `−‖m‖²` entries of
    law-factors.md disappear, proved on symbolic coefficients as now.
  * `m >> a.hodge() == (m >> a).hodge()` for odd and even versors in the non-degenerate algebras
    (`tests/reflections.rs`). The metric-free `dual()` commutes too where it equals the Hodge
    dual up to sign, in an orthonormal Euclidean basis; in CGA's null basis it does not, as it
    is not a metric operation.
  * The issues' examples: a reflected momentum keeps its kinetic energy, a mirrored duck stays on
    its side of the water, with no signs written by hand.
  * Compile-fail tests for each refusal.
* **The numga ports** follow upstream `7dff347`, whose examples were migrated to orientations
  ("meets and joins by meaning"), and port its four orientation notebooks (surface normals,
  mechanical work, a mirror's energy, a circle constructed twice), checked against numga's
  numbers as before.
* **Plan.** The markers and traits in `gax-core`; the generator (structs, products, unary
  operations, casts, kind tables, sandwiches, batch, GPU, tracer) with the spec keyword; the
  library, tests and examples migrated; the laws; then the numga sync.

## ADR-052: API consolidation: orientation by name, `f64` by default, one name per idea
*Status: accepted (2026-10-18). Phase 12.*

A review of the whole public API after ADR-051, with the migration of about 150 programs as
evidence, found it sound in its core (slots, generated products, `Unit`, the laws, the
diagnostics) and uneven around it. The changes below drop backward compatibility.

* **Orientation by name.** The struct of a kind lives in `{alg}::oriented` with no default
  orientation: `oriented::Line<S, T, O>`. The module root names the kind's default orientation by
  an alias, `type Line<S = (), T = f64> = oriented::Line<S, T, Extrinsic>`, and the modules
  `{alg}::intrinsic` and `{alg}::extrinsic` name every kind in that orientation (`Forque` is
  `intrinsic::Line`, PGA2D's `Twist` is `extrinsic::Point`). Constructors (`new`, `xyz`, `slot`,
  `from_images` and the extras) are emitted for both concrete orientations: a path through an alias
  fixes `O`, so `Line::new(..)`, `Forque::new(..)` and `Forque::slot()` all resolve with no
  annotation and stay `const` (verified on 1.89 and stable; a constructor generic over `O`, or
  defined twice on one name with `O` open, is ambiguous, E0034/E0283). Slot kinds read
  `Line<(intrinsic::Line,)>`. Generic code names `oriented::Line<S, T, O>` and gets slots from the
  trait `gx::Slot`; `oriented_slot` goes. `gx::Oriented<K, O>` names a kind in another orientation
  generically. The tracer prints `intrinsic::Line` where it printed `Line<(), T, Intrinsic>`.
  A conversion through an alias converts into that alias's orientation, `pga3d::Line::from(x)`
  into the default; `x.cast::<Line>()` and `x.into()` keep `x`'s. The struct keeps its parameter
  defaults (`oriented::Line` alone is the default orientation), so generated code reads as before;
  the algebra root re-exports `oriented::*` and its aliases shadow the structs' names. Hand-written
  code was migrated by a rewriter (`Line<a, b, Intrinsic>` to `intrinsic::Line<a, b>`, a generic
  `O` to `oriented::Line<a, b, O>`).
* **Orientation arithmetic that reduces for generic `O`.** The products and the flip move into a
  sealed base trait, and `Orientation` states the sign laws as supertrait bindings
  (`O·E = O`, `O·I = Flip<O>`, `O·O = E`, `Flip<Flip<O>> = O`), so helpers generic over `O`
  typecheck (one binding per bound, as 1.89 requires).
* **`f64` by default.** The default coefficient type becomes `f64` (and with it the kind markers,
  `Kind for oriented::Line<(), f64, O>`): callers wrote `<(), f64>` some 16 000 times against about
  100 for `f32`, and `Point::xyz(1.0, ..)` already inferred `f64` while the type `Point` meant
  `f32`. GPU code names `f32` explicitly, as it does its `*Gpu` layouts.
* **One name per idea, and one idea per name.** `normalized()` returns `Self`; the certified unit
  is `unit()`. `Log` has an associated output, so `m.log()` needs no annotation; it is implemented
  on the versor kind (`M::log(unit)`), since `impl Log for Unit<M>` would implement a foreign trait
  for a foreign type. A map is applied
  with `of` everywhere (`SparseMap`, with `of_into` for a kept field, `PackedSparseMap`,
  `SquareLinearMap`, structured maps) and densified with `to_dense`: `Prepared` is a
  `LinearMap` (its output kind comes from a hidden trait on the input kind, which the algebra
  owns; `impl LinearMap for Prepared<..>` in generated code would break the orphan rule), so it
  binds into dense maps, and it and the structured maps keep an inherent `to_dense` that needs
  no import. The tracer's facade re-exports `Traceable`, so `gax::trace` is one module with or
  without the feature. The jet module is `jet` and the study internals private. ADR-049's
  `Complex` is `mesh::Topology` (its accessor `Mesh::topology()`), since it holds the
  combinatorics, the simplices of every dimension with their incidences and boundary maps, while
  `Mesh` adds the positions and `dec::Geometry` the metric; the name `Complex` stays the root's
  complex numbers.
* **Linear algebra results and failures.** `Svd { values, inputs, outputs }` replaces the
  positional tuples of `svd` (`(u, σ, v)`) and `svd_thin` (`(σ, v, u)`): one `svd`, for maps of
  any shape, one triple per input blade with `m.of(inputs[i]) = values[i] outputs[i]` (on a
  square map the same factorization as the square `svd` was). The eigenproblems keep their
  `(values, vectors)` tuples, which agree. There is one name, `eigh`, and the metric is an
  argument: a map's `m.eigh()` is its own eigenproblem, while a form's is always
  `form.eigh(metric)`, because a form's eigenvalues against the identity change with the basis
  (it transforms as `Pᵀ F P`, not `P⁻¹ F P`); the identity-metric form `eigh()` is gone, and
  `form.eigh(Scalar::identity())` names that metric where the coefficient basis is orthonormal.
  The sparse one is `SparseMap::eigh(metric, count)` (`eigh_block` for larger Lanczos blocks);
  `eigh_semidefinite(metric)` keeps its name, since it is a different problem. A pairing's solve
  is `solve` (the trait method too), like a square map's, since the types tell them apart: a
  map's solves `m.of(x) = b`, a pairing's `p(x, ·) = r(l, ·)`. Its dyad binding stays
  `of_dyad` and `lstsq_dyad` (`OfDyad`, `LeastSquaresDyad`), apart from `of` and `lstsq`, which
  bind one slot.
* **One failure policy.** The plain methods keep their behaviour: a singular dense map's
  `inverse` and `solve`, and a pairing's `solve`, return non-finite coefficients, which keeps
  them branch free on lanes and in traced kernels; the field maps' `solve` and `solve_direct`
  panic with the reason. A checked twin returns an `Option`: `try_inverse` and `try_solve` on
  square maps (trait methods of `SquareMap`, with `SiteField`'s forwards), `try_solve` on
  pairings, `try_solve` and `try_solve_direct` on field maps. It runs the same factorization
  (shared helpers, no second code path) and returns `None` when the map is singular or the
  result is not finite. Singular is one test: an LU pivot at most `n ε max|aᵢⱼ|` in magnitude,
  `numpy.linalg.matrix_rank`'s tolerance with the pivots in place of the singular values, in any
  lane. A test on the result alone (non-finite) misses the usual case, a pivot that rounding left
  at `10⁻¹⁷` instead of zero, whose inverse is huge and finite. The sparse `factor` keeps its
  exact test (a column with no nonzero pivot), since shift-and-invert eigensolvers factor nearly
  singular maps on purpose (the relative test refused the numga Dirac spheres' shifted pencils),
  and `try_solve_direct` adds the finiteness test; conjugate gradients fails
  where `solve` panics, a residual above `√ε`. The eigenproblems have no twin: a symmetric
  eigenproblem has no singular case, and a form's `eigh` against a metric that is not positive
  definite returns NaN, as documented.
* **A smaller visible surface.** Items only generated code needs (`True`, `False`, `FillList`,
  `KindEq`, `SplitLast`, `MoveToFront`, `HasCat`, `SlotArr`, `Reorient`, `NewtonStep`,
  `LogNeedsUnit`, `PreparedDense`, `orientation::reflect`, `slots::by_entries`, the `linalg`
  kernels and the `study` functions) move to a hidden `gx::__private`, which the generator
  names; `fill`, `permute`, `linalg` and `study` become private modules, the items that stay in
  public ones are `#[doc(hidden)]`, and `trace::write_kind_path` is private. Methods are emitted
  only where their bounds can hold, as the generator knows from its own tables: a product
  method where the kind has that product with some kind, `hodge` where it has one with the
  pseudoscalar, `transform`, `transform_inv` and `prepare` on the values of a versor kind whose
  sandwiches were generated, `outermorphism` on the maps of a base kind to itself, and the
  methods of forms and pairings (`as_map`, a pairing's `solve`, `eigh(metric)`,
  `eigh_semidefinite`, `identity`) on the scalar kind. The standard algebras' generated code
  shrank by about 6 400 lines; a call that compiled before still does.
* **Geometry in gax types, evenly across algebras.** Constructors take gax values, not float
  tuples; coordinates enter only through the plain constructors (`Point::xyz`,
  `Point::direction`, `new`, CGA's `up`), the boundary to floats, as `to_euclidean` and the
  interop arrays are the way out.
  * Translations take a direction of either orientation, of which only the ideal part is read
    (`Motor::translation(q - p)` in PGA2D and PGA3D); PGA3D's `Motor::rotation_about(d, angle)`
    turns about the axis through the origin along `d`; `Plane::with_normal(n, d)` and its
    inverse `Plane::normal()`, and in PGA2D `Line::with_normal`, `Line::normal` and
    `Line::through(p, d)`; the twist constructors are `Twist::translation(v)` and
    `Twist::rotation(axis, ω)` in both PGAs (on `Line` in PGA3D, on `extrinsic::Point` in
    PGA2D, the kinds `Twist` names); CGA's `sphere(centre, r)` takes a round point.
  * New helpers, each with a doctest that pins its sign: `Line::direction()` (intrinsic, read
    from the Euclidean part: `q - p` for a join `p & q`, `a × b` for a meet `a ^ b`; in PGA2D the
    normal turned a quarter clockwise), `Point::distance(q)`, `Unit::identity()` and `Default`
    for every versor kind with a scalar part (in gax-core, generic: an inherent impl on
    `Unit<pga3d::Motor>` would be one on a foreign type), VGA3D `Rotor::rotation(axis, angle)`,
    VGA2D `Rotor::rotation(angle)` and `angle()`, `Rotor::interpolate` in both, and `Between`
    for VGA vectors (and VGA3D bivectors, planes through the origin), giving `Rotor::between`.
    `Plane::orthogonal_to`, `Motor::rotation_between` (both PGAs), `look_at`'s `up` and CGA's
    `from_point` take either orientation.
  * PGA3D's `Line::moment` was left out: the moment has no gax kind of its own as a vector (it
    is neither a position nor a direction), and the plane through the line and the origin, a
    join, says the same in gax terms.
  * Redundant helpers went: `Motor::from_rotor` (`r.widen()`, or `Motor::from` for a plain
    rotor), `Moments::moved(m)` (now `m >> moments`, an impl of `Transform` for
    `Unit<Motor>`, and `m << moments`). `Motor::rotation_between` stays: it turns one direction
    into another, where `Between` on points translates.
  * Every standard spec names the roles (`Twist`, the rate of a motion, extrinsic; `Forque`, its
    dual, intrinsic; `Even` and `Odd`, the versors) where they are not kinds already, so generic
    code and documents can rely on the names; they are the kinds `Motions` uses.
* **Conformal and Lorentz motions** (2026-10-19), as batch 3 for the algebras it left. CGA3D's
  `Motor::translation(d)` (the Euclidean part of `d`, so `q - p` of round points of weight one),
  `Motor::rotation_about(d, angle)` and `Motor::rotation(axis, angle)` about a direct line
  `p ^ q ^ ei` (right-handed about `q - p`, as PGA3D's `p & q`; the rotation about the parallel
  axis through the origin, conjugated by the translation to the line's foot), CGA2D's
  `translation` and `rotation(centre, angle)`, and in both `Even::dilation(centre, factor)`
  (`exp(½ ln s eo ∧ ei)`, built from `√s`, moved to the centre). A test pins the rigid ones to
  PGA's through the homomorphism, which already carried PGA's motors over with `widen()`; the
  constructors keep CGA code in CGA and add the dilation, which PGA cannot express. STA's
  rotor kind is `Even`: `Even::boost(direction, rapidity)` (`exp(½ζ d̂ e0)`, taking `e0` to
  `cosh ζ e0 + sinh ζ d̂`; rapidities add, and a speed enters as `β.atanh()`) and
  `Even::boost_between(from, to)`, the pure boost `(1 + w u)/√(2(1 + w·u))` between unit
  four-velocities (in `x+y+z+t-` since ADR-055: `exp(½ζ e4 d̂)` and `(1 − w u)/√(2(1 − w·u))`).
  Rotations about a circle (conformal, the exponential of its dual) stay `exp` of the user's
  bivector.
* **What the example cleanups asked for** (2026-10-19). Five helpers the examples had written
  for themselves, and two refusals:
  * *Constants.* The named values stay functions generic over `T: Real` (`Point::origin()`,
    `Plane::infinity()`, `Line::infinity()`, `Unit::identity()`), since the tracer's `Sym` and
    the jets build their zero at run time. The coefficient types whose zero and one are
    constants implement `ConstCoef` (`ZERO`, `ONE`: `f32`, `f64`, the `wide` lanes), and the
    points and flats are associated consts generic over it, `Point::ORIGIN`, `Plane::INFINITY`,
    PGA2D's `Line::INFINITY`: one impl, so the coefficient type is inferred as for `new` (consts
    on the concrete `Point<(), f32>` and `Point<(), f64>` would be two impls, ambiguous where
    the type is not named, E0034). The constructors `new` were `const` already. Not every
    kind gets one: only these values have names, and a versor identity would need a const per
    versor kind (`Unit` is gax-core's and builds its value through trait methods), while
    `Unit::new_unchecked(Motor::new(1.0, ..))` is `const` today.
  * *`IdealNorm`*, the length of a PGA direction, in both PGAs and either orientation (points
    and `Direction`s): `ideal_norm_squared`, `ideal_norm`, and the scalings `with_ideal_norm`
    and `clamp_ideal_norm`, branch free through `select_lt` (a zero direction stays zero, a NaN
    stays NaN), so warp's `geom::Direction` needs no local trait. The inherent `ideal_norm`
    methods stay, so concrete code needs no import. It is the ideal norm, not a "length" of
    every kind: VGA vectors have `norm`, and a trait over both would name two ideas once.
  * *VGA3D `Rotor::rotation_in(plane, angle)`*, in the plane's sense (`a ^ b` turns `a`
    towards `b`); `rotation(axis, angle)` is `rotation_in` of the plane with the axis's
    coefficients, `axis.dual()`, as its doctest pins.
  * *`ApproxEq::abs_diff_eq(&b, tol)`*, an absolute comparison (`max_abs_diff(&b) <= tol`, the
    `approx` crate's name), beside the relative `approx_eq`: the examples compare positions in
    pixels and fields in their units.
  * *`Unit::orbit(start, n)`*, the `n` steps `(x, m >> x)` of repeating a unit versor, generic
    over what it moves: warp's chords of circles and screws, the arms of reticles.
  * *Forms and pairings refuse a larger output kind.* The blanket impls of `Form` and
    `Pairing` take any extensor with two slots and read coefficient 0; each method now asserts
    at compile time that the output kind has one coefficient, as `FormAsMap::as_map` does (a
    post-monomorphization error, pinned by `compile_fail` doctests, since `cargo check` and so
    the trybuild tests do not reach it).
  * *A value's `try_inverse()`*, generated beside `inverse()` and a method of `Inverse`: the
    one failure policy above, for values. A closed form divides by the Study number
    `N = x ~x`, and the test is on it, scaled as the LU test is: `None` where `|N| ≤ n ε ‖x‖²`
    (`n` coefficients, `‖x‖²` and `|N|²` the sums of the squared coefficients; `N` vanishes to
    its own rounding, an ideal plane or line, a round point) or where its norm cancels,
    `|N conj(N)| ≤ n ε |N|²` (a zero divisor `1 + E` with `E² = 1`, as in CGA3D's `Even`), in
    any lane, and then where the result is not finite. The general inverse (Shirokov's) has no
    Study number, so its twin tests the residual `x x⁻¹ − 1` against `√ε`, as conjugate
    gradients does. Both tests are relative: a value whose coefficients are all at rounding
    size is a scaled value like another, as for maps.
* **Plan.** Three batches, each merged when CI is green: (1) the generator and types (orientation
  by name, the arithmetic, `f64`, `Slot`, `Log`, `normalized`/`unit`); (2) names and linear
  algebra; (3) geometry helpers and uniform roles. Internal cleanups of the generator (output
  byte-identical) and of gax-core go first.

## ADR-053: Transposes through a pairing: `adjugate` and `adjoint`
*Status: implemented (2026-10-31). Amends ADR-014. Phase 13.*

* **Why revisit.** ADR-014 declined an adjoint method: the pairing has to be named, and a
  pairing solve names it. numga `35797de` added `adjugate()` and `adjoint()` on maps and sparse
  maps, and about twenty of its new ports move strains, stresses, tides, cones and every mesh
  operator by them (`rigid.adjugate()(forces)`, `covariant.adjoint()(w * covariant)`). Written
  as solves, each is two slot constructions and an LU factorization of a matrix that is a
  constant signed permutation, and in a sparse map one per cell. The name still says which
  pairing: there are exactly two, and each method is one.
* **`adjugate()`: through the regressive product, no metric.** For `t: B <- A` it is the map
  `C(A) <- C(B)` between the complement kinds with `(t.adjugate().of(c) & a)₀ == (c & t.of(a))₀`,
  the complement on the left (numga's definition and order). In gax the complement kind carries
  the opposite orientation (ADR-051), so `Plane<(Point,)>` and `Point<(Plane,)>` transpose into
  each other. Each blade pairs with its complement alone, to `±1`, so the transpose is
  `P_A tᵀ P_Bᵀ` with constant signed permutations: a generated table per kind,
  `gx::Complement { type Out; const PAIRS }`, emitted where a declared kind holds exactly the
  complements (else there is no method, and the trait's message says to declare a part,
  ADR-054). It is a rearrangement of coefficients with signs, exact on every coefficient type
  (`Sym`, jets, SIMD lanes), and defined for singular maps: a transpose, not an inverse. On an
  outermorphism it is the classical adjugate, `adj(t_k) ∘ t_(n−k) = det t · id`. Twice it is
  `t` up to the sign of swapping each pairing, `(−1)^(k(n−k))` per blade: the grade involution
  on both sides in even dimensions (numga's "the adjugate of the adjugate of a `Point <- Twist`
  is its negative"), nothing in odd ones.
* **`adjoint()`: through the scalar product, the metric.** `A <- B` with
  `t.adjoint().of(b).scalar_product(a) == b.scalar_product(t.of(a))` (numga's, Hestenes and
  Sobczyk's), `G_A⁻¹ tᵀ G_B` with the Gram matrices of the scalar product. These exist where
  the kind has a reciprocal frame (ADR-047), so `Reciprocal` gained the Gram matrix itself
  (`GRAM`) beside its inverse, and the adjoint is bounded by it: on a PGA kind holding `e0`
  there is none, a compile error where numga raises `LinAlgError` at run time. Not restricted
  to signed permutations: CGA's null pairs and STA's signs are rows of the tables.
* **Why not one generic transpose through any pairing.** A pairing with a non-constant matrix
  is a form, whose transpose is its solve, which exists (`Pairing::solve`); the two named ones
  are the constant ones, and constant tables are what make them exact and free.
* **Field maps.** `SparseMap::adjugate` and `adjoint` run the couplings back and transpose each
  cell (`transpose_with`), numga's sparse versions. Maps over `Sites<K, N>` have none yet: a
  table for `Sites` would need a const of size `N · K::N` (generic const expressions).
* **Laws** (law G of laws.md, generated per algebra): for every kind with a complement, maps
  into itself and into its complement, and for every kind with a reciprocal frame, maps into
  itself: the defining identity through the generated products, reversal of composition, the
  identity, twice (with the swap sign for the adjugate), all exact on symbolic coefficients;
  and agreement with the pairing solve in f64. `tests/adjugate.rs` adds the classical adjugate
  of outermorphisms in PGA3D and VGA3D, numga's docstring statements, the parts' maps and
  sparse maps; compile-fail tests pin the missing complement and the degenerate metric.

## ADR-054: Parts of the standard algebras for numga's sub-kinds
*Status: implemented (2026-10-31). Extends ADR-036. Phase 13.*

* **The problem.** numga types any set of blades (`derive.nondegenerate`, `containing("w")`,
  `within("x y")`, `from_blades`), and its new ports use sub-kinds of the standard kinds as
  slots, as adjugates' kinds and as outermorphisms' targets: PGA3D's spins `e23, e31, e12`
  (rolling), moments `e01, e02, e03` (couples, angular momenta: rattleback, kirchhoff), planes
  through the origin `e1, e2, e3` (the complements of directions: rattleback's shapes); PGA2D's
  lines through the origin; STAP's readouts `e1..e4` and their complements (gps); VGA3D's
  horizontal vectors and their complements (specular caustics).
* **Options.**
  1. *User-declared parts of a standard algebra* (a `gax::parts!` beside the generated module).
     The generator would need an extension mode that emits only what touches the new kinds,
     with paths into gax's modules, products in both directions with every standard kind (the
     orphan rules allow `impl Mul<Local> for pga3d::Line`) and the kind tables both ways; a
     second build path for every emitted item. `algebra!` already gives a bespoke algebra.
  2. **Chosen: named parts in the specs**, as `Direction` and `Paravector` were (ADR-036). A
     part is never a result type, so no existing result changes; it gets casts, sub-kind
     binding, its own maps with `solve`, `inverse`, `det` (generic, ADR-014), products and
     sandwiches as an operand, GPU layouts and WGSL structs. Each part added is the complement
     of another kind, so that the adjugates of their maps are square (ADR-053).
* **The parts.** PGA3D: `Spin = [e23, e31, e12]` (extrinsic: an angular velocity, a line
  through the origin) and its complement `Moment = [e01, e02, e03]` (intrinsic: a couple, an
  angular momentum; extrinsic: a translation rate), `OriginPlane = [e1, e2, e3]`, the complement
  of `Direction`. PGA2D: `OriginLine = [e1, e2]`, the complement of `Direction`. STAP:
  `Direction = [e0324, e0134, e0214, e0123]` (intrinsic, as PGA3D's) and its complement
  `OriginHyperplane = [e1, e2, e3, e4]`. VGA3D: `Horizontal = [e1, e2]` and its complement
  `Tilt = [e23, e31]`, for z up, numga's examples' convention.
  Each orientation default is what its numga use makes it.
* **Outermorphisms onto parts.** A base kind may now hold some of the (anti)vectors, not all
  (a part of grade 1 or `n − 1`), and extends to the kinds holding every product of `k` of its
  factors: `Direction` to `Moment` by `∨` (numga's `confocal.outermorphism(Couple)`),
  `OriginPlane` to `Spin` by `∧`. The derivation was already per blade; the base's and target's
  "holds the whole grade" became "holds every product of its factors", which for a full base is
  the same condition, so no existing outermorphism changed. A new law checks every extension
  onto two factors against the product that defines it.
* **Cost.** Parts multiply out through products and sandwiches as operands: the generated
  lines grow by 37 % in PGA3D (66 k to 91 k), 36 % in VGA3D, 20 % in STAP, 15 % in PGA2D;
  a dev build of `gax` with only `pga3d` goes from 9.6 s to about 12.7 s. Products of parts
  are used (a spin wedged with a plane, a moment joined with a point), as `Direction`'s are.
  If the growth matters later, a part could opt out of being an operand, its products then
  going through `cast::<Line>()`.
* *Amended (2026-11-01, Phase 13): the friction the rigid-body ports found.*
  * **Parts as results where they close.** A part was never a result type, so a motor's
    sandwich of a `Direction` was a `Point`, two `OriginPlane`s met in a `Line`, and the ports
    wrote `.cast::<Direction>()` some sixty times. Options: (1) keep it, (2) let every result
    land in the smallest kind holding it, parts included, (3) only the operations of parts.
    (2) changes results of the full kinds (PGA2D's translator logs to a `Direction`, a PGA3D
    plane's Hodge dual becomes one), which every existing caller would see. **Chosen: (3).**
    An operation whose operands are all parts or the scalar kind (one of them a part), a
    sandwich or `<<` of a part (the passenger decides, the versor does not), and a part's unary
    operations, Hodge dual and grade parts choose among the parts too
    (`AlgebraSpec::result_kind`): `Unit<Motor> >> Direction` is a `Direction`, `OriginPlane ^
    OriginPlane` a `Spin`, `spin.commutator(origin_plane)` an `OriginPlane`, an `OriginPlane`'s
    dual a `Direction`, VGA3D's `Horizontal::hodge()` a `Tilt`. The other kinds' results are
    unchanged (checked: the standard library and every gax test compiled as before). The cost
    is nil: the same impls with other output kinds (PGA3D's product impls stay 1 315).
  * **A part and its kind add.** `Point + Direction` had no `Add`: `Add` and `Sub` in both
    orders, and `AddAssign`/`SubAssign` on the kind, for every part and each result kind
    holding it, landing in the kind (22 pairs in PGA3D, about 3 300 generated lines with the
    tilts below). Not between full kinds and their sub-kinds generally (`Scalar - Even`):
    every added `Add` impl turns `x + y.into()` and `x + y.with_orientation()` ambiguous for the
    left side's kind, and a part is a piece of one kind, where a sub-kind like `Scalar` sits in
    many. A sum of mismatched orientations on a kind with parts now fails as ``cannot add
    `Line<…, Intrinsic>` to `Line<…>` `` (E0277, listing the parts it adds) rather than as
    mismatched types; `Add` is core's, so the message cannot be tailored.
  * **PGA3D's tilts, as slots.** numga's floating bodies type their stiffness on the tilts
    `e23, e31` (heel and trim, for z up). As parts, `Tilt` and its complement `TiltMoment`
    (`e01, e02`) would add 339 product impls and 17 k lines to PGA3D (+18 %); the port needs
    only a form on them. So the opt-out above exists now: a `slot` declaration is a part that
    takes part in no product or sandwich (no product tables), with casts, constructors, slots,
    maps and forms, binding, unary operations, complements (adjugates) and sums with its
    kinds; its products go through a kind holding it. PGA3D declares `slot Tilt` and `slot
    TiltMoment`: 3.3 k lines in all (the part sums included, 90.8 k to 94.1 k), and a dev
    build of `gax` with only `pga3d` took 10.9 s against 11.4 s before (noise; the machine was
    shared). The law suites skip a slot's product laws (the adjugate's defining identity is
    tested through casts, `tests/parts.rs`).
  * **The names.** numga's VGA3D `Horizontal` (the directions `yz zx`, antivectors) is gax's
    `intrinsic::Tilt`, and numga's `Wavevector` (`x y`) gax's `Horizontal`. Kept: numga reads
    VGA3D's vectors as planes and antivectors as directions, gax reads vectors as directions
    (`Vector` is a direction, `Bivector` a plane), and each name says what the kind is in its
    library's reading; renaming gax's to numga's would call horizontal vectors tilts. The guide
    (§17) gives the correspondence.
* *Amended (2026-11-01, Phase 13): the scalar's sums, and STA's screen.*
  * **The scalar adds into the kinds holding it.** `Scalar - Even` needed a cast (kerr's
    `1 − observer t`, written `Scalar::new(1.0).cast::<Even>() - …`). The objection above,
    that added `Add` impls make `x + y.into()` and `x + y.with_orientation()` ambiguous, was
    measured: the repository (gax's tests, the 166 numga ports, warp) has no such sum with a
    kind holding the scalar on either side, while `1 ± x` is common. So the scalar kind is
    treated as a part of each kind holding the scalar blade: `Add`, `Sub` in both orders and
    `AddAssign`, `SubAssign`, landing in the kind (about 400 generated lines per algebra). Not
    every sub-kind (`Bivector + Even`): that adds an impl per nested pair (some sixty in PGA3D),
    each making the bigger kind's sums with `.into()` ambiguous, for sums the ports did not
    write; those keep `.cast::<Even>()`.
  * **STA's screen.** numga's kerr types a camera's frame `Antivector <- Screen` and the
    light's coherency `Screen <- ScreenSlice`, with `Screen` the antivectors containing `t z`
    (`e234, e314`, the directions `X`, `Y`) and `ScreenSlice` the vectors within `x y`
    (`e1, e2`), complements of each other. As parts they would add 29 % to STA (44.9 k to
    57.9 k lines, 606 to 896 product impls); as `slot`s 6.5 % (47.9 k), and the port uses them
    as slots: the frame is `intrinsic::Trivector<(Screen,)>` (8 coefficients where the port
    had a 16-coefficient map on every direction), the coherency
    `intrinsic::Trivector<(ScreenSlice,)>`, its polarization read back through
    `.cast::<Trivector>()`. Kerr's checks against numga hold at their tolerances.

## ADR-055: STA as `x+y+z+t-`
*Status: implemented (2026-10-31). Amends ADR-024. Phase 13.*

* **The problem.** gax's STA was `R(1,3)`, `(+,−,−,−)` with `e0` the time, the convention of
  Doran and Lasenby and of numga until f9ced1bf (October 2026). numga then moved its STA to
  `x+y+z+t-`, space positive and time negative, which gax's STAP and CSTA already had (ADR-024),
  and its new ports (optical rotation, black sandwiches, the magnetic bottle, Thomas precession,
  Terrell rotation, spherical synchronization) declared a local `x+y+z+t-` algebra beside
  `gax::sta`. Two spacetime conventions in one library, and no homomorphism from STA into its
  projective and conformal extensions: `Cl(1,3)` and `Cl(3,1)` are not isomorphic.
* **Options.**
  1. *Keep `(+,−,−,−)`* and leave numga's new ports on their local algebra: every port re-synced
     from numga would translate signs, and STAP and CSTA would stay apart from STA.
  2. **Chosen: `x+y+z+t-`**, numga's convention and STAP's and CSTA's. The basis is `e1, e2, e3`
     (space, square `+1`) and `e4` (time, square `−1`), named and ordered as STAP and CSTA name
     theirs; the kinds hold numga's blades in numga's order, `Bivector = [e23, e31, e12, e14,
     e24, e34]` (numga's `yz zx xy xt yt zt`), `Trivector = [e123, e234, e314, e124]` (`xyz yzt
     zxt xyt`), `Pseudoscalar = [e1234]` (`xyzt`), so a port reads coefficients as numga
     prints them. The kinds keep their roles: `Vector`, `Bivector` (rotations the magnetic part,
     the relative vectors `σₖ = eₖ e4` the electric part), `Trivector`, `Phasor`, `Even` and
     `Odd` (the versors).
* **Homomorphisms.** STA is now the subalgebra of STAP and of CSTA that the vectors `e1..e4`
  generate: `sta → stap` and `sta → csta` map each basis vector to the vector of the same name,
  and so Lorentz rotors to the motors that keep the origin event. `vga3d → sta` maps `eₖ` to the
  relative vector `eₖ e4` (square `+1`), the spacetime split for the observer `e4`, and takes
  VGA3D's `e23, e31, e12` to STA's and `e123` to `e1234`. The generator proves all three, as
  every homomorphism (ADR-032; `tests/homs.rs` checks the products on random values).
* **Signs.** The even subalgebras of `Cl(1,3)` and `Cl(3,1)` are isomorphic (`γ_μ γ_ν ↦
  −e_μ e_ν`, with `γ0 ↦ e4`), so a rotor keeps its meaning: in the new names an old even
  element keeps its scalar and negates every other coefficient, and a vector keeps its
  coordinates. What the metric reads changes sign: a timelike vector squares to `−1`, a
  spatial one to `+1`, and `u·v` of two vectors flips; so does a sandwich by a vector,
  `v >> X = v X ~v`, whose scale is `v ~v` (an observer's `t >> F` now keeps the electric
  planes and turns the magnetic ones around). `Even::boost(d, ζ)` still takes the
  observer `e4` to `cosh ζ e4 + sinh ζ d̂`: it is `exp(½ζ e4 d̂)`, and `boost_between` is
  `(1 − w u)` normalized. With `σₖ = eₖ e4` and `I = e1234 = σ₁σ₂σ₃`, Maxwell's `∇F = J` holds
  for `F = E − I B` (the cavity example checks it), the classic `E + I B` with the time-first
  `I = e4 e1 e2 e3`. The migrated ports note each sign or reading that changed.
* **Cost.** None: the same 16 blades, 43 k generated lines as before; the closed forms of
  `exp`, `log` and `sqrt` of the even kind are generated in this signature as in the other.
* *Amended (2026-11-01, Phase 13): STA2D, the plane's spacetime.* numga's `STA2D = x+y+t-`
  (electromagnetism in a sheet: Lie advection, piezoelectricity) was declared in the ports'
  shared module. It is a standard algebra now, `sta2d` (feature `sta2d`), built to be STA's
  subalgebra: the basis is `e1, e2` and time `e4`, keeping STA's name for time rather than
  `e3`, so that every blade has its STA name (`xy xt yt` are `e12 e14 e24` in both, `xyt` is
  `e124`, one of STA's trivectors) and `sta2d → sta` maps each basis vector to the vector of
  the same name; the generator proves it a homomorphism, so rotors, fields and events carry
  over with their products (`tests/sta2d.rs`, `tests/homs.rs`). The kinds follow STA's in
  numga's order: `Vector`, `Bivector` (`e12` the rotation and magnetic part, `e14, e24` the
  boosts and electric part), `Pseudoscalar` (`e124`, central, of square `+1`, so no `Phasor`:
  a hyperbolic number commutes with everything here, and the ports used none), `Even` and
  `Odd` the versors, the roles `Field`, `Rotor`, `Twist` and `Forque` (here the intrinsic
  `Vector`, the dual of a bivector in three dimensions), `Even::boost` and `boost_between` as
  STA's, `Motions` (`Sta2d`) and the simplex positions. The parts are the two the ports type
  with, complements of each other: `Spatial` (`e1, e2`, numga's planes of space) and
  `Temporal` (`e14, e24`, an electric field; intrinsic, numga's spatial points). The local
  module's `Magnetic` and `Time` parts, unused, were not carried over (with them the algebra
  had 849 product impls and 44.6 k lines, against 597 and 34.6 k). numga's reading of points
  as antivectors (the point at `(x, y)` is `(x e1 + y e2).hodge()`) stays in the ports.

## ADR-056: Field solves in a pairing, block systems, and the sparse eigensolver's shifts
*Status: implemented (2026-11-01). Amends ADR-046. Phase 13.*

* **The problems** (from numga `35797de`'s ports, TODO.md Phase 13):
  * Correlations, cells from a kind to its complement (numga's `Amount- <- Scalar+`, a mobility
    `Direction <- OriginLine`), solved only through the dual: the ports read cells and
    right-hand sides through `undual()` to maps of numbers, which came out negative definite
    (the join pairs the current before the gradient), so conjugate gradients failed.
  * Saddle points over two fields (DEC Stokes, piezoelectricity) were flattened into one map of
    numbers, each cell's coefficients read on a basis.
  * `SparseMap` had no `Neg`, `Sub` or scalar `Mul`; ports wrote `map_cells(|c| -c)`.
  * The sparse `eigh` took 18 s for two pairs of an 800-vertex connection Laplacian whose LU
    takes 54 ms; the connections port wrote its own subspace iteration (50 ms). Spot's
    conformal flow solves 60 nearby pencils, about a second each, with nothing to start from.
  * No dense eigensolver of run-time size (Beltrami fields wrote a cyclic Jacobi), no
    Gauss–Legendre rule (Kirchhoff wrote one), no least squares of a form in a metric
    (epipolar went through `eigh`).
* **The pairing of a square cell (`field::CellPairing`).** Symmetry and definiteness are
  properties of a bilinear form, so a field map needs a pairing of its output with its input.
  There are two, decided by the kinds at compile time through the generated `KindEq` (a
  type-level boolean) and `Complement` tables:
  * a map of a kind to itself pairs by the coefficients (as before);
  * a correlation `C(K) <- K` pairs by the regressive product, `⟨y ∨ x⟩₀`, a signed
    permutation (`Complement::PAIRS`).
  `solve`, `cg` and `eigh` run on `P A` and `P M`, which are symmetric where the map is
  symmetric in its pairing; the right-hand side is a field of the output kind and the solution
  one of the input kind, with no dual taken. A definite map of either sign is solved (the sign
  of its paired diagonal decides), and `eigh` takes a negative definite metric as its negative.
  * Considered: an inferred marker type parameter on `solve` (`solve::<M>`), with one impl per
    pairing. It works for concrete types but makes generic callers ambiguous and puts a marker in
    the signature; `KindEq` already decides kind equality for `fill` (ADR-015). Also
    considered: GMRES for any square cells, which needs no pairing but gives up the definite
    case's guarantees and memory bound; the direct solve covers the rest.
  * The cost: code generic over the cells, which wrote `C: Extensor<Kind = K, Slots = (K,)>`,
    adds `C: CellPairing` (the Kane–Mele port's sector solve did), since a generic `K` is not
    known to equal itself through `KindEq`.
  * Cells between other kinds of equal size (the metric dual's kinds of the other orientation)
    have no pairing: `factor`, `solve_direct` and `try_solve_direct` take any square cells, and
    `SparseLu<K, T, B = K>` solves from `B` to `K`.
* **Block systems (`field::BlockMap`).** `BlockMap::new((a, b), (c, d))`, each block with its
  own cells, `a: Y₁ <- X₁`, `b: Y₁ <- X₂`, `c: Y₂ <- X₁`, `d: Y₂ <- X₂`, and
  `BlockMap::saddle(a, b, c)` with `d = 0`; `of`, `factor` (`BlockLu`), `solve_direct`,
  `try_solve_direct`. One sparse LU of the whole block matrix, both fields' sites in one
  minimum-degree order, the same factorization code as a single map (the assembly now takes
  groups of sites of their own sizes).
  * Not a pair field (a kind holding both values): the fields have different site counts. Not
    `SparseMap::block([[a, b], [c, d]])`: an array needs one cell type. Not an iterative saddle
    solver (MINRES, Uzawa): the ports' systems are small, and LU needs no preconditioner.
  * DEC Stokes solves `[[K, −Dᵀ], [−D, 0]]` with the stiffness a correlation and the pressures
    amounts on the faces, the gradient block the constraint's adjugate; piezoelectricity's four
    blocks keep their cells (`Plane <- Point`, `Plane <- Scalar`, its adjugate, and
    `Amount <- Scalar`). Both ports' checks hold at their tolerances.
* **Arithmetic.** `-&m`, `-m`, `&a - &b`, `&m * c`, `m * c` and `c * &m` for `f32` and `f64`
  cells, and `scaled(c)` for any coefficient type (a generic `Mul<T>` would overlap the existing
  `Mul<M: Extensor>`, cells times an extensor); `SparseMap::zeros(shape)` for a zero block.
* **The sparse `eigh`'s slowness: a wrong shift.** Traced on the connection Laplacian: the first
  check comes after the start block alone, whose Ritz values (461 and 514) are averages over the
  spectrum, and the re-shift rule (ADR-046) moved the shift there, to 289, above the wanted pair
  at zero; the inverted operator then favoured the bulk near 289, and the space grew to 466
  vectors (1184 with blocks of 8). Three changes:
  * no move on the first check;
  * the estimates' error bound is the residual in `M⁻¹`, with `M`'s diagonal standing for `M`
    (exact for a lumped mass), not the plain residual, which understated it by `1/√m` for a
    small mass `m` (the vertex areas here);
  * a move that leaves a wanted value below the shift is taken back, to just below that value or
    to the first shift.
  The two pairs then take 62 ms with blocks of 2 and 121 ms with 8.
* **Refinement by block inverse iteration.** With the shift fixed, a parallel field came back
  with an energy of `10⁻¹²` where the exact one is zero (the port's check is `10⁻¹²`). The last
  step of ADR-046 added `(A − σM)⁻¹ M x` to the Lanczos space; next to a null space the
  correction lies in the space already, below the rounding of the extraction on the inverted
  operator, and nothing changed. Now two steps of block inverse iteration run on the pairs' own
  vectors (`Y = (A − σM)⁻¹ M X`, orthonormal in the metric, Rayleigh–Ritz with `A` on `Y`):
  energies `10⁻¹⁵`, as the port's own iteration gave. The refined pairs are kept unless their
  backward error is worse.
* **Blocks of `count + 2`, at most `2 K::N + 2`.** A block finds an eigenvalue with as many
  copies as it has vectors, and no value is wanted more than `count` times, so `count` vectors
  find every copy asked for; past `count` the old bound stays. Fewer vectors per block grow the
  space no faster than the pairs converge: the connections port's 23 eigensolves (800 to 5124
  vertices) took 43 s against its own iteration's 45 s, which it retires.
* **Warm starts (`eigh_from`).** A start of at least `count` fields is iterated on its own first
  (block inverse iteration, the same step as the refinement) while each step cuts the backward
  error tenfold; it returns at the strict tolerance, or at the loose one where the steps stall at
  rounding, as the Lanczos checks stop. Otherwise the iterated start seeds the Lanczos space. A
  flow's last mode is within a step of the next one, so a few solves replace a search: Spot's
  60-step flow took its tests from 70 s to 39 s. Any start gives the same pairs.
* **The whole spectrum (`SparseMap::eigh_all`).** Dense: both maps assembled (in their pairing),
  the metric's eigenvectors `v / √μ` kept where `μ` is above `√ε` of the largest, the operator
  projected on them and its eigenvectors carried back: the pencil on the metric's range, as
  many pairs as the metric's rank. The Beltrami fields' helicity against the magnetic energy (a
  semidefinite metric, blind to gradients) is one call; its tests went from 3.7 s to 1.4 s. The
  dense step is the Householder–QL solver the sparse `eigh` already used for its projections,
  moved to `field/dense.rs`. Considered: a public dense matrix type; the field maps are the typed
  dense matrices the ports have (a `SparseMap` of `Scalar <- Scalar` cells is a plain one).
* **Gauss–Legendre rules (`quadrature::gauss_legendre`, `gauss_legendre_on`).** numpy's
  `leggauss`: Newton's method on the three-term recurrence from Tricomi's estimates, the rule
  made exactly symmetric. Against the rule to 50 digits for `n` up to 100, nodes within `2 ε`
  and weights within `8 ε`, where numpy's weights are off by up to `18 ε` (`tests/quadrature.rs`,
  fixture from `docs/research/experiments/numpy_leggauss.py`).
* **Least squares of a form in a metric (`Form::lstsq_in`).** numga's
  `lstsq(rhs, metric, rcond)` on forms: the form diagonalized against the metric, each mode
  solved alone, modes with `|λ|` at most `rcond` times the largest dropped (a ratio of
  curvatures, independent of basis and units). A trait method, forwarded as an inherent one
  by the generated forms like `Form`'s others (2026-11-01), so callers need no import.
* **Tests.** `tests/field_solvers.rs` (arithmetic; conductances of both signs against the
  stand-ins' undual route; a mobility; cells without a pairing; a saddle point against its
  flattened map; `eigh_all` against the sparse `eigh`, the inverted spectrum and the residuals;
  correlations' `eigh` against the undual route; a null space under a small mass; warm starts
  from good and poor starts), `tests/quadrature.rs`, and the doctests.

## ADR-057: Inclusions between algebras by generator names
*Status: implemented (2026-11-01). Beside ADR-032. Phase 13.*

* **The problem.** The homomorphisms (ADR-032, guide §12) keep every product, but not the
  join: a point of the plane goes to the vertical line through it, and two points of the plane
  join to a number in space. numga's `from_subalgebra` (`Context.include_from_algebra`,
  `35797de`) places a value of an algebra in any algebra holding its generators by name so
  that joins and pairings carry over: a PGA2D point is the PGA3D point at `z = 0`. The ports
  wrote it by hand (bending: a point of the section as the vertical line met with the section's
  plane; photoelasticity: VGA2D's cuts in STA by `from_images`).
* **The rule** (numga's, from ADR-051's orientations). An algebra holds another when every
  generator of the smaller is one of its own by name, with the same inner products. Then
  * an extrinsic value keeps its blades, `ι(b) = b` by name: on extrinsic values the inclusion
    is the homomorphism of the shared generators (a line of the plane is the plane of space with
    its equation, a rotor the rotor about the same axis);
  * an intrinsic value keeps its complement, `ι(x) = J(ι(J⁻¹ x))` with `J` each algebra's
    `dual` (the right complement) and `J⁻¹` its `undual`. With `J` (rather than the left
    complement) a point keeps its weight: `J⁻¹(e12) = e0` in PGA2D and `J(e0) = e123` in PGA3D.
  Each blade goes to one blade with a sign: a signed reordering of coefficients, exact on every
  coefficient type. On intrinsic values it is the extrinsic inclusion times a fixed blade of the
  generators the source lacks, on the right; that is why an extrinsic value's products with an
  intrinsic one on its right carry over, and the other order may change sign.
* **Which.** Every ordered pair of standard algebras where one holds the other: 25 (`vga2d` in
  the nine others, `vga3d` in `pga3d`, `sta`, `stap`, `cga3d`, `csta`, `pga2d` in `pga3d` and
  `stap`, `pga3d` in `stap`, `sta2d` in `sta`, `stap`, `csta`, `sta` in `stap` and `csta`, `cga2d`
  in `cga3d` and `csta`, `cga3d` in `csta`). Not `pga2d` in `cga2d`: `e0` is not a CGA generator
  (the homomorphism sends it to `-ei`). Not user algebras: an `algebra!` names its own module,
  and nothing in the generator knows another algebra's at macro time.
* **API.** `gx::FromSubalgebra<A>`, implemented on the target, with inherent forwards on every
  kind so that nothing needs importing: `pga3d::Point::from_subalgebra(p)` and `p.include()`
  with the result's type annotated, the pair of `From` and `Into`. A separate trait, not `From`:
  `From` is the homomorphism where one is declared, and the two differ on intrinsic values.
  Options for naming the target: (1) by the target kind, as `From`; (2) by a marker of the
  target algebra with the kind computed (`p.include::<Pga3d>()`), which needs per-algebra marker
  types and leaves the result's kind out of the code. **Chosen: (1)**, because the kind is what
  the reader needs to know and the compiler checks it. A wrong kind fails with a message
  (`on_unimplemented`) that states the rule and its two common cases.
* **The target kind** is the smallest declared kind holding the image, parts included (a
  VGA3D offset, an intrinsic bivector, is a PGA3D `Direction`; a VGA3D vector an
  `OriginPlane`), slot declarations not (they take part in no product). An inclusion's image is
  a subspace, which a part names exactly, as numga's types do; parts add into and convert to
  their kinds (ADR-054). The homomorphisms keep the non-part kinds, as before.
* **Maps.** The output is carried and the slots are kept, as for the homomorphisms, so
  `pga3d::Point::from_subalgebra(pga2d::Point::slot())` is the inclusion itself as a map, and
  `pga3d::Point::from_subalgebra(m >> pga2d::Point::slot())` a map of the plane's points into
  space. numga also carries a map's inputs (`ι(f)(ι(x)) == ι(f(x))`); in gax that is the map
  composed with the inclusion's left inverse, a projection the caller builds with
  `from_images` (the bending port's `chart`), since a slot's type would otherwise change with
  each input kind and orientation.
* **No `Widen`.** A unit versor is extrinsic, where the inclusion is the homomorphism, and
  `Unit::widen` already carries it wherever a homomorphism is declared.
* **Laws** (laws.md K). The generator proves exactly, for every pair of source kinds and
  before emitting: the products of extrinsic values but the join, the meet among them; `*`, `^`,
  `&`, `⌋` of an extrinsic value with an intrinsic one on its right, the pairing among them; the
  join of intrinsic values; every versor's `>>` on both orientations; `dual` of extrinsic and
  `undual` of intrinsic values. It also tabulated what fails somewhere, which is what the
  orientation rules predict: the join of extrinsic values, the meet of intrinsic ones, and an
  intrinsic value's products with anything on its right but the join (in a pair whose
  dimensions differ by an even number, such as `vga2d` in `sta`, those hold too).
* **Cost.** 3.9 k lines of impls (two per source kind and pair) behind both algebras' features,
  two generic forwards per kind, and a generated test of 1 293 checks (`tests/inclusions.rs`, as
  `tests/homs.rs` is for the homomorphisms).

## ADR-058: Meshes and DEC for the surfaces ports: batches, homology, Regge geometry, materials
*Status: implemented (2026-11-01). Amends ADR-049 and ADR-050. Phase 13.*

* **The problem.** The surfaces ports (Whitney forms, Dirac–Kähler, Regge calculus, frame
  fields, developability, connections) and the fluids and electromagnetism ports on meshes
  shared a local module, `examples/numga/src/shared/simplicial.rs`: numga's batches of local
  incidences, the boundary and interior lists, selection maps, coherent and outward winding, a
  tree–cotree basis of `H₁` and its circulation. Regge calculus wrote a mesh's geometry from its
  edge lengths (areas, corner turns, angle defects) because `Geometry` measured from positions;
  Whitney forms integrated a material through midpoint quadrature because the Galerkin star had
  no material; the forms' multivectors beyond degree 1 (`Σ c_I ∧∇λ`) were written per port.
* **Batches (`mesh::Incidence`).** For each `n`-simplex its `m`-simplices in numga's local order
  (`mesh::corners(n, m)`: corners, the facet facing each corner, or lexicographic subsets), each
  with a sign: `incidence` (unsigned), `oriented` (the stored simplex against the local order),
  `facets` (the induced orientation; numga's `boundary[n, n−1]`, renamed since `boundary()`
  already lists the boundary faces). Stored flat, read by `site(r, j)` and `sign(r, j)`; entry
  `j` as a map, a reading, or all entries weighted and summed (`assemble`), which is how a
  per-corner formula becomes a field map. Considered: a `SparseMap` per entry, as numga's batch
  holds them; the ports read the indices themselves as often as they apply the maps.
* **Boundary, interior, selection.** `exterior(k)` and `interior(k)` (numga's names; the
  `k`-faces of the boundary's `(N−2)`-simplices), and `SparseMap::selection(indices, len)`, a
  scalar map that reads the listed sites, beside `from_diagonal` (numga's `reading`).
* **Orientation.** `Topology::coherent()` (breadth first across the facets, each connected piece
  keeping its first simplex's sense) returns `None` when the result is not oriented: a
  non-orientable or non-pseudomanifold complex, which numga's version returned wound
  inconsistently. `turned()` reverses everything. `Mesh::outward()` (numga's `Mesh.closed`) winds
  a closed hypersurface outward by the sign of the volume it encloses, summed from the model's
  `Measure` of the cones from one of its vertices (any point works for a closed surface), piece
  by piece where numga summed over the whole mesh; for `N` = 2, 3, 4, the model's measure of
  `N + 1` vertices having one coefficient. Surfaces with a boundary have no inside: `None`.
* **A basis of `H₁` (`cycles`, `circulation`).** numga builds generators by tree and cotree on
  closed surfaces. The library's works on any complex: a breadth-first spanning forest of the
  edges; the triangles' boundaries reduced modulo the tree, as rows on the edges off it; those
  edges that are not pivots of an exact elimination over `ℤ/p` close the loops, which run through
  the tree (numga's path order). On surfaces the triangles are taken in reverse breadth-first
  order across the edges off the tree, so that each meets the edge it was reached by first and
  takes it as its pivot without elimination: Eppstein's tree–cotree, near-linear. Elsewhere a
  row is reduced by the pivots it holds, highest key first, under an invariant that keeps the
  pivots triangular (each row holds besides its pivot only pivots of lower keys; rows pivoting
  on a fresh edge get keys above all earlier ones, reduced rows below). With a boundary the
  count is right too (`b₁` over the rationals, so a Möbius strip and a Klein bottle have one
  loop, their torsion invisible as in `betti_numbers`). `circulation(&loops)` is the loops' rows
  alone; numga's `[F + L, E]` stacks `d(1)` above them, which the connections port does.
  Considered: tree–cotree only, for `N = 3`; it needs a virtual outer face per boundary and has
  no analogue on solids, where the elimination costs little.
* **Regge geometry (`Geometry::from_squared_lengths`).** `Geometry` was already intrinsic
  (ADR-050): it reads each simplex's squared distances. The construction now takes them from a
  closure, so a topology with one squared length per edge builds the same geometry with no
  model. It checks every simplex's Gram determinant positive, which by Sylvester's criterion (the
  leading minors are the faces') means the lengths are Euclidean on each simplex; numerically
  degenerate or impossible lengths panic with the simplex named, where a `NaN` would surface far
  away. Considered: `Result`; the ports' lengths come from formulas, as positions do, and
  `Geometry::new` panics on degenerate simplices too.
* **Angles and defects.** `angles()`, each top simplex's interior angles at its `(N−3)`-faces,
  from the gradients' products, `θᵢⱼ = atan2(√(HᵢᵢHⱼⱼ − Hᵢⱼ²), −Hᵢⱼ)` (no cancellation near 0
  or π, where `acos` loses half the digits); laid out as `incidence(N − 1, N − 3)` lists those
  faces, a flat `Vec<T>` like `volumes`. `angle_defects()` subtracts them from a whole turn, or
  half a turn on the boundary (numga's rim convention), which makes Gauss–Bonnet `2π χ` for a
  surface with its boundary's turning included. In any dimension, so on solids it is Regge's
  curvature at the edges. numga's corner *turns* are rotor logarithms, a bivector per corner; the
  library gives the angle, the port keeps its rotors.
* **A material per simplex (`mass_with`).** `M_k = ∫ ⟨Wᵢ, A Wⱼ⟩ dV` with `A` a symmetric form
  on the model's vectors per top simplex (`Scalar<(V, V)>`), evaluated on the barycentric
  gradients in place of their metric products, on `k`-forms through its outermorphism (the
  determinants of the pairings). It needs the gradients as model vectors, so it takes the mesh,
  as `whitney_1` does; `gradients(&mesh, top)` is public now (the reciprocal frame). The volume is
  the metric's, so `(PᵀP)⁻¹` gives the stretched mesh's mass over `|det P|`. Considered: a
  material as a map `V <- V` paired by the model's scalar product, which needs a pairing trait
  per model; a form is the pairing already. Considered: materials as a second set of edge
  lengths (any metric on a simplex is its lengths); intrinsic, but no user has a material that
  way. The isotropic material reproduces `mass` exactly, so `mass` is `mass_with` of the metric.
* **Forms as multivectors.** `Form::vector`, `bivector` and `trivector`, from gradients of any
  type closed under the wedge, the output the wedge's own type (a runtime degree has no single
  result type, so one method per degree; degree 4 has not been needed). The gradients may be the
  model's or their covectors (the ports' points are antivectors and their gradients planes).
* **Points as antivectors (`dec::Distance`, `Position`, `Measure`).** The surfaces ports write
  points as numga's `Point-`: the plane's intrinsic vectors, space's intrinsic bivectors, their
  coefficients the coordinates; they built `Geometry` from `p.undual()`. These positions are a
  model now (`gax::positions`): affine combinations, the squared distance the sum of the
  difference's squared coefficients, measures the joins of the edges over `k!` (an edge, a
  triangle's intrinsic patch, a tetrahedron's intrinsic volume), which carry the VGA measure's
  coefficients and signs (checked on PyDEC's meshes), so `Mesh::outward` and `de_rham` work on
  them too. Hand-written beside the generated algebras, as the other models are.
* **Field-side findings.**
  * `SiteField`'s coefficients default to `f64`, as every kind's since ADR-052 (it said `f32`,
    which no caller relied on: all named the type).
  * A `Field` times a number (`f32`, `f64`, either side, owned or borrowed), as a `SparseMap`
    has since ADR-056, and the same reason for not making it generic. A field is then a state for
    generic steppers: the examples' `rk4` takes `Clone` states, not `Copy` ones, and its `Pair`
    two types, so Dirac–Kähler's waves (an even field on the vertices with a 1-form on the
    faces) step through it instead of a local copy (the right layer for the `Copy` finding was
    the stepper's bound, which was the examples'; the library's part is the arithmetic).
  * `SparseMap::weigh`: scalar cells as weights on a field of any kind, keeping its kind, where
    `&map * &field` gives the product's kind, for a part the whole kind (a scalar times a PGA3D
    `Direction` is a `Point`, so shells cast every gathered force back). A field-level answer;
    parts as product results are the generator's (the parts friction line).
  * Eigen fluids' eigenproblem went through `undual`: its stiffness was a correlation (`Amount <-
    Scalar`, pulled back through the join) and its mass a scalar map, which `eigh` cannot pair.
    The lumped mass is the same correlation now, each dual area as the amount a unit potential
    carries, so the pencil is solved in the join's pairing (ADR-056) with no bridge. Considered:
    a bridge in `eigh` from a scalar metric to a correlation operator; it would pair two
    different cells, where one cell type says what the pencil means.
* **What stays in the examples.** The constructors (numga's torus, icosphere, hex disk,
  subdivision), the edges' sides and corners across (`sides`), the first face at each vertex,
  `parity`: mesh making and port-specific readings, as ADR-049 kept them.
* **Tests.** `tests/meshes.rs` and the fuzz target's shared checks (facets sum to `d`, the
  boundary splits, coherent winding, `b₁` independent closed loops on every random complex),
  `tests/dec.rs` (Regge against PyDEC, angles against the law of cosines and face normals,
  Gauss–Bonnet, the stretched material, forms as multivectors); laws.md §Q, §R.

## ADR-059: Blade products on demand
*Status: accepted, implemented (`gax_gen::algebra`: `Algebra::blade_product`, `Terms`,
`eager_table`; `gax-gen/tests/on_demand.rs`). Phase 14, hypothesis H1.*

`Algebra::new` built the product of every pair of basis blades, by the Chevalley recursion
(ADR-008): `4ⁿ` lists, 262 144 of them in 9D. That table, and nothing in the algebra itself, set
`MAX_DIM = 9`: a 10D table has a million lists, a 16D one four thousand million. The algebras
physics asks for above 9D (so(10), Cl(9,1), Cl(11,3)) use vectors, bivectors and a few more
grades, a few thousand products of the `4ⁿ`.

* **A diagonal metric has a closed form.** The product of two blades of an orthogonal basis
  is one blade, `a ^ b` as bit masks (the factors they share square away), with the sign of
  sorting the factors of `a b` and the squares of the shared ones, and nothing where a shared
  factor squares to zero: a dozen bit operations (the sort's parity from a prefix sum of bits,
  the squares' from two masks where every square is `1`, `−1` or `0`), no memory. Every
  algebra declared with `basis` squares alone takes this path.
* **A general metric keeps the recursion, remembered.** With a `metric` line (CGA's and
  CSTA's null bases) the recursion `(e_i ∧ A') X = e_i (A' X) − (e_i ⌋ A') X` runs as before,
  and each product is stored the first time it is asked for, with those the recursion meets on
  the way. Up to 9D each pair of blades has a slot (a `OnceLock`, 24 bytes: 6 MB for a 9D
  algebra, allocated only for a general metric), read afterwards without a lock or a count;
  above 9D, where `4ⁿ` slots are too many, a map from the pair of masks behind a `RwLock`.
  The generator's jobs run in parallel (ADR-030), and two that compute the same product store
  the same terms.
* **`blade_product` returns `Terms`,** which reads as a slice: a product in closed form has
  no table to borrow from, so no term or one is held inline (the diagonal path never
  allocates); a slot's product is borrowed from the algebra, a map's shared
  (`Arc<[(u32, i64)]>`).
* **What a product costs.** 5 ns on demand, on a diagonal metric and from a slot alike,
  against 1 ns from the old table when it is in cache (`on_demand.rs`, `timings`). The first
  version, with a loop over the factors and the map for every general metric, took 8.5 ns and
  26 ns, and the nine standard algebras regenerated 3.5 % slower (± 5 %) than with the table:
  every symbolic expansion asks for the product of each pair of its blades.
* **The eager builder stays, as the oracle.** `Algebra::eager_table` builds the old table from
  the recursion with nothing remembered. `products_on_demand_match_the_eager_table` compares
  every pair of blades of every algebra the repository declares up to 9D (the standard `.gax`
  files, the test specs and each `algebra!` in the tests, benches and examples: 75
  declarations before this phase, the null bases among them) with it, and for the algebras above 9D the products
  they compute with (a blade of up to three factors times one of up to two, or of all but up
  to two), each by the recursion alone. The oracle of ADR-008, a naive implementation by
  congruence diagonalization, also checks a null basis in 12D now, on its blades of up to two
  factors.
* **Enumerations by grade.** `blades_of_grade` filtered all `2ⁿ` masks; it steps from one mask
  of `k` bits to the next (Gosper). The pseudoscalar and the blade count no longer shift past
  32 bits.
* **Overflow.** A product's coefficient is at most the product of the squares' magnitudes;
  `Algebra::new` refuses a diagonal metric where that product passes 64 bits (seven vectors
  squaring to 1024 would).
* **`MAX_DIM` is 32,** what a `u32` mask holds. What an algebra may declare is limited by what
  is generated for it (ADR-060).

The generated code is unchanged, byte for byte: `gax-regen --check` passes for the nine
standard algebras, and the modules of those 75 declarations, emitted by the generator
before and after, are identical. The regeneration's time and peak memory before and after are
in performance.md, "High dimensions" (H1 in the table below).

Considered: the table up to 9D and products on demand above it (two paths, the second tested
only by algebras nobody had yet; one path, with the table as its oracle, is tested by every
algebra there is). The map alone for every general metric (the first version: a lock, a hash
and a reference count per product, five times the slot's cost). A concurrent map from a crate
(a dependency). `Cow` or a small-vector crate for the return type (`Terms` is fifty lines).

## ADR-060: The dimension is limited by what an algebra declares
*Status: accepted, implemented (`gax_gen::algebra::MAX_DIM` = 32; `gax_gen::emit`: `TERMS_MAX`
= 2¹⁸, `IMPLICIT_FULL_MAX_DIM` = 9, `try_emit`; `gax_gen::modp`; the `gax-probe` binary;
`gax-highdim-tests`: `r100`, `c91`, `r101`, `r113`, `r160`). Phase 14, hypothesis H2. Amends
ADR-022 and ADR-034.*

With blade products on demand (ADR-059) an algebra of ten or sixteen dimensions costs what is
generated for it. A profile of the generator on vectors, bivectors and their complements in
10D to 16D found what still grew as `2ⁿ` or `4ⁿ`:

| What | Grows as | 10D | 12D | 14D | 16D |
|---|---|---|---|---|---|
| The table of blade products (ADR-059) | `4ⁿ` lists | 1.0 · 10⁶ | 1.7 · 10⁷ | 2.7 · 10⁸ | 4.3 · 10⁹ |
| The `Multivector` added to a declaration without one, and its product | `2ⁿ` coefficients, `4ⁿ` terms | 1.0 · 10⁶ | 1.7 · 10⁷ | 2.7 · 10⁸ | 4.3 · 10⁹ |
| The closure of the bivectors under the product, for their inverse and `exp`: the even subalgebra | `2ⁿ⁻¹` blades, each round of products their square | 512 | 2048 | 8192 | 32 768 |
| The square of a general 4-vector `B ∧ B`, expanded in symbols to see whether it is a scalar (the closed forms of `exp` and `log`) | `C(n, 4)²` products of polynomials | 4.4 · 10⁴ | 2.5 · 10⁵ | 1.0 · 10⁶ | 3.3 · 10⁶ |
| The blades of one grade, by filtering every mask | `2ⁿ` per request | 1024 | 4096 | 16 384 | 65 536 |
| Generating the six kinds, after ADR-059 alone | | 1.0 s | 26 s | 77 s, 0.5 GB | 353 s, 1.2 GB |
| Generating them now | | 0.2 s | 0.4 s | 0.6 s, 0.3 GB | 1.1 s, 0.4 GB |

(The last two rows are R(10,0), R(12,0), Cl(13,1) and R(16,0) through `gax-probe`; a 32D
declaration of the same kinds takes 4.9 s and 0.45 GB.) The rules that replace the dimension
limit:

* **Nothing dense is added above 9D.** A declaration without a full kind gets a `Multivector`
  up to 9D, as before (ADR-022). Above, it must say `no Multivector;`: the error names the size
  ("a 10D algebra's `Multivector` has 1024 coefficients and a product of 1048576 pairs of
  them, over the budget of 262144 terms") and says to declare the kinds that are computed with.
* **A product kernel has at most 2¹⁸ terms** (`TERMS_MAX`): the full product of a 9D algebra,
  the largest kernel generated before, so every algebra that compiled still does. A product
  over it is a compile error from `algebra!` that names the two kinds and their sizes and says
  what to do: `no Multivector;` where one of them is the full kind, smaller kinds or a `slot`
  otherwise. The budget counts terms, not pairs of coefficients: the contraction of two 16D
  trivectors is 313 600 pairs and 560 terms, and compiles. An explicitly declared 10D even
  kind (512 coefficients, 262 144 terms) is at the budget and generates (4.7 s, 17 MB of
  code); an 11D one is refused. The count stops at the budget, so a refused product costs no
  more than an allowed one. (A full kind in 9D on a metric that is neither orthogonal nor a
  null basis would have more terms than blade pairs and be refused; none is declared anywhere.)
* **A kind has at most 65 536 coefficients** (the products' tables index them with 16 bits),
  and **the value methods** (the norms, `inverse`, `exp`, `log`, `normalized`), which are read
  off the expansion of `x ~x`, are generated for kinds of up to 512, where that product is
  within the budget; a larger kind keeps its products, casts and maps.
* **The searches stop where no declared kind can hold the result.** The closure of a kind
  under the product grows a round at a time and gives up as soon as no declared kind contains
  it (the bivectors of a grade-limited algebra after one round, instead of the `2ⁿ⁻¹` blades of
  the even subalgebra). Whether a product stays on given blades is first asked at random
  points modulo `p = 2⁶¹ − 1` (`gax_gen::modp::product_within`, sparse points first): a nonzero
  coefficient off those blades proves the answer no (Schwartz–Zippel in the direction that is
  a proof), and only a yes goes on to the exact expansion. A general 4-vector's square in 16D
  is refuted in milliseconds; expanded, it took minutes.
* **`algebra!` reports these as compile errors** at the declaration (`emit::try_emit`; `emit`
  still panics, for the generator's own callers).
* **The stack.** Values and maps stay plain arrays on the stack in every dimension (`gax-core`
  is `no_std`, nothing allocates): a 16D bivector is 120 coefficients, its reflection's dense
  map 115 kB, and the generated maps were already bounded at 2¹⁴ entries (ADR-034). What grew
  was a debug build's frames: rustc inlines `#[inline(always)]` functions without
  optimization too, and every inlined copy keeps its temporaries, about 56 bytes per product
  term and 110 per map entry. A test with seven reflections of 16D bivectors had a frame of
  3.0 MB and overflowed a test thread's 2 MB. ADR-034's rule for products now covers the
  sandwiches: a kernel whose map has more than 1024 entries (`INLINE_MAX`) is `#[inline]`, a
  function of its own (no standard algebra has one: a 6D sandwich on a full multivector has
  at most 924). The largest frame in the 16D tests is then one kernel's, 385 kB, in 10D (whose
  kernels are below the limit) a test's 0.84 MB; each test file runs its checks again on a
  thread with 1 MiB, half a test thread's stack (`on_half_a_test_threads_stack`). A debug
  build of the 14D file went from 6.4 s and 1.2 GB to 3.8 s and 0.8 GB with it. A program
  that needs larger maps than the generated ones (the dense map on 16D trivectors is 2.5 MB)
  builds them where it has an allocator, from `from_images`.

The test algebras (`gax-highdim-tests`, each with `no Multivector;`, scalars, vectors as a
versor, bivectors and the three complements): R(10,0), Cl(9,1) on a null basis, Cl(10,1),
Cl(11,3) and R(16,0). Checked exactly over `ℤ/p` (`common::lie`): so(n)'s bracket (antisymmetry,
Jacobi), its action on vectors (a representation, by infinitesimal isometries, equal to both
contractions), the outer and inner products (Lagrange's identity), the complements and the
Hodge dual with law S, and law L for the unit vectors (the reflection formula, involution,
isometry, equivariance of `∧` and of the bracket, the prepared action). R(10,0)'s bivectors
are also compared with the hand-built route they replace: `e_x e_y ↦ −f_x f_y`,
`e_x e_a ↦ f_x` onto the vectors and bivectors of Cl(0,9), numga's and the particle charges
port's so(10), carries the bracket to the commutator there. Generation, compile time, memory
and kernel timings are in performance.md, "High dimensions"; a debug build of one of these
test files takes 4 to 6 s and 0.8 to 1.2 GB (a 9D one minutes and 4.5 GB), and so(16)'s
bracket runs in 1.0 µs.

Considered: a budget on pairs of coefficients (simple, and it refused the 16D trivectors'
contraction, 560 terms); a larger budget, or a switch to raise it (the full 9D product
already takes minutes and gigabytes to compile; dense kinds above 9D need another
representation, ADR-061 and the proposal of ADR-063); blade masks of 64 bits (no algebra asks
for more than 32 dimensions); boxed values above a size (`gax-core` would need an allocator,
and the values are small: what was large was the frames).

## ADR-061: The matrix representation, and the inverse by LU
*Status: built, the statement `matrix inverse;`. CGA3D and CSTA declare it, by the owner's
decision at Phase 14's gate (2026-12-03); the other standard algebras keep Shirokov's inverse.
`gax-gen/src/representation.rs`, `emit_matrix.rs`; `gax-core/src/division.rs`.*

* **The problem.** A kind without a closed-form inverse takes Shirokov's (ADR-037): `N − 1`
  products in the kind's product closure and a Newton–Schulz step, 2.2 µs for CGA3D's
  `Multivector`, 2.7 µs for CSTA's `Even`, 15 µs for CSTA's `Multivector`. It is not backward
  stable either: measured here, it loses every digit at a condition of `10⁴` in `f64`, and
  `try_inverse` rejects most values from a condition of `10³` on.
* **The representation.** `Cl(p, q)` is the algebra of the `N × N` matrices over `ℝ`, `ℂ` or
  `ℍ`, or two copies of one; which, follows from `(p − q) mod 8`:

  | `(p − q) mod 8` | 0, 2 | 1 | 3, 7 | 4, 6 | 5 |
  |---|---|---|---|---|---|
  | `Cl(p, q)`, `n = p + q` | `M(2^(n/2), ℝ)` | two `M(2^((n−1)/2), ℝ)` | `M(2^((n−1)/2), ℂ)` | `M(2^((n−2)/2), ℍ)` | two `M(2^((n−3)/2), ℍ)` |

  CGA3D, `Cl(4,1)`, is the 4 × 4 complex matrices and CSTA, `Cl(4,2)`, the 8 × 8 real ones.
  An even subalgebra is a smaller algebra, `Cl⁰(p, q) ≅ Cl(p, q − 1)` (`Cl(0, p − 1)` when
  `q = 0`): CSTA's `Even` is `Cl(4,1)` again, 4 × 4 complex, and CGA3D's `Even` the 2 × 2
  quaternion matrices.
* **The construction** (`Representation::new`) is left multiplication on a minimal left
  ideal, in four steps: an orthonormal basis (a null pair `eo, ei` with `eo · ei = c` becomes
  `eo ± (c/2) ei`; blades change by the exterior powers, with coefficients `±1` and `±½`); for
  an even part, the relabelling of the even blades as the blades of the smaller algebra
  (`e_x e_a` its generators, `a` a vector of square `−1` if there is one); a largest set of
  basis blades `t₁ … t_k` that commute, square to `+1` and are independent, whose
  `f = ∏ (1 + t_j)/2` is a primitive idempotent; and the action of each blade on the basis
  `e_r f` of `Cl f`, a monomial matrix with entries `±1, ±i, ±j, ±k` (the blades that commute
  with every `t_j` act from the right as the division algebra). Where the pseudoscalar is
  central of square `+1` the ideal carries half of the algebra, and the second block is the
  same representation after the grade involution. Supported: basis vectors of square `±1`,
  orthogonal but for null pairs of inner product `±1`. A degenerate algebra is not a matrix
  algebra, and keeps Shirokov's inverse with its nilpotent split.
* **What is proved, and when.** Every time the generator builds a representation, exactly, in
  integers and halves: the basis change is an algebra homomorphism (`J(e_i e_B) = J(e_i) J(e_B)`
  for every basis vector and blade, the left product by the declared algebra's own
  `blade_product`) and invertible; the even relabelling is a homomorphism onto the even blades;
  `φ(1) = 1` and `φ(e_i) φ(e_S) = φ(e_i e_S)` for every vector and blade, which gives
  `φ(a b) = φ(a) φ(b)` for all `a` and `b` since the vectors generate the algebra; the field,
  the size and the number of blocks are those of the table; the emitted program of `φ`,
  expanded into linear forms, is that `φ`; and the program of `φ⁻¹` after it is the identity.
  A failed check panics: the code is not emitted. `gax-gen/tests/representation.rs` adds every
  signature up to 8D in both orders of the basis (and five of 9D), whole and even, seven null
  bases, and the programs run over `Fp` at random points against the algebra's product with
  `gax-core`'s formulas for the entries.
* **As code** `φ` is one Walsh–Hadamard transform per coset of the group of the `t_j`:
  `k 2ⁿ` additions and subtractions (64 for CGA3D, 192 for CSTA; 448 as plain sums), no
  multiplication. A null pair adds three operations per pair of coefficients it mixes, one of
  them a halving. `φ⁻¹` is the same transform and one multiplication of each coefficient by a
  power of two. A kind that holds only some blades gets the program with its zeros folded.
  Both are private functions of the kind, `matrix_form` and `of_matrix_form`.
* **The inverse** is `φ⁻¹(φ(x)⁻¹)`, with `gax-core`'s new `division::inverse`: LU with
  partial pivoting over `T`, `Complex<T>` or `Quaternion<T>` (the trait `Division<T>`: the
  inverse and the size of an entry, over `Entry<T>`, the sums and products that any coefficient
  type has and `division::matmul` needs). It
  keeps the lane contract of `linalg` (ADR-017): branches on the data only for a scalar
  coefficient, selects otherwise, the same pivot rule and operation order in both, so each
  lane has the scalar's bits (`solver_lanes`, also on nearly singular matrices). Pivots compare
  by the sum of the magnitudes of an entry's parts; the multipliers stand on the left and the
  pivots' inverses are applied from the left, so that the factorization is one over the
  quaternions too; an entry's inverse scales by its largest part first, so nothing is squared
  that could overflow, and `x` needs no scaling beforehand.
* **`try_inverse`** keeps its contract (ADR-037): `None` where a coefficient of the residual
  `x x⁻¹ − 1` is above `√ε` in any lane, or the inverse is not finite. The residual is that of
  the matrices, `φ(x) φ(x)⁻¹ − 1`, taken back by `φ⁻¹`.
* **The statement.** `matrix inverse;` in a declaration replaces the general inverse, and only
  it: a kind with a closed form keeps it (CGA3D's `Even`, 61 ns), and so does a kind whose
  product closure is not held exactly by the whole algebra's kind or its even part, or whose
  metric has no representation. It applies to every kind whose inverse lies in such a kind,
  the sparse ones included (CSTA's `Bivector`, `Trivector`, `Quadvector` and `Odd` take it
  too): Shirokov runs in the closure and costs them what it costs the dense kind, so they
  gain as much. Law N covers the kinds as before (`inverse_general`).
* **The standard algebras.** CGA3D and CSTA declare the statement: the `inverse` and
  `try_inverse` of CGA3D's `Multivector` and of CSTA's `Bivector`, `Trivector`, `Quadvector`,
  `Even`, `Odd` and `Multivector` are by LU. For their users: the same inverse within
  rounding times the condition, not the same bits; and `try_inverse` is `None` for fewer
  values: in `f64`, Shirokov's residual failed on most values from a condition of about 10³
  (and on some from 30), where LU inverts them to the condition and accepts them up to about
  10⁷ (zero divisors, zero and values that are not finite have none, as before). The other
  standard algebras keep Shirokov's: PGA's metric is
  degenerate and has no representation, and the general inverses of the rest are small (8 or
  16 coefficients, 0.26 µs for PGA3D's `Multivector`) and were not measured.
* **Measured** (performance.md, "The inverse in matrices"): in `f64`, CGA3D's `Multivector`
  from 2.31 µs to 128 ns (18 times), CSTA's `Even` from 2.65 µs to 121 ns (22 times), CSTA's
  `Multivector` from 14.6 µs to 282 ns (52 times); `try_inverse` 12 to 27 times; in `f32` 15 to
  62 times; the even parts of R(7,0) and R(8,0) 87 and 254 times (178 µs to 700 ns). The error
  by LU is 2 to 5 `ε` times the condition at the median, up to a condition of 10¹⁴;
  Shirokov's with its Newton–Schulz step is as accurate up to a condition of about 30 and has
  no correct digit from 10⁴ (30 in `f32`).
* **Considered.** The regular representation (left multiplication on the algebra itself,
  `2ⁿ × 2ⁿ` real): 32³ or 64³ operations, slower than Shirokov. Complex and quaternion
  matrices as real ones of twice and four times the size: eight and sixty-four times the
  work of the factorization. QR instead of LU: about twice the cost, for a stability that
  partial pivoting already has in practice at these sizes. More Newton–Schulz steps for
  Shirokov: they converge only from a residual below one, which the recursion does not reach
  at a condition of `10⁴`. Matrices as the kinds' storage: a different library (the blades are
  what the kinds are named for).

## ADR-062: Geometric products through the matrix representation
*Status: built, opt-in (Phase 14, WP4): the statement `matrix products;`. No standard algebra
declares it. The dense products of CGA3D and CSTA would be 5 to 15 times faster with it
(measured below), at the price of the rounding described here: a decision for the owner, not
taken.*

* **The question.** The product of two dense kinds is a table of `4ⁿ` terms for a whole
  algebra of `n` dimensions and `4ⁿ⁻¹` for its even part: 65 536 for the even part of 9D,
  41 µs. In the matrix representation of ADR-061 the same product is `blocks · N³ · d²`
  multiply-adds (`N² d · blocks = 2ⁿ`, so about `2^{3n/2}`: 4096 for that even part, 16 × 16
  real) between three changes of basis of `k 2ⁿ` sums each. Somewhere the matrices win.
* **The statement.** `matrix products;` in a declaration: every geometric product (a pair of
  kinds and the kind of their result) is emitted as a product of matrices where a rule fitted
  to timings says it is the cheaper way, and as its table of terms elsewhere.
  `matrix products always;` takes the matrices for every geometric product the representation
  holds, whatever its size: for the tests and for the benchmark the rule comes from. Without
  the statement nothing changes (`gax-regen --check`). The other products (`^`, `|`, `&`, the
  contractions, the commutators) stay tables: they are not products of the matrices.
* **What is emitted** (`gax-gen/src/emit_matrix.rs`), as functions of the module on plain
  arrays of coefficients: per kind and part, `{kind}_to_{part}_matrices` (`φ`, with the zeros of
  a kind that holds only some blades folded) and `{kind}_of_{part}_matrices` (`φ⁻¹` onto the
  blades of a result kind only: the steps the other blades would need are left out); per pair
  of kinds, `{a}_{b}_by_matrices`, `φ⁻¹(φ(a) φ(b))` with `gax-core`'s `division::matmul` over
  `T`, `Complex<T>` or `Quaternion<T>`. The part is the even subalgebra where both factors
  and the result hold only even blades (half the size, an eighth of the multiplications),
  the whole algebra otherwise. The impl of `Gp` calls it through `by_entries`, as the tables do
  above `SLOT_UNROLL_MAX`: once for values, once per pair of slot entries for maps.
* **That it is the product** is proved when the code is generated, not sampled: `φ` is an
  isomorphism (ADR-061, checked exactly every time a representation is built); the program of
  `φ⁻¹` onto a kind is checked against the definition of `φ` on every represented blade (it
  returns one at that blade's coefficient where the kind has the blade, and zero elsewhere);
  and the kind of the result holds every blade the product can have (it is the table's). So
  each coefficient is the polynomial of the table. On top of that the tests compare the two
  paths at random points of `ℤ/p` and on small integers in `f32` and `f64`, where neither
  rounds (`tests/matrix_products.rs`, seven algebras, all three fields, one and two blocks,
  null bases, sparse factors and results).
* **Rounding** (numerics.md, "The guarantee per tier"). A coefficient of the result is within
  `K u ‖a‖₁ ‖b‖₁` of the exact one, `K = (N + d − 1 + 3 (k + p)) 8ᵖ` with `2ᵏ = N · blocks`
  and `p` null pairs: 28 for the even part of 9D, where the table's sum of 256 terms has a
  bound of 256 on the terms of one coefficient, summed in a loop as it is there (9 as a
  balanced tree). What changes in kind is the zeros: a coefficient whose terms cancel exactly
  in the table (`a a` of a vector has no bivector part, bit for bit) is rounding noise of
  that size here. A `Unit`'s drift stays what it was in order (`K u` a product in place of
  the table's: 3.3e-15 against 1.6e-15 after a thousand unit rotors in `f64`); the
  `check-units` test's own `u ~u` goes through the matrices where the versor is too large
  for a fused kernel, and stays far inside its `√ε`.
* **Lanes, `Strict`, `deterministic`.** `matmul` multiplies and adds in one fixed order and
  fuses nothing, so the matrix path gives the same bits with and without `deterministic`, on a
  scalar and in every lane, and `Strict<T>` gives the bits of `T` (tested on every SIMD level).
* **Symbolic coefficients.** The constants of `φ⁻¹` are written `T::from_i64` and
  `T::from_ratio`, exact in `Fp`, `Sym` and the jets. A kernel traced with `gax::trace` goes
  through the matrices as numbers do: what is traced is what would run, and the tracer's own
  simplifier and its verification see the polynomial either way (tested: the traced program
  equals the table's product). The WGSL modules are generated from the tables and are not
  touched by the statement.
* **Measured** (performance.md, "Products in matrices"; in `f64`, and in `f32` the ratios
  are 0.9 to 1.6 times these): the even part of R(9,0) from 41 µs to 1.16 µs, 35 times (H4
  asked for under 5 µs), the whole algebra of R(9,0) from 166 µs to 4.3 µs; in 8D 18 and 37
  times for the even part and the whole, in 7D 10 and 23, in 6D 7 and 8.4, in 5D 1.3 and 4.7,
  and 1.4 for the whole algebra of 4D. The even part of 4D, two quaternions against 64 terms,
  is slower through the matrices (0.69 of the table's speed, 0.73 in `f32`). The crossover is
  near 256 terms, lower than H4 guessed (below 6D). On a null basis the changes of basis cost
  more: CGA3D's `Even` (16 coefficients) is as fast either way, its `Multivector` 5 to 7
  times faster through the matrices, CSTA's `Even` 6 times and its `Multivector` 11 to 15
  times (1.62 µs to 141 ns in `f64`).
* **The rule** of `matrix products;` (`ProductCost::worth`): a product goes through the
  matrices when `4 T > 3 (M + S) + 200`, for a table of `T` terms against `M` multiply-adds
  of the matrix products and `S` sums of the three changes of basis. Four terms of a table
  cost what three operations through the matrices do, and going through them at all costs
  about fifty terms: fitted to the dense products above, whose crossover it reproduces
  (`gax-gen/tests/matrix_products.rs`: the even part from 5D and the whole algebra from 4D).
  A sparse factor against a dense one has few terms and a matrix product of full size, and
  keeps its table. The timings do not tell a multiply-add from a sum, and are one machine's;
  where it matters, `matrix products always;` and a benchmark decide.
* **Considered.** Choosing per coefficient type (`if const`) so that a symbolic coefficient
  takes the table: for the tracer a sum of symbols is as large as its terms, so the matrices
  of sums multiply out into more work than the table's terms, for the same polynomial in the
  end. Not built: both paths would be compiled for every product, and the cost is build time
  of a traced kernel, which was not measured. Strassen's
  and other fast products of the matrices: not at `N ≤ 16` in floating point (ADR-065 looks
  at fewer multiplications by coefficient type). Odd times odd through the even
  part's matrices with a fixed vector factored out (half the size again): not built; such a
  pair takes the whole algebra's matrices when the rule finds them cheaper. The plain
  sandwiches of the large versors, `(v x) ~v` from two tables of their own (ADR-034): two
  matrix products would serve there as well, not built.

## ADR-063: Above 9D: rotations by so(n), spinors on an ideal, dense kinds as matrices, degenerate algebras as a product
*Status: proposed (Phase 14, WP5). A design, sized; nothing of it is built.*

Above 9D an algebra declares its kinds (ADR-060), and a rotor is not one of them: the even
part has `2ⁿ⁻¹` coefficients and its sandwich `4ⁿ⁻¹` terms. Four proposals follow, each with
what it costs at 10D, 11D, 12D, 14D and 16D. The matrix forms are those of ADR-061's table,
which the generator's `representation::classify` computes and proves; a count of
multiply-adds is that of the plain loops, in `f64`.

* **1. Rotations on vectors by the so(n) matrix.** A bivector `B` acts on vectors by the
  commutator, `v ↦ B × v`, a `Vector<(Vector,)>` map (`B.commutator(Vector::slot())`, already
  generated: `gax-highdim-tests` checks its bracket laws at 10D to 16D). The rotation of `exp(B)` on
  vectors is the exponential of that map, never the rotor. Three pieces:
  * `linalg::expm` for a square array: scaling and squaring around a Padé approximant (degree
    13 in `f64`, 7 in `f32`: six and four products and one LU solve, then `s` squarings). The
    lane contract holds: each lane scales by its own `2⁻ˢ` (a select) and the squarings run to
    the largest `s`, each lane keeping its value by select once its own count is reached.
  * `Map::exp()` on maps from a kind to itself, by `expm`; with a metric that is not
    Euclidean the same code gives `SO(p, q)`.
  * Bivectors (and any grade 2 value) rotate by congruence, `R B Rᵀ` on the bivector's own
    skew map: `2n³` multiply-adds and `n²` coefficients of stack, against the materialized
    `outermorphism::<Bivector>()`, a `Bivector<(Bivector,)>` of `C(n,2)²` coefficients that
    stays available for whoever wants the map itself.

  | | 10D | 11D | 12D | 14D | 16D |
  |---|---|---|---|---|---|
  | vector, bivector coefficients | 10, 45 | 11, 55 | 12, 66 | 14, 91 | 16, 120 |
  | the so(n) map: coefficients, bytes | 100, 800 | 121, 968 | 144, 1152 | 196, 1568 | 256, 2048 |
  | apply to a vector (multiply-adds) | 100 | 121 | 144 | 196 | 256 |
  | `expm`: 8 products and a solve | 9.7 k | 12.9 k | 16.7 k | 26.5 k | 39.6 k |
  | a bivector by congruence | 2.0 k | 2.7 k | 3.5 k | 5.5 k | 8.2 k |
  | `outermorphism::<Bivector>()`: coefficients, bytes | 2025, 16 k | 3025, 24 k | 4356, 35 k | 8281, 66 k | 14 400, 115 k |
  | for comparison, the rotor: coefficients, bytes | 512, 4 k | 1024, 8 k | 2048, 16 k | 8192, 64 k | 32 768, 256 k |
  | and the terms of its sandwich's second product | 2.6 × 10⁵ | 1.0 × 10⁶ | 4.2 × 10⁶ | 6.7 × 10⁷ | 1.1 × 10⁹ |

  No heap, and a stack of a few kilobytes: `no_std` as it is.
* **2. Spinors as a kind.** A statement `spinor Psi;` declares the kind of a column of the
  even part's matrices (`pinor Psi;`: of the whole algebra's): the coefficients of `x f` in the
  basis `e_r f` of the minimal left ideal that `Representation` builds, `N` entries over `ℝ`,
  `ℂ` or `ℍ`, `N d` real coefficients. Generated for it, from the monomial matrices `φ(e_i)`
  (the gamma matrices, which `Ideal::act` already computes and proves):
  * `Bivector * Psi`, `Vector * Pinor` and every declared kind's action: a signed term table
    as for any product, one term per blade and coefficient (`C(n,2) N d` for a bivector), so
    the kernels, the budget of ADR-060 and the open slots are the existing ones, and
    `B * Psi::slot()` is the generator as a `Psi<(Psi,)>` map;
  * the right action of the division algebra as methods (`i()` for a complex structure,
    `i() j() k()` for a quaternionic one): signed permutations;
  * the halves where the representation has two blocks (the pseudoscalar central of square
    `+1`): `Psi` is declared as two kinds, the Weyl (or Majorana–Weyl) spinors, and a vector
    maps one to the other;
  * the invariant pairings `⟨ψ, χ⟩`, the forms that the reverse and the Clifford conjugate
    leave on the ideal, as signed permutation forms (`N d` terms each), with the claim
    `⟨x ψ, χ⟩ = ⟨ψ, x̃ χ⟩` proved at generation time like `φ` itself;
  * `exp(B)` on a spinor without the rotor: the action of the exponential by its scaled Taylor
    series (Al-Mohy and Higham), some twenty applications of the term table, and for the
    matching rotation of vectors `expm` of piece 1.

  | | R(10,0) | Cl(9,1) | Cl(10,1) | R(12,0) | Cl(10,2) | Cl(11,3) | R(16,0) |
  |---|---|---|---|---|---|---|---|
  | the whole algebra | `M₃₂(ℝ)` | `M₃₂(ℝ)` | 2 `M₃₂(ℝ)` | `M₃₂(ℍ)` | `M₆₄(ℝ)` | `M₁₂₈(ℝ)` | `M₂₅₆(ℝ)` |
  | its even part | `M₁₆(ℂ)` | 2 `M₁₆(ℝ)` | `M₃₂(ℝ)` | 2 `M₁₆(ℍ)` | 2 `M₃₂(ℝ)` | 2 `M₆₄(ℝ)` | 2 `M₁₂₈(ℝ)` |
  | `spinor`: real coefficients | 32 (16 over ℂ) | 16 + 16 | 32 | 64 + 64 | 32 + 32 | 64 + 64 | 128 + 128 |
  | `pinor`: real coefficients | 32 | 32 | 32 + 32 | 128 | 64 | 128 | 256 |
  | `Bivector * Psi`, terms (one half) | 1440 | 720 | 1760 | 4224 | 2112 | 5824 | 15 360 |
  | `Vector * Pinor`, terms | 320 | 320 | 352 | 1536 | 768 | 1792 | 4096 |
  | `exp(B) ψ`, twenty applications | 29 k | 14 k | 35 k | 84 k | 42 k | 116 k | 307 k |
  | bytes of a spinor (`f64`) | 256 | 128 | 256 | 512 | 256 | 512 | 1024 |

  The largest kernel, 15 360 terms, is a seventeenth of the budget; it becomes a table loop
  above `UNROLL_MAX` like any product.
* **What it removes from the numga ports** (the four that work with spinors by hand):
  * `quantum_particle_charges` (Spin(10)): the stand-in algebra (Cl(0,9) for Cl(10,0)'s even
    part, with the sign rules of `direction`, `even_blade` and `even`), the ideal built by hand
    (`IDEAL_BLADES`, `projector()`, `DIMENSION`, `COPIES`, the hand-signed chart of `State`),
    `action()` through a 512-coefficient `Multivector` and a factor of 16, and the
    pseudoscalar used as the imaginary unit: `State` becomes the declared spinor of R(10,0),
    an action is `B * State::slot()`, and no dense kind is declared at all. The sector
    projectors and the generators' lists are the physics and stay.
  * `quantum_stabilizer` (Cl(4,4), `M₁₆(ℝ)`): the idempotent `projector("a") * … ("dg")`, the
    chart, `embed`, `act` and its factor of 16, the pairing by the blades `cdeh` and `efgh`
    with its `#[allow(clippy::disallowed_methods)]`. Its operators, each a dense 256-coefficient
    `Multivector`, are piece 3's subject (16 × 16 real matrices; the errors are blades, signed
    permutations). The closed-form `turn` stays.
  * `math_spin_groups`: only the classification it finds numerically (`eigvals` of the
    pseudoscalar's action: "two halves" or "complex") becomes something the types say. Its
    twelve algebras instead of one Cl(6,3), and `from_images` instead of 6D slot products, are
    compile cost, which this does not touch.
  * `quantum_two_spins`: nothing. Its workaround is a tensor product of two algebras in one
    R(6,0), with a correlator ideal identifying the two imaginary units; none of these pieces
    is a tensor product.
  * Piece 1 serves none of the four (none rotates vectors above 6D); it serves the so(n) tests
    of `gax-highdim-tests` and whoever takes a 10D rotation to its vectors.
* **3. Dense kinds above 9D.** A kind that holds the whole algebra or its even part, where
  the blade product is over the budget, stored in matrix form:
  * *Storage.* The kind's coefficients are the entries of its matrices, `2ⁿ` (or `2ⁿ⁻¹`)
    numbers either way; `blade(m)` reads one coefficient (`N d` signed sums, a row of `φ⁻¹`).
    Conversion to and from the grade kinds (`Vector`, `Bivector`, …) is `φ` restricted to
    them, as generated for `matrix inverse;` today.
  * *Transforms as loops.* The whole `φ` is `k 2ⁿ` sums in `k` butterfly passes, in place,
    over a static table of the `n` gamma matrices (`n N` entries of a column and a unit with
    its sign: 8 KB at 16D) instead of straight-line code (ADR-061's programs would be half a
    million statements at 16D).
  * *Products* are matrix products in loops, `N³ d²` multiply-adds; `inverse` is LU as in
    ADR-061; `exp`, `log` and `sqrt` are the matrix functions (`expm` of piece 1 over
    `Division`; inverse scaling and squaring; Denman–Beavers), about 8, 30 and 15 products'
    worth.
  * *Where the coefficients live.* `gax-core` is `no_std` without a heap, and a kind is a
    `Copy` array. Up to 4096 coefficients (32 KB) that stays as it is. Above, by-value
    operators are not generated (each temporary would be a copy on the stack: a 16D value is
    512 KB, a 2 MB thread stack holds three); the kind gets the by-reference forms
    `mul_into(&self, &rhs, &mut out)`, `inverse_into`, `exp_into`, and the caller owns the
    storage: a `static`, an arena, or a `Box` under a new `alloc` feature of `gax-core` (which
    `std` would imply), with `Kind::boxed_zero()`. The compile error for `a * b` names the
    `_into` form.

  | | R(10,0) | Cl(10,1) | R(12,0) | Cl(11,3) | R(16,0) |
  |---|---|---|---|---|---|
  | coefficients, bytes (`f64`) | 1024, 8 K | 2048, 16 K | 4096, 32 K | 16 384, 128 K | 65 536, 512 K |
  | matrix form | `M₃₂(ℝ)` | 2 `M₃₂(ℝ)` | `M₃₂(ℍ)` | `M₁₂₈(ℝ)` | `M₂₅₆(ℝ)` |
  | terms of the blade product | 1.0 × 10⁶ | 4.2 × 10⁶ | 1.7 × 10⁷ | 2.7 × 10⁸ | 4.3 × 10⁹ |
  | matrix product (multiply-adds) | 33 k | 66 k | 524 k | 2.1 M | 16.8 M |
  | `φ` (sums) | 5.1 k | 12 k | 20 k | 115 k | 524 k |
  | the even part: coefficients, form | 512, `M₁₆(ℂ)` | 1024, `M₃₂(ℝ)` | 2048, 2 `M₁₆(ℍ)` | 8192, 2 `M₆₄(ℝ)` | 32 768, 2 `M₁₂₈(ℝ)` |
  | the even part: matrix product | 16 k | 33 k | 131 k | 524 k | 4.2 M |
  | stack of one product by value | 24 K | 48 K | 96 K | not generated | not generated |
  | heap or caller's storage per value | none | none | none | 128 K | 512 K |
* **4. Degenerate algebras as a product.** `Cl(p, q, r) ≅ Cl(p, q) ⊗̂ Λ(ℝʳ)`, the graded
  tensor product. With one null vector `e₀`, `x = a + e₀ b` for `a`, `b` in `Cl(p, q)`, and
  `(a + e₀ b)(c + e₀ d) = a c + e₀ (â d + b c)`, `â` the grade involute: three products in
  `Cl(p, q)` instead of four (the fourth holds `e₀²`). In matrix form that is three matrix
  products, the involute for one more pass of sums in `φ`. With `r` null vectors: `3ʳ` products
  instead of `4ʳ` (the pairs of disjoint subsets). The inverse is
  `(a + e₀ b)⁻¹ = a⁻¹ − e₀ â⁻¹ b a⁻¹`: one LU and two products; for any `r`, ADR-037's
  nilpotent split with the body's inverse by LU, the series `Σ (−a⁻¹ n)ᵏ a⁻¹` unchanged. An
  even part is the same algebra one dimension down (`e_x e_a` with `a` not null keeps the null
  vectors null), so it takes the same route.
  Where it pays: where the body `Cl(p, q)` is past the crossover of the matrix products
  (ADR-062), which is the 7D and 8D PGA of `gax-highdim-tests` (the 256-coefficient
  `Multivector` of `Cl(7,0,1)`: three products of 8 × 8 complex matrices, 6 k multiply-adds
  against 49 k terms) and every dense degenerate kind above 9D, where nothing else exists. Not
  3D PGA: a motor times a motor is 48 terms.
* **Order of work, were it built.** Piece 2 first (it removes the most hand-written code and
  needs only the term tables), then `expm` and piece 1, then piece 4 for the inverse of the
  dense PGA kinds, and piece 3 last: it is the only one that changes what a kind is.
* **Not proposed.** Rotors above 9D in any blade form. A tensor product of algebras as a
  declaration (what `quantum_two_spins` would want). A second storage for the kinds up to 9D.

## ADR-064: Lower bounds on a sandwich kernel's multiplications, from flattening ranks
*Status: built, as a report (Phase 14, WP6): the last column of docs/kernel-costs.md and its
closing section, `gax-gen/src/bounds.rs`. No kernel is changed by it.*

* **The question.** kernel-costs.md says what each sandwich kernel costs. It did not say what
  any program for the same polynomials would have to cost, so a large count could not be told
  from a wasteful one.
* **The tensor.** A kernel `v >> x` computes `P_l = Σ t[i][j][k][l] v_i v_j x_k`: quadratic in
  the versor's coefficients, linear in the passenger's, with `t` symmetric in `i` and `j`. For
  a `Unit` versor the kernel is what the unit condition has reduced it to (ADR-020), which may
  keep terms without the versor; `t` is its part of degree two in the versor, and the bound is
  for programs of those polynomials, not of their class modulo `v ~v = 1`: another
  representative could be cheaper.
* **The flattenings.** Cut the tensor's four indices in two and read it as a matrix. With the
  versor as two slots: `i` against `(j, k, l)` (*versor*), `k` against the rest (*passenger*),
  `l` against the rest (*output*: the outputs that are linearly independent as polynomials),
  `(i, k)` against `(j, l)` (*mixed*). With the versor as one quadratic slot, the pair `i j` as
  one index over the monomials: `i j` against `(k, l)` (*quadratic*: the entries of the map's
  matrix that are linearly independent as quadratic forms), and the passenger's and the
  output's again. (`(i, j)` against `(k, l)` with two slots is the quadratic one, `t` being
  symmetric, and `(i, l)` against `(j, k)` is the mixed one transposed.) There are no other
  cuts.
* **The ranks** are taken over `ℤ/p`, `p = 2⁶¹ − 1`: a matrix of rationals with small
  denominators has at least the rank of its image there, so a bound from them stays one. A
  flattening is nearly block diagonal (a product of blades is one blade, or two on a null
  basis), and is eliminated block by block; a block much wider than high is first multiplied
  by a fixed pseudo-random matrix down to its height, which loses rank with a chance of about
  `height / p` and cannot add any. The tensor is read off the program itself, run over
  `ℤ/p` on sparse polynomials of the model's degrees (`Tensor::of_program`); a debug build
  checks it against the program's polynomials over the rationals, as the tests do for every
  kernel of six small algebras.
* **Two models, and where the bound halves.**
  * *Bilinear rank.* Were the versor's two slots and the passenger three separate inputs whose
    products do not commute, a program would be a sum of products of a form in one input and
    a form in the others, and every flattening's rank would be at most the number of such
    products: the classical bound of the rank of a tensor by its flattenings. That is the
    model of the products of two different values (`a * b` of two kinds: the count of terms
    of a bilinear algorithm).
  * *Commutative straight-line programs.* A kernel has the versor twice, and `v_i v_j` is one
    multiplication for both `(i, j)` and `(j, i)`: the product of two linear forms `u` and `w`
    in the versor is the symmetric form `u ⊗ w + w ⊗ u`, of rank two in the versor's
    flattening. There a multiplication counts twice, and the bound from that rank is half of
    it. (The classical statement: a commutative algorithm of `M` multiplications for bilinear
    forms gives a bilinear one of `2M`.) This is the model of the bound.
* **The bound.** For programs in which no value has a degree above two in the versor or above
  one in the passenger, going by the degrees of its operands (`bounds::in_model` checks each
  generated program, and a program outside it gets no bound). Their multiplications of two
  values that depend on the inputs are of four kinds, by those degrees: `A`, two values linear
  in the versor; `B`, one linear in the versor and one linear in the passenger; `C`, one
  quadratic in the versor and one linear in the passenger; `D`, one linear in the versor and
  one of the degrees of `B`'s results. Only the parts of highest degree of the factors reach
  the outputs' part of degree two in the versor, so that part is a sum of products of kinds `C`
  and `D`, of quadratic forms that are sums of `A`'s products and of bilinear forms that are
  sums of `B`'s. Counting what each kind can add to each rank:
  * `passenger ≤ B + C`: a product of kind `C` brings one form in the passenger, and all of
    kind `D` together only those of the products of kind `B`;
  * `output ≤ C + D`;
  * `versor ≤ 2 A + B + D`, the halving above;
  * `quadratic ≤ min(A, C) + D · min(B, m, n)`, `m` and `n` the numbers of coefficients of
    the versor and the passenger: a product of kind `D` is a linear form times a value of
    kind `B`'s span, whose rank as a bilinear form is at most `min(B, m, n)`;
  * `mixed ≤ 2 A C + D (1 + min(B, m, n))`: a quadratic form of `A` products times a form
    in the passenger is `2 A` terms of rank one there. With `r` the rank this leaves for
    them, `A + C ≥ 2 √(A C) ≥ √(2 r)` turns the product into a sum.

  The bound is the least `A + B + C + D` satisfying all five. For the matrix of the map path,
  which has no passenger, every multiplication is of kind `A` and the bound is
  `max(quadratic, ⌈versor / 2⌉)`: one new quadratic form per multiplication.
* **What it counts against.** The multiplications of two values that both depend on the
  inputs. kernel-costs.md's "mul" also counts products with constants (a factor 2 is one), so
  the comparison is with a count the generator takes for it (`in_model`), shown in the column
  beside the bound. `Bound::of` asserts that no program is under its bound: every regeneration
  checks the derivation against every kernel.
* **What it is not.** A bound from ranks need not be reached, and this one is weak where the
  inequalities let one multiplication serve several ranks at once that no program combines.
  A quaternion rotating a vector: the bound is 6, three products of kind `B` and three of
  kind `D`, and no program has 6, for it would make the rotation's matrix a product
  `Δ diag(L) β diag(M) N` of constant matrices and linear forms, and its determinant
  `(v ~v)³` a product of six linear forms. Far above the bound marks where a better program
  could exist, not that one does. Ranks do not see the signature either: over the reals a
  definite form in `r` variables takes `r` multiplications (a product of two real linear
  forms is indefinite or a square), where the bound, which would hold over the complex
  numbers too, says `⌈r / 2⌉`: 2 for the four squares of a rotor's norm. And it does not
  cover a program with a division, or one that lets terms of a higher degree cancel.
* **Measured** (docs/kernel-costs.md, "Against the lower bounds": the 798 kernels of the
  standard algebras, each with a value path and a matrix; every one of the 1596 programs is
  in the model and has a bound).
  * *The matrices* are close to what ranks allow: 329 of the 798 have exactly their bound and
    the median has 1.14 times it (the farthest 6.5 times).
  * *The value paths* are not: 36 have exactly their bound, the median has 2.5 times it and
    the farthest 12.6 times. At the top are the large versors on a null basis: CGA3D's
    `Even >> Bivector` with 252 multiplications against 20, CSTA's `Motor >> Trivector` with
    372 against 30, and by difference CSTA's `Motor >> Multivector` with 752 against 76. How
    much of that is the bound's weakness (the one of the quaternion above, at a larger size)
    and how much the program's is not known. The 252 of `Even >> Bivector` are the 152 of its
    matrix and 100 more, the entries of a 10 × 10 matrix: what building the matrix and
    applying it costs. The list says where to look first, were a kernel to be rewritten;
    none is.
  * *The mixed flattening* decides 16 of the 798 value bounds; the other four ranks give the
    rest.
  * *Regenerating.* The ranks cost little: at most a tenth of a second of STA's second of
    emission, and no kernel's take half a second. The generator is nonetheless measured
    faster with them than before, because of what they brought to light
    (performance.md, "High dimensions (Phase 14)"): the first build with the new module took
    30 % longer for STA and CGA2D, all of it in the laws, which it does not touch. The module
    had changed how the crate is split into codegen units, and with that what is inlined
    into the laws' loops. `gax-gen` is now built as one unit in release builds: 7 % faster
    than before for those two algebras and 5 % for CGA3D, bounds included.
* **Considered.** The border rank and bounds from Koszul flattenings (Landsberg–Ottaviani):
  stronger for tensors of three large slots, but for limits of programs, which a kernel in
  floating point cannot use; left out. The substitution method (fix a coefficient of the
  versor and recurse): it can beat a flattening by a small additive term, at the cost of a
  search per kernel. A bound modulo the unit condition for `Unit` kernels: the rank of a
  flattening is not defined on a class of polynomials without choosing a representative, and
  minimizing it over the ideal is a problem of its own.

## ADR-065: Schemes of fewer multiplications, by coefficient type
*Status: built as an experiment, opt-in (Phase 14, WP7): the statement `schemes;`. No standard
algebra declares it and none should: where a scheme is faster it pays in rounding (below).*

* **The question.** Some products have known schemes with fewer multiplications than their
  table has terms: two complex numbers in 3 instead of 4 (Karatsuba), two quaternions in 8
  instead of 16, two dual quaternions (PGA3D's `Motor * Motor`) in 24 instead of 48, as three
  products of quaternions. Each multiplication saved costs several sums, and the results are
  differences of larger numbers. In `f32` and `f64` a product costs what a sum does, so
  nothing is saved. A jet, a complex number, a residue modulo `p` or a polynomial multiplies
  at the price of several sums. Hypothesis H5: the schemes lose on the first and win on the
  second.
* **Where a scheme enters:** as a candidate of its own in the emission of products
  (`gax-gen/src/schemes.rs`, called from `emit/products.rs`), not as a candidate of
  `cse::compile_best`. The binary products are not programs of the simplifier: they are
  written from the table, generic over the slots of maps. And `compile_best` ranks candidates
  by operations and rounding, for one unnamed coefficient type: by both a scheme is the worse
  program. Which is better depends on the coefficient type, which is known only where the
  product is compiled.
* **A kind is recognized by its table alone** (`schemes::find`), whatever its blades are
  called, however they are ordered and oriented: the coefficient that multiplies as one, the
  squares of the others, and for the dual quaternions a null coefficient that commutes with a
  quaternion algebra among the rest. The even parts of R(2,0), of R(1,1) (the double
  numbers, whose unit squares to `+1`: Karatsuba's scheme all the same) and of R(3,0), and
  PGA3D's motors are found; the 2 × 2 real matrices, vectors and the dual numbers are not.
* **Verified exactly, twice.** Every time code is generated, the scheme's program is expanded
  into polynomials over the rationals and compared with the table's: a frame that does not
  give the table exactly is not a scheme (that is how the signs of a frame are found). And
  the compiled code is compared with the table's at random points of `ℤ/p` and on small
  integers in `f32` and `f64`, where nothing rounds (`tests/schemes.rs`: six kinds, each of
  the three algebras in two orders and orientations).
* **Chosen per coefficient type.** `Coef::MUL_COST` (an associated constant, 1 by default) is
  what a multiplication costs in additions, roughly: `2 c` for a jet over a type of cost
  `c`, `2 c + 1` for `Complex`, 3 for `Fp`, `c` for `Strict`, and 1 for the tracer's `Sym`
  (a sum of two symbols is as large as both). Under `schemes;` the impl of `Gp` of a kind
  that is the quaternions or the dual quaternions opens with
  `if const { <T as Coef>::MUL_COST >= 3 }` and returns the scheme's result there; for every
  other type the branch is not compiled and the product is the table's, bit for bit
  (tested for `f32` and `f64`). `schemes always;` takes the scheme for every type and for
  the complex numbers too: for the tests and for the benchmark. Without a statement the
  generated module is what it was (`gax-regen --check`; `gax-gen/tests/schemes.rs` checks
  that the statement only adds lines).
* **What is emitted:** per kind a function `{kind}_{kind}_by_scheme` on arrays of
  coefficients, of plain products and sums (nothing fused, so the bits are the same in every
  lane and with `Strict`, tested), called through `by_entries` as the large tables are: once
  for values, once per pair of slot entries for maps. The dual quaternions' scheme is three
  uses of a function of Hamilton's product in 8 multiplications. For a coefficient type of
  more than 64 bytes those are calls, for a smaller one they are inlined: as one function of
  24 products a jet of jets of 16 numbers ran 2.5 times slower than as three calls (707 ns
  against 285), and a jet of 7 numbers 1.7 times faster (66 ns against 114). The table's own
  48 terms show the same on the large type, less (408 ns as one function, 373 as three calls
  of 16 terms); that is not changed here.
* **Measured** (performance.md, "Fewer multiplications"; the table's time over the
  scheme's, three repeats). `f64`: 0.76, 0.51 and 0.92 for the complex numbers, the
  quaternions and the dual quaternions; `f32`: 0.88, 0.23, 0.43. `Dual<f64, 6>`: 0.94, 0.82,
  1.08: its product vectorizes and takes what its sum does. `Complex<f64>`: 1.39, 1.40,
  1.31. `Dual<Dual<f64, 3>, 3>`, the second-order jets of the numga ports: 0.75, 1.84,
  1.43. `Fp`: 1.67, 1.05, 1.27. The generator's own polynomials: 1.12, 1.45, 1.43 where
  every coefficient is a polynomial of ten terms in the same variables, and 0.57, 0.38, 0.41
  where every coefficient is a variable of its own, as in tracing: there the sums of a
  scheme are what grows.
* **The rule of `schemes;`** follows the timings, not a model: the quaternions' and the dual
  quaternions' schemes for the types of cost 3 or more, which are `Complex<f64>`, `Fp` and
  the jets of jets among those timed, and not `Dual<f64, N>` (cost 2). Karatsuba's scheme
  is under `schemes always;` only: it gains on `Complex<f64>` and `Fp` and loses on the
  jet of jets, whose multiplication is the dearest, so no cost separates its gains from its
  losses. A single number per type is a crude predictor; the benchmark is the evidence.
* **Rounding** (numerics.md, "Products by a scheme"). The bounds of the generator's programs
  (`Program::error_bound`, coefficients of magnitude at most one, in units of the roundoff
  `u`): 4 for the table and 25 for the scheme of the complex numbers, 12 and 162 for the
  quaternions, 32 and 372 for the dual quaternions. Seen on 20 000 random products in `f32`
  against `f64`: 1.9 and 6.5, 3.5 and 7.8, 5.9 and 8.6, all within their bounds
  (`rounding_within_the_bounds`). And the bound changes in kind, as with the matrices of
  ADR-062: a coefficient of the table is a sum of its own terms; a coefficient of a scheme
  is a difference of products of sums of all the coefficients, so a small coefficient beside
  large ones loses its relative accuracy, and one that the table leaves exactly zero is
  rounding noise.
* **Verdict: adopted nowhere.** For `f32` and `f64` the schemes are slower. For jets and
  `Complex<f64>` they are 1.3 to 1.8 times faster on one product and the bound on its
  rounding is 12 times larger: the speed supports it, the error bound does not. `Fp` and
  the polynomials do not round, but `Fp` is the type of the exact tests, where speed is not
  the question, and a traced kernel's symbols lose. H5 is confirmed for `f32` and `f64` and
  holds for some of the dear types only. The statement stays for who has such a product in
  an inner loop over such a type and can pay the rounding.
* **Considered.** A halving on `Coef`: the quaternions' scheme halves one sum, written
  `x * T::from_ratio(1, 2)`, which for a jet is a whole product by a constant; a method that
  halves the parts would save one product of nine, not built. (`Fp::from_ratio` inverted
  its denominator by 120 multiplications each time: a power of two is now `2⁶¹⁻ᵏ` and folds.)
  Splitting the large tables themselves into calls for large coefficient types, as measured
  above: it would change the standard algebras' code, not done without a decision.
  Schemes for the sandwiches: what the fused kernels could save is what ADR-064 bounds. Fast
  products of the matrices of ADR-062 (Strassen): the same trade at `N ≤ 16`, where the
  additions dominate in floating point.

## ADR-066: Derivatives of many inputs: what the ports and numga take (survey and baseline)
*Status: a survey and a baseline (Phase 15, WP1). Nothing in gax changes by it; ADR-067 and
ADR-068 build on its sizes.*

* **The question.** gax differentiates forward only (ADR-039, ADR-043, ADR-046). Before a
  second mode is built: which derivatives do the 166 ports and numga's examples take, of how
  many inputs, and which of them would a tape serve? Hypothesis H1: most are of one small
  kind or of a sum of local terms, and fewer than one in ten is a deep chain of many inputs.
* **What was counted** ([research/derivatives-survey.md](research/derivatives-survey.md),
  every entry with its file and line, inputs, outputs, kernel calls on the path, method and
  class). The classes: (1) a function of one small kind or a few loose parameters; (2) a sum
  of local terms over a field; (3) many inputs behind a deep chain (time steps, a chain of
  joints, a solver inside). A solver inside a function of a handful of inputs stays class 1:
  forward mode still wins there.

  | class | with jets | by hand | together | largest input count with jets | largest by hand |
  |---|---|---|---|---|---|
  | 1, one small kind | 24 | 22 | 46 | 6 (`estimation_camera_fit`) | 9 (freeform's `constitutive`) |
  | 2, a sum of local terms | 14 | 15 | 29 | 62 (`mechanics_hanging_chain`) | 10 455 (`surfaces_developability`) |
  | 3, a deep chain of many inputs | 4 | 2 | 6 | 38 (electrostriction, tests) | 38 (the same, at run time), 27 (`mechanics_riccati`, a test) |
  | all | 42 | 39 | 81 | | |

  Besides these, 32 finite differences, all of them checks (30 in tests). The brief's first
  grep (27 files with jets) counted names: jets are in 16 files of 15 ports, through
  `jet::gradient` (11 call sites), `jet::hessian` (8), `jet::jacobian` (10),
  `gradient_array` and `jacobian_array` (3), three `Dual`s seeded by hand, `field::gradient`
  (5) and `field::hessian` (4).
* **What the classes hold.**
  * *Class 1* is the thermodynamics ports (21 entries of 1 to 5 inputs), the camera's rig
    (6), and the hand-written derivatives that are a map with an open slot
    (`x.commutator(Twist::slot())`: the kinematics, lensing, Kerr). Forward mode, as today.
  * *Class 2 by jets* stops at 62 inputs. Every larger one is written by hand:
    `surfaces_developability` (10 455 inputs, per face), `mechanics_shells` (about 1 100,
    edges and hinges), `quantum_superconductivity` (720), `mechanics_elastica` (about 180),
    `surfaces_koebe` (128 inputs, 122 residuals), `estimation_odometry` (108),
    `mechanics_freeform` (108 inputs over 1 600 samples, each sample on all its controls).
    `electromagnetism_electrostriction/lattice.rs` carries a private `Assembly` that adds
    per-term `jet::hessian`s into a gradient field and a sparse curvature: ADR-067, written
    locally (its header: 60 ms a Newton step through `field::hessian`, 0.6 ms by hand).
  * *Class 3* is six entries, 7 %: the electrostriction energy through its dipole solve
    (38 inputs; `field::gradient` and `field::hessian` in four tests, the implicit rule by
    hand at run time) and one costate sweep in a test of `mechanics_riccati` (27 inputs,
    nine steps of linear dynamics, the one adjoint written by hand in the ports). No port
    differentiates through a loop of time steps.
* **numga.** Its `derivative` (`numga/backend/jax.py`) is the same at the pin `35797de` and
  at the head `6e6dbaa` (2026-12-01, 390 commits later; 2.0.0 was released on 2026-11-16,
  not in preparation): reverse (`jax.vjp`, one pullback per output coefficient) where the
  result has fewer coefficients than the coupled inputs, forward (`jax.jvp`) otherwise, a
  tie included; a Hessian is `derivative(derivative(f))`, forward over reverse. There is no
  threshold to tune.
  * Its callers fell from 14 example files to 4 (12 example directories to 5 with the
    notebooks; the brief's "18 to 8" counted every `derivative(` token). All eight
    thermodynamics examples left JAX and write their derivatives out as covector elements
    (`1e94072d`, `e99640be`, 2026-11-13); `camera_fit` went the other way, from `jax.grad`
    to `derivative`.
  * What is left at the head: electrostriction (38 inputs with a dense solve inside,
    reverse, the Hessian forward over reverse, 4 Newton steps), `camera_fit` (6 inputs to 1,
    reverse), `modal_xpbd` (about 15 and 40 inputs to 8 gaps, reverse per leaf),
    `specular_caustics` (2 to 2, forward) and the hanging chain's notebook (62 inputs). By
    the rule every scalar function of two or more inputs goes in reverse, so most callers at
    the pin were reverse at 2 inputs (the thermodynamic states), where the mode does not
    matter. No example at either revision differentiates through time steps or a chain of
    joints.
  * The only L-BFGS is scipy's `L-BFGS-B` in freeform (`maxiter` 30, `ftol` and `gtol`
    `1e-7`, 108 variables whitened by the Cholesky factor of the mass, a gradient written by
    hand), unchanged. No other optimizer of scipy, optax or jaxopt takes a gradient.
* **Upstream's pairings since the pin** (all 2026-11-05, inside 2.0.0): `adjugate` and
  `trace` read every pairing with its extrinsic factor first (`4e5f35cc`, so
  `A.adjugate().adjugate() == A` in every dimension); `dot` of two intrinsic operands is
  the dot of their duals and refuses mixed orientations (`e51d487f`); `antidot` came and
  went the same day; `antinorm` is new. **None of it reaches a signature of ADR-067 or of
  the minimizer:** a gradient is the form `Scalar <- (A,)` and meets a step by binding
  (`gradient(step)`, a contraction of coefficients along the form's axis), a Newton step is
  `curvature.solve(gradient)`, and neither goes through `&`, `dot` or `adjugate`, in numga
  as in gax. What changed is a gradient *turned into an element* by
  `.adjugate()(antiscalar)`: for an extrinsic `A` of grade `k` in an even-dimensional
  algebra it is `(−1)ᵏ` times what it was (derived from the documented swap rule, not run).
  The re-sync meets that in `camera_fit` and the hanging chain's forces, not here.
* **The sizes the next packages have to serve.**
  * ADR-067 (assembled sums): terms of 1 to 4 sites of 2 to 6 coefficients (springs,
    triangles, hinges, pairs of twists: up to 12 directions at second order), fields of 31 to
    3 485 sites; residual fields with a sparse Jacobian (koebe: 122 residuals of 2 circles
    each).
  * ADR-068 (a tape): one output of 6 to about 100 coupled inputs behind 100 to 2 500
    kernel calls (the camera's misfit, the multiview test, the electrostriction energy), a
    Hessian applied to a step, and rows of a Jacobian with fewer outputs than inputs
    (`modal_xpbd`'s 8 gaps of 15 to 40 inputs).
  * The minimizer: 108 variables, 30 iterations, a first guess of the inverse curvature
    from a sparse factorization.
* **The baseline** (`gax-bench`, `benches/derivatives.rs`; performance.md, "Derivatives of
  many inputs"). What the tools the
  ports have cost today (Ryzen 7 5800X, three repeats). On a misfit of cameras (an
  exponential and thirty points a camera, 3 170 operations), a forward gradient costs 2.9
  values at 1 input, 9.9 at the port's 6, and 36, 105 and 184 at 12, 24 and 48. On a chain
  of springs, `field::gradient` costs 42 energies at 8 sites and 1 800 at 512 (2.3 ms), and
  `field::hessian` 14.6 µs, 865 µs, 55 ms and 3.5 s at 8, 32, 128 and 512 sites: the square
  and the cube of the field's size. ADR-067 and ADR-068 are measured against these rows,
  in the same binary.
* **Verdict on H1: confirmed.** 75 of 81 derivatives in the ports are of one small kind or
  of a sum of local terms; 6 (7 %) are deep chains of many inputs, all of 27 to 38 inputs
  and four of them in tests. Upstream's own use points the same way: it calls `derivative`
  in 4 examples where it called it in 14. What a tape is for here is not the count of its
  users but the three shapes above that neither forward jets nor assembly serve.

## ADR-067: Sums of local terms: differentiated term by term, and assembled
*Status: built (Phase 15, WP2), `gax_core::field` (`field/assemble.rs`). New functions; no
existing function changes its method or its bits.*

* **The problem.** `field::gradient` evaluates the whole function once per site and
  `field::hessian` once per pair of sites (ADR-046): `n` and `n (n + 1) / 2` evaluations,
  each of all `n` sites. An energy of springs, triangles or hinges is a sum of terms of a
  few sites each, and the ports that have one write the assembly by hand (ADR-066: every
  class-2 derivative above 62 inputs, and electrostriction's private `Assembly`).
* **Chosen: the caller names the terms, gax differentiates each over its own sites.**
  `terms: &[[usize; N]]` lists the sites of each term (a mesh's edges or triangles as they
  are stored), `f(t, [x₀, …])` is term `t` as a function of the values at its sites, and
  * `gradient_of_sum(terms, f, &x)` returns the value and a field of forms `Scalar <- A`;
  * `hessian_of_sum(terms, f, &x)` adds the `SparseMap` of forms `Scalar <- (A, A)`;
  * `jacobian_of_terms(terms, f, &x)` takes `f` to a residual of any kind `B` and returns
    the field of residuals and the `SparseMap` of maps `B <- (A,)`, one row per term: what
    Gauss–Newton solves by `lstsq` (koebe's `Equations::jacobian`).

  Each term runs once on jets along the `N · A::N` coefficients of its own sites
  (`Jet<T, Sites<A, N>>`, ADR-045's site kinds as direction sets), and its derivatives are
  added to its sites' rows. The types are those of `field::gradient` and `field::hessian`,
  so a Newton step and the solvers of ADR-056 take them as they are. A function with
  several shapes of term (springs of two sites and weights of one) is one call per shape,
  added.
* **Second order, and the stack.** `hessian_of_sum` evaluates a term on jets of jets,
  `(1 + N · A::N)²` numbers per coefficient. In an unoptimized build every intermediate
  value of a generated kernel has its own place on the stack, and a test thread has 2 MB.
  Measured there on VGA3D vectors: a spring (6 directions) 75 kB, a triangle's area (9)
  155 kB, a hinge's angle of some twenty products (12 directions, 169 numbers a
  coefficient) 0.7 MB. The limit is `HESSIAN_TERM_MAX = 12` directions, a compile error
  above it (a `const` assertion that names the other function): the hinge leaves a factor
  of three for larger terms, and the same hinge at 24 directions would take 2.6 MB.
  A larger term goes through `hessian_of_sum_by_columns`: first-order jets whose numbers
  carry one more derivative, one evaluation per direction, `2 (1 + N · A::N)` numbers a
  coefficient (the hinge 123 kB; 24 directions 251 kB), and no heap. Twelve directions is
  what the ports need: two twists of PGA3D, four vectors of VGA3D.
* **The layout is the terms'.** The Hessian has a cell for every pair of sites that share a
  term and no other, whatever the values: a block that is zero at this point is kept, so
  the sparsity is the same from one Newton step to the next (a factorization's symbolic
  part can be reused), where `field::hessian` drops the blocks that come out exactly zero.
  The blocks of a pair are added in the order of the terms (a stable sort), so the result
  is the same on every run and platform. A term that reads a site twice
  (`[i, i]`) adds its derivatives along both readings into one cell; in the Jacobian it
  gives two cells of one row and column that add when applied, as
  `SparseMap::from_columns` lays them out. A site outside the field panics with the term
  named; no terms, or no sites, give zeros of the right shape.
* **Threads.** gax starts none. The terms do not depend on each other, so the caller may
  split `terms` into bands, run the bands where it likes (the examples' `par_map`, as
  freeform spreads its samples) and add the results in the order of the bands: equal to
  the whole sum exactly over `Fp`, and in floating point with the bands' order of
  addition, which is fixed if the bands are (`bands_of_terms_add_up`).
* **Exact checks.** `field::gradient` and `field::hessian` lost a `Real` bound they did not
  use, so they run over `Fp` and are the oracle: the assembled gradient, Hessian (both
  ways) and Jacobian equal the general ones exactly on polynomial energies, and within
  `64 ε` in `f64` (`tests/field_sums.rs`; laws.md, law U).
* **Measured** (performance.md, "Derivatives of many inputs"). On a chain
  of 8, 32, 128 and 512 sites in space the assembled gradient costs 14.9, 11.3, 10.4 and
  10.2 energies (221 ns to 13.1 µs) and beats `field::gradient` 2.8, 11.5, 45 and 178
  times. The assembled Hessian costs 7 assembled gradients (1.48 to 94 µs) and beats
  `field::hessian` 9.9, 149, 2 300 and 37 000 times (3.5 s at 512 sites); by columns it
  costs 1.6 to 1.8 times the jets of jets.
* **Verdict on H2.** **Refuted on the factor by a little, confirmed on the win.** The
  hypothesis was a gradient under 10 energies at every size and a win over
  `field::gradient` from about ten sites. The factor is flat, as hoped, but it is 10.2 to
  10.4 at 128 and 512 sites, 11.3 at 32 and 14.9 at 8: a spring's jet has 7 numbers a
  coefficient and its energy in `f64` is a few vector operations. The win is there from
  the smallest field measured, 2.8 times at 8 sites.
* **Considered.** A sparse map `D` to the terms' arguments and the chain rule `~D * g`,
  `~D * diag(H) * D` (the guide's recipe until now): right for terms of a difference, and
  it makes the caller build `D` and place the blocks; the index lists are what a mesh
  already has. Terms over sites of several kinds (positions and frames in one term): a
  field has one kind, and so has a term here; such an energy goes to the tape. A heap
  path for jets of jets above the limit: by columns costs `N · A::N` evaluations and
  nothing else. Finding the terms from one evaluation (which sites does the function
  read?): that is the tape.

## ADR-068: A tape: reverse mode as a coefficient type
*Status: built (Phase 15, WP3), `gax_core::tape` (behind `std`). New functions; the forward
functions keep their method and their bits. Which mode an existing function takes is the
gate's question (below).*

* **The problem.** A forward jet carries one derivative per input through every operation:
  right for a twist's six, wrong for one output of many coupled inputs that is not a sum of
  local terms (ADR-066: a misfit behind a solve, a rollout, a Hessian applied to a step).
  Every generated kernel is generic over `T: Coef`, so a coefficient that records what is
  done to it runs all of gax unchanged, as `Jet` does and as the tracer's `Sym` does.
* **The type.** `Var<V>` is a `Copy` handle: the value, the number of its entry and the
  call it belongs to (16 bytes in `f64`). It implements `Coef` and `Real`, all sixteen
  functions with the jets' formulas: the value is computed exactly as a jet computes its
  real part (division is `a · (1 / b)`, `max` and `min` are selections), so it has the
  jets' bits. `select_lt` returns the chosen handle and records nothing.
* **A tape per value type, by a macro.** Rust has no generic statics. The tape of `V` is a
  thread-local declared once per type in a macro (`Recorded`, a sealed trait): `f32`,
  `f64`, `Strict` of either, `Fp` (the exact checks), and `Dual<_, 1>` of `f32`, `f64` and
  `Fp` (second order). One erased tape of bytes would serve every type with one static and
  pay for it in every entry (a tag, alignment to the largest value, a dispatch in the
  sweep); the list of types is short and closed.
* **An entry is one operation of up to three operands**: the derivatives along the first
  two and the three operands' numbers, 32 bytes in `f64` and `Fp`, 20 in `f32`, 48 for
  `Dual<f64, 1>`; the third operand has derivative one, so a fused multiply-add, which is
  what the kernels are made of, is one entry. The sweep keeps one number per entry: 40
  bytes an operation in `f64`. A function of one variable, whose derivative may be infinite (`√`, `ln`,
  `recip`), is marked, and the sweep multiplies it under a guard: an adjoint that
  is exactly zero stays zero, the mirror of the jets' rule for a zero tangent (ADR-039).
  A constant operand is written as the entry's own number: what the sweep adds there is
  never read again, and no two entries wait on one shared place.
* **Recording is inline.** The first version reached the tape through
  `thread_local!`'s `with` and a `RefCell`: the compiler kept that a call, every entry went
  through the stack, and an operation cost 16 ns with its sweep. Now the hot path reads a
  thread-local frame (the buffer's address, its room, the call's number) and writes the
  entry in place; the `RefCell` is taken only to open a call, to grow, and to sweep. That
  is 3 to 6 ns an operation. The write is through a raw pointer, so the trait that reaches
  the frame is in a private module: no other crate can name it, and the list of value
  types stays closed. Miri runs the module's tests in CI.
* **The functions** have the forward ones' call shapes and result types: `gradient` (the
  form `Scalar <- (A,)`), `field_gradient` (a field of forms), `jacobian` (the map
  `B <- (A,)`, one sweep per coefficient of `B`), `pullback` (one form on `B` carried back
  to a form on `A`: numga's reverse pass), `gradient_array`, and `try_gradient` and
  `try_field_gradient`, which return a full tape as an error.
* **One function, two entry points.** A closure has one coefficient type, so one closure
  cannot serve both modes. Chosen: the function is written once as a `fn` generic over
  `T: Real` (as it already is for jets, and for running in `f32` and in lanes), and each
  mode has its own entry point that takes it: `tape::gradient(misfit, x)` and
  `jet::gradient(misfit, x)`. A trait with a generic method would make every caller write
  a struct for its function; a macro would hide which mode runs.
* **Second order is forward over reverse:** `hvp` and `field_hvp` record dual numbers
  along the step (a tape of `Dual<V, 1>`), and one sweep gives the gradient and the
  Hessian applied to the step. Jets inside the tape (`Dual<Var<f64>, 1>`, reverse over
  forward) work too and are slower (below). The full Hessian of a small kind stays
  `jet::hessian`.
* **Nesting and threads.** A `Var` belongs to the call that made it: used after that call,
  or inside another tape derivative, it panics ("used outside the call that recorded
  it"). A tape derivative inside another on the same value type panics when it opens: it
  would drop the outer derivatives without a trace. Different value types nest (that is
  `hvp`'s way). `Var` is neither `Send` nor `Sync`, so a function that spreads its work
  over threads does not compile on tape values; every thread has its own tape, and
  derivatives taken on several threads at once are bit for bit those taken one after
  another (tested).
* **Memory.** A tape has a capacity in bytes (`set_capacity`; entries and the sweep's
  numbers together). At the capacity recording stops, the function runs on with right
  values, and the call returns `TapeFull` (`try_gradient`) or panics with the capacity and
  the remedy named: never more memory than asked. The default is 256 MiB, 6.7 million
  operations in `f64`: the largest functions of ADR-066 record 3 000 to 100 000 operations
  (0.1 to 4 MB), so the default is sixty times the largest and a fortieth of this
  machine's memory cap. The allocation is kept between calls (`release` frees it).
* **Checks.** Law T (laws.md): over `Fp`, the tape's derivative of every product, unary
  operation, sandwich and cast of every standard algebra, along each argument, is the
  jets'. In floats: the bound of numerics.md, "Reverse mode", tested; the special points;
  `Strict`; threads; a full tape (`tests/tape.rs`).
* **Measured** (performance.md, "Derivatives of many inputs"). The camera's
  misfit (3 170 operations a camera, six inputs each): a tape gradient takes 18.4 µs for a
  value of 151 ns, 115 to 122 values at every number of inputs, 5.8 ns an operation. The
  chain (124 to 8 692 operations): 28 to 37 energies, 4.1 ns an operation, 2.5 to 2.7
  assembled gradients. A Hessian on a step costs 1.35 tape gradients on the misfit and 1.64
  to 1.68 on the chain forward over reverse, 3.15 reverse over forward. The memory is what
  the entries say: 40 bytes an operation with the sweep's number, 127 kB for a camera.
* **Choosing the mode.** By the timings, and stated in the functions' docs
  and in the guide:
  * A function of one small kind keeps forward jets up to about 27 inputs (the tape over
    forward on the misfit: 42 at 1 input, 18 at 3, 11.6 at 6, 3.3 at 12, 1.15 at 24, 0.65
    at 48). `camera_fit` at six inputs stays forward.
  * A sum of local terms is assembled (ADR-067) at every size; the tape is 2.5 to 2.7
    times slower there.
  * A coupled function of a field goes to the tape from the smallest field measured:
    against `field::gradient` 1.14 at 8 sites (24 inputs), 4.2 at 32, 16.7 at 128, 66 at
    512.
  * **At the gate** it was proposed that `field::gradient` and `field::hessian` keep their
    method, their bits and their signatures, with the new functions beside them. The owner
    left the decision open and compatibility out of it, and it went the other way: ADR-072.
* **Verdicts on H3 and H4.** **H3 refuted on its factor and on its
  crossover; H4 confirmed.** H3 was a gradient under 30 values in `f64` at 32 bytes an
  operation or less, with forward mode winning below about 12 inputs. The entry is 32
  bytes (40 with the sweep's number). The factor is 28 on the chain from 128 sites, 31 and
  37 at 32 and 8, and 115 to 122 on the camera's misfit: the tape pays per operation, in
  memory, and the kernels it is compared with run twenty operations a nanosecond in vector
  registers. Forward mode wins below about 27 inputs, not 12, for the same reason. H4 was
  a Hessian on a step under 3 tape gradients: 1.35 and 1.64 to 1.68. What would move H3 is
  not recording a kernel's operations one by one (the experiment of ADR-070).
* **Considered.** A lifetime on `Var` tying it to its call at compile time: `Coef` is
  implemented for types without lifetimes, the closures' signatures would carry it, and
  the check it replaces is one comparison. Entries of two operands (24 bytes): a
  multiply-add becomes two entries, 48 bytes and two steps of the sweep. Storing values on
  the tape and recomputing derivatives in the sweep: the derivatives are what the sweep
  needs, and for a product they are the operands' values anyway. One entry per kernel call
  with a generated transpose: the experiment of ADR-070.

## ADR-069: A minimizer: limited-memory BFGS, the gradient a form and the step a value
*Status: built (Phase 15, WP4), `gax_core::minimize` (behind `std`). A new module; nothing
existing changes.*

* **The problem.** The ports that minimize write their own loop (ADR-066: S1 to S22), and
  the one quasi-Newton method among them, freeform's `minimize_state`, is tied to its state
  (a field of `Vector`), its mass and its factorization. numga calls scipy's L-BFGS-B. gax
  has the derivatives (jets, assembled sums, the tape) and no minimizer to give them to.
* **Chosen: freeform's method, over anything with coefficients.** `Lbfgs<T>` holds the
  settings (`memory` 10, `iterations` 15 000, `ftol` `2.2e-9`, `gtol` `1e-5`: scipy's
  defaults, with `ftol` no smaller than `64 ε`, which is `7.6e-6` in `f32`; `decrease` `1e-4` and `halvings` 40: freeform's line search), and
  `Lbfgs::minimize(objective, initial, inverse)` returns a `Minimum` (the state, the value,
  the gradient, the counts, and why it stopped).
* **Forms and steps are kept apart in the signature.**
  * `objective: FnMut(&S) -> (T, S::Form)`: the value and the gradient, a linear form on
    steps (`Scalar <- (A,)`, or a field of them): what `jet::gradient`, `tape::gradient`,
    `field::gradient_of_sum` and `tape::field_gradient` return, passed on as they are.
  * `inverse: FnMut(&S, &S::Form) -> S`: the first guess of the inverse curvature, a
    positive-definite map from forms to steps. Freeform passes its mass's inverse (a sparse
    solve); a function without a metric passes `by_coefficients`, the unit metric on the
    coefficients, which is what scipy's L-BFGS uses and which depends on the basis. There
    is no default: a form does not become a step without a choice, and the signature says
    so.
  * The memory is pairs of a step (a value) and a change of the gradient (a form); the
    two-loop recursion only ever pairs a form with a step, `Σ gₖ sₖ` over the coefficients,
    and applies `inverse` to a form. No form is added to a step anywhere.
* **What can be varied: `Variable`.** A trait with four functions, to and from flat
  coefficients for a state and for a form; implemented for every extensor without open
  slots over `f32` or `f64`, and for a `Field` of them. A state of several kinds (a pose
  and a focal length, positions and frames) implements it itself (tested: a rig of a
  `Line` and a `Scalar`). Inside, the iteration works on `Vec<T>`: the memory is ten pairs
  of flat vectors, and the kernels are not involved. `Fp` and `Sym` are not ordered and are
  not its coefficients; lanes are not either (the iteration branches on values).
* **The stopping rules are scipy's**, with the gradient measured in the metric it is given:
  `Stop::Decrease` when `(f − f') / max(|f|, |f'|, 1) <= ftol`, `Stop::Gradient` when
  `g(M⁻¹ g) <= gtol²` (scipy takes the largest coefficient of the projected gradient,
  which is no norm of a form), `Stop::Iterations`.
* **The curvature pair that is not positive.** `Δg(Δx) <= 0` happens on a function that is
  not convex along the step (the backtracking search checks the decrease, not the
  curvature). The pair is not remembered: with it the estimate of the inverse curvature
  would stop being positive-definite and the next direction might point uphill. The step
  itself stands, and `Minimum::skipped` counts them (tested on a double well).
* **The line search that fails.** Forty halvings without a sufficient decrease end the
  minimization with `Stop::LineSearch` at the last accepted state: the gradient does not
  belong to the function, the function is not finite along the direction, or its changes
  are below its rounding (tested with a gradient of the wrong sign: no step taken, 41
  evaluations). A trial value that is not finite counts as no decrease, so a wall (a
  logarithm's) is backed away from. A direction that is not downhill empties the memory
  once and tries the guess alone; if that is not downhill either, or the guess is negative
  on the gradient itself, it is not positive-definite: `Stop::NotDownhill` (freeform's loop
  stopped there without saying why).
* **Checks** (`tests/minimize.rs`).
  * A quadratic form of 12 variables, by the tape's gradient: the minimum is the linear
    solve to `1e-8` and scipy's to `1e-6`, the value scipy's to `3e-16`; 16 iterations and
    20 evaluations (scipy: 16 and 17).
  * Rosenbrock's chained valley in 6 variables, by `field::gradient`: all ones to `7e-9`;
    53 iterations, 68 evaluations (scipy: 56 and 67).
  * A chain of six beads in space, by `gradient_of_sum`: scipy's state to `6e-9` and its
    value to `2.5e-14`; 76 iterations, 96 evaluations (scipy: 72 and 82).
  * Freeform's iteration, transcribed onto arrays as it stood in the port, against the
    minimizer with a mass per bead as the metric, for three settings (30, 68 and 4
    accepted steps): the same number of steps, and every state the same bit for bit in a
    build without fused multiply-adds, within `7.5e-13` with them
    (`-C target-cpu=native`); asserted to `1e-9`.
  * The pair that is not positive, the line search that fails, the wall, each way of
    stopping, `f32`, and a state of the caller's own.

  The fixtures are scipy 1.18.1's, written by
  `docs/research/experiments/scipy_lbfgs.py` (a venv with numpy and scipy under `target/`)
  into `tests/fixtures/scipy_lbfgs.txt`, with `ftol = 1e-14` and `gtol = 1e-9` on both
  sides.
* **Verdict on H5, first half.** **Confirmed.** The minimizer reproduces freeform's
  iteration step for step and reaches scipy's minima on the three problems, in 0.95 to
  1.06 of scipy's iterations and 1.01 to 1.18 of its evaluations (scipy's line search
  interpolates, this one halves). The second half, on the port itself, is WP5's.
* **Considered.** A strong Wolfe line search (Moré and Thuente's, scipy's): it guarantees
  positive curvature pairs and costs gradient evaluations per trial; freeform's ports and
  tests are tuned to the backtracking one, and reproducing them step for step is the
  hypothesis. Bounds (the `-B` of L-BFGS-B): no port uses them. A trait for metrics
  instead of a closure: a closure captures a factorization as it is. Returning a `Result`:
  every way of stopping leaves a usable state, so `Stop` is data, not an error. A solver
  object with a `step` method (to watch or interleave): `minimize_watched` calls back after
  every accepted step, which is what the ports need.

## ADR-070: Generated adjoint kernels: one tape entry per kernel call (an experiment)
*Status: withdrawn (Phase 16, WP8). It was an experiment of Phase 15 (WP6) behind the
statement `adjoint kernels;`, which no standard algebra declared. Measured again with the
maps applied and the sandwiches of maps as calls, a camera's misfit gains 1.96 times where
adopting it asked for 3: the statement, the generator's module, its tests and its bench are
deleted (the last commit that has them is `3083427`; the last bullet has the numbers). The
tape's entry for a kernel's call went after them in the same phase: the rule of the direct
solves (ADR-079) has a call of its own, and nothing else recorded through the kernel's. What
follows describes the experiment as it was.*

* **The problem.** The tape of ADR-068 records what a kernel does one multiplication at a
  time: a motor product is 88 entries, each written to memory and read back by the sweep at
  4 to 6 ns, where the kernel itself runs twenty operations a nanosecond in vector
  registers (ADR-068, H3: a gradient of 115 to 123 values on the camera's misfit). The
  kernel is a polynomial that the generator holds as a straight-line program. Its transpose
  is a polynomial too.
* **The transpose of a program** (`gax-gen/src/adjoints.rs`). For a kernel with outputs
  `p_o` of inputs `x_i`, the adjoint takes the inputs and a seed `w_o` per output and
  returns `x̄_i = Σ_o w_o ∂p_o/∂x_i`. It is made by the reverse sweep of the kernel's
  program (`reverse_sweep`: each instruction hands its adjoint to its operands, last to
  first, signs kept apart so that a difference costs a difference) and then, for an adjoint
  of at most 400 terms, the usual compilation of its polynomials (`cse::compile_best`, the
  seeds factored as a sandwich's argument is), whichever is cheaper. Both are proved when
  the code is generated: the swept program and the compiled one expand into
  `Σ_o w_o ∂p_o/∂x_i`, computed by differentiating the kernel's own polynomials term by
  term (`adjoint_polys`, which knows nothing of sweeps), exactly. A generation that fails
  the proof panics.
* **The hook is ADR-065's.** `Coef` gains a hidden constant `RECORDS_CALLS` (false but for
  `tape::Var`) and a hidden function `recorded_call`. Under the statement a kernel opens
  with `if const { T::RECORDS_CALLS } { return … }`: for every other coefficient type the
  branch is not compiled and the kernel's code is what it was (the statement only adds
  lines to the module: `gax-gen`'s `tests/adjoint_kernels.rs`; the standard algebras do not
  declare it and `gax-regen --check` finds their modules unchanged). For tape values the
  kernel runs once on the plain values (the same kernel, so the value has the bits it has
  in `f64`) and the tape records one leaf per output and one entry for the call, with the
  inputs' numbers and values in a side list. The sweep, reaching the call's entry, hands
  the outputs' adjoints to the generated adjoint, on plain numbers, and adds its results to
  the inputs' adjoints. Under second derivatives (`Var<Dual<_, 1>>`) the adjoint runs on
  dual numbers, the same code.
* **Which kernels.** The binary products and the value path of the sandwiches (by a plain
  versor and by a `Unit` one, whose drift-tolerant program is the one transposed). A
  product with open slots is a call per pair of slot entries. A kernel that is smaller on
  the tape as it is stays as it is (`adjoints::pays`: a scalar multiple, a product of a few
  terms), and so do the sandwiches of maps (their entries are not a program of values) and
  the large sandwiches that are two loops over tables.
* **Scope.** Generated and proved: every such kernel of the standard PGA3D and
  CGA3D with the statement added to their specs (`gax-gen`'s `tests/adjoint_kernels.rs`): 506 of
  PGA3D's 1 315 products and 176 of its 196 sandwiches, 577 of CGA3D's 889 products and 87
  of its 88 sandwiches; the others are smaller as they are, or are loops over tables.
  Compiled and run: PGA3D's ten kinds, and CGA3D's even part (`Scalar`, `Vector`,
  `Bivector`, `Motor`, `Even`, without a multivector), each declared twice in
  `gax/tests/adjoint_kernels.rs` and in `gax-bench`'s `benches/adjoint_kernels.rs`, without the statement
  and with it. The whole of CGA3D twice more in one test binary was not tried: its module
  is 5.7 MB of source without the statement and 13.2 MB with it.
* **Which adjoints are kernels the algebra already has** (`adjoints::existing`, law G's
  pairings; a check, not used by the generated code). The adjoint
  of a product in one argument is a bilinear function of the seed and the other argument.
  It counts as a kernel the algebra has when the table of some product of two operand
  kinds is its table, the coefficients read through a pairing: per coefficient a sign
  (which covers the reverse and the metric's signs), and for the blades either the same
  blade (the scalar product's pairing; in CGA3D's null basis the blade with `eo` and `ei`
  exchanged) or the complement (the pairing through `&`); the result may be projected onto
  the argument's kind. The signs are solved as a linear system over the field of two
  elements. Found, of two adjoints per product: VGA3D 1 452 of 1 490 (all but 38 of the
  `Dot` product's), PGA3D 2 436 of 2 630 (1 606 of them through complements, as its
  degenerate metric leaves no other pairing), CGA3D 1 600 of 1 778. Those of the geometric
  product: 200 of 200, 368 of 374, 230 of 242, most by the geometric product itself (152,
  308, 198). The missing ones looked at lack a kind, not a product: the adjoint of
  `Scalar * Translator` in its scalar pairs a translator's four coefficients with
  themselves, which in PGA3D only the complement does, and no kind holds the complement of
  a translator's blades.
* **Checks.** At generation, every adjoint against its definition, exactly (above).
  `gax/tests/adjoint_kernels.rs`: over `Fp`, the tape's gradient of a polynomial of 26 inputs
  through products of five operations, sandwiches (by a motor, a `Unit` motor, a line and a
  plane), a map with an open slot and its application is the same with the statement as
  without it and is the jets'; so are the rows of a Jacobian and the second derivatives
  (`Var<Dual<Fp, 1>>`); the same for 37 inputs in CGA3D's even part. In `f64` the value has
  the bits of the kernel in `f64`, the gradients agree to `1e-13` of the largest, and jets
  (which do not record) return the same bits from both modules. A chain of 99 motor
  products records 79 entries fewer per product. `gax-core`'s tape tests: a call is one
  entry and the same gradient, under second derivatives too, and a call that does not fit
  fills the tape as an operation does.
* **Measured** (performance.md, "Adjoint kernels"). Old and new in one
  binary, three repeats. A chain of a thousand PGA3D motor products (8 000 inputs): the
  gradient in 92.8 µs for the tape's 521 µs, 5.6 times faster (5.59 to 5.65), 15 values
  for 85; 17 007 entries for 95 928, 0.90 MB for 3.84 MB (4.3 times). The same of CGA3D's
  even versors (16 000 inputs): 282 µs for 3.40 ms, 12.1 times (12.0 to 12.2); 1.73 MB
  for 20.5 MB (11.8 times). The camera's misfit, of 6 and of 48 inputs: 13.1 µs for
  18.4 µs and 105 µs for 148 µs, 1.40 and 1.41 times; 2 074 entries for 3 184, 1.45 times
  fewer bytes: its exponential, its sandwiches of maps, the maps applied, the division and
  the distances are not calls.
* **Verdict on H6.** "At least 3 times faster than the tape through the same kernels and 5
  times fewer bytes": **confirmed in time where the function is kernels (5.6 and 12
  times), the bytes 4.3 times for PGA3D's motors and 11.8 for CGA3D's even versors;
  refuted on the camera's misfit (1.4 times in both)**, two thirds of whose record are
  operations outside the hooked kernels. "In a non-degenerate algebra the adjoint of a
  product is a product that exists already, with a reverse": **confirmed for the geometric
  product in VGA3D (200 of 200, signs and projections allowed), and for 230 of 242 in
  CGA3D; not for every product** (38 of VGA3D's `Dot` adjoints are no kernel); the missing ones
  looked at in CGA3D and PGA3D (`Scalar * Twist`, `Scalar * Translator`) need an argument
  kind the algebra does not declare.
* **Not adopted, and why it is a statement.** The module grows 1.6 times
  (PGA3D, 4.08 to 6.54 MB of source) to 2.3 times (CGA3D, 5.72 to 13.20 MB), and a build
  that declares the algebra takes 2.3 to 2.6 times as long for PGA3D's kinds and 1.2 times
  for CGA3D's even part, for every user of the algebra, with a tape or without. What it
  buys is for functions that are products and sandwiches of values end to end; among the
  ports the nearest is the camera's misfit, which gains 1.4 times. Two things are
  not done and would have to be before a standard algebra declared it: the unary
  operations, the casts, the maps applied (`of`) and the sandwiches of maps are not calls,
  and the sweep that bounds the rounding (`tape::gradient_with_bound`, numerics.md) passes
  through a call with the call's signs, so the stated bound is not computed under the
  statement.
* **Considered.** Recording a call as one entry with a boxed closure: an allocation per
  kernel call; a function pointer to the monomorphized pullback and a side list of plain
  values need none. The adjoint by the tape itself, recorded once per kernel and replayed
  (a "super-node"): it keeps the entries' memory traffic that the generated code removes.
  An associated type `Coef::Plain` for the value under a tape value: associated type
  defaults are not stable, and every implementation of `Coef` would have to name it; the
  hidden function takes the kernel as a type with two generic methods instead. Calling the
  existing kernels for the adjoints where the algebra has them: 90 to 97 of a hundred do
  (below), through sign changes and projections that differ per kernel; the transposed
  program needs no case analysis and is proved the same way for every kernel.
* **Phase 16: the deciding measurement, and the deletion** (WP8). ADR-071, section 5 named
  what the camera's record lacked, and the first two were built under the statement, each
  a call per slot entry, as the products with open slots were:
  * **A map applied** (`Of::of`; a composition and a map of several slots a call per pair
    of slot entries): a matrix on a vector, one kernel per pair of sizes of the algebra's
    kinds (four rows on a point: 28 operations as 4 outputs and a call, the adjoint 32
    multiplications), reached from the generic `of` through a hidden function of `Kind`
    that the generated kinds implemented.
  * **A sandwich of a map**, by a plain versor and by a `Unit` one: the map path on one
    slot entry as a kernel of its own (the matrix of the sandwich from the versor, then
    its rows on the entry, operation for operation as the map path computes them, so that
    the value kept its bits; a `Unit` versor's value path is proved equal to it only on
    the unit condition, so a call of that kernel per entry was not taken).
  * **Proved and checked as the others.** Each adjoint against `Σ_o w_o ∂p_o/∂x_i` of its
    kernel's own polynomials, exactly, when it was generated: the 897 kernels of the
    standard PGA3D with the statement (506 products, 176 sandwiches of values, 176 of
    maps, 39 sizes of a map applied) and CGA3D's 793 (577, 87, 87, 42). Over `Fp` the
    tape's gradient, the rows of its Jacobian and its second derivatives through
    sandwiches of maps (by a motor, a `Unit` motor, a reverse and a plane), compositions
    and a map of two slots were those without the statement and the jets'; in `f64` the
    value had the same bits; a function of maps alone recorded 349 entries for 2 116.
  * **Measured** (performance.md, "Adjoint kernels"; old and new in one binary, timed in
    turn, three repeats started at loads 1.42, 1.33 and 1.35; Ryzen 7 5800X, rustc 1.99.0,
    `-C target-cpu=native`). The camera's misfit of 6 inputs: **9.57 µs for the tape's
    18.75 µs, 1.96 times (1.955 to 1.963)**; of 48 inputs 75.2 µs for 150.4 µs, 2.00 times
    (1.998 to 2.002); 1 054 entries for 3 184 (3.0 times fewer), 57 520 bytes for 127 360
    (2.2 times). The chains: 5.61 times (5.61 to 5.62) and 13.4 times (13.38 to 13.42).
    The module: PGA3D's 7.76 MB for 4.10 MB (1.89 times, 1.60 before), CGA3D's 17.43 MB
    for 5.74 MB (3.04 times, 2.31 before). A build that declares PGA3D's ten kinds: 14.3 s
    for 3.8 s in debug and 13.0 s for 3.9 s in release (3.7 and 3.4 times; 2.6 and 2.3
    before); CGA3D's even part 19.8 s for 13.9 s and 17.2 s for 11.8 s (1.4 times).
  * **Verdict on H6 of Phase 16** ("with the maps applied and the sandwiches of maps as
    calls, a camera's misfit under `adjoint kernels;` is at least 3 times faster than on
    the plain tape"): **refuted, 1.96 times.** The record shrank three times, as section 5
    of ADR-071 expected, and the time did not follow it: a call costs about what the
    chain's does (93 ns for a motor product of 88 entries) whatever is inside, and the
    camera's kernels are a 4 × 4 map on a point (28 entries, at 5.9 ns each on the plain
    tape) and a sandwich of a point. That reading is an estimate from the totals, not a
    profile. ADR-071's "5 times, not 1.4" was the chain's ratio carried to kernels a third
    of its size.
  * **Deleted**: the statement (`adjoint kernels;` is an unknown declaration again),
    `gax-gen/src/adjoints.rs` (the transposition, its proof, and the search for the
    adjoints that are kernels already), the openings in the generated products and
    sandwiches, the hidden function of `Kind` and its branch in `Of::of`,
    `gax-gen/tests/adjoint_kernels.rs`, `gax/tests/adjoint_kernels.rs` and
    `gax-bench/benches/adjoint_kernels.rs`. The standard algebras never declared it:
    `gax-regen --check` finds them unchanged. **Deleted after them, in the same phase**:
    the tape's entry for a kernel's call (`Coef::RECORDS_CALLS`, `Coef::recorded_call`, the
    trait `AdjointKernel`, the marker `u32::MAX − 1`, the list of calls and its branch in
    the sweeps of `tape.rs`) with its tests in `gax-core`. It was kept at first for the rule
    of the direct solves; that rule was built with a call of its own kind (ADR-079: its own
    marker, lists and constant), so nothing recorded through the kernel's, and the rule's
    call is the tape's only call. Its tests say of the rule's call what the kernel's said
    (one entry and the same gradient, under second derivatives and exactly over `Fp`, a
    call that does not fit fills the tape). The counts above of the adjoints that are
    kernels the algebra has stand without the code.

## ADR-071: Beyond the tape as built: rules for solvers, checkpoints, coloured Hessians, lanes (a proposal)
*Status: proposed (Phase 15, WP7). Design only, but for section 1's direct solves and its
second-order function, which ADR-079 built (Phase 16). Each piece is sized on the derivatives
ADR-066 put in class 3 and on the ports' own loops and solves.*

* **What the tape of ADR-068 lacks.** It records scalar operations (and, in ADR-070's
  experiment, a kernel as one call), so a factorization inside a function is recorded
  operation by operation, a time loop grows the tape without bound, a whole Hessian is a
  sweep per input (ADR-072) whatever its pattern, and a lane type is not a value type it
  knows. Four extensions, each independent of the others.

### 1. Solvers by their implicit rules

*Built this far (ADR-079, Phase 16): the table's first row, the direct solves, with a call
of its own kind, and the second-order function as `field::hessian_at_equilibrium`. The
kernel's call of ADR-070, which the design below starts from, was deleted with that
experiment in the same phase: where the bullets name `RECORDS_CALLS` and `recorded_call`,
the tape now has `RECORDS_RULES` and `recorded_rule` alone. ADR-079 lists what differed from
the design and what was measured: the gradient 1.6 times faster, not 3; the Hessian at the
time of the port's by hand. The other rows are not built.*

* **A rule is one call with its own pullback, and the call is built.** ADR-070's experiment
  put it on the tape: beside the entries (two derivatives, three operands, unchanged) a list
  of *calls*, each a function pointer, a run of plain values in a side list and the entry
  numbers of its inputs; the outputs are leaves, and a marker entry after them (the third
  operand `u32::MAX − 1`) is where the sweep, coming from the end, meets the call: every
  later use of the outputs has been swept, so their adjoints are complete. The sweep's
  inner loop makes the one comparison it already made for `GUARDED`. No allocation per
  call. ADR-070 keeps a kernel's inputs in the side list; a solver's rule keeps there what
  its pullback needs: the solution, and the factors it would otherwise compute again.
* **The public form**: none at first. The rules are written in gax-core beside the solvers
  and reached as ADR-070's kernels are, through `Coef::RECORDS_CALLS` and an `if const` at
  the head of the solver, so `f32` and `f64` code is what it is today, bit for bit. A
  solver's inputs are not an array of a size known to the type, so the hidden function
  beside `Coef::recorded_call` takes slices. A public `tape::rule` follows when a port
  needs a rule of its own (a fixed-point iteration, a root find).
* **Which functions get one**, with the rule:

  | function | value | pullback of `x̄` (one call) | replaces |
  |---|---|---|---|
  | a map's `solve`, `SparseMap::solve_direct`, `SparseLu::solve`, `BlockLu`'s | `x = A⁻¹ b` | `λ = A⁻ᵀ x̄` with the factors kept in the side list; `b̄ += λ`, `Ā −= λ ⊗ x` on the cells `A` has | the factorization's operations, `O(fill)` |
  | `SparseMap::cg`, `solve`, `lsqr` (iterative) | `x ≈ A⁻¹ b` | the same, the transposed solve by the same iteration to the same tolerance | every iteration, and a derivative of the iteration instead of the solution's |
  | `lstsq` at full column rank | `x = A⁺ b` | `λ = (AᵀA)⁻¹ x̄`; `b̄ += A λ`, `Ā += (b − A x) ⊗ λ − (A λ) ⊗ x` | the QR or the normal equations |
  | `inverse` of a map or of a kind by LU (`matrix inverse;`) | `Y = A⁻¹` | `Ā −= Yᵀ Ȳ Yᵀ` | the LU's operations |
  | `eigh` of a map (Jacobi) | `A = U Λ Uᵀ` | `Ā = U (diag(λ̄) + F ∘ (Uᵀ Ū)) Uᵀ`, `F_ij = 1 / (λ_j − λ_i)`, zero on the diagonal | the Jacobi sweeps |

  `exp` and `log` get none. In up to 5D they are closed forms of straight-line code, the
  size of a few kernels (the camera's misfit, an exponential and thirty points, records
  3 166 operations in all), and above that ADR-035's closed form is an `eigh` of a small
  matrix plus straight-line code: its rule comes with `eigh`'s. The solves by type of ADR-017 (a 3 × 3 or 6 × 6 closed form) get none either:
  they are the size of one kernel.
* **What a rule must say.** `eigh`'s rule divides by differences of eigenvalues: at a
  repeated eigenvalue the derivative of the vectors does not exist (that of a function of
  the whole eigenspace does), and the rule has to say what it returns there and its test
  has to cover it; the recorded Jacobi sweeps return the derivative of the rotations they
  happened to take. An iterative solve's
  rule is exact for the solution and accurate to the solver's tolerance, where the
  recorded iteration is exact for the iterate: stated in numerics.md with the tier of the
  solver. A rule's `Ā` is written only on the cells the map has (a `SparseMap`'s
  couplings), so the cost of the pullback is one transposed solve and one pass over the
  cells.
* **Checked** as law T is: over `Fp` for the direct solves (the rule against the recorded
  elimination, exactly), against jets within the bound otherwise.

* **Sized on the ports.** One function among them has a solve inside a derivative of many
  inputs: electrostriction's energy through its dipoles (ADR-066: J4, J7, J9, J11 in its
  tests, H3 at run time). 38 inputs; the response couples every pair of the 19 dipoles, so
  the factorization is a dense 38 × 38 LU: `38³ / 3`, about 18 000 multiply-subtract pairs,
  two entries each.
  * As built (ADR-072, measured in the port's tests): one evaluation records 54 234
    operations, 2.2 MB, of which the elimination is by that count about two thirds. The
    gradient is one sweep, 0.38 to 0.40 ms (2.65 to 2.78 ms on jets, 19 evaluations); the
    Hessian 38 sweeps, 21.6 to 22.0 ms (77.6 to 81.7 ms on jets of jets, 190 evaluations).
    The port's own chain rule at run time (one factorization, 38 solves, `−Jᵀ R⁻¹ J`) takes
    0.60 to 0.64 ms for the Hessian: 35 times less than the tape's.
  * With the rule (an estimate, not built): the elimination's entries become 38 outputs and
    a call, the tape shrinks to about a third, the factorization runs on plain numbers
    (where it vectorizes) and the sweep does one transposed solve of 38 unknowns and one
    pass over the 361 cells. That is a gradient and a Hessian column about three times
    cheaper, so a Hessian of about 7 ms: still ten times the port's by hand, because the
    tape factors once per column and the hand-written rule once in all. The rule that
    closes that gap is the second-order one (the Hessian of an energy at a solved
    equilibrium is `−Jᵀ R⁻¹ J` plus the explicit part), which is a function of its own,
    `field::hessian_through(solve)`, and not an entry of the tape.

  The other solves inside differentiated functions are of one small kind and stay as they
  are: `estimation_multiview`'s 4 × 4 quadric solve per landmark (12 inputs; what hurts
  there is the second-order jet of 169 numbers on a 256 MiB stack, which `tape::hvp`
  removes: twelve sweeps on `Var<Dual<f64, 1>>`), freeform's 4 × 4 moment solve (3
  inputs, by hand), `surfaces_developability`'s 3 × 3 `eigh` per vertex (a sum of local
  terms: ADR-067's tool, jets through `eigh`). So: the rule for the direct solves first,
  when electrostriction is ported again; `lstsq`, `inverse` and `eigh` have no caller
  among the ports and wait for one.

### 2. Long time loops

* **Growth.** The tape grows by the operations of a step, 32 bytes each in `f64`, and the
  sweep needs the whole record. The ports' integrators, none of
  which is differentiated today (ADR-066), with the multiplications of a step counted from
  their kernels (estimates: a motor product 48, a sandwich about 40, a 6 × 6 map 36):

  | port | state | a step records (est.) | steps | the whole run on the tape |
  |---|---|---|---|---|
  | `mechanics_tippe_top` (one body, RK4) | 14 numbers | 1 000 entries, 32 kB | 40 000 | 1.3 GB |
  | `mechanics_xpbd` (10 links, RK4 and projections) | 140 | 16 000 entries, 0.5 MB | 600 | 300 MB |
  | `mechanics_elastica` (29 pieces) | 406 | 45 000 entries, 1.4 MB | 2 800 | 4 GB |
  | `mechanics_rattleback` (RKMK4) | 11 | 1 500 entries, 48 kB | 500 | 24 MB |

  Three of the four overrun the default capacity of 256 MiB.
* **Checkpoints.** `tape::rollout(step, x0, steps, every)`: the forward pass runs on plain
  values and keeps every `every`-th state; the reverse pass takes the segments from the
  last to the first, records one (`every` steps on the tape), sweeps it with the adjoint of
  its end state as the seed (`pullback` is that operation already), and clears the tape.
  Memory is `steps / every` states plus one segment's tape, time is two forward passes and
  one sweep. The two terms balance at `every ≈ √(steps · state / step's record)`:
  for the tippe top every 12 steps, 3 300 states (0.4 MB) and a segment of 0.4 MB instead
  of 1.3 GB; for the elastica every 3 steps or, to save states, every 50: 56 states
  (0.2 MB) and a segment of 70 MB. The binomial schedule of Griewank and Walther (revolve)
  gets `log steps` memory for `log steps` times the time, and is not needed at these
  sizes. The parameters of the step (a stiffness,
  a control) are inputs of every segment and their adjoints add up over the segments.
* **The step's signature** is `Fn(S<T>, &P<T>) -> S<T>` generic over `T: Real`, as every
  differentiated function is; a state is a kind, a field, or a tuple of them through a
  small trait (`Variable` of ADR-069 has the two functions it needs, to and from
  coefficients).
* **An implicit step** (a solve per step) takes section 1's rule inside the segment.

### 3. Sparse Hessians that are not sums of local terms

* **When.** `hessian_of_sum` (ADR-067) is the tool when the function is a sum of local
  terms. A function coupled through something global but sparse in its second derivative
  (a constraint eliminated by a solve gives a dense Hessian and does not qualify; a
  staggered stencil, a term through a per-site `eigh`, a mesh energy written as one loop
  over a half-edge structure instead of as terms) has a sparse Hessian whose pattern is
  known and whose terms are not at hand.
* **Colouring `field::hessian`'s sweeps.** `field::hessian` (ADR-072) takes a sweep per
  input, each 0.9 of a `field::hvp`, which costs 1.4 to 1.7 gradients (H4). Columns that share no row may share a product: colour the sites so that
  two sites of one colour are never both coupled to a third (a distance-two colouring of
  the pattern's graph; for a symmetric matrix a star colouring needs fewer), apply the
  Hessian to the sum of the basis steps of one colour, and read each column's blocks off
  the rows only it reaches. `colours · A::N` products instead of `n · A::N`.
  `field::hessian_in(f, &x, &pattern)` with `pattern: &SparseMap<_>` or a list of pairs
  returns ADR-067's `SparseMap` layout. The colouring is greedy in the order of the sites
  (largest degree first as an option), deterministic, `O(couplings · degree)`.
* **The pattern** is the caller's, or found once: a tape of `Fp` values run at a random
  point gives the pattern exactly with probability `1 − 1/p` per cell (the dependency of
  each gradient coefficient on each input, by the sweeps of `jacobian` over the recorded
  gradient): the "which sites does the function read" that ADR-067 left to the tape.

* **Sized on the ports: no caller.** Their second derivatives of more than ten inputs are
  dense (electrostriction through its solve, 38 inputs; `estimation_multiview`, 12 and 18),
  sums of local terms (`mechanics_hanging_chain`, `surfaces_weighted_dual`'s barrier rows,
  koebe's `JᵀJ` from a sparse Jacobian: ADR-067) or never formed (`estimation_odometry`
  solves its pose graph by conjugate gradients on Hessian-vector products, which
  `field::hvp` is). On the chain of 512 sites, taken as if its terms were not at hand:
  three colours of sites, nine sweeps of 61 µs, 0.55 ms, against 103 µs for
  `hessian_of_sum`, 84 ms for `field::hessian` as built (1 536 sweeps) and 3.49 s for
  `hessian_forward`: the colouring costs five to six assembled Hessians, does not grow with
  the field, and is 150 times less than the sweeps it replaces. Worth building when a port
  has such a function; until then `field::hessian`'s docs name `hessian_of_sum` for the
  sums, and `field::hvp` serves the matrix-free solvers.

### 4. Lanes and batches

* **A tape of lanes, not lanes of tapes.** `Var<f64x4>`: the entry holds lanes of
  derivatives and one set of operand numbers, so the control flow and the record are
  shared and the sweep runs on lanes: four functions for the bookkeeping of one. It needs
  `Recorded` for the lane types of `wide` (two more lines of the macro each, behind the
  `wide` feature, the tape's thread-locals in gax where the feature lives or the macro
  exported hidden) and nothing else: `select_lt` on lanes is a blend and records the
  blend's derivatives (`da` = the mask as ones and zeros), where the scalar `select_lt`
  returns a handle. The guard for infinite derivatives is already written with
  `select_lt`. Entries are 80 bytes for `f64x4` (two lanes of four and three numbers),
  20 bytes a lane-operation against 32.
* **`gax::batch`** (structure-of-arrays kernels over slices) computes on lanes inside and
  has plain slices outside: a batch kernel on tape values is the lane tape above when the
  whole function is batched, and otherwise one rule per batch call (section 1's
  mechanism) whose pullback is the batch kernel's adjoint: that is ADR-070's generated
  adjoint at batch width, and waits for it.

* **Sized on the ports: no caller.** No port uses lanes; they spread work over threads
  (`par_map`, freeform's bands of 64 samples), and a tape per thread serves that already.
  No test combines lanes with jets either: the sentence in `jet`'s docs that
  `Dual<f64x4, N>` differentiates four problems at once has no check (a finding for
  TODO.md, whatever becomes of the tape). The lane tape is a day's work and waits for a
  batch of problems that wants reverse mode: many camera fits at once would be one.

### 5. If the generated adjoints gain

ADR-070 measured them: 5.6 and 12 times on chains of products, 1.4 times on the camera's
misfit, for a module 1.6 to 2.3 times larger and a build 1.2 to 2.6 times longer.

**Closed in Phase 16** (ADR-070, its last bullet). The first piece named below was built
and measured: with `of` and the sandwiches of maps as calls the camera's misfit gains 1.96
times, not the 5 estimated here and not the 3 that adopting asked for, for a module 1.9 to
3.0 times larger. The experiment is deleted; this section is the record of the plan.

* **Declared in a standard algebra as it is, it does not pay.** Every user of `pga3d`
  would compile 2.5 MB more of source (its ten kinds declared alone build in 4 s without
  the statement and in 10 s with it) for a gain the ports' functions do not see: the nearest to a deep one
  built of kernels is the camera's misfit, a third products and sandwiches of values and
  two thirds everything else.
* **What would change that**, by what the rest of the camera's record consists of: the
  maps applied (`of`: a matrix on a vector, the same transposition as a product), the
  sandwiches of maps (a call per slot entry, as the products with open slots are), the
  unary operations and casts folded into the neighbouring call, and `exp` and `log` by
  their closed forms' programs (straight-line code with square roots and divisions: the
  sweep needs the rules of those instructions, which `reverse_sweep` refuses today). With
  those the camera's misfit would be calls end to end, and the estimate from the chain's
  ratio is 5 times, not 1.4. Until that is built and measured the estimate is only that.
* **A feature, not a statement of the spec.** The price is paid at compile time by users
  who never record, so the choice belongs to the user of the algebra and not to its spec:
  a cargo feature of `gax` (`adjoint-kernels`, off by default) that adds the statement to
  the standard specs when they are generated, as `batch` and `check-units` gate what they
  add. `gax-regen --check` then has two outputs per algebra to keep.
* **Before that**: the bound of numerics.md through a call (the adjoint generated a second
  time on absolute values, or the bound stated per kernel from its program, which the
  generator already computes for the forward kernels), and law T generated with the
  feature on, so that every kernel's call is checked against the jets as every kernel's
  record is today.
* **Sized on the ports.** The six derivatives of class 3 (ADR-066) are electrostriction's
  five (dominated by its solve: section 1's rule, not kernels) and the Riccati port's
  costate sweep over nine steps of 3 × 3 maps, written by hand. None is a chain of
  products of versors. So: not now; the experiment stays behind its statement, and the
  first piece worth building is `of` as a call, measured on the camera's misfit.

## ADR-072: A field's plain derivatives are reverse mode (the gate of Phase 15)
*Status: built (Phase 15, after WP5). It changes `field::gradient` and `field::hessian`: the
names, the method and the last bits. Decided by the owner's word at the gate: "backwards
compatibility is not important, ending up with the best library is".*

* **The problem.** After WP2 and WP3 a function of a field had three gradients:
  `field::gradient` (ADR-046: jets, one evaluation of the function per site),
  `field::gradient_of_sum` (ADR-067) and `tape::field_gradient` (ADR-068). The plain name
  was the slow one from eight sites on (66 times slower at 512), and a caller who took the
  obvious function got the answer at the worst price. The gate's first proposal kept it so,
  for the sake of its callers and its bits (ADR-068).
* **Chosen: the plain name is the method that suits the shape.** A field is the case of
  many inputs, so:
  * `field::gradient(f, &x)` is reverse mode: `f` recorded once on the tape, one sweep
    back (what `tape::field_gradient` was). `field::try_gradient` returns a full tape as
    an error.
  * `field::hessian(f, &x)` is new: one forward-over-reverse sweep per coefficient of the
    field (`Var<Dual<T, 1>>`), a column each, into the same sparse map of the blocks that
    are not zero. The blocks above the diagonal are the transposes of those below, and the
    diagonal blocks' lower halves of their upper ones, so the map is symmetric to the last
    bit (the columns agree with their transposes only within rounding).
  * `field::hvp(f, &x, &v)` is the Hessian applied to a field of steps
    (`tape::field_hvp`).
  * `field::gradient_forward` and `field::hessian_forward` are the jets' versions under
    the name of their method: over every coefficient type (lanes, complex numbers, the
    tracer's symbols; the tape has `f32`, `f64`, `Strict` and `Fp`), nestable, without a
    tape and its capacity, the reference of laws T and U, and the faster ones on a field
    of a few sites.
  * A value of one small kind keeps the reverse choice: `jet::gradient` is forward and
    right up to about 27 inputs, `tape::gradient` is beside it (ADR-068).
  All derivatives of a field are in `gax::field`; `gax::tape` keeps the functions of a
  value, the type `Var` and the tape's settings. A function written generic over `Real`
  runs under each without a change, so a caller that passed such a function compiles as it
  was and takes the new method (electrostriction's tests did).
* **What a caller gives up with the plain name**, and gets back with `_forward`: the
  coefficient types without a tape; nesting on one tape (a `field::gradient` inside a
  function that `field::gradient` differentiates panics with a message that says so); a
  memory bound (the tape is limited in bytes, 256 MiB by default, and a function that
  overruns it panics with the size and the three ways out); and the last bits.
* **A bug it found: a recorded zero compared equal to the constant zero.** `Var` was equal
  to another when their values were. The sparse factorization skips entries that compare
  equal to zero, so on the tape it dropped every entry that is zero at the point and not
  nearby, with its derivative. Electrostriction's energy through its dipole solve has such
  entries (sites on an axis): the tape's gradient was off by `1.2e-4` where the gradient is
  zero to `4e-16`, and the port's test of that caught it the moment `field::gradient`
  became the tape. Jets do not have the problem: their equality compares the derivatives
  too. `Var` is now equal to another only as the same entry or as two constants, which is
  the jets' equality as far as a tape can know it (law T, with a test through
  `SparseMap::solve_direct` that fails without it). The sentence of ADR-068 that every
  solver runs on the tape unchanged was not checked before; it is now, for the direct
  solve.
* **Measured** (performance.md, "A field's Hessian on the tape"). On the bench's
  chain, three repeats: the gradient on the tape meets the jets' at 8 sites (24 inputs) and
  is 4.2 times faster at 32, 16 at 128 and 65 at 512 (35.6 µs against 2.33 ms). The Hessian
  by a sweep per input is 0.72 of the jets' speed at 8 sites and then faster: 2.6 times at
  32, 10.7 at 128, 41 at 512 (84 ms against 3.49 s); each sweep is 0.9 of a `field::hvp`.
  Where the terms are at hand `hessian_of_sum` is 13 to 820 times faster still (103 µs at
  512), so the docs of both point there first. Electrostriction's energy through its dense
  solve, 38 inputs: the gradient 0.38 to 0.40 ms against 2.65 to 2.78 ms forward, the
  Hessian 21.6 to 22.0 ms against 77.6 to 81.7 ms.
* **Checks.** Law T: `field::hessian` is `field::hessian_forward` cell for cell, exactly
  over `Fp`; in `f64` the same cells within rounding and symmetric bit for bit; through a
  solver that skips zeros. Law U's reference is the forward pair, by name. The ports:
  electrostriction's nine tests pass on the new functions unchanged; the hanging chain's
  reference and the minimizer's tests name the forward ones where their expected numbers
  were made with them.
* **Names in the earlier records.** ADR-066 to ADR-069, the hypotheses H1 to H5 and the
  first tables of performance.md's "Derivatives of many inputs" were written before this:
  where they say `field::gradient` and `field::hessian` they mean the jets' (now
  `_forward`), `tape::field_gradient` is now `field::gradient`, and `tape::field_hvp`
  `field::hvp`.
* **Considered.** Keeping the names and pointing to the new functions in the docs (the
  first proposal): the obvious call stays the slow one, and the docs are read after the
  profile. One function that picks the method by the size of the field: a closure has one
  coefficient type, so the choice cannot be made behind one signature. Keeping
  `tape::field_gradient` as a second name: two names for one function. Dropping the forward
  versions: they are the reference, the only path for lanes and symbols, and faster on
  small fields. Averaging a column with its transpose for symmetry: it costs arithmetic and
  over `Fp` a division; taking the upper triangle is exact and free.

## ADR-073: numga 2.0: what the ports and gax have to follow (survey)
*Status: a survey (Phase 16, WP1). Nothing in gax changes by it except the oracle's fixtures;
ADR-074 and the ones after it build what it lists.*

* **The question.** The 166 ports were numga's examples as of `35797de` (2026-10-31). numga
  released 2.0.0 and went on: 390 commits to `6e6dbaa4` (2026-12-01), the revision this phase
  pins. Every example file was touched. What changed in what an example computes, what is
  new, and what changed in the library that gax should take?
* **What was done** ([research/numga-2-survey.md](research/numga-2-survey.md), with eleven
  appendices). An oracle venv at the new revision; upstream's own example tests run once,
  file by file (632 pass, none fails; `math/test_e8.py`'s drawing step was stopped after 40
  minutes); the fixtures of `tests/numga_fixtures.rs` written again at `6e6dbaa4`; the
  pairings run at both revisions (`research/experiments/numga_pairings.py`); all 168 units
  that exist at both revisions read side by side, tests and math; every commit under `numga/`
  set against gax's code; the 23 new units read whole.
* **The fixtures.** numga's PGA3D has gax's basis since `93c2ae3`, so the sign table of the
  fixture test is gone: `vee` and `dual` agree as they are. The other fixtures are identical
  to the last bit.
* **The examples that exist at both revisions** (H1). By what changed: names and types only 9,
  a check 155, a scenario 77, the formulation 31. By what a port has to do: nothing 115, a
  rename 2, tests to add or retune 32, a scenario 8, a formulation to follow 11
  (`photoelasticity`, `xpbd`, `regge_calculus`, `whitney_forms`, `two_spins`, `lens_camera`,
  `electrostriction`, `piezoelectric`, `sphere_vortices`, `rainbow`, `spherical_quadrics`).
  Upstream merged its tests into fewer and longer ones and loosened or tightened most
  tolerances, which is why nearly every unit has a changed check and still two thirds of the
  ports stand as they are. Across the examples upstream replaced JAX's `derivative` by
  closed forms, and moved the stock meshes into `examples/util/shapes.py`, where the sphere
  and the torus are other lists than at the pin.
* **The library**, 24 changes, each with a verdict
  ([research/numga-2-survey/library.md](research/numga-2-survey/library.md)):
  * *Taken:* the pairings read with their extrinsic factor first (`adjugate`, the trace of
    two inputs; ADR-075); `antinorm` as a generated method (ADR-076); the simplicial
    topology's constructors and operators that the examples use, in numga's order (ADR-077).
  * *Kept as gax has it:* `metric`. numga's `dot` now takes the dot of the duals for
    intrinsic operands and refuses mixed orientations; numga kept the old form as
    `scalar_product(b.reverse())`, and gax's `norm`, `contract` and law S stand on it. The
    mapping is in guide section 17 and ADR-009.
  * *Not taken:* `Cubical`, `MultiChain` and `ChainMap` (no example uses them), `to_dense`
    on a sparse map, a field of maps acting as its diagonal on a sparse map, a hidden cache of
    factors, a second sparse type for plain numbers.
  * *Has already, in its own form:* 13 of the 24 (types for interned algebras and
    string-free kinds, `Field::map` with `solve` for the site-by-site solve, `SparseLu` and
    `BlockLu` kept by the caller, `select_lt`, a sandwich only for versors of one parity).
* **The pairings at both revisions** (H3). An element made from a gradient by `.adjugate()`
  of an extrinsic kind of grade `k` is `(−1)ᵏ` times what it was, in even dimensions only, as
  ADR-066 derived. Two more quantities moved upstream: `dot` of intrinsic values (not in gax,
  which keeps `metric`) and the trace of two inputs with an intrinsic first input in an even
  dimension (no port has such a call). In the ports, 14 of 89 calls of `adjugate` and
  `trace_inputs` change sign, in five ports.
* **The new examples** (H2). 23, in electromagnetism (5), fluids (6), thermodynamics (7),
  quantum (2), mechanics, orientation and relativity (1 each). None needs anything of gax's
  algebras, fields, sparse maps or solvers that is not there; none calls an automatic
  derivative; none runs on a cubical mesh. What is lacking is meshes: numga's product
  triangulations in numga's order (11 examples), the head's sphere (3), the tetrahedral ball
  (1), the 600-cell (1), and a streak texture for drawing (5). Fifteen declare an algebra of
  their own, twelve of them degenerate, up to eight generators.
* **Decisions.** (1) The ports follow `6e6dbaa4`; the oracle venv is
  `target/numga-venv-6e6dbaa4`, with numga's `examples` extra (wgpu, pillow), because its
  tests now end by drawing. (2) The order of work: the idioms' gaps (ADR-074), the pairings,
  `antinorm`, the topology, then the new ports from the ones that lack nothing to the ball
  and the 600-cell, then the 53 changed ports by area. (3) Thirteen ports took the area numga
  gives them now (`estimation_*`, `quadrics_cyclides`, `surfaces_qem`, `surfaces_skinning`,
  `surfaces_surface_curvature`, `fluids_jeffery`, `fluids_vortices`, `fluids_wing`). (4) A mesh
  that passes through scipy upstream (Delaunay, a convex hull, the polytopes) cannot be
  matched by construction: a port compares quantities that do not depend on the order of
  vertices, or reads the mesh from a fixture the oracle wrote.
* **Upstream defects met on the way** (not followed; listed in the survey): the sign of
  kerr's sky, `sphere_vortices`' midpoint, a guard in `qem`, koebe's identity boost, and
  the seam of the periodic strip in `convection` and `saltfingers` (confirmed on the oracle
  in WP4). The survey also named `lens_camera`'s root, wrongly: the oracle shows the head's
  root is the right one and the pin's, which the port had followed, the far one (WP5).

## ADR-074: What the idioms pass found missing (Phase 16, WP2)
*Status: built (Phase 16, WP2). It adds to ADR-051, ADR-052 and ADR-057; one clause of
ADR-057's rule is new.*

* **The problem.** The idioms pass (branch `ga-idioms`, merged before this phase) moved the
  workspace onto the library's own operations and listed where callers still went around
  it: four larger gaps, eight smaller ones, four suspected bugs, three guides it had not
  read. Each is decided here; a gap with fewer than two callers stays a line in `TODO.md`.
* **A VGA vector as a PGA point and back** (`extras.rs`, PGA2D with VGA2D and PGA3D with
  VGA3D, behind both features). `Point::from_vector(v)` is the point of weight one at the
  tip of `v`, `Point::along(v)` the direction along it, `p.to_vector()` the vector from the
  origin (the weight divided out) and `p.ideal_vector()` the ideal part as a vector. The
  conversion is the inclusion followed by the dual, as numga places coordinates
  (`(vector + w).dual()`), so the orientation flips as a dual's does (ADR-051): a vector of
  orientation `O` gives a point of `Flip<O>`, the default vector the default point. A test
  states that both routes (the inclusion then `dual()`, and `Plane::from(v).normal()`) agree
  with no sign. The first name, `Point::at`, clashed with every kind's generated
  `at::<I>()`. `along` gives a point of weight zero and not the `Direction` part, because its
  callers feed translations, rotations and `origin + direction`.
* **A standard algebra held by a declared one.** `algebra!` takes `subalgebra vga3d;` and
  `subalgebra vga3d as [ex, ey, ez];` (the generators listed in the standard algebra's
  order; several statements may stand): the generator emits `FromSubalgebra` from the
  standard algebra's kinds into the declared one's, in a module `{standard}_in_{name}`, by
  the rule and the proofs of ADR-057 run while the macro expands. The standard specs reach
  the generator as `gax_gen::standard`. **One clause more than ADR-057 had:** a held
  generator has to be orthogonal to the declared algebra's other generators; without it
  `ι(a b) = ι(a) ι(b)` fails for an intrinsic right operand (a test shows it failing), every
  standard pair meets it, and the parser refuses a declaration that does not. The statement
  needs the standard algebra's feature in the user's `gax`. Cost: the expansion of an R(3,1)
  declaration goes from 0.26 to 0.34 s to 0.30 to 0.42 s (generator unoptimized), 15.6 KB
  more code on 1.15 MB.
* **The mean of points and the point between two.** `Point::centroid(points)` is the sum
  unitized: the mean at equal weights, the centre of mass at others; NaN for no points, not
  finite for weights that sum to zero. `p.lerp(q, t)` is `(1 − t) p + t q`, over `Coef`,
  proved exactly over `Fp`. No `midpoint`: it is `lerp(q, 0.5)`.
* **Closeness.** No per-coefficient method joins `ApproxEq`. Instead a plain number
  compares as a value: `ApproxEq` for `f32` and `f64`, and for `Complex<T>` and the values
  over it. The five test files that carried a private `close` (two of them generated) moved
  to `approx_eq`; no test failed and no tolerance changed. Found on the way: `approx_eq`
  accepted an infinite coefficient against a finite one; a difference now has to be finite.
* **The smaller gaps.** Added, each with two callers or more: `ideal_dot`,
  `ideal_norm_squared` and `ideal_norm` on the `Direction` parts; `sta::Vector::
  spatial_vector()` (a `vga3d::Vector`, the orientation kept; `sta2d` to `vga2d` with it);
  `norm_squared` over `Coef` (a polynomial; it asked `Real`), in the generator;
  `Point::bounding_box(points) -> Option<[Point; 2]>`. Not added, one caller each, in
  `TODO.md`: a CGA plane as a PGA plane, the exponential of a map, the norms of a sparse
  map's rows (a row may repeat a coupling).
* **The suspected bugs.** A NaN passed 13 accuracy tests: `fold(0.0, f32::max)` drops it
  (shown on an all-NaN result: error 0, passes; with a maximum that keeps it: error NaN,
  fails). They compare by `max_abs_diff` or a NaN-keeping maximum now. `solvers_pga3d`'s
  unit motor is made by the library, not by a clamp under `Unit::new_unchecked`. The filter
  in `orientation_wu_experiment` and `unit_rows` are the ports' (the second half of WP2).
* **The ports' half.** The example crate moved onto all of it: a vector's point, direction
  and spatial part in 22 files, the centroid, `lerp` and the bounding box in 27, the
  subalgebra statement in koebe's R(3,1) and the 3-sphere's R(4,0) (eight places), the
  directions' dot and length in the contacts, complex values compared as values in two
  ports; twelve private helpers went. **The Wu experiment's filter was a bug of the port:**
  it read a point's weight where it meant the distance from the nucleus, so it removed
  nothing and electrons were drawn on the nucleus in all three panels; it is the
  `ideal_norm` of the difference now, with a test that failed before. `unit_rows` reads the
  rows' lengths from the couplings (repeats summed, bit-equal to the dense rows). **The
  folds were counted: 214, not about 150.** 106 feed a check and keep a NaN now
  (`testing::larger`, or `max_abs_diff` where they ran over values); 93 scale a drawing and
  15 scale a port's own computation, where the NaN stays in the data, and stay. No test
  failed once a NaN was kept. Left on purpose and why: a 3D vector's planar part (no left
  inverse of an inclusion in gax, six places), the means and boxes of VGA values (four
  places; the functions are the points'), a macro over two algebras.
* **`check-units` in CI.** The step stopped at `adjoint_kernels` on stable Windows and macOS
  on Phase 15's head and on main: its float test overflowed the 2 MB stack of a debug test
  thread there (jets of 26 directions under the unit checks). The step now runs every binary,
  first and without colour, and names an abort; the test ran on a thread of 64 MB until it
  went with its experiment (WP8).
* **Left.** The specs stay in `crates/gax/specs/` and `gax-gen` reads them by a relative
  path, so `gax-gen` cannot be packaged alone: before a release they move (about 30
  references). Fields have no solve in a pairing, so `fields.md` still reads a gradient's
  coefficients once.

## ADR-075: A kind and its complement pair with the extrinsic factor first
*Status: built (Phase 16, WP3). It changes ADR-053 (the adjugate) and ADR-014 (the trace of
two inputs): the same maps, another sign on some of them in even dimensions. Laws F and G
are restated.*

* **The problem.** The adjugate and the trace of two inputs read a pairing `⟨x ∨ y⟩₀` of a
  kind with its complement. gax, as numga did at the pin, put the complement on the left
  whatever the orientations. Exchanging a blade of grade `k` with its complement costs
  `(−1)^(k(n−k))`, so in an even dimension the order matters on blades of odd grade, and
  with the complement always on the left `t.adjugate().adjugate()` was `−t` on such kinds
  (law G carried a `swap_signs` for it), a positive form could pull back to a negative one,
  and the ports carried compensating signs. numga changed its rule in `4e5f35cc`.
* **Decision: numga's rule, on its merits.** Of a kind and its complement exactly one is
  extrinsic (the complement's orientation is `Flip<O>`, ADR-051); the pairing is read with
  that one first. Then the adjugate is an involution in every dimension, a correlation that
  is symmetric in the reading equals its adjugate, and a positive correlation pulls back to
  a positive one.
* **How.** `Complement::PAIRS` keeps its type, `&[(usize, bool)]`; its flag is now the sign
  of the pairing read with the extrinsic factor first. The generator computes both orders
  per blade and the constant chooses by the orientation's sign, so `Adjugate`,
  `TraceInputs`, `Correlation::eigh_in` and the cells' pairing of the sparse solves
  (`CellPairing`) keep their code and follow together. (The survey had planned a third
  field and a function `pair(i)`; one table that is already right needs neither.) The
  standard algebras are regenerated: each table is written in both orders, which differ
  only in even dimensions (VGA2D, PGA3D, STA, CGA2D, CSTA) and there on blades of odd grade.
* **What changes sign.** For `t: B <- A` in an even dimension, a coefficient of the adjugate
  is the old one times `−1` for each of its two blades that is of odd grade and of an
  extrinsic kind. A whole map is negated when exactly one of the two kinds is extrinsic and
  odd (`Plane<(Point,)>`), or both are extrinsic and of opposite parity
  (`Vector<(Scalar,)>`, `Bivector<(Vector,)>`); nothing changes between intrinsic kinds or
  extrinsic kinds of one parity. The trace of two inputs is negated on the odd blades of an
  intrinsic first input. Measured against numga at both revisions
  (`research/experiments/numga_pairings.py`, ADR-073).
* **The laws.** G: the defining identity is stated in the reading; `adjugate` twice is the
  map (the helper `swap_signs` and the laws' dimension argument are gone); new, a
  correlation symmetric in the reading is its own adjugate, and a positive correlation
  pulls back to a positive one. F: the form with the extrinsic factor first traces to the
  map's trace; new, the trace of two inputs is the same with its slots exchanged.
* **The callers.** 14 of the ports' 89 calls changed sign, in five ports, each brought to
  its natural sign and not patched: fresnel (`wave.adjugate() == wave`, as numga's head
  asserts), moving mirror (the code unchanged, the form's signs now stated and asserted,
  and the causal wake's value at a site equal to numga's at `6e6dbaa4`), Dirac–Kähler (the
  divergence is minus the gradient's adjugate, said so), Regge calculus (`lhs − rhs`), and
  the Whitney forms (the energy is positive, the Galerkin sum adds).
* **Rejected.** Keeping gax's rule and a sign table against the oracle: every fixture and
  every new port from numga 2.0 would carry it, for a rule whose only merit was that it was
  there first.

## ADR-076: `antinorm`, the size of an intrinsic value through its dual
*Status: built (Phase 16, WP3). It adds to ADR-009 and ADR-052; `metric` and `norm` are
unchanged.*

* **The problem.** numga 2.0 measures an intrinsic value by its dual: `antinorm`, and `dot`
  of two intrinsic operands, which is the dot of their duals (ADR-073). 66 of its examples
  call `antinorm`, 11 of the 23 new ones outside PGA's points and directions, where gax had
  only `ideal_norm` (PGA2D and PGA3D points and directions) and otherwise spelled it
  `hodge().norm()` or `dual().norm()` by the algebra.
* **Decision.** Every kind has `antinorm_squared()` (over `Coef`, as `norm_squared` is) and
  `antinorm()`, generated, generic over the orientation. Of an extrinsic value it is the
  norm; of an intrinsic one the norm of its dual: the Hodge dual in a non-degenerate algebra
  (so `±norm_squared`, by the sign of `I ~I`), the complement `dual()` in a degenerate one,
  where the Hodge dual drops the null blades (a PGA point's bulk, a direction's length, a
  joined line's moment). `antinorm` takes the absolute value under the root, as `norm`
  does; numga's is NaN where the square is negative, and the doc comment says so.
* **`metric` stays.** numga's `dot` of intrinsic operands is `(I ~I) · metric` in a
  non-degenerate algebra and `ideal_dot` on PGA points. gax keeps one bilinear: `norm`,
  `contract`, the adjoint and law S are stated in `metric`, and numga kept the same form as
  `scalar_product(b.reverse())`. An orientation-aware `metric` would have broken
  `x.metric(x) == x.norm_squared()` for intrinsic values. Guide section 17 has the mapping.
* **`ideal_norm` stays** as the PGA name on points and directions, and is the same number:
  a point's `ideal_norm_squared` is the antinorm of its coefficients read as an intrinsic
  point; a law ties the two.
* **Law V** (`antinorms`, a generated list per algebra, exact on symbolic coefficients): the
  squared antinorm of an extrinsic value is its squared norm, of an intrinsic one its
  dual's. `tests/antinorm.rs` has numga's values per blade for PGA2D, PGA3D and STA in both
  orientations (`research/experiments/numga_antinorm.py`).
* **Left.** No WGSL `antinorm`: the value kernels of the shader backend carry no
  orientation. A kind over the value-method budget (ADR-060) has neither `norm` nor
  `antinorm`.

## ADR-077: The simplicial topology's constructors and operators, in numga's order
*Status: built (Phase 16, WP3). It adds to ADR-049 and ADR-058; `Topology::new` and the
order of the simplices it derives are unchanged.*

* **The problem.** numga 2.0 moved its mesh into the library as `numga.topology.Simplicial`,
  with constructors (`chains`, `loops`, `grid`, `torus`, `rings`) and operators between
  dimensions (`product`, `cone`, `border`, `subset`, `off`). 153 of its 191 examples build
  their mesh by them or by the stock shapes on top of them, and 11 of the 23 new ones need
  the product triangulations (ADR-073). A port's numbers per vertex or per face agree with
  the oracle's only when vertices and simplices come in the same order, and gax's `Topology`
  was built from a listed set of top simplices only: every port listed its own.
* **Decision.** The constructors and operators that the examples use are `Topology`'s, each
  numbering exactly as numga does, proven entry by entry against a fixture the oracle wrote
  (`tests/fixtures/numga_topology.txt`, 40 topologies: the simplices of every dimension, the
  facets with their signs, `off`, the pieces, the Euler characteristic, the orientation, the
  sides; script `research/experiments/numga_topology.py`). The lower simplices that
  `Topology::new` derives number as numga's for the same top list, so nothing existing moves.
  * `Topology::<2>::chains(lengths)` and `loops(lengths)`: open and closed paths.
  * `Topology::<3>::rings(rings, sectors)`: the disk of rings.
  * For `N` of 2, 3 and 4 (paths, triangles, tetrahedra): `product(&self, path:
    &Topology<2>) -> Topology<N + 1>` (numga's staircase: a vertex is `v_base · V_path +
    v_path`, the base's edges sorted), `cone(&self) -> Topology<N + 1>` (the apex is the next
    vertex number), `border(&self) -> Topology<N − 1>` on the result's dimension, and
    `Topology::<{N + 1}>::grid(shape)`, `torus(shape)` as products of chains and loops.
  * For every `N`: `subset::<M>(&self, selection) -> Topology<M>`, `off(n, m)` (for each
    `m`-face of an `n`-simplex the vertices not on it, as `Incidence`s) with the free
    function `complements(n, m)`, `components()` (the piece of each top simplex), and
    `sides()` (each facet between two top simplices with the two vertices across, numga's
    `facet_opposites`; four ports held a copy for triangles).
  * `Mesh::from_topology(topology, vertices)`.
* **`N − 1` and `N + 1` in a return type** are written by a macro per dimension, as
  `outward` is: the methods are inherent, need no import and return concrete types. The
  price is a turbofish at a constructor (`Topology::<3>::grid([3, 4])`). A trait with an
  associated type was the other way; it would have needed an import at every call.
* **`border` and `subset` keep the parent's vertex numbers**, as numga's do, so fields on the
  parent's vertices read on them without a map back. `boundary()` (the indices of the
  boundary facets, in the facets' own order) stays beside `border()`.
* **The stock shapes** stay out of the library, as upstream's do
  (`examples/util/shapes.py`): `examples/numga/src/shapes.rs` has `box2`, `box3`, `disk`,
  `torus`, `flat_torus`, `sphere` and `ball` on the constructors, vertices as VGA vectors that
  the caller places, each against an oracle fixture (simplices exactly, vertices to
  `1e-12`). The head's sphere starts from an icosahedron that comes out of Qhull upstream:
  its 12 vertices and 20 faces are a listed constant. The pin's icosphere and torus stay for
  the ports written on them.
* **Laws** (law Q, on random and fuzzed complexes; the fuzz target `mesh_complex` runs the
  same checks): the subset of everything is the complex; cones and products keep `d ∘ d = 0`,
  the orientation, pseudomanifoldness and the Euler characteristic they should have; the
  border of a pseudomanifold is closed and signed as `d`.
* **Not taken:** `Cubical`, `MultiChain`, `ChainMap` (ADR-073); `neighbours`, `on`, a
  manifold test over vertex stars, the `Dual` object (at most one example each).
* **Two differences to know.** gax's `euler_characteristic` counts a vertex that is in no
  simplex and numga's does not, which shows on borders and subsets. And numga's `flat_torus`
  is not unit-edged: `product` sorts the base's edges, so the seam's diagonals have length
  `√3`; the port's shape matches the oracle and says so.

## ADR-078: A sandwich is typed by what it computes
*Status: built (Phase 16, WP3; found by a port). It amends ADR-034: no standard algebra's
generated code changes.*

* **The problem.** The generator asked, before deriving a sandwich `v >> x`, for a declared
  kind that holds every blade the product tables allow in `(v x) ~v`, and gave no sandwich
  where there was none. The symbolic derivation that follows finds the kind the sandwich
  really lands in, with the blades that cancel gone. The standard algebras always have a
  kind for the tables' support (an even kind, a multivector); an algebra declared for a port
  often has not. The thermodynamics ports' five-dimensional spacetime declares bivectors and
  a boost `[1, ext]` and no kind of grades 0, 2 and 4: the boost had `>>` as a `Unit` only
  (there the passenger's grades are assumed, ADR-020), and the port boosted by a commutator
  series.
* **Decision.** For a versor within the size of the fused sandwiches the symbolic path
  decides: the tables give only the bound on the map's size. A kind whose elements are all
  versors gets its sandwich onto every kind it preserves; a kind with elements that are not
  still gets none where the result leaves the declared kinds. The plain sandwiches of large
  versors (from 7D on) keep the tables' kind, as they have no symbolic result to read.
* **Checked.** `gax-regen --check` passes unchanged. A test declares a spacetime with
  bivectors and one boost plane and no further kind (`tests/macro_algebras.rs`): it did not
  compile before, and `(2 + e14) e12 (2 − e14) = 5 e12 + 4 e24` exactly.

## ADR-079: A direct solve is one call of the tape, by its implicit rule; the Hessian at a solved equilibrium
*Status: built (Phase 16, WP7). It builds section 1 of ADR-071 for the direct solves and the
second-order function that section named. The iterative solves, `lstsq`, `inverse` and `eigh`
have no rule. Law T gains the rule's cases.*

* **The problem.** A factorization inside a function on the tape was recorded operation by
  operation (ADR-071): electrostriction's energy took 54 234 entries, two thirds of them the
  elimination of a 38 × 38 system, and the tape's Hessian factored once per column, 35 times
  the time of the chain rule the port wrote by hand.
* **A rule's call.** Beside its entries for single operations the tape has one kind of
  call, the rule's. (It was built beside the call of ADR-070's generated kernels and left
  that one as it was; the kernel's call was deleted with its experiment later in the
  phase, with nothing of the rule's resting on it.) Its marker entry is `u32::MAX − 2`; it
  has a *block* of its own in the tape's side lists (the entry numbers of its inputs,
  numbers it keeps, integers it keeps) and may *share* a block with other calls; its
  outputs are leaves, entries with no operands that the marker entry follows, so that the
  sweep, coming from the end, meets the call when every later use of its outputs has been
  swept; and its pullback is a function `Rule::pull(shared, own, w, back)` over any `Coef`,
  which the sweep calls on a scratch vector and scatters to the inputs. A solver reaches it
  through hidden items of `Coef`: `RECORDS_RULES` (true for `Var` only), `rules()`,
  `unrecorded()` (the number without its history), `keep(inputs, values, integers)` (a
  shared block) and `recorded_rule::<R>` (a call). No public `tape::rule`, as ADR-071 said.
* **The solves.** `SparseMap::factor` (and so `solve_direct`, `try_solve_direct`, a block
  map's) on tape values takes the map's entries as they were assembled, factors their
  numbers without their history, in the same code and so with the same pivots and the same
  bits, and keeps the factors in a shared block: the columns' and rows' orders, `L` and `U`
  with their patterns, the pivots as reciprocals, and where each entry of the map sits.
  Every `solve` by those factors (`SparseLu::solve`, `BlockLu::solve`) is one call: the
  substitutions on the numbers, the right-hand side's entries as inputs, the solution kept.
  A map's `solve` and `try_solve` (`SquareMap`, the dense LU) do the same, a call per
  column of a right-hand side with slots. The pullback of a solution's adjoint `w` is
  `λ = A⁻ᵀ w` through the transposed factors, which is the right-hand side's adjoint, and
  `−λᵢ xⱼ` on every entry the map has at row `i` and column `j`: one transposed solve and
  one pass over the cells. It uses the ring's operations only, so it runs unchanged over
  `ℤ/p` and on the dual numbers of `tape::hvp` and `field::hessian`. An entry that is zero
  at the point is an entry (law T's case), an entry given twice gets its derivative twice,
  and a factorization of constants solved against constants records nothing.
* **`f32` and `f64` code is the same code path, by construction.** Each hook is behind
  `if const { T::RECORDS_RULES }`, false for every coefficient type but `Var`: the float
  path is the old body under a new name (`eliminate`, `substitute`) and an `Option` that is
  `None`. Nothing is compared bit by bit against a copy of the old code; the solvers' own
  tests (`solver_lanes`, the fixtures) pass unchanged, and one test asserts that floats keep
  no block and that `solve` is the substitution, bit for bit. On the tape the value of a
  function through a solve has the jets' bits with the rule and without it (tested).
* **The Hessian at an equilibrium: `field::hessian_at_equilibrium(held, response, residual,
  x)`.** For an energy `F(x, p)` whose inner unknowns `p` sit where `∂F/∂p = 0`, the Hessian
  of `x ↦ F(x, p(x))` is `∂²F/∂x² − Jᵀ R⁻¹ J` with `R = ∂²F/∂p²` and `J = ∂(∂F/∂p)/∂x`. The
  function takes the explicit part as a map (`held`: the caller has it from `hessian_of_sum`
  or `field::hessian` with `p` held), the factorization that solved for `p` (a `SparseLu`:
  nothing is factored again) and the residual `x ↦ ∂F/∂p` with `p` held as a function on
  jets. It evaluates the residual once per site of `x` on jets along that site (the columns
  of `J`), solves each column by the factors, and pairs: the upper triangle, mirrored, so
  the softening is symmetric to the last bit. It is in `gax::field` beside `hessian` and
  `hessian_of_sum` because it returns what they return, a `SparseMap` of forms on two sites,
  and is named for what the result is. The explicit part is an argument and not a second
  closure because a closure has one coefficient type and the fastest explicit part is the
  caller's sum of local terms: a generic `F` would be differentiated twice by 38 sweeps of
  the tape, 5.8 ms on the port, nine times the whole function's time. ADR-071 called it
  `field::hessian_through(solve)`; a solve is not what it takes.
* **What differed from ADR-071's design.**
  * The rule has a marker, lists and a constant of its own (`RECORDS_RULES`), where
    ADR-071 would have recorded it through the kernels' call of ADR-070 (`RECORDS_CALLS`):
    a kernel's call was fixed in size by its type, and the rule was not to depend on
    whether that experiment stayed. It did not stay: the kernel's call was deleted with
    the experiment in the same phase, and the rule's call is the tape's only call.
  * A factorization and its solves are separate calls that share a block, where the table
    of ADR-071 had one call with the factors in its side list: a kept factorization solves
    many right-hand sides, and `Ā` sums over all of them.
  * The factors are computed in the tape's own value type, on numbers without history, not
    on the plain numbers: `Coef` has no associated plain type, and the same generic code
    then runs with the same bits. The pullback reads them as plain numbers from the side
    list. (The estimate that the factorization "vectorizes on plain numbers" does not
    hold: a tape value is a number and an entry's index.)
  * `Fp` is not `Real` and the solvers pivot by size, so "over `Fp`, exactly" needed a
    type for the tests alone that orders `ℤ/p` by its representatives.
  * A switch, `tape::set_rules` (hidden, per thread): the recorded elimination is the
    oracle of the exact tests and the "before" of the timing, in one binary.
* **Singular maps** are reported as in floats, with the rule and without: `factor` returns
  `Singular` and keeps nothing, `try_solve_direct` and `try_solve` return `None`,
  `solve_direct` panics. A map's `solve`, which gives non-finite coefficients for a
  singular map, gives non-finite derivatives along the map's entries with them (the kept
  reciprocal of a zero pivot is infinite): never a finite number that is not the derivative.
* **Checked** (law T; numerics.md, "Reverse mode"). Over `ℤ/p`, exactly, against the
  elimination recorded operation by operation, at first and second order: the sparse
  factorization with three solves, an entry zero at the point in six places, a doubled and
  a constant entry; the dense one with rows exchanged; the call itself (stale blocks, a
  full tape, constants). In `f64` against the jets and the recorded elimination: the jets'
  bits for the value, and the gradient within `64 n ε κ` of the largest derivative
  (seen: under `2 ε κ`, at conditions up to `3·10⁷`); second derivatives; singular maps;
  and `hessian_at_equilibrium` against `hessian_forward` and `hessian` through the solve.
* **Measured** on electrostriction (19 dipoles, 38 inputs, a dense 38 × 38 response), old and
  new interleaved in the port's test binary, the 1-minute load 1.15 to 1.39 at the start
  (performance.md, "Derivatives through a direct solve"). One recording of the energy is
  14 965 entries and 0.63 MB where it was 54 252 and 2.17 MB. The gradient through the solve
  takes 216 to 225 µs where the recorded elimination takes 348 to 358 µs: 1.6 times faster
  (1.59 to 1.63). The Hessian by `hessian_at_equilibrium` takes 633 to 695 µs where the
  port's rule by hand takes 673 to 745 µs: 0.93 of it (0.92 to 0.95; the mirrored triangle
  is half the pairings). The tape's own Hessian, a factorization per column, takes 10.7 to
  10.9 ms where it took 20.5 to 20.8 ms.
* **H5: the first half refuted, the second confirmed.** The gradient is not at a third of
  the recorded one's time. The entries fell to 28 %, as ADR-071 estimated, but the time
  cannot follow them: the energy's value alone takes 82 µs in `f64`, 80 µs of it the sparse
  LU of the dense system, which the rule still runs once, on tape values without history
  at the same cost; a third of the recorded time would be 1.45 values. With the rule the
  gradient is 2.7 values (4.4 without). The Hessian is within 2 times of the port's by
  hand: it is faster, and the port's rule by hand is replaced by the library's
  (`Lattice::derivatives`; the one by hand stays in the port's tests as a check and as the
  timing's "before"). A Newton step takes 771 µs, 645 µs of it the derivatives.
* **Left.**
  * No rule for the iterative solves, `lstsq`, `inverse`, `eigh` (no port differentiates
    through one), nor for `Pairing::solve`, which is recorded as before. `SparseMap::eigh`'s
    shift-and-invert factors through `factor` and so takes the rule on tape values; that
    path has no test.
  * What bounds the gradient now is the factorization itself: the sparse LU takes 80 µs on
    a dense 38 × 38 system, whose 18 000 multiply-subtract pairs a dense elimination would
    do in a fraction of that (an estimate, not measured). A dense path in `factor` for a
    full pattern would help floats and the tape alike.
  * A map of a few coefficients (a 4 × 4 `solve`) records one call of 5 entries where the
    elimination took some 50; whether the call's fixed costs (a block per factorization, a
    scratch per sweep) make it slower there was not timed. No size threshold was built.
  * `tape::gradient_with_bound` does not bound the rounding through a solve's call (it
    passes through with the call's signs); the bound through a solve is the stated
    `64 n ε κ`, tested and not computed per call.
  * `hessian_at_equilibrium` takes a `SparseLu`; a block system's factorization or a dense
    map's as the response has no form yet, and the response must be symmetric (an energy's).
  * No public `tape::rule`: a port with a fixed-point iteration or a root find of its own
    still records it.

## Hypotheses

| # | hypothesis | verdict | evidence / decision |
|---|---|---|---|
| 1 | Types generic over open slots; ops written once; `S ++ () = S` for generic `S` | **kept** | ADR-003, ADR-005; compiled experiments e11, e14 |
| 2 | Plain generic functions are the composition language | **kept** | ADR-014; API names adjusted (`trace::<I>`, `adjoint` via complement) |
| 3 | Labelled slots record equality groups | **changed** | ADR-015: equality by kind (`fill`, type-level `KindEq`); symmetrization over equal slots left to tracing |
| 4 | Build-time tracing with a symbolic coefficient type | **kept, refined** | ADR-010, ADR-016: bounded expansion; verified; never worse than the generic code |
| 5 | Three performance tiers | **changed** | Tier 1 is emitted straight-line code, not constant tables (ADR-006); dispatch by `Slots` methods (ADR-012) |
| 6 | Build the map, then apply it | **kept** | For 1024 points the map path beats the direct sandwich: 1.44 µs vs 1.88 µs (AoS), 0.50 µs vs 0.72 µs (SoA, AVX2); see performance.md |
| 7 | IEEE float semantics limit folding | **confirmed** | ADR-007; asm evidence in research.md §6 |
| 8 | Own solvers with closed forms by type | **kept** | ADR-017, ADR-019, ADR-020; property-tested, branch free, SIMD lanes match scalar |
| 9 | Batching via SoA and SIMD coefficients | **kept** | 1024 rigid transforms: 0.50 µs (gax f32x8) vs 1.11 µs (glam Affine3A loop) |

### Phase 14

Stated before the work (`.claude/briefs/phase-14.md`), with what was measured. Timings and
their conditions are in performance.md, "High dimensions (Phase 14)".

| # | hypothesis | verdict | evidence / decision |
|---|---|---|---|
| H1 | Blade products on demand change no generated byte and make `gax-regen` no slower (time, peak memory, all algebras) | **bytes and memory confirmed; time refuted by 1.4 %** | ADR-059. `gax-regen --check` passes with the new generator, and the 75 `algebra!` declarations of the tests, benches and examples emit identical modules. Peak memory 0.996 ± 0.060 of before. One algebra on one thread: 1.013 ± 0.002 (`cga2d`) and 1.015 ± 0.003 (`sta`) of the time before; the full run on 16 threads (1.014 ± 0.064 in CPU) cannot show it. Kept: the table is what limited the dimension |
| H2 | Algebras of 10D to 16D that declare few grades generate, compile and pass their laws within the memory cap, in a CI time like the 9D tests' | **confirmed** | ADR-060. R(10,0), Cl(9,1) on a null basis, Cl(10,1), Cl(11,3), R(16,0): generated in 0.2 to 1.1 s and at most 0.4 GB, built and tested in 4 to 6 s and at most 1.2 GB each in debug (a dense 9D algebra: minutes, 2.5 to 4.5 GB), laws L and S over `Fp` and so(n)'s bracket laws pass, on half a test thread's stack. CI's job for the algebras of 7D and up took 6 min 38 s with the five new test files (7 min 58 s on `main` a month before, without them: the runners differ by more than the tests add) |
| H3 | An LU inverse in the minimal matrix representation: CSTA `Multivector` from 15 µs to under 1 µs, CSTA `Even` and CGA3D `Multivector` under 0.5 µs, no less accurate than Shirokov with Newton–Schulz | **confirmed** | ADR-061, the statement `matrix inverse;`, which CGA3D and CSTA declare since the gate (approved 2026-12-03). CSTA `Multivector` 14.6 µs → 282 ns, CSTA `Even` 2.65 µs → 121 ns, CGA3D `Multivector` 2.31 µs → 128 ns in `f64` (three repeats within 4 %), `f32` faster still, `try_inverse` 209 to 599 ns. More accurate, not less: the error is 2 to 5 `ε` times the condition up to 10¹⁴, where Shirokov's has no correct digit from a condition of 10⁴; equal residuals on random values. The even parts of R(7,0) and R(8,0): 87 and 254 times faster (performance.md, "The inverse in matrices") |
| H4 | Opt-in matrix products: 9D `Even * Even` from 43 µs to under 5 µs; a loss below about 6D | **the gain confirmed; the crossover is lower, near 4D to 5D** | ADR-062, the statement `matrix products;` (no standard algebra declares it). The even part of R(9,0): 41.2 µs → 1.16 µs in `f64` (35 times), 43.1 µs → 1.03 µs in `f32`; the whole of R(9,0) 166 µs → 4.3 µs. Not a loss below 6D: the matrices win from about 256 terms, 1.3 to 1.4 times for the even part of 5D and the whole of 4D, 4.7 for the whole of 5D, 7 for the even part of 6D, and lose only for the even part of 4D (64 terms, 0.69). Rounding changes in kind (a bound on the whole product, exact zeros become noise: numerics.md). CGA3D's and CSTA's dense products would gain 5 to 15 times; left off, the owner's call (performance.md, "Products in matrices") |
| H5 | Schemes with fewer multiplications lose on `f32` and `f64` and win on expensive coefficient types | **the loss confirmed; a win on some of the expensive types only** | ADR-065, the statement `schemes;` (an experiment; no standard algebra declares it). The table's time over the scheme's, for the complex numbers (3 multiplications for 4), the quaternions (8 for 16) and the dual quaternions (24 for 48): `f64` 0.76, 0.51, 0.92; `f32` 0.88, 0.23, 0.43; `Dual<f64, 6>` 0.94, 0.82, 1.08 (its product vectorizes and takes what its sum does); `Complex<f64>` 1.39, 1.40, 1.31; `Dual<Dual<f64, 3>, 3>` 0.75, 1.84, 1.43; `Fp` 1.67, 1.05, 1.27; polynomials 1.12, 1.45, 1.43 where the coefficients share their variables and 0.57, 0.38, 0.41 where each is a variable of its own. The rounding bounds are 6 to 14 times the tables' (errors seen in `f32`: 1.5 to 3.4 times), and exact zeros become noise. Adopted nowhere: where the speed supports it the error bound does not (performance.md, "Fewer multiplications") |

### Phase 15

Stated before the work (`.claude/briefs/phase-15.md`), with what was measured. Timings and
their conditions are in performance.md, "Derivatives of many inputs". The rows name the
functions as they were when measured: since ADR-072 the `field::gradient` and
`field::hessian` of H2, H3 and H5 are `field::gradient_forward` and
`field::hessian_forward`, and `tape::field_gradient` is `field::gradient`.

| # | hypothesis | verdict | evidence / decision |
|---|---|---|---|
| H1 | Fewer than one in ten of the ports' derivatives needs a tape | **confirmed** | ADR-066, `docs/research/derivatives-survey.md`. Of 81 derivatives taken by jets or by hand, 46 are of one small kind, 29 are sums of local terms and 6 (7 %) are deep functions of many inputs, all of 27 to 38 inputs and four of them in tests. numga itself went from 14 examples calling `derivative` to 4 between the pin and its head |
| H2 | The assembled gradient of a sum of local terms costs under 10 energies at every size and beats `field::gradient` from about 10 sites | **the factor refuted by a little (10.2 to 14.9); the win confirmed, and earlier** | ADR-067. A chain of 8, 32, 128, 512 sites: 14.9, 11.3, 10.4, 10.2 energies, flat in the size; 2.8, 11.5, 45 and 178 times faster than `field::gradient`. The assembled Hessian: 7 gradients, 9.9 to 37 000 times faster than `field::hessian` |
| H3 | A tape gradient costs under 30 values in `f64` at 32 bytes an operation or less, and forward mode wins below about 12 inputs | **refuted: 28 to 37 values where the function is scalar code, 115 to 122 where it is vectorized kernels; forward wins below about 27 inputs** | ADR-068. Entries of 32 bytes (40 with the sweep's number), 4.1 to 5.8 ns an operation. The chain: 36.7, 30.7, 27.8, 27.6 energies. The camera's misfit: 18.4 µs for a value of 151 ns. The tape over forward jets: 11.6 at 6 inputs, 1.15 at 24, 0.65 at 48. On a field the tape beats `field::gradient` from 8 sites (1.14) |
| H4 | A Hessian on a step, forward over reverse, costs under 3 tape gradients | **confirmed** | ADR-068. 1.35 on the camera's misfit, 1.64 to 1.68 on the chain; reverse over forward 3.15 |
| H5, first half | A minimizer in gax reproduces freeform's step for step and reaches scipy's minima | **confirmed** | ADR-069, `gax::minimize`. Freeform's iteration transcribed against it: the same steps, bit for bit without fused multiply-adds and within `7.5e-13` with them. scipy's L-BFGS-B on a quadratic form, a curved valley and a chain: the same minima (states to `1e-8`), in 0.95 to 1.06 of its iterations and 1.01 to 1.18 of its evaluations |
| H5, second half | Freeform with its forces from WP2 or WP3 is at most 2 times slower per time step | **refuted: 3.2 times by the tape, 35 by sums of terms** | Measured in the port (performance.md, "The ports"): 6.3 ms a step with the stress by hand, 20.2 to 20.6 ms with `tape::field_gradient` per band of samples, 225 ms with `gradient_of_sum` (a sample reads all 36 controls, so its jets run 108 directions). The port keeps its stress, which is two geometric terms (the adjoint's adjugate and the cofactor) and reads well; the tape's gradient of the energy alone is a test of it at `1e-13`. What would win here is the chain rule through the nine coefficients of the local deformation, which gax has no function for (TODO.md, findings of WP5) |
| H6 | Generated adjoint kernels are at least 3 times faster than the tape through the same kernels and record 5 times fewer bytes; in a non-degenerate algebra the adjoint of a product is a product that exists already, with a reverse | **confirmed in time where the function is kernels (5.6 and 12 times), the bytes 4.3 and 11.8 times; refuted on the camera's misfit (1.4 times in both). The second half holds for the geometric product, not for every product** | ADR-070, behind `adjoint kernels;`, adopted nowhere. A chain of a thousand motor products: 92.8 µs for 521 µs, 0.90 MB for 3.84 MB; of CGA3D's even versors: 282 µs for 3.40 ms, 1.73 MB for 20.5 MB; the camera's misfit 13.1 µs for 18.4 µs (the calls replace 35 of a hundred entries). The price: the module 1.6 (PGA3D) to 2.3 times (CGA3D) larger, a build 1.2 to 2.6 times longer. Of two adjoints per product, a product of the algebra read through a pairing (signs, complements, a projection) computes 1 452 of 1 490 in VGA3D, 1 600 of 1 778 in CGA3D and 2 436 of 2 630 in PGA3D; of the geometric product's 200 of 200, 230 of 242 and 368 of 374 |

### Phase 16

Stated before the work (`.claude/briefs/phase-16.md`), with what was found.

| # | hypothesis | verdict | evidence / decision |
|---|---|---|---|
| H1 | Of the 168 example units of numga's pin, all touched upstream, at most a third changed what they compute; the rest needs no change of the port, or a rename | **refuted as written, confirmed in what it was for** | ADR-073, `docs/research/numga-2-survey.md` section 6. Read at both revisions: 159 of 168 changed a check (155), a scenario (77) or the formulation (31), because upstream merged and retuned its tests everywhere. But 115 ports need nothing and 2 a rename; 51 (30 %) need work: tests 32, a scenario 8, a formulation 11 **In the work (WP5):** 87 of the 166 older ports changed, most by a few checks, where the survey had counted 51 that needed work. The difference: small checks the head's `main()` functions gained and the ports lacked (found in units the survey had marked as needing nothing), optional additions that were taken, and six ports that had followed a numga older than the pin in a scenario or a test (electrostriction's animation, epipolar's triangulation, kalman's bound, koebe's and bezier's frame counts, the eddy brake's tilt). The survey was wrong about one defect (`lens_camera`'s root: the pin's, not the head's) |
| H2 | The 23 new examples need at most 8 new gax features, and at least half of them need none | **the count confirmed, the half refuted by a little** | ADR-073, the survey's sections 7 and 8. Six things are lacking and one of them is in gax itself (numga's product triangulations in numga's order); it is needed by 11 examples, so 10 of 23 need nothing, not 12 |
| H3 | Upstream's pairing change is the one sign ADR-066 derived, `(−1)ᵏ` for an element made from a gradient by `.adjugate()` of an extrinsic kind of grade `k` in an even dimension, and no port's number moves for another reason of the pairings | **confirmed, with one addition** | ADR-073, the survey's sections 4 and 5, numga run at both revisions. The sign is that one, in even dimensions only. The trace of two inputs changed on the same condition (an intrinsic first input); no port calls it in an even dimension. `dot` of intrinsic values changed too, and gax keeps `metric`. 14 of the ports' 89 calls change sign, in five ports (ADR-075) |
| H4 | On Phase 15's tools: electrostriction's private assembly replaced by `hessian_of_sum` stays within 1.2 times of its own time; multiview's second-order tests run on a default 2 MB test thread through `tape::hvp` and are no slower; odometry with an exact Jacobian from `jacobian_of_terms` converges in no more iterations than with its truncated one | **confirmed in all three** | `docs/performance.md`, "The ports on Phase 15's tools". Electrostriction's Newton step takes 783 to 790 µs on three `hessian_of_sum` calls where its own assembly took 742 to 748 µs (1.06; the derivatives alone 1.11). Multiview's coupled-Newton test takes its Hessian by twelve `tape::hvp` calls, passes on a 128 KiB stack in release and takes 3.4 to 4.4 ms where the nested jets took 4.1 to 4.5 ms on 256 MiB. Odometry converges at the same rate with either Jacobian (one step meets numga's criterion, seven reach rounding); the exact one ends 8.8e-4 and 3.0e-4 of a standard deviation from numga's optimum and costs 1.26 to 1.3 times a step. Beyond the hypothesis: elastica moved to `gradient_of_sum` at 15 times the time of its forces by hand, because those were not the energy's derivative (they differ in the fourth order, not the second as Phase 15 wrote: 1.3e-3 of the largest forque on its cord); the shells keep their forces by hand, 4.4 times faster than two `gradient_of_sum` calls, which are their test now |
| H5 | A rule for the direct solves brings electrostriction's gradient through its solve to a third of the recorded one's time (0.39 ms), and a second-order rule that factors once brings its Hessian within 2 times of the port's by hand (0.6 ms; the tape takes 22 ms) | **the first half refuted: 1.6 times, not 3; the second confirmed: 0.93 of the port's by hand** | ADR-079, `docs/performance.md`, "Derivatives through a direct solve". Old and new interleaved in the port's test binary, the 1-minute load 1.15 to 1.39 at the start. The gradient: 216 to 225 µs by the rule where the recorded elimination takes 348 to 358 µs (1.59 to 1.63), on 14 965 entries where there were 54 252. It cannot reach a third: the energy's value alone is 82 µs, 80 µs of it the sparse LU of the dense 38 × 38 system, which the rule still runs once. The Hessian: 633 to 695 µs by `field::hessian_at_equilibrium` where the port's rule by hand takes 673 to 745 µs (0.92 to 0.95), so the port's is replaced and stays as a test; the tape's own Hessian by the rule takes 10.7 to 10.9 ms where it took 20.5 to 20.8 ms |
| H6 | With the maps applied (`of`) and the sandwiches of maps as calls, a camera's misfit under `adjoint kernels;` is at least 3 times faster than on the plain tape (1.4 times in Phase 15) | **refuted: 1.96 times** | ADR-070, its last bullet; `docs/performance.md`, "Adjoint kernels". Both were built as calls per slot entry, each adjoint proved when it was generated, and old and new timed in turn in one binary, three repeats started at loads 1.42, 1.33 and 1.35: 9.57 µs for the tape's 18.75 µs at 6 inputs (1.955 to 1.963), 75.2 µs for 150.4 µs at 48 (1.998 to 2.002); 1 054 entries for 3 184. The chains keep 5.6 and 13.4 times. The module grew to 1.89 (PGA3D) and 3.04 times (CGA3D), a build of PGA3D's kinds to 3.4 to 3.7 times. By the brief's rule the experiment is deleted: the statement, the generator's module, the tests and the bench, and with them the tape's entry for a kernel's call: the rule of the direct solves (H5) records a call of its own, the tape's only one |
