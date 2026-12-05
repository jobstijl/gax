# Laws of the composition language

gax's values, maps and forms obey a small set of algebraic laws. This page states them, says how
each one is checked, and lists the rewrites they license. Numerical behaviour (floating point,
fusion, drift) is in [numerics.md](numerics.md).

Tags: **[sym]** is an exact proof on symbolic coefficients, **[sym/ideal]** is an exact proof modulo
the ideal of a condition, **[gen]** is an exact proof the generator runs before it emits the
code, **[sample]** is exact arithmetic on sampled exact inputs (a randomized identity test, for
what symbolic proofs cannot reach; over a 61-bit prime field it is a proof up to a probability
below `2⁻⁴⁴⁰`, law L), **[prop]** is an f64 property test, **[doc]** is
documentation only. The
proofs are the test functions of the `law_suite!` macro in
[`crates/gax/tests/law_suite/mod.rs`](../crates/gax/tests/law_suite/mod.rs). Each algebra
instantiates it in a generated `crates/gax/tests/laws_{algebra}.rs`.

## 1. The structure

gax's extensors form a **symmetric colored linear operad**: a symmetric multicategory enriched in
vector spaces.

* **Colors** are the kinds (`Point`, `Line`, `Motor`, …).
* **A morphism** `(A₁, …, Aₙ) → B` is a `B<(A₁, …, Aₙ)>`.
* **Values** are nullary morphisms, `B<()>`. Filling a slot with a value is composition too.
* **Substitution:** `f.of(g)` substitutes `g` into slot 0, and `f.at::<I>().of(g)` into slot *i*.
  The argument's slot list is spliced in place of the slot, in order.
* **Symmetric:** `at::<I>` (move slot *i* to the front) and `swap` generate the permutations of
  the slots.
* **Linear:** each hom-set is a vector space, and composition is multilinear.
* **Unary fragment:** the maps `A<(B,)>` form the category of the kinds' coefficient spaces with
  linear maps (matrices). Each `K<(K,)>` is its endomorphism algebra.
* **Not closed.** Slots take only kinds, and `B<(C,)>` is not a kind. Going from `B<(A, C)>` to
  `A → B<(C,)>` is partial application, not an internal hom.
* **No copying or discarding of slots.** `fill` is the one deliberate exit: it restricts a
  multilinear map to the diagonal, which gives a homogeneous polynomial. Polarization goes the
  other way.

## 2. Method

`gax_gen::sym::Sym` implements `Coef` and `Real`. Its values are handles to hash-consed exact
polynomials over ℚ, with unbounded expansion, so `==` on symbolic values is polynomial identity.
The generated code is generic over the coefficient type, so the same code that runs on `f32` runs
on `Sym`.

* A law that holds for fresh symbolic inputs is **proved** for that algebra, those kinds and that
  slot shape.
* **Why the shapes stand for all shapes.** The code is emitted once, generic over the slot list
  `S`. The suites instantiate one-, two- and three-slot shapes with two different slot kinds, so
  every code path is covered.
* **Laws under a condition** (unit versors, or the conditions that make an element a versor) are
  proved modulo the ideal of the condition. `lhs − rhs` is reduced to normal form against a
  Gröbner basis (`gax_gen::groebner`). The generators come from the library's own products on the
  symbolic input: the parts of `m ~m − 1` for `Unit`, and the non-scalar parts of `m ~m` for "is a
  versor".
* **Only polynomial operations are proved.** `sqrt`, `recip` and the elementary functions make
  atoms, and branching cannot be proved this way. Normalization, solvers, exp and log have f64
  property tests instead.
* **What the suites cover.** `gax-regen` writes each suite from what it emitted for the algebra:
  * every product and unary operation among kinds with at most 8 coefficients;
  * every sandwich that keeps its kind, for versors with at most 8 coefficients;
  * every outermorphism of maps on kinds with at most 5 coefficients;
  * every scalar pairing whose matrix is a constant signed permutation;
  * the Hodge dual, its inverse and the metric on the kinds with at most 8 coefficients;
  * the adjugate and adjoint of maps on every kind that has them (but the `slot` parts, which
    take part in no product: `tests/parts.rs` checks theirs through casts).

  Larger instances make the free polynomials explode (see ADR-025). The suites cover the eight
  standard algebras and PGA4D, declared through `algebra!`.
* **Cost.** A default suite runs in 0.02 s (VGA2D) to 9 s (STA) after compiling. The slowest
  laws are marked `#[ignore]`, and CI runs them.
* **Negative controls.** Each algebra's suite checks that a deliberately false law fails: the
  equivariance of a product without its factor, `(m >> a) * (m >> b) == m >> (a * b)`.

## 3. The laws

### A. Multicategory (`multicategory`)

* [sym] Units: `K::slot().of(f) == f`, `f.of(K::slot()) == f`, and in slot 1,
  `f.at::<1>().of(K::slot()) == f.at::<1>()`.
* [sym] Associativity with multi-slot maps: `f.of(g.of(h)) == f.of(g).of(h)`. This also checks
  the order in which slot lists are spliced.
* [sym] Interchange: substitutions into different slots commute, for maps
  (`f.of(g).at::<1>().of(h)` against `f.at::<1>().of(h).at::<1>().of(g)`, up to the resulting slot
  order) and for values.
* [sym] Symmetry: `swap().swap() == id`. For three slots, with `σ = at::<1>` and `τ = at::<2>`:
  `σ² = 1`, `τ³ = 1`, `στσ = τ²` (the relations of the symmetric group).
* [sym] Permuting and then substituting is substituting into the permuted slot:
  `f.at::<1>().of(y) == f.fill(y)`, when `y`'s kind occurs only in slot 1.
* [sym] `gax::slots::reassoc` is the identity on coefficients. For generic lists it converts
  `Cat<Cat<A, B>, C>` to `Cat<A, Cat<B, C>>` (ADR-003). Its doctest brackets a generic function
  both ways, and `compile_fail/generic_bracketing.rs` shows the error without it.

### B. Linearity (`linearity`)

* [sym] `of` is additive and homogeneous in the argument and in the map, `f.of(0) == 0`, and a form
  is linear in each slot.

### C. Lifting is a homomorphism (`lifting`)

* [sym] For every product the kinds support (`*`, `^`, `&`, `|`, `⌋`, `⌊`, the scalar product, the
  commutator and the anticommutator) and every slot shape:
  * `op(f, g).of(x).of(y) == op(f.of(x), g.of(y))`, with slot order `Cat<S1, S2>`;
  * `op(a, g).of(y) == op(a, g.of(y))`;
  * `op(f, b).of(x) == op(f.of(x), b)`.
* [sym] For every unary operation (reverse, involute, conjugate, dual, undual):
  `op(f).of(x) == op(f.of(x))`.

### D. Versors

The matrix of a versor's action is spelled `v >> X::slot()`; there is no separate `to_matrix`
method (ADR-013).

* [sym] Action (`versor_action`): `(a * b) >> x == a >> (b >> x)` and
  `(a * b) >> X::slot() == (a >> X::slot()).of(b >> X::slot())`. This is exact for plain versors,
  where no norm condition is needed.
* [sym/ideal] `u << (u >> x) == x` for `Unit` versors, modulo `u ~u = 1` (`versor_action`).
* [sym/ideal] **Equivariance** (`equivariance`):
  `(m >> a) op (m >> b) == f · (m >> (a op b))`.
  * This holds only modulo the conditions that make `m` a versor (the non-scalar parts of `m ~m`
    vanish). For a free even element it fails, for example in PGA3D, where
    `m ~m = s + p e0123`.
  * The factor `f` depends on the operation and the algebra. The generator derives it per
    versor, product and pair of kinds, and the suite checks the library against it. The table is
    [law-factors.md](law-factors.md).
  * **Pattern:** every product picks up `‖m‖²`, the regressive product `&` included, under
    even and odd versors alike: `>>` takes its sign from the passenger's orientation (ADR-051),
    which is what makes reflections commute with the join. (With the plain sandwich, `&` picked
    up `−‖m‖²` under odd versors in even dimensions.)
  * For `Unit` versors the factor is its sign alone.
* [sym/ideal] **Conjugation** of maps, `conj_m(f) = (m >> f).of(m << K::slot())` (ADR-026):
  * `conj_m(f).of(m >> x) == ‖m‖⁴ · (m >> f.of(x))`, in `conjugation`. The factor is `‖m‖⁴`,
    not `‖m‖²`, because `~m (m x ~m) m = (~m m) x (~m m)`.
  * `conj_m(f) ∘ conj_m(g) == ‖m‖⁴ · conj_m(f ∘ g)`, in `conjugation_slow`.
  * `conj_{ab}(f) == conj_a(conj_b(f))` exactly [sym], in `conjugation_slow`.
  * For `Unit` versors all factors are 1, modulo `u ~u = 1`.
  * The suites prove these where a small versor keeps the slot kind under a plain sandwich and
    is closed under products (PGA2D, PGA3D, VGA2D, VGA3D, STA, CGA2D); elsewhere the list is empty.

### E. Outermorphism (`outermorphism`)

* [sym] It is a functor: `f.of(g).outermorphism::<B>() == f.outermorphism::<B>().of(g.outermorphism::<B>())`,
  and the identity extends to the identity.
* [sym] On two factors it is the product that defines it: for every extension onto the
  products of two of the base's factors, `f.outermorphism::<B>().of((a ∘ b).cast::<B>()) ==
  (f.of(a) ∘ f.of(b)).cast::<B>()`, with `∘` the wedge for vectors and the join for
  antivectors, bases that hold some of the (anti)vectors included (PGA3D's `Direction` onto
  `Moment`, `OriginPlane` onto `Spin`; ADR-054).
* [sym] Correlations (maps from vectors to antivectors or back, in up to five dimensions;
  ADR-014, amended 2026-11-01): `c.of(g).outermorphism::<B>() ==
  c.outermorphism::<B>().of(g.outermorphism::<B>())` for a map `g` on the input kind, and on
  two factors each side's own product, `c.outermorphism::<B>().of((a ∘ b).cast::<B>()) ==
  (c.of(a) ∘' c.of(b)).cast::<B'>()`, `∘` the input's and `∘'` the output's (a polarity
  `Plane <- Point` takes `p & q` to `c(p) ^ c(q)`; STA's `Trivector <- Vector`, `a ^ b` to
  `c(a) & c(b)`). `tests/correlations.rs` adds three and four factors in f64.
* [sym] The determinant, read from the top grade, is multiplicative.
* [sym/ideal] The determinant of a unit versor's map on vectors (or on antivectors, such as PGA
  points) is `±1`, modulo `u ~u = 1`. The generator computes the sign for each versor kind:
  `+1` for even versors, and for odd ones whatever the oriented `x ↦ b >> x` of a unit basis
  blade `b` gives on that kind (ADR-051).

### F. Trace (`trace`)

* [sym] Cyclic: `f.of(g).trace() == g.of(f).trace()` for `f: A<(B,)>` and `g: B<(A,)>`.
* [sym] `K::slot().trace() == K::N`; the trace is linear.
* [sym] `trace_at::<I>` agrees with binding the other slots and taking the trace:
  `m.trace_at::<1>().of(y) == m.of(y).trace()`.
* [sym] The traces of two inputs are a map's trace (`paired_traces`, ADR-014 amended
  2026-11-01 and again with ADR-053 in Phase 16): through `∨`, for every kind `K` with a
  complement `C` and `f: K <- K`, the form that reads `f` against `C` with the extrinsic factor
  first traces to `f.trace()`: `(f & C::slot()).trace_inputs()` for an extrinsic `K`,
  `(C::slot() & f).trace_inputs()` for an intrinsic one. Through the metric,
  `K::slot().metric(f).contract() == f.trace()` for every kind with a reciprocal frame.
* [sym] Through `∨` the two slots trace alike in either order:
  `m.swap().trace_inputs() == m.trace_inputs()` for every form `m` on `(C, K)`.

### G. Transposes through a pairing (`adjugates`, `adjoints`, `adjoint_laws`)

The adjugate `t.adjugate()` (through `&`, between complement kinds) and the adjoint
`t.adjoint()` (through the scalar product) of ADR-053, for every kind with a declared
complement (maps into itself and into its complement) and every kind with a reciprocal frame
(maps into itself), with at most 8 coefficients:

* [sym] the defining identities, through the generated products, not the tables:
  `⟨t.adjugate().of(c), a⟩ == ⟨c, t.of(a)⟩` and
  `t.adjoint().of(b).scalar_product(a) == b.scalar_product(t.of(a))`. The pairing `⟨x, y⟩` of
  a kind with its complement is the scalar part of `&` with **the extrinsic factor first**:
  `(x & y)₀` when `x` is the extrinsic one of the two, `(y & x)₀` when `y` is (numga's rule
  since its `4e5f35cc`; before Phase 16 the complement stood on the left whatever the
  orientations);
* [sym] both reverse composition, `(t ∘ s)ᵃ == sᵃ ∘ tᵃ`, and fix the identity;
* [sym] both are involutions: `t.adjugate().adjugate() == t` in every dimension (with the
  complement always on the left it was `t` times `(−1)^(k(n−k))` for the grade `k` of each
  output and input blade, the grade involution on both sides in an even dimension);
* [sym] a form pulls back to its values on the images: for a correlation `m` on `B` and
  `p = t.adjugate() ∘ m ∘ t`, `⟨p(a), a⟩ == ⟨m(t a), t a⟩`, so a positive form pulls back to a
  positive one (a conductivity through a gradient to a positive conductance);
* [sym] the adjugate of a correlation `n: C(A) <- A` is its form with the arguments exchanged,
  `⟨n.adjugate()(x), y⟩ == ⟨n(y), x⟩`: a correlation symmetric in the pairing is its own
  adjugate, as `n + n.adjugate()` is, whose form is symmetric;
* [prop] the pairing's `solve` agrees in f64: the pairing of `C(A)` with `A` solved against
  that of `C(B)` with `t`, each read extrinsic first, and `A·A` against `B·t`.

`adjoint_laws` keeps the closed form `P tᵀ Pᵀ` of a pairing solve for every scalar pairing
whose matrix `P` is a constant signed permutation (the vee, dot, wedge and scalar pairings the
generator finds), and proves:

* [sym] the defining identity, `pair(adj(t).of(l), x) == pair(l, t.of(x))`;
* [sym] it reverses composition, `adj(t ∘ s) == adj(s) ∘ adj(t)`;
* [sym] `adj(id) == id`;
* [sym] with the flipped pairing, applying it twice gives back `t`;
* [prop] `Pairing::solve` agrees with the closed form in f64.

`tests/adjugate.rs` adds [prop] the classical adjugate of outermorphisms,
`adj(t_k) ∘ t_(n−k) = det t · id` in PGA3D and VGA3D, numga's statements (a `Point <- Line`'s
adjugate twice is itself, a sphere's polarity and a sum of dyads are their own adjugates, a
positive form on PGA3D's planes and VGA2D's Euclidean metric pull back through a gradient to
positive forms, a rotation's adjoint is its inverse) and the transposes of field maps.

**Which pairing.** In PGA the metric is degenerate (`e0 · e0 = 0`), so the inner product `|` is
singular, and so is the scalar product on any kind holding `e0`: no adjoint there. The join `&`
pairs planes with points non-degenerately, and the adjugate is the transpose there.

### H. `fill` is the diagonal (`fill`)

* [sym] Homogeneous of degree *k*, where *k* is the number of slots of `x`'s kind.
* [sym] It equals binding the same `x` into each of those slots.
* [sym] Polarization for *k* = 2: `Q(x + y) − Q(x) − Q(y) == B(x, y) + B(y, x)`, with
  `Q = B.fill(·)`.
* [sym] A form and its symmetrization `(B + B.swap()) / 2` fill to the same thing.

### I. The implementation refines the semantics

* **Already in the generator.** The generator re-expands every fused program and checks it against
  the traced polynomials modulo the type conditions (ADR-011, `gax-gen/tests/symbolic.rs`).
* [sym] **The generated kernels on `Sym`** (`tiers`):
  * the sandwich value path equals the tier-1 products `(v * x) * ~v`, projected to the output
    kind, with the orientation's sign for an odd versor (ADR-051: a blade of grade `k` times
    `(−1)ᵏ` for an extrinsic `x`, `−(−1)ᵏ` for an intrinsic one);
  * the map path `(v >> X::slot()).of(x)` equals it;
  * the prepared action equals it, and its dense form equals `v >> X::slot()`.

  For plain versors these are exact; for `Unit` versors they hold modulo `u ~u = 1`.
* **Batch lanes** run the same generic code, but not on `Sym`, and they are not bit-identical to
  scalar code: lanes use FMA where the level has it. `tests/batch.rs` compares them with scalar
  kernels within a tolerance. Only the elementary functions of `batch::math` are bit-identical
  between lanes and scalar code. With the `deterministic` feature, lanes and scalar code are
  bit-identical everywhere (`tests/determinism.rs`, ADR-027).
* [prop] In f32, tier 1 and the fused tier 2 differ by at most the sum of their computed forward
  error bounds ([`gax-gen/tests/error_bounds.rs`](../crates/gax-gen/tests/error_bounds.rs);
  [numerics.md](numerics.md)).
* **A geometric product in matrices** (`matrix products;`, ADR-062) is the table's product. The
  generator proves the representation an isomorphism every time it builds one, and checks the
  way back onto a kind against it on every represented blade (ADR-061,
  `gax-gen/tests/representation.rs`). On seven algebras that cover the classification, each
  declared with and without the statement (`tests/matrix_products.rs`), the two paths are
  equal exactly on small integers in `f64` and `f32` and at random points of `ℤ/p`; as maps,
  entry by entry of their open slots; within the rounding bound of
  [numerics.md](numerics.md) on random values; bit for bit in every lane and with `Strict`
  coefficients; and traced on `Sym`.
* **A product by a scheme of fewer multiplications** (`schemes;`, ADR-065) is the table's
  product. The generator expands the scheme's program into polynomials and takes it only if
  they are the table's (`gax_gen::schemes`, whose tests cover the complex and the double
  numbers, the quaternions and the dual quaternions in several orders and orientations). On
  six kinds, each declared without the statement, with it and with `schemes always;`
  (`tests/schemes.rs`), the two paths are equal exactly on small integers in `f64` and `f32`
  and at random points of `ℤ/p`; as maps, entry by entry of their open slots; within the
  bounds of their programs on random values in `f32`; bit for bit in every lane and with
  `Strict` coefficients; and traced on `Sym`. Under `schemes;` a product in `f32` or `f64`
  has the table's bits, and a jet of jets has the scheme's.

### J. Non-laws [doc]

* No copying or discarding of slots, except through `fill`.
* No `+` between different slot lists (`compile_fail/add_different_slots.rs`,
  `compile_fail/add_map_to_value.rs`).
* `Cat` is associative only through `reassoc` (`compile_fail/generic_bracketing.rs`).

### K. Division, and maps between algebras

* [sym/ideal] **Division undoes the product** (`division`): `(a / v) v == a` for every invertible
  versor kind `v` and every kind `a` whose quotient comes back to a kind that holds it. It is
  checked on symbolic values modulo the relations of the reciprocals in the inverse (`r N = 1`),
  so it holds wherever `v` is invertible. Dividing by a `Unit` versor multiplies by its reverse
  (`tests/between.rs` checks it against the inverse).
* [gen] **Homomorphisms between algebras keep products.** For each of the fifteen declared
  homomorphisms (ADR-032), the generator proves `φ(a b) == φ(a) φ(b)` exactly, on symbolic
  values of every pair of source kinds, before it emits the `From` impls, and proves
  `φ(~a) == ~φ(a)` for the kinds it lets `Unit::widen` convert. `tests/homs.rs` checks the
  emitted code on random values.
* [gen] **Inclusions by generator names keep joins and meets by orientation** (ADR-057). For
  each of the 25 inclusions between the standard algebras (`ι`: an extrinsic value keeps its
  blades, an intrinsic one its complement), the generator proves exactly, on symbolic values of
  every pair of source kinds, before it emits the `FromSubalgebra` impls:
  * `ι(a ∘ b) == ι(a) ∘ ι(b)` for extrinsic `a`, `b` and every product but the join (`*`, `^`,
    `⌋`, `⌊`, `|`, the scalar product, the commutator, the anticommutator): the meet;
  * the same for extrinsic `a` and intrinsic `b` with `*`, `^`, `&` and `⌋`: the pairing
    `plane & point`;
  * `ι(a & b) == ι(a) & ι(b)` for intrinsic `a`, `b`: the join;
  * `ι(v >> x) == ι(v) >> ι(x)` for every versor kind `v` and every kind `x` of either
    orientation, with ADR-051's `>>` (the twisted sandwich for odd versors);
  * `ι(x.dual()) == ι(x).dual()` for extrinsic `x` and `ι(y.undual()) == ι(y).undual()` for
    intrinsic `y`.

  What is left out fails in some pair: the join of two extrinsic values, an intrinsic value's
  products with anything on its right but the join (`point & plane` changes sign from the plane
  to space, where `plane & point` does not), the meet of intrinsic values. Where the dimensions
  differ by an even number (`vga2d` in `sta`, `cga2d`, `csta`) more holds; the laws are the ones
  every inclusion keeps. `tests/inclusions.rs` checks the emitted code on random values (the
  duals on every kind, the products on the single-grade kinds and versors), `tests/subalgebra.rs`
  the meanings (a point of the plane is the point of space at `z = 0`).

### L. Versors with more than 8 coefficients (`sampled_versors`, `sampled_versors_mod_p`)

The free symbolic laws of a 16-coefficient versor (CGA3D's `Even` and `Odd`, STAP's `Motor`, a
5D PGA's `Motor`) are out of reach: the Gröbner bases of their conditions explode. Every
versor is a product of vectors, though, so these laws are proved on products of reflections,
by randomized identity testing:

* **Sampling.** A unit vector is a basis vector `u₀` of square +1 reflected in a vector `w`,
  `u₀ − 2 (u₀·w)/(w·w) w`: unit exactly, in any metric, degenerate and null bases included. The
  product of four (three for an odd versor), formed in the full multivector, is a unit versor,
  and is checked to lie in the versor's kind.
* **Over ℚ** (`sampled_versors`): `w` with small integer coordinates and the passenger
  symbolic, so each law is an identity in the passenger, at three versors (checked to be
  generic: at least half their coefficients nonzero).
* **Over ℤ/p** (`sampled_versors_mod_p`, `p = 2⁶¹ − 1`, the coefficient type `gax::fp::Fp`):
  `w` and the passenger uniform in `ℤ/p`, eight samples per law. The generated code is generic
  over the coefficient ring, so it runs unchanged there, exactly.
* [sample] **The laws:**
  * the plain and `Unit` sandwich kernels equal the projection of `(v x) ~v`, with the
    orientation's sign for an odd versor, the map path equals
    them, and `u << (u >> x) == x`;
  * `Unit` versors compose: `(a b) >> x == a >> (b >> x)`;
  * the single-grade products are equivariant, up to the sign that a unit versor's factor can be.

**Why the samples prove the laws.** Written in the reflections' parameters `w` and the
passenger's coefficients `x`, each law is `N(w, x) = 0` for a polynomial `N` with integer
coefficients (the denominators `w·w` are nonzero at the samples). A versor of four reflections
has coefficients of degree 8 in `w`, a sandwich is quadratic in the versor, and the laws above
have degree below 70 in all. If `N ≢ 0` over ℚ, and `p` does not divide all its coefficients,
then over `ℤ/p` a uniform sample is a root with probability at most `deg N / p < 2⁻⁵⁵` (the
Schwartz–Zippel lemma); eight independent samples all miss with probability below `2⁻⁴⁴⁰`. So a
passing run proves `N ≡ 0` (up to that probability, and to `p` dividing every coefficient of a
nonzero `N`). An identity in the reflections holds for every product of reflections, and, being
polynomial, on their Zariski closure: over ℂ, reflections of `u₀` reach every vector of square 1,
and their products every versor of the kind (Cartan–Dieudonné). The ℚ check adds exactness in
the passenger with no probability at all, at few points.

The same test runs on the 7D, 8D and 9D algebras of `gax-highdim-tests` (`exact_mod_p`), whose
even versors (64 to 256 coefficients) have plain sandwich kernels (ADR-034).

**Above 9D** (`gax-highdim-tests`, `common::lie`; ADR-060) the algebras declare vectors,
bivectors and their complements only, so the versors are the unit vectors, sampled as above,
and every law is checked over `ℤ/p` on eight uniform samples (degree at most 8), in R(10,0),
Cl(9,1) on a null basis, Cl(10,1), Cl(11,3) and R(16,0):

* [sample] `u >> x == x − 2 (u·x) u` on vectors (an extrinsic vector's reflection, ADR-051),
  `u >> (u >> x) == x`, `u << (u >> x) == x`, `(u >> x)·(u >> y) == x·y`,
  `u >> (x ∧ y) == (u >> x) ∧ (u >> y)`, and the prepared action equals the kernel;
* [sample] the bracket `a × b` of bivectors is a bivector, antisymmetric, and satisfies the
  Jacobi identity; it is equivariant, `u >> (a × b) == (u >> a) × (u >> b)`;
* [sample] bivectors act on vectors by `a × v = a ⌊ v = −v ⌋ a`, a representation
  (`(a × b) × v == a × (b × v) − b × (a × v)`) by infinitesimal isometries
  (`(a × v)·w + v·(a × w) == 0`);
* [sample] `u ∧ v == −v ∧ u == u × v`, `w ⌋ (u ∧ v) == (w·u) v − (w·v) u`, and Lagrange's
  identity `(u ∧ v)·(u ∧ v) == (u·v)² − u² v²`;
* [sample] the complement and back, the Hodge dual and back, `u ∧ ⋆v == (u·v) I` and
  `a ∧ ⋆b == ⟨a ~b⟩₀ I`, and law S on bivectors;
* [sample] R(10,0)'s bracket against the route through Cl(0,9), its even subalgebra
  (`e_x e_y ↦ −f_x f_y`, `e_x e_a ↦ f_x`; `the_even_subalgebra_route_is_the_same_lie_algebra`).

The generator's blade products are checked against the eager table they replaced, on every
pair of blades of every algebra declared in the repository up to 9D, and against the plain
recursion on the products used above it (`gax-gen/tests/on_demand.rs`, ADR-059).

### M. Kind tables (`casts`, `sub_kinds`, `grades`)

For every pair of kinds sharing a blade, every pair where one kind's blades all lie in the
other's, and every grade of every kind (ADR-036), on symbolic coefficients:

* [cast] `x.cast::<B>()` is the projection of `x` onto `B`'s blades by blade name and orientation,
  computed in the test from the blade names alone, not from the generated tables; on a map,
  `m.cast::<B>().of(p) == m.of(p).cast::<B>()`.
* [sub] For `A ⊆ B`: `x.cast::<B>().cast::<A>() == x`, `x.cast::<B>() == B::from(x)` (the
  independently generated embedding), `f.of(x) == f.of(x.cast::<B>())` for a form `f` on `B`, and
  `f.of(A::slot()).of(x) == f.of(x)` (narrowing a slot composes).
* [grade] `x.grade::<G>()`, cast back to `x`'s kind, is `x` with every blade of another grade
  zeroed.

### N. The general inverse (`general_inverses`)

For every kind whose `inverse` is the general one (ADR-037), in `f64` on fifty random values:
`x x⁻¹ = x⁻¹ x = 1` within `10⁻⁹` times the condition `‖x‖ ‖x⁻¹‖`. This one is numerical, not
exact (the method divides by the recursion's scalars), but its failure modes are not subtle: a
characteristic polynomial of the wrong degree, or a null direction handled wrongly, leaves
`x x⁻¹ − 1` of order one. The 7D to 9D algebras of `gax-highdim-tests` check the same on their
even kinds (`general_inverse`).

The inverse by LU in the matrix representation (`matrix inverse;`, ADR-061), which is the
general inverse of CGA3D and CSTA, answers to the same law there, and on eleven algebras that
cover the classification (one or two blocks of real, complex and quaternion matrices,
orthonormal and null bases, whole algebras and even parts), each declared with and without
the statement (`tests/matrix_inverse.rs`): `x x⁻¹ = x⁻¹ x = 1` in
`f64` and `f32` and at scales `10^±150`; the same inverse as Shirokov's within `10⁻⁹` times the
condition; `try_inverse` is `None` on zero divisors (`y (1 + b)` with `b² = 1`), on zero and
on values that are not finite, and as soon as one SIMD lane has no inverse; each lane has the
bits of its scalar inverse, and `Strict` coefficients give them on every SIMD level. That the
representation is one is not a sampled law but a proof the generator runs every time it
builds one (ADR-061, `gax-gen/tests/representation.rs`).

### O. The multivector derivative (`tests/calculus.rs`)

For VGA2D, VGA3D, STA and CGA3D, on cubic fields with random integer coefficients at random points
of the prime field (law L), exactly (ADR-047):

* [sample] `∇x = n`: the divergence of the identity field is the dimension, its curl zero.
* [sample] `∇(x ∗ x) = 2x`, and `∂_X (X ∗ A) = A` for vector and bivector `X`.
* [sample] `∇∧(∇∧f) = 0` for a scalar field and `∇·(∇·B) = 0` for a bivector field.
* [sample] For a vector field, the grade-0 and grade-2 parts of `∇F` are `∇·F` and `∇∧F`.
* [sample] `∇²f = ∇·(∇f)` (one evaluation on jets of jets against two nested ones).
* [sample] Covariance under the rational unit rotor `(3 + 4 e12)/5` in VGA3D: the derivative of
  `y ↦ R F(~R y R) ~R` at `R x ~R` is `R (∇F)(x) ~R`.
* [sample] STA: a plane wave `(k ∧ a) φ(k · x)`, `k` null and `a ⟂ k`, satisfies `∇F = 0`.
* [sample] An `algebra!` declaration with an off-diagonal metric: `e^i ∗ e_k = δ_ik` for every
  blade of its kinds.
* [prop] VGA3D: the point charge's field `x / |x|³` is free of divergence and curl away from the
  charge, within `10⁻¹²`.
* [gen] gax-gen's own tests: in PGA3D only `Scalar` and `Rotor` have a frame, and in CGA3D the
  reciprocal of `eo` is `−e∞`. A kind without a frame gives the compile error of
  `tests/compile_fail/nabla_degenerate.rs`.

### P. Integration over simplices (`gax-core` `simplex::tests`, `tests/simplices.rs`)

Exactly, on the prime field (law L), unless marked (ADR-048):

* [sample] Every Grundmann–Möller rule to degree 15, and the vertices-and-centroid rule, is exact
  on every barycentric monomial of its degree: the mean of `λ^α` over a `k`-simplex is
  `k! α! / (|α| + k)!`. Checked for every monomial, on simplices of dimension 1 to 4 (1 and 2
  above degree 9); the weights sum to one. One degree higher, every rule fails on some monomial,
  so the degrees claimed are the true ones.
* [sample] The fundamental theorem of geometric calculus on one simplex,
  `∫_σ (∇ ⌋ dX) F = Σᵢ (−1)ⁱ ∫_{∂ᵢσ} dS F` (the derivative contracting the measure from the left,
  the faces oriented by the boundary map), for cubic fields of scalars, vectors and bivectors,
  on edges, triangles and tetrahedra in VGA2D and VGA3D and up to 4-simplices in STA.
* [sample] PGA3D: the measure of a simplex moved by a motor of rational coefficients is the moved
  measure (lines and planes; the volume unchanged), and the mean position moves with it.
* [prop] The same Euclidean simplex in VGA, PGA and CGA (2D and 3D): the norms of the measures of
  its edges and triangles agree, and so do the signed volumes of the full-dimensional simplices,
  within `10⁻¹²`.
* [prop] In `f64`, every rule stays within the rounding bounds of numerics.md.

### Q. Simplicial complexes (`tests/meshes.rs`, the fuzz target `mesh_complex`)

On complexes of edges, triangles, tetrahedra and 4-simplices (ADR-049):

* [sample] `d(k+1) ∘ d(k) = 0`, and each face listed for a simplex holds its other vertices, on
  200 random lists of simplices per dimension and on every fuzzed input. Errors are reported for
  the right reason (the index out of range, the vertex repeated, the two simplices equal as sets).
* [sample] Euler–Poincaré: `Σ (−1)ᵏ bₖ = χ`, from the exact ranks over `ℤ/p` against the counts of
  simplices.
* [doc] The Betti numbers of known spaces: a disk (1, 0, 0), a cylinder and a Möbius strip
  (1, 1, 0), a torus (1, 2, 1), a Klein bottle (1, 1, 0), the octahedron (1, 0, 1), a cube of six
  tetrahedra (1, 0, 0, 0), the boundary of a 4-simplex (1, 0, 0, 1), two disjoint triangles
  (2, 0, 0). The Möbius strip and the Klein bottle are not oriented; one face of the octahedron
  turned over breaks its orientation and not its topology.
* [sample] The batches and the boundary (ADR-058), on the same random lists and fuzzed inputs:
  `facets(n)` summed is `d(n − 1)`; `exterior(k)` and `interior(k)` split the `k`-simplices;
  `coherent()` is oriented, keeps every simplex's vertices and number, leaves an oriented
  complex as it is, and is `None` only for a complex that is not oriented; `cycles()` gives `b₁` closed loops (`circulation · d(0) = 0`), independent modulo
  the triangles' boundaries (the rank of `[d(1); circulation]` over `ℤ/p` is `rank d(1) + b₁`).
* [doc] numga's local order and signs (`corners`, `incidence`, `oriented`, `facets`) on a
  tetrahedron given in an odd order; `b₁` loops on a torus (2), a cylinder, a Möbius strip, a
  Klein bottle (1 each), a disk (0), a solid torus of tetrahedra (1) and a theta graph (2); a
  Möbius strip has no coherent winding; two octahedra, one inside out, some faces turned, wind
  outward piece by piece (`Mesh::outward`), and a surface with a boundary has no outside.
* [doc] numga's constructors and operators against the oracle (`chains`, `loops`, `product`,
  `grid`, `torus`, `rings`, `cone`, `border`, `subset`, `off`, `components`, `sides`;
  `fixtures/numga_topology.txt`, written by `docs/research/experiments/numga_topology.py` from
  numga `6e6dbaa4`). On 40 topologies (paths with empty and one-vertex runs, strips both ways,
  grids and tori of two to four axes, products of unsorted and incoherently wound simplices and
  with a path of two pieces, disks of rings, cones and a cone of a cone, borders of oriented and
  unoriented and closed complexes, subsets of top simplices and of simplices below the top): the
  simplices of every dimension entry by entry, the facets of each with their signs, the vertices
  off each sub-simplex, the number of pieces, the Euler characteristic, the orientation and, on
  the oriented pseudomanifolds, the interior facets with the corners across them (`sides`,
  numga's `facet_opposites`). So the
  lower simplices `Topology::new` derives are numbered as numga's. `complements(n, m)` is numga's
  table for every `m < n ≤ 4`.
* [sample] The same operators on the random lists and fuzzed inputs: all the top simplices chosen
  in order are the complex (`subset`); the pieces are numbered in the order met and are no fewer
  than the pieces joined by edges; the corners on and off each sub-simplex of a top simplex are
  its corners; each of `sides()` has its facet in both simplices, with the sign `+1` in the first
  and `−1` in the second and the vertex across at that corner, and in an oriented complex they
  are the facets of `interior(N − 2)` (less, in a path, the vertices in no edge). The cone and the products with an open path of two pieces and with a loop have
  `d ∘ d = 0` and the counts of simplices, stay oriented and pseudomanifolds where the complex is,
  and have the Euler characteristics of a point and of the product of the two (without the
  vertices in no simplex). The border lists the facets of `boundary()` once each, run as the sign
  of each in `d`, and has no boundary where the complex is a pseudomanifold.
* [doc] Stock spaces (numga's `tests/test_topology.py`): a fan and a cylinder; grids are balls
  (1, 0, …) and tori are closed with Betti numbers (1, 2, 1) and (1, 3, 3, 1), oriented in two
  to four dimensions; a disk of rings whose border is one loop; the border of a border is empty
  (a solid grid's skin is a sphere, the cone over an octahedron gives the octahedron back wound
  as it was, a Möbius strip's is one loop); a loop of two vertices and a selection that repeats a
  simplex are refused with the reason. numga's `is_manifold` also looks at the stars of vertices:
  gax has `is_pseudomanifold` (facets only), and that is what these laws hold.
* [doc] numga's mesh: the examples' `Mesh` on `gax::mesh` gives the same edges, face orientations
  and couplings of `d0`, `d1` and the means as before, bit for bit
  (`examples/numga/src/mesh.rs`, `gax_mesh_keeps_every_number`).

### R. Discrete exterior calculus (`tests/dec.rs`)

On jittered grids of triangles and tetrahedra, some not well-centred (ADR-050):

* [prop] Hirani's PyDEC (`tests/fixtures/pydec.txt`, `docs/research/experiments/pydec_fixtures.py`):
  every primal volume, signed circumcentric dual volume and diagonal Hodge star, of every
  dimension, within `10⁻¹²` (PyDEC signs top volumes by orientation; gax's metric is
  orientation-free, so those are compared in absolute value).
* [prop] VGA3D, PGA3D and CGA3D give the same volumes and dual volumes for the same mesh.
* [prop] The Galerkin stiffness `d₀ᵀ M₁ d₀` is the stiffness of linear finite elements
  `Σ V ∇λₐ · ∇λ_b`, the gradients computed independently as reciprocal frames of the edges
  (`(e₂ ∧ e₃)(e₁ ∧ e₂ ∧ e₃)⁻¹`), in 2D and 3D. On triangles `d₀ᵀ ⋆₁ d₀` is the same (the
  cotangent formula); on tetrahedra only for a regular one, which is checked. The top mass is
  `1/V`.
* [sample] Stokes for the de Rham map, `R(∇∧F) = d R(F)`, exactly on `ℤ/p`, for cubic fields: the
  gradient theorem (scalars), Green's and Stokes's (vectors), Gauss's (bivectors in 3D).
* [prop] The Whitney map inverts the de Rham map on edges, `R ∘ W = id`, and `W₁ d₀ = ∇ W₀`.
* [prop] Whitney forms of every degree (`tests/whitney.rs`, on PyDEC's meshes, 2D and 3D):
  `R ∘ W = id` on every face of every top simplex; `d W = W d` (`whitney_d` against `whitney`
  of the coboundary); Stokes face by face, `∫_τ d W c = Σ (−1)ⁱ ∫_{∂ᵢτ} W c`, through the forms
  alone; the integrals of `⟨W_σ, W_ρ⟩` by `form_inner` are PyDEC's `whitney_innerproduct`
  (`tests/fixtures/pydec_whitney.txt`, `docs/research/experiments/pydec_whitney_fixtures.py`)
  and gax's `mass(k)`, within `10⁻¹²`; the 1-forms are `whitney_1`'s fields on the edges; a
  cochain of vectors gives the form of each component.
* [prop] `δ` is the adjoint of `d` in the stars' inner products, `⟨d a, b⟩_⋆ = ⟨a, δ b⟩_⋆`, on a
  sphere (so the Hodge decomposition is orthogonal); `D² = Δ` degree by degree.
* [prop] The harmonic cochains, the null space of `Δ_k` found by `eigh` on `(⋆Δ, ⋆)`, have the
  Betti numbers' dimensions on a sphere (1, 0, 1) and a torus (1, 2, 1), both well-centred.
* [prop] On subdivided icosahedra the first 16 eigenvalues of the Laplacian on vertices converge to
  the unit sphere's `ℓ(ℓ+1)` at second order, the error falling more than threefold per
  subdivision, for both stars (16th eigenvalue off by 2.7, 0.87, 0.23 with the diagonal star and
  4.2, 1.0, 0.25 with the Galerkin one, at 1, 2 and 3 subdivisions).
* [prop] Regge calculus (ADR-058): the geometry of the squared edge lengths alone
  (`from_squared_lengths`) is PyDEC's from the positions, every volume, dual volume and star,
  within `10⁻¹²`, and its Galerkin stars are those of the positions; lengths that break a
  triangle inequality are refused.
* [prop] Angles: on random triangles the corner angles' cosines are the law of cosines' and the
  three add up to `π`; on random tetrahedra the dihedral angles at the six edges are those between
  the faces' steps across the edge, within `10⁻¹¹`.
* [prop] Discrete Gauss–Bonnet: the angle defects add up to `4π` on a subdivided icosahedron (all
  positive), to `0` on a torus, and to `2π` on PyDEC's 2D grids with the boundary's half turns, the
  interior vertices flat; inside PyDEC's jittered 3D grids every interior edge's defect is zero
  (flat space); five equilateral triangles around a vertex leave a sixth of a turn.
* [prop] The mass with a material (`mass_with`): with the model's inner product it is `mass(k)`;
  with `(PᵀP)⁻¹` it is the mass of the mesh stretched by `P` over `|det P|`, in every degree on
  PyDEC's 3D grids.
* [prop] Forms as multivectors: a Whitney 1-form read through the gradients is `whitney_1`'s
  vector, the derivative of a 1-form the bivector `Σ 2 c ∇λₐ ∧ ∇λ_b`, a unit 3-form on a
  tetrahedron one over its volume; the gradients are the reciprocal frame of the edges.
* [prop] Points as antivectors (the plane's intrinsic vectors, space's intrinsic bivectors) give
  VGA's volumes and dual volumes on PyDEC's meshes, and their measures VGA's coefficients and
  signs (an edge, a triangle's patch, a tetrahedron's volume); a closed surface of them winds
  outward.
* [prop] The numga ports' hand-built metric: their edge ratios are `⋆₁`, their vertex areas the
  row sums of `M₀`, their reconstruction `W₁` at the centroids, within `10⁻¹²`
  (`examples/numga/src/mesh.rs`, `gax_dec_gives_the_metric`).

### S. The Hodge dual and the regressive product (`hodge_metric`, `hodge_inverses`, `complements`)

Generated per algebra from the kinds that have a Hodge dual (ADR-009, amended 2026-11-01):

* [sym] On blades of one grade, `a & b.hodge() == a.metric(b)`, the metric `⟨a ~b⟩₀` (numga's
  `dot`), on values and on maps' outputs: in every algebra, the degenerate ones and CGA's null
  basis included (where the dual vanishes on a null blade, so does the metric).
* [sym] In the non-degenerate algebras, `x.hodge().hodge_inverse() == x` and
  `x.hodge_inverse().hodge() == x`, values and maps.
* [sym] On blades of complementary grades, `a ^ b == (a & b) I`, with `I` the product of the
  basis vectors (metric free), in the algebras with a pseudoscalar kind.

### T. Reverse mode is forward mode (`tape_derivatives`, `tests/tape.rs`, `tests/solve_rules.rs`)

The tape of ADR-068 (`gax::tape`) and the jets of ADR-043 compute the same derivative. For a
polynomial kernel that is an identity of polynomials, and it is checked exactly; for the
functions of `Real` it holds up to the rounding of two different orders of summation
(numerics.md, "Reverse mode").

* [sample] Generated per algebra, over `ℤ/p` (`p = 2⁶¹ − 1`, law L's sampling: uniform
  arguments): for every binary product, every unary operation (the duals, the reverse, the
  involutions and the rest of the list), every plain sandwich, every `Unit` sandwich and
  every cast of the algebra, and with respect to each argument in turn, the outputs are
  summed with uniform weights to one number, and the tape's gradient of that number, applied
  to a uniform step, equals the derivative along the step that a jet `Dual<Fp, 1>` carries;
  the values are equal as well. Two different gradients agree on a uniform step with
  probability `1/p`.
* [sample] `tape::gradient`, `jacobian` (by rows), `pullback`, `gradient_array`, the
  field's `field::gradient` and the second derivatives `tape::hvp` and `field::hvp` equal
  `jet::gradient`, `jet::jacobian`, `field::gradient_forward` and `field::hessian_forward`
  applied to the step, exactly over `ℤ/p`, on a polynomial of a twist and on a field of
  planes (`exact_over_the_prime_field`, `fields_exactly`).
* [sample] `field::hessian`, a forward-over-reverse sweep per coefficient of the field, is
  `field::hessian_forward`, cell for cell, exactly over `ℤ/p` (`fields_exactly`); in `f64`
  it has the same cells within rounding and is symmetric to the last bit
  (`the_hessian_by_columns_in_floats`).
* [prop] A recorded number is not the constant of its value: through a sparse direct solve
  whose cells are zero at the point and not nearby, which a factorization skips where they
  compare equal to zero, the tape's gradient and Hessian are the forward ones
  (`through_a_solver_that_skips_zeros`; with equality by value alone the gradient is wrong
  and the test fails). `Var`'s equality is the jets': equal values and equal derivatives,
  which the tape can only know of one entry or of two constants. The solve is there one call
  with its rule (next), whose pass over the map's cells reaches the ones that are zero at
  the point; the test runs it recorded operation by operation as well.
* [sample] A direct solve on the tape is one call with its implicit rule (ADR-079), and the
  rule is the derivative of the elimination recorded operation by operation, exactly over
  `ℤ/p`, at first order and at second (the gradient, and the Hessian on a uniform step):
  through the sparse factorization, three solves by one factorization with recorded
  entries, a recorded right-hand side and a constant one, an entry that is zero at the
  point (six places in turn), an entry given in two parts and a constant entry; through the
  dense one, two solves by one factorization with rows exchanged (gax-core's unit tests
  `the_rule_is_the_recorded_elimination_exactly` and
  `the_rule_of_a_dense_solve_is_the_recorded_elimination_exactly`, and
  `rules_under_second_derivatives_and_exactly` for the call itself). `Fp` has no order and
  the solvers pivot by size, so the tests run on a type of their own that orders `ℤ/p` by
  its representatives: any nonzero pivot is exact there.
* [prop] In `f64` (`tests/solve_rules.rs`), through `SparseMap::solve_direct`, three solves
  by a kept factorization, a block system's solve and a map's `solve` and `try_solve`: the
  value has the jets' bits with the rule and without it, and the gradient is within
  `64 n ε κ` of the largest derivative from the jets' and from the recorded elimination's
  (`n` unknowns, `κ = ‖A‖∞ ‖A⁻¹‖∞`; numerics.md, "Reverse mode"), on maps of conditions up
  to `3·10⁷`. `field::hessian` and `field::hvp` through the solve are the jets of jets' and
  the recorded elimination's within rounding.
* [prop] A singular map is reported on the tape as it is in floats, with the rule and
  without it: a sparse one is `Singular` from `factor`, `None` from `try_solve_direct`
  (the derivative is then that of the branch the function takes) and a panic from
  `solve_direct`; a dense one is `None` from `try_solve`, and from `solve` the non-finite
  value it is in floats, with derivatives along the map's entries that are not finite
  either: never a finite number that is not the derivative.
* [prop] `field::hessian_at_equilibrium`, the Hessian of an energy whose inner unknowns a
  solve has settled, from that solve's factorization (`∂²F/∂x² − Jᵀ R⁻¹ J`), is
  `field::hessian_forward` and `field::hessian` of the energy through the solve within
  rounding, cell for cell, and symmetric to the last bit; the gradient with the unknowns
  held is the gradient through the solve (`the_hessian_at_an_equilibrium`).
* [prop] The call itself, apart from the solves: a function recorded as one call of a rule
  with its own pullback (ADR-079) gives the gradient that its operations recorded one by one
  give, in `f64` the same numbers on scalings that share a kept block, under second
  derivatives (on dual numbers, and on the step over `ℤ/p`), and exactly on the tape of
  `ℤ/p`; a call of constants records nothing, a call that does not fit fills the tape, and
  a block kept by an earlier call panics (`gax-core`'s
  `a_rule_is_one_entry_and_the_same_gradient`, `rules_under_second_derivatives_and_exactly`,
  `a_rule_of_constants_records_nothing`, `a_rule_that_does_not_fit_fills_the_tape`,
  `a_stale_block_panics`). The rule's call is the tape's only call: the call of the
  generated adjoint kernels (ADR-070) was deleted with them in Phase 16.
* [prop] In `f64`, on a misfit through `exp`, sandwiches, a square root and a quotient: the
  value has the jets' bits, and the gradient is within the stated bound of the jets'
  (`within_the_bound_in_floats`). `Strict` values have the bits of the plain ones and are
  never fused in the sweep.
* [prop] The 16 functions of `Real` at their special points (zero of either sign, infinities,
  NaN, the ends of each domain): the same value bits and the same derivative as the jets,
  NaN where the jets give NaN, except where one mode meets `0 · ∞` and the other does not;
  those cases are listed in numerics.md and tested as listed
  (`the_real_functions_at_special_points`, `two_variables_at_special_points`,
  `infinite_derivatives_and_exact_zeros`). `select_lt` and `all_lt` choose on the values and
  record nothing (`selections_record_nothing`).
* [doc] Not a law: the two modes are not bit-identical in floating point. The forward sweep
  sums each derivative along the function's own order, the reverse one from the output back.

### U. Assembled sums are the general derivatives (`tests/field_sums.rs`)

For a function of a field that is a sum of local terms (ADR-067):

* [sample] `field::gradient_of_sum` and `hessian_of_sum` (and `hessian_of_sum_by_columns`)
  equal `field::gradient_forward` and `field::hessian_forward` of the summed function, exactly over `ℤ/p`
  for polynomial terms, and [prop] within `64 ε` of the terms' sizes in `f64`.
* [sample] The Hessian's cells are the pairs of sites that share a term, whatever the values
  (a block that is zero is kept); a term that reads a site twice adds its derivatives along
  both readings into one cell.
* [sample] The Jacobian of a field of residuals, `jacobian_of_terms`, equals the map
  `SparseMap::from_columns` builds from each residual's own derivative, and applied to a
  step it is the directional derivative of the residuals (`Dual<Fp, 1>`), exactly.
* [sample] A sum taken in bands of terms and added by the caller, in the order of the terms,
  equals the sum taken at once, bit for bit in `ℤ/p` (the caller may spread the bands over
  threads; in floating point the order of addition is then the bands').

### V. The antinorm (`antinorms`, `tests/antinorm.rs`)

Generated per algebra for every law kind with value methods whose dual is a law kind (ADR-009).
The antinorm is numga's: the size of an extrinsic value itself, and of an intrinsic value's dual.

* [sym] Of an extrinsic value, `x.antinorm_squared() == x.norm_squared()` (zero on a kind whose
  `x ~x` has no scalar part).
* [sym] Of an intrinsic value in a non-degenerate algebra, `x.antinorm_squared() ==
  x.hodge().norm_squared()`, which is `(I ~I)` times `x.norm_squared()`: the same in a Euclidean
  algebra, the negative in STA and in CGA. The law is stated with `hodge` and holds as it stands
  in CGA's null basis, where the complement `dual` is another map.
* [sym] Of an intrinsic value in a degenerate algebra, `x.antinorm_squared() ==
  x.dual().norm_squared()`, the squared norm of the complement: the Hodge dual vanishes on the
  null blades, and the complement carries them to the blades the metric sees.
* [sym] On the points and `Direction`s of PGA2D and PGA3D the intrinsic antinorm is the ideal
  norm, `p.antinorm_squared() == p.ideal_norm_squared() == p.ideal_dot(p)`, the bulk; a point of
  either orientation has that ideal norm, which is defined by it (`tests/antinorm.rs`).
* [prop] Each unit blade of each kind of PGA2D, PGA3D and STA, in both orientations, has numga's
  `x.dot(x)` at `6e6dbaa4`, and `antinorm` is the root of its absolute value, where numga's is
  NaN for a negative one (`every_blade_has_numgas_antinorm`).

## 4. Licensed rewrites

Each law licenses a transformation:

* **Folding versor chains:** `a >> (b >> x)` becomes `(a * b) >> x` (action law).
* **Reassociation** of composition and contraction order (associativity, interchange).
* **Distributing and factoring** by linearity.
* **Outermorphism fusion:** `(f ∘ g)^ = f^ ∘ g^` (functor law).
* **Trace cyclicity.**

At run time, Rust executes the expression as written, so a rewrite there is advice to the user
(or a new API), not an optimizer pass. In the tracer, expanded polynomials do not depend on
bracketing, so rewrites can matter only at the low expansion limits of the ADR-010 portfolio,
where the traced DAG keeps the shape as written. The experiments with folding versor chains and
reassociation in the tracer are in [performance.md](performance.md#law-based-rewrites-in-the-tracer).
