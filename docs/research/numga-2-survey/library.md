# numga's library from `35797de` to `6e6dbaa4`, change by change, against gax

Read from code at both revisions (numga clone, `git show <commit> -- numga`) and from gax's
sources on branch `phase-16`. Nothing was built or run. Paths without a prefix are in the gax
repository; paths starting with `numga/`, `examples/util/`, `tests/` or `docs/topology.md` are
numga's at the head.

Counts of examples are **units**: directories `examples/<group>/<name>` of numga's head with a
match in a `.py` or `.ipynb` file (186 such directories). They are greps, so a count is an upper bound where the
pattern is a common word (said where it matters).

Out of scope, named once: everything under `numga/render/` and `numga/wgsl/` (`d2c60326` for
those packages, `16181653`, `a5f17730`). Docstrings, annotations and renamed parameters only
(checked by comparing the `def` lines): `88888774`, `f3699fd3`, `1b555076`; the one rename that
reaches a caller is in the topology (`coherent` to `orient_coherently`, `turned` to
`reverse_orientation`). Release metadata: `6c352d80`, `cd83c6ab`.

## 1. The changes

| # | change | commit(s) | what numga does now | gax today | verdict | ADR touched |
|---|---|---|---|---|---|---|
| 1 | The adjugate reads each pairing with its extrinsic factor first | `4e5f35cc` | `adjugate` (`numga/extensions/systems.py`) solves `on_input` against `on_output` where both come from `_reading(_complement(space), space)` (`_linalg.py`): `extrinsic & intrinsic` whichever of the two is the complement. Four cases by the orientations of the map's two axes; `T.adjugate().adjugate() == T` in every dimension. Dense field maps and sparse maps take each cell's adjugate (`adjugate_field_map`, `sparse/extensor.py: adjugate`). | `Adjugate::adjugate` (`crates/gax-core/src/transpose.rs:76`) over `Complement::PAIRS` (`cast.rs:79`), the complement on the left whatever the orientations (the pin's rule); `SparseMap::adjugate` per cell | **take** (decided) | ADR-053, ADR-014 (amendment), laws G |
| 2 | The trace of two inputs reads its pairing extrinsic first | `4e5f35cc` | `trace(1, 2)` builds its reciprocal from `_reading(first_axis, second_axis)` (`trace.py: _incidence_reciprocal`): `first & second`, except `second & first` when the first is intrinsic and the second extrinsic. A form traces to the same value with its inputs in either order. `contract` is unchanged. | `TraceInputs::trace_inputs` (`extensor.rs:853`): the first slot on the left | **take** (decided, with 1) | ADR-014, laws F |
| 3 | `dot` by orientation | `e51d487f` | `OperatorFactory.dot` (`operator/factory.py`): two extrinsic operands, `⟨a ~b⟩₀` as before (`_dot`); two intrinsic operands, the dot of their duals (`_dual_dot`); mixed orientations raise `GATypeError`. The old quantity keeps the spelling `a.scalar_product(b.reverse())`, which `norm`, `contract` and the default partner of `eigh` still follow. | `metric(b)`, `⟨a ~b⟩₀` for any orientations (`crates/gax-gen/src/emit/kinds.rs:364`); `ideal_dot` on PGA points (`crates/gax/src/extras.rs:293`, `:1103`) | **decide** (recommend: keep `metric`, no orientation-aware bilinear) | ADR-009 |
| 4 | `antinorm` | `f75cc557`, `e51d487f` | `antinorm` (`extensions/norms.py`): `value.dot(value).square_root()`, NaN where negative. On an intrinsic value the size of its dual: a point's bulk, a direction's length. | `IdealNorm` (`ops.rs:260`) for PGA2D/PGA3D `Point` and `Direction`; `norm()` elsewhere (`sqrt(\|x ~x\|)`); nothing for an intrinsic PGA line | **decide** (recommend: take as a generated method) | ADR-009, ADR-052 (`IdealNorm`) |
| 5 | `antidot` added and folded into `dot` the same day | `f75cc557`, `e51d487f` | no method at the head | nothing | do not take | none |
| 6 | `nullspace(weight)` added and withdrawn | `2ad0d875`, `185eb93f` | no method at the head (the word survives in `examples/math/triality` only) | nothing | do not take | none |
| 7 | Algebra constructions interned | `2ad0d875` | `Algebra.__new__` keeps a `WeakValueDictionary` keyed by the description and the factories, so `Algebra("x+y+") is Algebra("x+y+")`; a stock algebra with factories of its own stays distinct. | an algebra is a module of types; two uses of `gax::vga2d` are the same types, and an `algebra!` is distinct by its module | has (by construction) | none |
| 8 | Types without strings | `fa5bf7e7` | `derive.within(part)` takes an `Algebra` whose generators are this algebra's by name and square (`_part_mask`); new `derive.touching(part, *parts)`, `derive.without(part)`; `derive.dual` (complement blades, orientation flipped); `ga.gatype(expression)` returns the expression's output type. | declared kinds and parts (ADR-054, specs), `<K as Complement>::Out` for `derive.dual`, the Rust type of an expression for `gatype(expression)`; inclusions by generator names (ADR-057) | has; `touching`/`without` do not take (a part is declared when a port needs it) | ADR-054 |
| 9 | A map or form without sites solved against a field, site by site | `29c049d5` | `solve_site_by_site`, `lstsq_site_by_site` (`extensions/fields.py`), chosen by `OverSites.is_site_by_site_system`; `is_map_system` and `is_form_system` now require sites. | `Field::map`/`zip_with` with the map's `solve` (`extensor.rs:90`, `:194`) or a pairing's (`:607`, `:648`) | has | none |
| 10 | A field of maps acts as its diagonal on a sparse map | `28dbf370` | `F(S) == spdiag(F)(S)` through `Extensor.__call__` deferring to `operand._applied_by`; `S + F` puts a field on the diagonal (`_on_diagonal`, `_diagonal`). | `SparseMap::from_diagonal(&field)` then `compose` or `+` (`field/sparse.rs:123`, `:511`, `:539`) | do not take (explicit, two calls) | none |
| 11 | A number scales a sparse map alike on either side | `756cb286` | `_left` with an array scales the cells where they are instead of running the couplings back. | `Mul<f32/f64>` on both sides and `scaled` (`field/sparse.rs:248`, `:642`–`:659`) | has | none |
| 12 | Plain-number cells: the class `Sparse` | `7a723a90`, `d2c60326` | `numga/sparse/numeric.py: Sparse` holds floats and belongs to no algebra; `SparseExtensor(Sparse)` holds typed cells; `typed` promotes numbers to extrinsic scalars where they meet an algebra. `adjugate` and `adjoint` of a `Sparse` swap rows and columns. | the scalar kind of the cells is a type parameter: `Topology::d::<C>`, `means::<C>`, `Incidence::map::<C>`, `SparseMap::selection`; `weigh` keeps the field's kind | has (another design); do not take a second map type | none |
| 13 | Sparse maps keep their factorizations | `42368109`, `01c09f41` | `SparseExtensor.factors`: `solve` calls `splu` once per leading index and substitutes afterwards (was `spsolve`). | `SparseMap::factor()` returns `SparseLu`, `BlockMap::factor()` `BlockLu` (`field/direct.rs:316`, `field/block.rs:193`): kept by the caller, no hidden cache | has | none |
| 14 | `to_dense` on a sparse map | `3d44ea31`, `60eb2a11` | `SparseExtensor.to_dense()` gives the dense field map, for `eigh` without a metric, `eig`, `pinv`, `solve` with maps on the right; built on the backend's arrays so it traces under JAX. | no dense field map of run-time size; `SparseMap::eigh_all` (`field/dense.rs:272`) is the dense spectrum, `BlockMap` the block solve | do not take now | none |
| 15 | "Pairings in house style" | `9e3b2e65` | Library part is small: `eigh_field_metric`/`eigvalsh_field_metric` (`extensions/fields.py`) accept correlations, by the new `OverSites.is_correlation` (`gatype/queries.py`). The rest of the commit is examples (forms read by `&`, pulled back by adjugates). | `Correlation::eigh_in` (`extensor.rs:531`), `SparseMap::eigh` and `eigh_all` through `CellPairing` (ADR-056) | has | none |
| 16 | Articulated dynamics: `where` | `60eb2a11` | `where` (`extensor/extensor.py`) takes a plain zero for either branch (`_branch`) and, on fields, a condition over the batch axes and the sites. | `select_lt` (`kind.rs:163`, `Coef::select_lt`), site by site with `Field::zip_with` | has | none |
| 17 | Array-scaled types, sparse float bind | `ecc0dcec` | `array * GAType` scales the identity map by a batch (`GAType.__array_ufunc__ = None`, `__mul__` through `_identity()`); `operands.batch` promotes an exact context to the array's backend; `compile_sparse_bind` (`backend/sparse.py`) keeps a kernel coefficient as a float instead of truncating it to an integer. | `K::slot() * s`; batches are coefficient types (ADR-018); product tables are integers and ratios | has / does not apply | none |
| 18 | A sandwich refuses a versor type of both parities | `d2c60326` (`operator/factory.py`) | `_transform` raises `GATypeError` when the versor's blades are of both parities. | the generator emits `>>` only for versor kinds of one parity (`crates/gax-gen/src/emit/sandwich.rs:369`–`372`) | has | none |
| 19 | The algebra-free `Topology` | `7a723a90`, `d2c60326` | The pin's `examples/util/mesh.py: Mesh` (instantiated per algebra) became `numga/topology.py`, holding integers only, its operators `Sparse`; vertex placement moved to `examples/util/shapes.py`. | `Topology<N>` (`crates/gax-core/src/mesh.rs:102`) holds combinatorics only; `Mesh<V, N>` adds vertices | has | none |
| 20 | New operators and constructors of the simplicial topology | `7a723a90`, `d2c60326`, `7871f64d` | `border`, `subset`, `cone`, `product`, `off`, `on`, `complements`, `dual`, `neighbours`, `is_manifold`, `is_closed`, `n_components`, `incidence_indices`, `vertex_average`, `anchor`, and the constructors `chains`, `loops`, `grid`, `torus`, `rings`; `loop`, `split_faces`, `spanning_tree`, `facet_opposites`, `vertex_simplices`, `circulation` are now the library's. | part in gax-core, part in the ports' `shared/simplicial.rs` and `mesh.rs`, part missing (section 3) | **decide** (recommend: take those the examples use) | ADR-049, ADR-058 |
| 21 | `Cubical` | `7871f64d` | `Cubical(shape, periodic=...)` with `grid`, `torus`, `product`: `k`-cubes by spans of axes, the same `Topology` operators. | nothing | do not take now (no example uses it) | ADR-049 if taken |
| 22 | `MultiChain` and `ChainMap` | `7871f64d` (`numga/chains.py`) | A tuple of per-grade fields with arithmetic, `&` summed over grades, `pack`/`unpack`; a block map keyed by `(dst_grade, src_grade)` with `coboundary` (optionally transported along edges), `diagonal`, `parity`, `adjugate`, `to_linear_operator`. | `Geometry::dirac` with `offsets()` (`dec.rs:1214`, `:1231`) for cochains of one cell kind; `BlockMap` for two fields | do not take now (no example uses them) | ADR-050 if taken |
| 23 | `forms.py` | `6e6dbaa4` | `_partner_kind` lowers an exact partner in a NumPy context of its own, so a form traced by JAX still classifies its partner. | the partner's kind is a type; `eigh_semidefinite` (`extensor.rs:349`) | does not apply | none |
| 24 | JAX backend, foreign operands | `7871f64d` | `MultiChain` registered as a JAX pytree (`backend/jax.py`); `>>` and `<<` of `Extensor` and `GAType` return `NotImplemented` for an operand they do not know; `Sparse._applied_by`. | no JAX; `Tape` and jets are coefficient types | does not apply | none |

## 2. Rows with verdict take or decide

### 2.1 The pairings: adjugate and trace, extrinsic factor first (rows 1 and 2)

**How gax defines them today.**

* The table. `gax::Complement { type Out: Kind; const PAIRS: &'static [(usize, bool)] }`
  (`crates/gax-core/src/cast.rs:79`). For blade `i` of `Self`, `PAIRS[i] = (j, negative)`: the
  blade `j` of `Out` it pairs with, and whether `⟨Out_j ∨ Self_i⟩₀` is `−1`, **the complement
  on the left**. Emitted by `kind_tables` (`crates/gax-gen/src/emit/kinds.rs:1190`) from
  `complement_pairs` (`:1135`, which evaluates `blade_binop(alg, BinOp::Vee, full ^ m, m)`), as
  one impl generic over the orientation: `impl<O> Complement for K<(), f64, O> { type Out =
  C<(), f64, Flip<O>>; … }`. The same table serves both orientations.
* The adjugate. `impl<M, A> Adjugate for M` (`transpose.rs:76`): for `t: B <- A` the output is
  `C(A) <- C(B)`, with `out[k][j] = ± c[m][l]` for `(k, na) = A::PAIRS[l]`,
  `(j, nb) = B::PAIRS[m]`, negative when `na != nb`. Defining identity
  `(t.adjugate().of(c) & a)₀ == (c & t.of(a))₀`.
* The trace. `impl TraceInputs for M` (`extensor.rs:853`): leading slots `(A, B)` with
  `B: Complement<Out = A>`; it sums `m(Aᵢ, s·Bⱼ)` with `s = ⟨Aᵢ ∨ Bⱼ⟩₀` read from `B::PAIRS`,
  **the first slot on the left**.
* Two more readers of the table: `Correlation::eigh_in` (`extensor.rs:548`, the form
  `⟨c(x) ∨ y⟩₀`) and `CellPairing` for a correlation cell (`field/pairing.rs:49`,
  `In::PAIRS[i]`, "the output on the left"), which `SparseMap::solve`, `cg`, `eigh` and
  `eigh_all` use.

**Is the rule well defined in gax?** Yes. Every kind has `Kind::Orientation`
(`kind.rs:51`), one of two sealed types with `Orientation::SIGN` (`orientation.rs:64`), and
every generated `Complement` impl gives `Out` the orientation `Flip<O>`. So of a kind and its
complement exactly one is extrinsic, always, and "the extrinsic factor first" names one order.
numga's `_reading` has a third case, two axes of the same orientation keep the given order;
it cannot arise in gax, where `TraceInputs` requires `Second: Complement<Out = First>`.

**What has to change.**

1. *The table.* The swap sign is not derivable in generic code: `Kind` has `BLADES` (names) but
   no grades and no dimension. So the generator has to supply it. Smallest change: `PAIRS`
   becomes `&[(usize, bool, bool)]`, the second flag the sign of `⟨Self_i ∨ Out_j⟩₀` (the kind
   on the left), computed in `complement_pairs` by the same `blade_binop` with its arguments
   exchanged; and `Complement` gets a provided function

   ```rust
   /// Blade `i`'s partner and whether their pairing, read with the extrinsic factor first, is −1.
   fn pair(i: usize) -> (usize, bool) {
       let (j, complement_first, kind_first) = Self::PAIRS[i];
       (j, if <Self::Orientation as Orientation>::SIGN > 0 { kind_first } else { complement_first })
   }
   ```

   One impl per kind stays generic over `O`; the `Kind` trait needs nothing new (its
   `Orientation` is what `pair` reads). The checked-in `crates/gax/src/algebras/*` regenerate
   (a mechanical diff: one more flag per pair).
2. *The generic code.* Four call sites switch from `PAIRS[i]` to `pair(i)`:
   `transpose.rs:89` (both tables), `extensor.rs:865` (`TraceInputs`), `extensor.rs:555`
   (`eigh_in`), `field/pairing.rs:52` (`CellPairing`). The last two must follow so that "a
   correlation symmetric in its pairing" stays "a correlation equal to its adjugate"; on a
   kind of one grade parity they change by a global sign at most, which `eigh_in` and
   `SparseMap::solve` already ignore ("either sign").
3. *Nothing else in the library calls the adjugate* (`SparseMap::adjugate`,
   `field/sparse.rs:293`, forwards to the cell's).

**Which maps change sign.** Let `n` be the algebra's dimension and, for a kind `K` and a blade
`b` of it, `σ_K(b) = −1` when `n` is even, `K` is extrinsic and `b` has odd grade, `+1`
otherwise (it is `(−1)^(k(n−k))`, the sign of exchanging a blade of grade `k` with its
complement, applied only where today's order is not extrinsic first). Then for `t: B <- A`

    new adjugate coefficient (input blade l of A, output blade m of B) = old × σ_A(l) × σ_B(m)

* `n` odd (VGA3D, PGA2D, STA2D, STAP, CGA3D, PGA4D): nothing changes.
* `n` even (VGA2D, PGA3D, STA, CGA2D, CSTA, and the ports' local `lorentz`):
  * intrinsic `<-` intrinsic: unchanged (`Point<(Point,)>`, `Direction<(Direction,)>`,
    `intrinsic::Line<(Point,)>`).
  * extrinsic `<-` extrinsic: negated between blades of different grade parity. Whole map
    negated when the two kinds have opposite parity (`Vector<(Scalar,)>`, `Vector<(Rotor,)>`,
    `Bivector<(Vector,)>`); unchanged when they have the same (`Plane<(Plane,)>`,
    `Line<(Line,)>`, `Vector<(Trivector,)>`, and any kind of one parity into itself).
  * one extrinsic side: negated on that side's odd blades. Whole map negated when that kind is
    odd (`Plane<(Point,)>`, `intrinsic::Trivector<(Vector,)>`, `intrinsic::Line<(Plane,)>`);
    unchanged when it is even (`Point<(Line,)>`, `intrinsic::Pseudoscalar<(Scalar,)>`).
  * a kind holding both parities (`Multivector`, a paravector): coefficient by coefficient.
* `trace_inputs` on leading slots `(A, C(A))`: negated on the odd-grade blades of `A` when `A`
  is **intrinsic** and `n` is even; unchanged otherwise. This matches the oracle
  (`docs/research/experiments/numga_pairings.py`, run at both revisions: `trace PGA3D int k=1 with ext` and `k=3` negated, `VGA2D int
  k=1` negated, STA likewise) and numga's `docs/conventions.md` ("`T.adjugate()` equals `L`
  composed with the grade involute on every extrinsic side of `T`").

**The laws** (`docs/laws.md`, `crates/gax/tests/law_suite/mod.rs`).

* G, `adjugates` (`mod.rs:1383`):
  * the defining identity (`:1393`) is written complement first on both sides; it becomes
    `reading(adj.of(c), a) == reading(c, t.of(a))` with `reading(x, y)` the scalar part of
    `x & y` when `x` is extrinsic and of `y & x` otherwise (both products are generated; the
    choice is a `const` on `Kind::Orientation`);
  * "twice" (`:1399`) becomes `adj.adjugate() == t`; the helper `swap_signs` (`:252`) and the
    `$dim` argument of the law lists go;
  * the solve check (`:1403`–`:1407`) builds its two pairings extrinsic first;
  * reversal of composition (`:1396`) and the identity (`:1397`) hold under both rules;
  * worth adding, as numga tests them (`tests/test_adjugate_parity.py`): a correlation
    symmetric in the reading equals its adjugate, and a pullback `g.adjugate().of(m.of(g))` of
    a positive correlation is positive.
  * With the lists as they stand the adjugate itself changes for PGA3D `(Plane, Point)`,
    `(Point, Plane)`, `(Direction, OriginPlane)`, `(OriginPlane, Direction)` (negated) and
    VGA2D `(Multivector, Multivector)` (mixed).
* F, `paired_traces` (`mod.rs:1310`): the form `(C::slot() & f)` has the intrinsic `C` first
  when `K` is extrinsic, so the law fails as written for every default-extrinsic kind with
  odd-grade blades in even `n`. Restated: the form with the extrinsic factor first,
  `(f & C::slot())` for an extrinsic `K` and `(C::slot() & f)` for an intrinsic one, traces
  to `f.trace()` (numga's head: `f.trace() == (f & Antivector).trace(1, 2)`); and a new law,
  the trace is the same with the two slots exchanged (`m.swap().trace_inputs()`).
* `tests/adjugate.rs`: `:86` `t.adjugate().adjugate() == -t` becomes `== t` (the test
  `twice_is_the_map_up_to_the_swap_sign` states numga's old docstring); `:105`
  `back == -polarity` becomes `back == polarity`. The other 13 calls hold.
* Prose that states the old rule: `transpose.rs:10`–`11`, `:37`–`48`; `extensor.rs:830`–`836`,
  `:863`; `cast.rs:82`–`83`; `field/sparse.rs:274`–`276`; `field/pairing.rs:15`–`18`;
  the emitted doc of the inherent `adjugate` (`emit/kinds.rs:519`); `docs/laws.md` F and G;
  `docs/guide.md:97`, `:504`–`506`; `docs/fields.md` ("the output on the left");
  ADR-053 and ADR-014 in `docs/design.md` (a new ADR or an amendment recording the change).

**The callers whose result changes** (classified call by call from the types in the code; the
per-call list is [library-callers.md](library-callers.md)).

`examples/numga/src/` has 89 calls in 26 files (86 `adjugate`, 3 `trace_inputs`); 75 are
unchanged and 14 are negated, each a whole map:

| file (under `examples/numga/src/bin/`) | calls | negated | which, and what follows |
|---|---|---|---|
| `electromagnetism_fresnel.rs` (STA) | 2 | 2 | `:547` `wave: intrinsic::Trivector<(Vector,)>`, the assertion `wave.adjugate() == -wave` becomes `== wave`; `:549` `field: Bivector<(Vector,)>`, so `:550` and `:551` change sign. numga's head asserts the same. |
| `relativity_moving_mirror/spacetime.rs` (local `lorentz`, n = 2) | 3 | 1 | `:140` `gradient: Vector<(Scalar,)>`; the `wave` operator is negated. `moving_mirror_wave` is not affected (both sides carry it); `causal_wake` is (its amounts are given apart). |
| `surfaces_dirac_kahler/dirac.rs` (VGA2D) | 8 | 3 | `:123`, `:134`, `:211` `even_gradient: Vector<(Rotor,)>`; `even_divergence` is negated, so the comment at `:120` ("already the skew partner") no longer holds and the wave stepping needs its sign looked at. |
| `surfaces_dirac_kahler/tests.rs` | 2 | 1 | `:105`; the assertion is a magnitude, not affected. |
| `surfaces_regge_calculus/regge.rs` (VGA2D) | 7 | 3 | `:226`, `:271`, `:276` `g: Vector<(Scalar,)>`; conductance and Laplacian negated, the solved potentials not (both sides). `tests.rs:213` `lhs + rhs` becomes `lhs − rhs`. |
| `surfaces_whitney_forms/whitney.rs` (VGA2D) | 7 | 3 | `:337`, `:346`, `:380` `Vector<(Scalar,)>`; conductances negated, solved fields not. |
| `surfaces_whitney_forms/tests.rs` | 5 | 1 | `:286`; and the energy assertion at `:319`–`:326` loses its minus sign. |

The seven files above hold 34 calls (14 negated, 20 unchanged). Unchanged altogether (19 files,
55 calls; odd dimension, or no extrinsic odd-grade side):
`electromagnetism_beltrami_fields/{beltrami,tests}.rs` (4, 3),
`electromagnetism_lie_advection/advection.rs` (2), `electromagnetism_piezoelectric/piezo.rs`
(10) and `tests.rs` (2 `adjugate`, 3 `trace_inputs`), `fluids_dec_stokes/{stokes,tests}.rs`
(6, 3), `fluids_eigen_fluids/eigen.rs` (1), `fluids_projective_sphere_flow/flow.rs` (3),
`fluids_stokes_swimmer.rs` (1), `geometry_multiview.rs` (1), `mechanics_freeform/freeform.rs`
(3), `mechanics_odd_elasticity.rs` (4), `mechanics_rattleback/{rattleback,tests}.rs` (2, 1),
`relativity_gps.rs` (1), `relativity_kerr/kerr.rs` (1), `relativity_moving_mirror/tests.rs`
(2), `surfaces_regge_calculus/tests.rs` (2).

`crates/` has 28 calls: `crates/gax/tests/adjugate.rs` 15 (2 negated: `:86` the outer call,
`:105`), `crates/gax/tests/law_suite/mod.rs` 7 generic ones (changed by instantiation, above),
and 6 unchanged in doc-tests and tests (`transpose.rs` 2, `extensor.rs` 1, `field/sparse.rs` 1,
`tests/parts.rs` 1, `tests/compile_fail/adjugate_no_complement.rs` 1). The doc-test at
`docs/guide.md:530` is unchanged. All three `trace_inputs` calls in the ports are in an
odd-dimensional algebra.

In the surfaces ports the negated conductances pass through `SparseMap::solve` on
`Pseudoscalar- <- Scalar+` cells: the solve accepts either sign, so results hold, but the
ports' comments about "the current before the gradient" describe the old order.

**Size.** Generator about 20 lines, gax-core about 20 lines of code and five doc blocks, the
regenerated algebras, three law bodies and two assertions in `tests/adjugate.rs`, five ports
(14 calls, about eight signs or assertions). **For:** the adjugate becomes an involution in
every dimension and a positive form pulls back to a positive one, so the ports' compensating
minus signs go; fixtures at `6e6dbaa4` then agree without a sign table. **Against:** every
correlation built by an adjugate in an even dimension changes sign once, silently for code
that only solves with it; the law suite's `swap_signs` law is lost (it becomes trivial).

### 2.2 `dot` by orientation (row 3)

What each library gives for the same operands (`a`, `b` of one kind and one orientation):

| operands | numga pin `a.dot(b)` | numga head `a.dot(b)` | gax `a.metric(b)` | gax's name for the head's value |
|---|---|---|---|---|
| VGA, either orientation | `⟨a ~b⟩₀` | the same (`I ~I = +1`) | the same | `metric`; size `norm()` |
| STA, extrinsic | `⟨a ~b⟩₀` | the same | the same | `metric` |
| STA, intrinsic | `⟨a ~b⟩₀` | `−⟨a ~b⟩₀` (`I ~I = −1`; oracle: every grade negated) | the pin's value | `-a.metric(b)`, or `a.hodge().metric(b.hodge())` |
| PGA plane (extrinsic) | `n·n'` | the same | the same | `metric`; size `norm()` |
| PGA point (intrinsic) | `w w'` (weights) | `x x' + y y' + z z'` (bulks) | `w w'` | `ideal_dot`; size `ideal_norm()` |
| PGA direction (intrinsic) | `0` | `d·d'` | `0` | `ideal_dot` on `Point`, `IdealNorm` on `Direction` |
| PGA line, a join (intrinsic) | the `e₁₂ e₃₁ e₂₃` parts' product | the `e₀₁ e₀₂ e₀₃` parts' (the moments') | the pin's value | none; `a.dual().metric(b.dual())` |
| mixed orientations | `⟨a ~b⟩₀` | `GATypeError` | `⟨a ~b⟩₀`, an intrinsic scalar | none |

In a non-degenerate algebra the head's intrinsic dot is `(I ~I) · a.metric(b)`, because
`⟨(~a I) ~(~b I)⟩₀ = (I ~I) ⟨a ~b⟩₀`; in a degenerate one it is the metric of the complements,
`a.dual().metric(b.dual())` (the signs of `dual` cancel in a diagonal basis). `hodge` vanishes
on PGA's null blades, so there `dual` is the one to use. `norm`, `norm_squared`, `contract`
and law S (`a & b.hodge() == a.metric(b)`) are untouched by numga's change: numga kept that
quantity as `scalar_product(b.reverse())`.

* **Options.** (a) Leave `metric` as it is and document the mapping in guide §17. (b) Make
  `metric` orientation-aware as numga's `dot`: a `const` branch on `O::SIGN` in the generated
  method, and a bound refusing mixed orientations. (c) A second generated bilinear under a new
  name.
* **Recommendation: (a).** `metric` is the form `norm_squared`, `contract`, the adjoint and law
  S are stated in; numga itself kept that form under another spelling. (b) would break
  `x.metric(x) == x.norm_squared()` and law S for intrinsic values and change 8 port files that
  call `.metric(` for a difference that is a global sign outside PGA. On PGA points the
  bilinear exists (`ideal_dot`). At the head 15 units call `.dot(`, 27 did at the pin.
* **Size of (a):** a paragraph in `docs/guide.md` §17 and in ADR-009 (numga's `dot` is `metric`
  on extrinsic operands only). No law changes.

### 2.3 `antinorm` (row 4)

numga: `antinorm(x) = sqrt(x.dot(x))`, so by row 3 it is `sqrt(x ~x)` for an extrinsic value
and the same of the dual for an intrinsic one, NaN where negative. In gax's terms:

| value | numga `norm()` | numga `antinorm()` | gax |
|---|---|---|---|
| VGA value | length | the same | `norm()` |
| PGA point | weight | bulk, weight times distance from the origin | `norm()`, `ideal_norm()` |
| PGA direction | 0 | length | `norm()` (0), `ideal_norm()` |
| PGA plane | length of the normal | the same | `norm()` |
| PGA intrinsic line | size of the `e₁₂ e₃₁ e₂₃` part | size of the moment part | `norm()`; nothing named for the second (`x.dual().norm()`) |
| STA intrinsic value | `sqrt(x ~x)` or NaN | `sqrt(−x ~x)` or NaN | `norm()` is `sqrt(\|x ~x\|)`: the one of the two that is not NaN |

`IdealNorm` is implemented for `Point` and `Direction` of PGA2D and PGA3D in either
orientation (`crates/gax/src/extras.rs:115`); numga's `antinorm` of an *extrinsic* point is
its weight, so the two differ there (a case the ports do not have).

* **What gax would need.** A generated value method on every kind, generic over `O`:
  `antinorm_squared(self) -> T` (the `norm_squared` of `self` when `O` is extrinsic, of
  `self.dual()` when intrinsic, with `hodge` in a null basis) and `antinorm(self) -> T`, in
  `crates/gax-gen/src/emit_values.rs` beside `norm_squared` (`:461`); straight-line sums of
  squares, about 40 lines of generator. Decide with it whether `antinorm` takes the absolute
  value as gax's `norm` does (then it differs from `norm` only in degenerate algebras) or
  returns NaN as numga's.
* **Laws.** New, in the per-algebra suite: `x.antinorm_squared() == x.dual().norm_squared()`
  for intrinsic `x`, `== x.norm_squared()` for extrinsic; `p.antinorm() == p.ideal_norm()` on
  intrinsic PGA points and directions. None changes.
* **For:** 66 units at the head call `.antinorm(` (none at the pin), and `examples/util/shapes.py`
  does; with the method the ports read as upstream in every algebra, and an intrinsic line's
  moment gets a size. **Against:** on the kinds the ports use most it duplicates `ideal_norm`
  (40 port files) and `norm`; a second name for one number.
* **Recommendation: take**, keep `ideal_norm` as the PGA name for the same number on points and
  directions, tied by the law. If declined, guide §17 gets the table above.

### 2.4 The simplicial topology's new operators (row 20)

See section 3 for the comparison. What gax would need, by use in numga's examples at the head:

| numga (`numga/topology.py`) | units | gax today | what to add |
|---|---|---|---|
| `Simplicial.chains(lengths)`, `.loops(lengths)` | 106, 57 | `Topology::<2>::new(n, &edges)` by hand | two constructors on `Topology<2>` |
| `.grid(shape)`, `.torus(shape)`, `.rings(n_rings, n_sectors)` | 20, 0 (2 through `shapes`), 1 | none in gax-core; `shared/simplicial.rs::torus` and `mesh/disks.rs::disk` build their own faces | constructors; `grid` and `torus` are `product` of chains and loops, so their face order follows from it |
| `reading(indices, k)` | 35 | `SparseMap::selection(&indices, t.len(k))` | nothing |
| `border` | 24 | `Topology::boundary()` (indices of the facets) and `exterior(k)` | the facets as a `Topology<N−1>`, outward |
| `subset(selection, k)` | 21 | none | `fn subset<const M: usize>(&self, selection: &[usize]) -> Topology<M>` |
| `off[n, m]` (and `complements[n, m]`) | 16 | none (`corners(n, m)` gives the on-corners) | `Topology::off(n, m) -> Incidence`-like reader of the vertices off each sub-simplex |
| `product(path)` | about 10 (grep also matches `itertools.product`) | none | `Topology<N> × Topology<2> -> Topology<N+1>`, the staircase of `Simplicial.product` |
| `oriented[n, m]` | 8 | `Topology::oriented(n, m)` | nothing |
| `dual.d[k]`, `dual.incidence[1, 0]` | 6 (5 of them in `render.py`) | `d(k).transpose()`; the ends of dual edges as `shared/simplicial.rs::sides` | `Topology::dual_ends()` or leave in the ports |
| `vertex_average` | 4 | `Topology::means(k)` per degree | nothing |
| `facet_opposites` | 4 | `shared/simplicial.rs::sides` (triangles only) | move to gax-core, any dimension |
| `cone()` | 2 | none | `Topology<N> -> Topology<N+1>` |
| `loop_subdivided`, `loop`, `split_faces` | 2 | `examples/numga/src/mesh.rs::{loop_step, split_faces, subdivide_loop}` | move or leave |
| `is_manifold`, `is_closed`, `is_oriented`, `euler_characteristic`, `n_components` | 2 | `is_pseudomanifold` (facets only, not vertex stars), `is_oriented`, `euler_characteristic`, `betti_numbers`; `boundary().is_empty()` | `is_manifold` with the stars, `components` |
| `neighbours`, `incidence_indices` | 1, 1 | `Incidence::site`/`sites_of` for the second; none for the first | `Topology::neighbours()` |
| `spanning_tree`, `circulation`, `vertex_simplices`, `on[n, m]` | 1 each | `shared/simplicial.rs::spanning_tree`, `Topology::circulation`, `shared/simplicial.rs::vertex_faces`, none | `on` if `whitney_forms` needs it |
| `anchor`, `anchors`, `coboundary`, `coboundary_edges`, `shifted_coboundary` | 0 | none | nothing |

* **Layer.** numga put all of it in the library and kept only vertex placement in
  `examples/util/shapes.py`. The same split in gax is `crates/gax-core/src/mesh.rs` for the
  operators and the example crate for the shapes.
* **The Rust-specific cost.** `Topology<const N>` fixes the top dimension in the type, and
  `N − 1` and `N + 1` in a return type need a macro per dimension (as `Mesh::outward` has,
  `mesh.rs:1167`) or a trait with an associated type. `subset` is free of it (the caller names
  `M`).
* **Size.** About 300 to 400 lines in `mesh.rs` for `chains`, `loops`, `product`, `cone`,
  `border`, `subset`, `off`, `neighbours`, `is_manifold`, `components`, with tests in
  `crates/gax/tests/meshes.rs` (law Q of `docs/laws.md`: `d ∘ d = 0` on products and cones,
  orientation and manifoldness kept, as numga's
  `test_cone_and_product_preserve_orientation_and_manifoldness`), and the fuzz target
  `mesh_complex` extended.
* **For:** 153 of the head's units build their topology with `Simplicial` or `shapes`, and the
  stock constructors fix vertex and face order; ports that must match fixtures at `6e6dbaa4`
  need the same order, which only the same construction gives. **Against:** each is a few
  lines in a port today; gax-core grows by operators that only ports of numga's examples call.
* **Recommendation: take** `chains`, `loops`, `product` (with `grid`, `torus`), `rings`,
  `border`, `subset`, `off`, `cone`, in gax-core, in numga's vertex and simplex order; leave
  the dual's edge ends and the Loop step in the ports until a second user appears.

## 3. The topology

### 3.1 numga at the head

`numga/topology.py` (944 lines) and `numga/chains.py` (1093 lines); guide `docs/topology.md`;
tests `tests/test_topology.py` (7 tests).

* **`Topology`**, the base class: integers only. It needs from a subclass `n_dim`, `elements[k]`
  (vertex table per grade), `n_elements`, `boundary_indices[k]`, `orientation[k]`, `_local(n,
  m)` and `_local_orientation(n, m)`, and gives
  * operators, all plain-number `Sparse`: `incidence[n, m]` (unsigned, a batch of selections),
    `boundary[k+1, k]` (signed facets), `oriented[n, m]`, `d[k]`
    (`boundary[k+1, k].sum(axis=0)`), `coboundary` (all `d` as one `ChainMap`), `anchor` and
    `vertex_average` (vertex fields lifted to every grade), `reading(indices, k)`;
  * tables: `incidence_indices[n, m]`, `anchors`, `coboundary_edges`, `shifted_coboundary`,
    `exterior[k]`, `interior[k]`, `neighbours`, `spanning_tree`;
  * queries: `is_closed`, `is_oriented`, `n_components`, `euler_characteristic`;
  * `dual`.
* **`Simplicial(n_vertices, simplices)`**: the pin's `Mesh.__init__` unchanged (top simplices
  in the caller's order, lower ones sorted and unique, facet `i` opposite corner `i`, an edge's
  ends tail then head). Its own: `corners`, `complements`, `on`, `off`, `subset`, `cone`,
  `product`, `border`, `is_manifold` (facets and vertex stars), the constructors `rings`,
  `chains`, `loops`, `grid`, `torus`, the Loop step (`loop`, `split_faces`, `loop_subdivided`,
  class `Subdivided`), `facet_opposites`, `vertex_simplices`, `circulation`; module functions
  `orient_coherently`, `reverse_orientation`, `simplex_parity`.
* **`Cubical(shape, periodic=...)`**: `k`-cubes indexed by the span of axes they extend along
  and an anchor coordinate; `elements[k]` has `2^k` corners per cube; `grid`, `torus`,
  `product`; `coordinates`; the same base operators; `_local_orientation` is all `+1`.
* **The dual, `Dual(primal)`**: grades reversed by codimension, `n_elements` reversed, and
  `dual.d[k] == primal.d[n_dim − 1 − k].adjugate()` (a transpose: the cells are numbers). It
  carries no vertex tables; `dual.incidence[1, 0]` alone exists, the tail and head top element
  of each dual edge (one end empty at the border). No circumcentres or dual volumes: the
  geometry is the example's.
* **`MultiChain(*chains)`** (`numga/chains.py`): one field per grade or `None`, each with its
  own type; arithmetic grade by grade, `involute` as `(−1)^k`, `a & b` summed over sites and
  grades, `pack()`/`unpack()` to a flat array. **`ChainMap(blocks)`**: blocks keyed by
  `(dst_grade, src_grade)`; `from_shift`, `coboundary(topology, transport=...)`,
  `coboundary_edge_pairing`, `diagonal`, `identity`, `parity`, `compose`, `adjugate`,
  `adjoint`, `to_linear_operator`.

### 3.2 gax

* `Topology<const N: usize>` (`crates/gax-core/src/mesh.rs`): the same construction and the
  same conventions as `Simplicial` (stated in its docs: lower simplices sorted, lexicographic;
  `faces(k, i)` the face opposite each vertex with its sign; an edge's ends tail `−1`, head
  `+1`). `Mesh<V, N>` adds a `Field<V>` of vertices; `dec::Geometry` the metric
  (`crates/gax-core/src/dec.rs`), which numga leaves to each example.
* Under another name:

  | numga | gax |
  |---|---|
  | `elements[k]`, `n_elements[k]` | `simplices(k)`, `simplex(k, i)`, `len(k)` |
  | `d[k]` | `d::<C>(k)` (the cells' scalar kind a type parameter) |
  | `incidence[n, m]`, `incidence_indices[n, m]` | `incidence(n, m) -> Incidence` (`map(j)`, `pick`, `read`, `site`, `sites_of`) |
  | `boundary[k+1, k]` | `facets(k + 1)` |
  | `oriented[n, m]` | `oriented(n, m)` |
  | `corners[n, m]` | `mesh::corners(n, m)` |
  | `incidence[k, 0].mean(axis=0)`, `vertex_average` | `means::<C>(k)` |
  | `exterior[k]`, `interior[k]` | `exterior(k)`, `interior(k)`; `boundary()` for the facets |
  | `reading(indices, k)` | `SparseMap::selection` |
  | `orient_coherently`, `reverse_orientation` | `coherent()`, `turned()`; `Mesh::outward()` for `shapes.closed` |
  | `is_oriented`, `euler_characteristic` | the same names; also `betti_numbers`, `cycles`, `is_pseudomanifold`, which numga lacks |
  | `circulation(loops)` | `circulation::<C>(loops)` |
  | `dual.d[k]` | `d(n − 1 − k).transpose()`; with a metric, `Geometry::dual_volumes`, `star`, `codifferential`, `laplacian`, `dirac` |

* In the ports, not in gax-core (`examples/numga/src/shared/simplicial.rs`,
  `examples/numga/src/mesh.rs`): `split_faces`, `midpoint_split`, `loop_step`,
  `subdivide_loop` (numga's `loop`, `split_faces`, `loop_subdivided`), `sides` (numga's
  `facet_opposites` and the dual's edge ends, for triangles), `vertex_faces`
  (`vertex_simplices`), `spanning_tree`, `edges`, `faces`.
* Lacking: `border` as a topology, `subset`, `cone`, `product`, `off`/`complements`, `on`,
  `neighbours`, `is_manifold` at vertices, `n_components`, the constructors `chains`, `loops`,
  `grid`, `torus`, `rings`, the `Dual` object, `anchor`, `coboundary_edges`,
  `shifted_coboundary`, all of `Cubical`, `MultiChain` and `ChainMap`.
* Nearest to `MultiChain` and `ChainMap`: `Geometry::dirac` with `offsets()` (cochains of
  every degree in one field, one cell kind for all), and `BlockMap` (two fields of different
  kinds). Neither holds a different kind per grade for more than two grades.

### 3.3 Which examples use what gax lacks

* `Cubical`: 0 units. It appears in `examples/util/shapes.py` only (`cubical_box`,
  `cubical_torus`), which no example calls, and in `tests/test_topology.py`.
* `MultiChain`, `ChainMap`, `.coboundary`, `anchor`, `coboundary_edges`,
  `shifted_coboundary`, `to_linear_operator`: 0 units (`docs/` and `tests/` only).
* The 23 units new at the head: none uses `Cubical`, `MultiChain` or `ChainMap`. All 23 use
  `Simplicial`. Of the library's other new things they use: the site-by-site solve in
  `fluids/liquid_crystals` (`core.py:163`, `scenarios.py:112`, a form without sites against a
  field of forms); `to_dense` in `mechanics/articulated` (`core.py:113`, a Schur complement
  that `BlockMap::solve_direct` also solves); kept factorizations wherever a sparse map is
  solved inside a loop (`electromagnetism/dynamo/core.py:129`,
  `fluids/electrokinetics/core.py:267`, `thermodynamics/thermocouple/core.py:97`, and others);
  `where` with a plain zero in `mechanics/articulated` (`core.py:166`, `:237`).
* Simplicial operators gax lacks, by units: `chains` 106, `loops` 57, `border` 24, `subset` 21,
  `grid` 20, `off` 16, `product` about 10, `dual` 6, `cone` 2, the manifold queries 2,
  `neighbours` 1, `on` 1, `rings` 1 (table in 2.4).

### 3.4 The stock shapes

They are not in the library: `examples/util/shapes.py` at the head, each returning a topology
and coordinates `[V, d]` that the example places in its own algebra. 38 units call
`shapes.<name>(`.

| shape | units | what it is | gax or example crate today |
|---|---|---|---|
| `sphere(levels)` | 9 | `icosahedron()` (that is `polytope((3, 5))`: the orbit of a seed point under the Coxeter mirrors, then scipy's `ConvexHull`, wound outward), each vertex normalized; `levels` times `midpoint_split` and a push onto the sphere by `antinorm` | `shared/simplicial.rs::icosphere` and `shared/surfaces_sphere.rs::icosphere` build the **pin's** sphere (12 listed corners, 20 listed faces). Not the head's mesh: a quarter turn about z and another vertex order (given), and the head's face order comes from Qhull. No function builds the head's. |
| `delaunay(coordinates)` | 9 | scipy's `Delaunay`, each simplex wound positive (`outward`); triangles or tetrahedra | `examples/numga/src/mesh/delaunay.rs::triangulate` (the plane only, Bowyer and Watson; the triangles' order is its own) |
| `concentric_disk(boundaries, divisions)` | 5 | staggered rings, then `delaunay` | `mesh/disks.rs::concentric_disk` (same vertices by the same formula; faces from the port's Delaunay) |
| `hexagonal_disk(radius, divisions)` | 4 | hexagonal lattice rings mapped onto circles (now by `antinorm`), then `delaunay` | `shared/simplicial.rs::hex_disk` |
| `triangular_disk(radius, divisions)` | 3 | `hexagonal_disk` relaxed by 20 spring steps, the rim (`exterior[0]`) kept on the circle | `mesh/disks.rs::triangular_disk` |
| `surface(path, size)` | 5 | Wavefront OBJ, centred, scaled, wound outward by `closed` | `mesh/obj.rs::from_obj` |
| `convex_boundary(coordinates)` | 3 | scipy's `ConvexHull`, wound outward | `shared/surfaces_hull.rs::hull` (incremental; its face order is its own) |
| `box(axes)` | 3 | `Simplicial.grid(shape)` on a product grid, any dimension | none (the pin's `Mesh.grid(rows, columns)` listed two triangles per cell, another face order) |
| `disk(radius, n_rings, n_sectors)` | 2 | `Simplicial.rings`, vertices by rotors | `mesh/disks.rs::disk` (the same faces as the pin's, which `rings` reproduces) |
| `torus(major, minor, n_major, n_minor)` | 1 | `Simplicial.torus((n_major, n_minor))`, the staircase product of two loops; vertices as at the pin | `shared/simplicial.rs::torus`: the same vertices, the pin's listing of faces (`[00, 10, 11]` then `[00, 11, 01]`), so another face order than the head's |
| `ball(levels, n_layers)` | 1 | `sphere` coned to the origin and extruded in shells (`cone`, `product`) | none |
| `flat_torus(n_rings, n_sites)` | 1 | `Simplicial.torus` with unwrapped edge steps and periods | none |
| `cell_600()` and the other regular polytopes, `polytope(schlafli)` | 1 | Coxeter orbit and convex hull, in 3 or 4 dimensions | none (the 4D hull needs tetrahedra: `Topology<4>` exists, a 4D hull does not) |
| `midpoint_split(topology, coordinates, n_levels)` | 1 | each triangle in four | `shared/simplicial.rs::midpoint_split` |
| `solid_torus`, `cubical_box`, `cubical_torus` | 0 | | none |

What this means for fixtures: per-vertex and per-face values of a port match numga's at the
head only if the mesh is the same list. For the shapes built by a fixed listing or by
`Simplicial`'s own constructors (`disk`, `torus`, `box`, `flat_torus`, `ball` apart from its
sphere) that is reachable by porting the constructors of row 20 in numga's order. For those
that pass through scipy (`sphere`, `delaunay`, `convex_boundary`, the polytopes, and so the
three Delaunay disks) the face order is Qhull's, and a port can match only by reading the
mesh from the fixture.
