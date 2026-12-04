# Callers of `.adjugate()` and `.trace_inputs()` under "extrinsic factor first"

Working input, read from code only (nothing built or run). Counts are calls, not lines
(`grep -o`); prose and comment mentions are listed apart and not counted.

Rule applied. For `t: B <- A` the new adjugate's coefficient linking input blade `l` and output
blade `m` is the old one times `s_A(l) * s_B(m)`, with `s_K(blade) = -1` when the algebra's
dimension `n` is even, `K` is extrinsic and the blade's grade is odd, else `+1`. For
`trace_inputs` on leading slots `(A, B)` the result changes (per blade pair) when the first
slot `A` is intrinsic, of odd grade, and `n` is even.

Facts used:
- Dimensions (`crates/gax/specs/*.gax`, `basis` lines): vga2d 2, vga3d 3, pga2d 3, pga3d 4,
  sta 4, sta2d 3, stap 5, cga2d 4, cga3d 5, csta 6. Local algebras: `lorentz`
  (`relativity_moving_mirror/spacetime.rs:16`, `basis ex, et`) 2; the ports' `crate::sta2d`
  (`shared/sta2d.rs`, `x+y+t-`) 3.
- Kinds intrinsic by default (`DEFAULT_INTRINSIC = true` in `crates/gax/src/algebras`):
  pga2d `Point`, `Direction`; pga3d `Point`, `Direction`, `Moment`, `TiltMoment`; stap
  `Direction`, `Quadvector`; sta `Screen`. Every other bare kind name is extrinsic.
- So only even-dimensional algebras matter: vga2d, pga3d, sta, cga2d, csta, `lorentz`; and there
  only maps with an extrinsic side of odd grade.

## Counts per file

### `examples/numga/src/` (all under `bin/`)

| file | calls | unchanged | negated | mixed | unclear |
|---|---|---|---|---|---|
| `electromagnetism_beltrami_fields/beltrami.rs` | 4 | 4 | 0 | 0 | 0 |
| `electromagnetism_beltrami_fields/tests.rs` | 3 | 3 | 0 | 0 | 0 |
| `electromagnetism_fresnel.rs` | 2 | 0 | 2 | 0 | 0 |
| `electromagnetism_lie_advection/advection.rs` | 2 | 2 | 0 | 0 | 0 |
| `electromagnetism_piezoelectric/piezo.rs` | 10 | 10 | 0 | 0 | 0 |
| `electromagnetism_piezoelectric/tests.rs` | 5 (2 adjugate, 3 trace_inputs) | 5 | 0 | 0 | 0 |
| `fluids_dec_stokes/stokes.rs` | 6 | 6 | 0 | 0 | 0 |
| `fluids_dec_stokes/tests.rs` | 3 | 3 | 0 | 0 | 0 |
| `fluids_eigen_fluids/eigen.rs` | 1 | 1 | 0 | 0 | 0 |
| `fluids_projective_sphere_flow/flow.rs` | 3 | 3 | 0 | 0 | 0 |
| `fluids_stokes_swimmer.rs` | 1 | 1 | 0 | 0 | 0 |
| `geometry_multiview.rs` | 1 | 1 | 0 | 0 | 0 |
| `mechanics_freeform/freeform.rs` | 3 | 3 | 0 | 0 | 0 |
| `mechanics_odd_elasticity.rs` | 4 | 4 | 0 | 0 | 0 |
| `mechanics_rattleback/rattleback.rs` | 2 | 2 | 0 | 0 | 0 |
| `mechanics_rattleback/tests.rs` | 1 | 1 | 0 | 0 | 0 |
| `relativity_gps.rs` | 1 | 1 | 0 | 0 | 0 |
| `relativity_kerr/kerr.rs` | 1 | 1 | 0 | 0 | 0 |
| `relativity_moving_mirror/spacetime.rs` | 3 | 2 | 1 | 0 | 0 |
| `relativity_moving_mirror/tests.rs` | 2 | 2 | 0 | 0 | 0 |
| `surfaces_dirac_kahler/dirac.rs` | 8 | 5 | 3 | 0 | 0 |
| `surfaces_dirac_kahler/tests.rs` | 2 | 1 | 1 | 0 | 0 |
| `surfaces_regge_calculus/regge.rs` | 7 | 4 | 3 | 0 | 0 |
| `surfaces_regge_calculus/tests.rs` | 2 | 2 | 0 | 0 | 0 |
| `surfaces_whitney_forms/whitney.rs` | 7 | 4 | 3 | 0 | 0 |
| `surfaces_whitney_forms/tests.rs` | 5 | 4 | 1 | 0 | 0 |
| **total, 26 files** | **89** (86 adjugate, 3 trace_inputs) | **75** | **14** | **0** | **0** |

Files with a changed call (7): `electromagnetism_fresnel.rs` (2),
`relativity_moving_mirror/spacetime.rs` (1), `surfaces_dirac_kahler/dirac.rs` (3),
`surfaces_dirac_kahler/tests.rs` (1), `surfaces_regge_calculus/regge.rs` (3),
`surfaces_whitney_forms/whitney.rs` (3), `surfaces_whitney_forms/tests.rs` (1). Four ports:
fresnel (sta), moving_mirror (`lorentz`), and the three vga2d surfaces ports dirac_kahler,
regge_calculus, whitney_forms. All 14 are whole-map negations; 12 of them are the adjugate of a
gradient-like map `Vector+ <- Scalar+` / `Vector+ <- Rotor+` (one extrinsic odd side), the two
in fresnel are `Trivector- <- Vector+` and `Bivector+ <- Vector+`.

### `crates/` (generated `algebras/` excluded)

| file | calls | unchanged | negated | mixed | unclear |
|---|---|---|---|---|---|
| `crates/gax/tests/adjugate.rs` | 15 | 13 | 2 | 0 | 0 |
| `crates/gax/tests/law_suite/mod.rs` | 7 (6 adjugate, 1 trace_inputs), generic over the law lists | 1 | 0 | 6 (by instantiation) | 0 |
| `crates/gax-core/src/transpose.rs` | 2 (doc-tests; 6 further mentions are prose) | 2 | 0 | 0 | 0 |
| `crates/gax-core/src/extensor.rs` | 1 trace_inputs (doc-test; 1 prose) | 1 | 0 | 0 | 0 |
| `crates/gax-core/src/field/sparse.rs` | 1 (doc-test; 1 prose; line 297 is the forwarder `transpose_with(Adjugate::adjugate)`) | 1 | 0 | 0 | 0 |
| `crates/gax/tests/parts.rs` | 1 (1 comment) | 1 | 0 | 0 | 0 |
| `crates/gax/tests/compile_fail/adjugate_no_complement.rs` | 1 (must not compile; no value) | 1 | 0 | 0 | 0 |
| `crates/gax-gen/src/emit/kinds.rs` | 0 (line 520 is the emitted doc text, 527 the forwarder) | 0 | 0 | 0 | 0 |
| **total** | **28** | **20** | **2** | **6** | **0** |

Also compiled as a doc-test: `docs/guide.md:530` (symlinked as `crates/gax/guide.md`),
`projection.adjugate()` on pga3d `Point<(Point,)>`: unchanged; its assertion at :532 is already
extrinsic first.

## Per call: `examples/numga/src/bin/`

### `electromagnetism_fresnel.rs` (sta, n = 4)
- `:547` `wave.adjugate()`, `wave: WaveMap = intrinsic::Trivector<(Vector,)>`: `B` intrinsic
  grade 3, `A = Vector` extrinsic grade 1. One extrinsic side, odd: **negated**. The assertion
  `near(wave.adjugate(), -wave, 1e-12)` must become `wave.adjugate() == wave` (numga's notebook
  at the head asserts `probe_wave_adjugate - probe_wave == 0`; at the pin
  `wave.adjugate() + wave == 0`). Doc comment `:528` ("each minus its own adjugate") too.
- `:549` `field.adjugate()`, `field: FieldMap = Bivector<(Vector,)>` (`wavevector ^ open_vector()`):
  both extrinsic, grades 2 and 1, different parity: **negated**. Downstream: `:550`
  `near(back, k ^ Patch::slot(), ..)` becomes `back == -(k ^ Patch::slot())`, and `:551`
  `back.of(medium.of(field)) == wave` becomes `== -wave` (the head's notebook writes
  `factored_probe_wave = -probe_field_adjugate(media[-1](probe_field))`).

### `relativity_moving_mirror/spacetime.rs` (local `lorentz`, n = 2)
- `:140` `gradient.adjugate()`, cells `GradientMap = lorentz::Vector<(Scalar,)>`: output
  extrinsic grade 1, input extrinsic grade 0: **negated**. `wave = adj ∘ response ∘ gradient`
  is negated as a whole. Downstream: `march` (`:195-198`) solves `interior.adj ∘ wave ∘ future`
  against `interior.adj(amounts)`; in `moving_mirror_wave` (`:261-262`) the right-hand side is
  `-wave.of(initial)`, so the potential is not affected; in `causal_wake` (`:214-222`) the
  amounts are given independently (`Scalar.hodge()`), so the marched potential is negated
  unless the port negates the amounts or the operator.
- `:196`, `:198` `interior.adjugate()`, `ScalarMap = Scalar<(Scalar,)>`: unchanged.

### `relativity_moving_mirror/tests.rs`
- `:121` `operators.wave.adjugate()`, `WaveMap = intrinsic::Pseudoscalar<(Scalar,)>` (grades 2
  and 0): unchanged as a call; the symmetry assertion holds for the negated `wave` as well.
- `:171` `interior.adjugate()`: unchanged (residual asserted near zero).

### `surfaces_dirac_kahler/dirac.rs` (vga2d, n = 2)
- `:123` `even_gradient.adjugate()`, cells `Plane<(Even,)> = Vector<(Rotor,)>`: output extrinsic
  grade 1, input extrinsic grades 0 and 2: **negated** entirely. `even_divergence` (a field of
  `Operators`) is negated: the comment at `:120-121` ("the adjugate of the even gradient is
  already the skew partner that keeps the waves' energy") no longer holds as written; the port
  needs an explicit minus (or numga's head form) there. Affects the wave stepping.
- `:132` `stream_velocity.adjugate()`, cells `Point<(Scalar,)> = intrinsic::Vector<(Scalar,)>`:
  output intrinsic, input grade 0: unchanged.
- `:134` `even_gradient.adjugate()`: **negated**; `even_laplacian` negated.
- `:179`, `:182` `free.adjugate()`, `free = free_sites(.., Scalar::slot())`, `Scalar<(Scalar,)>`:
  unchanged.
- `:211` two calls: `free.adjugate()` with `free_sites(.., Even::slot())`, `Rotor<(Rotor,)>`:
  unchanged; `ops.even_gradient.adjugate()`: **negated** (readings negated).
- `:212` `free.adjugate()`: unchanged. `system` is negated through `even_laplacian`, and
  `:213 system.solve_direct(&readings)` has both sides negated: the solved field is not affected.

### `surfaces_dirac_kahler/tests.rs`
- `:105` `ops.gradient.adjugate()`, cells `Plane<(Scalar,)> = Vector<(Scalar,)>`: **negated**;
  the assertion is `|divergence| < 1e-13`, not affected.
- `:106` `ops.stream_velocity.adjugate()`: unchanged.

### `surfaces_regge_calculus/regge.rs` (vga2d, n = 2)
- `:226` `g.adjugate()`, `g: SparseMap<Plane<(Scalar,)>>` (`gradient`, `:208`): **negated**;
  `conductance` (`Amount<(Scalar,)>`) negated as a whole.
- `:249`, `:250` `free.adjugate()` (`onto`, `Scalar<(Scalar,)>`): unchanged. Potential
  (`:251`): both the system and the right-hand side carry the negated conductance, not affected.
- `:271` `g.adjugate()`: **negated** (`laplacian` negated).
- `:276` two calls: `unpinned.adjugate()` unchanged; `g.adjugate()`: **negated**.
- `:277` `unpinned.adjugate()`: unchanged. Streamfunction (`:278`): both sides negated, not
  affected. Note `:251` and `:278` use `SparseMap::solve` (conjugate gradients through
  `CellPairing` on `Pseudoscalar- <- Scalar+` cells): the pairing table is the same (grade 0),
  but the operator's definiteness changes sign.

### `surfaces_regge_calculus/tests.rs`
- `:189` `c.adjugate()`, `c: SparseMap<Amount<(Scalar,)>>` (intrinsic pseudoscalar from scalar):
  unchanged as a call; symmetry assertion holds.
- `:211` `d0.adjugate()`, `Scalar<(Scalar,)>`: unchanged. But `:213` asserts
  `lhs.site(v) + rhs.site(v) == 0` with `lhs = c.of(quadratic)` (negated under the rule) and
  `rhs = cotangent.of(quadratic)` (unchanged): must become `lhs - rhs`; comment `:197` too.

### `surfaces_whitney_forms/whitney.rs` (vga2d, n = 2)
- `:337` `w.adjugate()`, `w: SparseMap<PlaneMap>`, `PlaneMap = Vector<(Scalar,)>`: **negated**;
  `edge_conductance` negated.
- `:346` `self.gradient.adjugate()`, `PlaneMap`: **negated**; `conductance` negated.
- `:364`, `:365` `free.adjugate()`, `Scalar<(Scalar,)>`: unchanged; the potential (`:366`) is not
  affected (both sides negated).
- `:379` `unpinned.adjugate()` unchanged; `:380` `self.gradient.adjugate()`: **negated**;
  `:381` `unpinned.adjugate()` unchanged; streamfunction (`:382`) not affected. `:366`, `:382`
  are `SparseMap::solve` on `AmountMap` cells, as in regge.

### `surfaces_whitney_forms/tests.rs`
- `:286` `forms.adjugate()`, `PlaneMap`: **negated**; compared at `:289` with `midpoints`, also
  negated: holds.
- `:290` `midpoints.adjugate()`, `AmountMap = intrinsic::Pseudoscalar<(Scalar,)>`: unchanged.
- `:296` `ops.d0.map_cells(|c| c * Scalar::slot()).adjugate()`, `Scalar<(Scalar,)>`: unchanged;
  `:298` compares two negated quantities: holds.
- `:412` `d0.adjugate()`: unchanged; `:419` `conductance.adjugate()`: unchanged.
- Assertion to rewrite: `:319-326`, "The adjugate pairs the current before the gradient: the
  energy with a minus sign", `energy = Σ -(mass.of(c) & c)`, `assert!(energy > 0.0)`: with
  `edge_conductance` negated the minus goes.

### Unchanged files, with the reason
- `electromagnetism_beltrami_fields/beltrami.rs` (sta): `:138`, `:140` `curl.adjugate()`, cells
  `sta::Bivector<(Scalar,)>` (extrinsic, grades 2 and 0); `:141` `raw.adjugate()`,
  `EnergyMap = intrinsic::Pseudoscalar<(Scalar,)>`; `:264` `free.adjugate()`, `ScalarMap`. No
  odd-grade extrinsic side.
- `electromagnetism_beltrami_fields/tests.rs`: `:44` `map.adjugate()` (`EnergyMap`), `:94`,
  `:111` `c.free.adjugate()` (`ScalarMap`). (`:36` is a doc comment.)
- `electromagnetism_lie_advection/advection.rs` (`crate::sta2d`, n = 3): `:173`, `:182`. Odd
  dimension.
- `electromagnetism_piezoelectric/piezo.rs` (`crate::sta2d`, n = 3): `:160`, `:224`, `:228`,
  `:264`, `:267`, `:270`, `:273`, `:275`, `:276`, `:292`. Odd dimension.
- `electromagnetism_piezoelectric/tests.rs` (n = 3): `:183`, `:389` adjugate; `:345`, `:347`,
  `:349` `trace_inputs()`. Odd dimension.
- `fluids_dec_stokes/stokes.rs` (vga2d): `:162` `d0_vorticity.adjugate()`
  (`VorticityMap = Bivector<(Bivector,)>`); `:237`, `:243` `star1.adjugate()`
  (`HodgeMap = intrinsic::Scalar<(Scalar,)>`); `:249`, `:251` `embedding.adjugate()` and `:260`
  `constraint.adjugate()` (`Scalar<(Scalar,)>`). Grades 0 and 2 only.
- `fluids_dec_stokes/tests.rs`: `:157` (`VorticityMap`), `:169`, `:189` (`HodgeMap`).
- `fluids_eigen_fluids/eigen.rs` (vga3d, n = 3): `:100`.
- `fluids_projective_sphere_flow/flow.rs` (`sphere` = vga3d, n = 3): `:211`, `:213`, `:214`.
- `fluids_stokes_swimmer.rs` (pga2d, n = 3): `:104`.
- `geometry_multiview.rs`: `:111` `camera.adjugate()`, `Camera = Point<(Point,)>` inside the
  macro `multiview_core!` instantiated for pga2d (n = 3) and pga3d (n = 4, both sides intrinsic).
- `mechanics_freeform/freeform.rs` (vga3d, n = 3): `:248`, `:270`, `:303`.
- `mechanics_odd_elasticity.rs` (vga2d): `:158`, `:345`, `:792` `gradient.adjugate()` with
  `gradient = incidence * Displacement::slot()`, cells
  `intrinsic::Vector<(intrinsic::Vector,)>`; `:321` `motion.adjugate()`,
  `motion = strain.at::<1>().of(direction)`: `Displacement<(Shear,)>`, both
  `vga2d::intrinsic::Vector`. Both sides intrinsic.
- `mechanics_rattleback/rattleback.rs` (pga3d): `:106` `rolling.adjugate()`, `Twist <- Spin`
  (extrinsic, grade 2 both); `:324` `outline.adjugate()`, `Direction<(Direction,)>` (both
  intrinsic).
- `mechanics_rattleback/tests.rs`: `:82` `rolling.adjugate()`,
  `Motor::translation(..) >> Spin::slot()` (grade 2 both, extrinsic).
- `relativity_gps.rs` (stap, n = 5): `:668`.
- `relativity_kerr/kerr.rs` (sta): `:240` `geometry.null_gradient.adjugate()`,
  `DirectionMap = intrinsic::Trivector<(intrinsic::Trivector,)>`: both intrinsic.

## Per call: `crates/`

### `crates/gax/tests/adjugate.rs`
- `:66` `t3.adjugate()` pga3d `Point<(Point,)>` (intrinsic both); `:67` `t2.adjugate()`
  `Line<(Line,)>` (grade 2); `:68` `t.adjugate()` `Plane<(Plane,)>` (extrinsic, grade 1 both,
  same parity): unchanged. `:73`, `:74` vga3d: unchanged.
- `:86` `t.adjugate().adjugate()`, `t: pga3d::Point<(pga3d::Line,)>`: the inner call (output
  intrinsic, input extrinsic grade 2) is unchanged; the outer acts on
  `intrinsic::Line<(Plane,)>` (input `Plane` extrinsic grade 1): **negated**. The assertion
  `assert_eq!(t.adjugate().adjugate(), -t)` becomes `== t`; the test
  `twice_is_the_map_up_to_the_swap_sign` and its doc comment (numga's old docstring) go, or
  become "twice is the map".
- `:88` (`Line<(Line,)>` twice), `:90` (vga3d twice): unchanged.
- `:105` `polarity.adjugate()`, `Plane<(Point,)>`: output extrinsic grade 1, input intrinsic:
  **negated**. `assert_eq!(back, -polarity)` becomes `back == polarity`
  (`a_correlation_has_an_adjugate_of_its_own_type`; its comment "−1 in 4D" goes).
- `:114` `stretch.adjugate()` `Direction<(Direction,)>`; `:132` `couples.adjugate()`
  `Moment<(Moment,)>` (intrinsic by default): unchanged. Their pairing assertions (`:120`,
  `:135`) are written `OriginPlane & Direction` and `Spin & Moment`, already extrinsic first.
- `:187` `covariant.adjugate()`, a `SparseMap` of vga3d `Rotor<(Rotor,)>`: unchanged (n = 3).

### `crates/gax/tests/law_suite/mod.rs` (generic; instantiated by `adjugates:` and `paired_traces:` in `laws_*.rs`)
- `:1391` `t.adjugate()` for `t: $jb<($ja,)>` with bare (default-orientation) kind names;
  `:1396` `t.of(s).adjugate()` and `s.adjugate()`; `:1399` `adj.adjugate()`; `:1407`
  `tf.adjugate()`: **by instantiation**. With the lists as they stand, `t.adjugate()` changes
  for: pga3d `(Plane, Point)`, `(Point, Plane)`, `(Direction, OriginPlane)`,
  `(OriginPlane, Direction)` (negated: one extrinsic odd side); vga2d
  `(Multivector, Multivector)` (mixed: the coefficients between blades of different grade
  parity). It does not change for sta/cga2d `(Vector, Trivector)`, `(Trivector, Vector)`, csta
  `(Vector, Quintvector)` (both sides extrinsic and odd, since the bare names are both
  extrinsic), nor for any `(K, K)` of one grade parity, nor in vga3d, pga2d, sta2d, stap, cga3d,
  pga4d (odd n).
- `:1397` `$ja::slot().adjugate()` (the identity): unchanged for every kind (diagonal).
- Assertions to rewrite: `:1393` the defining identity
  `scalar_part(adj.of(c) & a) == scalar_part(c & t.of(a))` is complement-first on both sides and
  must put the extrinsic factor first on each side (an orientation-aware helper); `:1399`
  `adj.adjugate() == swap_signs(&t, $dim)` becomes `adj.adjugate() == t`, and the helper
  `swap_signs` (`:252-271`) and the `$dim` argument go; `:1403-1407` the solve check builds both
  pairings complement-first (`slot::<Ca>() & $ja::slot()`, `slot::<Cb>() & tf`) and must build
  them extrinsic-first. `:1396` (composition reversed) and `:1397` hold under both rules.
- `:1310` `form.trace_inputs()` on `form = (slot::<C>() & f).cast::<$scalar>()`, slots `(C, K)`:
  changes where `C` is intrinsic of odd grade and n is even, that is for every default-extrinsic
  `K` with odd-grade blades: vga2d `Vector` (negated), `Multivector` (mixed); pga3d `Plane`,
  `Flector`, `OriginPlane`; sta `Vector`, `Trivector`, `Odd`; cga2d `Vector`, `Trivector`,
  `Odd`; csta `Vector`, `Quintvector`. Law F must be restated with the extrinsic factor first
  (numga's head: `f.trace() == (f & Antivector).trace(1, 2)`), e.g. `(f & C::slot())` when `K`
  is extrinsic and `(C::slot() & f)` when `K` is intrinsic.

### Doc-tests and prose
- `crates/gax-core/src/transpose.rs:27` `projection.adjugate()`, pga3d `Point<(Point,)>`:
  unchanged; assertion `:29` (`Plane & Point`) already extrinsic first. `:60`
  `through_q.adjugate()`, `intrinsic::Line<(Point,)>` (both intrinsic): unchanged; assertion
  `:63` (`Plane & Point`, extrinsic `Line & intrinsic Line`) already extrinsic first. Prose to
  rewrite: `:10-11`, `:37-48` (the defining identity "complement on the left", "applied twice
  ... up to the sign", "`Point <- Line` is its negative").
- `crates/gax-core/src/extensor.rs:844` `form.trace_inputs()`, `Scalar <- (Plane, Point)`, pga3d:
  first slot `Plane` extrinsic: unchanged. Prose `:830-836` ("the first slot on the left",
  "`(C::slot() & f).trace_inputs()` is `f.trace()`") and the code comment `:863-864` to rewrite.
- `crates/gax-core/src/field/sparse.rs:286` `ends.adjugate()`, cells pga3d `Point<(Point,)>`:
  unchanged; prose `:274-276` states the complement-first identity. `:297` forwards to the
  cell's `Adjugate::adjugate`, so it follows the cells.
- `crates/gax/tests/parts.rs:105` `map.adjugate()`, pga3d `Tilt<(Tilt,)>` (a part of `Spin`,
  grade 2, extrinsic): unchanged; the assertion pairs `Moment & Spin` (grade 2 in 4D, no swap
  sign), holds either way; comment `:103` states the old identity.
- `crates/gax/tests/compile_fail/adjugate_no_complement.rs:7`: must fail to compile; no value.
- `crates/gax-gen/src/emit/kinds.rs:519-521`: the doc text of the generated inherent
  `adjugate` states `(m.adjugate().of(c) & a)₀ == (c & m.of(a))₀`; `:527` forwards. The
  generated `algebras/` carry that text.
- `docs/guide.md:97`, `:504-506` prose; `:530` doc-test unchanged.

## Run into, not calls
- `crate::cast::Complement::PAIRS` readers besides the adjugate: `TraceInputs`
  (`extensor.rs:865`), `Correlation::eigh_in` (`extensor.rs:555`, documented as independent of
  the pairing's order and sign), `CellPairing` (`field/pairing.rs:52`, "the output on the left":
  used by `SparseMap::solve`/`eigh` on correlation cells; in the ports seen here the cells are
  `Pseudoscalar- <- Scalar+`, grade 0, so the table entry is the same, but the negated
  conductances change the sign of the form they solve).
- `crates/gax/tests/field_sums.rs` `PAIRS` is a local constant of index pairs, unrelated.
- Hand-written adjugates by a pairing solve, complement first: `mechanics_area_transport.rs:65`
  (`N::slot() & Bivector::slot()`, vga3d, n = 3) and `mechanics_modal_xpbd/xpbd.rs:151`
  (`Forque::slot() & Twist::slot()`, pga2d, n = 3): odd dimension, no sign at stake.
