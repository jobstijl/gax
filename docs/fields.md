# Fields and field maps

A batch holds independent copies: a batch of rotors is many rotors, each acting on its own. A
*field* is one object spread over sites, such as the vertices of a mesh, the beads of a string or
the atoms of a lattice, with a value of the same kind at each site. `gax::field` (feature `std`)
gives the field its own type, `Field<M>`, and the couplings between its sites theirs, the sparse
field map `SparseMap<C>`. The design follows numga's fields (ADR-046 in the
[design record](design.md)), with run-time site counts.

```rust
use gax::field::{Field, SparseMap};
use gax::vga3d::{Scalar, Vector};

// Four beads on a string, the sites of one field.
let positions: Field<Vector<(), f64>> = (0..4).map(|i| Vector::new(i as f64, 0.0, 0.0)).collect();
assert_eq!(positions.len(), 4);
```

## Operations act at every site

An operation on elements acts on a field site by site through `map` (one field) and `zip_with`
(two fields over the same sites); `+`, `-` and unary `-` do the same for fields over the same
sites, and `field * 0.5` scales every site (`f32` and `f64`; `scaled(c)` for any coefficient), so a
field, or a pair of fields, is a state that a generic stepper adds and scales. A field's
reductions run over its sites: `sum`, `mean`, and `dot`, the coefficient inner product summed over
the sites.

```rust
# use gax::field::Field;
# use gax::vga3d::{Bivector, Vector};
# use gax::ApproxEq;
# let positions: Field<Vector<(), f64>> = (0..4).map(|i| Vector::new(i as f64, 0.0, 0.0)).collect();
let turn = Bivector::<(), f64>::new(0.0, 0.0, 0.25).exp();
let turned = positions.map(|p| turn >> p); // one turn of the whole string
let centre = positions.mean();
assert_eq!(centre, Vector::new(1.5, 0.0, 0.0));
assert!(turned.mean().abs_diff_eq(&(turn >> centre), 1e-15));
```

## Field maps couple sites

A `SparseMap<C>` stores only the couplings that are there. Each is a cell of type `C` that couples
one input site, its column, to one output site, its row. Repeated couplings add. The cell type is
checked at compile time; the site counts at run time, with a panic that names both.

Cells that are multivectors *multiply* the values, as in numga: `&ends * &positions` takes each
cell's product with the value at its column and sums at the rows. `&ends.reverse() * &ends`
multiplies the cells along every path through the shared sites, `&a + &b` and `&a - &b` add
and subtract couplings, `-&a` and `&a * 0.5` negate and scale every cell (`scaled(c)` for any
coefficient type), and `&cells * Vector::slot()` turns multivector cells into maps. The string's springs are the
differences of neighbouring beads, and its stiffness is the Laplacian `~ends * ends` with each
bead also tied to its rest position:

```rust
# use gax::field::{Field, SparseMap};
# use gax::vga3d::{Scalar, Vector};
# use gax::ApproxEq;
# let positions: Field<Vector<(), f64>> = (0..4).map(|i| Vector::new(i as f64, 0.0, 0.0)).collect();
let s = Scalar::<(), f64>::new;
let ends = SparseMap::new(
    vec![s(-1.0), s(1.0), s(-1.0), s(1.0), s(-1.0), s(1.0)],
    vec![0, 0, 1, 1, 2, 2], // rows: the springs
    vec![0, 1, 1, 2, 2, 3], // columns: the beads
    (3, 4),
);
let stretches = &ends * &positions; // a field over the three springs
assert_eq!(stretches.site(1), Vector::new(1.0, 0.0, 0.0));

let anchors = SparseMap::from_diagonal(&Field::from_fn(4, |_| s(1.0)));
let stiffness = &(&(&ends.reverse() * &ends) + &anchors) * Vector::slot(); // cells Vector <- Vector
let loads = Field::from_fn(4, |i| Vector::new(0.0, 0.0, if i == 1 || i == 2 { -1.0 } else { 0.0 }));
let forces = stiffness.of(&loads);
let displacements = stiffness.solve(&loads); // the coupled system over every site and blade
assert!(displacements.site(1).abs_diff_eq(&Vector::new(0.0, 0.0, -2.0 / 3.0), 1e-15));
assert!((stiffness.of(&displacements) - &loads).dot(&(stiffness.of(&displacements) - &loads)) < 1e-28);
# let _ = forces;
```

A product takes the kind the product of its cell and value has, which for a part of a kind is
the whole kind: a scalar cell times a PGA3D `Direction` is a `Point`. `weigh` uses scalar cells as
weights instead and keeps the field's kind, so the springs' pulls gathered at the beads stay
directions, `ends.reverse().weigh(&pulls)`. `SparseMap::selection(&sites, n)` reads a field at
the listed sites (a mesh's interior vertices, its boundary edges), and its transpose puts values
back.

A map is often given row by row, by the input sites each row couples to: the springs by their
beads, a mesh's edges by their ends, its faces by their corners. `SparseMap::from_columns` builds
it from those lists and a cell for each entry (numga's `from_columns`):

```rust
# use gax::field::SparseMap;
# use gax::vga3d::Scalar;
let springs = [[0, 1], [1, 2], [2, 3]];
let ends = SparseMap::from_columns(&springs, 4, |_, end| Scalar::<(), f64>::new([-1.0, 1.0][end]));
assert_eq!(ends.shape(), (3, 4));
```

Cells that are maps *apply* to the values: `of` is the block matrix-vector product, `compose`
the block matrix product (summed along the paths through the shared sites), and `transpose` runs
every coupling back with its cell's matrix transposed, the adjoint under the fields' coefficient
inner product. A simulation that steps a field every tick writes the products into a field it
keeps, with `of_into` (map cells) and `mul_into` (multivector cells), and allocates nothing.

### Solving

* `solve` runs conjugate gradients with a diagonal preconditioner over the whole coupled system.
  The couplings must be symmetric and definite in their cells' pairing (`CellPairing`):
  * a map of a kind to itself, `K <- K`, pairs by the coefficients: a stiffness, a mass matrix or
    a Laplacian with anchors;
  * a correlation, a map of a kind to its complement `C(K) <- K`, pairs by the regressive
    product with the extrinsic factor first (`⟨x ∨ y⟩₀` for an extrinsic input, `⟨y ∨ x⟩₀` for
    an intrinsic one): a conductance from potentials to amounts (numga's `Amount- <- Scalar+`),
    a mobility from forces to velocities (PGA2D's `Direction <- OriginLine`), the energy forms
    of DEC between primal and dual cochains. The right-hand side is a field of the output kind
    (amounts), the solution one of the input kind (potentials): no dual is taken.

  Either sign: a negative definite map (minus a conductance) is solved as its negative. If the
  iteration fails, `solve` panics rather than return
  a wrong answer; `try_solve` returns `None` instead ([guide.md §6](guide.md#6-solving-eigenproblems-and-pairings)
  states the failure policy).
* `cg(b, tolerance, max_iterations)` is the same iteration, and reports its iterations, its
  residual and whether it converged.
* `factor` computes a sparse LU of the block matrix, and `solve_direct` is `factor` followed by
  one solve. It works for any nonsingular map of square cells, of a kind to itself, to its
  complement, or to any other kind of its size: non-symmetric, indefinite, or a saddle-point
  system of constraints, where conjugate gradients fails.
  * The sites are ordered by minimum degree, which keeps the factors of meshes sparse.
  * The rows are pivoted for stability.
  * A singular map, one with a column left without a nonzero pivot, is reported as
    `Err(Singular { site, blade })`; `try_solve_direct` returns `None` for it, and for a
    solution that is not finite. There is no relative tolerance: shift-and-invert eigensolvers
    factor nearly singular maps on purpose.
  * The factors (`SparseLu<K, T, B>`, unknowns of `K`, right-hand sides of `B`) solve again for
    every new right-hand side, as the steps of an implicit time integration need.

```rust
# use gax::field::{Field, SparseMap};
# use gax::vga3d::{Scalar, Vector};
# let s = Scalar::<(), f64>::new;
# let ends = SparseMap::new(vec![s(-1.0), s(1.0), s(-1.0), s(1.0), s(-1.0), s(1.0)], vec![0, 0, 1, 1, 2, 2], vec![0, 1, 1, 2, 2, 3], (3, 4));
# let anchors = SparseMap::from_diagonal(&Field::from_fn(4, |_| s(1.0)));
# let stiffness = &(&(&ends.reverse() * &ends) + &anchors) * Vector::slot();
# use gax::ApproxEq;
let lu = stiffness.factor().expect("the anchored string is nonsingular");
for step in 1..=3 {
    let loads = Field::from_fn(4, |_| Vector::new(0.0, 0.0, -f64::from(step)));
    let sag = lu.solve(&loads); // no new factorization
    assert!(sag.site(0).abs_diff_eq(&sag.site(3), 1e-15)); // symmetric under the load
}
```

### Block systems over two fields

A saddle-point system couples two fields of different kinds: Stokes flow's fluxes and pressures,
`[[K, −Dᵀ], [−D, 0]]`; piezoelectricity's displacements and potentials. `BlockMap::new((a, b),
(c, d))` keeps each block with its own cells, `a: Y₁ <- X₁`, `b: Y₁ <- X₂`, `c: Y₂ <- X₁`,
`d: Y₂ <- X₂`, and `BlockMap::saddle(a, b, c)` has a zero `d`. `of(&x, &y)` applies it,
`solve_direct(&f, &g)` solves it by one sparse LU of the whole block matrix (both fields' sites
in one minimum-degree order), and `factor` keeps the factors (`BlockLu`).

```rust
# use gax::field::{BlockMap, Field, SparseMap};
# use gax::vga3d::{Scalar, Vector};
# let s = Scalar::<(), f64>::new;
# let ends = SparseMap::new(vec![s(-1.0), s(1.0), s(-1.0), s(1.0), s(-1.0), s(1.0)], vec![0, 0, 1, 1, 2, 2], vec![0, 1, 1, 2, 2, 3], (3, 4));
# let anchors = SparseMap::from_diagonal(&Field::from_fn(4, |_| s(1.0)));
# let stiffness = &(&(&ends.reverse() * &ends) + &anchors) * Vector::slot();
// The string's sag under a load, with its two end beads held at the same height: one
// multiplier, the constraint's force, on a site of its own.
let held = SparseMap::from_triples([(0, 0, Vector::<(), f64>::slot()), (0, 3, -Vector::<(), f64>::slot())], (1, 4));
let system = BlockMap::saddle(stiffness, held.transpose(), held);
let load = Field::from_fn(4, |i| Vector::new(0.0, 0.0, if i == 1 { -1.0 } else { 0.0 }));
let (sag, force) = system.solve_direct(&load, &Field::zeros(1));
assert!((sag.site(0) - sag.site(3)).norm() < 1e-15);
# let _ = force;
```

### Least squares

`lstsq` takes field maps of any shape:
- more output sites than input sites (fitting);
- fewer (under-determined);
- cells between kinds of different sizes.

It returns the least-squares solution of least norm, so a singular system's gauge (a free
mesh's translation, a constant potential) is left at zero, as in numga. It runs LSQR, iterating
with the map and its transpose; `lsqr(b, tolerance, max_iterations)` reports iterations and
residual.

```rust
# use gax::field::{Field, SparseMap};
# use gax::vga3d::{Scalar, Vector};
# let s = Scalar::<(), f64>::new;
# let ends = SparseMap::new(vec![s(-1.0), s(1.0), s(-1.0), s(1.0), s(-1.0), s(1.0)], vec![0, 0, 1, 1, 2, 2], vec![0, 1, 1, 2, 2, 3], (3, 4));
# use gax::ApproxEq;
// The string from its springs' stretches alone: the beads' positions up to a translation,
// which the least-norm solution leaves at zero (the beads centred on the origin).
let stretches = Field::from_fn(3, |_| Vector::new(1.0, 0.0, 0.0));
let beads = (&ends * Vector::slot()).lstsq(&stretches);
assert!(beads.site(0).abs_diff_eq(&Vector::new(-1.5, 0.0, 0.0), 1e-12));
assert!(beads.site(3).abs_diff_eq(&Vector::new(1.5, 0.0, 0.0), 1e-12));
```

### Eigenproblems

`eigh(metric, count)` gives the `count` eigenpairs nearest zero of `A x = λ M x`, for a
symmetric field map and a symmetric definite metric, both maps of a kind to itself or both
correlations (paired as `solve` pairs them): the vibration modes of a mesh, or the lowest states
of a lattice Hamiltonian. The values come ascending, and the fields are orthonormal in the
metric. Free meshes have a null space (their rigid motions), which comes first. Every copy of a
repeated value asked for is found.

```rust
# use gax::field::{Field, SparseMap};
# use gax::vga3d::{Scalar, Vector};
# let s = Scalar::<(), f64>::new;
# let ends = SparseMap::new(vec![s(-1.0), s(1.0), s(-1.0), s(1.0), s(-1.0), s(1.0)], vec![0, 0, 1, 1, 2, 2], vec![0, 1, 1, 2, 2, 3], (3, 4));
let laplacian = &(&ends.reverse() * &ends) * Vector::slot(); // the free string
let mass = SparseMap::from_diagonal(&Field::from_fn(4, |_| Vector::<(), f64>::slot()));
let (values, modes) = laplacian.eigh(&mass, 6);
assert!(values[..3].iter().all(|v| v.abs() < 1e-12)); // translations along x, y and z
let wave = 2.0 - 2.0 * (std::f64::consts::PI / 4.0).cos(); // the half wave, on each axis
assert!(values[3..].iter().all(|v| (v - wave).abs() < 1e-12));
assert!((modes[3].dot(&mass.of(&modes[3])) - 1.0).abs() < 1e-12);
```

The search space comes from block Lanczos on `(A − σM)⁻¹ M`, with σ just below zero and one
sparse LU of `A − σM`. The eigenpairs come from `A` and `M` themselves on that space, and the
space grows until each pair's residual `‖A x − λ M x‖` is at the level of rounding; two steps of
block inverse iteration on the pairs' own vectors then sharpen them. Blocks of `count + 2`
vectors, at most `2 K::N + 2`, find every copy asked for and, past that, values repeated on every
coefficient and doubled by a symmetry of the sites; `eigh_block` takes larger blocks for more
symmetric meshes.

`eigh_from(metric, count, start)` starts from fields near the wanted ones, such as the last
step's modes in a flow that solves a slowly changing pencil step after step: the start is first
iterated on its own (block inverse iteration, a few solves), and seeds the search space if that
does not converge. Spot's conformal flow (60 steps, 11 720 unknowns) took its tests from 70 s to
39 s that way.

`eigh_all(metric)` gives every pair, by a dense solve (`n²` numbers, `O(n³)` steps: a few hundred
to a few thousand unknowns), against a metric that may be only semidefinite. The pencil is then
solved on the metric's range: an energy blind to gradients drops them, and there are as many
pairs as the metric's rank (the Beltrami fields' helicity against the magnetic energy).

## On SIMD lanes

`stiffness.packed()` lays out a field map of square map cells for the batch kernels (feature
`batch`), once. Its `of` runs on SIMD lanes, at the best level the CPU has. The layout is sliced
ELLPACK: the rows are taken 16 at a time, each lane works on one row, the cell coefficients are
vector loads, and only the values at the columns are gathered.

It pays where a lane batch is wide, in `f32`, for a map applied many times, such as the step of
an explicit simulation. On a string of 1024 sites it applies in 0.78 of the scalar loop's time
(0.66 with `target-cpu=native`); in `f64`, with half the lanes, it is about even. Solving stays
with `SparseMap::solve`: in conjugate gradients the vector arithmetic weighs as much as the
products, and a packed solve measured no faster ([performance.md](performance.md)).

```rust
# use gax::field::{Field, SparseMap};
# use gax::vga3d::{Scalar, Vector};
# let s = Scalar::<(), f32>::new;
# let ends = SparseMap::new(vec![s(-1.0), s(1.0), s(-1.0), s(1.0), s(-1.0), s(1.0)], vec![0, 0, 1, 1, 2, 2], vec![0, 1, 1, 2, 2, 3], (3, 4));
# let anchors = SparseMap::from_diagonal(&Field::from_fn(4, |_| s(1.0)));
# let stiffness = &(&(&ends.reverse() * &ends) + &anchors) * Vector::slot();
# let positions = Field::from_fn(4, |i| Vector::new(i as f32, 0.0, 0.0));
# #[cfg(feature = "batch")] {
let packed = stiffness.packed();
let forces = packed.of(&positions); // the same as stiffness.of(&positions), on lanes
let difference = &forces - &stiffness.of(&positions);
assert!(difference.dot(&difference) < 1e-10);
# }
```

## Derivatives with respect to a field

The derivative of a scalar function of a field keeps the sites in the step's slot, so every site
couples to every other. `gax::field::gradient` gives a field of linear forms `Scalar <- Vector`,
one per site, and `gax::field::hessian` adds the second derivative as a sparse field map of form
cells `Scalar <- (Vector, Vector)`. Blocks that come out exactly zero are not stored. The function
is written generic over the coefficient type, as for `gax::jet`. Solving the one against the
other is the coupled Newton step of the whole string:

```rust
# use gax::field::{Field, SparseMap};
# use gax::vga3d::{Scalar, Vector};
use gax::{ApproxEq, Real};

/// The springs' energy less the work of the loads, `½ Σ x·K x − Σ load·x`.
fn energy<T: Real>(x: &Field<Vector<(), T>>) -> T {
    let c = T::from_f64;
    let mut e = T::zero();
    for i in 0..x.len() {
        let anchor = x.site(i).scalar_product(x.site(i)).s();
        e = e + c(0.5) * anchor;
        if i + 1 < x.len() {
            let d = x.site(i + 1) - x.site(i);
            e = e + c(0.5) * d.scalar_product(d).s();
        }
        if i == 1 || i == 2 {
            e = e + x.site(i).e3(); // a unit load downward
        }
    }
    e
}

let rest = Field::<Vector<(), f64>>::zeros(4);
let (_, gradient, curvature) = gax::field::hessian(energy, &rest);
let step = -&curvature
    .map_cells(Scalar::as_map) // the forms' cells as maps, Vector <- Vector
    .solve(&gradient.map(|g| Vector::from_coeffs(g.c[0])));
// The displacements: the energy is quadratic.
assert!(step.site(1).abs_diff_eq(&Vector::new(0.0, 0.0, -2.0 / 3.0), 1e-15));
```

`hessian` evaluates the function once per pair of sites, `n (n + 1) / 2` times on jets of jets, and
`gradient` once per site. That suits small fields. An energy that is a sum of local terms, such as
the springs of a string or the elements of a mesh, has a sparse Hessian that the chain rule
assembles in one pass:

1. Let `D` be the sparse map from the field to the terms' arguments (`ends` here, the differences
   of neighbours).
2. Take `gax::jet::hessian` of each term at its argument (`ends * x`). That gives each term's
   gradient form and Hessian form.
3. The gradient is `~D * g`, a field of forms.
4. The Hessian is `~D * diag(H) * D`, with `diag(H)` the terms' Hessians as diagonal cells.

Each term's Hessian is a small dense form, and `D` keeps the coupling as sparse as the mesh. The
fields test (`tests/fields.rs`) does this for the string and matches numga's derivative exactly.

## Sites at compile time

When the number of sites is fixed, it can be part of the type. `Sites<K, N>` is the field of `K`
over `N` sites as a kind of its own (`gax::sites`, ADR-045 in the design record), with
`N · K::N` coefficients. Being a kind, it fills slots: a field map over four beads is an ordinary
map, `SiteField<Vector, 4, (Sites<Vector, 4>,)>`. `of` sums over the paired sites, composition
over the shared ones, and the dense solvers (`solve`, `inverse`, `det`, `eigh`, `svd`) see the
whole coupled system, here one `12 × 12` block matrix.

```rust
use gax::ApproxEq;
use gax::sites::{SiteField, Sites};
use gax::vga3d::{Bivector, Vector};

type Beads = SiteField<Vector, 4>; // coefficients `f64` unless given
let w = [[2.0, -1.0, 0.0, 0.0], [-1.0, 3.0, -1.0, 0.0], [0.0, -1.0, 3.0, -1.0], [0.0, 0.0, -1.0, 2.0]];
// The block from bead `j` to bead `i` is a map `Vector <- Vector`.
let stiffness: SiteField<Vector, 4, (Sites<Vector, 4>,)> =
    SiteField::from_blocks(|i, j| Vector::slot().gp(w[i][j]));
let pulls = Beads::from_sites([Vector::new(0.0, 0.0, -1.0); 4]);
let x = stiffness.solve(pulls);
assert!(stiffness.of(x).abs_diff_eq(&pulls, 1e-14));

// Products act site by site; a turn turns every bead.
let turn = Bivector::<(), f64>::new(0.0, 0.0, 0.3).exp();
let turned = turn >> x;
assert_eq!(turned.site(2), turn >> x.site(2));
```

The site count is checked at compile time: a field over four sites does not fit a slot of
`Sites<Vector, 3>`. Fixed fields are dense, and they are meant for a few sites; `from_field`,
`to_field` and `from_sparse` convert to and from the run-time fields and sparse maps above.

Being a kind, `Sites<K, N>` is also a set of directions for jets (`gax::jet`): `jet::gradient`
and `jet::hessian` of a scalar function of a `SiteField` give a form over the field,
`Scalar<(Sites<K, N>,)>`, and the coupled curvature, `Scalar<(Sites<K, N>, Sites<K, N>)>`, every
site against every other, so `-hessian.solve(gradient)` is the Newton step of all sites at once
(numga's `derivative` of a field function; the multiview port's coupled step over its free
cameras checks it). Second-order jets of many directions are large values: a debug build may need
a thread with a larger stack.

## Performance

On a string of 1024 sites with 3070 couplings, each its own PGA3D `Point <- Point` (`f32`), see
[performance.md](performance.md) for the timings of the scalar and the packed products against
the dense batch path (one map applied to as many values).

## What a field is not (yet)

* A sparse SVD, a non-symmetric sparse eigensolver, and iterative solves of saddle points
  (MINRES); block systems solve directly. For a few sites, the dense `svd` and
  `eig` of a fixed field map (`SiteField::from_sparse`) cover them.
