//! The direct solves on the tape (ADR-079): a map's `solve`, `SparseMap::solve_direct` and a
//! kept factorization's `solve` are one call each, with the derivative of the elimination
//! recorded operation by operation and of the forward jets within the bound of
//! docs/numerics.md, "Reverse mode"; singular maps; and the Hessian of an energy at a solved
//! equilibrium from the solve's factorization. (Exactly over `ℤ/p`: gax-core's unit tests.)

#![cfg(feature = "pga3d")]

use gax::Real;
use gax::field::{self, BlockMap, Field, SparseMap};
use gax::jet::{Dual, Jet};
use gax::pga3d::{Plane, Scalar};
use gax::tape::{self, Var};

/// A map on a site's planes with coefficients `T`.
type Cell<T> = Plane<(Plane,), T>;

/// A number of no particular structure, in `[-1, 1]`.
fn number(k: usize) -> f64 {
    ((k as f64 + 1.0) * 0.37).sin()
}

/// A field of `n` planes of no particular structure.
fn planes(n: usize, seed: usize) -> Field<Plane> {
    Field::from_fn(n, |i| {
        let c = |k: usize| number(seed + 4 * i + k);
        Plane::new(c(0), c(1), c(2), c(3))
    })
}

/// `scale · a ⊗ b + own · 1`: a map whose every entry is a product of two coefficients.
fn cell<T: Real>(a: Plane<(), T>, b: Plane<(), T>, scale: f64, own: f64) -> Cell<T> {
    Cell::from_coeffs(core::array::from_fn(|o| {
        core::array::from_fn(|k| {
            let entry = a.c[o] * b.c[k] * T::from_f64(scale);
            if o == k {
                entry + T::from_f64(own)
            } else {
                entry
            }
        })
    }))
}

/// A map over the sites of `x` that depends on it everywhere: each site's own block, its
/// couplings to the next site (not symmetric), and one across the chain.
fn response<T: Real>(x: &Field<Plane<(), T>>) -> SparseMap<Cell<T>> {
    response_with(x, 6.0)
}

/// [`response`] with the sites' own blocks `own` strong: the weaker, the larger its condition.
fn response_with<T: Real>(x: &Field<Plane<(), T>>, own: f64) -> SparseMap<Cell<T>> {
    let n = x.len();
    let mut triples = Vec::new();
    for i in 0..n {
        triples.push((i, i, cell(x.site(i), x.site(i), 1.0, own)));
        if i + 1 < n {
            triples.push((i, i + 1, cell(x.site(i), x.site(i + 1), 0.3, 0.0)));
            triples.push((i + 1, i, cell(x.site(i), x.site(i), -0.2, 0.1)));
        }
    }
    triples.push((0, n - 1, cell(x.site(n - 1), x.site(1), 0.25, 0.0)));
    SparseMap::from_triples(triples, (n, n))
}

/// A right-hand side that depends on `x` too.
fn sources<T: Real>(x: &Field<Plane<(), T>>) -> Field<Plane<(), T>> {
    let n = x.len();
    Field::from_fn(n, |i| {
        x.site((i + 1) % n) * T::from_f64(0.5)
            + Plane::new(1.0, -0.5, 0.25, 2.0).map_coefs(T::from_f64)
    })
}

/// A polynomial of a field and of the field `x`.
fn weighed<T: Real>(y: &Field<Plane<(), T>>, x: &Field<Plane<(), T>>) -> T {
    y.iter().zip(x.iter()).fold(T::zero(), |sum, (y, x)| {
        let squares = (0..4).fold(T::zero(), |s, k| {
            s + y.c[k] * y.c[k] * T::from_i64(k as i64 + 1)
        });
        sum + squares + y.c[0] * x.c[1]
    })
}

/// Through `solve_direct`.
fn settled<T: Real>(x: &Field<Plane<(), T>>) -> T {
    weighed(&response(x).solve_direct(&sources(x)), x)
}

/// Through a kept factorization: a recorded right-hand side, a solution as the next one's
/// right-hand side, and a constant one.
fn settled_thrice<T: Real>(x: &Field<Plane<(), T>>) -> T {
    let lu = response(x).factor().expect("a regular map");
    let first = lu.solve(&sources(x));
    let second = lu.solve(&first);
    let third = lu.solve(&Field::from_fn(x.len(), |i| {
        Plane::new(1.0, i as f64, -1.0, 0.5).map_coefs(T::from_f64)
    }));
    weighed(&first, x) + first.dot(&second) + weighed(&third, &second)
}

/// Through a block system's solve: the planes under two constraints that depend on `x`.
fn constrained<T: Real>(x: &Field<Plane<(), T>>) -> T {
    let n = x.len();
    let across = SparseMap::from_triples(
        (0..n).map(|i| {
            let column = Plane::<(Scalar,), T>::from_coeffs(x.site(i).c.map(|c| [c]));
            (i, i % 2, column)
        }),
        (n, 2),
    );
    let back = SparseMap::from_triples(
        (0..n).map(|i| {
            let row = Scalar::<(Plane,), T>::from_coeffs([x.site((i + 1) % n).c]);
            (i % 2, i, row)
        }),
        (2, n),
    );
    let amounts = Field::from_fn(2, |k| Scalar::new(x.site(k).c[2] + T::one()));
    let (y, forces) =
        BlockMap::saddle(response(x), across, back).solve_direct(&sources(x), &amounts);
    weighed(&y, x) + forces.site(0).s() * forces.site(1).s()
}

/// `‖A‖∞ ‖A⁻¹‖∞` of a map on planes, column by column.
fn condition(map: &SparseMap<Cell<f64>>) -> f64 {
    let n = map.shape().0;
    let lu = map.factor().expect("regular");
    let (mut rows, mut inverse_rows) = (vec![0.0f64; 4 * n], vec![0.0f64; 4 * n]);
    for column in 0..4 * n {
        let unit = Field::from_fn(n, |i| {
            Plane::from_coeffs(core::array::from_fn(|k| f64::from(4 * i + k == column)))
        });
        let (image, solved) = (map.of(&unit), lu.solve(&unit));
        for i in 0..n {
            for k in 0..4 {
                rows[4 * i + k] += image.site(i).c[k].abs();
                inverse_rows[4 * i + k] += solved.site(i).c[k].abs();
            }
        }
    }
    let largest = |sums: &[f64]| sums.iter().fold(0.0f64, |m, &s| m.max(s));
    largest(&rows) * largest(&inverse_rows)
}

/// `f` on the tape with its solves recorded operation by operation.
fn by_operations<R>(f: impl FnOnce() -> R) -> R {
    let rules = tape::set_rules(false);
    let result = f();
    tape::set_rules(rules);
    result
}

/// The largest coefficient of a field of forms.
fn largest(g: &Field<Scalar<(Plane,)>>) -> f64 {
    g.iter()
        .flat_map(|g| g.c[0])
        .fold(0.0f64, |m, c| m.max(c.abs()))
}

/// The largest difference of two fields of forms.
fn apart(a: &Field<Scalar<(Plane,)>>, b: &Field<Scalar<(Plane,)>>) -> f64 {
    largest(&(a - b))
}

/// The gradient of `$f` at `$x` on the tape by the solves' rules, with them recorded
/// operation by operation, and by the forward jets, as the largest difference of the first
/// from the other two and the largest derivative; after checking that the value has the jets'
/// bits either way and that the rules' calls take fewer entries.
macro_rules! gradients {
    ($f:expr, $x:expr) => {{
        let (value, slope) = field::gradient($f, $x);
        let entries = tape::usage::<f64>().operations;
        let (v2, elimination) = by_operations(|| field::gradient($f, $x));
        assert!(entries < tape::usage::<f64>().operations);
        let (v3, jets) = field::gradient_forward($f, $x);
        assert_eq!(value.to_bits(), v2.to_bits());
        assert_eq!(value.to_bits(), v3.to_bits());
        let size = largest(&jets);
        assert!(size > 1e-2);
        (apart(&slope, &jets).max(apart(&slope, &elimination)), size)
    }};
}

/// Law T in floats, through the sparse solves: `solve_direct`, and a kept factorization with
/// three right-hand sides. The gradient is within `64 n ε κ` of the largest derivative from
/// the jets' and from the recorded elimination's, `n` the unknowns and `κ = ‖A‖∞ ‖A⁻¹‖∞`.
#[test]
fn sparse_solves_within_the_bound_in_floats() {
    let mut worst = 0.0f64;
    for (round, n) in [3usize, 6, 12, 20].into_iter().enumerate() {
        let x = planes(n, 31 * round);
        let condition = condition(&response(&x));
        for (error, size) in [gradients!(settled, &x), gradients!(settled_thrice, &x)] {
            let unit = f64::EPSILON * condition * size;
            assert!(
                error <= 64.0 * (4 * n) as f64 * unit,
                "{error:e} over {unit:e}"
            );
            worst = worst.max(error / unit);
        }
    }
    // What is seen is far inside the bound: a few ε κ, whatever the size.
    assert!(worst > 0.0 && worst < 8.0, "{worst}");
}

/// Through the solve of a dense map `a ⊗ b + own`, which nears a map of rank one as `own`
/// falls.
fn pinched<T: Real>(x: &Field<Plane<(), T>>, own: f64) -> T {
    let y = cell(x.site(0), x.site(1), 1.0, own).solve(x.site(2));
    (0..4).fold(y.c[0] * x.site(3).c[0], |s, k| s + y.c[k] * y.c[k])
}

/// The same bound on maps of growing condition: a sparse map whose own blocks weaken, and a
/// dense one, `a ⊗ b + own`, that nears a map of rank one.
#[test]
fn ill_conditioned_solves_within_the_bound() {
    let x = planes(8, 3);
    let mut worst = 0.0f64;
    let mut conditions = Vec::new();
    let strengths = [1.0, 0.3, 0.1, 0.05, 0.03, 0.02];
    for (weak, own) in strengths
        .into_iter()
        .zip([1.0, 0.1, 1e-2, 1e-3, 1e-4, 1e-6])
    {
        let sparse = condition(&response_with(&x, weak));
        let (error, size) = gradients!(
            |x| weighed(&response_with(x, weak).solve_direct(&sources(x)), x),
            &x
        );
        let unit = f64::EPSILON * sparse * size;
        assert!(
            error <= 64.0 * 32.0 * unit,
            "{own}: {error:e} over {unit:e}"
        );
        worst = worst.max(error / unit);

        let map = cell(x.site(0), x.site(1), 1.0, own);
        let norm = |m: Cell<f64>| {
            m.c.iter()
                .map(|row| row.iter().fold(0.0, |s, c| s + c.abs()))
                .fold(0.0f64, f64::max)
        };
        let dense = norm(map) * norm(map.inverse());
        let (error, size) = gradients!(|x| pinched(x, own), &x);
        let unit = f64::EPSILON * dense * size;
        assert!(error <= 64.0 * 4.0 * unit, "{own}: {error:e} over {unit:e}");
        worst = worst.max(error / unit);
        conditions.push((sparse, dense));
    }
    assert!(
        conditions
            .iter()
            .all(|&(sparse, dense)| sparse < 1e12 && dense < 1e12)
    );
    assert!(conditions.iter().any(|&(sparse, _)| sparse > 1e4));
    assert!(conditions.iter().any(|&(_, dense)| dense > 1e6));
    assert!(worst > 0.0 && worst < 8.0, "{worst}");
}

/// Through a block system's factorization: the same call, within rounding.
#[test]
fn a_block_solve_in_floats() {
    for n in [3usize, 8] {
        let x = planes(n, 41 * n);
        let (error, size) = gradients!(constrained, &x);
        assert!(error <= 1e-11 * size, "{error:e} of {size:e}");
    }
}

/// The entries of one sparse solve on the tape: its inputs, the map's and the right-hand
/// side's arithmetic, and one call of `4 n` outputs. The factors are beside them.
#[test]
fn a_sparse_solve_is_one_call() {
    let n = 12;
    let x = planes(n, 5);
    let without = |x: &Field<Plane<(), Var<f64>>>| {
        let (map, b) = (response(x), sources(x));
        let sum = map
            .couplings()
            .fold(Var::from(0.0), |s, (_, _, c)| s + c.c[0][0]);
        sum + b.site(0).c[0]
    };
    let _ = field::gradient(without, &x);
    let around = tape::usage::<f64>();
    let with = |x: &Field<Plane<(), Var<f64>>>| {
        let (map, b) = (response(x), sources(x));
        let sum = map
            .couplings()
            .fold(Var::from(0.0), |s, (_, _, c)| s + c.c[0][0]);
        sum + b.site(0).c[0] + map.solve_direct(&b).site(0).c[0]
    };
    let _ = field::gradient(with, &x);
    let solved = tape::usage::<f64>();
    // The outputs, the call's entry, and the sum's one more operation.
    assert_eq!(solved.operations, around.operations + 4 * n + 1 + 1);
    // Beside the entries: the factors and the map's entries, as numbers and as places.
    assert!(solved.bytes > around.bytes + 32 * (4 * n + 2));
    // Operation by operation the elimination alone takes 6609 entries here, for the call's 50.
    let _ = by_operations(|| field::gradient(with, &x));
    assert!(tape::usage::<f64>().operations > solved.operations + 100 * (4 * n + 2));
}

/// A dense map of planes from the first four sites, whose first pivot is often off the
/// diagonal.
fn dense<T: Real>(x: &Field<Plane<(), T>>) -> Cell<T> {
    Cell::from_coeffs(core::array::from_fn(|o| {
        core::array::from_fn(|k| {
            let entry = x.site(o).c[k] * x.site(k).c[o] + x.site(o).c[k] * T::from_f64(0.5);
            if o == k && o > 0 {
                entry + T::from_f64(2.0)
            } else {
                entry
            }
        })
    }))
}

/// Through a map's `solve` against a map (four right-hand sides by one factorization) and
/// against a plane, and through `try_solve`.
fn solved_densely<T: Real>(x: &Field<Plane<(), T>>) -> T {
    let map = dense(x);
    let columns: Cell<T> = map.solve(cell(x.site(4), x.site(5), 1.0, 1.0));
    let one = map.solve(x.site(4));
    let other = map.try_solve(x.site(5) + one).expect("a regular map");
    let squares = columns
        .c
        .iter()
        .flatten()
        .zip(1..)
        .fold(T::zero(), |s, (&c, k)| s + c * c * T::from_i64(k));
    squares + (0..4).fold(T::zero(), |s, k| s + one.c[k] * other.c[(k + 1) % 4])
}

/// Law T in floats, through a map's `solve` and `try_solve`: the jets' bits, six calls, and
/// the gradient within `64 n ε κ` of the largest derivative.
#[test]
fn dense_solves_within_the_bound_in_floats() {
    let mut worst = 0.0f64;
    for round in 0..40 {
        let x = planes(6, 17 * round + 3);
        let map = dense(&x);
        let Some(inverse) = map.try_inverse() else {
            continue;
        };
        let norm = |m: Cell<f64>| {
            m.c.iter()
                .map(|row| row.iter().fold(0.0, |s, c| s + c.abs()))
                .fold(0.0f64, f64::max)
        };
        let condition = norm(map) * norm(inverse);
        if condition > 1e6 {
            continue;
        }
        let (value, slope) = field::gradient(solved_densely, &x);
        let entries = tape::usage::<f64>().operations;
        let (v2, elimination) = by_operations(|| field::gradient(solved_densely, &x));
        // Six solves of four unknowns by three factorizations: 30 entries with the rule.
        assert!(entries + 60 < tape::usage::<f64>().operations);
        let (v3, jets) = field::gradient_forward(solved_densely, &x);
        assert_eq!(value.to_bits(), v2.to_bits());
        assert_eq!(value.to_bits(), v3.to_bits());
        let unit = f64::EPSILON * condition * largest(&jets);
        let error = apart(&slope, &jets).max(apart(&slope, &elimination));
        assert!(
            error <= 64.0 * 4.0 * unit,
            "{round}: {error:e} over {unit:e}"
        );
        worst = worst.max(error / unit);
    }
    assert!(worst > 0.0 && worst < 8.0, "{worst}");
}

/// Second derivatives through the rule: the Hessian by columns and the Hessian on a step are
/// the jets of jets' through the elimination, within rounding.
#[test]
fn second_derivatives_through_a_solve() {
    let x = planes(5, 11);
    let (value, slope, curvature) = field::hessian(settled, &x);
    let (v2, g2, forward) = field::hessian_forward(settled, &x);
    assert!((value - v2).abs() <= 1e-14 * v2.abs());
    assert!(apart(&slope, &g2) <= 1e-13 * largest(&g2));
    assert_eq!(curvature.couplings_len(), forward.couplings_len());
    let size = forward
        .couplings()
        .flat_map(|(_, _, cell)| cell.c[0].into_iter().flatten())
        .fold(0.0f64, |m, c| m.max(c.abs()));
    assert!(size > 1e-2);
    for ((i, j, cell), (i2, j2, want)) in curvature.couplings().zip(forward.couplings()) {
        assert_eq!((i, j), (i2, j2));
        for (a, b) in cell.c[0].iter().flatten().zip(want.c[0].iter().flatten()) {
            assert!((a - b).abs() <= 1e-12 * size, "{a} and {b}");
        }
    }
    let v = planes(5, 77);
    let (_, _, bent) = field::hvp(settled, &x, &v);
    let (_, _, recorded) = by_operations(|| field::hvp(settled, &x, &v));
    assert!(apart(&bent, &recorded) <= 1e-12 * largest(&recorded));
}

/// A singular sparse map is `None` from `try_solve_direct` and an error from `factor`, on the
/// tape as in floats, with the rule and without: the derivative is that of the branch taken.
#[test]
fn a_singular_sparse_map_is_reported() {
    fn stuck<T: Real>(x: &Field<Plane<(), T>>) -> T {
        // Every cell the same: the second pivot is exactly zero.
        let a = x.site(0).c[0] * x.site(0).c[0] + T::one();
        let cell = Scalar::new(a) * Scalar::slot();
        let map = SparseMap::from_triples(
            [(0, 0, cell), (0, 1, cell), (1, 0, cell), (1, 1, cell)],
            (2, 2),
        );
        let ones = Field::from_fn(2, |_| Scalar::new(T::one()));
        assert!(map.factor().is_err());
        match map.try_solve_direct(&ones) {
            Some(y) => y.site(0).s(),
            None => x.site(1).c[2] * x.site(1).c[2],
        }
    }
    let x = planes(2, 9);
    let want = x.site(1).c[2];
    for rules in [true, false] {
        let before = tape::set_rules(rules);
        let (value, slope) = field::gradient(stuck, &x);
        tape::set_rules(before);
        assert_eq!(value, want * want);
        assert_eq!(slope.site(0).c[0], [0.0; 4]);
        assert_eq!(slope.site(1).c[0], [0.0, 0.0, 2.0 * want, 0.0]);
    }
    assert_eq!(stuck(&x), want * want);
}

/// `solve_direct` of a singular map panics on the tape as it does in floats.
#[test]
#[should_panic(expected = "the field map is singular")]
fn a_singular_sparse_solve_panics_on_the_tape() {
    let x = planes(2, 9);
    let _ = field::gradient(
        |x: &Field<Plane<(), Var<f64>>>| {
            let cell = Scalar::new(x.site(0).c[0]) * Scalar::slot();
            let map = SparseMap::from_triples(
                [(0, 0, cell), (0, 1, cell), (1, 0, cell), (1, 1, cell)],
                (2, 2),
            );
            let ones = Field::from_fn(2, |_| Scalar::new(Var::from(1.0)));
            map.solve_direct(&ones).site(0).s()
        },
        &x,
    );
}

/// A singular dense map: `try_solve` is `None` on the tape as in floats, and `solve` gives
/// the non-finite value it gives in floats with derivatives along the map's entries that are
/// not finite either: never a finite number that is not the derivative.
#[test]
fn a_singular_dense_map_is_reported() {
    fn flat<T: Real>(x: &Field<Plane<(), T>>) -> T {
        // Every row the same.
        let map = Cell::<T>::from_coeffs(core::array::from_fn(|_| x.site(0).c));
        assert!(map.try_solve(x.site(1)).is_none());
        let y = map.solve(x.site(1));
        y.c[0] + y.c[3] + x.site(1).c[2] * x.site(1).c[2]
    }
    let x = planes(2, 23);
    assert!(!flat(&x).is_finite());
    for rules in [true, false] {
        let before = tape::set_rules(rules);
        let (value, slope) = field::gradient(flat, &x);
        tape::set_rules(before);
        assert!(!value.is_finite());
        assert!(
            slope.site(0).c[0].iter().all(|d| !d.is_finite()),
            "{slope:?}"
        );
    }
}

/// An energy of the planes `x` and of inner planes `p`, `½ p·R(x) p − p·e(x) + G(x)`, with a
/// symmetric response `R`.
mod equilibrium {
    use super::*;

    pub fn response<T: Real>(x: &Field<Plane<(), T>>) -> SparseMap<Cell<T>> {
        let n = x.len();
        let mut triples = Vec::new();
        for i in 0..n {
            triples.push((i, i, cell(x.site(i), x.site(i), 1.0, 5.0)));
            for j in [i + 1, i + 3] {
                if j < n {
                    triples.push((i, j, cell(x.site(i), x.site(j), 0.4, 0.0)));
                    triples.push((j, i, cell(x.site(j), x.site(i), 0.4, 0.0)));
                }
            }
        }
        SparseMap::from_triples(triples, (n, n))
    }

    pub fn outside<T: Real>(x: &Field<Plane<(), T>>) -> T {
        x.sites().windows(2).fold(T::zero(), |sum, w| {
            let d = w[1] - w[0];
            sum + d.c[0] * d.c[1] * w[0].c[2] + d.c[3] * d.c[3]
        })
    }

    /// `F(x, p)`.
    pub fn held<T: Real>(x: &Field<Plane<(), T>>, p: &Field<Plane<(), T>>) -> T {
        p.dot(&response(x).of(p)) * T::from_f64(0.5) - p.dot(&sources(x)) + outside(x)
    }

    /// `E(x) = F(x, p(x))`, through the solve.
    pub fn settled<T: Real>(x: &Field<Plane<(), T>>) -> T {
        held(x, &response(x).solve_direct(&sources(x)))
    }
}

/// The Hessian of an energy at a solved equilibrium, from the solve's factorization, is the
/// Hessian of the energy through the solve: the jets of jets' and the tape's by its rule,
/// within rounding; symmetric to the last bit; and the gradient there is the one with the
/// inner unknowns held.
#[test]
fn the_hessian_at_an_equilibrium() {
    use equilibrium::{held, response, settled};
    for n in [1usize, 4, 7] {
        let x = planes(n, 13 * n);
        let lu = response(&x).factor().expect("regular");
        let p = lu.solve(&sources(&x));
        let lift = |p: &Field<Plane>| p.map(|p| p.map_coefs(Jet::constant));
        let on_tape = |p: &Field<Plane>| p.map(|p| p.map_coefs(|c| Var::from(Dual::constant(c))));
        let (_, slope, explicit) = field::hessian(|x| held(x, &on_tape(&p)), &x);
        let curvature = field::hessian_at_equilibrium(
            &explicit,
            &lu,
            |x| &response(x).of(&lift(&p)) - &sources(x),
            &x,
        );
        let (_, through, forward) = field::hessian_forward(settled, &x);
        let (_, _, by_rule) = field::hessian(settled, &x);
        assert!(apart(&slope, &through) <= 1e-13 * largest(&through));
        // Cell by cell, the stored couplings summed where they meet.
        let dense = |map: &SparseMap<Scalar<(Plane, Plane)>>| {
            let mut all = vec![[[0.0f64; 4]; 4]; n * n];
            for (i, j, cell) in map.couplings() {
                for a in 0..4 {
                    for b in 0..4 {
                        all[i * n + j][a][b] += cell.c[0][a][b];
                    }
                }
            }
            all
        };
        let (ours, jets, taped) = (dense(&curvature), dense(&forward), dense(&by_rule));
        let size = jets
            .iter()
            .flatten()
            .flatten()
            .fold(0.0f64, |m, c| m.max(c.abs()));
        assert!(size > 1e-2);
        for i in 0..n {
            for j in 0..n {
                for a in 0..4 {
                    for b in 0..4 {
                        let (h, want) = (ours[i * n + j][a][b], jets[i * n + j][a][b]);
                        assert!((h - want).abs() <= 1e-12 * size, "{h} and {want}");
                        assert!((h - taped[i * n + j][a][b]).abs() <= 1e-12 * size);
                        assert_eq!(h.to_bits(), ours[j * n + i][b][a].to_bits());
                    }
                }
            }
        }
        // The softening is there: without it the explicit part alone is another map.
        let alone = dense(&explicit);
        assert!(
            ours.iter()
                .zip(&alone)
                .any(|(a, b)| (a[0][0] - b[0][0]).abs() > 1e-3 * size)
        );
    }
}
