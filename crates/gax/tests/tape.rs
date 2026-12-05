//! Reverse-mode derivatives (`gax::tape`, ADR-068) against the forward jets, their oracle:
//! exactly over the prime field for polynomial functions, within the stated bound in floats,
//! function by function at the special points; nesting, threads, the capacity, `Strict`.

#![cfg(feature = "pga3d")]

use gax::field::{self, Field};
use gax::fp::Fp;
use gax::jet::{self, Dual, Jet};
use gax::pga3d::{Line, Motor, Plane, Point, Scalar};
use gax::strict::Strict;
use gax::tape::{self, Var};
use gax::{ApproxEq, Coef, Extensor, Real};

/// Uniform elements of `ℤ/p` (splitmix64).
struct FieldRng(u64);

impl FieldRng {
    fn next(&mut self) -> Fp {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Fp::new(z ^ (z >> 31))
    }

    fn value<M: Extensor<Slots = (), Coef = Fp>>(&mut self) -> M {
        M::from_coeffs(<M::Kind as gax::Kind>::arr_from_fn(|_| self.next()))
    }
}

/// A number of no particular structure, in `[-1, 1]`.
fn number(k: usize) -> f64 {
    ((k as f64 + 1.0) * 0.37).sin()
}

/// Where a motor, applied twice, puts a point: polynomial in the motor, of degree four.
fn carried<T: Coef>(m: Motor<(), T>, p: Point<(), T>) -> Point<(), T> {
    (m * m) >> (m >> p)
}

/// A polynomial scalar function of a motor, through products and sandwiches.
fn polynomial<T: Coef>(m: Motor<(), T>, p: Point<(), T>) -> T {
    let q = carried(m, p);
    let w = m * m.reverse();
    q.c.iter()
        .zip(1..)
        .fold(w.c[0] * m.c[3], |s, (&c, k)| s + c * c * T::from_i64(k))
}

/// The gradient, the Jacobian by rows, one pullback and the Hessian on a step are the jets',
/// exactly, over the prime field.
#[test]
fn exact_over_the_prime_field() {
    let mut rng = FieldRng(0x7a9e);
    for _ in 0..8 {
        let (m, p): (Motor<(), Fp>, Point<(), Fp>) = (rng.value(), rng.value());
        let reverse = tape::gradient(|m| polynomial(m, p.map_coefs(Var::from)), m);
        let forward = jet::gradient(|m| polynomial(m, p.map_coefs(Jet::constant)), m);
        assert_eq!(reverse, forward);

        let rows = tape::jacobian(|m| carried(m, p.map_coefs(Var::from)), m);
        let columns = jet::jacobian(|m| carried(m, p.map_coefs(Jet::constant)), m);
        assert_eq!(rows, columns);

        let w: Scalar<(Point,), Fp> = Scalar::from_coeffs([core::array::from_fn(|_| rng.next())]);
        let (value, pulled) = tape::pullback(|m| carried(m, p.map_coefs(Var::from)), m, w);
        assert_eq!(value, rows.0);
        for i in 0..8 {
            let want = (0..4).fold(Fp::zero(), |s, k| s + w.c[0][k] * rows.1.c[k][i]);
            assert_eq!(pulled.c[0][i], want);
        }

        let step: Motor<(), Fp> = rng.value();
        let (value, slope, bent) = tape::hvp(
            |m| polynomial(m, p.map_coefs(|c| Var::from(Dual::constant(c)))),
            m,
            step,
        );
        let (v2, g2, h2) = jet::hessian(
            |m| polynomial(m, p.map_coefs(|c| Jet::constant(Jet::constant(c)))),
            m,
        );
        assert_eq!((value, slope), (v2, g2));
        for a in 0..8 {
            let want = (0..8).fold(Fp::zero(), |s, b| s + h2.c[0][a][b] * step.c[b]);
            assert_eq!(bent.c[0][a], want);
        }
    }
}

/// A polynomial energy of a field of planes: neighbours coupled, and the ends to each other.
fn bending<T: Coef>(x: &Field<Plane<(), T>>) -> T {
    let square = |p: Plane<(), T>| p.c.iter().fold(T::zero(), |s, &c| s + c * c);
    let steps = x.sites().windows(2).fold(T::zero(), |e, w| {
        let d = square(w[1] - w[0]);
        e + d * d + w[0].c[1] * w[1].c[2]
    });
    steps + x.site(0).c[0] * x.site(x.len() - 1).c[3] * x.site(1).c[1]
}

/// The field gradient and the Hessian on a field of steps are the general forward ones,
/// exactly.
#[test]
fn fields_exactly() {
    let mut rng = FieldRng(0xf1e1d);
    let x: Field<Plane<(), Fp>> = Field::from_fn(5, |_| rng.value());
    let v: Field<Plane<(), Fp>> = Field::from_fn(5, |_| rng.value());
    let (value, slope, curvature) = field::hessian_forward(bending, &x);
    assert_eq!(field::gradient(bending, &x), (value, slope.clone()));
    // The Hessian by columns on the tape: the same map, cell for cell.
    assert_eq!(
        field::hessian(bending, &x),
        (value, slope.clone(), curvature.clone())
    );
    assert_eq!(field::try_gradient(bending, &x), Ok((value, slope.clone())));
    let (e, g, hv) = field::hvp(bending, &x, &v);
    assert_eq!((e, &g), (value, &slope));
    let mut want = [[Fp::zero(); 4]; 5];
    for (i, j, cell) in curvature.couplings() {
        for (sum, row) in want[i].iter_mut().zip(cell.c[0]) {
            *sum = row
                .iter()
                .zip(v.site(j).c)
                .fold(*sum, |s, (&h, step)| s + h * step);
        }
    }
    for (site, row) in want.iter().enumerate() {
        assert_eq!(hv.site(site).c[0], *row);
    }
    // No sites: the value, and nothing else.
    let none = Field::<Plane<(), f64>>::new(Vec::new());
    let (e, g) = field::gradient(|_: &Field<_>| Var::from(2.5), &none);
    assert_eq!((e, g.len()), (2.5, 0));
    let (e, g, h) = field::hessian(|_: &Field<_>| Var::from(Dual::from(2.5)), &none);
    assert_eq!((e, g.len(), h.couplings_len()), (2.5, 0, 0));
}

/// Through a sparse direct solve whose cells are zero at this field and not nearby: the
/// factorization skips exact zeros, and a recorded number that is zero is not one (as a jet
/// with a zero value and a derivative is not). The tape's gradient and Hessian are the
/// forward ones.
#[test]
fn through_a_solver_that_skips_zeros() {
    use gax::field::SparseMap;
    /// `Σ y` for `A(x) y = 1`, `A` a chain's map with the couplings `x_i · x_{i + 1}`.
    fn settled<T: Real>(x: &Field<Plane<(), T>>) -> T {
        let n = x.len();
        let cell = |v: T| Scalar::new(v) * Scalar::slot();
        let mut triples = Vec::new();
        for i in 0..n {
            let own = T::from_f64(3.0) + x.site(i).c[1] * x.site(i).c[1];
            triples.push((i, i, cell(own)));
            if i + 1 < n {
                let coupling = x.site(i).c[0] * x.site(i + 1).c[0];
                triples.push((i, i + 1, cell(coupling)));
                triples.push((i + 1, i, cell(coupling)));
            }
        }
        let map = SparseMap::from_triples(triples, (n, n));
        let ones = Field::from_fn(n, |_| Scalar::new(T::one()));
        let y = map.solve_direct(&ones);
        y.iter().fold(T::zero(), |sum, y| sum + y.s())
    }
    // Every other site's first coefficient is zero: every coupling is zero here.
    let x: Field<Plane> = Field::from_fn(6, |i| {
        let first = if i % 2 == 0 { 0.0 } else { number(i) };
        Plane::new(first, number(7 * i + 1), number(7 * i + 2), 0.5)
    });
    let (value, slope) = field::gradient(settled, &x);
    let (v2, forward) = field::gradient_forward(settled, &x);
    assert!((value - v2).abs() <= 1e-14);
    let size = forward
        .iter()
        .flat_map(|g| g.c[0])
        .fold(0.0f64, |m, c| m.max(c.abs()));
    assert!(size > 1e-3);
    for (a, b) in slope.iter().zip(forward.iter()) {
        assert!(a.abs_diff_eq(&b, 1e-13 * size));
    }
    let (_, _, curvature) = field::hessian(settled, &x);
    let (_, _, second) = field::hessian_forward(settled, &x);
    assert_eq!(curvature.couplings_len(), second.couplings_len());
    for ((_, _, cell), (_, _, want)) in curvature.couplings().zip(second.couplings()) {
        assert!(cell.abs_diff_eq(&want, 1e-12));
    }
    // That was the solve as one call with its rule (ADR-079), whose pass over the cells
    // reaches the ones that are zero here. Recorded operation by operation: the same.
    let rules = tape::set_rules(false);
    let (v3, recorded) = field::gradient(settled, &x);
    let (_, _, by_operations) = field::hessian(settled, &x);
    tape::set_rules(rules);
    assert_eq!(value.to_bits(), v3.to_bits());
    for (a, b) in slope.iter().zip(recorded.iter()) {
        assert!(a.abs_diff_eq(&b, 1e-13 * size));
    }
    assert_eq!(curvature.couplings_len(), by_operations.couplings_len());
    for ((_, _, cell), (_, _, want)) in curvature.couplings().zip(by_operations.couplings()) {
        assert!(cell.abs_diff_eq(&want, 1e-12));
    }
}

/// In floats the Hessian by columns is the forward one within rounding, with its blocks, and
/// symmetric to the last bit.
#[test]
fn the_hessian_by_columns_in_floats() {
    let x: Field<Plane> = Field::from_fn(6, |i| {
        Plane::new(
            number(4 * i),
            number(4 * i + 1),
            number(4 * i + 2),
            number(4 * i + 3),
        )
    });
    let (value, slope, curvature) = field::hessian(bending, &x);
    let (v2, g2, forward) = field::hessian_forward(bending, &x);
    assert!((value - v2).abs() <= 1e-14 * v2.abs());
    let size = g2
        .iter()
        .flat_map(|g| g.c[0])
        .fold(0.0f64, |m, c| m.max(c.abs()));
    for (a, b) in slope.iter().zip(g2.iter()) {
        assert!(a.abs_diff_eq(&b, 1e-13 * size));
    }
    assert_eq!(curvature.couplings_len(), forward.couplings_len());
    let largest = forward
        .couplings()
        .flat_map(|(_, _, cell)| cell.c[0].into_iter().flatten())
        .fold(0.0f64, |m, c| m.max(c.abs()));
    for ((i, j, cell), (i2, j2, want)) in curvature.couplings().zip(forward.couplings()) {
        assert_eq!((i, j), (i2, j2));
        assert!(cell.abs_diff_eq(&want, 1e-13 * largest));
        let mirror = curvature
            .couplings()
            .find(|&(r, c, _)| (r, c) == (j, i))
            .expect("the transposed block")
            .2;
        for a in 0..4 {
            for b in 0..4 {
                assert_eq!(cell.c[0][a][b].to_bits(), mirror.c[0][b][a].to_bits());
            }
        }
    }
}

/// A misfit through `exp`, sandwiches and a distance (a square root).
fn misfit<T: Real>(twist: Line<(), T>) -> T {
    let c = T::from_f64;
    let motor = twist.exp();
    (0..5).fold(T::zero(), |sum, k| {
        let k = f64::from(k);
        let p = Point::xyz(c(1.0 + 0.3 * k), c(0.2 * k), c(-0.5));
        let target = Point::xyz(c(0.8), c(1.0 - 0.1 * k), c(0.3 * k));
        sum + (motor >> p).distance(target)
    })
}

fn twist(k: usize) -> Line {
    Line::from_coeffs(core::array::from_fn(|i| 0.6 * number(7 * k + i)))
}

/// In floats: the same value as the jets, bit for bit, and a gradient within the bound of
/// docs/numerics.md, "Reverse mode": `4 (d + 2) ε` times the gradient of absolute values, for
/// `d` operations on the longest chain.
#[test]
fn within_the_bound_in_floats() {
    let mut worst = 0.0f64;
    for k in 0..200 {
        let at = twist(k);
        let (value, slope, sizes, depth) = tape::gradient_with_bound(misfit, at);
        let (v2, forward) = jet::gradient(misfit, at);
        assert_eq!(value.to_bits(), v2.to_bits());
        assert_eq!((value, slope), tape::gradient(misfit, at));
        assert!(depth > 20 && depth < 400, "{depth}");
        for i in 0..6 {
            let bound = 4.0 * (depth as f64 + 2.0) * f64::EPSILON * sizes.c[0][i];
            let error = (slope.c[0][i] - forward.c[0][i]).abs();
            assert!(error <= bound, "{k}, {i}: {error:e} over {bound:e}");
            if sizes.c[0][i] > 0.0 {
                worst = worst.max(error / (f64::EPSILON * sizes.c[0][i]));
            }
        }
    }
    // What is seen is far inside it: a few ε of the absolute sum, not hundreds.
    assert!(worst < 8.0, "{worst}");
}

/// The same number (a zero of either sign is zero), or NaN both.
#[allow(clippy::float_cmp)]
fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

const SPECIAL: [f64; 18] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -2.5,
    1e-300,
    -1e-300,
    1e300,
    f64::MAX,
    f64::MIN_POSITIVE,
    5e-324,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
    710.0,
    -745.5,
    core::f64::consts::PI,
];

/// Every function of one variable of `Real`: the tape's value and derivative are the jets',
/// to the last bit, at zeros, infinities and NaN too.
#[test]
fn the_real_functions_at_special_points() {
    macro_rules! each {
        ($($name:literal: $f:expr),* $(,)?) => {$(
            for x in SPECIAL {
                fn f<T: Real>(x: T) -> T {
                    #[allow(clippy::redundant_closure_call)]
                    ($f)(x)
                }
                let (value, slope) = tape::gradient_array(|[x]| f(x), [x]);
                let (v2, forward) = jet::gradient_array(|[x]| f(x), [x]);
                assert!(same(value, v2), "{} at {x}: value {value} vs {v2}", $name);
                assert!(
                    same(slope[0], forward[0]),
                    "{} at {x}: {} vs {}", $name, slope[0], forward[0]
                );
            }
        )*};
    }
    each! {
        "sqrt": |x: T| x.sqrt(),
        "recip": |x: T| x.recip(),
        "abs": |x: T| x.abs(),
        "sin": |x: T| x.sin(),
        "cos": |x: T| x.cos(),
        "sin of sin_cos": |x: T| x.sin_cos().0,
        "cos of sin_cos": |x: T| x.sin_cos().1,
        "sinh": |x: T| x.sinh(),
        "cosh": |x: T| x.cosh(),
        "ln": |x: T| x.ln(),
        "exp": |x: T| x.exp(),
        "neg": |x: T| -x,
        "square": |x: T| x * x,
        "max with a constant": |x: T| x.max(T::from_f64(0.75)),
        "min with a constant": |x: T| x.min(T::from_f64(0.75)),
        "epsilon": |x: T| x + T::epsilon(),
        "select": |x: T| T::select_lt(x, T::one(), x * x, T::from_i64(3) * x),
        "select on itself": |x: T| T::select_lt(x * x, x, x.exp(), x.cos()),
        "a constant over it": |x: T| T::from_f64(3.0) / x,
    }
}

/// The functions of two variables: equal to the jets at finite arguments (with a nonzero
/// divisor); at an infinite argument or a zero divisor a jet multiplies an infinite value by
/// the zero tangent of the other variable and gives NaN, where the tape gives the
/// derivative. Never a number where the jets have another.
#[test]
fn two_variables_at_special_points() {
    type Pair<T> = fn(T, T) -> T;
    fn both<T: Real>() -> [(&'static str, Pair<T>); 6] {
        [
            ("atan2", |y, x| y.atan2(x)),
            ("quotient", |a, b| a / b),
            ("product", |a, b| a * b),
            ("max", |a, b| a.max(b)),
            ("min", |a, b| a.min(b)),
            ("fused", |a, b| a.mul_add(b, a)),
        ]
    }
    for (k, (name, _)) in both::<f64>().iter().enumerate() {
        for a in SPECIAL {
            for b in SPECIAL {
                let (value, slope) = tape::gradient_array(|[a, b]| both()[k].1(a, b), [a, b]);
                let (v2, forward) = jet::gradient_array(|[a, b]| both()[k].1(a, b), [a, b]);
                assert!(same(value, v2), "{name}({a}, {b}): {value} vs {v2}");
                let plain = a.is_finite() && b.is_finite();
                let regular = match *name {
                    // A divisor whose reciprocal overflows is as good as zero.
                    "quotient" => plain && b.recip().is_finite() && value.is_finite(),
                    "atan2" => plain && (a != 0.0 || b != 0.0),
                    "max" | "min" => true,
                    _ => plain,
                };
                for i in 0..2 {
                    if regular {
                        assert!(
                            same(slope[i], forward[i]),
                            "{name}({a}, {b}), {i}: {} vs {}",
                            slope[i],
                            forward[i]
                        );
                    } else {
                        assert!(
                            same(slope[i], forward[i]) || forward[i].is_nan(),
                            "{name}({a}, {b}), {i}: {} vs {}",
                            slope[i],
                            forward[i]
                        );
                    }
                }
            }
        }
    }
    // The difference, pinned: 1 / 0 with respect to its numerator.
    let (_, slope) = tape::gradient_array(|[a, b]| a / b, [1.0f64, 0.0]);
    let (_, forward) = jet::gradient_array(|[a, b]| a / b, [1.0f64, 0.0]);
    assert_eq!(slope[0], f64::INFINITY);
    assert!(forward[0].is_nan());
    assert!(same(slope[1], forward[1]));
}

/// Where a derivative is infinite, each mode keeps an exact zero on its own side: a zero
/// adjoint on the tape, a zero tangent in a jet. They agree where both see the zero, and
/// differ in a NaN, never in a number, where only one does.
#[test]
fn infinite_derivatives_and_exact_zeros() {
    // cos √(x²) at 0, a rotation angle from its square: smooth, and both say 0.
    let smooth = |f: fn(f64) -> (f64, [f64; 1])| assert_eq!(f(0.0).1[0], 0.0);
    smooth(|x| tape::gradient_array(|[x]| (x * x).sqrt().cos(), [x]));
    smooth(|x| jet::gradient_array(|[x]| (x * x).sqrt().cos(), [x]));
    // √(x²) = |x| at 0, no derivative: the jet's tangent of x² is zero and stays zero; the
    // tape's adjoint of the root is one, and it reports the kink.
    let (_, forward) = jet::gradient_array(|[x]| (x * x).sqrt(), [0.0f64]);
    let (_, reverse) = tape::gradient_array(|[x]| (x * x).sqrt(), [0.0f64]);
    assert_eq!(forward[0], 0.0);
    assert!(reverse[0].is_nan());
    // b √c at b = c = 0, zero for every c: the tape's adjoint of the root is zero and stays
    // zero; the jet multiplies the root's infinite tangent by b.
    let (_, forward) = jet::gradient_array(|[b, c]| b * c.sqrt(), [0.0f64, 0.0]);
    let (_, reverse) = tape::gradient_array(|[b, c]| b * c.sqrt(), [0.0f64, 0.0]);
    assert_eq!(reverse, [0.0, 0.0]);
    assert_eq!(forward[0], 0.0);
    assert!(forward[1].is_nan());
}

/// `select_lt` passes its chosen operand on and records nothing, and `all_lt` compares the
/// values, as on jets: a function in pieces is differentiated piece by piece, one-sided at
/// the switch.
#[test]
fn selections_record_nothing() {
    fn pieces<T: Real>(x: T) -> T {
        let inner = T::select_lt(x, T::one(), x * x, T::from_i64(3) * x);
        if T::all_lt(x, T::from_f64(-1.0)) {
            inner - x
        } else {
            inner
        }
    }
    for x in [-2.0, -1.0, 0.5, 1.0, 1.5, f64::NAN] {
        let (value, slope) = tape::gradient_array(|[x]| pieces(x), [x]);
        let (v2, forward) = jet::gradient_array(|[x]| pieces(x), [x]);
        assert!(same(value, v2) && same(slope[0], forward[0]), "{x}");
    }
    assert_eq!(tape::gradient_array(|[x]| pieces(x), [1.0]).1, [3.0]);
    // One input and no operation: a selection, a minimum and a maximum write no entry.
    let _ = tape::gradient_array(|[x]| Real::select_lt(x, x, x, x).max(x).min(x), [0.5]);
    assert_eq!(tape::usage::<f64>().operations, 1);
}

/// `Strict` values stay strict on the tape: the sweep back adds products without fusing
/// them, on every target. Here a fused sum would keep `2⁻³⁰ − 2⁻⁶⁰`.
#[test]
fn strict_values_are_never_fused() {
    fn f<T: Real>(p: T, a: f64, k: f64) -> T {
        let first = p * T::from_f64(a);
        T::from_f64(k) * p.mul_add(T::from_f64(-1.0), first)
    }
    let tiny = f64::from_bits((1023 - 30) << 52); // 2⁻³⁰
    let (a, k) = (1.0 + tiny, 1.0 - tiny);
    let (value, slope) = tape::gradient_array(|[p]| f(p, a, k), [Strict(1.0f64)]);
    assert_eq!(value.0, k * tiny);
    assert_eq!(slope[0].0, tiny);
    // The jets sum the same products in another order: the same value, and a derivative
    // within rounding of the terms that cancel (each about one).
    let (v2, forward) = jet::gradient_array(|[p]| f(p, a, k), [Strict(1.0f64)]);
    assert_eq!(value, v2);
    assert!((slope[0].0 - forward[0].0).abs() <= 4.0 * f64::EPSILON);
    // With the `deterministic` feature, plain `f64` is strict as well.
    #[cfg(feature = "deterministic")]
    assert_eq!(tape::gradient_array(|[p]| f(p, a, k), [1.0f64]).1, [tiny]);
    // And a whole computation: the same bits as on `f64` values wherever nothing fuses.
    let at = twist(3);
    let (strict_value, strict_slope) = tape::gradient(misfit, Strict::wrap(at));
    let (jet_value, jet_slope) = jet::gradient(misfit, Strict::wrap(at));
    assert_eq!(strict_value, jet_value);
    for i in 0..6 {
        let (s, j) = (strict_slope.c[0][i].0, jet_slope.c[0][i].0);
        assert!((s - j).abs() <= 1e-13 * (1.0 + j.abs()));
    }
}

/// Second derivatives nest across the two modes, never within the tape: jets inside the
/// tape (reverse over forward) give the same Hessian on a step as `hvp` (forward over
/// reverse), and both the jets' Hessian.
#[test]
fn second_derivatives_nest_across_modes() {
    for k in 0..20 {
        let (at, step) = (twist(k), twist(k + 100));
        let (value, slope, bent) = tape::hvp(misfit, at, step);
        let (v2, g2, h2) = jet::hessian(misfit, at);
        assert!((value - v2).abs() <= 1e-14 * v2.abs());
        let (along, nested) = tape::gradient(
            |x: Line<(), Var<f64>>| {
                let lifted = Line::from_coeffs(core::array::from_fn(|i| {
                    Dual::new(x.c[i], [Var::from(step.c[i])])
                }));
                misfit::<Dual<Var<f64>, 1>>(lifted).du[0]
            },
            at,
        );
        let mut directional = 0.0;
        for a in 0..6 {
            let want = (0..6).fold(0.0, |s, b| s + h2.c[0][a][b] * step.c[b]);
            let scale = 1.0 + want.abs();
            assert!((bent.c[0][a] - want).abs() <= 1e-11 * scale, "{k}, {a}");
            assert!((nested.c[0][a] - want).abs() <= 1e-11 * scale, "{k}, {a}");
            assert!((slope.c[0][a] - g2.c[0][a]).abs() <= 1e-12 * (1.0 + g2.c[0][a].abs()));
            directional += g2.c[0][a] * step.c[a];
        }
        assert!((along - directional).abs() <= 1e-12 * (1.0 + directional.abs()));
    }
}

/// Every thread has its own tape: gradients taken on several threads at once are those
/// taken one after another, bit for bit.
#[test]
fn every_thread_has_its_own_tape() {
    let alone: Vec<_> = (0..8).map(|k| tape::gradient(misfit, twist(k))).collect();
    let together: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|k| {
                scope.spawn(move || {
                    (0..50)
                        .map(|_| tape::gradient(misfit, twist(k)))
                        .next_back()
                        .expect("fifty")
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|t| t.join().expect("a gradient"))
            .collect()
    });
    assert_eq!(alone, together);
}

/// A function that outgrows the tape's capacity is reported, with the capacity named, and
/// the tape works again afterwards.
#[test]
fn a_full_tape_is_an_error() {
    fn long<T: Real>(x: T, steps: usize) -> T {
        (0..steps).fold(x, |s, _| s * x + T::one())
    }
    tape::set_capacity::<f64>(40 * 100);
    let full = tape::try_gradient(
        |x: Scalar<(), Var<f64>>| long(x.s(), 1000),
        Scalar::new(0.5),
    );
    assert_eq!(
        full,
        Err(tape::TapeFull {
            capacity: 4000,
            operations: 100
        })
    );
    let message = full.unwrap_err().to_string();
    assert!(
        message.contains("capacity of 4000 bytes (100 operations)"),
        "{message}"
    );
    let panic = std::panic::catch_unwind(|| tape::gradient_array(|[x]| long(x, 1000), [0.5f64]));
    let panic = panic.expect_err("a full tape");
    let text = panic.downcast_ref::<String>().expect("a message");
    assert!(
        text.contains("the tape is full") && text.contains("4000 bytes"),
        "{text}"
    );
    // Inside the capacity it records, and with the default again the long one does.
    let (_, short) = tape::gradient_array(|[x]| long(x, 40), [0.5f64]);
    assert!(short[0].is_finite());
    tape::set_capacity::<f64>(tape::DEFAULT_CAPACITY);
    let (value, slope) = tape::gradient_array(|[x]| long(x, 1000), [0.5f64]);
    let (v2, forward) = jet::gradient_array(|[x]| long(x, 1000), [0.5f64]);
    assert_eq!(value, v2);
    assert!((slope[0] - forward[0]).abs() <= 1e-12 * forward[0].abs());
    // One input, and a product and a sum (fused into one entry or not) per step.
    let usage = tape::usage::<f64>();
    assert!(
        usage.operations > 1000 && usage.operations <= 2001,
        "{usage:?}"
    );
    assert_eq!(usage.bytes, 40 * usage.operations);
}
