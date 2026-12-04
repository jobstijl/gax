//! Derivatives of sums of local terms, assembled (`gax::field::gradient_of_sum`,
//! `hessian_of_sum`, `jacobian_of_terms`; ADR-067): equal to the general `field::gradient_forward`
//! and `field::hessian_forward`, exactly over the prime field for polynomial energies and within rounding
//! in floats; terms that read a site twice, empty fields, bands, and the stack of an
//! unoptimized build.

#![cfg(feature = "vga3d")]

use gax::field::{
    self, Field, SparseMap, gradient_of_sum, hessian_of_sum, hessian_of_sum_by_columns,
    jacobian_of_terms,
};
use gax::fp::Fp;
use gax::jet::Dual;
use gax::vga3d::{Scalar, Vector};
use gax::{ApproxEq, Coef, Real};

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

    fn field(&mut self, n: usize) -> Field<Vector<(), Fp>> {
        Field::from_fn(n, |_| Vector::new(self.next(), self.next(), self.next()))
    }
}

/// A number of no particular structure, in `[-1, 1]`.
fn number(k: usize) -> f64 {
    ((k as f64 + 1.0) * 0.37).sin()
}

fn floats(n: usize) -> Field<Vector> {
    Field::from_fn(n, |i| {
        Vector::new(
            i as f64 + 0.3 * number(3 * i),
            number(3 * i + 1),
            number(3 * i + 2),
        )
    })
}

/// `Σ cₖ²`, for any coefficients.
fn square<T: Coef>(v: Vector<(), T>) -> T {
    v.c.iter().fold(T::zero(), |s, &x| s + x * x)
}

/// A polynomial term of two sites, of degree four, not symmetric in them.
fn quartic<T: Coef>(a: Vector<(), T>, b: Vector<(), T>) -> T {
    let d = b - a;
    let q = square(d);
    q * q + a.c[0] * b.c[1] * d.c[2] + T::from_i64(3) * a.c[1]
}

/// A spring of rest length 0.7: a term with a square root.
fn spring<T: Real>(a: Vector<(), T>, b: Vector<(), T>) -> T {
    let stretch = (b - a).norm() - T::from_f64(0.7);
    stretch * stretch * T::from_f64(12.5) + a.c[2] * T::from_f64(0.981)
}

/// The sum of a term over its pairs of sites, as one function of the field.
fn total<T: Coef>(
    x: &Field<Vector<(), T>>,
    pairs: &[[usize; 2]],
    term: impl Fn(Vector<(), T>, Vector<(), T>) -> T,
) -> T {
    pairs
        .iter()
        .fold(T::zero(), |e, &[a, b]| e + term(x.site(a), x.site(b)))
}

/// A field map of forms `Scalar <- (Vector, Vector)` as dense blocks, `[row][col][a][b]`,
/// repeated couplings added.
fn dense<T: Coef>(m: &SparseMap<Scalar<(Vector, Vector), T>>) -> Vec<T> {
    let (rows, cols) = m.shape();
    let mut out = vec![T::zero(); rows * cols * 9];
    for (i, j, cell) in m.couplings() {
        for a in 0..3 {
            for b in 0..3 {
                let at = &mut out[((i * cols + j) * 3 + a) * 3 + b];
                *at = *at + cell.c[0][a][b];
            }
        }
    }
    out
}

/// A ring, a chord, a pair given twice and a term that reads one site twice.
const PAIRS: [[usize; 2]; 9] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 0],
    [1, 4],
    [0, 1],
    [2, 2],
];

/// The assembled gradient and Hessian are the general ones, exactly, for a polynomial
/// energy over the prime field; by columns too.
#[test]
fn equal_to_the_general_derivatives_exactly() {
    let mut rng = FieldRng(0x5015);
    for _ in 0..8 {
        let x = rng.field(6);
        let (value, slope, curvature) =
            field::hessian_forward(|x: &Field<_>| total(x, &PAIRS, quartic), &x);
        let (v1, g1) = gradient_of_sum(&PAIRS, |_, [a, b]| quartic(a, b), &x);
        assert_eq!((v1, &g1), (value, &slope));
        assert_eq!(
            field::gradient_forward(|x: &Field<_>| total(x, &PAIRS, quartic), &x),
            (value, slope.clone())
        );
        let (v2, g2, h2) = hessian_of_sum(&PAIRS, |_, [a, b]| quartic(a, b), &x);
        assert_eq!((v2, &g2), (value, &slope));
        assert_eq!(dense(&h2), dense(&curvature));
        let (v3, g3, h3) = hessian_of_sum_by_columns(&PAIRS, |_, [a, b]| quartic(a, b), &x);
        assert_eq!((v3, &g3), (value, &slope));
        assert_eq!(h3, h2);
    }
}

/// The Hessian's cells are the pairs of sites that share a term, once each, whatever the
/// values.
#[test]
fn the_sparsity_is_the_terms() {
    let x = FieldRng(7).field(6);
    let (_, _, h) = hessian_of_sum(&PAIRS, |_, [a, b]| quartic(a, b), &x);
    let mut cells: Vec<(usize, usize)> = h.couplings().map(|(i, j, _)| (i, j)).collect();
    let mut want: Vec<(usize, usize)> = PAIRS
        .iter()
        .flat_map(|&[a, b]| [(a, a), (a, b), (b, a), (b, b)])
        .collect();
    want.sort_unstable();
    want.dedup();
    cells.sort_unstable();
    assert_eq!(cells, want);
    // At the zero field the blocks vanish and the cells stay.
    let zero = Field::<Vector<(), Fp>>::zeros(6);
    let (_, _, flat) = hessian_of_sum(&PAIRS, |_, [a, b]| square(b - a), &zero);
    assert_eq!(flat.couplings_len(), want.len());
}

/// In floats the two agree within rounding: the terms' sums are taken in another order.
#[test]
fn equal_to_the_general_derivatives_within_rounding() {
    let x = floats(7);
    let pairs: Vec<[usize; 2]> = (0..6).map(|i| [i, i + 1]).collect();
    let (value, slope, curvature) =
        field::hessian_forward(|x: &Field<_>| total(x, &pairs, spring), &x);
    let (v, g, h) = hessian_of_sum(&pairs, |_, [a, b]| spring(a, b), &x);
    let (vc, gc, hc) = hessian_of_sum_by_columns(&pairs, |_, [a, b]| spring(a, b), &x);
    let (vg, gg) = gradient_of_sum(&pairs, |_, [a, b]| spring(a, b), &x);
    let close = |a: f64, b: f64, scale: f64| (a - b).abs() <= 64.0 * f64::EPSILON * scale;
    for value_of in [v, vc, vg] {
        assert!(close(value_of, value, value.abs()));
    }
    let size = slope
        .iter()
        .flat_map(|s| s.c[0])
        .fold(0.0f64, |m, c| m.max(c.abs()));
    for got in [&g, &gc, &gg] {
        for (a, b) in got.iter().zip(slope.iter()) {
            assert!(
                a.abs_diff_eq(&b, 64.0 * f64::EPSILON * size),
                "{a:?} vs {b:?}"
            );
        }
    }
    let want = dense(&curvature);
    let size = want.iter().fold(0.0f64, |m, c| m.max(c.abs()));
    for got in [&h, &hc] {
        for (a, b) in dense(got).iter().zip(&want) {
            assert!(close(*a, *b, size), "{a} vs {b}");
        }
    }
}

/// A term may read a site twice: its derivatives along both readings add.
#[test]
fn a_term_that_reads_a_site_twice() {
    fn doubled<T: Coef>(x: &Field<Vector<(), T>>) -> T {
        x.iter().fold(T::zero(), |e, v| e + square(v) + square(v))
    }
    let x = FieldRng(11).field(3);
    let twice = [[0, 0], [1, 1], [2, 2]];
    let dot = |a: Vector<(), _>, b: Vector<(), _>| square(a + b) - square(a) - square(b);
    let (value, slope, curvature) = field::hessian_forward(doubled, &x);
    let (v, g, h) = hessian_of_sum(&twice, |_, [a, b]| dot(a, b), &x);
    assert_eq!((v, &g), (value, &slope));
    assert_eq!(dense(&h), dense(&curvature));
    assert_eq!(h.couplings_len(), 3); // one cell per site: the four readings merged
    for (site, form) in g.iter().enumerate() {
        assert_eq!(form.c[0], x.site(site).c.map(|c| Fp::from_i64(4) * c));
    }
}

/// No sites, no terms: zero, with nothing in it. Sites without terms have a zero gradient.
#[test]
fn empty_fields_and_empty_sums() {
    let none = Field::<Vector<(), f64>>::new(Vec::new());
    let no_terms: [[usize; 2]; 0] = [];
    let (v, g) = gradient_of_sum(&no_terms, |_, [a, b]| spring(a, b), &none);
    assert_eq!((v, g.len()), (0.0, 0));
    let (v, g, h) = hessian_of_sum(&no_terms, |_, [a, b]| spring(a, b), &none);
    assert_eq!(
        (v, g.len(), h.shape(), h.couplings_len()),
        (0.0, 0, (0, 0), 0)
    );
    let (r, j) = jacobian_of_terms(&no_terms, |_, [a, b]| Scalar::new(spring(a, b)), &none);
    assert_eq!((r.len(), j.shape()), (0, (0, 0)));

    let x = floats(3);
    let (v, g, h) = hessian_of_sum_by_columns(&no_terms, |_, [a, b]| spring(a, b), &x);
    assert_eq!((v, h.shape(), h.couplings_len()), (0.0, (3, 3), 0));
    assert!(g.iter().all(|form| form.c[0].iter().all(|&c| c == 0.0)));
    // A term of no sites is a constant: it adds to the value and to nothing else.
    let (v, g) = gradient_of_sum(
        &[[], []],
        |t, []: [Vector<(), _>; 0]| gax::jet::Jet::constant(1.5 + t as f64),
        &x,
    );
    assert_eq!(v, 4.0);
    assert!(g.iter().all(|form| form.c[0].iter().all(|&c| c == 0.0)));
}

/// The residuals of touching pairs (koebe's equations) and their Jacobian: against the
/// Jacobian written by hand, and against the directional derivative, exactly.
#[test]
fn the_jacobian_of_residuals() {
    let mut rng = FieldRng(0x0e0b);
    let x = rng.field(5);
    let pairs = [[0, 0], [1, 1], [0, 1], [1, 2], [2, 3], [3, 4], [4, 0]];
    let asked = |t: usize| Fp::from_i64(if t < 2 { 1 } else { -1 });
    let dot =
        |a: Vector<(), Fp>, b: Vector<(), Fp>| (0..3).fold(Fp::zero(), |s, k| s + a.c[k] * b.c[k]);
    let (residuals, jacobian) = jacobian_of_terms(
        &pairs,
        |t, [a, b]| {
            let product = (0..3).fold(
                Coef::zero(),
                |s: gax::field::TermJet<Vector<(), Fp>, 2>, k| s + a.c[k] * b.c[k],
            );
            Scalar::new(product - Coef::from_i64(if t < 2 { 1 } else { -1 }))
        },
        &x,
    );
    for (t, &[a, b]) in pairs.iter().enumerate() {
        assert_eq!(residuals.site(t).s(), dot(x.site(a), x.site(b)) - asked(t));
    }
    // By hand, as koebe writes it: each end's cell is the other end, as a form.
    let by_hand = SparseMap::from_columns(&pairs, x.len(), |r, end| {
        Scalar::<(Vector,), Fp>::from_coeffs([x.site(pairs[r][1 - end]).c])
    });
    assert_eq!(jacobian, by_hand);
    // Applied to a step, it is the residuals' first-order change.
    let step = rng.field(5);
    let change: Field<Scalar<(), Fp>> = jacobian.of(&step);
    for (t, &[a, b]) in pairs.iter().enumerate() {
        let lift = |s: usize| {
            Vector::<(), Dual<Fp, 1>>::from_coeffs(core::array::from_fn(|k| {
                Dual::new(x.site(s).c[k], [step.site(s).c[k]])
            }))
        };
        let (p, q) = (lift(a), lift(b));
        let along = (0..3).fold(Dual::<Fp, 1>::zero(), |s, k| s + p.c[k] * q.c[k]);
        assert_eq!(change.site(t).s(), along.du[0]);
    }
}

/// The terms are independent: bands of them, evaluated apart and added in order, give the
/// whole (exactly, over the prime field). A caller with threads spreads the bands.
#[test]
fn bands_of_terms_add_up() {
    let x = FieldRng(0xba9d).field(6);
    let (value, slope, curvature) = hessian_of_sum(&PAIRS, |_, [a, b]| quartic(a, b), &x);
    let (mut v, mut g) = (Fp::zero(), Field::zeros(6));
    let mut h = SparseMap::zeros((6, 6));
    for band in PAIRS.chunks(4) {
        let (bv, bg, bh) = hessian_of_sum(band, |_, [a, b]| quartic(a, b), &x);
        v = v + bv;
        g = &g + &bg;
        h = &h + &bh;
    }
    assert_eq!((v, &g), (value, &slope));
    assert_eq!(dense(&h), dense(&curvature));
}

#[test]
#[should_panic(expected = "term 1 reads site 9, outside the field's 3 sites")]
fn a_site_outside_the_field() {
    let x = floats(3);
    let _ = gradient_of_sum(&[[0, 1], [2, 9]], |_, [a, b]| spring(a, b), &x);
}

/// The area of a triangle and the angle of a hinge: terms of nine and of twelve directions.
fn area<T: Real>(a: Vector<(), T>, b: Vector<(), T>, c: Vector<(), T>) -> T {
    ((b - a) ^ (c - a)).norm()
}

fn hinge<T: Real>(a: Vector<(), T>, b: Vector<(), T>, c: Vector<(), T>, d: Vector<(), T>) -> T {
    let (left, right) = ((b - a) ^ (c - a), (d - a) ^ (b - a));
    let cosine = left.metric(right).s() / (left.norm() * right.norm());
    let bend = T::one() - cosine;
    bend * bend + area(a, b, c) * area(a, b, d)
}

/// Jets of jets of the largest terms `hessian_of_sum` accepts fit the 2 MB stack of a test
/// thread in an unoptimized build; a term of twenty-four directions goes by columns there.
#[test]
fn the_largest_terms_fit_a_test_thread() {
    let run = std::thread::Builder::new().stack_size(2 << 20).spawn(|| {
        let x = floats(8);
        let triangles = [[0, 1, 2], [1, 2, 3], [2, 3, 4]];
        let (_, _, h) = hessian_of_sum(&triangles, |_, [a, b, c]| area(a, b, c), &x);
        assert_eq!(h.shape(), (8, 8));
        let hinges = [[0, 1, 2, 3], [1, 2, 3, 4], [4, 5, 6, 7]];
        let (v, g, h) = hessian_of_sum(&hinges, |_, [a, b, c, d]| hinge(a, b, c, d), &x);
        let (vc, gc, hc) =
            hessian_of_sum_by_columns(&hinges, |_, [a, b, c, d]| hinge(a, b, c, d), &x);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-11 * (1.0 + a.abs());
        assert!(close(v, vc));
        assert!(
            g.iter()
                .zip(gc.iter())
                .all(|(p, q)| (0..3).all(|k| close(p.c[0][k], q.c[0][k])))
        );
        assert!(dense(&h).iter().zip(dense(&hc)).all(|(p, q)| close(*p, q)));
        // Eight sites in one term: twenty-four directions, by columns.
        let all = [[0, 1, 2, 3, 4, 5, 6, 7]];
        let (_, _, wide) = hessian_of_sum_by_columns(
            &all,
            |_, [a, b, c, d, e, f, g, h]| hinge(a, b, c, d) + hinge(e, f, g, h) + area(a, e, h),
            &x,
        );
        assert_eq!(wide.couplings_len(), 64);
    });
    run.expect("a thread").join().expect("within the stack");
}
