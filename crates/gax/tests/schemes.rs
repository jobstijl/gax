//! Products by schemes of fewer multiplications (`schemes;`, ADR-065): the complex numbers in
//! 3 multiplications for 4, the quaternions in 8 for 16, the dual quaternions in 24 for 48.
//!
//! Each algebra is declared three times: as it is (every product a table of terms), with
//! `schemes;` (the scheme for the coefficient types whose multiplication is dear) and with
//! `schemes always;` (the scheme for every type). The checks, per kind:
//!
//! - the scheme is the product exactly where nothing rounds: on small integers in `f64` and
//!   `f32`, and at random points of `ℤ/p`, which makes the two the same polynomials (the
//!   generator has expanded the scheme into the table's polynomials already);
//! - `schemes;` leaves `f32` and `f64` the table, bit for bit, and gives a jet of jets the
//!   scheme of the quaternions and of the dual quaternions (the complex numbers' is taken by
//!   no type by its cost);
//! - open slots: the maps `a * X`, `X * b` and `X * Y` applied to values;
//! - the same bits on a scalar, in every lane and with `Strict` coefficients (with `batch`).
//!
//! And once: the rounding of the three schemes in `f32` against the bounds of the generator's
//! programs, and the scheme traced with symbolic coefficients (with `trace`).

#![cfg(feature = "macros")]
// Exact comparisons of floats are the point of the exact and of the lane checks.
#![allow(clippy::float_cmp)]

#[path = "support/rng.rs"]
mod rng;
use rng::{Draw, rng};

#[path = "exact/mod.rs"]
mod exact;

use gax::jet::Dual;
use gax_gen::algebra::Algebra;
use gax_gen::schemes;
use gax_gen::slp::Program;
use gax_gen::table::{BinOp, Layout, binop_table};

/// A jet of jets: a value, two first derivatives and a second one.
type Jets = Dual<Dual<f64, 1>, 1>;

/// The sum of the magnitudes of the coefficients.
fn norm1<const N: usize>(c: &[f64; N]) -> f64 {
    c.iter().map(|x| x.abs()).sum()
}

/// An algebra three times: `$table` as declared, `$by_cost` with `schemes;`, `$always` with
/// `schemes always;`.
macro_rules! thrice {
    ($table:ident, $by_cost:ident, $always:ident; $($body:tt)*) => {
        gax::algebra! {
            algebra $table "A test algebra; its products are tables of terms.";
            $($body)*
        }
        gax::algebra! {
            algebra $by_cost "The same algebra; a product that has a scheme takes it where a multiplication is dear.";
            $($body)*
            schemes;
        }
        gax::algebra! {
            algebra $always "The same algebra; a product that has a scheme takes it for every coefficient type.";
            $($body)*
            schemes always;
        }
    };
}

/// The checks of the module's header for the product of the kind `$kind` with itself.
/// `$taken`: whether a dear coefficient type takes the scheme under `schemes;`.
macro_rules! checks {
    ($checks:ident: $table:ident, $by_cost:ident, $always:ident, $kind:ident, $taken:literal) => {
        mod $checks {
            use super::*;

            type Table<T> = $table::$kind<(), T>;
            type ByCost<T> = $by_cost::$kind<(), T>;
            type Always<T> = $always::$kind<(), T>;

            /// Integers up to 3 in size: no sum or product of either path rounds, in `f64`
            /// or in `f32` (the one halving of the quaternions' scheme is of an even number).
            #[test]
            fn exact_on_small_integers() {
                let mut rng = rng(0x5c4_e3e5);
                for _ in 0..200 {
                    let mut a: Table<f64> = rng.value(3.4);
                    let mut b: Table<f64> = rng.value(3.4);
                    (a.c, b.c) = (a.c.map(f64::round), b.c.map(f64::round));
                    let want = (a * b).c;
                    let got = (Always::<f64>::from_coeffs(a.c) * Always::<f64>::from_coeffs(b.c)).c;
                    assert!(got == want, "f64: {got:?} for {want:?}");
                    let a32 = Always::<f32>::from_coeffs(a.c.map(|x| x as f32));
                    let b32 = Always::<f32>::from_coeffs(b.c.map(|x| x as f32));
                    let got = (a32 * b32).c.map(f64::from);
                    assert!(got == want, "f32: {got:?} for {want:?}");
                }
            }

            /// The two are the same polynomials: equal at random points of `ℤ/p`, where the
            /// halving is exact. (Under `schemes;` too, where `ℤ/p` takes what a jet of jets
            /// does.)
            #[test]
            fn exact_over_fp() {
                use gax::fp::Fp;
                let mut rng = exact::Rng(0x5c4_e3e5);
                for _ in 0..50 {
                    let (a, b): (Table<Fp>, Table<Fp>) = (rng.point(), rng.point());
                    let want = (a * b).c;
                    let got = Always::<Fp>::from_coeffs(a.c) * Always::<Fp>::from_coeffs(b.c);
                    assert!(got.c == want);
                    let got = ByCost::<Fp>::from_coeffs(a.c) * ByCost::<Fp>::from_coeffs(b.c);
                    assert!(got.c == want);
                }
            }

            /// Under `schemes;` a product in `f64` or `f32` has the bits of the table's, and
            /// they are not the scheme's: the scheme rounds elsewhere.
            #[test]
            fn floats_keep_the_table() {
                let mut rng = rng(0xf1_0a75);
                let mut differs = false;
                for _ in 0..200 {
                    let (a, b): (Table<f64>, Table<f64>) = (rng.value(1.0), rng.value(1.0));
                    let want = (a * b).c.map(f64::to_bits);
                    let got = ByCost::<f64>::from_coeffs(a.c) * ByCost::<f64>::from_coeffs(b.c);
                    assert!(got.c.map(f64::to_bits) == want);
                    let scheme = Always::<f64>::from_coeffs(a.c) * Always::<f64>::from_coeffs(b.c);
                    differs |= scheme.c.map(f64::to_bits) != want;
                    let (a, b) = (a.c.map(|x| x as f32), b.c.map(|x| x as f32));
                    let want = (Table::<f32>::from_coeffs(a) * Table::<f32>::from_coeffs(b)).c;
                    let got = ByCost::<f32>::from_coeffs(a) * ByCost::<f32>::from_coeffs(b);
                    assert!(got.c.map(f32::to_bits) == want.map(f32::to_bits));
                }
                assert!(differs, "the scheme has the table's bits on every sample");
            }

            /// Under `schemes;` a jet of jets, whose product is nine products of numbers,
            /// takes the scheme of the quaternions and of the dual quaternions: the bits of
            /// `schemes always;`, which are not the table's, within rounding of it. The
            /// complex numbers' scheme it leaves: the table's bits.
            #[test]
            fn dear_types() {
                let mut rng = rng(0xdea2_7e75);
                let mut jet = move || -> Jets {
                    let mut dual = || Dual::<f64, 1>::new(rng.next_f64(), [rng.next_f64()]);
                    Dual::new(dual(), [dual()])
                };
                let mut differs = false;
                for _ in 0..100 {
                    let a = Table::<Jets>::zero().c.map(|_| jet());
                    let b = Table::<Jets>::zero().c.map(|_| jet());
                    let table = (Table::<Jets>::from_coeffs(a) * Table::<Jets>::from_coeffs(b)).c;
                    let scheme =
                        (Always::<Jets>::from_coeffs(a) * Always::<Jets>::from_coeffs(b)).c;
                    let got = (ByCost::<Jets>::from_coeffs(a) * ByCost::<Jets>::from_coeffs(b)).c;
                    let want = if $taken { scheme } else { table };
                    assert!(got == want, "{got:?} for {want:?}");
                    differs |= scheme != table;
                    for (got, want) in scheme.iter().zip(table) {
                        let parts = |j: &Jets| [j.re.re, j.re.du[0], j.du[0].re, j.du[0].du[0]];
                        for (got, want) in parts(got).into_iter().zip(parts(&want)) {
                            assert!((got - want).abs() <= 1e-12, "{got} for {want}");
                        }
                    }
                }
                assert!(differs, "the scheme has the table's bits on every sample");
            }

            /// Maps: the product entry by entry of the slots, applied to values.
            #[test]
            fn open_slots() {
                let mut rng = rng(0x5_1075);
                for _ in 0..20 {
                    let (a, b): (Always<f64>, Always<f64>) = (rng.value(1.0), rng.value(1.0));
                    let want = (a * b).c;
                    let tol = 1e-13 * norm1(&a.c) * norm1(&b.c);
                    let close =
                        |got: &[f64]| got.iter().zip(want).all(|(x, y)| (x - y).abs() <= tol);
                    assert!(close(&(a * Always::<f64>::slot()).of(b).c), "a * X");
                    assert!(close(&(Always::<f64>::slot() * b).of(a).c), "X * b");
                    let both = Always::<f64>::slot() * Always::<f64>::slot();
                    assert!(close(&both.of(a).of(b).c), "X * Y");
                }
            }

            /// Four products in the lanes of one: each lane has the bits of its scalar
            /// product. And `Strict` coefficients have the bits of plain ones: a scheme is
            /// plain products and sums, nothing in it is fused.
            #[cfg(feature = "batch")]
            #[test]
            fn lanes_and_strict() {
                use gax::batch::Lanes;
                use gax::strict::Strict;
                type L = Lanes<f64, 4>;
                let mut rng = rng(0x1_a9e5);
                for _ in 0..50 {
                    let xs: [Always<f64>; 4] =
                        core::array::from_fn(|l| rng.value(10f64.powi(l as i32)));
                    let ys: [Always<f64>; 4] = core::array::from_fn(|_| rng.value(1.0));
                    let x = Always::<L>::from_coeffs(core::array::from_fn(|i| {
                        L::new(core::array::from_fn(|l| xs[l].c[i]))
                    }));
                    let y = Always::<L>::from_coeffs(core::array::from_fn(|i| {
                        L::new(core::array::from_fn(|l| ys[l].c[i]))
                    }));
                    let product = x * y;
                    for l in 0..4 {
                        let want = (xs[l] * ys[l]).c.map(f64::to_bits);
                        for (got, want) in product.c.iter().zip(want) {
                            assert!(got.v[l].to_bits() == want, "lane {l}: {}", got.v[l]);
                        }
                        let strict = Strict::wrap(xs[l]) * Strict::wrap(ys[l]);
                        assert!(strict.c.map(|v| v.0.to_bits()) == want, "Strict");
                    }
                }
            }
        }
    };
}

// The even part of the plane's algebra: the complex numbers.
thrice! {
    c2, c2_by_cost, c2_always;
    basis e1 = 1, e2 = 1;
    kind Scalar = [1];
    kind Vector = [e1, e2];
    kind Rotor = [1, e12];
}
checks!(complex_numbers: c2, c2_by_cost, c2_always, Rotor, false);

// The even part of the hyperbolic plane's: the double numbers, whose unit squares to one, with
// the unit first and turned around.
thrice! {
    h2, h2_by_cost, h2_always;
    basis e1 = 1, e2 = -1;
    kind Scalar = [1];
    kind Boost = [e21, 1];
}
checks!(double_numbers: h2, h2_by_cost, h2_always, Boost, false);

// The even part of space's: the quaternions.
thrice! {
    q3, q3_by_cost, q3_always;
    basis e1 = 1, e2 = 1, e3 = 1;
    kind Scalar = [1];
    kind Vector = [e1, e2, e3];
    kind Rotor = [1, e23, e31, e12];
}
checks!(quaternions: q3, q3_by_cost, q3_always, Rotor, true);

// The same in another order and orientation of its coefficients, and with negative squares.
thrice! {
    q03, q03_by_cost, q03_always;
    basis e1 = -1, e2 = -1, e3 = -1;
    kind Scalar = [1];
    kind Rotor = [e12, e13, 1, e32];
}
checks!(quaternions_in_another_order: q03, q03_by_cost, q03_always, Rotor, true);

// The even part of the projective algebra of space: the dual quaternions.
thrice! {
    p3, p3_by_cost, p3_always;
    basis e0 = 0, e1 = 1, e2 = 1, e3 = 1;
    kind Scalar = [1];
    kind Motor = [1, e23, e31, e12, e01, e02, e03, e0123];
}
checks!(dual_quaternions: p3, p3_by_cost, p3_always, Motor, true);

// The same in another order and orientation.
thrice! {
    p3b, p3b_by_cost, p3b_always;
    basis e1 = 1, e2 = 1, e3 = 1, e0 = 0;
    kind Scalar = [1];
    kind Motor = [e1230, e30, e12, e20, 1, e10, e32, e13];
}
checks!(dual_quaternions_in_another_order: p3b, p3b_by_cost, p3b_always, Motor, true);

// The whole algebra of the plane, the 2 × 2 real matrices: no scheme.
thrice! {
    m2, m2_by_cost, m2_always;
    basis e1 = 1, e2 = 1;
    no Multivector;
    kind Scalar = [1];
    kind All = [1, e1, e2, e12];
}

/// A product that has no scheme is its table under the statement, bit for bit.
#[test]
fn other_products_are_their_tables() {
    let mut rng = rng(0x7ab1e);
    for _ in 0..50 {
        let (a, b): (m2::All<(), f64>, m2::All<(), f64>) = (rng.value(1.0), rng.value(1.0));
        let want = (a * b).c.map(f64::to_bits);
        let got = m2_always::All::<(), f64>::from_coeffs(a.c)
            * m2_always::All::<(), f64>::from_coeffs(b.c);
        assert_eq!(got.c.map(f64::to_bits), want);
        let got = m2_by_cost::All::<(), f64>::from_coeffs(a.c)
            * m2_by_cost::All::<(), f64>::from_coeffs(b.c);
        assert_eq!(got.c.map(f64::to_bits), want);
    }
}

/// The table and the scheme of a kind's product as the generator's programs: the left
/// factor's coefficients are the variables `0..n`, the right factor's `n..2n`.
fn programs(squares: &[i64], names: &str, blades: &[&str]) -> (Program, Program) {
    let algebra = Algebra::diagonal(names, squares).expect("an algebra");
    let kind = Layout::parse(&algebra, blades).expect("a kind");
    let table = binop_table(&algebra, BinOp::Gp, &kind, &kind, &kind);
    let scheme = schemes::find(&table, kind.len()).expect("a scheme").program;
    (schemes::table_program(&table, kind.len()), scheme)
}

/// The largest errors of a product in `f32`, by the table and by the scheme, in units of the
/// rounding `u = 2⁻²⁴`, with their bounds (`Program::error_bound`, for coefficients of
/// magnitude at most one). The reference is the same product in `f64`, 2²⁹ times finer.
macro_rules! rounding {
    ($table:ident, $always:ident, $kind:ident, $squares:expr, $names:literal, $blades:expr) => {{
        const U: f64 = 1.0 / 16_777_216.0;
        let (plain, scheme) = programs(&$squares, $names, &$blades);
        let bounds = |p: &Program| p.error_bound(&|_| 1.0, U);
        let (table_bound, scheme_bound) = (bounds(&plain), bounds(&scheme));
        let mut rng = rng(0x20_0bd5);
        let (mut table_error, mut scheme_error) = (0.0f64, 0.0f64);
        for _ in 0..20_000 {
            let a: $table::$kind<(), f32> = rng.value(1.0);
            let b: $table::$kind<(), f32> = rng.value(1.0);
            let want = ($table::$kind::<(), f64>::from_coeffs(a.c.map(f64::from))
                * $table::$kind::<(), f64>::from_coeffs(b.c.map(f64::from)))
            .c;
            let table = (a * b).c;
            let scheme = ($always::$kind::<(), f32>::from_coeffs(a.c)
                * $always::$kind::<(), f32>::from_coeffs(b.c))
            .c;
            for (k, want) in want.iter().enumerate() {
                let off = (f64::from(table[k]) - want).abs();
                assert!(
                    off <= table_bound[k],
                    "table: {off} over {}",
                    table_bound[k]
                );
                table_error = table_error.max(off);
                let off = (f64::from(scheme[k]) - want).abs();
                assert!(
                    off <= scheme_bound[k],
                    "scheme: {off} over {}",
                    scheme_bound[k]
                );
                scheme_error = scheme_error.max(off);
            }
        }
        let largest = |bound: &[f64]| bound.iter().copied().fold(0.0, f64::max) / U;
        [
            table_error / U,
            largest(&table_bound),
            scheme_error / U,
            largest(&scheme_bound),
        ]
    }};
}

/// The price of a scheme in rounding, in `f32`: no coefficient of either path is farther from
/// the product than `Program::error_bound` allows; a scheme's bound is three to four times the
/// table's, and what it loses on random factors is of that order. (`-- --nocapture` prints
/// the numbers of docs/performance.md, "Fewer multiplications".)
#[test]
fn rounding_within_the_bounds() {
    let complex = rounding!(c2, c2_always, Rotor, [1, 1], "12", ["1", "e12"]);
    let quaternion = rounding!(
        q3,
        q3_always,
        Rotor,
        [1, 1, 1],
        "123",
        ["1", "e23", "e31", "e12"]
    );
    let dual_quaternion = rounding!(
        p3,
        p3_always,
        Motor,
        [0, 1, 1, 1],
        "0123",
        ["1", "e23", "e31", "e12", "e01", "e02", "e03", "e0123"]
    );
    for (name, [table, table_bound, scheme, scheme_bound]) in [
        ("complex numbers", complex),
        ("quaternions", quaternion),
        ("dual quaternions", dual_quaternion),
    ] {
        println!(
            "{name}: table {table:.2} u (bound {table_bound:.1} u), scheme {scheme:.2} u (bound {scheme_bound:.1} u)"
        );
        assert!(scheme_bound > 2.0 * table_bound, "{name}");
        assert!(scheme > table, "{name}");
    }
}

/// The tracer's symbolic coefficients through a scheme (under `schemes always;`: under
/// `schemes;` they take the table, their sums being as dear as their products): what the
/// tracer keeps computes the same product.
#[cfg(feature = "trace")]
#[test]
fn traced_products_are_the_products() {
    use gax::trace::{Sym, Tracer};
    type Motor<T> = p3_always::Motor<(), T>;
    let mut tracer = Tracer::new();
    tracer.kernel("gp", |a: Motor<Sym>, b: Motor<Sym>| a * b);
    let mut rng = rng(0x7_2ace);
    for _ in 0..20 {
        let (a, b): (Motor<f64>, Motor<f64>) = (rng.value(3.4), rng.value(3.4));
        let (a, b) = (a.c.map(f64::round), b.c.map(f64::round));
        let want = p3::Motor::<(), f64>::from_coeffs(a) * p3::Motor::<(), f64>::from_coeffs(b);
        assert_eq!(tracer.eval("gp", &[&a, &b]), want.c);
    }
}
