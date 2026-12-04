//! Products by schemes of fewer multiplications (`schemes;`, ADR-065) against their tables of
//! terms: the complex numbers (3 multiplications for 4), the quaternions (8 for 16) and the
//! dual quaternions (24 for 48), over coefficient types from `f32` to polynomials. Hypothesis
//! H5 (docs/design.md), and the timings `Coef::MUL_COST` and the threshold of `schemes;` come
//! from (docs/performance.md, "Fewer multiplications").
//!
//! Each algebra is declared twice, with its products as tables and with `schemes always;`, so
//! both run in one binary, in turn. Polynomials are not a coefficient type of the generated
//! code: for them the two programs the generator would emit are run by a small interpreter.
//!
//! `RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench --bench schemes`.
#![allow(missing_docs)] // `criterion_group!` generates an undocumented function

use criterion::{Criterion, criterion_group};
use gax::fp::Fp;
use gax::jet::Dual;
use gax::{Coef, Complex};
use gax_gen::algebra::Algebra;
use gax_gen::poly::{Monomial, Poly, Rational, Var};
use gax_gen::schemes;
use gax_gen::slp::{Instr, Operand, Program};
use gax_gen::table::{BinOp, Layout, binop_table};
use std::borrow::Cow;
use std::hint::black_box;

/// An algebra twice: `$table` with every product a table of terms, `$scheme` with the
/// products that have a scheme by it, for every coefficient type.
macro_rules! both {
    ($table:ident, $scheme:ident; $($body:tt)*) => {
        gax::algebra! {
            algebra $table "A benchmark algebra; its products are tables of terms.";
            $($body)*
        }
        gax::algebra! {
            algebra $scheme "The same algebra; its products are schemes of fewer multiplications.";
            $($body)*
            schemes always;
        }
    };
}

// The complex numbers: the even part of the plane's algebra.
both! {
    complex_table, complex_scheme;
    basis e1 = 1, e2 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Rotor = [1, e12];
}

// The quaternions: the even part of space's.
both! {
    quaternion_table, quaternion_scheme;
    basis e1 = 1, e2 = 1, e3 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Rotor = [1, e23, e31, e12];
}

// The dual quaternions: the even part of the projective algebra of space.
both! {
    dual_quaternion_table, dual_quaternion_scheme;
    basis e0 = 0, e1 = 1, e2 = 1, e3 = 1;
    no Multivector;
    kind Scalar = [1];
    kind Motor = [1, e23, e31, e12, e01, e02, e03, e0123];
}

/// A number of no particular structure, in `[-1, 1]`.
fn number(k: usize) -> f64 {
    ((k as f64 + 1.0) * 0.37).sin()
}

/// A coefficient of no particular structure, the `k`-th.
trait Sample: Coef {
    fn sample(k: usize) -> Self;
}

impl Sample for f64 {
    fn sample(k: usize) -> Self {
        number(k)
    }
}

impl Sample for f32 {
    fn sample(k: usize) -> Self {
        number(k) as f32
    }
}

/// A value and its derivatives by six parameters.
impl Sample for Dual<f64, 6> {
    fn sample(k: usize) -> Self {
        Dual::new(
            number(7 * k),
            core::array::from_fn(|i| number(7 * k + i + 1)),
        )
    }
}

/// A value, its first and its second derivatives by three parameters: a jet of jets.
impl Sample for Dual<Dual<f64, 3>, 3> {
    fn sample(k: usize) -> Self {
        let inner = |j: usize| -> Dual<f64, 3> {
            Dual::new(
                number(16 * k + 4 * j),
                core::array::from_fn(|i| number(16 * k + 4 * j + i + 1)),
            )
        };
        Dual::new(inner(0), core::array::from_fn(|i| inner(i + 1)))
    }
}

impl Sample for Complex<f64> {
    fn sample(k: usize) -> Self {
        Complex::new(number(2 * k), number(2 * k + 1))
    }
}

/// A point of `ℤ/p` with all its bits in use.
impl Sample for Fp {
    fn sample(k: usize) -> Self {
        Fp::new((k as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }
}

/// `a * b` of one kind over one coefficient type, by the table and by the scheme in turn.
macro_rules! pair {
    ($g:ident, $name:literal, $t:ty, $table:ty, $scheme:ty) => {{
        let n = <$table>::zero().c.len();
        let a = core::array::from_fn(|k| <$t as Sample>::sample(k));
        let b = core::array::from_fn(|k| <$t as Sample>::sample(n + k));
        let (ta, tb) = (<$table>::from_coeffs(a), <$table>::from_coeffs(b));
        let (sa, sb) = (<$scheme>::from_coeffs(a), <$scheme>::from_coeffs(b));
        $g.bench_function(concat!($name, ", table"), |bench| {
            bench.iter(|| black_box(ta) * black_box(tb));
        });
        $g.bench_function(concat!($name, ", scheme"), |bench| {
            bench.iter(|| black_box(sa) * black_box(sb));
        });
    }};
}

/// A dual quaternion as two quaternions, `p + ε q` with `ε² = 0`: its product
/// `(p + ε q)(r + ε s) = p r + ε (p s + q r)` as three calls of the quaternions' product, by
/// the table or by the scheme. The same operations as the product of the kind of eight
/// coefficients above, which is one function.
macro_rules! as_two_quaternions {
    ($g:ident, $side:literal, $t:ty, $kind:ty) => {{
        #[inline(never)]
        fn product(a: $kind, b: $kind) -> $kind {
            a * b
        }
        let quaternion = |k: usize| {
            <$kind>::from_coeffs(core::array::from_fn(|i| <$t as Sample>::sample(4 * k + i)))
        };
        let factors = (quaternion(0), quaternion(1), quaternion(2), quaternion(3));
        $g.bench_function(
            concat!("dual quaternions as two quaternions, ", $side),
            |bench| {
                bench.iter(|| {
                    let (p, q, r, s) = black_box(factors);
                    (product(p, r), product(p, s) + product(q, r))
                });
            },
        );
    }};
}

/// The three products over one coefficient type.
macro_rules! products {
    ($c:ident, $group:literal, $t:ty) => {{
        let mut g = $c.benchmark_group(concat!("schemes: ", $group));
        pair!(
            g,
            "complex numbers",
            $t,
            complex_table::Rotor<(), $t>,
            complex_scheme::Rotor<(), $t>
        );
        pair!(
            g,
            "quaternions",
            $t,
            quaternion_table::Rotor<(), $t>,
            quaternion_scheme::Rotor<(), $t>
        );
        pair!(
            g,
            "dual quaternions",
            $t,
            dual_quaternion_table::Motor<(), $t>,
            dual_quaternion_scheme::Motor<(), $t>
        );
        as_two_quaternions!(g, "table", $t, quaternion_table::Rotor<(), $t>);
        as_two_quaternions!(g, "scheme", $t, quaternion_scheme::Rotor<(), $t>);
        g.finish();
    }};
}

/// One multiplication against one addition of a coefficient type: what `Coef::MUL_COST`
/// estimates.
macro_rules! operations {
    ($g:ident, $name:literal, $t:ty) => {{
        let (a, b) = (<$t as Sample>::sample(1), <$t as Sample>::sample(2));
        $g.bench_function(concat!($name, ", sum"), |bench| {
            bench.iter(|| black_box(a) + black_box(b));
        });
        $g.bench_function(concat!($name, ", product"), |bench| {
            bench.iter(|| black_box(a) * black_box(b));
        });
    }};
}

/// A program of the generator run on polynomials: every instruction on whole polynomials,
/// as a coefficient type would.
fn run(program: &Program, inputs: &[Poly]) -> Vec<Poly> {
    fn value<'a>(o: &Operand, inputs: &'a [Poly], temps: &'a [Poly]) -> Cow<'a, Poly> {
        match o {
            Operand::Var(v) => Cow::Borrowed(&inputs[*v as usize]),
            Operand::Temp(k) => Cow::Borrowed(&temps[*k]),
            Operand::Const(c) => Cow::Owned(Poly::constant(*c)),
        }
    }
    let mut temps: Vec<Poly> = Vec::with_capacity(program.instrs.len());
    for instr in &program.instrs {
        let next = match instr {
            Instr::Add(a, b) => &*value(a, inputs, &temps) + &*value(b, inputs, &temps),
            Instr::Sub(a, b) => &*value(a, inputs, &temps) - &*value(b, inputs, &temps),
            // A constant factor (the halving of the quaternions' scheme) is a scaling.
            Instr::Mul(a, Operand::Const(c)) => value(a, inputs, &temps).scale(*c),
            Instr::Mul(a, b) => &*value(a, inputs, &temps) * &*value(b, inputs, &temps),
            Instr::Neg(a) => -&*value(a, inputs, &temps),
            other => unreachable!("a product has no {other:?}"),
        };
        temps.push(next);
    }
    program
        .outputs
        .iter()
        .map(|o| value(o, inputs, &temps).into_owned())
        .collect()
}

/// The monomials of degree at most two in three variables.
const MONOMIALS: [&[Var]; 10] = [
    &[],
    &[0],
    &[1],
    &[2],
    &[0, 0],
    &[0, 1],
    &[0, 2],
    &[1, 1],
    &[1, 2],
    &[2, 2],
];

/// The polynomials a product is run on, one per coefficient of its two factors.
///
/// `shared`: every coefficient is a polynomial in the same three variables with all ten terms
/// up to degree two, so a sum of two is as large as one. Otherwise each coefficient is a
/// variable of its own, as the coefficients of a traced kernel's arguments are, and a sum of
/// two has two terms.
fn polynomials(n: usize, shared: bool) -> Vec<Poly> {
    (0..2 * n)
        .map(|k| {
            if !shared {
                return Poly::var(k as Var);
            }
            let mut p = Poly::zero();
            for (term, monomial) in MONOMIALS.iter().enumerate() {
                let c = Rational::int((3 * k + 7 * term) as i128 % 11 + 1);
                p.add_term(Monomial(monomial.to_vec()), c);
            }
            p
        })
        .collect()
}

/// The table and the scheme of a kind as programs, verified to be the same polynomials.
fn programs(squares: &[i64], names: &str, blades: &[&str]) -> (Program, Program, usize) {
    let algebra = Algebra::diagonal(names, squares).expect("an algebra");
    let kind = Layout::parse(&algebra, blades).expect("a kind");
    let table = binop_table(&algebra, BinOp::Gp, &kind, &kind, &kind);
    let n = kind.len();
    let scheme = schemes::find(&table, n).expect("a scheme").program;
    let plain = schemes::table_program(&table, n);
    assert_eq!(plain.to_polys(), scheme.to_polys());
    (plain, scheme, n)
}

fn bench(c: &mut Criterion) {
    products!(c, "f64", f64);
    products!(c, "f32", f32);
    products!(c, "Dual<f64, 6>", Dual<f64, 6>);
    products!(c, "Dual<Dual<f64, 3>, 3>", Dual<Dual<f64, 3>, 3>);
    products!(c, "Complex<f64>", Complex<f64>);
    products!(c, "Fp", Fp);

    let mut g = c.benchmark_group("schemes: one operation");
    operations!(g, "f64", f64);
    operations!(g, "f32", f32);
    operations!(g, "Dual<f64, 6>", Dual<f64, 6>);
    operations!(g, "Dual<Dual<f64, 3>, 3>", Dual<Dual<f64, 3>, 3>);
    operations!(g, "Complex<f64>", Complex<f64>);
    operations!(g, "Fp", Fp);
    g.finish();

    let kinds: [(&str, &[i64], &str, &[&str]); 3] = [
        ("complex numbers", &[1, 1], "12", &["1", "e12"]),
        (
            "quaternions",
            &[1, 1, 1],
            "123",
            &["1", "e23", "e31", "e12"],
        ),
        (
            "dual quaternions",
            &[0, 1, 1, 1],
            "0123",
            &["1", "e23", "e31", "e12", "e01", "e02", "e03", "e0123"],
        ),
    ];
    for (group, shared) in [
        ("schemes: Poly, ten terms in three shared variables", true),
        ("schemes: Poly, a variable per coefficient", false),
    ] {
        let mut g = c.benchmark_group(group);
        for (name, squares, names, blades) in kinds {
            let (plain, scheme, n) = programs(squares, names, blades);
            let inputs = polynomials(n, shared);
            assert_eq!(run(&plain, &inputs), run(&scheme, &inputs));
            g.bench_function(format!("{name}, table"), |bench| {
                bench.iter(|| run(black_box(&plain), black_box(&inputs)));
            });
            g.bench_function(format!("{name}, scheme"), |bench| {
                bench.iter(|| run(black_box(&scheme), black_box(&inputs)));
            });
        }
        g.finish();
    }
}

criterion_group!(benches, bench);

fn main() {
    benches();
    Criterion::default().configure_from_args().final_summary();
}
