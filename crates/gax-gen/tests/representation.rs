//! The matrix representation (ADR-061): every signature up to 8D and some of 9D, the whole
//! algebra and its even part, on diagonal metrics and on null bases.
//!
//! `Representation::new`, `forward` and `backward` prove what they return (exactly, see the
//! module), so constructing them is the test of the construction. What is added here: the
//! classification against the table, the cost of the programs, and an end-to-end check of the
//! programs as code would run them, over `Fp` at random points: `φ(a) φ(b) = φ(a b)` with the
//! matrices multiplied as `gax-core`'s `division` module multiplies them (Hamilton's `i j = k`
//! for the quaternions), and `φ⁻¹(φ(a)) = a`.

use gax_core::Coef;
use gax_core::fp::Fp;
use gax_gen::algebra::Algebra;
use gax_gen::modp::{self, FpMv, Sampler};
use gax_gen::representation::{Field, Linear, Part, Representation, Src, Step, Val, classify};
use gax_gen::spec::AlgebraSpec;
use gax_gen::table::Layout;

/// The kind of every blade of the part, in mask order.
fn layout(alg: &Algebra, part: Part) -> Layout {
    Layout {
        blades: (0..1u32 << alg.dim())
            .filter(|m| part == Part::Whole || m.count_ones() % 2 == 0)
            .map(|m| (m, 1))
            .collect(),
    }
}

/// `Cl(p, q)` on an orthonormal basis, the vectors of square `−1` first when `flipped`.
fn diagonal(p: usize, q: usize, flipped: bool) -> Algebra {
    let mut squares = vec![1i64; p];
    squares.extend(vec![-1i64; q]);
    if flipped {
        squares.reverse();
    }
    Algebra::diagonal(&"123456789"[..p + q], &squares).unwrap()
}

/// The form of the even subalgebra: `Cl(p, q − 1)`, or `Cl(0, p − 1)` when `q = 0`.
fn classify_even(p: usize, q: usize) -> (Field, usize, usize) {
    if q > 0 {
        classify(p, q - 1)
    } else {
        classify(0, p - 1)
    }
}

/// A program run over `Fp`.
fn run(program: &Linear, inputs: &[Fp]) -> Vec<Fp> {
    assert_eq!(inputs.len(), program.inputs);
    let two = |e: i32| {
        let p = Fp::new(2).pow(u64::from(e.unsigned_abs()));
        if e < 0 { Fp::one() / p } else { p }
    };
    let mut temps: Vec<Fp> = Vec::new();
    let get = |temps: &[Fp], s: Src| match s {
        Src::In(i) => inputs[i],
        Src::Tmp(k) => temps[k],
    };
    for step in &program.steps {
        let v = match *step {
            Step::Add(a, b) => get(&temps, a) + get(&temps, b),
            Step::Sub(a, b) => get(&temps, a) - get(&temps, b),
            Step::Scale(a, e) => get(&temps, a) * two(e),
        };
        temps.push(v);
    }
    program
        .outputs
        .iter()
        .map(|v| match *v {
            Val::Zero => Fp::zero(),
            Val::Term {
                src,
                negative,
                exponent,
            } => {
                let x = get(&temps, src) * two(exponent);
                if negative { -x } else { x }
            }
        })
        .collect()
}

/// The product of two entries, by the formulas of `gax_core`'s `division` module.
fn entry_product(field: Field, a: &[Fp], b: &[Fp]) -> Vec<Fp> {
    match field {
        Field::Real => vec![a[0] * b[0]],
        Field::Complex => vec![a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]],
        Field::Quaternion => vec![
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ],
    }
}

/// The product of two values of a representation: block by block, the matrix product.
fn matrix_product(r: &Representation, a: &[Fp], b: &[Fp]) -> Vec<Fp> {
    let (n, d) = (r.size, r.field.dim());
    let at = |block: usize, i: usize, j: usize| ((block * n + i) * n + j) * d;
    let mut out = vec![Fp::zero(); a.len()];
    for block in 0..r.blocks {
        for i in 0..n {
            for j in 0..n {
                for l in 0..n {
                    let (x, y) = (at(block, i, l), at(block, l, j));
                    let term = entry_product(r.field, &a[x..x + d], &b[y..y + d]);
                    for (part, t) in term.into_iter().enumerate() {
                        let o = at(block, i, j) + part;
                        out[o] = out[o] + t;
                    }
                }
            }
        }
    }
    out
}

/// `φ(a) φ(b) = φ(a b)` and `φ⁻¹(φ(a)) = a` at random points of `Fp`, with the programs for
/// the kinds `from` (of `a` and `b`) and `whole` (of the product, the whole part).
fn check_over_fp(alg: &Algebra, r: &Representation, from: &Layout, whole: &Layout, seed: u64) {
    let (forward, forward_whole, backward) = (r.forward(from), r.forward(whole), r.backward(whole));
    let mut sampler = Sampler(seed);
    for _ in 0..3 {
        let a: Vec<Fp> = (0..from.len()).map(|_| sampler.sample()).collect();
        let b: Vec<Fp> = (0..from.len()).map(|_| sampler.sample()).collect();
        let mv = |c: &[Fp]| -> FpMv {
            let mut out = FpMv::new();
            for (&(mask, s), &x) in from.blades.iter().zip(c) {
                out.insert(mask, if s < 0 { -x } else { x });
            }
            out
        };
        let ab = modp::product(alg, &mv(&a), &mv(&b));
        let ab: Vec<Fp> = whole
            .blades
            .iter()
            .map(|&(mask, s)| {
                let x = ab.get(&mask).copied().unwrap_or(Fp::zero());
                if s < 0 { -x } else { x }
            })
            .collect();
        let (ma, mb) = (run(&forward, &a), run(&forward, &b));
        let product = matrix_product(r, &ma, &mb);
        assert!(
            product == run(&forward_whole, &ab),
            "φ(a) φ(b) is not φ(a b)"
        );
        assert!(run(&backward, &product) == ab, "φ⁻¹(φ(a) φ(b)) is not a b");
    }
}

/// `φ⁻¹` onto a part of the blades gives the products that have only those: values of the
/// kinds `a` and `b` multiplied through the matrices and read back with the program for the
/// blades their product has (every second one with the other orientation), at random points
/// of `Fp`. Returns that program's number of steps and of coefficients.
fn check_part_over_fp(
    alg: &Algebra,
    r: &Representation,
    a: &Layout,
    b: &Layout,
    seed: u64,
) -> (usize, usize) {
    let (forward_a, forward_b) = (r.forward(a), r.forward(b));
    let mut sampler = Sampler(seed);
    let mut draw =
        |kind: &Layout| -> Vec<Fp> { (0..kind.len()).map(|_| sampler.sample()).collect() };
    let mv = |kind: &Layout, c: &[Fp]| -> FpMv {
        let mut out = FpMv::new();
        for (&(mask, s), &x) in kind.blades.iter().zip(c) {
            out.insert(mask, if s < 0 { -x } else { x });
        }
        out
    };
    // The blades of the product, from one of generic values.
    let (x, y) = (draw(a), draw(b));
    let generic = modp::product(alg, &mv(a, &x), &mv(b, &y));
    let part = Layout {
        blades: generic
            .iter()
            .filter(|(_, c)| **c != Fp::zero())
            .enumerate()
            .map(|(i, (&mask, _))| (mask, if i % 2 == 0 { 1 } else { -1 }))
            .collect(),
    };
    let backward = r.backward(&part);
    for _ in 0..3 {
        let (x, y) = (draw(a), draw(b));
        let ab = modp::product(alg, &mv(a, &x), &mv(b, &y));
        let want: Vec<Fp> = part
            .blades
            .iter()
            .map(|&(mask, s)| {
                let c = ab.get(&mask).copied().unwrap_or(Fp::zero());
                if s < 0 { -c } else { c }
            })
            .collect();
        let product = matrix_product(r, &run(&forward_a, &x), &run(&forward_b, &y));
        assert!(run(&backward, &product) == want, "φ⁻¹ onto a part of a b");
    }
    (backward.steps.len(), part.len())
}

/// Products whose result is a part of what is represented (ADR-062): vectors times vectors in
/// the whole algebra (the scalar and the bivectors), bivectors times bivectors in the even
/// part (grades 0, 2 and 4); the program for the part is shorter than the whole one.
#[test]
fn a_part_of_the_result() {
    for (p, q) in [(3, 0), (2, 1), (4, 0), (1, 3), (5, 0), (4, 2), (7, 0)] {
        let alg = diagonal(p, q, false);
        let n = p + q;
        let grade = |g: u32| Layout {
            blades: (0..1u32 << n)
                .filter(|m| m.count_ones() == g)
                .map(|m| (m, 1))
                .collect(),
        };
        let whole = Representation::new(&alg, Part::Whole).unwrap();
        let all = whole.backward(&layout(&alg, Part::Whole)).steps.len();
        let (steps, len) = check_part_over_fp(&alg, &whole, &grade(1), &grade(1), 0x9a27);
        assert_eq!(len, 1 + n * (n - 1) / 2, "Cl({p}, {q})");
        assert!(
            steps < all,
            "Cl({p}, {q}): {steps} steps for {len} coefficients, {all} for all"
        );
        let even = Representation::new(&alg, Part::Even).unwrap();
        let all = even.backward(&layout(&alg, Part::Even)).steps.len();
        let (steps, len) = check_part_over_fp(&alg, &even, &grade(2), &grade(2), 0x9a28);
        assert!(
            steps <= all && len <= 1 << (n - 1),
            "Cl({p}, {q}), even: {steps} steps for {len} coefficients, {all} for all"
        );
    }
}

/// Every `Cl(p, q)` of `n` dimensions, in both orders of the basis: the classification, the
/// programs (proved as they are built) and their cost, `k 2ⁿ` sums for `φ` and for `φ⁻¹`.
fn signatures(n: usize) {
    for q in 0..=n {
        let p = n - q;
        for flipped in [false, true] {
            let alg = diagonal(p, q, flipped);
            let whole = Representation::new(&alg, Part::Whole).expect("a diagonal metric");
            assert_eq!((whole.field, whole.size, whole.blocks), classify(p, q));
            assert_eq!(whole.entries(), 1 << n);
            let all = layout(&alg, Part::Whole);
            let sums = whole.idempotents() << n;
            assert_eq!(whole.forward(&all).cost(), (sums, 0));
            let back = whole.backward(&all);
            assert_eq!(back.cost(), (sums, if sums == 0 { 0 } else { 1 << n }));
            let even = Representation::new(&alg, Part::Even).expect("a diagonal metric");
            assert_eq!((even.field, even.size, even.blocks), classify_even(p, q));
            assert_eq!(even.entries(), 1 << (n - 1));
            let evens = layout(&alg, Part::Even);
            let sums = even.idempotents() << (n - 1);
            assert_eq!(even.forward(&evens).cost(), (sums, 0));
            assert_eq!(even.backward(&evens).cost().0, sums);
            if n <= 6 {
                check_over_fp(&alg, &whole, &all, &all, 0x5eed + n as u64);
                check_over_fp(&alg, &even, &evens, &evens, 0xe7e2 + q as u64);
            }
        }
    }
}

#[test]
fn every_signature_up_to_6d() {
    for n in 1..=6 {
        signatures(n);
    }
}

#[test]
fn every_signature_of_7d_and_8d() {
    signatures(7);
    signatures(8);
}

/// 9D, where the matrices are 16 × 16: two real blocks for `R(9,0)`, complex for `Cl(8,1)`
/// and `Cl(4,5)`, two quaternion blocks of 4 × 4 for `Cl(0,9)`... and the even parts.
#[test]
fn nine_dimensions() {
    for (p, q) in [(9, 0), (8, 1), (4, 5), (0, 9), (6, 3)] {
        let alg = diagonal(p, q, false);
        for part in [Part::Whole, Part::Even] {
            let r = Representation::new(&alg, part).unwrap();
            let expected = if part == Part::Whole {
                classify(p, q)
            } else {
                classify_even(p, q)
            };
            assert_eq!((r.field, r.size, r.blocks), expected);
            let kind = layout(&alg, part);
            r.backward(&kind);
        }
    }
}

/// The table itself, at the algebras with names.
#[test]
fn the_classification() {
    for ((p, q), form) in [
        ((0, 1), (Field::Complex, 1, 1)),
        ((0, 2), (Field::Quaternion, 1, 1)),
        ((3, 0), (Field::Complex, 2, 1)),
        ((1, 3), (Field::Quaternion, 2, 1)),
        ((3, 1), (Field::Real, 4, 1)),
        ((4, 1), (Field::Complex, 4, 1)),
        ((4, 2), (Field::Real, 8, 1)),
        ((9, 0), (Field::Real, 16, 2)),
        ((0, 7), (Field::Real, 8, 2)),
        ((5, 0), (Field::Quaternion, 2, 2)),
    ] {
        assert_eq!(classify(p, q), form, "Cl({p}, {q})");
    }
}

/// A basis, its metric and its signature `(p, q)`.
type Case = (&'static str, Vec<Vec<i64>>, (usize, usize));

/// Null bases: a pair alone, a pair around another vector (the vectors of a pair need not be
/// neighbours), two pairs of both signs, and a pair before the other vectors.
#[test]
fn null_bases() {
    let metric = |n: usize, entries: &[(usize, usize, i64)]| {
        let mut g = vec![vec![0i64; n]; n];
        for &(i, j, v) in entries {
            g[i][j] = v;
            g[j][i] = v;
        }
        g
    };
    let cases: Vec<Case> = vec![
        ("oi", metric(2, &[(0, 1, -1)]), (1, 1)),
        ("oi", metric(2, &[(0, 1, 1)]), (1, 1)),
        ("o1i", metric(3, &[(0, 2, -1), (1, 1, 1)]), (2, 1)),
        (
            "o12i",
            metric(4, &[(0, 3, 1), (1, 1, 1), (2, 2, -1)]),
            (2, 2),
        ),
        ("abcd", metric(4, &[(0, 2, 1), (1, 3, -1)]), (2, 2)),
        (
            "oi123",
            metric(5, &[(0, 1, -1), (2, 2, 1), (3, 3, 1), (4, 4, -1)]),
            (3, 2),
        ),
        (
            "1o2pi3q",
            metric(
                7,
                &[(0, 0, 1), (1, 4, -1), (2, 2, -1), (3, 6, 1), (5, 5, 1)],
            ),
            (4, 3),
        ),
    ];
    for (names, g, (p, q)) in cases {
        let alg = Algebra::new(names, g).unwrap();
        assert_eq!(alg.signature(), (p, q, 0));
        for part in [Part::Whole, Part::Even] {
            let r = Representation::new(&alg, part).unwrap();
            let expected = if part == Part::Whole {
                classify(p, q)
            } else {
                classify_even(p, q)
            };
            assert_eq!((r.field, r.size, r.blocks), expected, "{names} {part:?}");
            let kind = layout(&alg, part);
            check_over_fp(&alg, &r, &kind, &kind, 0xb0b + names.len() as u64);
        }
    }
}

/// The two conformal algebras the inverse is meant for, with their kinds as declared (blades
/// in the declared order and orientation, `e31` for `−e13`): every kind into its part.
#[test]
fn the_standard_conformal_algebras() {
    for (file, whole, even) in [
        ("cga3d", (Field::Complex, 4, 1), (Field::Quaternion, 2, 1)),
        ("csta", (Field::Real, 8, 1), (Field::Complex, 4, 1)),
    ] {
        let path = format!("{}/../gax/specs/{file}.gax", env!("CARGO_MANIFEST_DIR"));
        let spec = AlgebraSpec::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
        let alg = &spec.algebra;
        let kind = |name: &str| &spec.kinds.iter().find(|k| k.name == name).unwrap().layout;
        let r = Representation::new(alg, Part::Whole).unwrap();
        assert_eq!((r.field, r.size, r.blocks), whole);
        let r_even = Representation::new(alg, Part::Even).unwrap();
        assert_eq!((r_even.field, r_even.size, r_even.blocks), even);
        for k in &spec.kinds {
            check_over_fp(alg, &r, &k.layout, kind("Multivector"), 0xc0de);
            if k.layout
                .blades
                .iter()
                .all(|&(m, _)| m.count_ones() % 2 == 0)
            {
                check_over_fp(alg, &r_even, &k.layout, kind("Even"), 0xc0de);
            }
        }
        // Products of sparse kinds, read back onto the blades they have.
        for (a, b) in [
            ("Vector", "Vector"),
            ("Bivector", "Vector"),
            ("Bivector", "Bivector"),
        ] {
            check_part_over_fp(alg, &r, kind(a), kind(b), 0xfade);
        }
        check_part_over_fp(alg, &r_even, kind("Bivector"), kind("Bivector"), 0xfade);
        // A sparse kind costs fewer sums than the whole algebra's k 2ⁿ.
        let (full, _) = r.forward(kind("Multivector")).cost();
        let (vector, _) = r.forward(kind("Vector")).cost();
        assert!(
            vector < full,
            "{file}: {vector} sums for a vector, {full} for a multivector"
        );
    }
}
