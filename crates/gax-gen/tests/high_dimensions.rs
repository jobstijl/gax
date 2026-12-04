//! Algebras above 9D (ADR-060): the generator's own checks, without compiling what it emits
//! (`gax-highdim-tests` compiles 10D to 16D algebras and tests their laws).
//!
//! With no table of every pair of blades (ADR-059), what an algebra costs is what it declares.
//! Vectors, bivectors and their complements emit up to the 32 dimensions a blade mask holds;
//! a dense kind is an error that names it.

use gax_gen::emit::{Config, TERMS_MAX, try_emit};
use gax_gen::spec::AlgebraSpec;
use gax_gen::table::BinOp;

/// One-character names for up to 32 basis vectors.
const NAMES: &str = "123456789abcdefghijklmnopqrstuvw";

/// The blades of grade `g` of an `n`-dimensional algebra, by name.
fn blades(n: usize, g: usize) -> Vec<String> {
    let names: Vec<char> = NAMES.chars().collect();
    (0u64..1 << n)
        .filter(|m| m.count_ones() as usize == g)
        .map(|m| {
            let factors: String = (0..n)
                .filter(|i| m >> i & 1 == 1)
                .map(|i| names[i])
                .collect();
            if factors.is_empty() {
                "1".into()
            } else {
                format!("e{factors}")
            }
        })
        .collect()
}

/// The blades of grade `g` where there are few (grade up to 3 or their complements): `2ⁿ`
/// masks are not walked in 32D.
fn few(n: usize, g: usize) -> Vec<String> {
    let names: Vec<char> = NAMES.chars().collect();
    let name = |idx: &[usize]| format!("e{}", idx.iter().map(|&i| names[i]).collect::<String>());
    let complement =
        |idx: &[usize]| -> Vec<usize> { (0..n).filter(|i| !idx.contains(i)).collect() };
    let mut small: Vec<Vec<usize>> = Vec::new();
    let k = g.min(n - g);
    match k {
        0 => small.push(Vec::new()),
        1 => small.extend((0..n).map(|i| vec![i])),
        2 => small.extend((0..n).flat_map(|j| (0..j).map(move |i| vec![i, j]))),
        3 => small.extend(
            (0..n).flat_map(|l| (0..l).flat_map(move |j| (0..j).map(move |i| vec![i, j, l]))),
        ),
        _ => panic!("grade {g} of {n}"),
    }
    small
        .iter()
        .map(|idx| {
            if g == k {
                name(idx)
            } else {
                name(&complement(idx))
            }
        })
        .collect()
}

/// `R(n − q, q)` with vectors, bivectors and their complements, and `extra` declarations.
fn declaration(n: usize, q: usize, extra: &str) -> String {
    let basis: Vec<String> = NAMES
        .chars()
        .take(n)
        .enumerate()
        .map(|(i, c)| format!("e{c} = {}", if i < n - q { 1 } else { -1 }))
        .collect();
    format!(
        "algebra high \"R({},{q})\"; basis {}; {extra}\n\
         kind Scalar = [1]; versor Vector = [{}]; kind Bivector = [{}];\n\
         kind Antibivector = [{}]; kind Antivector = [{}]; kind Pseudoscalar = [{}];",
        n - q,
        basis.join(", "),
        few(n, 1).join(", "),
        few(n, 2).join(", "),
        few(n, n - 2).join(", "),
        few(n, n - 1).join(", "),
        few(n, n).join(", "),
    )
}

fn config() -> Config {
    Config {
        core: "::gax".into(),
        batch: Some(String::new()),
        check_units: None,
        gpu: None,
        bounds: false,
    }
}

/// Vectors, bivectors and their complements emit from 10D to 32D, with so(n)'s bracket (the
/// commutator of bivectors, `C(n,2) · 2(n − 2)` terms: the pairs of planes sharing one
/// direction), the bivectors' action on vectors, and the products of vectors; the geometric
/// product of two bivectors has grades 0, 2 and 4, which no declared kind holds, so none is
/// emitted.
#[test]
fn grade_limited_algebras_emit_up_to_32d() {
    for (n, q) in [
        (10, 0),
        (10, 1),
        (11, 1),
        (12, 0),
        (14, 1),
        (14, 3),
        (16, 0),
        (32, 0),
    ] {
        let spec = AlgebraSpec::parse(&declaration(n, q, "no Multivector;")).expect("parses");
        assert_eq!(spec.algebra.signature(), (n - q, q, 0));
        let (code, stats) = try_emit(&spec, &config()).expect("emits");
        let has = |op: BinOp, a: &str, b: &str, c: &str| {
            stats
                .products
                .iter()
                .any(|p| p.0 == op && p.1 == a && p.2 == b && p.3 == c)
        };
        assert!(
            has(BinOp::Commutator, "Bivector", "Bivector", "Bivector"),
            "{n}D"
        );
        assert!(
            has(BinOp::Commutator, "Bivector", "Vector", "Vector"),
            "{n}D"
        );
        assert!(has(BinOp::Wedge, "Vector", "Vector", "Bivector"), "{n}D");
        assert!(has(BinOp::Lc, "Vector", "Bivector", "Vector"), "{n}D");
        assert!(has(BinOp::Dot, "Vector", "Vector", "Scalar"), "{n}D");
        assert!(
            has(BinOp::Wedge, "Vector", "Antivector", "Pseudoscalar"),
            "{n}D"
        );
        assert!(
            !stats
                .products
                .iter()
                .any(|p| p.0 == BinOp::Gp && p.1 == "Bivector" && p.2 == "Bivector"),
            "{n}D: a product no kind holds"
        );
        let kind = |name: &str| {
            &spec
                .kinds
                .iter()
                .find(|k| k.name == name)
                .expect("kind")
                .layout
        };
        let bracket = gax_gen::table::binop_table(
            &spec.algebra,
            BinOp::Commutator,
            kind("Bivector"),
            kind("Bivector"),
            kind("Bivector"),
        );
        assert_eq!(bracket.len(), n * (n - 1) / 2 * 2 * (n - 2), "{n}D");
        // The duals land in the complements.
        assert!(
            stats
                .unary
                .iter()
                .any(|u| u.1 == "Vector" && u.2 == "Antivector")
        );
        assert!(
            stats
                .unary
                .iter()
                .any(|u| u.1 == "Bivector" && u.2 == "Antibivector")
        );
        assert!(code.len() < 8_000_000, "{n}D: {} bytes", code.len());
    }
}

/// Above 9D no `Multivector` is added: the declaration must say `no Multivector;`. Up to 9D
/// one is, as before.
#[test]
fn nothing_dense_is_added_above_9d() {
    let e = AlgebraSpec::parse(&declaration(10, 0, "")).expect_err("a 10D full kind");
    assert!(e.0.contains("no Multivector;"), "{e}");
    assert!(e.0.contains("1024 coefficients"), "{e}");
    let spec = AlgebraSpec::parse(&declaration(9, 0, "")).expect("9D");
    assert!(
        spec.kinds
            .iter()
            .any(|k| k.name == "Multivector" && k.layout.len() == 512)
    );
    assert!(AlgebraSpec::parse(&declaration(10, 0, "no Multivector;")).is_ok());
    // What a blade mask holds, and no more.
    let basis: Vec<String> = NAMES
        .chars()
        .chain(['x'])
        .map(|c| format!("e{c} = 1"))
        .collect();
    let src = format!("algebra a; basis {}; no Multivector;", basis.join(", "));
    let e = AlgebraSpec::parse(&src).expect_err("33 dimensions");
    assert!(e.0.contains("blade mask"), "{e}");
}

/// A declared kind whose product is over the budget is an error naming the kinds, not a
/// generator that runs out of memory: an 11D even kind (1024 coefficients), and a full 10D
/// kind declared by name.
#[test]
fn a_product_over_the_budget_names_its_kinds() {
    let even: Vec<String> = (0..=10).step_by(2).flat_map(|g| blades(11, g)).collect();
    let src = declaration(
        11,
        0,
        &format!("no Multivector; kind Even = [{}];", even.join(", ")),
    );
    let e = try_emit(&AlgebraSpec::parse(&src).expect("parses"), &config()).expect_err("11D even");
    assert!(e.0.contains("`Even * Even`"), "{e}");
    assert!(e.0.contains(&TERMS_MAX.to_string()), "{e}");
    assert!(e.0.contains("smaller kinds"), "{e}");
    let full: Vec<String> = (0..=10).flat_map(|g| blades(10, g)).collect();
    let src = declaration(10, 0, &format!("kind Multivector = [{}];", full.join(", ")));
    let e = try_emit(&AlgebraSpec::parse(&src).expect("parses"), &config()).expect_err("10D full");
    assert!(e.0.contains("`Multivector * Multivector`"), "{e}");
    assert!(e.0.contains("no Multivector;"), "{e}");
}

/// The budget counts terms, not coefficients: a 16D kind of trivectors (560 coefficients) has
/// small kernels (its contraction with itself is a scalar of 560 terms, its products with
/// bivectors trivectors of 21 840), and emits; it gets no value methods (`x ~x` would expand
/// 560² products).
#[test]
fn large_kinds_with_small_kernels_emit() {
    let src = declaration(
        16,
        0,
        &format!(
            "no Multivector; kind Trivector = [{}];",
            few(16, 3).join(", ")
        ),
    );
    let spec = AlgebraSpec::parse(&src).expect("parses");
    let (_, stats) = try_emit(&spec, &config()).expect("emits");
    let has = |op: BinOp, a: &str, b: &str, c: &str| {
        stats
            .products
            .iter()
            .any(|p| p.0 == op && p.1 == a && p.2 == b && p.3 == c)
    };
    assert!(has(BinOp::Lc, "Trivector", "Trivector", "Scalar"));
    assert!(has(BinOp::Commutator, "Bivector", "Trivector", "Trivector"));
    assert!(has(BinOp::Wedge, "Vector", "Bivector", "Trivector"));
    let values = stats
        .values
        .iter()
        .find(|v| v.kind == "Trivector")
        .expect("listed");
    assert!(!values.norm && values.inverse.is_none());
    let values = stats
        .values
        .iter()
        .find(|v| v.kind == "Bivector")
        .expect("listed");
    assert!(values.norm);
}
