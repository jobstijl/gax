//! The rule of `matrix products;` (ADR-062): which geometric products of an algebra go through
//! its matrix representation. What the products compute is tested where they are compiled
//! (`gax`'s `tests/matrix_products.rs`); the timings the rule is fitted to are those of
//! docs/performance.md, "Products in matrices".

use gax_gen::emit::{Config, Stats, try_emit};
use gax_gen::spec::AlgebraSpec;
use gax_gen::table::BinOp;

fn config() -> Config {
    Config {
        core: "::gax".into(),
        batch: Some(String::new()),
        check_units: None,
        gpu: None,
        bounds: false,
    }
}

/// The blades of `R(n,0)` whose grade `keep` takes, by name.
fn blades(n: usize, keep: impl Fn(u32) -> bool) -> String {
    (0u32..1 << n)
        .filter(|m| keep(m.count_ones()))
        .map(|m| {
            let factors: String = (0..n)
                .filter(|i| m >> i & 1 == 1)
                .map(|i| char::from(b'1' + i as u8))
                .collect();
            if factors.is_empty() {
                "1".into()
            } else {
                format!("e{factors}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// `R(n,0)` with its vectors, its even part and the whole algebra as kinds, and `statement`.
fn emitted(n: usize, statement: &str) -> Stats {
    let basis: Vec<String> = (1..=n).map(|i| format!("e{i} = 1")).collect();
    let source = format!(
        "algebra a \"A test algebra.\"; basis {}; no Multivector; kind Scalar = [1]; \
         kind Vector = [{}]; kind Even = [{}]; kind Whole = [{}]; {statement}",
        basis.join(", "),
        blades(n, |g| g == 1),
        blades(n, |g| g % 2 == 0),
        blades(n, |_| true),
    );
    let spec = AlgebraSpec::parse(&source).expect("parses");
    try_emit(&spec, &config()).expect("emits").1
}

fn by_matrices(stats: &Stats, a: &str, b: &str) -> bool {
    stats.matrix_products.iter().any(|p| p.0 == a && p.1 == b)
}

/// The rule: the dense products take the matrices from the sizes at which they were measured
/// to be the faster way (the whole algebra from 4D, the even part from 5D), and the small and
/// the sparse ones keep their tables.
#[test]
fn the_measured_rule() {
    for n in 3..=7 {
        let stats = emitted(n, "matrix products;");
        assert_eq!(by_matrices(&stats, "Even", "Even"), n >= 5, "R({n},0) Even");
        assert_eq!(
            by_matrices(&stats, "Whole", "Whole"),
            n >= 4,
            "R({n},0) Whole"
        );
        // A vector's few terms are not worth a change of basis of the whole algebra.
        assert!(!by_matrices(&stats, "Vector", "Vector"), "R({n},0) Vector");
        assert!(!by_matrices(&stats, "Scalar", "Whole"), "R({n},0) Scalar");
        // Whichever way, the product is there once.
        for (a, b) in &stats.matrix_products {
            let found = stats
                .products
                .iter()
                .filter(|p| p.0 == BinOp::Gp && &p.1 == a && &p.2 == b)
                .count();
            assert_eq!(found, 1, "R({n},0) {a} * {b}");
        }
    }
}

/// Without the statement no product goes through the matrices, and with
/// `matrix products always;` every geometric product does.
#[test]
fn off_and_always() {
    for n in [3, 5] {
        let none = Vec::<(String, String)>::new();
        assert_eq!(emitted(n, "").matrix_products, none);
        assert_eq!(emitted(n, "matrix inverse;").matrix_products, none);
        let stats = emitted(n, "matrix products always;");
        let products = stats.products.iter().filter(|p| p.0 == BinOp::Gp).count();
        assert_eq!(stats.matrix_products.len(), products, "R({n},0)");
        assert!(by_matrices(&stats, "Vector", "Vector"));
    }
}
