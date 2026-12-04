//! The statement `schemes;` (ADR-065): which products get a scheme of fewer multiplications,
//! and that the statement adds to the emitted module without changing the rest of it. What
//! the schemes compute is tested where they are compiled (`gax`'s `tests/schemes.rs`), and
//! that each is its table exactly in `gax_gen::schemes` itself.

use gax_gen::emit::{Config, Stats, try_emit};
use gax_gen::schemes::MIN_COST;
use gax_gen::spec::AlgebraSpec;

/// PGA3D's rotors (the quaternions), its motors (the dual quaternions) and the rotors of one
/// plane (the complex numbers), with `statement`.
fn emitted(statement: &str) -> (String, Stats) {
    let source = format!(
        "algebra a \"A test algebra.\"; basis e0 = 0, e1 = 1, e2 = 1, e3 = 1; \
         kind Scalar = [1]; kind Planar = [1, e12]; kind Rotor = [1, e23, e31, e12]; \
         kind Motor = [1, e23, e31, e12, e01, e02, e03, e0123]; {statement}"
    );
    let config = Config {
        core: "::gax".into(),
        batch: Some(String::new()),
        check_units: None,
        gpu: None,
        bounds: false,
    };
    try_emit(&AlgebraSpec::parse(&source).expect("parses"), &config).expect("emits")
}

#[test]
fn the_statement() {
    let (plain, stats) = emitted("");
    assert_eq!(stats.schemes, Vec::<String>::new());
    assert!(!plain.contains("by_scheme"));

    // The rotors and the motors have a scheme; the scalars and the whole algebra (16
    // coefficients) have none, and the complex numbers' is not for any type by its cost.
    let (by_cost, stats) = emitted("schemes;");
    let mut kinds = stats.schemes.clone();
    kinds.sort();
    assert_eq!(kinds, ["Motor", "Rotor"]);
    assert!(
        by_cost.contains("fn rotor_rotor_by_scheme<T: gx::Coef>(a: &[T; 4], b: &[T; 4]) -> [T; 4]")
    );
    assert!(
        by_cost.contains("fn motor_motor_by_scheme<T: gx::Coef>(a: &[T; 8], b: &[T; 8]) -> [T; 8]")
    );
    // Chosen per coefficient type, when the product is compiled for it.
    let choice = format!("if const {{ <T as gx::Coef>::MUL_COST >= {MIN_COST} }} {{");
    assert_eq!(by_cost.matches(&choice).count(), 2);

    assert!(!by_cost.contains("fn planar_planar_by_scheme"));

    let (always, stats) = emitted("schemes always;");
    assert_eq!(stats.schemes.len(), 3);
    assert_eq!(always.matches("if const { true } {").count(), 3);
    assert!(
        always
            .contains("fn planar_planar_by_scheme<T: gx::Coef>(a: &[T; 2], b: &[T; 2]) -> [T; 2]")
    );

    // The statement only adds: every line of the plain module is in the others, in order.
    for with in [&by_cost, &always] {
        let mut lines = with.lines();
        for line in plain.lines() {
            assert!(lines.any(|l| l == line), "missing or moved: {line}");
        }
    }
}
