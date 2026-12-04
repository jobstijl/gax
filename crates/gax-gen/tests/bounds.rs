//! The lower bounds of ADR-064 on the programs the generator emits (`Config::bounds`), for a
//! family of small algebras: every fused kernel has its two bounds, none is above what its
//! program spends (`Bound::of` asserts that while it emits; here it is read back), and those of
//! a quaternion's rotation are the ones derived by hand.

use gax_gen::bounds::Bound;
use gax_gen::emit::{Config, SandwichStat, Stats, try_emit};
use gax_gen::spec::AlgebraSpec;

fn emitted(declarations: &str, bounds: bool) -> Stats {
    let source = format!("algebra a \"A test algebra.\"; {declarations}");
    let spec = AlgebraSpec::parse(&source).expect("parses");
    let config = Config {
        core: "::gax".into(),
        batch: None,
        check_units: None,
        gpu: None,
        bounds,
    };
    try_emit(&spec, &config).expect("emits").1
}

/// Euclidean space: reflections and the quaternions.
const SPACE: &str = "basis e1 = 1, e2 = 1, e3 = 1; versor Vector = [e1, e2, e3]; \
                     versor Rotor = [1, e23, e31, e12];";

/// Metrics of every kind: definite, indefinite, with a null direction, on a null basis.
const ALGEBRAS: [&str; 6] = [
    SPACE,
    "basis e1 = 1, e2 = 1; versor Vector = [e1, e2]; versor Rotor = [1, e12];",
    "basis e1 = 1, e2 = -1; versor Vector = [e1, e2]; versor Rotor = [1, e12];",
    "basis e0 = 0, e1 = 1, e2 = 1; versor Line = [e0, e1, e2]; \
     versor Motor = [1, e01, e02, e12];",
    "basis e1 = 1, eo = 0, ei = 0; metric eo ei = -1; versor Vector = [e1, eo, ei]; \
     versor Even = [1, e1o, e1i, eoi];",
    "basis e1 = 1, e2 = 1, e3 = 1, e4 = -1; versor Vector = [e1, e2, e3, e4]; \
     kind Bivector = [e12, e13, e14, e23, e24, e34];",
];

fn kernel<'a>(stats: &'a Stats, versor: &str, passenger: &str, unit: bool) -> &'a SandwichStat {
    stats
        .sandwiches
        .iter()
        .find(|s| s.versor == versor && s.passenger == passenger && s.unit == unit)
        .unwrap_or_else(|| panic!("no kernel {versor} >> {passenger}"))
}

/// Every kernel of the small algebras has both bounds, and no program is under its own.
#[test]
fn every_kernel_has_its_bounds() {
    for declarations in ALGEBRAS {
        let stats = emitted(declarations, true);
        assert!(stats.sandwiches.len() >= 8, "{declarations}");
        for s in &stats.sandwiches {
            let name = format!("{declarations}: {} >> {}", s.versor, s.passenger);
            for bound in [s.value_bound, s.map_bound] {
                let Bound {
                    at_least,
                    multiplications,
                    ranks,
                } = bound.unwrap_or_else(|| panic!("{name}: no bound"));
                assert!(at_least >= 1, "{name}");
                assert!(at_least <= multiplications, "{name}");
                // A rank is at most the size of either side of its flattening.
                assert!(ranks.versor <= ranks.versor_coefficients, "{name}");
                assert!(ranks.passenger <= ranks.passenger_coefficients, "{name}");
                assert!(ranks.lower_bound_without_mixed() <= ranks.lower_bound());
            }
        }
    }
}

/// A quaternion rotating a vector: the value path's bound is 6 and the matrix's 9, its nine
/// entries being independent quadratic forms (ADR-064 works both out). With a unit quaternion
/// the kernel is reduced by the unit condition and is another polynomial, with its own bounds.
#[test]
fn a_rotation() {
    let stats = emitted(SPACE, true);
    let rotation = kernel(&stats, "Rotor", "Vector", false);
    assert_eq!(rotation.value_bound.expect("a bound").at_least, 6);
    assert_eq!(rotation.map_bound.expect("a bound").at_least, 9);
    let unit = kernel(&stats, "Rotor", "Vector", true);
    assert!(unit.value_bound.is_some() && unit.map_bound.is_some());
    // A scalar goes to itself times the norm: four squares in the generated program, and a
    // bound of two, which a rank cannot tell from the product of two linear forms.
    let norm = kernel(&stats, "Rotor", "Scalar", false);
    assert_eq!(norm.map_bound.expect("a bound").at_least, 2);
}

/// The bounds are a report: asking for them changes no emitted code, and without the option
/// none is computed.
#[test]
fn the_option_changes_no_code() {
    let source = format!("algebra a \"A test algebra.\"; {SPACE}");
    let spec = AlgebraSpec::parse(&source).expect("parses");
    let emit = |bounds: bool| {
        let config = Config {
            core: "::gax".into(),
            batch: None,
            check_units: None,
            gpu: None,
            bounds,
        };
        try_emit(&spec, &config).expect("emits")
    };
    let (with, without) = (emit(true), emit(false));
    assert!(with.0 == without.0, "the bounds changed the emitted code");
    assert!(
        without
            .1
            .sandwiches
            .iter()
            .all(|s| s.value_bound.is_none() && s.map_bound.is_none())
    );
}
