//! The statement `adjoint kernels;` (ADR-070, an experiment): which kernels get an adjoint,
//! that the statement adds to the emitted module without changing the rest of it, what it
//! adds to PGA3D and CGA3D (declared by neither), and which adjoints of their products are
//! products they already have. What the adjoints compute is tested where they are compiled
//! (`gax`'s `tests/adjoint_kernels.rs`), and that each is the transpose of its kernel exactly where
//! it is generated (`gax_gen::adjoints::adjoint` panics otherwise).

use gax_gen::adjoints::{existing, pays};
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

/// PGA3D's points, planes and motors, with `statement`.
fn emitted(statement: &str) -> (String, Stats) {
    let source = format!(
        "algebra a \"A test algebra.\"; basis e0 = 0, e1 = 1, e2 = 1, e3 = 1; \
         kind Scalar = [1]; versor Plane = [e1, e2, e3, e0]; \
         versor Point = [e032, e013, e021, e123]; \
         versor Motor = [1, e23, e31, e12, e01, e02, e03, e0123]; \
         versor Flector = [e1, e2, e3, e0, e032, e013, e021, e123]; {statement}"
    );
    try_emit(&AlgebraSpec::parse(&source).expect("parses"), &config()).expect("emits")
}

#[test]
fn the_statement() {
    let (plain, stats) = emitted("");
    assert!(stats.adjoints.is_empty());
    assert!(!plain.contains("AdjointKernel") && !plain.contains("RECORDS_CALLS"));

    let (with, stats) = emitted("adjoint kernels;");
    let named = |name: &str| stats.adjoints.iter().find(|a| a.name == name);
    // A motor product: 48 multiplications and 40 additions, against 8 outputs and a call;
    // its adjoint is two multiplications a term.
    let product = named("MotorGpMotorAdjointKernel").expect("the motors' product");
    assert_eq!(
        (product.inputs, product.outputs, product.operations),
        (16, 8, 88)
    );
    assert_eq!(product.cost.muls, 96);
    // The sandwiches, by a plain versor and by a `Unit` one, even and odd.
    for name in [
        "SandwichMotorPointAdjointKernel",
        "SandwichUnitMotorPointAdjointKernel",
        "SandwichPlanePointAdjointKernel",
        "SandwichUnitFlectorMotorAdjointKernel",
    ] {
        let sandwich = named(name).unwrap_or_else(|| panic!("{name}"));
        assert!(pays(sandwich.operations, sandwich.inputs, sandwich.outputs));
        // The cheap gradient: no more than four of the kernel's operations.
        let cost = &sandwich.cost;
        assert!(
            cost.muls + cost.adds + cost.negs <= 4 * sandwich.operations,
            "{name}: {cost} for {} operations",
            sandwich.operations
        );
    }
    // A scalar multiple is smaller on the tape as it is.
    assert!(named("ScalarGpMotorAdjointKernel").is_none());
    assert!(named("MotorGpScalarAdjointKernel").is_none());
    // The sandwiches of maps: the map path on one slot entry, a call per entry.
    for name in [
        "SandwichMotorPointMapAdjointKernel",
        "SandwichUnitMotorPointMapAdjointKernel",
        "SandwichPlanePointMapAdjointKernel",
    ] {
        let sandwich = named(name).unwrap_or_else(|| panic!("{name}"));
        assert!(pays(sandwich.operations, sandwich.inputs, sandwich.outputs));
        assert_eq!(sandwich.outputs, 4);
    }
    // A map applied to a value, by the sizes of the kinds (1, 4, 8 and 16 here): a matrix of
    // four rows on a point is 16 multiplications and 12 additions, and its adjoint two
    // multiplications an entry. A map from the scalars is smaller as it is.
    let applied = named("Applied4x4AdjointKernel").expect("a 4 x 4 map applied");
    assert_eq!(
        (applied.inputs, applied.outputs, applied.operations),
        (20, 4, 28)
    );
    assert_eq!(applied.cost.muls, 32);
    assert!(named("Applied8x8AdjointKernel").is_some());
    assert!(named("Applied4x1AdjointKernel").is_none());
    let applied = stats
        .adjoints
        .iter()
        .filter(|a| a.name.starts_with("Applied"))
        .count();
    // Every kind hands its maps applied to those kernels: the five declared and the
    // multivector.
    assert_eq!(
        with.matches("const APPLIES_AS_CALLS: bool = true;").count(),
        6
    );
    // One type per kernel, and one opening per product and sandwich, chosen when the kernel
    // is compiled for a type (the maps applied are chosen in `Of::of`).
    let opening = "if const { <T as gx::Coef>::RECORDS_CALLS } {";
    assert_eq!(
        with.matches(opening).count(),
        stats.adjoints.len() - applied
    );
    assert_eq!(
        with.matches("impl gx::__private::AdjointKernel<").count(),
        stats.adjoints.len()
    );

    // The statement only adds: every line of the plain module is in the other, in order.
    let mut lines = with.lines();
    for line in plain.lines() {
        assert!(lines.any(|l| l == line), "missing or moved: {line}");
    }
}

/// What the statement would add to the standard PGA3D and CGA3D: every adjoint is generated
/// and proved (a generation that fails its proof panics), and the module grows by the
/// factor ADR-070 quotes.
#[test]
fn the_standard_algebras_with_the_statement() {
    for (name, source, kernels, growth) in [
        (
            "pga3d",
            include_str!("../../gax/specs/pga3d.gax"),
            897,
            1.89,
        ),
        (
            "cga3d",
            include_str!("../../gax/specs/cga3d.gax"),
            793,
            3.04,
        ),
    ] {
        let spec = AlgebraSpec::parse(source).expect("parses");
        assert!(!spec.adjoint_kernels, "{name} declares no adjoint kernels");
        let started = std::time::Instant::now();
        let (plain, stats) = try_emit(&spec, &config()).expect("emits");
        let without = started.elapsed();
        assert!(stats.adjoints.is_empty());
        let started = std::time::Instant::now();
        let spec = AlgebraSpec::parse(&format!("{source}\nadjoint kernels;")).expect("parses");
        let (with, stats) = try_emit(&spec, &config()).expect("emits");
        let kernels_of = |starts: &str, ends: &str| {
            stats
                .adjoints
                .iter()
                .filter(|a| a.name.starts_with(starts) && a.name.ends_with(ends))
                .count()
        };
        let applied = kernels_of("Applied", "");
        let of_maps = kernels_of("Sandwich", "MapAdjointKernel");
        let sandwiches = kernels_of("Sandwich", "") - of_maps;
        let products = stats.adjoints.len() - applied - of_maps - sandwiches;
        let recorded: usize = stats.adjoints.iter().map(|a| a.operations).sum();
        let entries: usize = stats.adjoints.iter().map(|a| a.outputs + 1).sum();
        println!(
            "{name}: {} bytes generated in {without:.1?}, {} with the statement ({:.2} times) in {:.1?}; {products} of {} products, {sandwiches} of {} sandwiches of values and {of_maps} of maps are calls, and {applied} sizes of a map applied; their {recorded} operations become {entries} entries",
            plain.len(),
            with.len(),
            with.len() as f64 / plain.len() as f64,
            started.elapsed(),
            stats.products.len(),
            stats.sandwiches.len(),
        );
        let grown = with.len() as f64 / plain.len() as f64;
        if std::env::var_os("GAX_ADJOINTS_REPORT").is_none() {
            assert_eq!(stats.adjoints.len(), kernels, "{name}");
            assert!((grown - growth).abs() < 0.01, "{name}: {grown}");
        }
    }
}

/// Which adjoints are kernels the algebra has: in a Euclidean algebra every one (the scalar
/// product pairs every kind with itself); in PGA3D, whose metric is degenerate, those of the
/// products that do not use the metric, through complements; in CGA3D every one again,
/// through the pairing of the null basis.
#[test]
fn the_adjoints_that_are_kernels_already() {
    for (name, source, expected) in [
        (
            "vga3d",
            include_str!("../../gax/specs/vga3d.gax"),
            (1490, 1452, 224, 472),
        ),
        (
            "pga3d",
            include_str!("../../gax/specs/pga3d.gax"),
            (2630, 2436, 1606, 752),
        ),
        (
            "cga3d",
            include_str!("../../gax/specs/cga3d.gax"),
            (1778, 1600, 1136, 554),
        ),
    ] {
        let spec = AlgebraSpec::parse(source).expect("parses");
        let all = existing(&spec);
        let found = all.iter().filter(|e| e.by.is_some()).count();
        let complements = all.iter().filter(|e| e.complements).count();
        let projected = all.iter().filter(|e| e.projected).count();
        println!(
            "{name}: {found} of {} adjoints are kernels of the algebra, {complements} of them through complements, {projected} with the result projected",
            all.len()
        );
        for op in BinOp::ALL {
            let of: Vec<_> = all.iter().filter(|e| e.op == op).collect();
            let found: Vec<_> = of.iter().filter(|e| e.by.is_some()).collect();
            let same = found
                .iter()
                .filter(|e| e.by.as_ref().is_some_and(|by| by.0 == op))
                .count();
            println!(
                "  {op:?}: {} of {}, {same} by the same operation",
                found.len(),
                of.len()
            );
            if let Some(missing) = of.iter().find(|e| e.by.is_none()) {
                println!(
                    "    not found, for one: {} {op:?} {}, the adjoint of the {}",
                    missing.left,
                    missing.right,
                    if missing.of_left { "left" } else { "right" }
                );
            }
        }
        if std::env::var_os("GAX_ADJOINTS_REPORT").is_none() {
            assert_eq!(
                (all.len(), found, complements, projected),
                expected,
                "{name}"
            );
        }
    }
}
