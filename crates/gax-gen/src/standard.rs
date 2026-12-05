//! The declarations of the standard algebras shipped in the `gax` crate, by module name: what
//! `algebra!` reads for a `subalgebra` statement (ADR-057), where the macro has to know another
//! algebra's kinds.
//!
//! The declarations are files of the `gax` crate (`crates/gax/specs`), read here by a path
//! inside the repository: a package of this crate alone would need them moved into it.

use crate::spec::AlgebraSpec;

/// The standard algebras: module name and declaration (`crates/gax/specs/{name}.gax`).
pub const SPECS: &[(&str, &str)] = &[
    ("vga2d", include_str!("../../gax/specs/vga2d.gax")),
    ("vga3d", include_str!("../../gax/specs/vga3d.gax")),
    ("pga2d", include_str!("../../gax/specs/pga2d.gax")),
    ("pga3d", include_str!("../../gax/specs/pga3d.gax")),
    ("sta2d", include_str!("../../gax/specs/sta2d.gax")),
    ("sta", include_str!("../../gax/specs/sta.gax")),
    ("cga2d", include_str!("../../gax/specs/cga2d.gax")),
    ("cga3d", include_str!("../../gax/specs/cga3d.gax")),
    ("stap", include_str!("../../gax/specs/stap.gax")),
    ("csta", include_str!("../../gax/specs/csta.gax")),
];

/// The names of the standard algebras.
pub fn names() -> impl Iterator<Item = &'static str> {
    SPECS.iter().map(|(name, _)| *name)
}

/// The standard algebra of that module name, parsed.
///
/// # Panics
/// If a shipped declaration does not parse (a bug: gax's own build parses them all).
pub fn spec(name: &str) -> Option<AlgebraSpec> {
    let (_, source) = SPECS.iter().find(|(n, _)| *n == name)?;
    Some(AlgebraSpec::parse(source).unwrap_or_else(|e| panic!("specs/{name}.gax: {e}")))
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_standard_algebra_parses_under_its_name() {
        for name in super::names() {
            assert_eq!(super::spec(name).unwrap().name, name);
        }
        assert!(super::spec("r3").is_none());
    }
}
