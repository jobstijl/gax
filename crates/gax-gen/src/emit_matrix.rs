//! Methods through the matrix representation (docs/design.md, ADR-061): the inverse by LU.
//!
//! Emitted only for an algebra that declares `matrix inverse;`, for the kinds whose inverse
//! would otherwise be Shirokov's (no closed form) and whose product closure is the whole
//! algebra or its even part, on a metric [`Representation`] handles. The code is the two
//! linear programs of the representation, as private functions of the kind, around
//! `gax-core`'s `division::inverse`.

use crate::representation::{Field, Linear, Part, Representation};
use crate::spec::{AlgebraSpec, KindSpec};
use std::fmt::Write as _;

/// The Rust type of an entry.
fn entry_type(field: Field) -> &'static str {
    match field {
        Field::Real => "T",
        Field::Complex => "gx::Complex<T>",
        Field::Quaternion => "gx::__private::division::Quaternion<T>",
    }
}

/// An entry from the expressions of its parts.
fn entry_value(field: Field, parts: &[String]) -> String {
    match field {
        Field::Real => parts[0].clone(),
        Field::Complex => format!("gx::Complex {{ re: {}, im: {} }}", parts[0], parts[1]),
        Field::Quaternion => format!(
            "gx::__private::division::Quaternion {{ w: {}, x: {}, y: {}, z: {} }}",
            parts[0], parts[1], parts[2], parts[3]
        ),
    }
}

/// The expression of a part of an entry of the matrices `m`.
fn entry_part(r: &Representation, index: usize) -> String {
    let (n, d) = (r.size, r.field.dim());
    let (part, at) = (index % d, index / d);
    let (block, row, column) = (at / (n * n), at / n % n, at % n);
    let field = match r.field {
        Field::Real => "",
        Field::Complex => [".re", ".im"][part],
        Field::Quaternion => [".w", ".x", ".y", ".z"][part],
    };
    format!("m[{block}][{row}][{column}]{field}")
}

/// The type of the matrices of a representation.
fn matrices_type(r: &Representation) -> String {
    let n = r.size;
    format!("[[[{}; {n}]; {n}]; {}]", entry_type(r.field), r.blocks)
}

/// The function `matrix_form`: `φ` on the kind's coefficients.
fn forward_fn(r: &Representation, program: &Linear, what: &str) -> String {
    let (n, d) = (r.size, r.field.dim());
    let (lets, outputs) = program.emit("        ", &|i| format!("c[{i}]"));
    let mut blocks = String::new();
    for block in 0..r.blocks {
        blocks.push_str("            [\n");
        for row in 0..n {
            let entries: Vec<String> = (0..n)
                .map(|column| {
                    let at = ((block * n + row) * n + column) * d;
                    entry_value(r.field, &outputs[at..at + d])
                })
                .collect();
            let _ = writeln!(blocks, "                [{}],", entries.join(", "));
        }
        blocks.push_str("            ],\n");
    }
    let (sums, scalings) = program.cost();
    format!(
        "    /// `φ(x)`: {what} as the matrices of the representation (ADR-061), exactly: {sums}\n    /// sums and {scalings} halvings.\n    #[inline]\n    fn matrix_form(c: &[T; {len}]) -> {ty} {{\n        T::vectorize(#[inline(always)] move || {{\n{lets}        [\n{blocks}        ]\n        }})\n    }}\n\n",
        len = program.inputs,
        ty = matrices_type(r),
    )
}

/// The function `of_matrix_form`: `φ⁻¹` onto the coefficients of the kind `en`.
fn backward_fn(r: &Representation, program: &Linear, en: &str) -> String {
    let (lets, outputs) = program.emit("        ", &|i| entry_part(r, i));
    let (sums, scalings) = program.cost();
    let lines: String = outputs.iter().fold(String::new(), |mut s, o| {
        let _ = writeln!(s, "            {o},");
        s
    });
    format!(
        "    /// `φ⁻¹`: the coefficients of the `{en}` with these matrices (ADR-061): {sums} sums and\n    /// {scalings} scalings by a power of two.\n    #[inline]\n    fn of_matrix_form(m: &{ty}) -> [T; {len}] {{\n        T::vectorize(#[inline(always)] move || {{\n{lets}        [\n{lines}        ]\n        }})\n    }}\n\n",
        ty = matrices_type(r),
        len = outputs.len(),
    )
}

/// The representation an inverse of `k` can go through, with the kind `e` its inverse is a
/// value of: `e` holds the whole algebra or exactly its even part, and the metric has a
/// representation.
fn representation(spec: &AlgebraSpec, e: &KindSpec) -> Option<Representation> {
    let n = spec.algebra.dim();
    let support = e.layout.support();
    let part = if support.len() == 1 << n {
        Part::Whole
    } else if n > 0
        && support.len() == 1 << (n - 1)
        && support.iter().all(|m| m.count_ones().is_multiple_of(2))
    {
        Part::Even
    } else {
        return None;
    };
    Representation::new(&spec.algebra, part)
}

/// `inverse` and `try_inverse` of the kind `k` by LU in the matrix representation of `e`, the
/// kind of its product closure. `None` (nothing written) where there is no representation.
pub(crate) fn inverse(
    spec: &AlgebraSpec,
    k: &KindSpec,
    e: &KindSpec,
    eo: &str,
    body: &mut String,
) -> Option<String> {
    let r = representation(spec, e)?;
    let (forward, backward) = (r.forward(&k.layout), r.backward(&e.layout));
    let (en, name, n) = (&e.name, &k.name, r.size);
    let field = match r.field {
        Field::Real => "real",
        Field::Complex => "complex",
        Field::Quaternion => "quaternion",
    };
    let matrices = if r.blocks == 1 {
        format!("a {n} × {n} {field} matrix")
    } else {
        format!("two {n} × {n} {field} matrices")
    };
    let what = if k.name == e.name {
        format!("the coefficients of a `{name}`")
    } else {
        format!("the coefficients of a `{name}`, a part of `{en}`,")
    };
    body.push_str(&forward_fn(&r, &forward, &what));
    body.push_str(&backward_fn(&r, &backward, en));
    let blocks = |f: &dyn Fn(usize) -> String| -> String {
        (0..r.blocks).map(f).collect::<Vec<_>>().join(", ")
    };
    let inverses = blocks(&|b| format!("gx::__private::division::inverse(&m[{b}])"));
    let residuals = blocks(&|b| format!("gx::__private::division::residual(&m[{b}], &w[{b}])"));
    let _ = write!(
        body,
        "    /// The inverse under the geometric product, by LU factorization in the matrix representation\n    /// of `{en}` (no closed form for `{name}` here): `{en}` is the algebra of {matrices_of}, the\n    /// change to matrices and back is exact (sums and powers of two), and the factorization pivots\n    /// by rows (docs/design.md, ADR-061). Not finite where `x` has no inverse.\n    #[inline]\n    pub fn inverse(self) -> {en}<(), T, O> {{\n        T::vectorize(#[inline(always)] move || {{\n        let m = Self::matrix_form(&self.c);\n        let w = [{inverses}];\n        let mut y = {en}::<(), T{eo}>::zero();\n        y.c = Self::of_matrix_form(&w);\n        y.with_orientation()\n        }})\n    }}\n\n",
        matrices_of = matrices_plural(&matrices),
    );
    let _ = write!(
        body,
        "    /// [`inverse`](Self::inverse), or `None` where it fails: where a coefficient of the\n    /// residual `x x⁻¹ − 1` is above `√ε`, in any lane, or the inverse is not finite. (The\n    /// residual is that of the matrices, `φ(x) φ(x)⁻¹ − 1`, taken back to `{en}`: the test of\n    /// the iterative solvers, as for Shirokov's inverse.)\n    #[inline]\n    pub fn try_inverse(self) -> Option<{en}<(), T, O>> {{\n        let (c, r) = T::vectorize(#[inline(always)] move || {{\n            let m = Self::matrix_form(&self.c);\n            let w = [{inverses}];\n            let r = [{residuals}];\n            (Self::of_matrix_form(&w), Self::of_matrix_form(&r))\n        }});\n        let tol = T::epsilon().sqrt();\n        if r.iter().all(|&c| T::all_lt(c.abs(), tol)) {{\n            let mut y = {en}::<(), T{eo}>::zero();\n            y.c = c;\n            let y: {en}<(), T, O> = y.with_orientation();\n            Some(y).filter(gx::Extensor::is_finite)\n        }} else {{\n            None\n        }}\n    }}\n\n",
    );
    Some(en.clone())
}

/// "a 4 × 4 complex matrix" as what an algebra is the algebra of: "the 4 × 4 complex matrices",
/// "pairs of 4 × 4 real matrices".
fn matrices_plural(matrices: &str) -> String {
    match matrices.strip_prefix("a ") {
        Some(one) => format!("the {}", one.replace("matrix", "matrices")),
        None => matrices.replace("two ", "pairs of "),
    }
}
