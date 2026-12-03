//! Code through the matrix representation (docs/design.md, ADR-061 and ADR-062): the inverse
//! by LU, and the geometric product as a product of matrices.
//!
//! The inverse is emitted only for an algebra that declares `matrix inverse;`, for the kinds
//! whose inverse would otherwise be Shirokov's (no closed form) and whose product closure is
//! the whole algebra or its even part, on a metric [`Representation`] handles. The code is the
//! two linear programs of the representation, as private functions of the kind, around
//! `gax-core`'s `division::inverse`.
//!
//! The product is emitted for an algebra that declares `matrix products;`, in place of the
//! table of terms, where [`worth`] finds the matrices cheaper: the programs as functions of
//! the module, one per kind, around `division::matmul`.

use crate::emit::kind_literal;
use crate::kernel::snake;
use crate::representation::{Field, Linear, Part, Representation};
use crate::spec::{AlgebraSpec, KindSpec, MatrixProducts};
use std::collections::BTreeSet;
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

/// "real", "complex" or "quaternion".
fn field_name(field: Field) -> &'static str {
    match field {
        Field::Real => "real",
        Field::Complex => "complex",
        Field::Quaternion => "quaternion",
    }
}

/// The body of `φ` on the coefficients `c`: the statements of its program, and the matrices
/// as the value.
fn forward_body(r: &Representation, program: &Linear) -> String {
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
    format!("{lets}        [\n{blocks}        ]\n")
}

/// The body of `φ⁻¹` on the matrices `m`: the statements of its program, and the coefficients
/// as the value.
fn backward_body(r: &Representation, program: &Linear) -> String {
    let (lets, outputs) = program.emit("        ", &|i| entry_part(r, i));
    let lines: String = outputs.iter().fold(String::new(), |mut s, o| {
        let _ = writeln!(s, "            {o},");
        s
    });
    format!("{lets}        [\n{lines}        ]\n")
}

/// The function `matrix_form`: `φ` on the kind's coefficients.
fn forward_fn(r: &Representation, program: &Linear, what: &str) -> String {
    let (sums, scalings) = program.cost();
    format!(
        "    /// `φ(x)`: {what} as the matrices of the representation (ADR-061), exactly: {sums}\n    /// sums and {scalings} halvings.\n    #[inline]\n    fn matrix_form(c: &[T; {len}]) -> {ty} {{\n        T::vectorize(#[inline(always)] move || {{\n{body}        }})\n    }}\n\n",
        len = program.inputs,
        ty = matrices_type(r),
        body = forward_body(r, program),
    )
}

/// The function `of_matrix_form`: `φ⁻¹` onto the coefficients of the kind `en`.
fn backward_fn(r: &Representation, program: &Linear, en: &str) -> String {
    let (sums, scalings) = program.cost();
    format!(
        "    /// `φ⁻¹`: the coefficients of the `{en}` with these matrices (ADR-061): {sums} sums and\n    /// {scalings} scalings by a power of two.\n    #[inline]\n    fn of_matrix_form(m: &{ty}) -> [T; {len}] {{\n        T::vectorize(#[inline(always)] move || {{\n{body}        }})\n    }}\n\n",
        ty = matrices_type(r),
        len = program.outputs.len(),
        body = backward_body(r, program),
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
    let field = field_name(r.field);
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

/// What a geometric product through the matrices costs: the multiply-adds of the matrix
/// products, and the additions, subtractions and scalings of the three changes of basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProductCost {
    /// The multiplications of the matrix products, each with an addition:
    /// `blocks · N³ · dim(field)²`.
    pub multiplications: usize,
    /// The additions, subtractions and scalings of `φ` on both factors and of `φ⁻¹`.
    pub sums: usize,
}

impl ProductCost {
    fn of(r: &Representation, programs: [&Linear; 3]) -> ProductCost {
        let d = r.field.dim();
        ProductCost {
            multiplications: r.blocks * r.size.pow(3) * d * d,
            sums: programs.iter().map(|p| p.cost().0 + p.cost().1).sum(),
        }
    }

    /// Whether a product with a table of `terms` terms is cheaper through the matrices: the
    /// rule of `matrix products;`, from the timings of docs/performance.md ("Products in
    /// matrices").
    pub(crate) fn worth(self, terms: usize) -> bool {
        WORTH_TERM * terms > WORTH_OPERATION * (self.multiplications + self.sums) + WORTH_FIXED
    }
}

/// The weights of [`ProductCost::worth`], fitted to the timings of docs/performance.md
/// ("Products in matrices": `f64` and `f32`, the even parts and the whole algebras of 4D to
/// 9D): four terms of a table cost what three operations through the matrices do (the
/// multiply-adds of the matrix product and the sums of the changes of basis, which the
/// timings do not tell apart), and going through the matrices at all costs about fifty terms.
/// That puts the crossover where it was measured: the even part of 4D, 64 terms, keeps its
/// table (through the matrices it takes 1.3 to 1.4 times as long), and the whole algebra of 4D and
/// the even part of 5D, 256 terms, take the matrices (1.3 to 1.4 times faster).
const WORTH_TERM: usize = 4;
const WORTH_OPERATION: usize = 3;
const WORTH_FIXED: usize = 200;

/// The representation a product of the kinds `a` and `b` into `out` goes through, and its
/// name in the functions: the even part's where all three hold only even blades, the whole
/// algebra's otherwise. `None` where the metric has none.
fn product_representation(
    spec: &AlgebraSpec,
    a: &KindSpec,
    b: &KindSpec,
    out: &KindSpec,
) -> Option<(Representation, &'static str)> {
    let even = |k: &KindSpec| {
        k.layout
            .blades
            .iter()
            .all(|(m, _)| m.count_ones().is_multiple_of(2))
    };
    let (part, name) = if even(a) && even(b) && even(out) {
        (Part::Even, "even")
    } else {
        (Part::Whole, "whole")
    };
    Some((Representation::new(&spec.algebra, part)?, name))
}

/// The geometric product of the kinds `a` and `b`, whose result is the kind `out`, through the
/// matrix representation (ADR-062): the impl of `Gp`, with the functions it calls that
/// `written` does not hold yet. `None` where the algebra does not ask for it, its metric has
/// no representation, or the table of `terms` terms is the cheaper way.
///
/// Extensors with open slots take the product entry by entry (`by_entries`).
pub(crate) fn product(
    spec: &AlgebraSpec,
    a: &KindSpec,
    b: &KindSpec,
    out: &KindSpec,
    terms: usize,
    written: &mut BTreeSet<String>,
) -> Option<String> {
    if spec.matrix_products == MatrixProducts::Off {
        return None;
    }
    let (r, part) = product_representation(spec, a, b, out)?;
    let (fa, fb, back) = (
        r.forward(&a.layout),
        r.forward(&b.layout),
        r.backward(&out.layout),
    );
    let cost = ProductCost::of(&r, [&fa, &fb, &back]);
    if spec.matrix_products == MatrixProducts::Measured && !cost.worth(terms) {
        return None;
    }
    let (an, bn, on) = (&a.name, &b.name, &out.name);
    let ty = matrices_type(&r);
    let mut code = String::new();
    // `φ` of each factor's kind and `φ⁻¹` onto the result's, once per kind and part.
    let mut to_matrices = |kind: &str, program: &Linear| -> String {
        let name = format!("{}_to_{part}_matrices", snake(kind));
        if written.insert(name.clone()) {
            let (sums, scalings) = program.cost();
            let _ = write!(
                code,
                "/// `φ` on the coefficients of a `{kind}`: its matrices in the representation of the\n/// {part} algebra (ADR-061), exactly: {sums} sums and {scalings} halvings.\n#[inline]\nfn {name}<T: Coef>(c: &[T; {len}]) -> {ty} {{\n    T::vectorize(#[inline(always)] move || {{\n{body}    }})\n}}\n\n",
                len = program.inputs,
                body = forward_body(&r, program),
            );
        }
        name
    };
    let to_a = to_matrices(an, &fa);
    let to_b = to_matrices(bn, &fb);
    let of_out = format!("{}_of_{part}_matrices", snake(on));
    if written.insert(of_out.clone()) {
        let (sums, scalings) = back.cost();
        let _ = write!(
            code,
            "/// `φ⁻¹`: the coefficients of the `{on}` in these matrices of the {part} algebra (ADR-061):\n/// {sums} sums and {scalings} scalings by a power of two.\n#[inline]\nfn {of_out}<T: Coef>(m: &{ty}) -> [T; {len}] {{\n    T::vectorize(#[inline(always)] move || {{\n{body}    }})\n}}\n\n",
            len = back.outputs.len(),
            body = backward_body(&r, &back),
        );
    }
    // The product of this pair of kinds. (Two pairs whose names run together alike get
    // different names.)
    let mut helper = format!("{}_{}_by_matrices", snake(an), snake(bn));
    if !written.insert(helper.clone()) {
        helper = format!("{helper}_{}", written.len());
        written.insert(helper.clone());
    }
    let (n, entry) = (r.size, entry_type(r.field));
    let products = (0..r.blocks)
        .map(|block| {
            format!("gx::__private::division::matmul::<T, {entry}, {n}>(&x[{block}], &y[{block}])")
        })
        .collect::<Vec<_>>()
        .join(", ");
    let field = field_name(r.field);
    let matrices = if r.blocks == 1 {
        format!("a product of {n} × {n} {field} matrices")
    } else {
        format!("two products of {n} × {n} {field} matrices")
    };
    let (na, nb, no) = (a.layout.len(), b.layout.len(), out.layout.len());
    let _ = write!(
        code,
        "/// `a b` on the coefficients of a `{an}` and a `{bn}`, as {matrices} (ADR-062):\n/// {mul} multiply-adds and {sums} sums, for a table of {terms} terms. The changes to matrices and\n/// back are sums and powers of two; the product rounds as a matrix product does, so a\n/// coefficient that the table leaves exactly zero is rounding noise here (docs/numerics.md).\n#[inline]\nfn {helper}<T: Coef>(a: &[T; {na}], b: &[T; {nb}]) -> [T; {no}] {{\n    T::vectorize(#[inline(always)] move || {{\n        let (x, y) = ({to_a}(a), {to_b}(b));\n        let m = [{products}];\n        {of_out}(&m)\n    }})\n}}\n\n",
        mul = cost.multiplications,
        sums = cost.sums,
    );
    let oo = "gx::orientation::Times<OA, OB>";
    let _ = write!(
        code,
        "impl<S1: Slots, S2: Slots, T: Coef, OA: gx::Orientation, OB: gx::Orientation> Gp<{bn}<S2, T, OB>> for {an}<S1, T, OA> {{\n    type Output = {on}<Cat<S1, S2>, T, {oo}>;\n    #[inline]\n    fn gp(self, rhs: {bn}<S2, T, OB>) -> {on}<Cat<S1, S2>, T, {oo}> {{\n        gx::__private::by_entries(&self, &rhs, |x, y| -> {on}<(), T, {oo}> {{\n            {literal}\n        }})\n    }}\n}}\n\n",
        literal = kind_literal(on, &format!("{helper}(&x.c, &y.c)")),
    );
    Some(code)
}
