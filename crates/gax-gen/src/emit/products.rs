//! The products of pairs of kinds, the unary operations, and division.

use super::{
    Emitter, IMPL_ALL, INLINE_MAX, TERMS_MAX, UNROLL_MAX, kind_literal, term_loop, term_table,
    zero_slots,
};
use crate::algebra::AlgebraError;
use crate::spec::{AlgebraSpec, KindSpec};
use crate::table::{BinOp, Term2, UnOp, blade_binop, unop_support, unop_table};
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// The kernel of the product `op` of kinds `a` and `b`: the kind that takes the result and the
/// table of its terms into that kind, `None` where the product is zero or no declared kind
/// holds it (an algebra with `no Multivector`). The pairs of blades are multiplied once, and
/// only while a kind holds the blades found: they only grow, so the first row that leaves
/// every kind ends it (a 16D bivector times a bivector has 14 400 pairs and a result of grades
/// 0, 2 and 4, which nothing holds after the first row).
///
/// # Errors
/// Where the kernel has more than [`TERMS_MAX`] terms (found while a kind still holds the
/// result): it is over the budget (ADR-060).
pub(crate) fn product_kernel(
    spec: &AlgebraSpec,
    op: BinOp,
    a: &KindSpec,
    b: &KindSpec,
) -> Result<Option<(KindSpec, Vec<Term2>)>, AlgebraError> {
    let alg = &spec.algebra;
    let mut support = BTreeSet::new();
    // `(left, right, blade, coefficient)`, the operands' stored signs applied.
    let mut found: Vec<(usize, usize, u32, i64)> = Vec::new();
    for (i, &(ma, sa)) in a.layout.blades.iter().enumerate() {
        let before = support.len();
        for (j, &(mb, sb)) in b.layout.blades.iter().enumerate() {
            for (m, c) in blade_binop(alg, op, ma, mb) {
                support.insert(m);
                found.push((i, j, m, sa * sb * c));
            }
        }
        if support.len() != before && spec.result_kind(&support, &[a, b]).is_none() {
            return Ok(None);
        }
        if found.len() > TERMS_MAX {
            return Err(over_budget(spec, op, a, b, found.len(), i + 1));
        }
    }
    let Some(out) = spec.result_kind(&support, &[a, b]) else {
        return Ok(None);
    };
    if support.is_empty() {
        return Ok(None);
    }
    let index = out.layout.index();
    let mut terms: Vec<Term2> = found
        .into_iter()
        .map(|(i, j, m, c)| {
            // The output coefficient multiplies `so e_m`: the coefficient of `out[o]` is `c so`.
            let (o, so) = index[&m];
            Term2 {
                o,
                i,
                j,
                coef: c * so,
            }
        })
        .collect();
    terms.sort();
    Ok(Some((out.clone(), terms)))
}

/// The error for a product kernel over [`TERMS_MAX`] (`terms` found in the first `rows`
/// coefficients of `a`), naming the kinds and what to declare instead.
fn over_budget(
    spec: &AlgebraSpec,
    op: BinOp,
    a: &KindSpec,
    b: &KindSpec,
    terms: usize,
    rows: usize,
) -> AlgebraError {
    let full = spec.algebra.blade_count();
    let dense = |k: &KindSpec| k.layout.len() == full;
    let advice = if dense(a) || dense(b) {
        "declare `no Multivector;` and the kinds you compute with"
    } else {
        "declare smaller kinds, or a `slot` where a kind only fills slots of maps"
    };
    let so_far = if rows < a.layout.len() {
        format!(" in the first {rows} of {}'s coefficients", a.name)
    } else {
        String::new()
    };
    AlgebraError(format!(
        "the product `{} {} {}` ({} x {} coefficients) has {terms} terms{so_far}, over the \
         budget of {TERMS_MAX} (the full product of a 9D algebra): {advice}",
        a.name,
        op.names().2,
        b.name,
        a.layout.len(),
        b.layout.len()
    ))
}

impl Emitter<'_> {
    /// `angle_between` on the vector kinds of an algebra whose metric is positive semidefinite
    /// (VGA, PGA, and such `algebra!` declarations), from the products already emitted.
    pub(super) fn angles(&mut self) {
        let alg = &self.spec.algebra;
        let n = alg.dim();
        let squares: Vec<i64> = (0..n).map(|i| alg.metric()[i][i]).collect();
        if !alg.is_diagonal() || squares.iter().any(|&q| q < 0) || squares.iter().all(|&q| q == 0) {
            return;
        }
        for k in
            self.spec.kinds.iter().filter(|k| {
                k.operand && k.layout.len() >= 2 && k.layout.grades().iter().eq([1].iter())
            })
        {
            let product = |op: BinOp| {
                self.stats
                    .products
                    .iter()
                    .find(|(o, a, b, _)| *o == op && *a == k.name && *b == k.name)
                    .map(|(_, _, _, c)| c.clone())
            };
            let (Some(wedge), Some(_)) = (product(BinOp::Wedge), product(BinOp::Dot)) else {
                continue;
            };
            let normed = self
                .spec
                .kinds
                .iter()
                .zip(&self.stats.values)
                .any(|(c, meta)| c.name == wedge && meta.norm);
            if !normed {
                continue;
            }
            let name = &k.name;
            let _ = write!(
                self.out,
                r"impl<T: Real, O: gx::Orientation> {name}<(), T, O> {{
    /// The angle between this vector and `other`, in `[0, π]`: `atan2` of the norm of their
    /// outer product (the sine, the area they span) and their inner product (the cosine),
    /// scaled alike, so no normalizing is needed and the angle is well conditioned at every
    /// angle (an arc cosine of the normalized inner product loses half the digits near 0 and
    /// π). Generated for the vectors of every algebra whose metric is positive semidefinite
    /// (VGA, PGA, or an `algebra!` of such a signature); in PGA it is the angle between the
    /// normals of two planes (or lines).
    #[inline]
    pub fn angle_between(self, other: Self) -> T {{
        (self ^ other).norm().atan2((self | other).s())
    }}
}}

"
            );
        }
    }

    /// `a / b = a b⁻¹` for every value `b` with a closed-form inverse whose product with `a`
    /// exists (after the binary products, whose list it reads).
    pub(super) fn divisions(&mut self) {
        let mut body = String::new();
        for (b, meta) in self.spec.kinds.iter().zip(&self.stats.values) {
            let Some(inv) = &meta.inverse else { continue };
            for a in &self.spec.kinds {
                let exists = self
                    .stats
                    .products
                    .iter()
                    .any(|(op, x, y, _)| *op == BinOp::Gp && *x == a.name && y == inv);
                if !exists {
                    continue;
                }
                let (an, bn) = (&a.name, &b.name);
                let _ = write!(
                    body,
                    "impl<S: Slots, T: Real, OA: gx::Orientation, OB: gx::Orientation> DivBy<{bn}<(), T, OB>> for {an}<S, T, OA> {{\n    type Output = <Self as Gp<{inv}<(), T, OB>>>::Output;\n    #[inline(always)]\n    fn div_by(self, rhs: {bn}<(), T, OB>) -> Self::Output {{\n        Gp::gp(self, rhs.inverse())\n    }}\n}}\n\n"
                );
                // A unit versor's inverse is its reverse: no arithmetic.
                if b.versor && *inv == b.name {
                    let _ = write!(
                        body,
                        "impl<S: Slots, T: Coef, OA: gx::Orientation, OB: gx::Orientation> DivBy<Unit<{bn}<(), T, OB>>> for {an}<S, T, OA> {{\n    type Output = <Self as Gp<{bn}<(), T, OB>>>::Output;\n    /// `self ~rhs`: a unit versor's inverse is its reverse.\n    #[inline(always)]\n    fn div_by(self, rhs: Unit<{bn}<(), T, OB>>) -> Self::Output {{\n        Gp::gp(self, rhs.into_inner().reverse())\n    }}\n}}\n\n"
                    );
                }
            }
        }
        self.w(&body);
    }

    pub(super) fn binary(
        &mut self,
        op: BinOp,
        a: &KindSpec,
        b: &KindSpec,
    ) -> Result<(), AlgebraError> {
        // A zero product, or one no declared kind holds (an algebra with `no Multivector`):
        // no impl.
        let Some((out, table)) = product_kernel(self.spec, op, a, b)? else {
            return Ok(());
        };
        // `matrix products;`: the geometric product through the matrix representation.
        if op == BinOp::Gp
            && let Some(code) =
                crate::emit_matrix::product(self.spec, a, b, &out, table.len(), &mut self.helpers)
        {
            self.w(&code);
            self.stats
                .products
                .push((op, a.name.clone(), b.name.clone(), out.name.clone()));
            self.stats
                .matrix_products
                .push((a.name.clone(), b.name.clone()));
            return Ok(());
        }
        let (tr, m, _) = op.names();
        let (an, bn, on) = (&a.name, &b.name, &out.name);
        // The result's orientation (ADR-051): the product of the factors' signs, flipped once
        // more for the regressive product, the outer product of the duals dualized.
        let oo = if op == BinOp::Vee {
            "gx::orientation::Joined<OA, OB>"
        } else {
            "gx::orientation::Times<OA, OB>"
        };
        let mut body = String::new();
        if table.len() > UNROLL_MAX {
            // A loop over a static table of the terms, by output: unrolled, one such product
            // is megabytes of code, and a debug build gives each of its temporaries a stack
            // slot (ADR-034).
            let terms: Vec<_> = table.iter().map(|t| (t.o, t.i, t.j, t.coef)).collect();
            let nout = out.layout.len();
            let _ = write!(
                body,
                "impl<S1: Slots, S2: Slots, T: Coef, OA: gx::Orientation, OB: gx::Orientation> {tr}<{bn}<S2, T, OB>> for {an}<S1, T, OA> {{\n    type Output = {on}<Cat<S1, S2>, T, {oo}>;\n    #[inline]\n    fn {m}(self, rhs: {bn}<S2, T, OB>) -> {on}<Cat<S1, S2>, T, {oo}> {{\n{}        let a = self.c.map(SlotArr::<S1, T>);\n        let b = rhs.c.map(SlotArr::<S2, T>);\n        let zero = SlotArr::<Cat<S1, S2>, T>(<Cat<S1, S2> as Slots>::from_flat(&mut |_| T::zero(), 0));\n        let mut c = [zero; {nout}];\n{}        {}\n    }}\n}}\n\n",
                term_table("TERMS", &terms, nout),
                term_loop("TERMS", "c", "zero", "a[i] * b[j]", "({p}).scale(k)"),
                kind_literal(on, "c.map(|x| x.0)"),
            );
            self.w(&body);
            self.stats
                .products
                .push((op, a.name.clone(), b.name.clone(), out.name.clone()));
            return Ok(());
        }
        let exprs: Vec<String> = (0..out.layout.len())
            .map(|o| {
                let items: Vec<(bool, String)> = table
                    .iter()
                    .filter(|t| t.o == o)
                    .map(|t| {
                        let prod = format!("p({}, {})", t.i, t.j);
                        let mag = t.coef.abs();
                        let term = if mag == 1 {
                            prod
                        } else {
                            format!("{prod}.scale(T::from_i64({mag}))")
                        };
                        (t.coef < 0, term)
                    })
                    .collect();
                if items.is_empty() {
                    zero_slots("<Cat<S1, S2> as Slots>")
                } else {
                    format!("({}).0", balanced_sum(&items))
                }
            })
            .collect();
        // The product of coefficients as one closure: its operator (and the slot list of its
        // result, `Cat<S1, S2>`) is resolved once per impl instead of once per term, which
        // takes a third off type checking. `move`: it captures the two small arrays by copy,
        // which is cheaper to borrow-check than borrowing them.
        let ops = "        let p = move |i: usize, j: usize| a[i] * b[j];\n";
        // A large product is not forced inline: in a debug build every inlined copy keeps its
        // own stack slots (an exponential's loop holds several).
        let inline = if table.len() > INLINE_MAX {
            "#[inline]"
        } else {
            "#[inline(always)]"
        };
        // Maps whose slots make the unrolled product large run it once per pair of slot entries
        // instead (`gx::__private::by_entries`); the condition is decided per monomorphization, so
        // values and small maps compile only the unrolled code.
        let by_entries = format!(
            "        if const {{ <S1 as Slots>::SIZE * <S2 as Slots>::SIZE > 1 && {} * <S1 as Slots>::SIZE * <S2 as Slots>::SIZE > gx::slots::SLOT_UNROLL_MAX }} {{\n            return gx::__private::by_entries(&self, &rhs, |x, y| {tr}::{m}(x, y));\n        }}\n",
            table.len()
        );
        // `schemes;`: for the coefficient types whose multiplication is dear, a scheme of
        // fewer multiplications where the product has one (ADR-065). Its function goes before
        // the impl, and the impl's body opens with the choice.
        let scheme = if op == BinOp::Gp {
            crate::schemes::product(self.spec, a, b, &out, &table)
        } else {
            None
        };
        let scheme = scheme.map_or_else(String::new, |(function, opening)| {
            body.push_str(&function);
            self.stats.schemes.push(a.name.clone());
            opening
        });
        let recorded = self.recorded(op, (a, b, &out), &table, oo, &mut body);
        let _ = write!(
            body,
            "impl<S1: Slots, S2: Slots, T: Coef, OA: gx::Orientation, OB: gx::Orientation> {tr}<{bn}<S2, T, OB>> for {an}<S1, T, OA> {{\n    type Output = {on}<Cat<S1, S2>, T, {oo}>;\n    {inline}\n    fn {m}(self, rhs: {bn}<S2, T, OB>) -> {on}<Cat<S1, S2>, T, {oo}> {{\n{recorded}{scheme}{by_entries}        let a = self.c.map(SlotArr::<S1, T>);\n        let b = rhs.c.map(SlotArr::<S2, T>);\n{ops}        {on} {{\n            o: core::marker::PhantomData,\n            c: [\n"
        );
        for e in exprs {
            let _ = writeln!(body, "                {e},");
        }
        body.push_str("            ],\n        }\n    }\n}\n\n");
        self.w(&body);
        self.stats
            .products
            .push((op, a.name.clone(), b.name.clone(), out.name.clone()));
        Ok(())
    }

    /// `adjoint kernels;`: for a coefficient type that records calls (a tape's), a product is
    /// one call with a generated adjoint (ADR-070). Its type is written to `body`, before the
    /// impl, and the statements returned open the impl's body, before the scheme's.
    fn recorded(
        &mut self,
        op: BinOp,
        kinds: (&KindSpec, &KindSpec, &KindSpec),
        table: &[Term2],
        oo: &str,
        body: &mut String,
    ) -> String {
        crate::adjoints::product(self.spec, op, kinds, table, oo).map_or_else(
            String::new,
            |(before, opening, stat)| {
                body.push_str(&before);
                self.stats.adjoints.push(stat);
                opening
            },
        )
    }

    pub(super) fn unary(&mut self, op: UnOp, k: &KindSpec) {
        let alg = &self.spec.algebra;
        let support = unop_support(alg, op, &k.layout);
        let Some(out) = self.spec.result_kind(&support, &[k]).cloned() else {
            return;
        };
        let table = unop_table(alg, op, &k.layout, &out.layout);
        self.stats
            .unary
            .push((op, k.name.clone(), out.name.clone()));
        let (tr, m) = (op.trait_name(), op.name());
        let (kn, on) = (&k.name, &out.name);
        // The dual and its inverse flip the orientation; the involutions keep it (ADR-051).
        let oo = if matches!(op, UnOp::Dual | UnOp::Undual) {
            "gx::orientation::Flip<O>"
        } else {
            "O"
        };
        let exprs: Vec<String> = (0..out.layout.len())
            .map(|o| match table.iter().find(|t| t.o == o) {
                None => zero_slots("S"),
                Some(t) if t.coef == 1 => format!("a[{}]", t.i),
                Some(t) if t.coef == -1 => format!("(-SlotArr::<S, T>(a[{}])).0", t.i),
                Some(t) => format!(
                    "SlotArr::<S, T>(a[{}]).scale(T::from_i64({})).0",
                    t.i, t.coef
                ),
            })
            .collect();
        let _ = write!(
            self.out,
            "{IMPL_ALL} {tr} for {kn}<S, T, O> {{\n    type Output = {on}<S, T, {oo}>;\n    #[inline]\n    fn {m}(self) -> {on}<S, T, {oo}> {{\n        let a = self.c;\n        {}\n    }}\n}}\n\n",
            kind_literal(on, &format!("[{}]", exprs.join(", ")))
        );
    }
}

/// A signed sum as a balanced expression tree: `log2(n)` dependent additions. Floating-point
/// sums cannot be reassociated by the compiler, so the shape written here is the shape that
/// runs, and a chain would make single calls latency bound.
fn balanced_sum(items: &[(bool, String)]) -> String {
    fn go(items: &[(bool, String)]) -> (bool, String) {
        match items {
            [] => (false, "T::zero()".into()),
            [x] => x.clone(),
            _ => {
                let (l, r) = items.split_at(items.len().div_ceil(2));
                let ((ln, lv), (rn, rv)) = (go(l), go(r));
                match (ln, rn) {
                    (false, false) => (false, format!("({lv} + {rv})")),
                    (false, true) => (false, format!("({lv} - {rv})")),
                    (true, false) => (false, format!("({rv} - {lv})")),
                    (true, true) => (true, format!("({lv} + {rv})")),
                }
            }
        }
    }
    // Put positive terms first so a leading negation is rarely needed.
    let mut sorted = items.to_vec();
    sorted.sort_by_key(|x| x.0);
    let (neg, e) = go(&sorted);
    if neg { format!("-{e}") } else { e }
}
