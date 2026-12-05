//! Adjoint kernels (ADR-070, an experiment under the statement `adjoint kernels;`): the
//! transpose of a kernel's program.
//!
//! A kernel is a straight-line program with polynomial outputs `p_o` of its inputs `x_i`.
//! Its adjoint takes the inputs and one seed `w_o` per output, and returns
//! `x̄_i = Σ_o w_o ∂p_o/∂x_i` for every input: what reverse mode needs of the kernel as a
//! whole. It is made in two steps: the reverse sweep of the program (each instruction hands
//! its adjoint on to its operands, from the last to the first), and then the usual
//! compilation of the swept program's polynomials ([`cse::compile_best`]: common
//! subexpressions, the passengers factored out). Both are proved as they are made: the
//! swept program and the compiled one expand into the polynomials of the definition,
//! exactly ([`adjoint_polys`], which differentiates the kernel's own polynomials term by
//! term and knows nothing of sweeps).
//!
//! Under the statement a kernel called on tape values (`gax::tape::Var`) records one entry
//! per output and one for the call, where the tape of ADR-068 records every multiplication,
//! and the tape's sweep calls the adjoint on plain numbers. The choice is an `if const` on
//! `Coef::RECORDS_CALLS` at the head of the kernel (ADR-065's mechanism), so every other
//! coefficient type compiles the code it compiled before.
//!
//! The kernels: the binary products ([`product`]), the sandwiches of values ([`sandwich`]),
//! the sandwiches of maps, one call per slot entry of the map ([`sandwich_of_map`]), and a
//! map applied to a value or composed with a map, one call per pair of slot entries
//! ([`applied`]: a matrix on a vector, by the sizes of the algebra's kinds).

use crate::cse;
use crate::poly::{Monomial, Poly, Rational, Var};
use crate::slp::{Cost, Instr, Operand, Program, Target};
use crate::spec::{AlgebraSpec, KindSpec};
use crate::table::{BinOp, Term2};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

/// The adjoints with at most this many terms in their polynomials are compiled anew
/// ([`cse::compile_best`]) and compared with the sweep; a larger one is the sweep as it is.
/// The search for common subexpressions grows faster than the terms: with 4000 here CGA3D's
/// module took 191 s to generate, and a product's adjoint has nothing in common to find.
pub const COMPILE_MAX: usize = 400;

/// What the statement `adjoint kernels;` added for one kernel.
#[derive(Clone, Debug)]
pub struct AdjointStat {
    /// The type that carries the kernel and its adjoint, as emitted.
    pub name: String,
    /// The kernel's inputs: the coefficients of its arguments.
    pub inputs: usize,
    /// The kernel's outputs.
    pub outputs: usize,
    /// The operations the kernel records on the tape one by one, without the statement.
    pub operations: usize,
    /// What the adjoint costs.
    pub cost: Cost,
}

/// Whether a call of a kernel of `operations` recorded operations is smaller on the tape as
/// one call: an entry per output, one for the call, and the inputs' values and numbers in
/// the side list (12 bytes an input in `f64`, where an entry is 32).
#[must_use]
pub fn pays(operations: usize, inputs: usize, outputs: usize) -> bool {
    operations > outputs + 1 + (12 * inputs).div_ceil(32)
}

/// `∂p/∂v`.
pub fn derivative(p: &Poly, v: Var) -> Poly {
    let mut out = Poly::zero();
    for (m, &c) in &p.0 {
        let power = m.power(v);
        if power == 0 {
            continue;
        }
        let rest = m
            .div(&Monomial::var(v))
            .expect("a monomial with the variable is divisible by it");
        out.add_term(rest, c * Rational::int(power as i128));
    }
    out
}

/// The definition of the adjoint of a kernel with the outputs `polys` of the inputs
/// `0..inputs`: for every input `i` the polynomial `Σ_o w_o ∂p_o/∂x_i`, the seed `w_o` being
/// the variable `inputs + o`.
pub fn adjoint_polys(polys: &[Poly], inputs: usize) -> Vec<Poly> {
    (0..inputs)
        .map(|i| {
            polys.iter().enumerate().fold(Poly::zero(), |sum, (o, p)| {
                let seed = Poly::var((inputs + o) as Var);
                &sum + &(&seed * &derivative(p, i as Var))
            })
        })
        .collect()
}

/// The reverse sweep of a polynomial program of the inputs `0..inputs`: a program of the
/// inputs and the seeds (the variables `inputs..inputs + outputs`) whose outputs are the
/// adjoints of the inputs, in their order. The program's own instructions come first (a
/// product's adjoint needs its operands' values), then one or two instructions per
/// instruction, from the last to the first. An adjoint is kept with its sign apart while it
/// is collected, so a difference or a negation in the program costs a difference here and
/// no negation. Panics on an instruction that is not polynomial.
pub fn reverse_sweep(program: &Program, inputs: usize) -> Program {
    /// An adjoint being collected: `±` its operand.
    type Signed = Option<(Operand, bool)>;
    /// Add `±term` to an adjoint.
    fn add(out: &mut Program, slot: &mut Signed, term: Operand, minus: bool) {
        *slot = Some(match slot.take() {
            None => (term, minus),
            Some((sum, negative)) if negative == minus => {
                (out.push(Instr::Add(sum, term)), negative)
            }
            Some((sum, false)) => (out.push(Instr::Sub(sum, term)), false),
            Some((sum, true)) => (out.push(Instr::Sub(term, sum)), false),
        });
    }
    let mut out = Program {
        instrs: program.instrs.clone(),
        outputs: Vec::new(),
    };
    let mut of_temps: Vec<Signed> = vec![None; program.instrs.len()];
    let mut of_inputs: Vec<Signed> = vec![None; inputs];
    // Hand `±term` to the adjoint of the operand `to`; a constant has none.
    let mut give = |out: &mut Program,
                    of_temps: &mut Vec<Signed>,
                    to: &Operand,
                    term: Operand,
                    minus: bool| match *to {
        Operand::Temp(k) => add(out, &mut of_temps[k], term, minus),
        Operand::Var(v) => {
            assert!((v as usize) < inputs, "a variable that is not an input");
            add(out, &mut of_inputs[v as usize], term, minus);
        }
        Operand::Const(_) => {}
    };
    for (o, output) in program.outputs.iter().enumerate() {
        let seed = Operand::Var((inputs + o) as Var);
        give(&mut out, &mut of_temps, output, seed, false);
    }
    for k in (0..program.instrs.len()).rev() {
        let Some((w, minus)) = of_temps[k] else {
            continue;
        };
        match &program.instrs[k] {
            Instr::Add(a, b) => {
                give(&mut out, &mut of_temps, a, w, minus);
                give(&mut out, &mut of_temps, b, w, minus);
            }
            Instr::Sub(a, b) => {
                give(&mut out, &mut of_temps, a, w, minus);
                give(&mut out, &mut of_temps, b, w, !minus);
            }
            Instr::Mul(a, b) => {
                if !matches!(a, Operand::Const(_)) {
                    let along = out.push(Instr::Mul(w, *b));
                    give(&mut out, &mut of_temps, a, along, minus);
                }
                if !matches!(b, Operand::Const(_)) {
                    let along = out.push(Instr::Mul(w, *a));
                    give(&mut out, &mut of_temps, b, along, minus);
                }
            }
            Instr::Neg(a) => give(&mut out, &mut of_temps, a, w, !minus),
            Instr::Div(a, b) => {
                assert!(
                    matches!(b, Operand::Const(_)),
                    "a division by a value is not polynomial"
                );
                let along = out.push(Instr::Div(w, *b));
                give(&mut out, &mut of_temps, a, along, minus);
            }
            Instr::Atan2(..) | Instr::Select(..) | Instr::Call(..) => {
                panic!("reverse_sweep: an instruction that is not polynomial")
            }
        }
    }
    let results = of_inputs
        .into_iter()
        .map(|adjoint| match adjoint {
            None => Operand::Const(Rational::ZERO),
            Some((sum, false)) => sum,
            Some((sum, true)) => out.push(Instr::Neg(sum)),
        })
        .collect();
    out.outputs = results;
    out.compact();
    out
}

/// The adjoint of a polynomial kernel `program` of the inputs `0..inputs`, compiled: a
/// program of the inputs and the seeds `inputs..inputs + outputs` with one output per
/// input. `passengers` are the inputs the kernel is linear in (a sandwich's argument),
/// which the compiler may factor out, as it does for the kernel. Panics if the sweep or the
/// compiled program is not the definition's polynomials: a bug in this module.
pub fn adjoint(program: &Program, inputs: usize, passengers: &BTreeSet<Var>) -> Program {
    let wanted = adjoint_polys(&program.to_polys(), inputs);
    let swept = reverse_sweep(program, inputs);
    assert!(
        swept.to_polys() == wanted,
        "the reverse sweep is not the transpose of the program"
    );
    // A large adjoint is the sweep: at most three multiplications for one of the kernel's.
    if wanted.iter().map(Poly::len).sum::<usize>() > COMPILE_MAX {
        return swept;
    }
    // The seeds enter linearly, as passengers do.
    let mut linear = passengers.clone();
    linear.extend((inputs..inputs + program.outputs.len()).map(|v| v as Var));
    let compiled = cse::compile_best(&wanted, &linear, &[]);
    assert!(
        compiled.to_polys() == wanted,
        "the compiled adjoint is not the transpose of the program"
    );
    // The sweep is a program too: whichever is cheaper.
    if swept.cost().weight() < compiled.cost().weight() {
        swept
    } else {
        compiled
    }
}

/// The program of a binary product's table: the inputs are `a`'s `na` coefficients, then
/// `b`'s; one output per coefficient of the result.
pub fn product_program(table: &[Term2], na: usize, outputs: usize) -> Program {
    let mut p = Program::default();
    let results = (0..outputs)
        .map(|o| {
            let mut sum: Option<Operand> = None;
            for t in table.iter().filter(|t| t.o == o) {
                let product = p.push(Instr::Mul(
                    Operand::Var(t.i as Var),
                    Operand::Var((na + t.j) as Var),
                ));
                let term = if t.coef.abs() == 1 {
                    product
                } else {
                    let by = Operand::Const(Rational::int(i128::from(t.coef.abs())));
                    p.push(Instr::Mul(product, by))
                };
                sum = Some(match (sum, t.coef < 0) {
                    (None, false) => term,
                    (None, true) => p.push(Instr::Neg(term)),
                    (Some(s), false) => p.push(Instr::Add(s, term)),
                    (Some(s), true) => p.push(Instr::Sub(s, term)),
                });
            }
            sum.unwrap_or(Operand::Const(Rational::ZERO))
        })
        .collect();
    p.outputs = results;
    p
}

/// The type that carries a kernel and its adjoint to the tape, as Rust: a unit struct `name`
/// with `gx::__private::AdjointKernel<I, O>`, whose `forward` is the statements
/// `forward_lets` and the expression `forward_result` of the inputs `x: &[T; I]` (the kernel
/// itself, on plain values), and whose `adjoint` is `program` (of `x` and the seeds
/// `w: &[T; O]`).
fn emit(
    name: &str,
    doc: &str,
    (forward_lets, forward_result): (&str, &str),
    program: &Program,
    inputs: usize,
    outputs: usize,
) -> String {
    let var = |v: Var| {
        let v = v as usize;
        if v < inputs {
            format!("x[{v}]")
        } else {
            format!("w[{}]", v - inputs)
        }
    };
    let (lets, results) = program.lets_and_outputs(&var, "t");
    let cost = program.cost();
    let mut s = String::new();
    let _ = write!(
        s,
        "/// {doc}: the kernel and its adjoint, for the tape (ADR-070).\n#[doc(hidden)]\npub struct {name};\n\nimpl gx::__private::AdjointKernel<{inputs}, {outputs}> for {name} {{\n    #[inline(always)]\n    fn forward<T: Coef>(x: &[T; {inputs}]) -> [T; {outputs}] {{\n{forward_lets}        {forward_result}\n    }}\n    /// `Σ w[o] ∂(output o)/∂x[i]` for every input `i`: {cost}.\n    #[inline]\n    fn adjoint<T: Coef>(x: &[T; {inputs}], w: &[T; {outputs}]) -> [T; {inputs}] {{\n{lets}        [{}]\n    }}\n}}\n\n",
        results.join(", ")
    );
    s
}

/// `from[0], from[1], …` for `n` coefficients.
fn coefficients(from: &str, n: usize) -> String {
    (0..n)
        .map(|k| format!("{from}[{k}]"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// For the product `op` of the kinds `a` and `b` into `out` (with the orientation `oo`) under
/// the statement `adjoint kernels;`: the type of its adjoint, to be written before the impl,
/// and the statements that open the impl's body and record the call as one for a coefficient
/// type that records calls. `None` without the statement, and for a product that is smaller
/// on the tape as it is ([`pays`]: a scalar multiple, a product of a few terms).
pub(crate) fn product(
    spec: &AlgebraSpec,
    op: BinOp,
    (a, b, out): (&KindSpec, &KindSpec, &KindSpec),
    table: &[Term2],
    oo: &str,
) -> Option<(String, String, AdjointStat)> {
    if !spec.adjoint_kernels {
        return None;
    }
    let (na, nb, nout) = (a.layout.len(), b.layout.len(), out.layout.len());
    let inputs = na + nb;
    // A multiplication per term (two where its coefficient is not a sign) and the additions
    // that join the terms of each output.
    let filled = (0..nout)
        .filter(|&o| table.iter().any(|t| t.o == o))
        .count();
    let scaled = table.iter().filter(|t| t.coef.abs() != 1).count();
    let operations = 2 * table.len() + scaled - filled;
    if !pays(operations, inputs, nout) {
        return None;
    }
    let adjoint = adjoint(&product_program(table, na, nout), inputs, &BTreeSet::new());
    let (tr, m, symbol) = op.names();
    let (an, bn, on) = (&a.name, &b.name, &out.name);
    let name = format!("{an}{tr}{bn}AdjointKernel");
    let literal = |named: &str, kind: &str, from: std::ops::Range<usize>| {
        let c: Vec<String> = from.map(|k| format!("x[{k}]")).collect();
        format!(
            "        let {named}: {kind}<(), T> = {kind} {{ o: core::marker::PhantomData, c: [{}] }};\n",
            c.join(", ")
        )
    };
    let forward_lets = format!(
        "{}{}",
        literal("a", an, 0..na),
        literal("b", bn, na..inputs)
    );
    let before = emit(
        &name,
        &format!("`{an} {symbol} {bn}`"),
        (&forward_lets, &format!("{tr}::{m}(a, b).c")),
        &adjoint,
        inputs,
        nout,
    );
    let opening = format!(
        "        if const {{ <T as Coef>::RECORDS_CALLS }} {{\n            return gx::__private::by_entries(&self, &rhs, |x, y| -> {on}<(), T, {oo}> {{\n                let c = <T as Coef>::recorded_call::<{name}, {inputs}, {nout}>(&[{}, {}]);\n                {on} {{ o: core::marker::PhantomData, c }}\n            }});\n        }}\n",
        coefficients("x.c", na),
        coefficients("y.c", nb),
    );
    let stat = AdjointStat {
        name,
        inputs,
        outputs: nout,
        operations,
        cost: adjoint.cost(),
    };
    Some((before, opening, stat))
}

/// For a sandwich whose value path is the program `direct` of the versor's coefficients and
/// then the passenger's (`inputs` together) under the statement `adjoint kernels;`: the type
/// `name` of its adjoint, to be written before the impls. `None` without the statement, for
/// a program that is not polynomial, and for one that is smaller on the tape as it is.
pub(crate) fn sandwich(
    spec: &AlgebraSpec,
    name: &str,
    doc: &str,
    direct: &Program,
    inputs: usize,
) -> Option<(String, AdjointStat)> {
    let (lets, results) = direct.lets_and_outputs(&|v: Var| format!("x[{v}]"), "t");
    let result = format!("[{}]", results.join(", "));
    straight_line(spec, name, doc, direct, inputs, (&lets, &result))
}

/// For a sandwich of a map under the statement `adjoint kernels;`: the type `name` of the
/// kernel that carries one slot entry of the map, a call per entry. `program` is what the
/// map path computes of the versor's coefficients and then one entry's (`inputs` together):
/// the matrix of the sandwich and its rows on the entry; `forward` is the same as Rust (its
/// statements and its result, of `x: &[T; inputs]`), with the map path's own operations in
/// their order, so that the value has the bits it has without the statement. `None` as for
/// [`sandwich`].
pub(crate) fn sandwich_of_map(
    spec: &AlgebraSpec,
    name: &str,
    doc: &str,
    program: &Program,
    inputs: usize,
    forward: (&str, &str),
) -> Option<(String, AdjointStat)> {
    straight_line(spec, name, doc, program, inputs, forward)
}

/// The type `name` of the kernel `program` (of `inputs` inputs, `forward` as Rust) and of its
/// adjoint, under the statement; `None` without it, for a program that is not polynomial,
/// and for one that is smaller on the tape as it is.
fn straight_line(
    spec: &AlgebraSpec,
    name: &str,
    doc: &str,
    program: &Program,
    inputs: usize,
    forward: (&str, &str),
) -> Option<(String, AdjointStat)> {
    if !spec.adjoint_kernels {
        return None;
    }
    let polynomial = program.instrs.iter().all(|i| match i {
        Instr::Add(..) | Instr::Sub(..) | Instr::Mul(..) | Instr::Neg(..) => true,
        Instr::Div(_, by) => matches!(by, Operand::Const(_)),
        Instr::Atan2(..) | Instr::Select(..) | Instr::Call(..) => false,
    });
    let cost = program.cost();
    let operations = cost.muls + cost.adds + cost.negs + cost.divs;
    let outputs = program.outputs.len();
    if !polynomial || !pays(operations, inputs, outputs) {
        return None;
    }
    // The seeds are the passengers of the adjoint; the sandwich's own passenger is not one
    // (the versor's adjoint is of the second degree in the seeds and the passenger together).
    let adjoint = adjoint(program, inputs, &BTreeSet::new());
    let before = emit(name, doc, forward, &adjoint, inputs, outputs);
    let stat = AdjointStat {
        name: name.to_string(),
        inputs,
        outputs,
        operations,
        cost: adjoint.cost(),
    };
    Some((before, stat))
}

/// The program of a matrix on a vector: the inputs are the matrix's `rows` rows of `n`
/// entries, in order, then the vector's `n` coefficients; an output per row, `Σᵢ xᵢ mᵢ` from
/// the first term on, as `Of::of` sums it.
pub fn applied_program(rows: usize, n: usize) -> Program {
    let mut p = Program::default();
    let term = |p: &mut Program, o: usize, i: usize| {
        p.push(Instr::Mul(
            Operand::Var((rows * n + i) as Var),
            Operand::Var((o * n + i) as Var),
        ))
    };
    let results = (0..rows)
        .map(|o| {
            let first = term(&mut p, o, 0);
            (1..n).fold(first, |sum, i| {
                let next = term(&mut p, o, i);
                p.push(Instr::Add(sum, next))
            })
        })
        .collect();
    p.outputs = results;
    p
}

/// The name of the kernel of a matrix of `rows` rows on a vector of `n` coefficients.
fn applied_name(rows: usize, n: usize) -> String {
    format!("Applied{rows}x{n}AdjointKernel")
}

/// The pairs of sizes of the algebra's kinds for which a matrix of the first on a vector of
/// the second is smaller on the tape as one call.
fn applied_sizes(spec: &AlgebraSpec) -> Vec<(usize, usize)> {
    let sizes: BTreeSet<usize> = spec.kinds.iter().map(|k| k.layout.len()).collect();
    sizes
        .iter()
        .flat_map(|&rows| sizes.iter().map(move |&n| (rows, n)))
        .filter(|&(rows, n)| pays(rows * (2 * n - 1), (rows + 1) * n, rows))
        .collect()
}

/// Under the statement `adjoint kernels;`: the kernels of a map applied to a value, a matrix
/// on a vector, for every pair of sizes of the algebra's kinds that is smaller on the tape as
/// a call ([`applied_program`] and its adjoint). `Of::of` reaches them through the output
/// kind ([`applied_hook`]), a call per pair of slot entries. Empty without the statement.
pub(crate) fn applied(spec: &AlgebraSpec) -> (String, Vec<AdjointStat>) {
    let mut code = String::new();
    let mut stats = Vec::new();
    if !spec.adjoint_kernels {
        return (code, stats);
    }
    for (rows, n) in applied_sizes(spec) {
        let program = applied_program(rows, n);
        let inputs = (rows + 1) * n;
        let adjoint = adjoint(&program, inputs, &BTreeSet::new());
        // The kernel as `Of::of` computes it: no product fused into its sum.
        let var = |v: Var| format!("x[{v}]");
        let mut lets = String::new();
        program.emit_lets_to(Target::RustPlain, &var, "t", &mut lets);
        let results = program.render_outputs(&var, "t");
        let name = applied_name(rows, n);
        code.push_str(&emit(
            &name,
            &format!("A map of {rows} rows on a value of {n} coefficients (`m.of(x)`)"),
            (&lets, &format!("[{}]", results.join(", "))),
            &adjoint,
            inputs,
            rows,
        ));
        stats.push(AdjointStat {
            name,
            inputs,
            outputs: rows,
            operations: rows * (2 * n - 1),
            cost: adjoint.cost(),
        });
    }
    (code, stats)
}

/// Under the statement `adjoint kernels;`: the items of `impl Kind` for the kind `k` that
/// hand a map into `k` applied to a value to the kernels of [`applied`], by the size of the
/// slot's kind. Empty without the statement.
pub(crate) fn applied_hook(spec: &AlgebraSpec, k: &KindSpec) -> String {
    if !spec.adjoint_kernels {
        return String::new();
    }
    let rows = k.layout.len();
    let mut arms = String::new();
    for (_, n) in applied_sizes(spec).into_iter().filter(|s| s.0 == rows) {
        let _ = writeln!(
            arms,
            "            {n} => core::option::Option::Some(gx::__private::applied::<{}, H, T, {}, {rows}>(m, x)),",
            applied_name(rows, n),
            (rows + 1) * n
        );
    }
    format!(
        "    const APPLIES_AS_CALLS: bool = true;\n    #[inline(always)]\n    fn recorded_of<H: Kind, T: Coef>(m: &[H::Arr<T>; {rows}], x: &H::Arr<T>) -> core::option::Option<[T; {rows}]> {{\n        match H::N {{\n{arms}            _ => core::option::Option::None,\n        }}\n    }}\n"
    )
}

/// One adjoint of a product kernel, and the kernel of the algebra that computes it, if one
/// does ([`existing`]).
#[derive(Clone, Debug)]
pub struct Existing {
    /// The product.
    pub op: BinOp,
    /// Its left kind.
    pub left: String,
    /// Its right kind.
    pub right: String,
    /// Whether this is the adjoint of the left argument (a function of the seed and the right
    /// one) or of the right argument (of the left one and the seed).
    pub of_left: bool,
    /// The kernel that computes it: its operation and its kinds.
    pub by: Option<(BinOp, String, String)>,
    /// Whether an argument or the result of that kernel is the complement of the adjoint's
    /// (the pairing through `&`) and not the same blades (the pairing of the scalar product).
    pub complements: bool,
    /// Whether that kernel's result holds more blades than the argument has: the adjoint is
    /// then the kernel and the projection onto the argument's kind.
    pub projected: bool,
}

/// Which adjoints of the algebra's product kernels are product kernels the algebra already
/// has (law G's pairings): for every product of two operand kinds and each of its two
/// arguments, a kernel that computes the argument's adjoint from the seed and the other
/// argument, when their coefficients are read through a pairing and the result is too.
///
/// Reading through a pairing is: per coefficient a sign, and for the blades either the same
/// blade (the scalar product's pairing; in a null basis the blade with each null pair
/// exchanged, which is the blade it pairs with) or the complement (the pairing through `&`).
/// The signs cover the reverse and the metric's. The arguments may come in either order.
/// Found by matching the tables of terms: the blades by one of those maps per argument, the
/// magnitudes exactly, and the signs by solving their linear system over the field of two
/// elements (one unknown per coefficient of each argument and of the result). A kernel whose
/// result holds more blades than the argument counts with its result projected onto the
/// argument's kind ([`Existing::projected`]), and is taken only where no kernel fits as it is.
///
/// # Panics
/// For a kind of more than 42 coefficients (the system is kept in 128 bits).
#[must_use]
pub fn existing(spec: &AlgebraSpec) -> Vec<Existing> {
    let alg = &spec.algebra;
    let blades = BladeMaps {
        full: alg.pseudoscalar(),
        pairs: (0..alg.dim())
            .flat_map(|i| (i + 1..alg.dim()).map(move |j| (i, j)))
            .filter(|&(i, j)| alg.metric()[i][j] != 0)
            .collect(),
    };
    let kinds: Vec<&KindSpec> = spec.kinds.iter().filter(|k| k.operand).collect();
    let kernels = product_kernels(spec, &kinds);
    let mut by_arguments: BTreeMap<(&BTreeSet<u32>, &BTreeSet<u32>), Vec<usize>> = BTreeMap::new();
    for (at, k) in kernels.iter().enumerate() {
        by_arguments
            .entry((&k.blades[1], &k.blades[2]))
            .or_default()
            .push(at);
    }
    let mut found = Vec::new();
    for k in &kernels {
        for of_left in [true, false] {
            // The adjoint as a table: its result, its first and its second argument.
            let target: ByBlades = k
                .terms
                .iter()
                .map(|(&(o, i, j), &c)| (if of_left { (i, o, j) } else { (j, i, o) }, c))
                .collect();
            let [result, first, second] = if of_left {
                [&k.blades[1], &k.blades[0], &k.blades[2]]
            } else {
                [&k.blades[2], &k.blades[1], &k.blades[0]]
            };
            let mapped = |which: usize, of: &BTreeSet<u32>| -> BTreeSet<u32> {
                of.iter().map(|&m| blades.map(which, m)).collect()
            };
            let mut by = None;
            // A kernel as it is first, then one with its result projected.
            'search: for projected in [false, true] {
                for (of_first, of_second, exchanged) in blades.choices() {
                    let (p, q) = (mapped(of_first, first), mapped(of_second, second));
                    let arguments = if exchanged { (&q, &p) } else { (&p, &q) };
                    for &c in by_arguments.get(&arguments).into_iter().flatten() {
                        for of_result in 0..blades.count() {
                            let maps = [of_result, of_first, of_second];
                            let kept = mapped(of_result, result);
                            let kept = projected.then_some(&kept);
                            let candidate = &kernels[c].terms;
                            if blades.same_up_to_signs(&target, candidate, maps, exchanged, kept) {
                                by = Some((c, maps.iter().any(|m| m & 1 == 1), projected));
                                break 'search;
                            }
                        }
                    }
                }
            }
            found.push(Existing {
                op: k.op,
                left: kinds[k.left].name.clone(),
                right: kinds[k.right].name.clone(),
                of_left,
                by: by.map(|(c, ..)| {
                    let c = &kernels[c];
                    (
                        c.op,
                        kinds[c.left].name.clone(),
                        kinds[c.right].name.clone(),
                    )
                }),
                complements: by.is_some_and(|(_, complements, _)| complements),
                projected: by.is_some_and(|(.., projected)| projected),
            });
        }
    }
    found
}

/// A product kernel by blades: `(result, left, right)` to its coefficient.
type ByBlades = BTreeMap<(u32, u32, u32), i64>;

/// A product kernel of two operand kinds (their numbers among the operand kinds), with the
/// blades of its result kind, of its left and of its right kind.
struct Kernel {
    op: BinOp,
    left: usize,
    right: usize,
    blades: [BTreeSet<u32>; 3],
    terms: ByBlades,
}

/// Every product kernel of the operand kinds `kinds`.
fn product_kernels(spec: &AlgebraSpec, kinds: &[&KindSpec]) -> Vec<Kernel> {
    let blades = |k: &KindSpec| -> BTreeSet<u32> { k.layout.blades.iter().map(|b| b.0).collect() };
    let mut kernels = Vec::new();
    for op in BinOp::ALL {
        for (left, a) in kinds.iter().enumerate() {
            for (right, b) in kinds.iter().enumerate() {
                let Ok(Some((out, table))) = crate::emit::product_kernel(spec, op, a, b) else {
                    continue;
                };
                let terms = table
                    .iter()
                    .map(|t| {
                        let at = (
                            out.layout.blades[t.o].0,
                            a.layout.blades[t.i].0,
                            b.layout.blades[t.j].0,
                        );
                        (at, t.coef)
                    })
                    .collect();
                kernels.push(Kernel {
                    op,
                    left,
                    right,
                    blades: [blades(&out), blades(a), blades(b)],
                    terms,
                });
            }
        }
    }
    kernels
}

/// The maps of blades a pairing reads coefficients through ([`existing`]).
struct BladeMaps {
    /// The pseudoscalar.
    full: u32,
    /// The pairs of basis vectors with a product off the metric's diagonal (a null basis).
    pairs: Vec<(usize, usize)>,
}

impl BladeMaps {
    /// How many maps there are: the identity and the complement, and both after the
    /// exchange of the null pairs where the basis has any.
    fn count(&self) -> usize {
        if self.pairs.is_empty() { 2 } else { 4 }
    }

    /// The blade `m` by the map `which`: bit 0 the complement, bit 1 the exchange of the
    /// null pairs before it.
    fn map(&self, which: usize, m: u32) -> u32 {
        let m = if which & 2 == 0 {
            m
        } else {
            self.pairs.iter().fold(m, |m, &(i, j)| {
                if ((m >> i) ^ (m >> j)) & 1 == 1 {
                    m ^ ((1 << i) | (1 << j))
                } else {
                    m
                }
            })
        };
        if which & 1 == 0 { m } else { m ^ self.full }
    }

    /// Every choice of a map for the first argument, one for the second, and whether the
    /// arguments are exchanged.
    fn choices(&self) -> impl Iterator<Item = (usize, usize, bool)> {
        let count = self.count();
        (0..count).flat_map(move |first| {
            (0..count)
                .flat_map(move |second| [false, true].map(|exchanged| (first, second, exchanged)))
        })
    }

    /// Whether `candidate` is `target` (`(result, first, second)` to its coefficient) with
    /// the blades of the result, the first and the second argument mapped by `by`, the
    /// arguments exchanged if `exchanged`, up to a sign per coefficient. With `kept`, only
    /// the candidate's terms into those blades count (its result projected).
    fn same_up_to_signs(
        &self,
        target: &ByBlades,
        candidate: &ByBlades,
        by: [usize; 3],
        exchanged: bool,
        kept: Option<&BTreeSet<u32>>,
    ) -> bool {
        let terms = match kept {
            None => candidate.len(),
            Some(kept) => candidate.keys().filter(|at| kept.contains(&at.0)).count(),
        };
        if target.len() != terms {
            return false;
        }
        // The signs: one unknown per coefficient of the result and of each argument, a row
        // per term, bit 127 its right-hand side; eliminated as the rows come.
        let mut unknowns: BTreeMap<(usize, u32), u32> = BTreeMap::new();
        let mut rows = [0u128; 127];
        for (&(r, f, s), &c) in target {
            let (r, f, s) = (self.map(by[0], r), self.map(by[1], f), self.map(by[2], s));
            let at = if exchanged { (r, s, f) } else { (r, f, s) };
            let Some(&found) = candidate.get(&at) else {
                return false;
            };
            if found.abs() != c.abs() {
                return false;
            }
            let mut row = u128::from((found < 0) != (c < 0)) << 127;
            for unknown in [(0, r), (1, f), (2, s)] {
                let next = unknowns.len() as u32;
                let bit = *unknowns.entry(unknown).or_insert(next);
                assert!(bit < 127, "a kind of more than 42 coefficients");
                row ^= 1 << bit;
            }
            // Every kept row has a lowest unknown of its own.
            loop {
                let low = (row & (u128::MAX >> 1)).trailing_zeros() as usize;
                if low >= 127 {
                    if row != 0 {
                        return false;
                    }
                    break;
                }
                if rows[low] == 0 {
                    rows[low] = row;
                    break;
                }
                row ^= rows[low];
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::Algebra;
    use crate::table::{BinOp, Layout, binop_table};

    /// A product's adjoint is the definition's, by the sweep and compiled; a motor's has no
    /// more multiplications than twice the product's.
    #[test]
    fn the_adjoint_of_a_motor_product() {
        let pga = Algebra::diagonal("0123", &[0, 1, 1, 1]).unwrap();
        let motor = Layout::parse(
            &pga,
            &["1", "e23", "e31", "e12", "e01", "e02", "e03", "e0123"],
        )
        .unwrap();
        let table = binop_table(&pga, BinOp::Gp, &motor, &motor, &motor);
        let program = product_program(&table, 8, 8);
        let wanted = adjoint_polys(&program.to_polys(), 16);
        assert_eq!(reverse_sweep(&program, 16).to_polys(), wanted);
        let compiled = adjoint(&program, 16, &BTreeSet::new());
        assert_eq!(compiled.to_polys(), wanted);
        assert_eq!(compiled.outputs.len(), 16);
        assert!(
            compiled.cost().muls <= 2 * table.len(),
            "{}",
            compiled.cost()
        );
    }

    /// The derivative of a polynomial, and the adjoint of a program with a square, a
    /// difference, a constant factor and an input that is not used.
    #[test]
    fn a_small_program() {
        let (x, y) = (Operand::Var(0), Operand::Var(1));
        let mut p = Program::default();
        let square = p.push(Instr::Mul(x, x));
        let twice = p.push(Instr::Mul(y, Operand::Const(Rational::int(2))));
        let difference = p.push(Instr::Sub(square, twice));
        let product = p.push(Instr::Mul(difference, x));
        p.outputs = vec![product, p.push(Instr::Neg(y))];
        // The outputs: x³ − 2 x y and −y, of the inputs x, y and z.
        let polys = p.to_polys();
        let cube = &(&Poly::var(0) * &Poly::var(0)) * &Poly::var(0);
        assert_eq!(
            derivative(&cube, 0),
            (&Poly::var(0) * &Poly::var(0)).scale(Rational::int(3))
        );
        assert_eq!(derivative(&cube, 1), Poly::zero());
        let wanted = adjoint_polys(&polys, 3);
        assert_eq!(wanted[2], Poly::zero());
        let swept = reverse_sweep(&p, 3);
        assert_eq!(swept.to_polys(), wanted);
        assert_eq!(adjoint(&p, 3, &BTreeSet::new()).to_polys(), wanted);
    }
}
