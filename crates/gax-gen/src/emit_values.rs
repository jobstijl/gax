//! Tier-2 methods of values, derived symbolically per kind: norms, inverse, normalization,
//! exponential and logarithm, square root.
//!
//! Each method is emitted only when the kind has the structure its closed form needs, which
//! the generator checks symbolically: for instance `x ~x` must be a Study number `a + b I`
//! (a scalar plus one blade whose square is a scalar) for the inverse and the
//! normalization. A kind without that structure simply has no such method, a compile-time
//! error rather than a wrong result.

use crate::algebra::Algebra;
use crate::cse::{self, Stage, StageOp};
use crate::kernel::{Kernel, Source, Step, StudyFn, Ty, arg_vars, snake};
use crate::poly::{Poly, Rational, Var};
use crate::slp::Func;
use crate::spec::{AlgebraSpec, KindSpec};
use crate::symbolic::{self, SymMv, blade_mv, blade_square, coef, grade_part, scalar_mv, scale_mv};
use crate::table::{BinOp, UnOp};
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// A Study number structure `a + b B` of a symbolic multivector: `B` and `B² = isq`.
struct Study {
    blade: Option<u32>,
    isq: i8,
}

/// If `mv` lies in `span{1, B}` for a single blade `B` whose square is a scalar, return it.
fn study_structure(alg: &Algebra, mv: &SymMv) -> Option<Study> {
    let others: Vec<u32> = symbolic::support(mv)
        .into_iter()
        .filter(|&m| m != 0)
        .collect();
    match others.as_slice() {
        [] => Some(Study {
            blade: None,
            isq: -1,
        }),
        [b] => blade_square(alg, *b).map(|isq| Study {
            blade: Some(*b),
            isq,
        }),
        _ => None,
    }
}

/// `exp` of a kind spanning `1` and one blade `B` whose square is a constant (`±1` or `0`), or
/// just `B`: for `x = a + b B`, `exp(x) = e^a (C + S B)` with `(C, S)` = `(cos b, sin b)`,
/// `(cosh b, sinh b)` or `(1, b)` by the sign of `B²`. Emitted where the algebra has a kind with
/// exactly the support `{1, B}` for the result (STA's `Phasor`); a plain value, since
/// `x ~x` need not be 1 (in STA `(cos b + sin b I)^~ = cos b + sin b I`).
fn emit_exp_single_blade(spec: &AlgebraSpec, k: &KindSpec, body: &mut String) -> bool {
    let alg = &spec.algebra;
    let blades: Vec<(u32, i8)> = k.layout.blades.iter().map(|&(m, s)| (m, s as i8)).collect();
    let others: Vec<(u32, i8)> = blades.iter().copied().filter(|b| b.0 != 0).collect();
    let [(b, sb)] = others.as_slice() else {
        return false;
    };
    let Some(isq) = blade_square(alg, *b) else {
        return false;
    };
    let support: BTreeSet<u32> = [0, *b].into_iter().collect();
    let Some(out) = spec.kinds.iter().find(|o| {
        o.layout.blades.len() == 2
            && o.layout.blades.iter().map(|x| x.0).collect::<BTreeSet<_>>() == support
    }) else {
        return false;
    };
    let pos = |layout: &crate::table::Layout, m: u32| layout.position(m);
    // The input's coefficients of 1 and B, signs applied.
    let scalar = match pos(&k.layout, 0) {
        Some((i, s)) => format!("{}self.c[{i}]", if s > 0 { "" } else { "-" }),
        None => "T::zero()".into(),
    };
    let (bi, _) = pos(&k.layout, *b).expect("the blade");
    let bcoef = format!("{}self.c[{bi}]", if *sb > 0 { "" } else { "-" });
    let (c, sn) = match isq {
        -1 => ("cos", "sin"),
        1 => ("cosh", "sinh"),
        _ => ("", ""),
    };
    let (cs, ss) = if isq == 0 {
        ("T::one()".to_string(), "b".to_string())
    } else {
        (format!("b.{c}()"), format!("b.{sn}()"))
    };
    let (o0, so0) = pos(&out.layout, 0).expect("a scalar");
    let (ob, sob) = pos(&out.layout, *b).expect("the blade");
    let mut coeffs = vec![String::new(); 2];
    coeffs[o0] = format!("{}e * ({cs})", if so0 > 0 { "" } else { "-" });
    coeffs[ob] = format!("{}e * ({ss})", if sob > 0 { "" } else { "-" });
    let oe = ext(out);
    let (kind_sq, name) = (
        match isq {
            -1 => "-1",
            1 => "+1",
            _ => "0",
        },
        &out.name,
    );
    let _ = write!(
        body,
        "    /// The exponential: for `x = a + b B` with `B² = {kind_sq}`, `e^a (C(b) + S(b) B)` with `C, S` the
    /// cosine and sine (`B² = -1`), the hyperbolic ones (`+1`) or `1, b` (`0`). A `{name}`, not a
    /// `Unit`: `x ~x` need not be 1.
    #[inline]
    pub fn exp(self) -> {name}<(), T{oe}> {{
        let (a, b) = ({scalar}, {bcoef});
        let e = a.exp();
        {name}::from_coeffs([{}])
    }}

",
        coeffs.join(", ")
    );
    true
}

/// Whether `p` is minus a sum of squares of single variables, hence never positive.
/// `exp` of `x = z + V` with a central part `z = a + b J` (the scalar, and a blade `J` of the
/// kind whose square is a scalar and which commutes with every other blade, or none) and a rest
/// `V` whose square is a Study number `λ + μ J'` (`J'` the blade `J`, or any blade where there
/// is no `J`): `exp(x) = exp(z) (C(V²) + S(V²) V)`, `C` and `S` Study numbers. This takes a
/// single-grade kind whose square is a scalar (every kind of vectors: `cosh |v| + sinh |v| v̂`,
/// or `cos` and `sin` where `v²` is negative), a scalar plus one (a paravector), and VGA3D's
/// multivectors (`J = e123`, `(v + I w)² = v² − w² + 2 (v·w) I`). Bivector kinds have their
/// own, unit, exponential. The result is a plain value, in the smallest kind holding it, parts
/// included (no existing result changes): `exp(x) ~exp(x)` need not be 1.
fn emit_exp_central(spec: &AlgebraSpec, k: &KindSpec, x: &SymMv, body: &mut String) -> bool {
    let alg = &spec.algebra;
    let nv = k.layout.len() as Var;
    let masks: Vec<u32> = k.layout.blades.iter().map(|b| b.0).collect();
    let commutes = |a: u32, b: u32| alg.blade_product(a, b) == alg.blade_product(b, a);
    let candidates = std::iter::once(None).chain(
        masks
            .iter()
            .filter(|&&j| {
                j != 0 && blade_square(alg, j).is_some() && masks.iter().all(|&b| commutes(j, b))
            })
            .map(|&j| Some(j)),
    );
    for j in candidates {
        let v: SymMv = x
            .iter()
            .filter(|(m, _)| **m != 0 && Some(**m) != j)
            .map(|(m, p)| (*m, p.clone()))
            .collect();
        if v.is_empty() {
            continue;
        }
        let vsq = symbolic::binop(alg, BinOp::Gp, &v, &v);
        let Some(study) = study_structure(alg, &vsq) else {
            continue;
        };
        let (isq, blade) = match (j, study.blade) {
            (Some(jj), Some(b)) if b != jj => continue,
            (Some(jj), _) => (blade_square(alg, jj).expect("filtered"), Some(jj)),
            (None, b) => (study.isq, b),
        };
        let (c0, c1, s0, s1) = (nv, nv + 1, nv + 2, nv + 3);
        let mut out = symbolic::add(&scalar_mv(Poly::var(c0)), &scale_mv(&v, &Poly::var(s0)));
        if let Some(b) = blade {
            out = symbolic::add(&out, &blade_mv(b, Poly::var(c1)));
            let bv = symbolic::binop(alg, BinOp::Gp, &blade_mv(b, Poly::var(s1)), &v);
            out = symbolic::add(&out, &bv);
        }
        let Some(out_kind) = spec.kind_or_part_for_support(&symbolic::support(&out)) else {
            return false;
        };
        let coeffs = symbolic::to_coeffs(&out_kind.layout, &out).expect("fits");
        let (lam, mu) = (
            coef(&vsq, 0),
            study.blade.map_or_else(Poly::zero, |b| coef(&vsq, b)),
        );
        let (a, b) = (coef(x, 0), j.map_or_else(Poly::zero, |jj| coef(x, jj)));
        let pre = cse::compile_plain(&[lam, mu, a, b]);
        let prog = cse::compile_plain(&coeffs);
        let call = StudyCall {
            pre: &pre,
            args: &[0, 1, 2, 3],
            outs: &["c0", "c1", "s0", "s1"],
            post: &prog,
            locals: &["c0", "c1", "s0", "s1"],
        };
        let (lets, outs) = study_method(
            k,
            &call,
            |a| {
                format!(
                    "gx::__private::study::exp_coeffs_central({isq}, {}, {}, {}, {})",
                    a[0], a[1], a[2], a[3]
                )
            },
            None,
            &mut Vec::new(),
        );
        let (on, oe) = (&out_kind.name, ext(out_kind));
        let split = match j {
            Some(jj) => format!(
                "the central part `z` the scalar and `{}`, ",
                alg.blade_name(jj)
            ),
            None if k.layout.position(0).is_some() => "the central part `z` the scalar, ".into(),
            None => String::new(),
        };
        let _ = write!(
            body,
            "    /// The exponential, `exp(z + V) = exp(z) (C(V²) + S(V²) V)` with {split}`V` the rest and\n    /// `V²` a Study number (`cosh |v| + sinh |v| v̂` for a vector of positive square, `cos` and\n    /// `sin` for a negative one). A `{on}`, not a `Unit`: `x ~x` need not be 1.\n    #[inline]\n    #[allow(unused_variables)]\n    pub fn exp(self) -> {on}<(), T{oe}> {{\n        T::vectorize(#[inline(always)] move || {{\n        let x = self.c;\n{lets}        {on}::from_coeffs([{}])\n        }})\n    }}\n\n",
            outs.join(", ")
        );
        return true;
    }
    false
}

fn nonpositive(p: &Poly) -> bool {
    !p.is_zero()
        && p.0
            .iter()
            .all(|(m, c)| *c < Rational::ZERO && m.0.len() == 2 && m.0[0] == m.0[1])
}

/// Which value methods were emitted for a kind, and their output kinds.
#[derive(Clone, Debug, Default)]
#[allow(clippy::struct_excessive_bools)] // one flag per optional method, not a state machine
pub struct ValueMethods {
    /// Kind name.
    pub kind: String,
    /// `norm_squared` and `norm`.
    pub norm: bool,
    /// `antinorm_squared` and `antinorm`, and what the first is of an intrinsic value (of an
    /// extrinsic one it is `norm_squared`, or zero without one). `None` for a kind over the
    /// budget, which has no value methods.
    pub antinorm: Option<DualNorm>,
    /// `inverse`, with its output kind.
    pub inverse: Option<String>,
    /// Whether `inverse` is the general one (Shirokov's, ADR-037) rather than a closed form.
    pub inverse_general: bool,
    /// `normalized`.
    pub normalized: bool,
    /// `exp`, with its output kind.
    pub exp: Option<String>,
    /// `Unit::log`, with its output kind.
    pub log: Option<String>,
    /// `sqrt`, a unit versor's.
    pub sqrt: bool,
    /// `sqrt` of a scalar kind, the number's (`Sqrt` with `Output = Self`).
    pub sqrt_scalar: bool,
    /// The methods that have a WGSL form, in language-neutral form (see [`crate::kernel`]).
    pub kernels: Vec<Kernel>,
}

/// The squared norm of an intrinsic value's dual, which its `antinorm_squared` is: of which
/// dual, or zero where that norm vanishes on the kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualNorm {
    /// Identically zero.
    Zero,
    /// Of the Hodge dual `~x I`, in a non-degenerate algebra: `(I ~I)` times `norm_squared`.
    Hodge,
    /// Of the complement `dual()`, in a degenerate algebra, where the Hodge dual vanishes on
    /// the null blades.
    Complement,
}

/// The scalar part of `d ~d` for the dual `d` of `x` that numga's `dot` of intrinsic operands
/// takes: the Hodge dual `~x I` in a non-degenerate algebra, the complement in a degenerate
/// one. `rev` is `~x`.
fn dual_norm_squared(alg: &Algebra, x: &SymMv, rev: &SymMv) -> (Poly, DualNorm) {
    let pseudoscalar = blade_mv(alg.pseudoscalar(), Poly::constant(Rational::ONE));
    let squared = symbolic::binop(alg, BinOp::Gp, &pseudoscalar, &pseudoscalar);
    let (dual, which) = if coef(&squared, 0).is_zero() {
        (symbolic::unop(alg, UnOp::Dual, x), DualNorm::Complement)
    } else {
        (
            symbolic::binop(alg, BinOp::Gp, rev, &pseudoscalar),
            DualNorm::Hodge,
        )
    };
    let reversed = symbolic::unop(alg, UnOp::Reverse, &dual);
    let norm = coef(&symbolic::binop(alg, BinOp::Gp, &dual, &reversed), 0);
    let which = if norm.is_zero() {
        DualNorm::Zero
    } else {
        which
    };
    (norm, which)
}

/// `antinorm_squared` and `antinorm` (numga's `antinorm`, ADR-009): the squared norm of the
/// value itself where it is extrinsic, of its dual where it is intrinsic. One expression where
/// the two agree (a Euclidean algebra), a choice by the orientation's constant otherwise; the
/// dual's norm is `±norm_squared` in a non-degenerate algebra and a straight-line sum of its
/// own in a degenerate one.
fn emit_antinorm(
    n0: &Poly,
    dual_norm: &Poly,
    which: DualNorm,
    has_norm: bool,
    body_coef: &mut String,
    body: &mut String,
) {
    let extrinsic = if has_norm {
        "self.norm_squared()"
    } else {
        "T::zero()"
    };
    let intrinsic = if dual_norm.is_zero() {
        "T::zero()".to_string()
    } else if has_norm && dual_norm == n0 {
        "self.norm_squared()".to_string()
    } else if has_norm && *dual_norm == -n0 {
        "-self.norm_squared()".to_string()
    } else {
        let prog = cse::compile_plain(std::slice::from_ref(dual_norm));
        let (lets, outs) = prog.lets_and_outputs(&x_var, "t");
        // The lines come indented for a method's body; here they stand one block deeper.
        let lets = lets.replace('\n', "\n    ");
        format!("let x = self.c;\n    {lets}        {}", outs[0])
    };
    let of_itself = if has_norm {
        "Of an extrinsic value it is `norm_squared`."
    } else {
        "Of an extrinsic value it is zero: `x ~x` has no scalar part on this kind."
    };
    let of_dual = match which {
        DualNorm::Zero => "Of an intrinsic value it is zero: the dual has no norm on this kind.",
        DualNorm::Hodge if has_norm && dual_norm == n0 => {
            "Of an intrinsic value it is the squared norm of the Hodge dual `hodge()`, which here\n    /// is `norm_squared` again (`I ~I = 1`)."
        }
        DualNorm::Hodge if has_norm && *dual_norm == -n0 => {
            "Of an intrinsic value it is the squared norm of the Hodge dual `hodge()`, which here\n    /// is `-norm_squared` (`I ~I = −1`)."
        }
        DualNorm::Hodge => {
            "Of an intrinsic value it is the squared norm of the Hodge dual `hodge()`."
        }
        DualNorm::Complement => {
            "Of an intrinsic value it is the squared norm of the complement `dual()`, the Hodge dual\n    /// being zero on the null blades of this algebra: it reads the coefficients on the blades\n    /// that hold the null basis vector (in PGA a point's bulk, a direction's length, a joined\n    /// line's moment)."
        }
    };
    let value = if extrinsic == intrinsic {
        format!("        {extrinsic}\n")
    } else {
        format!(
            "        if <O as gx::Orientation>::SIGN > 0 {{\n            {extrinsic}\n        }} else {{\n            {intrinsic}\n        }}\n"
        )
    };
    // A polynomial, so it asks `Coef` only, as `norm_squared` does.
    if !body_coef.is_empty() {
        body_coef.push('\n');
    }
    let _ = write!(
        body_coef,
        "    /// The squared antinorm, numga's `x.dot(x)`: the squared norm of the value itself where\n    /// it is extrinsic, and of its dual where it is intrinsic.\n    /// {of_itself}\n    /// {of_dual}\n    /// Signed, as the squared norm is.\n    #[inline(always)]\n    pub fn antinorm_squared(self) -> T {{\n{value}    }}\n"
    );
    body.push_str(
        "    /// The antinorm, `sqrt(|antinorm_squared|)`: the size of an intrinsic value through its\n    /// dual, where the norm is its size through the metric as it stands. numga's `antinorm`,\n    /// which is NaN where the square is negative; here the absolute value is taken, as the\n    /// norm takes it.\n    #[inline(always)]\n    pub fn antinorm(self) -> T {\n        self.antinorm_squared().abs().sqrt()\n    }\n\n",
    );
}

/// Input variable `v` of a value method: coefficient `v` of `let x = self.c;`.
fn x_var(v: Var) -> String {
    format!("x[{v}]")
}

/// A one-parameter kernel on kind `k`, or `None` when it is too large for the WGSL modules.
fn value_kernel(
    k: &KindSpec,
    name: &str,
    doc: &str,
    result: Ty,
    steps: Vec<Step>,
) -> Option<Kernel> {
    k.fits_wgsl().then(|| Kernel {
        name: name.to_string(),
        doc: doc.to_string(),
        params: vec![("x".into(), Ty::Kind(k.name.clone()))],
        result,
        steps,
        entries: None,
    })
}

/// A value method around one call of a Study function: `pre` computes the call's arguments (its
/// outputs `args`) from `x`, the call binds `outs`, and `post` computes the result from `x` and
/// `locals` (its variables `nv..`, in order).
struct StudyCall<'a> {
    pre: &'a crate::slp::Program,
    args: &'a [usize],
    outs: &'a [&'a str],
    post: &'a crate::slp::Program,
    locals: &'a [&'a str],
}

/// The method's `let` lines (for its body after `let x = …;`) and the result's coefficient
/// expressions. `call` writes the call from its arguments' expressions; `kernel`, the name, doc,
/// result type and Study function of the same steps as a kernel (for the WGSL modules).
fn study_method(
    k: &KindSpec,
    c: &StudyCall,
    call: impl FnOnce(&[String]) -> String,
    kernel: Option<(String, String, Ty, StudyFn)>,
    kernels: &mut Vec<Kernel>,
) -> (String, Vec<String>) {
    let nv = k.layout.len();
    if let Some((name, doc, result, func)) = kernel {
        let mut post_vars = arg_vars(&[nv]);
        post_vars.extend(
            c.locals
                .iter()
                .enumerate()
                .map(|(i, l)| ((nv + i) as Var, Source::Local((*l).into()))),
        );
        kernels.extend(value_kernel(
            k,
            &name,
            &doc,
            result,
            vec![
                Step::Lets {
                    prog: c.pre.clone(),
                    prefix: "p".into(),
                    vars: arg_vars(&[nv]),
                },
                Step::Study {
                    func,
                    args: c.args.iter().map(|&i| (0, i)).collect(),
                    outs: c.outs.iter().map(|o| (*o).to_string()).collect(),
                },
                Step::Lets {
                    prog: c.post.clone(),
                    prefix: "t".into(),
                    vars: post_vars,
                },
            ],
        ));
    }
    let (mut lets, pre) = c.pre.lets_and_outputs(&x_var, "p");
    let args: Vec<String> = c.args.iter().map(|&i| pre[i].clone()).collect();
    let lhs = match c.outs {
        [one] => (*one).to_string(),
        many => format!("[{}]", many.join(", ")),
    };
    let _ = writeln!(lets, "        let {lhs} = {};", call(&args));
    let names = |v: Var| {
        let v = v as usize;
        if v < nv {
            format!("x[{v}]")
        } else {
            c.locals[v - nv].to_string()
        }
    };
    let (post, outs) = c.post.lets_and_outputs(&names, "t");
    lets.push_str(&post);
    (lets, outs)
}

/// The orientation argument naming `k`'s extrinsic values after `<(), T`: nothing where that is
/// `k`'s default, `, gx::Extrinsic` where `k` is declared intrinsic (ADR-051). The methods that
/// work in extrinsic values (`exp`, `log`, the products inside the general inverse) name their
/// kinds through it, so a kind declared intrinsic compiles and the standard algebras' code reads
/// as before.
fn ext(k: &KindSpec) -> &'static str {
    if k.intrinsic { ", gx::Extrinsic" } else { "" }
}

/// `doc` as a method's doc comment, one `    /// ` line per line.
fn method_doc(doc: &str) -> String {
    doc.lines().fold(String::new(), |mut s, l| {
        let _ = writeln!(s, "    /// {l}");
        s
    })
}

/// The method `exp` returning a unit `{on}`, from the lines `lets` after `let x = self.c;` and
/// the result's coefficients `outs`.
fn unit_exp_method(doc: &str, on: &str, oe: &str, lets: &str, outs: &[String]) -> String {
    format!(
        "{}    #[inline]\n    #[allow(unused_variables)]\n    pub fn exp(self) -> gx::Unit<{on}<(), T{oe}>> {{\n        T::vectorize(#[inline(always)] move || {{\n        let x = self.c;\n{lets}        gx::Unit::new_unchecked({on}::from_coeffs([{}]))\n        }})\n    }}\n\n",
        method_doc(doc),
        outs.join(", ")
    )
}

/// `gx::Log` of a unit `{name}` with the bivector kind `{on}`, from the lines `lets` after
/// `let x = unit.into_inner().c;` and the result's coefficients `outs`.
fn log_impl(name: &str, on: &str, lets: &str, outs: &[String]) -> String {
    format!(
        "impl<T: gx::Real> gx::Log for {name}<(), T, gx::Extrinsic> {{\n    type Output = {on}<(), T, gx::Extrinsic>;\n    /// The logarithm of a unit versor: the bivector `B` with `B.exp() == self`.\n    #[inline]\n    #[allow(unused_variables)]\n    fn log(unit: gx::Unit<Self>) -> {on}<(), T, gx::Extrinsic> {{\n        T::vectorize(#[inline(always)] move || {{\n        let x = unit.into_inner().c;\n{lets}        {on}::from_coeffs([{}])\n        }})\n    }}\n}}\n\n",
        outs.join(", ")
    )
}

/// `normalized`, `(x ~x)^(-1/2) x` with the factor from the Study call `c` (whose call `call`
/// writes from its arguments), and its kernel `{k}_normalized` of Study function `func`.
fn emit_normalized_by(
    k: &KindSpec,
    c: &StudyCall,
    call: impl FnOnce(&[String]) -> String,
    func: StudyFn,
    doc: &str,
    body: &mut String,
    kernels: &mut Vec<Kernel>,
) {
    let (lets, outs) = study_method(
        k,
        c,
        call,
        Some((
            format!("{}_normalized", snake(&k.name)),
            "Scaled to a unit versor, `(x ~x)^(-1/2) x`, so that `x ~x = 1`.".into(),
            Ty::Kind(k.name.clone()),
            func,
        )),
        kernels,
    );
    let _ = write!(
        body,
        "{}    #[inline(always)]\n    pub fn unit(self) -> gx::Unit<Self> {{\n        let x = self.c;\n{lets}        gx::Unit::new_unchecked({}::from_coeffs([{}]))\n    }}\n\n    /// The same, uncertified: `self` scaled so that `x ~x = 1`, as a plain value. [`unit`](Self::unit)\n    /// returns it as a [`gx::Unit`], which the cheaper unit kernels take.\n    #[inline(always)]\n    pub fn normalized(self) -> Self {{\n        self.unit().into_inner()\n    }}\n\n",
        method_doc(doc),
        k.name,
        outs.join(", ")
    );
}

/// Emit the value methods of kind `k`, returning the code of an inherent impl block (and
/// trait impls) for `K<(), T>`, and what was emitted.
#[allow(clippy::too_many_lines)]
pub fn value_methods(spec: &AlgebraSpec, k: &KindSpec) -> (String, ValueMethods) {
    let mut meta = ValueMethods {
        kind: k.name.clone(),
        ..ValueMethods::default()
    };
    let alg = &spec.algebra;
    let n = k.layout.len();
    // The value methods are read off the expansion of `x ~x`, `n²` products of coefficients:
    // none for a kind over the budget of the product kernels (more than 512 coefficients;
    // ADR-060). Such a kind keeps its products, casts and maps.
    if n * n > crate::emit::TERMS_MAX {
        return (String::new(), meta);
    }
    let nv = n as Var;
    let name = &k.name;
    let x = symbolic::variables(&k.layout, 0);
    let rev = symbolic::unop(alg, UnOp::Reverse, &x);
    let norm = symbolic::binop(alg, BinOp::Gp, &x, &rev);
    let mut body = String::new();
    // What is a polynomial asks `Coef` only (the prime field, a jet's exact coefficients).
    let mut body_coef = String::new();
    // `exp`, the `log` hint and `sqrt` exist for extrinsic values only (ADR-051): a force has
    // no exponential.
    let mut body_ext = String::new();
    let mut traits = String::new();

    // norm_squared / norm: the scalar part of x ~x.
    let n0 = coef(&norm, 0);
    meta.norm = !n0.is_zero();
    let ks = snake(name);
    if meta.norm {
        let prog = cse::compile_plain(std::slice::from_ref(&n0));
        meta.kernels.extend(value_kernel(
            k,
            &format!("{ks}_norm_squared"),
            "The squared norm: the scalar part of `x ~x`.",
            Ty::Scalar,
            vec![Step::Lets {
                prog: prog.clone(),
                prefix: "t".into(),
                vars: arg_vars(&[n]),
            }],
        ));
        let (lets, outs) = prog.lets_and_outputs(&x_var, "t");
        let _ = write!(
            body_coef,
            "    /// The squared norm: the scalar part of `x ~x`.\n    #[inline(always)]\n    pub fn norm_squared(self) -> T {{\n        let x = self.c;\n{lets}        {}\n    }}\n",
            outs[0]
        );
        body.push_str(
            "    /// The norm, `sqrt(|norm_squared|)`.\n    #[inline(always)]\n    pub fn norm(self) -> T {\n        self.norm_squared().abs().sqrt()\n    }\n\n",
        );
    }

    let (dual_norm, which) = dual_norm_squared(alg, &x, &rev);
    meta.antinorm = Some(which);
    emit_antinorm(&n0, &dual_norm, which, meta.norm, &mut body_coef, &mut body);

    if let Some(study) = study_structure(alg, &norm)
        && meta.norm
    {
        meta.inverse = emit_inverse(spec, k, &rev, &norm, &study, &mut body);
        meta.normalized = emit_normalized(spec, k, &x, &norm, &study, &mut body, &mut meta.kernels);
        emit_newton_step(spec, k, &x, &norm, &mut traits, &mut meta.kernels);
    } else if let Some((q, qq)) = general_four(alg, &norm)
        && meta.norm
    {
        // 5D: x ~x = a + X with X a 4-vector, X² = q a scalar.
        let conj = symbolic::add(
            &scalar_mv(n0.clone()),
            &scale_mv(&q, &Poly::constant(-Rational::ONE)),
        );
        let d = &(&n0 * &n0) - &qq;
        meta.inverse = emit_inverse_by(spec, k, &rev, &conj, &d, &mut body);
        if let Some(on) = &meta.inverse {
            emit_try_inverse(k, &norm, &d, on, &mut body);
        }
        meta.normalized =
            emit_normalized_q(spec, k, &x, &n0, &q, &qq, &mut body, &mut meta.kernels);
        emit_newton_step(spec, k, &x, &norm, &mut traits, &mut meta.kernels);
    }
    // Every other kind: the inverse as a polynomial in x (Shirokov), in its product closure.
    if meta.inverse.is_none() && !k.layout.blades.is_empty() {
        meta.inverse = emit_inverse_general(spec, k, &mut body);
        meta.inverse_general = meta.inverse.is_some();
    }

    // exp: for kinds made of bivectors, when B² is a Study number.
    let all_grade2 = k.layout.blades.iter().all(|(m, _)| m.count_ones() == 2);
    if all_grade2 {
        let bsq = symbolic::binop(alg, BinOp::Gp, &x, &x);
        if let Some(study) = study_structure(alg, &bsq) {
            let (c0, c1, s0, s1) = (nv, nv + 1, nv + 2, nv + 3);
            let one = scalar_mv(Poly::var(c0));
            let mut out = symbolic::add(&one, &scale_mv(&x, &Poly::var(s0)));
            if let Some(b) = study.blade {
                let bmv = blade_mv(b, Poly::var(c1));
                out = symbolic::add(&out, &bmv);
                let bx = symbolic::binop(alg, BinOp::Gp, &blade_mv(b, Poly::var(s1)), &x);
                out = symbolic::add(&out, &bx);
            }
            if let Some(ok) = spec.kind_for_support(&symbolic::support(&out)) {
                let out_kind = ok.clone();
                let coeffs = symbolic::to_coeffs(&out_kind.layout, &out).expect("fits");
                let lam = coef(&bsq, 0);
                let mu = study.blade.map_or_else(Poly::zero, |b| coef(&bsq, b));
                let pre = cse::compile_plain(&[lam, mu]);
                let prog = cse::compile_plain(&coeffs);
                let call = StudyCall {
                    pre: &pre,
                    args: &[0, 1],
                    outs: &["c0", "c1", "s0", "s1"],
                    post: &prog,
                    locals: &["c0", "c1", "s0", "s1"],
                };
                let rotation =
                    nonpositive(&coef(&bsq, 0)) && (study.isq == 0 || study.blade.is_none());
                let doc = format!(
                    "The exponential, a unit `{}`: `exp(B) = C(B²) + S(B²) B`.",
                    out_kind.name
                );
                let result = Ty::Kind(out_kind.name.clone());
                // A rotation (the scalar part of B² is minus a sum of squares): real trig.
                let kernel = if rotation {
                    out_kind
                        .fits_wgsl()
                        .then(|| (format!("{ks}_exp"), doc, result, StudyFn::ExpRotation))
                } else {
                    Some((format!("{ks}_exp"), doc, result, StudyFn::Exp(study.isq)))
                };
                let isq = study.isq;
                let (lets, outs) = study_method(
                    k,
                    &call,
                    |a| {
                        if rotation {
                            format!(
                                "gx::__private::study::exp_coeffs_rotation({}, {})",
                                a[0], a[1]
                            )
                        } else {
                            format!(
                                "gx::__private::study::exp_coeffs({isq}, {}, {})",
                                a[0], a[1]
                            )
                        }
                    },
                    kernel,
                    &mut meta.kernels,
                );
                body_ext.push_str(&unit_exp_method(
                    "The exponential, a unit versor: `exp(B) = C(B²) + S(B²) B` with `B²` a Study number.",
                    &out_kind.name,
                    ext(&out_kind),
                    &lets,
                    &outs,
                ));
                meta.exp = Some(out_kind.name);
            }
        }
    }

    // exp in 5D: B² = λ + Q with a 4-vector Q (several blades) whose square is a scalar.
    if all_grade2 && meta.exp.is_none() {
        meta.exp = emit_exp_general(spec, k, &x, &mut body_ext, &mut meta.kernels);
    }
    // exp in closed form from 6D to 9D (three or four invariant planes, docs/log6d.md §12).
    if all_grade2 && meta.exp.is_none() {
        meta.exp = emit_exp_closed(spec, k, &mut body_ext, &mut meta.kernels);
    }
    // exp in any dimension: scaling and squaring in the product closure.
    if all_grade2 && meta.exp.is_none() {
        meta.exp = emit_exp_fallback(spec, k, &mut body_ext);
    }

    // exp of a scalar plus one blade whose square is a constant (STA's pseudoscalar, a phasor);
    // else of a central part plus a rest whose square is a Study number (vectors, paravectors,
    // VGA3D's multivectors).
    if meta.exp.is_none() && !all_grade2 && !emit_exp_single_blade(spec, k, &mut body_ext) {
        emit_exp_central(spec, k, &x, &mut body_ext);
    }

    // log: for unit versors whose parts are a Study number and a bivector.
    meta.log = emit_log(spec, k, &x, &mut traits, &mut meta.kernels);
    if meta.log.is_none() {
        meta.log = emit_log_general(spec, k, &x, &mut traits, &mut meta.kernels);
    }
    if meta.log.is_none() {
        meta.log = emit_log_fallback(spec, k, &mut traits, &mut meta.kernels);
    }
    // `log` is `Unit::log`. On a plain versor, a method whose bound never holds turns "no method
    // named `log`" into `LogNeedsUnit`'s message, which says how to get a `Unit`.
    if let Some(on) = &meta.log {
        let _ = write!(
            body_ext,
            "    /// Not callable: the logarithm is [`gx::Unit::log`], on a certified unit versor\n    /// (`self.unit().log()`). This method only makes the compile error say so.\n    #[doc(hidden)]\n    #[inline(always)]\n    pub fn log(self) -> {on}<(), T, gx::Extrinsic>\n    where\n        Self: gx::__private::LogNeedsUnit<{on}<(), T, gx::Extrinsic>>,\n    {{\n        gx::__private::LogNeedsUnit::log(self)\n    }}\n\n"
        );
    }

    // sqrt of a unit versor: normalize(1 + R). A scalar's is its number's: as a versor every
    // positive scalar normalizes to 1, so `normalize(1 + s)` would be 1 for all of them.
    let scalar_idx = k.layout.position(0);
    if scalar_idx.is_some() && k.layout.len() == 1 {
        meta.sqrt_scalar = true;
        let _ = write!(
            body_ext,
            "    /// The square root of the number (NaN below zero, as `f64::sqrt`).\n    #[inline(always)]\n    pub fn sqrt(self) -> Self {{\n        {name}::from_coeffs([self.c[0].sqrt()])\n    }}\n\n"
        );
    } else if let (Some((si, ss)), true) = (scalar_idx, meta.normalized) {
        meta.sqrt = true;
        let _ = write!(
            body_ext,
            "    /// The principal square root of a unit versor, `normalize(1 + R)` (not defined for `R = -1`).\n    #[inline(always)]\n    pub fn sqrt(self) -> gx::Unit<Self> {{\n        let mut c = self.c;\n        c[{si}] = c[{si}] {} T::one();\n        {name}::from_coeffs(c).unit()\n    }}\n\n",
            if ss > 0 { "+" } else { "-" }
        );
    }

    let mut out = String::new();
    if !body_coef.is_empty() {
        let _ = write!(
            out,
            "impl<T: gx::Coef, O: gx::Orientation> {name}<(), T, O> {{\n{body_coef}}}\n\n"
        );
    }
    if !body.is_empty() {
        let _ = write!(
            out,
            "impl<T: gx::Real, O: gx::Orientation> {name}<(), T, O> {{\n{body}}}\n\n"
        );
    }
    if !body_ext.is_empty() {
        let _ = write!(
            out,
            "impl<T: gx::Real> {name}<(), T, gx::Extrinsic> {{\n{body_ext}}}\n\n"
        );
    }
    out.push_str(&traits);
    (out, meta)
}

fn emit_inverse(
    spec: &AlgebraSpec,
    k: &KindSpec,
    rev: &SymMv,
    norm: &SymMv,
    study: &Study,
    body: &mut String,
) -> Option<String> {
    let n0 = coef(norm, 0);
    let nb = study.blade.map_or_else(Poly::zero, |b| coef(norm, b));
    // (a + bB)⁻¹ = (a - bB) / (a² - isq b²)
    let mut conj = scalar_mv(n0.clone());
    if let Some(b) = study.blade {
        conj = symbolic::add(&conj, &blade_mv(b, -&nb));
    }
    let d = &(&n0 * &n0) - &(&nb * &nb).scale(Rational::int(i128::from(study.isq)));
    let on = emit_inverse_by(spec, k, rev, &conj, &d, body)?;
    emit_try_inverse(k, norm, &d, &on, body);
    Some(on)
}

/// The checked twin of a closed-form inverse, `try_inverse`: `None` where `x ~x`, the Study
/// number `N` the inverse divides by (through its norm `d = N conj(N)`), is zero to working
/// precision. Two tests, in any lane: `N` vanishes next to `x`, `|N| ≤ n ε ‖x‖²` (the size of
/// its rounding, with `|N|` the root of the sum of its coefficients' squares, `‖x‖²` of `x`'s,
/// and `n` the number of `x`'s coefficients), or `d` is lost to cancellation,
/// `|d| ≤ n ε |N|²` (a Study number `a + bB` with `a² ≈ B² b²`); and the inverse is finite.
fn emit_try_inverse(k: &KindSpec, norm: &SymMv, d: &Poly, on: &str, body: &mut String) {
    let n = k.layout.len();
    let size = (0..n as Var).fold(Poly::zero(), |s, i| &s + &(&Poly::var(i) * &Poly::var(i)));
    let parts: Vec<Poly> = symbolic::support(norm)
        .into_iter()
        .map(|b| coef(norm, b))
        .collect();
    let mut polys = vec![size];
    polys.extend(parts.iter().cloned());
    polys.push(d.clone());
    let prog = cse::compile_plain(&polys);
    let (lets, outs) = prog.lets_and_outputs(&x_var, "t");
    let squares: Vec<String> = outs[1..=parts.len()]
        .iter()
        .map(|p| format!("{p} * {p}"))
        .collect();
    let _ = write!(
        body,
        "    /// [`inverse`](Self::inverse), or `None` where `x` has no inverse to working precision:\n    /// where `x ~x`, the Study number `N` the inverse divides by, is zero next to `x`\n    /// (`|N| ≤ n ε ‖x‖²`, with `|N|²` and `‖x‖²` the sums of the squared coefficients of `N`\n    /// and `x`, and `n = {n}` the number of `x`'s), or its norm `d = N conj(N)` is lost to\n    /// cancellation (`|d| ≤ n ε |N|²`), in any lane; or where the inverse is not finite.\n    #[inline]\n    pub fn try_inverse(self) -> Option<{on}<(), T, O>> {{\n        let x = self.c;\n{lets}        let (size, d) = ({}, {});\n        let parts = {};\n        let tol = T::from_i64({n}) * T::epsilon();\n        if T::all_lt(tol * size, parts.sqrt()) && T::all_lt(tol * parts, d.abs()) {{\n            Some(self.inverse()).filter(gx::Extensor::is_finite)\n        }} else {{\n            None\n        }}\n    }}\n\n",
        outs[0],
        outs[parts.len() + 1],
        squares.join(" + "),
    );
}

/// `~x (x ~x)⁻¹ = ~x conj / d`, with `conj` the conjugate of the norm and `d = (x ~x) conj` a
/// scalar polynomial.
fn emit_inverse_by(
    spec: &AlgebraSpec,
    k: &KindSpec,
    rev: &SymMv,
    conj: &SymMv,
    d: &Poly,
    body: &mut String,
) -> Option<String> {
    let alg = &spec.algebra;
    let nv = k.layout.len() as Var;
    let num = symbolic::binop(alg, BinOp::Gp, rev, conj);
    let out_kind = spec.result_kind(&symbolic::support(&num), &[k])?.clone();
    let r = nv;
    let coeffs: Vec<Poly> = symbolic::to_coeffs(&out_kind.layout, &num)
        .expect("fits")
        .iter()
        .map(|c| c * &Poly::var(r))
        .collect();
    let stages = vec![Stage {
        var: r,
        op: StageOp::Call(Func::Recip),
        args: vec![d.clone()],
    }];
    let relations = vec![&(d * &Poly::var(r)) - &Poly::constant(Rational::ONE)];
    let (prog, _) = cse::compile_staged_best(&coeffs, &stages, &relations);
    let (lets, outs) = prog.lets_and_outputs(&x_var, "t");
    let on = &out_kind.name;
    let _ = write!(
        body,
        "    /// The inverse under the geometric product, `~x (x ~x)⁻¹` ({}).\n    #[inline(always)]\n    pub fn inverse(self) -> {on}<(), T, O> {{\n        let x = self.c;\n{lets}        {on}::from_coeffs([{}])\n    }}\n\n",
        prog.cost(),
        outs.join(", ")
    );
    Some(on.clone())
}

/// The inverse of a kind without a closed form (no Study structure), by Shirokov's method
/// (*On computing the determinant, other characteristic polynomial coefficients, and inverse in
/// Clifford algebras of arbitrary dimension*, 2021): the Faddeev–LeVerrier recursion on left
/// multiplication, which needs only products and scalar parts, in the smallest kind closed under
/// the product. Its degree is the dimension of a faithful representation in which the trace is
/// that dimension times the scalar part: `2^⌈(p+q)/2⌉` for `R(p, q)` (both half-spinor modules
/// in odd dimension). Null directions can raise it (to at most `2^r` times; `R(2,0,2)` needs 8,
/// not Shirokov's 4) and give the recursion repeated eigenvalues it cannot resolve, so where
/// they are basis vectors the recursion runs on the part of `x` free of them, and a finite
/// series adds the nilpotent rest. Newton–Schulz steps
/// then restore the digits the recursion loses at high degree (ADR-037).
fn emit_inverse_general(spec: &AlgebraSpec, k: &KindSpec, body: &mut String) -> Option<String> {
    let alg = &spec.algebra;
    let closure = product_closure(spec, k)?;
    let e = spec.kind_for_support(&closure)?.clone();
    let (p, q, r) = alg.signature();
    if !some_invertible(alg, k, 1u32 << ((p + q).div_ceil(2) + r)) {
        return None;
    }
    // `matrix inverse;`: by LU in the matrix representation, where the algebra has one.
    if spec.matrix_inverse
        && let Some(en) = crate::emit_matrix::inverse(spec, k, &e, ext(&e), body)
    {
        return Some(en);
    }
    // The null basis vectors (zero rows of the metric). Where they span the metric's radical,
    // `x = a + n` with `a` free of them and `n` nilpotent, and the recursion runs on `a` alone,
    // at the non-degenerate degree: repeated eigenvalues in Jordan blocks, which a null
    // direction gives left multiplication, cost it all its digits in 7D and 8D PGA.
    let null: u32 = alg
        .metric()
        .iter()
        .enumerate()
        .filter(|(_, row)| row.iter().all(|&v| v == 0))
        .fold(0, |m, (i, _)| m | (1 << i));
    let split = null.count_ones() as usize == r && r > 0;
    let degree = if split {
        1u32 << (p + q).div_ceil(2)
    } else {
        1u32 << ((p + q).div_ceil(2) + r)
    };
    let (en, name, eo) = (&e.name, &k.name, ext(&e));
    let embedding = k.layout.embed_in(&e.layout)?;
    let embed = embed_lines(&embedding, "scale");
    let (one, one_sign) = e.layout.position(0)?;
    // `⟨u⟩₀` and `u − c` in `e`'s layout, whose scalar blade may be stored negated.
    let (get, put) = if one_sign > 0 { ("", "-") } else { ("-", "+") };
    let two = if one_sign > 0 {
        "+ T::from_i64(2)"
    } else {
        "- T::from_i64(2)"
    };
    // Refinement steps: one where the recursion is short, two at degree 32 (9D).
    let steps = if degree <= 16 { 1 } else { 2 };
    let (body_of, neumann) = if split {
        let zeroed: Vec<String> = e
            .layout
            .blades
            .iter()
            .enumerate()
            .filter(|(_, (m, _))| m & null != 0)
            .map(|(i, _)| format!("a.c[{i}] = T::zero();"))
            .collect();
        (
            format!(
                "        // The body `a` (no null direction) and the nilpotent rest `n = x − a`.\n        let mut a = x;\n        {}\n        let n = x - a;\n",
                zeroed.join(" ")
            ),
            format!(
                "        // x⁻¹ = Σₖ (−a⁻¹ n)ᵏ a⁻¹, k = 0..={r}: (a⁻¹ n)^{} = 0, every term holding a null\n        // direction twice.\n        let m = -(y * n);\n        let mut term = y;\n        for _ in 0..{r} {{\n            term = m * term;\n            y = y + term;\n        }}\n",
                r + 1
            ),
        )
    } else {
        ("        let a = x;\n".to_string(), String::new())
    };
    let what = if split {
        format!(
            "on the part of `x` free of the null direction(s), then a finite series for the\n    /// nilpotent rest ({r} term(s)), then {steps} Newton–Schulz step(s)"
        )
    } else {
        format!("then {steps} Newton–Schulz step(s)")
    };
    let _ = write!(
        body,
        "    /// The inverse under the geometric product, by Shirokov's method in `{en}` (no closed form\n    /// for `{name}` here): the inverse as a polynomial of degree {d} whose coefficients come\n    /// from the scalar parts of powers (the Faddeev–LeVerrier recursion on left multiplication,\n    /// {d} products in `{en}`), {what} (docs/design.md, ADR-037). `x` is scaled to its largest\n    /// coefficient first. Not finite where `x` has no inverse.\n    #[inline]\n    pub fn inverse(self) -> {en}<(), T, O>\n    where\n        T: Real,\n    {{\n        T::vectorize(#[inline(always)] move || {{\n        let mut size = T::zero();\n        for c in self.c {{\n            size = size.max(c.abs());\n        }}\n        let scale = size.recip();\n        let mut x = {en}::<(), T{eo}>::zero();\n{embed}{body_of}        // U₁ = a, Cₖ = (N/k) ⟨Uₖ⟩₀, Uₖ₊₁ = a (Uₖ − Cₖ); then a⁻¹ = (U_{{N−1}} − C_{{N−1}}) / C_N.\n        let mut prev = a;\n        let c = {get}a.c[{one}] * T::from_i64({n});\n        prev.c[{one}] = prev.c[{one}] {put} c;\n        for k in 2..{n}i64 {{\n            let u = a * prev;\n            let c = {get}u.c[{one}] * T::from_ratio({n}, k);\n            prev = u;\n            prev.c[{one}] = prev.c[{one}] {put} c;\n        }}\n        let det = {get}(a * prev).c[{one}];\n        let mut y = prev.gp(det.recip());\n{neumann}        // Newton–Schulz, y ← y (2 − x y), squares the residual: the recursion loses digits as\n        // its degree grows (to 10⁻⁴ at degree 32), and the step(s) restore them.\n        for _ in 0..{steps} {{\n            let mut t = -(x * y);\n            t.c[{one}] = t.c[{one}] {two};\n            y = y * t;\n        }}\n        y.gp(scale).with_orientation()\n        }})\n    }}\n\n",
        d = degree - 1,
        n = degree,
    );
    // The checked twin: there is no Study number to test, so the residual, as for the
    // iterative solvers (conjugate gradients' `try_solve`).
    let unscaled = embed_lines(&embedding, "");
    let _ = write!(
        body,
        "    /// [`inverse`](Self::inverse), or `None` where it fails: where a coefficient of the\n    /// residual `x x⁻¹ − 1` is above `√ε`, in any lane, or the inverse is not finite. (The\n    /// general inverse has no Study number `x ~x` to test against `‖x‖²`, as the closed forms'\n    /// `try_inverse` does; the residual is the test of the iterative solvers.)\n    #[inline]\n    pub fn try_inverse(self) -> Option<{en}<(), T, O>> {{\n        let y = self.inverse();\n        let mut x = {en}::<(), T{eo}>::zero();\n{unscaled}        let y0: {en}<(), T{eo}> = y.with_orientation();\n        let mut r = (x * y0).c;\n        r[{one}] = r[{one}] {put} T::one();\n        let tol = T::epsilon().sqrt();\n        if r.iter().all(|&c| T::all_lt(c.abs(), tol)) {{\n            Some(y).filter(gx::Extensor::is_finite)\n        }} else {{\n            None\n        }}\n    }}\n\n",
    );
    Some(en.clone())
}

/// Whether some value of the kind has an inverse: Shirokov's last coefficient `C_N`, a
/// polynomial in the coefficients that vanishes exactly where there is none, is nonzero at a
/// random point (computed modulo `2⁶¹ − 1`; a nonzero residue proves `C_N ≢ 0`). It is
/// identically zero for kinds of nilpotent values, such as a PGA pseudoscalar.
fn some_invertible(alg: &Algebra, k: &KindSpec, degree: u32) -> bool {
    const P: u128 = (1 << 61) - 1;
    let modp = |v: i128| v.rem_euclid(P as i128) as u128;
    let inv = |a: u128| {
        // a^(P−2) mod P
        let (mut base, mut e, mut acc) = (a % P, P - 2, 1u128);
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % P;
            }
            base = base * base % P;
            e >>= 1;
        }
        acc
    };
    let product = |x: &BTreeMap<u32, u128>, y: &BTreeMap<u32, u128>| {
        let mut out: BTreeMap<u32, u128> = BTreeMap::new();
        for (&a, &ca) in x {
            for (&b, &cb) in y {
                for &(m, v) in &alg.blade_product(a, b) {
                    let t = ca * cb % P * modp(i128::from(v)) % P;
                    let e = out.entry(m).or_default();
                    *e = (*e + t) % P;
                }
            }
        }
        out
    };
    let mut state = 0x5eed_1e55_u64;
    (0..2).any(|_| {
        let x: BTreeMap<u32, u128> = k
            .layout
            .blades
            .iter()
            .map(|(m, _)| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                (*m, u128::from(z ^ (z >> 31)) % P)
            })
            .collect();
        let n = u128::from(degree);
        let scalar = |u: &BTreeMap<u32, u128>| u.get(&0).copied().unwrap_or(0);
        let mut prev = x.clone();
        let mut c = scalar(&x) * n % P;
        *prev.entry(0).or_default() = (scalar(&prev) + P - c) % P;
        for kk in 2..n {
            let u = product(&x, &prev);
            c = scalar(&u) * n % P * inv(kk) % P;
            prev = u;
            *prev.entry(0).or_default() = (scalar(&prev) + P - c) % P;
        }
        scalar(&product(&x, &prev)) != 0
    })
}

fn emit_normalized(
    spec: &AlgebraSpec,
    k: &KindSpec,
    x: &SymMv,
    norm: &SymMv,
    study: &Study,
    body: &mut String,
    kernels: &mut Vec<Kernel>,
) -> bool {
    let alg = &spec.algebra;
    let nv = k.layout.len() as Var;
    let (s0, s1) = (nv, nv + 1);
    // (x ~x)^(-1/2) x, with the Study factor on the left.
    let mut s = scalar_mv(Poly::var(s0));
    if let Some(b) = study.blade {
        s = symbolic::add(&s, &blade_mv(b, Poly::var(s1)));
    }
    let out = symbolic::binop(alg, BinOp::Gp, &s, x);
    let Some(coeffs) = symbolic::to_coeffs(&k.layout, &out) else {
        return false;
    };
    let n0 = coef(norm, 0);
    let nb = study.blade.map_or_else(Poly::zero, |b| coef(norm, b));
    let pre = cse::compile_plain(&[n0, nb]);
    let prog = cse::compile_plain(&coeffs);
    let func = match (study.blade, study.isq) {
        (None, _) => StudyFn::RsqrtAbs,
        (Some(_), 0) => StudyFn::RsqrtNil,
        (Some(_), isq) => StudyFn::Rsqrt(isq),
    };
    let (args, outs): (&[usize], &[&str]) = if study.blade.is_some() {
        (&[0, 1], &["s0", "s1"])
    } else {
        (&[0], &["s0"])
    };
    let call = StudyCall {
        pre: &pre,
        args,
        outs,
        post: &prog,
        locals: &["s0", "s1"],
    };
    emit_normalized_by(
        k,
        &call,
        |a| match (study.blade, study.isq) {
            (None, _) => format!("({}).abs().sqrt().recip()", a[0]),
            (Some(_), 0) => format!("gx::__private::study::rsqrt_nil({}, {})", a[0], a[1]),
            (Some(_), isq) => format!("gx::__private::study::rsqrt({isq}, {}, {})", a[0], a[1]),
        },
        func,
        "Scaled to a unit versor, `(x ~x)^(-1/2) x`, so that `x ~x = 1` (`±1` when the norm is negative).",
        body,
        kernels,
    );
    true
}

/// `normalized` where `x ~x = a + X` with `X` a 4-vector and `X² = q` a scalar (5D):
/// `(a + X)^(-1/2) x = (s0 + s1 X) x`, the factor on the left (`X` need not commute with `x`),
/// with `[s0, s1] = rsqrt_q(a, q)`. De Keninck and Dorst, *Normalization, square roots, and the
/// exponential and logarithmic maps in geometric algebras of less than 6D* (2022).
#[allow(clippy::too_many_arguments)]
fn emit_normalized_q(
    spec: &AlgebraSpec,
    k: &KindSpec,
    x: &SymMv,
    n0: &Poly,
    q: &SymMv,
    qq: &Poly,
    body: &mut String,
    kernels: &mut Vec<Kernel>,
) -> bool {
    let alg = &spec.algebra;
    let nv = k.layout.len() as Var;
    let (s0, s1) = (nv, nv + 1);
    let left = symbolic::add(&scalar_mv(Poly::var(s0)), &scale_mv(q, &Poly::var(s1)));
    let out = symbolic::binop(alg, BinOp::Gp, &left, x);
    let Some(coeffs) = symbolic::to_coeffs(&k.layout, &out) else {
        return false;
    };
    let pre = cse::compile_plain(&[n0.clone(), qq.clone()]);
    let prog = cse::compile_plain(&coeffs);
    let call = StudyCall {
        pre: &pre,
        args: &[0, 1],
        outs: &["s0", "s1"],
        post: &prog,
        locals: &["s0", "s1"],
    };
    emit_normalized_by(
        k,
        &call,
        |a| format!("gx::__private::study::rsqrt_q({}, {})", a[0], a[1]),
        StudyFn::RsqrtQ,
        "Scaled to a unit versor, `(x ~x)^(-1/2) x` with `x ~x = a + X` a scalar and a 4-vector\nwhose square is a scalar, so that `x ~x = 1` (`−1` when `a` is negative).",
        body,
        kernels,
    );
    true
}

/// `NewtonStep`: `(3 − x ~x) x / 2`, one Newton step towards `x ~x = 1` without a square root.
/// For `x ~x = 1 + e` it leaves an error of order `e²`.
fn emit_newton_step(
    spec: &AlgebraSpec,
    k: &KindSpec,
    x: &SymMv,
    norm: &SymMv,
    traits: &mut String,
    kernels: &mut Vec<Kernel>,
) {
    let alg = &spec.algebra;
    let half = Rational::new(1, 2);
    let q: SymMv = symbolic::add(
        &scalar_mv(Poly::constant(Rational::new(3, 2))),
        &norm.iter().map(|(m, p)| (*m, p.scale(-half))).collect(),
    );
    // On the left: `r ~r = q n q = n q²` whether or not `n` commutes with `x` (an odd `x` in
    // 4D anticommutes with the pseudoscalar, and a 5D norm's 4-vector part commutes with
    // nothing in particular), while `x q` gives `r ~r = x q² ~x`.
    let out = symbolic::binop(alg, BinOp::Gp, &q, x);
    let Some(coeffs) = symbolic::to_coeffs(&k.layout, &out) else {
        return;
    };
    let prog = cse::compile_plain(&coeffs);
    kernels.extend(value_kernel(
        k,
        &format!("{}_renormalize_fast", snake(&k.name)),
        "One Newton step towards `x ~x = 1`, `(3 - x ~x) x / 2`, without a square root.",
        Ty::Kind(k.name.clone()),
        vec![Step::Lets {
            prog: prog.clone(),
            prefix: "t".into(),
            vars: arg_vars(&[k.layout.len()]),
        }],
    ));
    let (lets, outs) = prog.lets_and_outputs(&x_var, "t");
    let name = &k.name;
    let _ = write!(
        traits,
        "impl<T: gx::Coef, O: gx::Orientation> gx::__private::NewtonStep for {name}<(), T, O> {{\n    /// `(3 − x ~x) x / 2`: one Newton step towards `x ~x = 1`, without a square root.\n    #[inline(always)]\n    fn newton_step(self) -> Self {{\n        let x = self.c;\n{lets}        {name}::from_coeffs([{}])\n    }}\n\n    #[inline(always)]\n    fn note_renormalize() {{\n        T::note_renormalize();\n    }}\n}}\n\n",
        outs.join(", ")
    );
}

#[allow(clippy::too_many_lines)]
fn emit_log(
    spec: &AlgebraSpec,
    k: &KindSpec,
    x: &SymMv,
    traits: &mut String,
    kernels: &mut Vec<Kernel>,
) -> Option<String> {
    let alg = &spec.algebra;
    let nv = k.layout.len() as Var;
    // Parts: scalar, bivector P, and at most one grade-4 blade.
    k.layout.position(0)?;
    let grades: BTreeSet<u32> = k.layout.grades();
    if !grades.contains(&2) || grades.iter().any(|g| ![0, 2, 4].contains(g)) {
        return None;
    }
    let four: Vec<u32> = k
        .layout
        .blades
        .iter()
        .map(|(m, _)| *m)
        .filter(|m| m.count_ones() == 4)
        .collect();
    if four.len() > 1 {
        return None;
    }
    let p = grade_part(x, 2);
    let u = symbolic::binop(alg, BinOp::Gp, &p, &p);
    let study = study_structure(alg, &u)?;
    if let (Some(b), Some(&f)) = (study.blade, four.first())
        && b != f
    {
        return None;
    }
    let blade = study.blade.or(four.first().copied());
    let isq = match blade {
        Some(b) => blade_square(alg, b)?,
        None => -1,
    };
    let (h0, h1) = (nv, nv + 1);
    let mut out = scale_mv(&p, &Poly::var(h0));
    if let Some(b) = blade {
        out = symbolic::add(
            &out,
            &symbolic::binop(alg, BinOp::Gp, &blade_mv(b, Poly::var(h1)), &p),
        );
    }
    let out_kind = spec.kind_for_support(&symbolic::support(&out))?.clone();
    let coeffs = symbolic::to_coeffs(&out_kind.layout, &out).expect("fits");
    let c0 = coef(x, 0);
    let cb = blade.map_or_else(Poly::zero, |b| coef(x, b));
    let u0 = coef(&u, 0);
    let ub = blade.map_or_else(Poly::zero, |b| coef(&u, b));
    let pre = cse::compile_plain(&[c0, cb, u0, ub]);
    let prog = cse::compile_plain(&coeffs);
    let call = StudyCall {
        pre: &pre,
        args: &[0, 1, 2, 3],
        outs: &["h0", "h1"],
        post: &prog,
        locals: &["h0", "h1"],
    };
    let rotation = nonpositive(&coef(&u, 0)) && (isq == 0 || blade.is_none());
    let kernel_name = format!("unit_{}_log", snake(&k.name));
    let kernel = if rotation {
        out_kind.fits_wgsl().then(|| {
            (
                kernel_name,
                format!(
                    "The logarithm of a unit `{}`: the `{}` B with `exp(B) = x` (rotation half-angle in [0, pi]).",
                    k.name, out_kind.name
                ),
                Ty::Kind(out_kind.name.clone()),
                StudyFn::LogRotation,
            )
        })
    } else {
        Some((
            kernel_name,
            format!(
                "The logarithm of a unit `{}`: the `{}` B with `exp(B) = x`.",
                k.name, out_kind.name
            ),
            Ty::Kind(out_kind.name.clone()),
            StudyFn::Log(isq),
        ))
    };
    let (lets, outs) = study_method(
        k,
        &call,
        |r| {
            if rotation {
                format!(
                    "gx::__private::study::log_coeffs_rotation(({}, {}), ({}, {}))",
                    r[0], r[1], r[2], r[3]
                )
            } else {
                format!(
                    "gx::__private::study::log_coeffs({isq}, ({}, {}), ({}, {}))",
                    r[0], r[1], r[2], r[3]
                )
            }
        },
        kernel,
        kernels,
    );
    traits.push_str(&log_impl(&k.name, &out_kind.name, &lets, &outs));
    Some(out_kind.name)
}

/// The grade-4 part of `mv` if everything else is scalar, it has several blades, and its
/// square is a scalar: the structure of `B²` in 5D algebras.
fn general_four(alg: &Algebra, mv: &SymMv) -> Option<(SymMv, Poly)> {
    let q: SymMv = mv
        .iter()
        .filter(|(m, _)| **m != 0)
        .map(|(m, c)| (*m, c.clone()))
        .collect();
    if q.is_empty() || q.keys().any(|m| m.count_ones() != 4) || q.len() < 2 {
        return None;
    }
    // Above 5D a general 4-vector's square is not a scalar: refuted at a random point before
    // the expansion, which takes minutes for the 1820 blades of 16D (ADR-060).
    if !crate::modp::product_within(alg, &q, &q, |m| m == 0) {
        return None;
    }
    let qq = symbolic::binop(alg, BinOp::Gp, &q, &q);
    if symbolic::support(&qq).iter().any(|&m| m != 0) {
        return None;
    }
    Some((q, coef(&qq, 0)))
}

fn emit_exp_general(
    spec: &AlgebraSpec,
    k: &KindSpec,
    x: &SymMv,
    body: &mut String,
    kernels: &mut Vec<Kernel>,
) -> Option<String> {
    let alg = &spec.algebra;
    let nv = k.layout.len() as Var;
    let bsq = symbolic::binop(alg, BinOp::Gp, x, x);
    let (q, qpoly) = general_four(alg, &bsq)?;
    let (c0, c1, s0, s1) = (nv, nv + 1, nv + 2, nv + 3);
    let mut out = symbolic::add(&scalar_mv(Poly::var(c0)), &scale_mv(x, &Poly::var(s0)));
    out = symbolic::add(&out, &scale_mv(&q, &Poly::var(c1)));
    out = symbolic::add(
        &out,
        &symbolic::binop(alg, BinOp::Gp, &scale_mv(&q, &Poly::var(s1)), x),
    );
    let out_kind = spec.kind_for_support(&symbolic::support(&out))?.clone();
    let coeffs = symbolic::to_coeffs(&out_kind.layout, &out).expect("fits");
    let pre = cse::compile_plain(&[coef(&bsq, 0), qpoly]);
    let prog = cse::compile_plain(&coeffs);
    let call = StudyCall {
        pre: &pre,
        args: &[0, 1],
        outs: &["c0", "c1", "s0", "s1"],
        post: &prog,
        locals: &["c0", "c1", "s0", "s1"],
    };
    let (lets, outs) = study_method(
        k,
        &call,
        |a| format!("gx::__private::study::exp_coeffs_q({}, {})", a[0], a[1]),
        Some((
            format!("{}_exp", snake(&k.name)),
            format!(
                "The exponential, a unit `{}`: `exp(B) = C(B²) + S(B²) B` with `B² = λ + Q`, `Q²` a scalar.",
                out_kind.name
            ),
            Ty::Kind(out_kind.name.clone()),
            StudyFn::ExpQ,
        )),
        kernels,
    );
    body.push_str(&unit_exp_method(
        "The exponential, a unit versor: `exp(B) = C(B²) + S(B²) B`, with `B² = λ + Q` and `Q² = q` a scalar.",
        &out_kind.name,
        ext(&out_kind),
        &lets,
        &outs,
    ));
    Some(out_kind.name)
}

fn emit_log_general(
    spec: &AlgebraSpec,
    k: &KindSpec,
    x: &SymMv,
    traits: &mut String,
    kernels: &mut Vec<Kernel>,
) -> Option<String> {
    let alg = &spec.algebra;
    let nv = k.layout.len() as Var;
    k.layout.position(0)?;
    let grades: BTreeSet<u32> = k.layout.grades();
    if !grades.contains(&2) || !grades.contains(&4) || grades.iter().any(|g| ![0, 2, 4].contains(g))
    {
        return None;
    }
    let c4 = grade_part(x, 4);
    let p = grade_part(x, 2);
    if !crate::modp::product_within(alg, &c4, &c4, |m| m == 0) {
        return None;
    }
    let cc = symbolic::binop(alg, BinOp::Gp, &c4, &c4);
    if symbolic::support(&cc).iter().any(|&m| m != 0) {
        return None;
    }
    let (h0, h1) = (nv, nv + 1);
    let full = symbolic::add(
        &scale_mv(&p, &Poly::var(h0)),
        &symbolic::binop(alg, BinOp::Gp, &scale_mv(&c4, &Poly::var(h1)), &p),
    );
    // For R = exp(B), C4 is a function of B∧B, which commutes with B, so C4 P is a bivector:
    // its grade-4 part vanishes. Keep the bivector part.
    let out: SymMv = full
        .into_iter()
        .filter(|(m, _)| m.count_ones() == 2)
        .collect();
    let out_kind = spec.kind_for_support(&symbolic::support(&out))?.clone();
    let coeffs = symbolic::to_coeffs(&out_kind.layout, &out).expect("fits");
    let pre = cse::compile_plain(&[coef(x, 0), coef(&cc, 0)]);
    let prog = cse::compile_plain(&coeffs);
    let call = StudyCall {
        pre: &pre,
        args: &[0, 1],
        outs: &["h0", "h1"],
        post: &prog,
        locals: &["h0", "h1"],
    };
    let (lets, outs) = study_method(
        k,
        &call,
        |a| format!("gx::__private::study::log_coeffs_q({}, {})", a[0], a[1]),
        Some((
            format!("unit_{}_log", snake(&k.name)),
            format!(
                "The logarithm of a unit `{}`: the `{}` B with `exp(B) = x`.",
                k.name, out_kind.name
            ),
            Ty::Kind(out_kind.name.clone()),
            StudyFn::LogQ,
        )),
        kernels,
    );
    traits.push_str(&log_impl(&k.name, &out_kind.name, &lets, &outs));
    Some(out_kind.name)
}

/// The logarithm of a unit versor by inverse scaling and squaring, for even kinds without a
/// closed form (6D to 9D take `emit_log_6d` and `emit_log_8d` instead): the counterpart of
/// [`emit_exp_fallback`]. Emitted for a kind of even grades, with a scalar and
/// the whole grade 2, closed under the product, whose bivector part is a kind of its own.
#[allow(clippy::too_many_lines)]
fn emit_log_fallback(
    spec: &AlgebraSpec,
    k: &KindSpec,
    traits: &mut String,
    kernels: &mut Vec<Kernel>,
) -> Option<String> {
    let alg = &spec.algebra;
    let blades = k.layout.support();
    if !blades.contains(&0) || blades.iter().any(|m| m.count_ones() % 2 == 1) {
        return None;
    }
    let grade2: BTreeSet<u32> = alg.blades_of_grade(2).collect();
    if !grade2.is_subset(&blades) {
        return None;
    }
    let closed = blades.iter().all(|&a| {
        blades.iter().all(|&b| {
            alg.blade_product(a, b)
                .iter()
                .all(|(m, _)| blades.contains(m))
        })
    });
    if !closed {
        return None;
    }
    let bv = spec.kind_for_support(&grade2)?;
    if bv.layout.len() != grade2.len() {
        return None;
    }
    // From 6D to 9D the logarithm is in closed form, turning planes near a half turn
    // (log6d.md): three invariant planes in 6D and 7D, four in 8D and 9D.
    match alg.dim() {
        6 | 7 => {
            emit_log_6d(spec, k, bv, traits, kernels);
            return Some(bv.name.clone());
        }
        8 | 9 => {
            emit_log_8d(spec, k, bv, traits);
            return Some(bv.name.clone());
        }
        _ => {}
    }
    let (en, bn, eo) = (&k.name, &bv.name, ext(k));
    let (one_pos, one_sign) = k.layout.position(0)?;
    let one = if one_sign > 0 {
        "T::one()"
    } else {
        "-T::one()"
    };
    let project: Vec<String> = bv
        .layout
        .embed_in(&k.layout)
        .expect("grade 2 is in the kind")
        .into_iter()
        .map(|(pos, flip)| format!("{}l.c[{pos}] * f", if flip { "-" } else { "" }))
        .collect();
    let head = format!(
        "impl<T: gx::Real> gx::Log for {en}<(), T, gx::Extrinsic> {{\n    type Output = {bn}<(), T, gx::Extrinsic>;\n    /// The logarithm of a unit versor, by inverse scaling and squaring (no closed form is\n    /// generated for `{en}` in this algebra): square roots until `R` is within 1/16 of the\n    /// identity (1-norm), a series of `log(1 + z)` to degree 16, and the scaling undone. Each\n    /// square root is `(1 + R)` scaled so that every invariant part is at most 1, then made\n    /// unit by Newton steps `y (3 - ~y y) / 2` (a polar decomposition), until `~y y` is 1 to\n    /// within 64 ε on every lane. The principal logarithm: rotations below a half turn in each\n    /// invariant plane, and boosts and dilations of large rapidity (tested up to 5).\n    #[inline]\n    fn log(unit: gx::Unit<Self>) -> {bn}<(), T, gx::Extrinsic> {{"
    );
    let start = "unit.into_inner()";
    let _ = write!(
        traits,
        "{head}
        T::vectorize(#[inline(always)] move || {{
        let mut one = {en}::<(), T{eo}>::zero();
        one.c[{one_pos}] = {one};
        let (half, three) = (T::from_ratio(1, 2), one.gp(T::from_i64(3)));
        let dist = |x: {en}<(), T{eo}>| {{
            let mut d = T::zero();
            for (a, b) in x.c.iter().zip(one.c) {{
                d = d + (*a - b).abs();
            }}
            d
        }};
        let tol = T::epsilon() * T::from_i64(64);
        let mut x = {start};
        let mut s = 0u32;
        while s < 64 && !T::all_lt(dist(x), T::from_ratio(1, 16)) {{
            let mut y = one + x;
            // Scale so that every invariant part of y ~y is at most 1 (they are positive, and
            // there are at most four distinct ones, averaging to the scalar part).
            let n = {one_sign_mul}(y.reverse() * y).c[{one_pos}];
            y = y.gp((n * T::from_i64(4)).sqrt().recip());
            let mut k = 0;
            while k < 200 && !T::all_lt(dist(y.reverse() * y), tol) {{
                y = y * (three - y.reverse() * y).gp(half);
                k += 1;
            }}
            x = y;
            s += 1;
        }}
        // log(1 + z) = z (1 - z/2 + z²/3 - ...), by Horner, for |z| <= 1/16.
        let z = x - one;
        let mut q = one.gp(T::from_ratio(-1, 16));
        for k in (1..16).rev() {{
            let a = if k % 2 == 1 {{ T::from_ratio(1, k) }} else {{ T::from_ratio(-1, k) }};
            q = one.gp(a) + z * q;
        }}
        let l = z * q;
        let mut f = T::one();
        for _ in 0..s {{
            f = f + f;
        }}
        {bn}::from_coeffs([{}])
        }})
    }}
}}

",
        project.join(", "),
        one_sign_mul = if one_sign > 0 { "" } else { "-" },
    );
    Some(bn.clone())
}

/// The closed-form logarithm of a 6D even versor (docs/log6d.md): the invariants and the three
/// bivectors `G1 = ⟨R⟩₂`, `G2 = r0 ⟨R₄ R₂⟩₂`, `G3 = r0 ⟨R₆ R₄⟩₂` as one straight-line program,
/// the interpolant from `study::log_coeffs_6d`, and near a half turn the planes turned by
/// `study::log_turn_6d` first. Also the WGSL kernels `unit_{e}_log_closed` and
/// `unit_{e}_log_turning`.
#[allow(clippy::too_many_lines)]
fn emit_log_6d(
    spec: &AlgebraSpec,
    k: &KindSpec,
    bv: &KindSpec,
    traits: &mut String,
    kernels: &mut Vec<Kernel>,
) {
    let alg = &spec.algebra;
    let x = symbolic::variables(&k.layout, 0);
    let grade = |g: u32| grade_part(&x, g);
    let (r2, r4, r6) = (grade(2), grade(4), grade(6));
    let r0 = coef(&x, 0);
    let a2 = coef(&symbolic::binop(alg, BinOp::Gp, &r2, &r2), 0);
    let a4 = coef(&symbolic::binop(alg, BinOp::Gp, &r4, &r4), 0);
    let three = Poly::constant(Rational::int(3));
    let p3 = &r0 * &r0;
    let p2 = &(&three * &p3) - &a2;
    let p1 = &(&a4 + &(&three * &p3)) - &a2.scale(Rational::int(2));
    let two = |mv: &SymMv| grade_part(mv, 2);
    let g1 = symbolic::to_coeffs(&bv.layout, &r2).expect("the bivectors");
    let g2 = symbolic::to_coeffs(
        &bv.layout,
        &scale_mv(&two(&symbolic::binop(alg, BinOp::Gp, &r4, &r2)), &r0),
    )
    .expect("the bivectors");
    let g3 = symbolic::to_coeffs(
        &bv.layout,
        &scale_mv(&two(&symbolic::binop(alg, BinOp::Gp, &r6, &r4)), &r0),
    )
    .expect("the bivectors");
    let n = bv.layout.len();
    let mut outs = vec![r0, p1, p2, p3];
    outs.extend(g1);
    outs.extend(g2);
    outs.extend(g3);
    let prog = cse::compile_plain(&outs);
    // The WGSL kernel: this program, the weights (`study_log6`), and their combination, which
    // reads the `G`s as outputs of the first program. The module's `unit_{even}_log` calls it
    // above `⟨R⟩₀ = 1/16` (`emit_wgsl::fallback_log`).
    let base = k.layout.len() as Var;
    let w = |j: usize| Poly::var(base + j as Var);
    let g = |j: usize, i: usize| Poly::var(base + 3 + (j * n + i) as Var);
    let combined: Vec<Poly> = (0..n)
        .map(|i| &(&(&w(0) * &g(0, i)) + &(&w(1) * &g(1, i))) + &(&w(2) * &g(2, i)))
        .collect();
    let post = cse::compile_plain(&combined);
    let mut post_vars: BTreeMap<Var, Source> = (0..3)
        .map(|j| (base + j, Source::Local(format!("w{}", j + 1))))
        .collect();
    post_vars.extend((0..3 * n).map(|o| {
        (
            base + 3 + o as Var,
            Source::Output {
                step: 0,
                index: 4 + o,
            },
        )
    }));
    kernels.extend(value_kernel(
        k,
        &format!("unit_{}_log_closed", snake(&k.name)),
        &format!(
            "The logarithm of a unit `{}` in closed form (docs/log6d.md), for `<x>_0 > 1/16`: `unit_{}_log` calls it there.",
            k.name,
            snake(&k.name)
        ),
        Ty::Kind(bv.name.clone()),
        vec![
            Step::Lets {
                prog: prog.clone(),
                prefix: "p".into(),
                vars: arg_vars(&[k.layout.len()]),
            },
            Step::Study {
                func: StudyFn::Log6,
                args: vec![(0, 1), (0, 2), (0, 3), (0, 0)],
                outs: vec!["w1".into(), "w2".into(), "w3".into()],
            },
            Step::Lets {
                prog: post,
                prefix: "t".into(),
                vars: post_vars,
            },
        ],
    ));
    // The planes to turn near a half turn: `Z = α2 Q2 + α1 Q1 + α0 G1` from `study_log6_turn`,
    // with `Q1 = G3 − G2 + p3 G1`, `Q2 = G2 + p1 Q1 − 2 p3 G1`.
    let (p1v, p3v) = (
        Poly::var(base + 3 + (3 * n) as Var),
        Poly::var(base + 4 + (3 * n) as Var),
    );
    let two = Poly::constant(Rational::int(2));
    let zs: Vec<Poly> = (0..n)
        .map(|i| {
            let q1 = &(&g(2, i) - &g(1, i)) + &(&p3v * &g(0, i));
            let q2 = &(&g(1, i) + &(&p1v * &q1)) - &(&(&two * &p3v) * &g(0, i));
            &(&(&w(2) * &q2) + &(&w(1) * &q1)) + &(&w(0) * &g(0, i))
        })
        .collect();
    let turn = cse::compile_plain(&zs);
    let mut turn_vars: BTreeMap<Var, Source> = (0..3)
        .map(|j| (base + j, Source::Local(format!("a{j}"))))
        .collect();
    turn_vars.extend((0..3 * n).map(|o| {
        (
            base + 3 + o as Var,
            Source::Output {
                step: 0,
                index: 4 + o,
            },
        )
    }));
    turn_vars.insert(
        base + 3 + (3 * n) as Var,
        Source::Output { step: 0, index: 1 },
    );
    turn_vars.insert(
        base + 4 + (3 * n) as Var,
        Source::Output { step: 0, index: 3 },
    );
    kernels.extend(value_kernel(
        k,
        &format!("unit_{}_log_turning", snake(&k.name)),
        &format!(
            "The sum `Z` of the unit bivectors of the planes `unit_{}_log` turns by a quarter turn (docs/log6d.md); `-<Z Z>_0` is their number.",
            snake(&k.name)
        ),
        Ty::Kind(bv.name.clone()),
        vec![
            Step::Lets {
                prog: prog.clone(),
                prefix: "p".into(),
                vars: arg_vars(&[k.layout.len()]),
            },
            Step::Study {
                func: StudyFn::Log6Turn,
                args: vec![(0, 1), (0, 2), (0, 3), (0, 0)],
                outs: vec!["a0".into(), "a1".into(), "a2".into(), "n".into()],
            },
            Step::Lets {
                prog: turn,
                prefix: "t".into(),
                vars: turn_vars,
            },
        ],
    ));
    let (lets, o) = prog.lets_and_outputs(&x_var, "p");
    let list = |from: usize| o[from..from + n].join(", ");
    let (en, bn, eo, bo) = (&k.name, &bv.name, ext(k), ext(bv));
    // `Z` (a bivector) as an `{en}`, and the position of the scalar.
    let embed: Vec<String> = k
        .layout
        .positions_in(&bv.layout)
        .into_iter()
        .map(|p| match p {
            Some((i, false)) => format!("z[{i}]"),
            Some((i, true)) => format!("-z[{i}]"),
            None => "T::zero()".into(),
        })
        .collect();
    let (one_pos, one_sign) = k.layout.position(0).expect("a scalar");
    let e0 = if one_sign > 0 { "e0" } else { "-e0" };
    let _ = write!(
        traits,
        "impl<T: gx::Real> {en}<(), T{eo}> {{
    /// The invariants `[r0, p1, p2, p3]` and bivectors `[G1, G2, G3]` of the closed-form
    /// logarithm (docs/log6d.md), as one straight-line program.
    #[doc(hidden)]
    #[inline]
    #[allow(unused_variables)]
    pub fn log_invariants(self) -> ([T; 4], [[T; {n}]; 3]) {{
        let x = self.c;
{lets}        (
            [{}, {}, {}, {}],
            [[{}], [{}], [{}]],
        )
    }}

    /// The logarithm of a unit `{en}` in closed form (docs/log6d.md), right where `⟨R⟩₀ > 0`
    /// and accurate to `ε/⟨R⟩₀`.
    #[doc(hidden)]
    #[inline]
    pub fn log_closed(self) -> {bn}<(), T{bo}> {{
        let ([r0, p1, p2, p3], [g1, g2, g3]) = self.log_invariants();
        let [w1, w2, w3] = gx::__private::study::log_weights_6d(p1, p2, p3, r0);
        {bn}::from_coeffs(core::array::from_fn(|i| w1 * g1[i] + w2 * g2[i] + w3 * g3[i]))
    }}
}}

impl<T: gx::Real> gx::Log for {en}<(), T, gx::Extrinsic> {{
    type Output = {bn}<(), T, gx::Extrinsic>;
    /// The logarithm of a unit versor, in closed form through the invariant decomposition
    /// (docs/log6d.md): `u_j = cosh²(μ_j)` of the three commuting planes are the roots of a
    /// cubic in the scalar parts of `R`'s grade parts squared, and `log R` is
    /// `r0⁻¹ (α2 Q2 + α1 Q1 + α0 ⟨R⟩₂)` for bivectors `Q` from `R`'s grade parts and the
    /// quadratic `α` interpolating `φ(u) = √u asinh(√(u−1))/√(u−1)` at the roots
    /// (`study::log_coeffs_6d`, folded into three weights by `log_weights_6d`). Below
    /// `⟨R⟩₀ = 1/16` (near or past a half turn in some plane), the lanes there first turn the
    /// planes near a half turn by a quarter turn (`study::log_turn_6d`): `log R =
    /// log(R E) + (π/2) Z`, with `Z` the sum of their unit bivectors and `E = ∏(−b̂)`. The
    /// principal logarithm: rotations below a half turn in each invariant plane where
    /// `⟨R⟩₀ > 0`, boosts and dilations of any size.
    #[inline]
    fn log(unit: gx::Unit<Self>) -> {bn}<(), T, gx::Extrinsic> {{
        T::vectorize(#[inline(always)] move || {{
        let x = unit.into_inner();
        let ([r0, p1, p2, p3], [g1, g2, g3]) = x.log_invariants();
        let [w1, w2, w3] = gx::__private::study::log_weights_6d(p1, p2, p3, r0);
        let closed: [T; {n}] = core::array::from_fn(|i| w1 * g1[i] + w2 * g2[i] + w3 * g3[i]);
        let limit = T::from_ratio(1, 16);
        if T::all_lt(limit, r0) {{
            return {bn}::from_coeffs(closed);
        }}
        let [a0, a1, a2, n] = gx::__private::study::log_turn_6d(p1, p2, p3, r0);
        let z: [T; {n}] = core::array::from_fn(|i| {{
            let q1 = g3[i] - g2[i] + p3 * g1[i];
            let q2 = g2[i] + p1 * q1 - (p3 + p3) * g1[i];
            a2 * q2 + a1 * q1 + a0 * g1[i]
        }});
        let [e0, e1, e2, e3] = gx::__private::study::turn_polynomial(n);
        let ze = {en}::<(), T{eo}>::from_coeffs([{}]);
        let z2 = ze * ze;
        let mut e = ze.gp(e1) + z2.gp(e2) + (z2 * ze).gp(e3);
        e.c[{one_pos}] = e.c[{one_pos}] + {e0};
        let turned = (x * e).log_closed();
        let quarter = T::from_f64(core::f64::consts::FRAC_PI_2);
        {bn}::from_coeffs(core::array::from_fn(|i| {{
            T::select_lt(limit, r0, closed[i], turned.c[i] + quarter * z[i])
        }}))
        }})
    }}
}}

",
        o[0],
        o[1],
        o[2],
        o[3],
        list(4),
        list(4 + n),
        list(4 + 2 * n),
        embed.join(", "),
    );
}

/// The closed-form logarithm of an 8D or 9D even versor (four invariant planes;
/// docs/log6d.md §9): `log R = Σ wₘ Gₘ` with `G1 = ⟨R⟩₂` and `Gₘ = r0 ⟨R₂ₘ R₂ₘ₋₂⟩₂`, the
/// weights from `study::log_weights_8d`, and planes near a half turn turned first
/// (`log_turn_8d`). Rust only: the even kind has more coefficients than the WGSL modules take.
#[allow(clippy::too_many_lines)]
fn emit_log_8d(spec: &AlgebraSpec, k: &KindSpec, bv: &KindSpec, traits: &mut String) {
    let alg = &spec.algebra;
    let x = symbolic::variables(&k.layout, 0);
    let grade = |g: u32| grade_part(&x, g);
    let parts = [grade(2), grade(4), grade(6), grade(8)];
    let r0 = coef(&x, 0);
    let square = |mv: &SymMv| coef(&symbolic::binop(alg, BinOp::Gp, mv, mv), 0);
    let (a1, a2, a3) = (square(&parts[0]), square(&parts[1]), square(&parts[2]));
    let int = |i: i128| Poly::constant(Rational::int(i));
    // p₄₋ⱼ = Σₘ₌₀..ⱼ (−1)ᵐ C(4−m, j−m) Aₘ with Aₘ = ⟨R₂ₘ²⟩₀ and A₀ = r0².
    let p4 = &r0 * &r0;
    let p3 = &(&int(4) * &p4) - &a1;
    let p2 = &(&(&int(6) * &p4) - &(&int(3) * &a1)) + &a2;
    let p1 = &(&(&(&int(4) * &p4) - &(&int(3) * &a1)) + &(&int(2) * &a2)) - &a3;
    let bivectors = |mv: &SymMv| -> Vec<Poly> {
        let two = grade_part(mv, 2);
        symbolic::to_coeffs(&bv.layout, &two).expect("the bivectors")
    };
    let mut outs = vec![r0.clone(), p1, p2, p3, p4];
    outs.extend(bivectors(&parts[0]));
    for (lower, part) in parts.iter().zip(&parts[1..]) {
        let prod = symbolic::binop(alg, BinOp::Gp, part, lower);
        outs.extend(bivectors(&scale_mv(&prod, &r0)));
    }
    let prog = cse::compile_plain(&outs);
    let (lets, o) = prog.lets_and_outputs(&x_var, "p");
    let nb = bv.layout.len();
    let list = |j: usize| o[5 + j * nb..5 + (j + 1) * nb].join(", ");
    let (en, bn, eo, bo) = (&k.name, &bv.name, ext(k), ext(bv));
    let sum = |w: &str| {
        (0..4)
            .map(|j| format!("{w}[{j}] * g[{j}][i]"))
            .collect::<Vec<_>>()
            .join(" + ")
    };
    let (closed_sum, z_sum) = (sum("w"), sum("wz"));
    let _ = write!(
        traits,
        "impl<T: gx::Real> {en}<(), T{eo}> {{
    /// The invariants `[r0, p1, p2, p3, p4]` and bivectors `[G1, G2, G3, G4]` of the
    /// closed-form logarithm (docs/log6d.md §9), as one straight-line program.
    #[doc(hidden)]
    #[inline]
    #[allow(unused_variables)]
    pub fn log_invariants(self) -> ([T; 5], [[T; {nb}]; 4]) {{
        let x = self.c;
{lets}        (
            [{}, {}, {}, {}, {}],
            [[{}], [{}], [{}], [{}]],
        )
    }}

    /// The logarithm of a unit `{en}` in closed form (docs/log6d.md §9), right where
    /// `⟨R⟩₀ > 0` and accurate to `ε/⟨R⟩₀`.
    #[doc(hidden)]
    #[inline]
    pub fn log_closed(self) -> {bn}<(), T{bo}> {{
        let ([r0, p1, p2, p3, p4], g) = self.log_invariants();
        let w = gx::__private::study::log_weights_8d([p1, p2, p3, p4], r0);
        {bn}::from_coeffs(core::array::from_fn(|i| {closed_sum}))
    }}
}}

impl<T: gx::Real> gx::Log for {en}<(), T, gx::Extrinsic> {{
    type Output = {bn}<(), T, gx::Extrinsic>;
    /// The logarithm of a unit versor, in closed form through the invariant decomposition
    /// (docs/log6d.md §9): `u_j = cosh²(μ_j)` of the four commuting planes are the roots of a
    /// quartic in the scalar parts of `R`'s grade parts squared, and `log R` is
    /// `r0⁻¹ Σ αᵢ Qᵢ` for bivectors `Q` from `R`'s grade parts and the cubic `α` interpolating
    /// `φ(u) = √u asinh(√(u−1))/√(u−1)` at the roots (`study::log_coeffs_8d`, folded into
    /// four weights by `log_weights_8d`). Below `⟨R⟩₀ = 1/16` (near or past a half turn in some
    /// plane), the lanes there first turn the planes near a half turn by a quarter turn
    /// (`study::log_turn_8d`): `log R = log(R E) + (π/2) Z`, with `Z` the sum of their unit
    /// bivectors and `E = ∏(−b̂)`. The principal logarithm: rotations below a half turn in each
    /// invariant plane where `⟨R⟩₀ > 0`, boosts and dilations of any size.
    #[inline]
    fn log(unit: gx::Unit<Self>) -> {bn}<(), T, gx::Extrinsic> {{
        T::vectorize(#[inline(always)] move || {{
        let x = unit.into_inner();
        let ([r0, p1, p2, p3, p4], g) = x.log_invariants();
        let p = [p1, p2, p3, p4];
        let w = gx::__private::study::log_weights_8d(p, r0);
        let closed: [T; {nb}] = core::array::from_fn(|i| {closed_sum});
        let limit = T::from_ratio(1, 16);
        if T::all_lt(limit, r0) {{
            return {bn}::from_coeffs(closed);
        }}
        let [a0, a1, a2, a3, n] = gx::__private::study::log_turn_8d(p, r0);
        let wz = gx::__private::study::q_weights_8d([a0, a1, a2, a3], p, T::one());
        let z: [T; {nb}] = core::array::from_fn(|i| {z_sum});
        let zb = {bn}::<(), T{bo}>::from_coeffs(z);
        // R E = Σ eₖ R Zᵏ, E = ∏(−b̂) as a polynomial in Z: products by the bivector only.
        let e = gx::__private::study::turn_polynomial_8d(n);
        let mut power = x;
        let mut turned = x.gp(e[0]);
        for ek in &e[1..] {{
            power = power * zb;
            turned = turned + power.gp(*ek);
        }}
        let turned = turned.log_closed();
        let quarter = T::from_f64(core::f64::consts::FRAC_PI_2);
        {bn}::from_coeffs(core::array::from_fn(|i| {{
            T::select_lt(limit, r0, closed[i], turned.c[i] + quarter * z[i])
        }}))
        }})
    }}
}}

",
        o[0],
        o[1],
        o[2],
        o[3],
        o[4],
        list(0),
        list(1),
        list(2),
        list(3),
    );
}

/// The exponential of a bivector in closed form from 6D to 9D (three or four invariant planes;
/// docs/log6d.md §12), for the full grade-2 kind of an algebra with a full even kind. The
/// invariants are one straight-line program from the product tables: the wedge powers
/// `Wₘ = B^∧m/m!`, `eₘ = ⟨Wₘ²⟩₀` and `Hₘ = ⟨Wₘ Wₘ₋₁⟩₂`. Then `exp B = C (1 + T + W₂(T) + …)`
/// with `T = Σ wₘ Hₘ` (`gax_core::study::exp_weights_6d`), turning rotations beyond a quarter turn
/// back by one and halving beyond three quarters. For three planes, also the WGSL kernels
/// `{k}_exp_reach`, `{k}_exp_from` and `{k}_exp_turning`, which the module's `{k}_exp` composes
/// (`emit_wgsl::closed_exp`).
#[allow(clippy::too_many_lines)]
fn emit_exp_closed(
    spec: &AlgebraSpec,
    k: &KindSpec,
    body: &mut String,
    kernels: &mut Vec<Kernel>,
) -> Option<String> {
    use crate::slp::{Operand, Program};
    use crate::table::{Layout, blade_binop};
    let alg = &spec.algebra;
    let n = alg.dim();
    if !(6..=9).contains(&n) {
        return None;
    }
    let planes = n / 2;
    let grade = |g: u32| -> Layout {
        Layout {
            blades: alg.blades_of_grade(g).map(|m| (m, 1)).collect(),
        }
    };
    let even_blades: BTreeSet<u32> = (0..alg.blade_count() as u32)
        .filter(|m| m.count_ones() % 2 == 0)
        .collect();
    let e = spec.kind_for_support(&even_blades)?.clone();
    if e.layout.len() != even_blades.len() {
        return None;
    }
    let nb = k.layout.len();
    if nb != grade(2).blades.len() {
        return None;
    }
    let mut b = cse::Builder::default();
    let int = |c: i64, d: i64| Rational::new(i128::from(c), i128::from(d));
    // W₁ = B on the grade-2 blades in mask order.
    let l2 = grade(2);
    let w1: Vec<Operand> = l2
        .blades
        .iter()
        .map(|&(m, _)| {
            let (pos, sign) = k.layout.position(m).expect("a bivector blade");
            b.mul(Operand::Const(int(sign, 1)), Operand::Var(pos as Var))
        })
        .collect();
    // A product of two graded values, kept on the blades of grade `out` (in mask order).
    let product = |b: &mut cse::Builder,
                   op: BinOp,
                   (la, xa): (&Layout, &[Operand]),
                   (lb, xb): (&Layout, &[Operand]),
                   out: &Layout,
                   scale: Rational|
     -> Vec<Operand> {
        let mut sums: Vec<Vec<(Rational, Operand)>> = vec![Vec::new(); out.blades.len()];
        for (i, &(ma, _)) in la.blades.iter().enumerate() {
            for (j, &(mb, _)) in lb.blades.iter().enumerate() {
                for (m, c) in blade_binop(alg, op, ma, mb) {
                    if c == 0 {
                        continue;
                    }
                    if let Some((o, _)) = out.position(m) {
                        let t = b.mul(xa[i], xb[j]);
                        sums[o].push((scale * int(c, 1), t));
                    }
                }
            }
        }
        sums.iter().map(|s| cse::emit_sum(b, s)).collect()
    };
    let mut layouts = vec![grade(0), l2.clone()];
    let mut w = vec![vec![Operand::Const(Rational::ONE)], w1.clone()];
    for m in 2..=planes {
        let lm = grade(2 * m as u32);
        let wm = product(
            &mut b,
            BinOp::Wedge,
            (&layouts[m - 1], &w[m - 1]),
            (&l2, &w1),
            &lm,
            int(1, m as i64),
        );
        layouts.push(lm);
        w.push(wm);
    }
    let l0 = grade(0);
    let mut outs: Vec<Operand> = (1..=planes)
        .map(|m| {
            let sq = product(
                &mut b,
                BinOp::Gp,
                (&layouts[m], &w[m]),
                (&layouts[m], &w[m]),
                &l0,
                Rational::ONE,
            );
            sq[0]
        })
        .collect();
    for m in 1..=planes {
        let h = if m == 1 {
            w1.clone()
        } else {
            product(
                &mut b,
                BinOp::Gp,
                (&layouts[m], &w[m]),
                (&layouts[m - 1], &w[m - 1]),
                &l2,
                Rational::ONE,
            )
        };
        // In the bivector kind's layout.
        for &(mb, sb) in &k.layout.blades {
            let (pos, _) = l2.position(mb).expect("a grade-2 blade");
            outs.push(b.mul(Operand::Const(int(sb, 1)), h[pos]));
        }
    }
    outs.extend(w[2..=planes].iter().flatten().copied());
    let mut prog = b.prog;
    prog.outputs = outs;
    if planes == 3 {
        // The WGSL kernels: the invariants `e` and `H` (step 0), a Study helper, and a program
        // reading the helper's results as locals and the `H`s as outputs of step 0: its
        // variables are the helper's results (`0..4`), then the `H`s.
        let ks = snake(&k.name);
        let mut pre = prog.clone();
        pre.outputs.truncate(planes + planes * nb);
        pre.compact();
        let first = Step::Lets {
            prog: pre,
            prefix: "p".into(),
            vars: arg_vars(&[nb]),
        };
        let study = |func: StudyFn, outs: [&str; 4]| Step::Study {
            func,
            args: (0..planes).map(|m| (0, m)).collect(),
            outs: outs
                .iter()
                .filter(|o| !o.is_empty())
                .map(|o| (*o).to_string())
                .collect(),
        };
        let vars = |names: [&str; 4]| -> BTreeMap<Var, Source> {
            let mut v: BTreeMap<Var, Source> = names
                .iter()
                .enumerate()
                .filter(|(_, n)| !n.is_empty())
                .map(|(i, n)| (i as Var, Source::Local((*n).to_string())))
                .collect();
            v.extend((0..planes * nb).map(|o| {
                (
                    (4 + o) as Var,
                    Source::Output {
                        step: 0,
                        index: planes + o,
                    },
                )
            }));
            v
        };
        // `Σ wₘ Hₘ` in the bivector kind's layout, the weights in variables `0..3`.
        let weighted = |b: &mut cse::Builder| -> Vec<Operand> {
            (0..nb)
                .map(|i| {
                    let terms: Vec<(Rational, Operand)> = (0..planes)
                        .map(|m| {
                            let h = Operand::Var((4 + m * nb + i) as Var);
                            (Rational::ONE, b.mul(Operand::Var(m as Var), h))
                        })
                        .collect();
                    cse::emit_sum(b, &terms)
                })
                .collect()
        };
        // `C (1 + T + W₂(T) + W₃(T))` in the even kind, `T = Σ wₘ Hₘ`.
        let mut bf = cse::Builder::default();
        let t = weighted(&mut bf);
        let t1: Vec<Operand> = l2
            .blades
            .iter()
            .map(|&(m, _)| {
                let (pos, sign) = k.layout.position(m).expect("a bivector blade");
                bf.mul(Operand::Const(int(sign, 1)), t[pos])
            })
            .collect();
        let mut tw = vec![vec![Operand::Const(Rational::ONE)], t1.clone()];
        for m in 2..=planes {
            let wm = product(
                &mut bf,
                BinOp::Wedge,
                (&layouts[m - 1], &tw[m - 1]),
                (&l2, &t1),
                &layouts[m],
                int(1, m as i64),
            );
            tw.push(wm);
        }
        let c = Operand::Var(3);
        let assembled: Vec<Operand> = e
            .layout
            .blades
            .iter()
            .map(|&(m, sign)| {
                let g = m.count_ones() as usize / 2;
                let (pos, _) = layouts[g].position(m).expect("a blade of that grade");
                let v = bf.mul(c, tw[g][pos]);
                bf.mul(Operand::Const(int(sign, 1)), v)
            })
            .collect();
        let mut from = bf.prog;
        from.outputs = assembled;
        let mut bz = cse::Builder::default();
        let z = weighted(&mut bz);
        let mut turning = bz.prog;
        turning.outputs = z;
        let pick = Program {
            outputs: vec![Operand::Var(0), Operand::Var(1)],
            ..Program::default()
        };
        let lets = |prog: Program, names: [&str; 4]| Step::Lets {
            prog,
            prefix: "t".into(),
            vars: vars(names),
        };
        kernels.extend(value_kernel(
            k,
            &format!("{ks}_exp_reach"),
            &format!(
                "`[reach, turn]` of the closed-form exponential (docs/log6d.md §12): above 1, `reach` asks `{ks}_exp` to halve `x`, and `turn` to turn rotations beyond a quarter turn back first."
            ),
            Ty::Vec(2),
            vec![
                first.clone(),
                study(StudyFn::Exp6Reach, ["reach", "turn", "", ""]),
                lets(pick, ["reach", "turn", "", ""]),
            ],
        ));
        kernels.extend(value_kernel(
            k,
            &format!("{ks}_exp_from"),
            &format!(
                "The exponential in closed form (docs/log6d.md §12), for rotations within about a quarter turn and rapidities up to 8: `{ks}_exp` calls it."
            ),
            Ty::Kind(e.name.clone()),
            vec![
                first.clone(),
                study(StudyFn::Exp6, ["w1", "w2", "w3", "c"]),
                lets(from, ["w1", "w2", "w3", "c"]),
            ],
        ));
        kernels.extend(value_kernel(
            k,
            &format!("{ks}_exp_turning"),
            &format!(
                "The sum `Z` of the unit bivectors of the rotations beyond a quarter turn, which `{ks}_exp` turns back by one (docs/log6d.md §12); `-<Z Z>_0` is their number."
            ),
            Ty::Kind(k.name.clone()),
            vec![
                first,
                study(StudyFn::Exp6Turn, ["z1", "z2", "z3", "n"]),
                lets(turning, ["z1", "z2", "z3", ""]),
            ],
        ));
    }
    let (lets, o) = prog.lets_and_outputs(&x_var, "p");
    let mut at = 0;
    let mut take = |len: usize| {
        let v = o[at..at + len].join(", ");
        at += len;
        v
    };
    let e_list = take(planes);
    let h_list: Vec<String> = (0..planes).map(|_| format!("[{}]", take(nb))).collect();
    let w_lens: Vec<usize> = (2..=planes).map(|m| layouts[m].blades.len()).collect();
    let w_lists: Vec<String> = w_lens
        .iter()
        .map(|&len| format!("[{}]", take(len)))
        .collect();
    let w_types: Vec<String> = w_lens.iter().map(|len| format!("[T; {len}]")).collect();
    let w_names: Vec<String> = (2..=planes).map(|m| format!("w{m}")).collect();
    // Even from the grade parts: 1, T, W₂(T), …, scaled by C.
    let assemble: Vec<String> = e
        .layout
        .blades
        .iter()
        .map(|&(m, sign)| {
            let g = m.count_ones() as usize / 2;
            let neg = if sign < 0 { "-" } else { "" };
            match g {
                0 => format!("{neg}c"),
                1 => {
                    let (pos, sb) = k.layout.position(m).expect("a bivector blade");
                    let neg = if sign * sb < 0 { "-" } else { "" };
                    format!("{neg}c * t.c[{pos}]")
                }
                _ => {
                    let (pos, _) = layouts[g].position(m).expect("a blade of that grade");
                    format!("{neg}c * w{g}[{pos}]")
                }
            }
        })
        .collect();
    let (en, bn, eo, bo) = (&e.name, &k.name, ext(&e), ext(k));
    let suffix = if planes == 3 { "6d" } else { "8d" };
    let tp = if planes == 3 {
        "gx::__private::study::turn_polynomial(n)"
    } else {
        "gx::__private::study::turn_polynomial_8d(n)"
    };
    let sum_h = |w: &str| {
        (0..planes)
            .map(|m| format!("{w}[{m}] * h[{m}][i]"))
            .collect::<Vec<_>>()
            .join(" + ")
    };
    let (t_sum, z_sum) = (sum_h("wt"), sum_h("wz"));
    let zw = (0..planes)
        .map(|m| format!("tz[{m}]"))
        .collect::<Vec<_>>()
        .join(", ");
    let _ = write!(
        body,
        "    /// The invariants of the closed-form exponential (docs/log6d.md §12): `[e1, …]` with
    /// `eₘ = ⟨Wₘ²⟩₀`, the bivectors `Hₘ = ⟨Wₘ Wₘ₋₁⟩₂`, and the wedge powers `Wₘ = B^∧m/m!`
    /// (`m ≥ 2`, the blades of grade `2m` in mask order), as one straight-line program.
    #[doc(hidden)]
    #[inline]
    #[allow(unused_variables, clippy::type_complexity)]
    pub fn exp_invariants(self) -> ([T; {planes}], [[T; {nb}]; {planes}], {}) {{
        let x = self.c;
{lets}        ([{e_list}], [{}], {})
    }}

    /// `exp` in closed form from this bivector's invariants (`exp_invariants`), for rotations
    /// within about a quarter turn: `C (1 + T + W₂(T) + …)` with `T = Σ tanh(μⱼ) b̂ⱼ`.
    #[doc(hidden)]
    #[inline]
    pub fn exp_from(e: [T; {planes}], h: [[T; {nb}]; {planes}]) -> {en}<(), T{eo}> {{
        // T and C = ∏ cosh μⱼ (from the trace of ln cosh √λ: no cancellation for boosts).
        let wt = gx::__private::study::exp_weights_{suffix}(e);
        let c = wt[{planes}];
        let t = {bn}::<(), T{bo}>::from_coeffs(core::array::from_fn(|i| {t_sum}));
        let (_, _, {}) = t.exp_invariants();
        {en}::from_coeffs([{}])
    }}

    /// The exponential, a unit versor, in closed form (docs/log6d.md §12): the invariants
    /// `λⱼ = μⱼ²` of the {planes} commuting planes are the roots of a polynomial whose
    /// coefficients are `⟨Wₘ²⟩₀`, `Wₘ = B^∧m/m!`, and `exp B = C (1 + T + T∧T/2 + …)` with
    /// `T = Σ tanh(μⱼ) b̂ⱼ`, an interpolant of `tanh(√λ)/√λ` at the roots applied to
    /// bivectors from `B`'s wedge powers (`gax_core::study::exp_weights_{suffix}`), and
    /// `C = ∏ cosh μⱼ` from the trace of `ln cosh √λ`. Rotations beyond a quarter turn are
    /// turned back by one first (`exp_turn_{suffix}`: `exp B = exp B' · ∏ êⱼ`, a polynomial in
    /// their sum), and beyond three quarters `B` is halved and the result squared.
    #[inline]
    pub fn exp(self) -> gx::Unit<{en}<(), T{eo}>> {{
        T::vectorize(#[inline(always)] move || {{
        let half = T::from_ratio(1, 2);
        let (e, h, ..) = self.exp_invariants();
        let [reach, turn] = gx::__private::study::exp_reach_{suffix}(e);
        let (mut scale, mut s) = (T::one(), 0u32);
        while s < 64 && !T::all_lt(reach * scale, T::one()) {{
            scale = scale * half;
            s += 1;
        }}
        let (b, e, h) = if s == 0 {{
            (self, e, h)
        }} else {{
            let b = self.gp(scale);
            let (e, h, ..) = b.exp_invariants();
            (b, e, h)
        }};
        let mut r = if T::all_lt(turn * scale, T::one()) {{
            Self::exp_from(e, h)
        }} else {{
            let tz = gx::__private::study::exp_turn_{suffix}(e);
            let n = tz[{planes}];
            let wz = [{zw}];
            let z = {bn}::<(), T{bo}>::from_coeffs(core::array::from_fn(|i| {z_sum}));
            let quarter = T::from_f64(core::f64::consts::FRAC_PI_2);
            let (e, h, ..) = (b - z.gp(quarter)).exp_invariants();
            let r = Self::exp_from(e, h);
            // ∏ êⱼ = (−1)ⁿ ∏(−êⱼ), a polynomial in Z, applied by products with Z.
            let one = T::one();
            let odd = T::select_lt(n, half, one, T::select_lt(n, T::from_f64(1.5), -one, T::select_lt(n, T::from_f64(2.5), one, T::select_lt(n, T::from_f64(3.5), -one, one))));
            let coeffs = {tp};
            let mut power = r;
            let mut out = r.gp(coeffs[0] * odd);
            for ck in &coeffs[1..] {{
                power = power * z;
                out = out + power.gp(*ck * odd);
            }}
            out
        }};
        for _ in 0..s {{
            r = r * r;
        }}
        gx::Unit::new_unchecked(r)
        }})
    }}

",
        w_types.join(", "),
        h_list.join(", "),
        w_lists.join(", "),
        w_names.join(", "),
        assemble.join(", "),
    );
    Some(en.clone())
}

/// `x.c[pos] = ±self.c[i] * {scale};` per coefficient `i` of a value embedded in `x` (at
/// `pos`, flipped where the orientations differ); with no `* {scale}` for an empty `scale`.
fn embed_lines(embedding: &[(usize, bool)], scale: &str) -> String {
    let scale = if scale.is_empty() {
        String::new()
    } else {
        format!(" * {scale}")
    };
    embedding
        .iter()
        .enumerate()
        .fold(String::new(), |mut s, (i, &(pos, flip))| {
            let sign = if flip { "-" } else { "" };
            let _ = writeln!(s, "        x.c[{pos}] = {sign}self.c[{i}]{scale};");
            s
        })
}

/// The support closure of `{1}` and the kind's blades under the geometric product, where a
/// declared kind holds it: `None` as soon as none does (the closure only grows, and the
/// bivectors' is the whole even subalgebra, `2ⁿ⁻¹` blades, which a grade-limited algebra of
/// ten dimensions or more neither declares nor can afford to enumerate; ADR-060). Each round
/// multiplies only the blades found in the last one into the rest.
fn product_closure(spec: &AlgebraSpec, k: &KindSpec) -> Option<BTreeSet<u32>> {
    let alg = &spec.algebra;
    let mut closure = k.layout.support();
    closure.insert(0);
    let mut frontier: Vec<u32> = closure.iter().copied().collect();
    while !frontier.is_empty() {
        spec.kind_for_support(&closure)?;
        let mut found = BTreeSet::new();
        for &a in &closure {
            for &b in &frontier {
                for (x, y) in [(a, b), (b, a)] {
                    for &(m, _) in &alg.blade_product(x, y) {
                        if !closure.contains(&m) {
                            found.insert(m);
                        }
                    }
                }
            }
        }
        frontier = found.into_iter().collect();
        closure.extend(&frontier);
    }
    Some(closure)
}

/// The exponential by scaling and squaring, for bivector kinds without a closed form: in the
/// smallest kind closed under the product, `B` halved until `‖B / 2^s‖₁ ≤ 1/16`, a Taylor series
/// of degree 10, Newton steps, and `s` squarings. Works in any algebra (6D to 9D bivectors take
/// the closed form instead, `emit_exp_closed`).
fn emit_exp_fallback(spec: &AlgebraSpec, k: &KindSpec, body: &mut String) -> Option<String> {
    let closure = product_closure(spec, k)?;
    let e = spec.kind_for_support(&closure)?.clone();
    let (en, name, eo) = (&e.name, &k.name, ext(&e));
    let embed = embed_lines(&k.layout.embed_in(&e.layout)?, "h");
    let (one_pos, one_sign) = e.layout.position(0)?;
    let one = if one_sign > 0 {
        "T::one()"
    } else {
        "-T::one()"
    };
    let _ = write!(
        body,
        "    /// The exponential, a unit versor, by scaling and squaring in `{en}`: `B` is halved `s` times\n    /// until `‖B / 2^s‖₁ ≤ 1/16` (the sum of absolute coefficients), a Taylor series of degree 10\n    /// gives `exp(B / 2^s)` to below `10⁻²⁰` relative, a Newton step renormalizes it while it is\n    /// near 1, `s` squarings undo the scaling, and a second Newton step renormalizes the result\n    /// where it is small (a large boost is left as squared: there `~r r − 1` cancels). (No closed form is generated for\n    /// `{name}` in this algebra.)\n    #[inline]\n    pub fn exp(self) -> gx::Unit<{en}<(), T{eo}>> {{\n        T::vectorize(#[inline(always)] move || {{\n        let mut norm = T::zero();\n        for c in self.c {{\n            norm = norm + c.abs();\n        }}\n        let (limit, half) = (T::from_ratio(1, 16), T::from_ratio(1, 2));\n        let (mut h, mut s) = (T::one(), 0u32);\n        while s < 64 && !T::all_lt(norm * h, limit) {{\n            h = h * half;\n            s += 1;\n        }}\n        let mut x = {en}::<(), T{eo}>::zero();\n{embed}        let mut one = {en}::<(), T{eo}>::zero();\n        one.c[{one_pos}] = {one};\n        // Horner: 1 + x (1 + x/2 (1 + x/3 (... (1 + x/10))))\n        let mut r = one;\n        for k in (1..=10).rev() {{\n            r = one + (x * r).gp(T::from_ratio(1, k));\n        }}\n        // A Newton step r (3 - ~r r) / 2 while r is near 1, where ~r r - 1 has no cancellation.\n        let three = one.gp(T::from_i64(3));\n        let m = r.reverse() * r;\n        r = r * (three - m).gp(half);\n        for _ in 0..s {{\n            r = r * r;\n        }}\n        // Another after squaring, lane by lane, only where r is small (‖r‖₁ < 4, compact\n        // motions): for a large boost ~r r - 1 cancels at the scale of ‖r‖², and the step\n        // would add error rather than remove it.\n        let mut size = T::zero();\n        for c in r.c {{\n            size = size + c.abs();\n        }}\n        let m = r.reverse() * r;\n        let fixed = r * (three - m).gp(half);\n        for (c, f) in r.c.iter_mut().zip(fixed.c) {{\n            *c = T::select_lt(size, T::from_i64(4), f, *c);\n        }}\n        gx::Unit::new_unchecked(r)\n        }})\n    }}\n\n"
    );
    Some(en.clone())
}
