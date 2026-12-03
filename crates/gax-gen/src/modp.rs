//! Exact arithmetic at random points modulo `p = 2⁶¹ − 1` ([`gax_core::fp::Fp`]).
//!
//! A polynomial identity checked at a uniform point of `ℤ/p` fails to show a nonzero polynomial
//! of degree `d` with probability at most `d/p` (Schwartz–Zippel), and a nonzero value there
//! *proves* the polynomial nonzero. The generator uses both directions: to refute a structure
//! cheaply before expanding it symbolically ([`product_within`]: a general 4-vector's square is
//! not a scalar, found in milliseconds where the expansion takes minutes in 16D), and to prove
//! identities whose symbolic form is out of reach (the matrix representation, ADR-061).

use crate::algebra::Algebra;
use crate::poly::{Poly, Rational, Var};
use crate::symbolic::SymMv;
use gax_core::Coef;
use gax_core::fp::{Fp, P};
use std::collections::{BTreeMap, HashMap};

/// A multivector with coefficients in `ℤ/p`, keyed by blade mask.
pub type FpMv = BTreeMap<u32, Fp>;

/// A deterministic source of uniform elements of `ℤ/p` (splitmix64): the generator's output
/// must not depend on the run.
pub struct Sampler(pub u64);

impl Sampler {
    /// A uniform element.
    pub fn sample(&mut self) -> Fp {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Fp::new(z ^ (z >> 31))
    }

    /// The next nonzero element.
    pub fn nonzero(&mut self) -> Fp {
        loop {
            let x = self.sample();
            if x != Fp::zero() {
                return x;
            }
        }
    }
}

/// An integer modulo `p`.
pub fn int(i: i128) -> Fp {
    let m = Fp::new((i.unsigned_abs() % u128::from(P)) as u64);
    if i < 0 { -m } else { m }
}

/// A rational modulo `p` (its denominator is not a multiple of `p`: the generator's are small).
pub fn rational(c: Rational) -> Fp {
    int(c.num()) / int(c.den())
}

/// The value of a polynomial at a point of `ℤ/p`.
pub fn eval(poly: &Poly, point: &impl Fn(Var) -> Fp) -> Fp {
    poly.0.iter().fold(Fp::zero(), |sum, (monomial, &c)| {
        sum + monomial
            .0
            .iter()
            .fold(rational(c), |term, &v| term * point(v))
    })
}

/// A symbolic multivector at a point of `ℤ/p`, zero coefficients dropped.
pub fn eval_mv(mv: &SymMv, point: &impl Fn(Var) -> Fp) -> FpMv {
    mv.iter()
        .map(|(&m, p)| (m, eval(p, point)))
        .filter(|(_, c)| *c != Fp::zero())
        .collect()
}

/// The geometric product of two multivectors over `ℤ/p`, zero coefficients dropped.
pub fn product(alg: &Algebra, a: &FpMv, b: &FpMv) -> FpMv {
    let mut out: HashMap<u32, Fp> = HashMap::new();
    for (&ma, &ca) in a {
        for (&mb, &cb) in b {
            let c = ca * cb;
            for &(m, k) in &alg.blade_product(ma, mb) {
                let e = out.entry(m).or_insert(Fp::zero());
                *e = *e + c * Fp::from_i64(k);
            }
        }
    }
    out.into_iter().filter(|(_, c)| *c != Fp::zero()).collect()
}

/// Whether the product `a b` of two symbolic multivectors can lie on the blades `allowed`:
/// `false` proves it does not (at a point of `ℤ/p`, shared by `a` and `b`, a coefficient off
/// those blades is nonzero, so its polynomial is); `true` leaves the question to the exact
/// expansion. A cheap refutation, never a proof.
///
/// The points tried have few nonzero coordinates first (8, then 32, then 128 of the variables,
/// then all): a product of multivectors of thousands of blades costs their number squared at a
/// general point (a 32D bivector's `B ∧ B` has 35 960), and a sparse point almost always
/// refutes already.
pub fn product_within(alg: &Algebra, a: &SymMv, b: &SymMv, allowed: impl Fn(u32) -> bool) -> bool {
    let mut sampler = Sampler(0x9a0d_5eed);
    let mut vars: Vec<Var> = a.values().chain(b.values()).flat_map(Poly::vars).collect();
    vars.sort_unstable();
    vars.dedup();
    let sparse = [8usize, 32, 128]
        .into_iter()
        .filter(|&count| count < vars.len());
    for count in sparse.map(Some).chain([None]) {
        // The variables left nonzero: a random choice of `count`, or all.
        let mut values: HashMap<Var, Fp> = HashMap::new();
        match count {
            Some(count) => {
                while values.len() < count {
                    let v = vars[(sampler.sample().get() % vars.len() as u64) as usize];
                    values.entry(v).or_insert_with(|| sampler.nonzero());
                }
            }
            None => values.extend(vars.iter().map(|&v| (v, sampler.sample()))),
        }
        let point = |v: Var| values.get(&v).copied().unwrap_or(Fp::zero());
        let (a, b) = (eval_mv(a, &point), eval_mv(b, &point));
        if !product(alg, &a, &b).keys().all(|&m| allowed(m)) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbolic;
    use crate::table::{BinOp, Layout};

    /// A point evaluation of a symbolic product is the product of the evaluations, and the
    /// refutation agrees with the exact answer on a 4-vector's square in 5D (a scalar) and in
    /// 6D (not one).
    #[test]
    fn evaluation_commutes_with_the_product() {
        for n in [5usize, 6] {
            let alg = Algebra::diagonal(&"123456"[..n], &vec![1; n]).unwrap();
            let four = Layout {
                blades: alg.blades_of_grade(4).map(|m| (m, 1)).collect(),
            };
            let q = symbolic::variables(&four, 0);
            let qq = symbolic::binop(&alg, BinOp::Gp, &q, &q);
            let scalar = symbolic::support(&qq).iter().all(|&m| m == 0);
            assert_eq!(scalar, n == 5);
            assert_eq!(product_within(&alg, &q, &q, |m| m == 0), scalar);
            let mut s = Sampler(7);
            let values: Vec<Fp> = (0..four.len()).map(|_| s.sample()).collect();
            let point = |v: Var| values[v as usize];
            let at = eval_mv(&q, &point);
            assert_eq!(product(&alg, &at, &at), eval_mv(&qq, &point));
        }
    }

    #[test]
    fn rationals_reduce() {
        assert_eq!(
            rational(Rational::new(-3, 4)) * Fp::from_i64(4),
            -Fp::from_i64(3)
        );
        assert_eq!(int(-(1i128 << 100)), -Fp::new(2).pow(100));
    }
}
