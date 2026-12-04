//! Cross-check against numga (<https://github.com/EelcoHoogendoorn/numga>): the generated
//! operations on full multivectors reproduce numga's results for the same inputs.
//!
//! The fixtures come from `docs/research/experiments/numga_fixtures.py`. It maps numga's
//! basis `x, y, (z), w` (with `w` degenerate) to gax's `e1, e2, (e3), e0`, including the
//! permutation and orientation signs, and writes dense coefficients in gax's canonical order.
//!
//! The pseudoscalars agree: gax orients PGA3D's as `e0123 = w∧x∧y∧z` (bivector.net's), and
//! so does numga since its `93c2ae3` (its generators are `w x y z`; before, `x y z w` made its
//! regressive product and complement the negatives of gax's there). PGA2D's `e012 = w∧x∧y`
//! and numga's `x∧y∧w` always agreed. The fixtures are of numga `6e6dbaa4`.

mod common;
use common::{Oracle, assert_close};
use gax::Extensor;

fn check<M>(o: &Oracle, fixture: &str)
where
    M: Extensor<Slots = (), Coef = f64>
        + gax::Gp<M, Output = M>
        + gax::Wedge<M, Output = M>
        + gax::Vee<M>
        + gax::Dot<M, Output = M>
        + gax::Commutator<M, Output = M>
        + gax::Reverse<Output = M>
        + gax::Dual,
    // The join and the dual flip the orientation (ADR-051): the same coefficients, another type.
    <M as gax::Vee<M>>::Output: Extensor<Slots = (), Coef = f64>,
    <M as gax::Dual>::Output: Extensor<Slots = (), Coef = f64>,
{
    let mut checked = std::collections::BTreeMap::<String, usize>::new();
    for line in fixture
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let mut it = line.split_whitespace();
        let op = it.next().unwrap();
        let v: Vec<f64> = it.map(|x| x.parse().unwrap()).collect();
        let n = v.len() / 3;
        let (a, b, want) = (&v[..n], &v[n..2 * n], &v[2 * n..]);
        let (ma, mb): (M, M) = (o.from_dense(&a.to_vec()), o.from_dense(&b.to_vec()));
        let got = match op {
            "gp" => o.dense(&ma.gp(mb)),
            "wedge" => o.dense(&ma.wedge(mb)),
            "vee" => o.dense(&ma.vee(mb)),
            "dot" => o.dense(&ma.dot(mb)),
            "commutator" => o.dense(&ma.commutator(mb)),
            "reverse" => o.dense(&ma.reverse()),
            "dual" => o.dense(&ma.dual()),
            other => panic!("unknown op {other}"),
        };
        assert_close(&got, want, &format!("numga {op}"));
        *checked.entry(op.to_string()).or_default() += 1;
    }
    assert_eq!(checked.len(), 7, "every operation was checked: {checked:?}");
}

#[test]
#[cfg(feature = "pga2d")]
fn pga2d_matches_numga() {
    let o = Oracle::from_spec(include_str!("../specs/pga2d.gax"));
    check::<gax::pga2d::Multivector<(), f64>>(&o, include_str!("fixtures/numga_pga2d.txt"));
}

#[test]
#[cfg(feature = "pga3d")]
fn pga3d_matches_numga() {
    let o = Oracle::from_spec(include_str!("../specs/pga3d.gax"));
    check::<gax::pga3d::Multivector<(), f64>>(&o, include_str!("fixtures/numga_pga3d.txt"));
}
