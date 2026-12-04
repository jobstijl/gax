//! Products of maps large enough to run once per pair of slot entries
//! (`gax::__private::by_entries`, above `SLOT_UNROLL_MAX`) agree with the products of the values
//! they are applied to, with the slots in order: `(a * X).of(x) = a * x`, `(X * b).of(x) = x * b`,
//! and `(X * Y).of(x).of(y) = x * y`.

#![cfg(feature = "csta")]

#[path = "support/rng.rs"]
mod rng;
use rng::{Draw, rng};

use gax::ApproxEq;
use gax::csta::{Bivector, Even, Vector};

#[test]
fn large_slot_products_match_the_value_products() {
    let mut rng = rng(0x0005_1075);
    for _ in 0..20 {
        let p = Even::<(), f64>::from_coeffs(core::array::from_fn(|_| rng.next_f64()));
        let b = Bivector::<(), f64>::from_coeffs(core::array::from_fn(|_| rng.next_f64()));
        let c = Bivector::<(), f64>::from_coeffs(core::array::from_fn(|_| rng.next_f64()));
        let v = Vector::<(), f64>::from_coeffs(core::array::from_fn(|_| rng.next_f64()));
        // One slot on either side, and a sandwich through two products.
        let left = p * Bivector::<(), f64>::slot();
        assert!(left.of(b).approx_eq(&(p * b), 1e-12));
        let right = Bivector::<(), f64>::slot() * p;
        assert!(right.of(b).approx_eq(&(b * p), 1e-12));
        let conj = p * Bivector::<(), f64>::slot() * p.reverse();
        assert!(conj.of(b).approx_eq(&(p * b * p.reverse()), 1e-12));
        let refl = v * Bivector::<(), f64>::slot() * v;
        assert!(refl.of(b).approx_eq(&(v * b * v), 1e-12));
        // Two slots, first from the left operand.
        let both = Bivector::<(), f64>::slot() * Bivector::<(), f64>::slot();
        assert!(both.of(b).of(c).approx_eq(&(b * c), 1e-12));
        assert!(!both.of(b).of(c).approx_eq(&(c * b), 1e-12));
        // Products of maps with maps keep both slot lists.
        let pair = (p * Bivector::<(), f64>::slot()) * (Bivector::<(), f64>::slot() * p);
        assert!(pair.of(b).of(c).approx_eq(&((p * b) * (c * p)), 1e-12));
    }
}
