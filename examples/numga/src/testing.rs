//! What the examples' tests share: closeness to an absolute tolerance, of numbers and of
//! extensors (gax's `abs_diff_eq` as a function; its `approx_eq` is relative to the
//! coefficients' size), and the largest of a list of errors, a NaN among them kept.

use gax::ApproxEq;

/// Whether every coefficient of `a` is within `tol` of `b`'s.
pub fn near<X: ApproxEq>(a: X, b: X, tol: f64) -> bool {
    a.abs_diff_eq(&b, tol)
}

/// Whether `a` is within `tol` of `b`.
pub fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

/// The larger of two numbers, and a NaN if either is one: the step of a fold to the largest of
/// a list of errors, `errors.fold(0.0, larger)`. `f64::max` drops a NaN, so a fold with it
/// reports the largest of the other errors and a check below a tolerance passes; with this the
/// NaN reaches the check, and every comparison with it fails. (gax's values compare by
/// `max_abs_diff`, which keeps a NaN in the same way.)
pub fn larger(largest: f64, x: f64) -> f64 {
    if x.is_nan() || x > largest {
        x
    } else {
        largest
    }
}

#[cfg(test)]
mod tests {
    use super::larger;

    #[test]
    fn the_larger_of_two_numbers_keeps_a_nan() {
        assert_eq!([1.0, 3.0, 2.0].into_iter().fold(0.0, larger), 3.0);
        assert_eq!(
            [-1.0, -3.0].into_iter().fold(f64::NEG_INFINITY, larger),
            -1.0
        );
        // A NaN first, in the middle and last, where `f64::max` gives 2 each time.
        for errors in [
            [f64::NAN, 1.0, 2.0],
            [1.0, f64::NAN, 2.0],
            [1.0, 2.0, f64::NAN],
        ] {
            assert!(errors.into_iter().fold(0.0, larger).is_nan());
            assert_eq!(errors.into_iter().fold(0.0, f64::max), 2.0);
        }
    }
}
