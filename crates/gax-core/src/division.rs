//! Matrices over ℝ, ℂ and ℍ: the entries of a Clifford algebra's matrix representation.
//!
//! A non-degenerate Clifford algebra is the algebra of the `k × k` matrices over the real
//! numbers, the complex numbers or the quaternions, or two copies of one, and the generator can
//! write a kind's values as such matrices (docs/design.md, ADR-061). This module is what that
//! generated code calls: the three entry types behind one trait, [`Division`], and the inverse
//! by LU factorization with partial pivoting over it.
//!
//! The lane contract is that of [`crate::linalg`]: no branch on the data unless the coefficient
//! is one number ([`Real::SCALAR`]), so each SIMD lane pivots on its own matrix. Quaternions do
//! not commute, so every product here keeps its order: `P A = L U` with the multipliers of `L`
//! on the left of `U`'s rows, and the pivots' inverses applied from the side they came from.

// Matrix code indexes rows and columns explicitly; iterators would obscure the algorithms.
#![allow(clippy::needless_range_loop)]

use crate::coef::{Coef, Real};
use crate::complex::Complex;

/// An entry of a matrix over ℝ, ℂ or ℍ with parts in `T`, as an element of a ring whose
/// products need not commute: what a product of matrices takes, over any coefficient type.
pub trait Entry<T: Coef>: Copy {
    /// Zero.
    fn zero_entry() -> Self;
    /// One.
    fn one_entry() -> Self;
    /// `self + o`.
    fn plus(self, o: Self) -> Self;
    /// `self − o`.
    fn minus(self, o: Self) -> Self;
    /// `self o`, in this order.
    fn times(self, o: Self) -> Self;
}

/// An [`Entry`] with real parts, as an element of a division algebra: what a factorization
/// takes.
pub trait Division<T: Real>: Entry<T> {
    /// The sum of the magnitudes of the parts: zero only at zero, and within a factor of two of
    /// the modulus. What pivots are compared by (as LAPACK's complex LU does), with no square
    /// to overflow.
    fn size(self) -> T;
    /// The inverse, `conj(self) / |self|²`, at any scale: not finite at zero.
    fn inverse(self) -> Self;
    /// `x` where `a < b`, else `y`: part by part, and lane by lane.
    fn select(a: T, b: T, x: Self, y: Self) -> Self;
}

impl<T: Coef> Entry<T> for T {
    #[inline(always)]
    fn zero_entry() -> Self {
        T::zero()
    }
    #[inline(always)]
    fn one_entry() -> Self {
        T::one()
    }
    #[inline(always)]
    fn plus(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn minus(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn times(self, o: Self) -> Self {
        self * o
    }
}

impl<T: Real> Division<T> for T {
    #[inline(always)]
    fn size(self) -> T {
        self.abs()
    }
    #[inline(always)]
    fn inverse(self) -> Self {
        Real::recip(self)
    }
    #[inline(always)]
    fn select(a: T, b: T, x: Self, y: Self) -> Self {
        <T as Real>::select_lt(a, b, x, y)
    }
}

impl<T: Coef> Entry<T> for Complex<T> {
    #[inline(always)]
    fn zero_entry() -> Self {
        Complex {
            re: T::zero(),
            im: T::zero(),
        }
    }
    #[inline(always)]
    fn one_entry() -> Self {
        Complex {
            re: T::one(),
            im: T::zero(),
        }
    }
    #[inline(always)]
    fn plus(self, o: Self) -> Self {
        Complex {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
    #[inline(always)]
    fn minus(self, o: Self) -> Self {
        Complex {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
    #[inline(always)]
    fn times(self, o: Self) -> Self {
        Complex {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

impl<T: Real> Division<T> for Complex<T> {
    #[inline(always)]
    fn size(self) -> T {
        self.re.abs() + self.im.abs()
    }
    #[inline(always)]
    fn inverse(self) -> Self {
        // Scaled to its larger part first: the squares cannot overflow or vanish.
        let s = self.re.abs().max(self.im.abs()).recip();
        let (re, im) = (self.re * s, self.im * s);
        let n = s * (re * re + im * im).recip();
        Complex {
            re: re * n,
            im: -(im * n),
        }
    }
    #[inline(always)]
    fn select(a: T, b: T, x: Self, y: Self) -> Self {
        Complex {
            re: T::select_lt(a, b, x.re, y.re),
            im: T::select_lt(a, b, x.im, y.im),
        }
    }
}

/// A quaternion `w + x i + y j + z k`, with Hamilton's products (`i j = k`).
///
/// An entry type for matrices, not a rotation: gax's rotations are the even kinds of its
/// algebras.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Quaternion<T> {
    /// The real part.
    pub w: T,
    /// The part along `i`.
    pub x: T,
    /// The part along `j`.
    pub y: T,
    /// The part along `k`.
    pub z: T,
}

impl<T: Coef> Entry<T> for Quaternion<T> {
    #[inline(always)]
    fn zero_entry() -> Self {
        Quaternion {
            w: T::zero(),
            x: T::zero(),
            y: T::zero(),
            z: T::zero(),
        }
    }
    #[inline(always)]
    fn one_entry() -> Self {
        Quaternion {
            w: T::one(),
            x: T::zero(),
            y: T::zero(),
            z: T::zero(),
        }
    }
    #[inline(always)]
    fn plus(self, o: Self) -> Self {
        Quaternion {
            w: self.w + o.w,
            x: self.x + o.x,
            y: self.y + o.y,
            z: self.z + o.z,
        }
    }
    #[inline(always)]
    fn minus(self, o: Self) -> Self {
        Quaternion {
            w: self.w - o.w,
            x: self.x - o.x,
            y: self.y - o.y,
            z: self.z - o.z,
        }
    }
    #[inline(always)]
    fn times(self, o: Self) -> Self {
        let (a, b) = (self, o);
        Quaternion {
            w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        }
    }
}

impl<T: Real> Division<T> for Quaternion<T> {
    #[inline(always)]
    fn size(self) -> T {
        self.w.abs() + self.x.abs() + self.y.abs() + self.z.abs()
    }
    #[inline(always)]
    fn inverse(self) -> Self {
        // Scaled to its largest part first: the squares cannot overflow or vanish.
        let largest = self
            .w
            .abs()
            .max(self.x.abs())
            .max(self.y.abs().max(self.z.abs()));
        let s = largest.recip();
        let (w, x, y, z) = (self.w * s, self.x * s, self.y * s, self.z * s);
        let n = s * (w * w + x * x + y * y + z * z).recip();
        Quaternion {
            w: w * n,
            x: -(x * n),
            y: -(y * n),
            z: -(z * n),
        }
    }
    #[inline(always)]
    fn select(a: T, b: T, x: Self, y: Self) -> Self {
        Quaternion {
            w: T::select_lt(a, b, x.w, y.w),
            x: T::select_lt(a, b, x.x, y.x),
            y: T::select_lt(a, b, x.y, y.y),
            z: T::select_lt(a, b, x.z, y.z),
        }
    }
}

/// The product `a b` of two square matrices, over any coefficient type.
#[inline]
pub fn matmul<T: Coef, D: Entry<T>, const N: usize>(
    a: &[[D; N]; N],
    b: &[[D; N]; N],
) -> [[D; N]; N] {
    T::vectorize(
        #[inline(always)]
        || {
            let mut out = [[D::zero_entry(); N]; N];
            for i in 0..N {
                for k in 0..N {
                    let f = a[i][k];
                    for j in 0..N {
                        out[i][j] = out[i][j].plus(f.times(b[k][j]));
                    }
                }
            }
            out
        },
    )
}

/// `a b − 1`: what is left of the identity when `b` is taken for the inverse of `a`.
#[inline]
pub fn residual<T: Real, D: Division<T>, const N: usize>(
    a: &[[D; N]; N],
    b: &[[D; N]; N],
) -> [[D; N]; N] {
    let mut out = matmul(a, b);
    for i in 0..N {
        out[i][i] = out[i][i].minus(D::one_entry());
    }
    out
}

/// The inverse of a square matrix over ℝ, ℂ or ℍ, by LU factorization with partial pivoting
/// (the pivot of each column is its entry of the largest [`Division::size`]). Two-sided, also
/// over the quaternions. Not finite where the matrix is singular.
#[inline]
pub fn inverse<T: Real, D: Division<T>, const N: usize>(a: &[[D; N]; N]) -> [[D; N]; N] {
    T::vectorize(
        #[inline(always)]
        || {
            let half = T::from_f64(0.5);
            let mut m = *a;
            // Row `i` of `P A` is row `perm[i]` of `A`, as coefficients: it differs per lane.
            let mut perm = [T::zero(); N];
            for i in 0..N {
                perm[i] = T::from_i64(i as i64);
            }
            for k in 0..N {
                if T::SCALAR {
                    // One number: pick the pivot row and swap rows with branches.
                    let (mut p, mut best) = (k, m[k][k].size());
                    for r in k + 1..N {
                        let v = m[r][k].size();
                        if T::all_lt(best, v) {
                            (p, best) = (r, v);
                        }
                    }
                    if p != k {
                        m.swap(k, p);
                        perm.swap(k, p);
                    }
                } else {
                    // The pivot row lane-wise: the largest entry of column k from row k down.
                    let mut best = m[k][k].size();
                    let mut best_row = T::from_i64(k as i64);
                    for r in k + 1..N {
                        let v = m[r][k].size();
                        best_row = T::select_lt(best, v, T::from_i64(r as i64), best_row);
                        best = best.max(v);
                    }
                    // Swap row k with the pivot row, lane-wise; skipped when no lane swaps.
                    let no_swap = T::all_lt((best_row - T::from_i64(k as i64)).abs(), half);
                    for r in (k + 1..N).filter(|_| !no_swap) {
                        // `best_row == r`, as two comparisons.
                        let rr = T::from_i64(r as i64);
                        let (lo, hi) = (rr - half, rr + half);
                        for j in 0..N {
                            let (a_k, a_r) = (m[k][j], m[r][j]);
                            m[k][j] =
                                D::select(best_row, hi, D::select(lo, best_row, a_r, a_k), a_k);
                            m[r][j] =
                                D::select(best_row, hi, D::select(lo, best_row, a_k, a_r), a_r);
                        }
                        let (p_k, p_r) = (perm[k], perm[r]);
                        perm[k] =
                            T::select_lt(best_row, hi, T::select_lt(lo, best_row, p_r, p_k), p_k);
                        perm[r] =
                            T::select_lt(best_row, hi, T::select_lt(lo, best_row, p_k, p_r), p_r);
                    }
                }
                // Row r loses `f` times row k, `f = m[r][k] m[k][k]⁻¹` on the left.
                let inv = m[k][k].inverse();
                for r in k + 1..N {
                    let f = m[r][k].times(inv);
                    m[r][k] = f;
                    for j in k + 1..N {
                        m[r][j] = m[r][j].minus(f.times(m[k][j]));
                    }
                }
            }
            // The columns of the inverse share the factorization and the pivots' inverses.
            let mut pivot = [D::zero_entry(); N];
            for i in 0..N {
                pivot[i] = m[i][i].inverse();
            }
            let mut out = [[D::zero_entry(); N]; N];
            for j in 0..N {
                // P e_j: one where `perm[i] == j`.
                let jj = T::from_i64(j as i64);
                let mut y = [D::zero_entry(); N];
                for i in 0..N {
                    y[i] = D::select(
                        perm[i],
                        jj + half,
                        D::select(jj - half, perm[i], D::one_entry(), D::zero_entry()),
                        D::zero_entry(),
                    );
                }
                // L y' = y with unit L, then U x = y' with the pivots' inverses on the left.
                for i in 0..N {
                    for k in 0..i {
                        y[i] = y[i].minus(m[i][k].times(y[k]));
                    }
                }
                for i in (0..N).rev() {
                    for k in i + 1..N {
                        y[i] = y[i].minus(m[i][k].times(y[k]));
                    }
                    y[i] = pivot[i].times(y[i]);
                }
                for i in 0..N {
                    out[i][j] = y[i];
                }
            }
            out
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator, uniform in [-1, 1).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }
    }

    fn largest<D: Division<f64>, const N: usize>(m: &[[D; N]; N]) -> f64 {
        m.iter().flatten().fold(0.0, |s, e| s.max(e.size()))
    }

    /// `a a⁻¹ = a⁻¹ a = 1` over each of the three, to rounding.
    fn two_sided<D: Division<f64>, const N: usize>(mut entry: impl FnMut() -> D) {
        for _ in 0..50 {
            let mut a = [[D::zero_entry(); N]; N];
            for row in &mut a {
                for e in row.iter_mut() {
                    *e = entry();
                }
            }
            let b = inverse(&a);
            let bound = 1e-12 * largest(&a) * largest(&b);
            assert!(largest(&residual(&a, &b)) < bound);
            assert!(largest(&residual(&b, &a)) < bound);
        }
    }

    #[test]
    fn inverses_are_two_sided() {
        let mut rng = Rng(0x5eed_d1f1);
        two_sided::<f64, 5>(|| rng.next());
        two_sided::<Complex<f64>, 4>(|| Complex {
            re: rng.next(),
            im: rng.next(),
        });
        two_sided::<Quaternion<f64>, 3>(|| Quaternion {
            w: rng.next(),
            x: rng.next(),
            y: rng.next(),
            z: rng.next(),
        });
    }

    /// Hamilton's relations, and a product that does not commute.
    #[test]
    fn quaternions_multiply_in_order() {
        let unit = |w, x, y, z| Quaternion::<f64> { w, x, y, z };
        let (one, i, j, k) = (
            unit(1.0, 0.0, 0.0, 0.0),
            unit(0.0, 1.0, 0.0, 0.0),
            unit(0.0, 0.0, 1.0, 0.0),
            unit(0.0, 0.0, 0.0, 1.0),
        );
        let minus = |q: Quaternion<f64>| Quaternion::<f64>::zero_entry().minus(q);
        assert_eq!(i.times(j), k);
        assert_eq!(j.times(k), i);
        assert_eq!(k.times(i), j);
        assert_eq!(j.times(i), minus(k));
        for q in [i, j, k] {
            assert_eq!(q.times(q), minus(one));
        }
        let q = unit(0.5, -1.5, 2.0, 0.25);
        let r = q.times(q.inverse());
        assert!(r.minus(one).size() < 1e-15);
    }

    /// The real matrix of a complex one (`a + b i` as `[[a, −b], [b, a]]`) has the real matrix
    /// of its inverse for inverse: the complex LU against the real one of [`crate::linalg`].
    #[test]
    fn the_complex_inverse_is_the_real_one() {
        let mut rng = Rng(0xc0_ffee);
        for _ in 0..20 {
            let mut a = [[<Complex<f64> as Entry<f64>>::zero_entry(); 4]; 4];
            let mut real = [[0.0f64; 8]; 8];
            for i in 0..4 {
                for j in 0..4 {
                    let z = Complex {
                        re: rng.next(),
                        im: rng.next(),
                    };
                    a[i][j] = z;
                    real[2 * i][2 * j] = z.re;
                    real[2 * i][2 * j + 1] = -z.im;
                    real[2 * i + 1][2 * j] = z.im;
                    real[2 * i + 1][2 * j + 1] = z.re;
                }
            }
            let (b, real_inverse) = (inverse(&a), crate::linalg::inverse(&real));
            let scale = largest(&b);
            for i in 0..4 {
                for j in 0..4 {
                    assert!((b[i][j].re - real_inverse[2 * i][2 * j]).abs() < 1e-11 * scale);
                    assert!((b[i][j].im - real_inverse[2 * i + 1][2 * j]).abs() < 1e-11 * scale);
                }
            }
        }
    }

    /// Entries near the ends of the range: the inverse of an entry does not square them.
    #[test]
    fn entries_of_any_scale() {
        for scale in [1e-200, 1.0, 1e200] {
            let z = Complex {
                re: 3.0 * scale,
                im: -4.0 * scale,
            };
            let r = Entry::<f64>::times(z, z.inverse());
            assert!((r.re - 1.0).abs() < 1e-15 && r.im.abs() < 1e-15, "{scale}");
            let q = Quaternion {
                w: scale,
                x: -2.0 * scale,
                y: 0.5 * scale,
                z: 3.0 * scale,
            };
            let r = q.inverse().times(q);
            assert!((r.w - 1.0).abs() < 1e-15 && r.x.abs() + r.y.abs() + r.z.abs() < 1e-15);
        }
        assert!(
            !<Complex<f64> as Entry<f64>>::zero_entry()
                .inverse()
                .re
                .is_finite()
        );
    }

    /// A matrix that needs its rows swapped (a zero where the first pivot would be), and a
    /// singular one, whose inverse is not finite.
    #[test]
    fn pivots_and_singular_matrices() {
        let a = [[0.0, 2.0], [4.0, 1.0]];
        let b = inverse(&a);
        assert_eq!(matmul(&a, &b), [[1.0, 0.0], [0.0, 1.0]]);
        let singular = [[1.0, 2.0], [2.0, 4.0]];
        assert!(
            inverse(&singular)
                .iter()
                .flatten()
                .any(|x: &f64| !x.is_finite())
        );
    }
}
