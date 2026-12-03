//! Algebra descriptions and exact blade products.
//!
//! An algebra is a real vector space with a symmetric integer bilinear form (the metric),
//! which may be degenerate (PGA) or non-diagonal (the null basis `eo`, `ei` of CGA).
//! Basis blades are the wedge products of basis vectors in increasing index order and are
//! identified by a bit mask. All products of basis blades have integer coefficients in this
//! basis, whatever the metric, so every table the generator builds is exact.
//!
//! Blade products are computed on demand (ADR-059): in closed form where the metric is
//! diagonal, and by the Chevalley recursion, remembered per pair asked for, where it is not.
//! Nothing here costs `2ⁿ` before it is asked for, so the dimension is limited by what is
//! generated, not by a table of every pair of blades.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, OnceLock, RwLock};

/// A sparse multivector with exact integer coefficients, keyed by blade mask.
pub type Sparse = BTreeMap<u32, i64>;

/// Maximum dimension of the generating vector space: what a blade mask holds. The dimension
/// itself costs nothing (blade products are computed on demand, ADR-059); what an algebra may
/// declare is limited by what is generated for it (`emit::TERMS_MAX`, ADR-060). Up to 9D the
/// full kind is added implicitly; from 7D on the generator writes plain sandwiches and
/// table-driven products (ADR-034).
pub const MAX_DIM: usize = 32;

/// Largest magnitude of a metric entry. Products of blades multiply metric entries, so a
/// bound keeps every table coefficient far from `i64` overflow.
pub const MAX_METRIC: i64 = 1024;

/// Errors produced while parsing or validating an algebra description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlgebraError(pub String);

impl fmt::Display for AlgebraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AlgebraError {}

fn err<T>(msg: impl Into<String>) -> Result<T, AlgebraError> {
    Err(AlgebraError(msg.into()))
}

/// The terms `(blade, coefficient)` of a product of two basis blades, in blade order: a slice
/// (through `Deref`) that holds its own term where the product has a closed form, which has
/// no table to borrow from. Empty for a zero product.
#[derive(Clone, Debug)]
pub struct Terms<'a>(Repr<'a>);

#[derive(Clone, Debug)]
enum Repr<'a> {
    /// No term or one: every product of an orthogonal basis.
    Few { len: u8, term: [(u32, i64); 1] },
    /// A product of a general metric, kept by the algebra (up to 9D).
    Kept(&'a [(u32, i64)]),
    /// A product of a general metric above 9D, shared with the algebra's map.
    Shared(Remembered),
}

/// A product of a general metric as remembered above 9D: shared, never changed.
type Remembered = Arc<[(u32, i64)]>;

impl Terms<'_> {
    fn none() -> Self {
        Terms(Repr::Few {
            len: 0,
            term: [(0, 0)],
        })
    }

    fn one(blade: u32, coefficient: i64) -> Self {
        Terms(Repr::Few {
            len: 1,
            term: [(blade, coefficient)],
        })
    }
}

impl Deref for Terms<'_> {
    type Target = [(u32, i64)];
    fn deref(&self) -> &[(u32, i64)] {
        match &self.0 {
            Repr::Few { len, term } => &term[..usize::from(*len)],
            Repr::Kept(terms) => terms,
            Repr::Shared(terms) => terms,
        }
    }
}

impl PartialEq for Terms<'_> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl Eq for Terms<'_> {}

impl<'a> IntoIterator for &'a Terms<'_> {
    type Item = &'a (u32, i64);
    type IntoIter = std::slice::Iter<'a, (u32, i64)>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// An orthogonal basis: the squares of its vectors, and the masks of those squaring to `−1`
/// and to `0` (all that a product needs where every square is `1`, `−1` or `0`).
#[derive(Clone, Debug)]
struct Diagonal {
    squares: Vec<i64>,
    negative: u32,
    null: u32,
    /// Every square is `1`, `−1` or `0`.
    signs: bool,
}

/// One remembered product of a pair of blades: empty until first asked for.
type Slot = OnceLock<Box<[(u32, i64)]>>;

/// The products of a general metric computed so far.
enum Memo {
    /// Up to 9D, a slot per pair of blades `(a, b)` at `a · 2ⁿ + b`, filled when first asked
    /// for and then read without a lock or a count: every symbolic expansion asks for the
    /// product of each pair of its blades, from every thread (5 ns here, 26 ns through the
    /// map; ADR-059).
    Slots(Vec<Slot>),
    /// Above 9D, where `4ⁿ` slots are too many: by pair, behind a lock.
    Map(RwLock<HashMap<(u32, u32), Remembered>>),
}

impl Memo {
    /// Nothing remembered, for an algebra of `n` dimensions with a general metric (`general`),
    /// or with none to remember.
    fn new(n: usize, general: bool) -> Memo {
        if general && n <= SLOTS_MAX_DIM {
            Memo::Slots((0..1usize << (2 * n)).map(|_| OnceLock::new()).collect())
        } else {
            Memo::Map(RwLock::default())
        }
    }
}

/// The largest dimension whose remembered products have a slot per pair of blades (`4⁹` slots,
/// 6 MB, for a 9D algebra on a general metric).
const SLOTS_MAX_DIM: usize = 9;

/// The generating vector space of a geometric algebra: named basis vectors and their metric.
///
/// Basis vector names have the form `e` followed by one character (`e0`, `e1`, `eo`, `ei`),
/// so a blade is written as `e` followed by the characters of its factors, in any order:
/// `e032` is `e0 ^ e3 ^ e2`.
pub struct Algebra {
    names: Vec<char>,
    metric: Vec<Vec<i64>>,
    /// The squares of the basis vectors where the metric is diagonal: its products have a
    /// closed form.
    squares: Option<Diagonal>,
    /// The products of a non-diagonal metric computed so far.
    memo: Memo,
}

/// A clone starts with nothing remembered: what is remembered is derived.
impl Clone for Algebra {
    fn clone(&self) -> Algebra {
        Algebra {
            names: self.names.clone(),
            metric: self.metric.clone(),
            squares: self.squares.clone(),
            memo: Memo::new(self.names.len(), self.squares.is_none()),
        }
    }
}

/// Algebras are equal when their bases and metrics are: what is remembered is derived.
impl PartialEq for Algebra {
    fn eq(&self, other: &Algebra) -> bool {
        self.names == other.names && self.metric == other.metric
    }
}

impl Eq for Algebra {}

impl fmt::Debug for Algebra {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Algebra")
            .field("names", &self.names)
            .field("metric", &self.metric)
            .finish_non_exhaustive()
    }
}

impl Algebra {
    /// An algebra with a diagonal metric. `basis` lists the one-character suffixes of the
    /// basis vector names, and `squares` the square of each (`1`, `-1` or `0`).
    ///
    /// ```
    /// # use gax_gen::algebra::Algebra;
    /// let pga2d = Algebra::diagonal("012", &[0, 1, 1]).unwrap();
    /// assert_eq!(pga2d.dim(), 3);
    /// ```
    ///
    /// # Errors
    /// If the lengths differ, or for the conditions of [`Algebra::new`].
    pub fn diagonal(basis: &str, squares: &[i64]) -> Result<Self, AlgebraError> {
        let n = basis.chars().count();
        if n != squares.len() {
            return err("basis and squares must have the same length");
        }
        let mut metric = vec![vec![0; n]; n];
        for (i, &s) in squares.iter().enumerate() {
            metric[i][i] = s;
        }
        Self::new(basis, metric)
    }

    /// An algebra with a general symmetric integer metric (`metric[i][j]` is `e_i . e_j`).
    ///
    /// # Errors
    /// If the dimension exceeds [`MAX_DIM`], the metric is not a symmetric `n × n` matrix with
    /// entries of magnitude at most [`MAX_METRIC`], or the basis names are not distinct ASCII
    /// alphanumerics.
    pub fn new(basis: &str, metric: Vec<Vec<i64>>) -> Result<Self, AlgebraError> {
        let names: Vec<char> = basis.chars().collect();
        let n = names.len();
        if n > MAX_DIM {
            return err(format!(
                "dimension {n} exceeds the {MAX_DIM} that a blade mask holds"
            ));
        }
        if metric.len() != n || metric.iter().any(|row| row.len() != n) {
            return err("metric must be an n x n matrix");
        }
        for (i, row) in metric.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                if x != metric[j][i] {
                    return err("metric must be symmetric");
                }
                if x.abs() > MAX_METRIC {
                    return err(format!(
                        "metric entries must be at most {MAX_METRIC} in magnitude"
                    ));
                }
            }
        }
        for (i, c) in names.iter().enumerate() {
            if !c.is_ascii_alphanumeric() {
                return err(format!(
                    "basis name suffix {c:?} must be ASCII alphanumeric"
                ));
            }
            if names[..i].contains(c) {
                return err(format!("duplicate basis name e{c}"));
            }
        }
        let diagonal = (0..n).all(|i| (0..n).all(|j| i == j || metric[i][j] == 0));
        let squares = diagonal.then(|| {
            let squares: Vec<i64> = (0..n).map(|i| metric[i][i]).collect();
            let mask = |of: &dyn Fn(i64) -> bool| {
                (0..n)
                    .filter(|&i| of(squares[i]))
                    .fold(0u32, |m, i| m | (1 << i))
            };
            Diagonal {
                negative: mask(&|s| s == -1),
                null: mask(&|s| s == 0),
                signs: squares.iter().all(|s| s.abs() <= 1),
                squares,
            }
        });
        // A product's coefficient is at most the product of the squares' magnitudes.
        if let Some(d) = &squares
            && d.squares
                .iter()
                .try_fold(1i64, |c, &s| c.checked_mul(s.abs().max(1)))
                .is_none()
        {
            return err("the product of the basis vectors' squares overflows 64 bits");
        }
        Ok(Algebra {
            memo: Memo::new(n, squares.is_none()),
            names,
            metric,
            squares,
        })
    }

    /// Dimension of the generating vector space.
    pub fn dim(&self) -> usize {
        self.names.len()
    }

    /// Number of basis blades, `2^dim`.
    ///
    /// # Panics
    /// Where `usize` cannot hold it (32 dimensions on a 32-bit host).
    pub fn blade_count(&self) -> usize {
        1usize
            .checked_shl(self.dim() as u32)
            .expect("2^dim fits usize")
    }

    /// The metric matrix.
    pub fn metric(&self) -> &[Vec<i64>] {
        &self.metric
    }

    /// The signature `(p, q, r)`: how many basis directions of the metric square to `+1`, to
    /// `−1` and to `0` after diagonalizing it (Sylvester's law of inertia, by symmetric
    /// elimination over the rationals; the metric need not be diagonal, as CGA's null basis).
    #[must_use]
    #[allow(clippy::needless_range_loop)] // row and column operations by index
    pub fn signature(&self) -> (usize, usize, usize) {
        use crate::poly::Rational;
        let n = self.dim();
        let mut a: Vec<Vec<Rational>> = self
            .metric
            .iter()
            .map(|row| row.iter().map(|&x| Rational::int(i128::from(x))).collect())
            .collect();
        let (mut p, mut q) = (0, 0);
        for k in 0..n {
            // A nonzero pivot on the diagonal, or one made from an off-diagonal entry
            // (`e_i + e_j` squares to `2 a_ij` when `a_ii = a_jj = 0`).
            let pivot = (k..n).find(|&i| !a[i][i].is_zero()).or_else(|| {
                let (i, j) = (k..n)
                    .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                    .find(|&(i, j)| !a[i][j].is_zero())?;
                for c in 0..n {
                    a[i][c] = a[i][c] + a[j][c];
                }
                for r in 0..n {
                    a[r][i] = a[r][i] + a[r][j];
                }
                Some(i)
            });
            let Some(i) = pivot else {
                return (p, q, n - k);
            };
            a.swap(k, i);
            for row in &mut a {
                row.swap(k, i);
            }
            let d = a[k][k];
            for i in k + 1..n {
                let f = a[i][k] * d.recip();
                for c in 0..n {
                    a[i][c] = a[i][c] - f * a[k][c];
                }
                for r in 0..n {
                    a[r][i] = a[r][i] - f * a[r][k];
                }
            }
            if Rational::ZERO.lt(d) {
                p += 1;
            } else {
                q += 1;
            }
        }
        (p, q, 0)
    }

    /// Whether the metric is diagonal.
    pub fn is_diagonal(&self) -> bool {
        self.squares.is_some()
    }

    /// The blades of grade `g`, in mask order: each mask of `g` bits from the one before
    /// (Gosper's step), so the cost is their number, not `2ⁿ`.
    pub fn blades_of_grade(&self, g: u32) -> impl Iterator<Item = u32> {
        let n = self.dim() as u32;
        // In 64 bits, so that the step past the last mask of a 32-bit space does not overflow.
        let first = (g <= n).then(|| (1u64 << g) - 1);
        std::iter::successors(first, move |&m| {
            if m == 0 {
                return None;
            }
            let low = m & m.wrapping_neg();
            let ripple = m + low;
            let next = ripple | (((m ^ ripple) >> 2) / low);
            (next < (1u64 << n)).then_some(next)
        })
        .map(|m| m as u32)
    }

    /// Mask of the pseudoscalar.
    pub fn pseudoscalar(&self) -> u32 {
        match self.dim() {
            0 => 0,
            n => u32::MAX >> (32 - n),
        }
    }

    /// The one-character suffixes of the basis vector names.
    pub fn basis_suffixes(&self) -> &[char] {
        &self.names
    }

    /// Canonical name of a blade: `1` for the scalar, else `e` and its factors in index order.
    pub fn blade_name(&self, mask: u32) -> String {
        if mask == 0 {
            return "1".into();
        }
        let factors: String = self
            .names
            .iter()
            .enumerate()
            .filter(|&(i, _)| mask & (1 << i) != 0)
            .map(|(_, &c)| c)
            .collect();
        format!("e{factors}")
    }

    /// Parse a blade written as `1` or `e` followed by factor suffixes in any order.
    ///
    /// # Errors
    /// For an unknown or repeated factor, or a name not of that form.
    /// Returns the canonical mask and the sign relating the written order to the canonical one:
    /// `e032 = -e023`, so `parse_blade("e032") == (mask(e023), -1)`.
    pub fn parse_blade(&self, s: &str) -> Result<(u32, i64), AlgebraError> {
        if s == "1" || s == "s" {
            return Ok((0, 1));
        }
        let Some(rest) = s.strip_prefix('e') else {
            return err(format!("blade {s:?} must be `1` or start with `e`"));
        };
        let mut indices = Vec::new();
        for c in rest.chars() {
            let Some(i) = self.names.iter().position(|&n| n == c) else {
                return err(format!("blade {s:?}: unknown basis vector e{c}"));
            };
            if indices.contains(&i) {
                return err(format!("blade {s:?}: repeated factor e{c}"));
            }
            indices.push(i);
        }
        if indices.is_empty() {
            return err(format!("blade {s:?} has no factors"));
        }
        // Sign of the permutation that sorts the indices (count inversions).
        let inversions: usize = indices
            .iter()
            .enumerate()
            .map(|(a, &i)| indices[a + 1..].iter().filter(|&&j| i > j).count())
            .sum();
        let mask = indices.iter().fold(0u32, |m, &i| m | (1 << i));
        Ok((mask, if inversions.is_multiple_of(2) { 1 } else { -1 }))
    }

    /// Grade of a blade.
    pub fn grade(mask: u32) -> u32 {
        mask.count_ones()
    }

    /// Sign of reordering `e_a ^ e_b` (both in canonical order) into canonical order, or 0
    /// when they share a factor. Metric free.
    pub fn wedge_sign(a: u32, b: u32) -> i64 {
        if a & b != 0 {
            return 0;
        }
        // Count pairs (i in a, j in b) with i > j: each needs one swap.
        let mut swaps = 0;
        let mut x = a >> 1;
        while x != 0 {
            swaps += (x & b).count_ones();
            x >>= 1;
        }
        if swaps % 2 == 0 { 1 } else { -1 }
    }

    /// Product of basis vector `i` with basis blade `b`: `e_i b = e_i ⌋ b + e_i ^ b`.
    fn vector_times_blade(&self, i: usize, b: u32) -> Sparse {
        let mut out = Sparse::new();
        let bit = 1u32 << i;
        let s = Self::wedge_sign(bit, b);
        if s != 0 {
            *out.entry(b | bit).or_default() += s;
        }
        // Left contraction: e_i ⌋ (b1 ^ ... ^ bk) = Σ_j (-1)^(j) g(i, b_j) (b without b_j).
        for (position, j) in self.factors(b).enumerate() {
            let g = self.metric[i][j];
            if g != 0 {
                let sign = if position % 2 == 0 { 1 } else { -1 };
                *out.entry(b & !(1 << j)).or_default() += sign * g;
            }
        }
        out.retain(|_, v| *v != 0);
        out
    }

    /// The indices of the basis vectors in blade `b`, in increasing order.
    fn factors(&self, b: u32) -> impl Iterator<Item = usize> {
        (0..self.dim()).filter(move |&j| b & (1 << j) != 0)
    }

    /// Product of a vector (as index) with a sparse multivector.
    fn vector_times(&self, i: usize, x: &Sparse) -> Sparse {
        let mut out = Sparse::new();
        for (&b, &c) in x {
            for (m, v) in self.vector_times_blade(i, b) {
                *out.entry(m).or_default() += c * v;
            }
        }
        out.retain(|_, v| *v != 0);
        out
    }

    /// Left contraction of vector `i` onto a sparse multivector.
    fn vector_lc(&self, i: usize, x: &Sparse) -> Sparse {
        let mut out = Sparse::new();
        for (&b, &c) in x {
            for (position, j) in self.factors(b).enumerate() {
                let g = self.metric[i][j];
                if g != 0 {
                    let sign = if position % 2 == 0 { 1 } else { -1 };
                    *out.entry(b & !(1 << j)).or_default() += sign * g * c;
                }
            }
        }
        out.retain(|_, v| *v != 0);
        out
    }

    /// Geometric product of two basis blades, computed by the Chevalley recursion
    /// `(e_i ^ A') X = e_i (A' X) - (e_i ⌋ A') X`, valid for any symmetric metric; `product`
    /// gives the products of smaller blades it needs.
    fn chevalley(&self, a: u32, b: u32, product: &dyn Fn(u32, u32) -> Sparse) -> Sparse {
        if a == 0 {
            return Sparse::from([(b, 1)]);
        }
        let i = a.trailing_zeros() as usize;
        let rest = a & !(1 << i);
        // e_a = e_i ^ e_rest  (i is the lowest factor, so no reordering sign)
        let rest_times_b = product(rest, b);
        let mut out = self.vector_times(i, &rest_times_b);
        let contraction = self.vector_lc(i, &Sparse::from([(rest, 1)]));
        for (&m, &c) in &contraction {
            for (mm, v) in product(m, b) {
                *out.entry(mm).or_default() -= c * v;
            }
        }
        out.retain(|_, v| *v != 0);
        out
    }

    /// The recursion with nothing remembered: the oracle of [`Algebra::eager_table`].
    fn blade_product_uncached(&self, a: u32, b: u32) -> Sparse {
        self.chevalley(a, b, &|x, y| self.blade_product_uncached(x, y))
    }

    /// One product by the recursion alone, as the eager table held it: the oracle for single
    /// products, where the table is too large (the recursion's cost grows with the factorial of
    /// `a`'s grade, so for blades `a` of a few factors).
    #[doc(hidden)]
    pub fn recursive_product(&self, a: u32, b: u32) -> Vec<(u32, i64)> {
        self.blade_product_uncached(a, b).into_iter().collect()
    }

    /// The product of every pair of blades by the recursion alone, `table[a * 2ⁿ + b]`: what
    /// the generator built for every algebra before ADR-059, kept as the oracle that the
    /// products on demand are tested against (`2ⁿ × 2ⁿ` lists; for tests, up to 9D).
    #[doc(hidden)]
    pub fn eager_table(&self) -> Vec<Vec<(u32, i64)>> {
        let n = self.blade_count() as u32;
        (0..n)
            .flat_map(|a| (0..n).map(move |b| (a, b)))
            .map(|(a, b)| self.recursive_product(a, b))
            .collect()
    }

    /// The product of two blades of an orthogonal basis, in closed form: the blade `a ^ b`
    /// (the factors they share square away), with the sign of sorting the factors of `a b`
    /// times the squares of the shared ones; `None` where a shared factor squares to zero.
    #[inline]
    fn diagonal_product(d: &Diagonal, a: u32, b: u32) -> Option<(u32, i64)> {
        // One swap per pair (i in a, j in b) with i > j, as in `wedge_sign`: bit `i` of
        // `below << 1` is the parity of `b`'s factors below `i` (a prefix sum of bits by
        // doubling shifts), so the swaps' parity is that of its bits shared with `a`.
        let mut below = b;
        below ^= below << 1;
        below ^= below << 2;
        below ^= below << 4;
        below ^= below << 8;
        below ^= below << 16;
        let swaps = (a & (below << 1)).count_ones();
        let shared = a & b;
        if d.signs {
            if shared & d.null != 0 {
                return None;
            }
            let odd = (swaps + (shared & d.negative).count_ones()) % 2 == 1;
            return Some((a ^ b, if odd { -1 } else { 1 }));
        }
        let mut coefficient = if swaps.is_multiple_of(2) { 1 } else { -1 };
        let mut rest = shared;
        while rest != 0 {
            coefficient *= d.squares[rest.trailing_zeros() as usize];
            if coefficient == 0 {
                return None;
            }
            rest &= rest - 1;
        }
        Some((a ^ b, coefficient))
    }

    /// The product of two blades of a general metric of up to 9D: the recursion, each product
    /// it meets kept in its slot. A slot's product needs only those of blades `a` of fewer
    /// factors, so filling one never waits on itself.
    fn kept_product<'a>(&self, slots: &'a [Slot], a: u32, b: u32) -> &'a [(u32, i64)] {
        slots[((a as usize) << self.dim()) | b as usize].get_or_init(|| {
            self.chevalley(a, b, &|x, y| {
                self.kept_product(slots, x, y).iter().copied().collect()
            })
            .into_iter()
            .collect()
        })
    }

    /// The product of two blades of a general metric above 9D: the recursion, with every
    /// product it meets remembered.
    fn remembered_product(
        &self,
        memo: &RwLock<HashMap<(u32, u32), Remembered>>,
        a: u32,
        b: u32,
    ) -> Remembered {
        if let Some(terms) = memo.read().expect("no panic while held").get(&(a, b)) {
            return terms.clone();
        }
        // Computed with no lock held: the recursion looks up smaller products. Two threads
        // may both compute a product; they store the same terms.
        let terms: Remembered = self
            .chevalley(a, b, &|x, y| {
                self.remembered_product(memo, x, y)
                    .iter()
                    .copied()
                    .collect()
            })
            .into_iter()
            .collect();
        memo.write()
            .expect("no panic while held")
            .entry((a, b))
            .or_insert(terms)
            .clone()
    }

    /// Geometric product of two basis blades as a list of `(blade, coefficient)`, in blade
    /// order: computed on demand, in a few bit operations for a diagonal metric.
    #[inline]
    pub fn blade_product(&self, a: u32, b: u32) -> Terms<'_> {
        match (&self.squares, &self.memo) {
            (Some(d), _) => {
                Self::diagonal_product(d, a, b).map_or_else(Terms::none, |(m, c)| Terms::one(m, c))
            }
            (None, Memo::Slots(slots)) => Terms(Repr::Kept(self.kept_product(slots, a, b))),
            (None, Memo::Map(memo)) => Terms(Repr::Shared(self.remembered_product(memo, a, b))),
        }
    }

    /// Geometric product of two sparse multivectors.
    pub fn product(&self, x: &Sparse, y: &Sparse) -> Sparse {
        let mut out = Sparse::new();
        for (&a, &ca) in x {
            for (&b, &cb) in y {
                for &(m, v) in &self.blade_product(a, b) {
                    *out.entry(m).or_default() += ca * cb * v;
                }
            }
        }
        out.retain(|_, v| *v != 0);
        out
    }

    /// Sign of the reverse on a blade of the given grade: `(-1)^(k(k-1)/2)`.
    pub fn reverse_sign(grade: u32) -> i64 {
        if (grade / 2).is_multiple_of(2) { 1 } else { -1 }
    }

    /// Sign of the grade involution on a blade of the given grade: `(-1)^k`.
    pub fn involute_sign(grade: u32) -> i64 {
        if grade.is_multiple_of(2) { 1 } else { -1 }
    }

    /// Sign of the Clifford conjugate on a blade of the given grade.
    pub fn conjugate_sign(grade: u32) -> i64 {
        Self::reverse_sign(grade) * Self::involute_sign(grade)
    }

    /// Right complement of a blade: the blade `c` with `e_a ^ c = I` (metric free).
    pub fn right_complement(&self, a: u32) -> (u32, i64) {
        let c = self.pseudoscalar() & !a;
        (c, Self::wedge_sign(a, c))
    }

    /// Left complement of a blade: the blade `c` with `c ^ e_a = I` (metric free).
    pub fn left_complement(&self, a: u32) -> (u32, i64) {
        let c = self.pseudoscalar() & !a;
        (c, Self::wedge_sign(c, a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pga3d() -> Algebra {
        Algebra::diagonal("0123", &[0, 1, 1, 1]).unwrap()
    }

    #[test]
    fn parse_blade_orders() {
        let a = pga3d();
        let (m, s) = a.parse_blade("e032").unwrap();
        assert_eq!(a.blade_name(m), "e023");
        assert_eq!(s, -1);
        assert_eq!(a.parse_blade("e31").unwrap().1, -1);
        assert_eq!(a.parse_blade("e0123").unwrap(), (0b1111, 1));
        assert!(a.parse_blade("e00").is_err());
        assert!(a.parse_blade("e4").is_err());
    }

    /// Inertia of diagonal, null-basis (CGA's `o`, `i`) and all-off-diagonal metrics.
    #[test]
    fn signatures() {
        assert_eq!(pga3d().signature(), (3, 0, 1));
        assert_eq!(
            Algebra::diagonal("0123", &[1, -1, -1, -1])
                .unwrap()
                .signature(),
            (1, 3, 0)
        );
        // CGA3D: e1, e2, e3 and the null pair o, i with o·i = −1, which is R(4,1).
        let mut m = vec![vec![0i64; 5]; 5];
        for (i, row) in m.iter_mut().enumerate().take(3) {
            row[i] = 1;
        }
        (m[3][4], m[4][3]) = (-1, -1);
        assert_eq!(Algebra::new("123oi", m).unwrap().signature(), (4, 1, 0));
        // A hyperbolic plane with a null direction beside it: R(1,1,1).
        let m = vec![vec![0, 1, 0], vec![1, 0, 0], vec![0, 0, 0]];
        assert_eq!(Algebra::new("abc", m).unwrap().signature(), (1, 1, 1));
    }

    /// The blades of a grade one after another are the masks of that many bits in order.
    #[test]
    fn blades_of_a_grade_are_the_masks_of_that_many_bits() {
        for n in 0..=11usize {
            let alg = Algebra::diagonal(&"0123456789a"[..n], &vec![1; n]).unwrap();
            for g in 0..=n as u32 + 1 {
                let want: Vec<u32> = (0..1u32 << n).filter(|m| m.count_ones() == g).collect();
                assert_eq!(
                    alg.blades_of_grade(g).collect::<Vec<_>>(),
                    want,
                    "{n}D, {g}"
                );
            }
        }
    }

    #[test]
    fn diagonal_products() {
        let a = pga3d();
        let e = |s: &str| a.parse_blade(s).unwrap().0;
        assert_eq!(*a.blade_product(e("e1"), e("e1")), [(0, 1)]);
        assert_eq!(*a.blade_product(e("e0"), e("e0")), []);
        assert_eq!(*a.blade_product(e("e2"), e("e1")), [(e("e12"), -1)]);
        assert_eq!(*a.blade_product(e("e12"), e("e12")), [(0, -1)]);
    }

    #[test]
    fn null_basis_products() {
        // CGA-style null pair: eo.ei = -1, eo^2 = ei^2 = 0.
        let a = Algebra::new("oi", vec![vec![0, -1], vec![-1, 0]]).unwrap();
        let (o, i) = (1u32, 2u32);
        // eo ei = eo.ei + eo^ei = -1 + eoi
        assert_eq!(*a.blade_product(o, i), [(0, -1), (3, 1)]);
        // ei eo = -1 - eoi
        assert_eq!(*a.blade_product(i, o), [(0, -1), (3, -1)]);
        // (eo^ei)^2 = 1
        assert_eq!(*a.blade_product(3, 3), [(0, 1)]);
    }
}
