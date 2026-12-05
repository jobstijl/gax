//! The invariants of a simplicial complex, shared by `tests/meshes.rs` and the `mesh_complex`
//! fuzz target: built from any list of top simplices, `Topology::new` returns an error
//! or a topology whose boundary maps compose to zero, whose faces are its own, and whose Betti
//! numbers and Euler characteristic agree (Euler–Poincaré); whose facets sum to its boundary
//! maps; whose boundary and interior split its simplices; whose coherent winding is oriented;
//! whose cycles are a basis of the first homology; and whose subset of everything, pieces,
//! corners off each sub-simplex, cone, products with paths and border are what numga's
//! operators promise ([`Between`]).

use gax::Coef;
use gax::fp::Fp;
use gax::mesh::{MeshError, Topology};
use gax::pga3d::Scalar;
use std::collections::BTreeMap;

type S = Scalar<(), f64>;

/// Check every invariant of the topology of `vertices` vertices and `top` simplices, or that its
/// construction failed for a reason that holds.
pub fn check<const N: usize>(vertices: usize, top: &[[usize; N]])
where
    Topology<N>: Between,
{
    let topology = match Topology::new(vertices, top) {
        Ok(c) => c,
        Err(MeshError::VertexOutOfRange {
            simplex, vertex, ..
        }) => {
            assert!(top[simplex].contains(&vertex) && vertex >= vertices);
            return;
        }
        Err(MeshError::RepeatedVertex { simplex, vertex }) => {
            assert!(top[simplex].iter().filter(|&&v| v == vertex).count() > 1);
            return;
        }
        Err(MeshError::DuplicateSimplex { first, second }) => {
            let (mut a, mut b) = (top[first], top[second]);
            a.sort_unstable();
            b.sort_unstable();
            assert!(first != second && a == b);
            return;
        }
    };
    assert_eq!(topology.len(0), vertices);
    assert_eq!(topology.len(N - 1), top.len());
    for k in 1..N {
        for i in 0..topology.len(k) {
            let s = topology.simplex(k, i);
            for (j, &(face, _)) in topology.faces(k, i).iter().enumerate() {
                // The face opposite vertex j holds the other vertices.
                let f = topology.simplex(k - 1, face);
                assert!(s.iter().enumerate().all(|(m, v)| m == j || f.contains(v)));
            }
        }
    }
    closes(&topology);
    let betti = topology.betti_numbers();
    let alternating: i64 = betti
        .iter()
        .enumerate()
        .map(|(k, &b)| if k % 2 == 0 { b as i64 } else { -(b as i64) })
        .sum();
    assert_eq!(alternating, topology.euler_characteristic());

    for n in 1..N {
        let summed = topology.facets(n).assemble(|_, _| S::new(1.0));
        assert_eq!(
            sums(&summed),
            sums(&topology.d::<S>(n - 1)),
            "facets({n}) is d({})",
            n - 1
        );
    }
    if N >= 2 {
        for k in 0..=N - 2 {
            let (outside, inside) = (topology.exterior(k), topology.interior(k));
            assert_eq!(outside.len() + inside.len(), topology.len(k));
        }
    }
    match topology.coherent() {
        Some(wound) => {
            assert!(wound.is_oriented());
            for k in 0..N {
                let sorted = |t: &Topology<N>, i: usize| {
                    let mut s = t.simplex(k, i).to_vec();
                    s.sort_unstable();
                    s
                };
                assert!((0..topology.len(k)).all(|i| sorted(&wound, i) == sorted(&topology, i)));
            }
            if topology.is_oriented() {
                assert_eq!(wound, topology);
            }
        }
        None => assert!(!topology.is_oriented()),
    }
    if N >= 2 {
        let cycles = topology.cycles();
        assert_eq!(cycles.len(), betti[1], "a cycle per class of H₁");
        let circulation = topology.circulation::<S>(&cycles);
        // Each cycle is closed: its boundary, the circulation's image under d(0)ᵀ, is nothing.
        let closed = &circulation * &topology.d::<S>(0);
        assert!(
            sums(&closed).values().all(|&x| x == 0.0),
            "a cycle is closed"
        );
        // And independent of the others modulo the boundaries of the triangles.
        let mut rows: Vec<BTreeMap<usize, Fp>> = Vec::new();
        if N >= 3 {
            rows.extend(chains(&topology.d::<S>(1)));
        }
        let boundaries = rank(rows.clone());
        rows.extend(chains(&circulation));
        assert_eq!(
            rank(rows),
            boundaries + cycles.len(),
            "the cycles are independent"
        );
    }
    parts(&topology, betti[0]);
    topology.check_between();
}

/// numga's operators within one dimension, on a complex with `b0` pieces joined by edges:
/// `subset`, `components` and `off`.
fn parts<const N: usize>(topology: &Topology<N>, b0: usize) {
    // All the top simplices, chosen in order, are the complex.
    let all: Vec<usize> = (0..topology.len(N - 1)).collect();
    assert_eq!(topology.subset::<N>(&all), *topology);
    // The pieces across facets are numbered in the order met, and each piece joined by edges
    // (b₀ counts those, and the vertices in no simplex) holds at least one.
    let pieces = topology.components();
    let mut count = 0;
    for &p in &pieces {
        assert!(p <= count, "the pieces are numbered in order");
        count = count.max(p + 1);
    }
    assert_eq!(pieces.len(), all.len());
    if N >= 2 {
        assert!(count as i64 >= b0 as i64 - idle(topology));
        // Each side of a facet between two top simplices: the simplex holds the facet and
        // the vertex across, and induces `+1` on it (the first) or `−1` (the second). In an
        // oriented complex every facet off the boundary has its two sides (but a vertex in no
        // edge of a path, which is off the boundary too).
        let sides = topology.sides();
        for side in &sides {
            for (i, sign) in [(0, 1), (1, -1)] {
                let s = side.simplices[i];
                let at = topology
                    .faces(N - 1, s)
                    .iter()
                    .position(|&f| f == (side.facet, sign));
                let at = at.expect("the facet, with this sign, of the simplex beside it");
                assert_eq!(topology.simplex(N - 1, s)[at], side.across[i]);
            }
        }
        assert!(sides.windows(2).all(|w| w[0].facet < w[1].facet));
        if topology.is_oriented() {
            let facets: Vec<usize> = sides.iter().map(|s| s.facet).collect();
            let (mut inside, used) = (topology.interior(N - 2), topology.coface_counts(N - 2));
            inside.retain(|&f| used[f] > 0);
            assert_eq!(facets, inside);
        }
    }
    // The corners on and off each sub-simplex of a top simplex are its corners.
    for m in 0..N - 1 {
        let (on, off) = (gax::mesh::corners(N - 1, m), topology.off(N - 1, m));
        let below = topology.incidence(N - 1, m);
        assert_eq!(off.len(), N - 1 - m);
        for (r, simplex) in topology.simplices(N - 1).enumerate() {
            for (j, on) in on.iter().enumerate() {
                let mut both: Vec<usize> = on.iter().map(|&c| simplex[c]).collect();
                if m > 0 {
                    let mut stored = both.clone();
                    stored.sort_unstable();
                    assert_eq!(topology.simplex(m, below.site(r, j)), stored);
                }
                both.extend(off.iter().map(|o| o.site(r, j)));
                both.sort_unstable();
                let mut corners = simplex.to_vec();
                corners.sort_unstable();
                assert_eq!(both, corners);
            }
        }
    }
}

/// `d(k+1) ∘ d(k) = 0` in every dimension.
fn closes<const N: usize>(topology: &Topology<N>) {
    for k in 0..N.saturating_sub(2) {
        let dd = &topology.d::<S>(k + 1) * &topology.d::<S>(k);
        assert!(
            dd.couplings().all(|(_, _, c)| c.s() == 0.0),
            "d({}) ∘ d({k}) ≠ 0",
            k + 1
        );
    }
}

/// The number of vertices in no top simplex.
fn idle<const N: usize>(t: &Topology<N>) -> i64 {
    let mut used = vec![false; t.len(0)];
    for &v in t.simplices(N - 1).flatten() {
        used[v] = true;
    }
    used.iter().filter(|&&u| !u).count() as i64
}

/// The Euler characteristic without the vertices in no top simplex (numga's).
fn euler<const N: usize>(t: &Topology<N>) -> i64 {
    t.euler_characteristic() - idle(t)
}

/// The sign of the permutation that sorts `v`.
fn parity(v: &[usize]) -> f64 {
    let pairs = (0..v.len()).flat_map(|i| (i + 1..v.len()).map(move |j| (i, j)));
    if pairs.filter(|&(i, j)| v[i] > v[j]).count() % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// What the operators between dimensions keep, for the complexes that have them: the cone and
/// the product with a path a dimension up (from edges to tetrahedra), the border a dimension
/// down (from triangles to 4-simplices).
pub trait Between {
    /// Check the cone, the products and the border of this complex.
    fn check_between(&self);
}

/// The cone and the products of a complex of `$n`-vertex simplices: boundary maps that compose
/// to zero, the counts of simplices, orientation and pseudomanifoldness kept, and the Euler
/// characteristics of a cone (a point's) and of a product (the product of the two).
macro_rules! up {
    ($t:expr, $n:literal) => {{
        let t: &Topology<$n> = $t;
        let cone = t.cone();
        closes(&cone);
        assert_eq!(cone.len($n), t.len($n - 1));
        assert_eq!(cone.is_pseudomanifold(), t.is_pseudomanifold());
        assert!(cone.is_oriented() || !t.is_oriented());
        assert_eq!(euler(&cone), i64::from(t.len($n - 1) > 0));
        for path in [Topology::chains(&[2, 1, 2]), Topology::loops(&[3])] {
            let product = t.product(&path);
            closes(&product);
            assert_eq!(product.len(0), t.len(0) * path.len(0));
            assert_eq!(product.len($n), t.len($n - 1) * path.len(1) * $n);
            assert!(product.is_pseudomanifold() || !t.is_pseudomanifold());
            assert!(product.is_oriented() || !t.is_oriented());
            assert_eq!(euler(&product), euler(t) * euler(&path));
        }
    }};
}

/// The border of a complex of `$m`-vertex simplices: the boundary facets, each once and run as
/// its one top simplex induces (its sign in `d`), closed where the complex is a pseudomanifold.
macro_rules! down {
    ($t:expr, $m:literal) => {{
        let t: &Topology<$m> = $t;
        let border = t.border();
        closes(&border);
        assert_eq!(border.len(0), t.len(0));
        let induced = sums(&t.d::<S>($m - 2));
        let mut facets = Vec::new();
        for side in border.simplices($m - 2) {
            let mut sorted = side.to_vec();
            sorted.sort_unstable();
            let facet = t.index_of($m - 2, &sorted).expect("a facet of the complex");
            let mut signs = induced.iter().filter(|&(&(_, c), _)| c == facet);
            assert_eq!(signs.next().map(|(_, &x)| x), Some(parity(side)));
            assert!(signs.next().is_none());
            facets.push(facet);
        }
        facets.sort_unstable();
        assert_eq!(facets, t.boundary());
        assert!(border.boundary().is_empty() || !t.is_pseudomanifold());
    }};
}

impl Between for Topology<2> {
    fn check_between(&self) {
        up!(self, 2);
    }
}

impl Between for Topology<3> {
    fn check_between(&self) {
        up!(self, 3);
        down!(self, 3);
    }
}

impl Between for Topology<4> {
    fn check_between(&self) {
        up!(self, 4);
        down!(self, 4);
    }
}

impl Between for Topology<5> {
    fn check_between(&self) {
        down!(self, 5);
    }
}

/// A map's couplings, repeated ones added.
fn sums(m: &gax::field::SparseMap<S>) -> BTreeMap<(usize, usize), f64> {
    let mut out = BTreeMap::new();
    for (r, c, x) in m.couplings() {
        *out.entry((r, c)).or_insert(0.0) += x.s();
    }
    out.retain(|_, x| *x != 0.0);
    out
}

/// A map's rows as chains over `ℤ/p`.
fn chains(m: &gax::field::SparseMap<S>) -> Vec<BTreeMap<usize, Fp>> {
    let mut rows = vec![BTreeMap::new(); m.shape().0];
    for (r, c, x) in m.couplings() {
        let entry = rows[r].entry(c).or_insert(Fp::zero());
        *entry = *entry + Fp::from_i64(x.s() as i64);
    }
    rows
}

/// The rank of chains over `ℤ/p`, by elimination.
fn rank(rows: Vec<BTreeMap<usize, Fp>>) -> usize {
    let mut pivots: BTreeMap<usize, BTreeMap<usize, Fp>> = BTreeMap::new();
    for mut row in rows {
        row.retain(|_, x| *x != Fp::zero());
        while let Some((&lead, &x)) = row.iter().next() {
            let Some(pivot) = pivots.get(&lead) else {
                pivots.insert(lead, row);
                break;
            };
            let factor = x / pivot[&lead];
            for (&c, &y) in pivot {
                let entry = row.entry(c).or_insert(Fp::zero());
                *entry = *entry - factor * y;
            }
            row.retain(|_, x| *x != Fp::zero());
        }
    }
    pivots.len()
}
