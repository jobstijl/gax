//! Blade products on demand against the eager table (ADR-059).
//!
//! Until Phase 14 an [`Algebra`] held the product of every pair of basis blades, built by the
//! Chevalley recursion when it was made. Products are now computed when asked for: in closed
//! form for a diagonal metric, by the same recursion with its results remembered otherwise.
//! The eager builder is kept as the oracle ([`Algebra::eager_table`]), and this test checks
//! every pair of blades of every algebra the repository declares (the standard algebras, the
//! test specs, and every `algebra!` in the tests, benches and examples) against it up to 9D,
//! and above 9D the pairs of blades those algebras compute with: a blade of up to three
//! factors times one of up to two factors or of all but up to two.

use gax_gen::algebra::Algebra;
use gax_gen::spec::AlgebraSpec;
use std::path::{Path, PathBuf};

/// Every file under `dir` with the extension `ext`, build directories skipped.
fn files(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if path.is_dir() {
            if name != "target" && name != ".git" {
                files(&path, ext, out);
            }
        } else if path.extension().is_some_and(|x| x == ext) {
            out.push(path);
        }
    }
}

/// The bodies of the `algebra! { … }` invocations in a Rust source: the text between the
/// braces, with braces inside string literals skipped.
fn declarations(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = src;
    while let Some(at) = rest.find("algebra! {") {
        let body = &rest[at + "algebra! {".len()..];
        let (mut depth, mut in_string, mut escaped, mut end) = (1usize, false, false, None);
        for (i, c) in body.char_indices() {
            if in_string {
                match c {
                    _ if escaped => escaped = false,
                    '\\' => escaped = true,
                    '"' => in_string = false,
                    _ => {}
                }
                continue;
            }
            match c {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else { break };
        out.push(body[..end].to_string());
        rest = &body[end..];
    }
    out
}

/// Every algebra the repository declares, without repeats: `(where, algebra)`.
fn declared() -> Vec<(String, Algebra)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut found: Vec<(String, Algebra)> = Vec::new();
    let mut add = |place: String, alg: Algebra| {
        if !found.iter().any(|(_, a)| *a == alg) {
            found.push((place, alg));
        }
    };
    let mut specs = Vec::new();
    files(&root.join("crates"), "gax", &mut specs);
    files(&root.join("examples"), "gax", &mut specs);
    for path in specs {
        let src = std::fs::read_to_string(&path).expect("read");
        let spec = AlgebraSpec::parse(&src).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        add(path.display().to_string(), spec.algebra);
    }
    let mut sources = Vec::new();
    files(&root.join("crates"), "rs", &mut sources);
    files(&root.join("examples"), "rs", &mut sources);
    for path in sources {
        let src = std::fs::read_to_string(&path).expect("read");
        for body in declarations(&src) {
            // Doc examples and format strings that are not declarations do not parse: skipped.
            if let Ok(spec) = AlgebraSpec::parse(&body) {
                add(format!("{} ({})", path.display(), spec.name), spec.algebra);
            }
        }
    }
    found
}

#[test]
fn products_on_demand_match_the_eager_table() {
    let algebras = declared();
    // The standard algebras, the off-diagonal test metrics and the 7D to 9D test algebras
    // are all among them.
    assert!(algebras.len() >= 40, "found only {}", algebras.len());
    let non_diagonal = algebras.iter().filter(|(_, a)| !a.is_diagonal()).count();
    assert!(non_diagonal >= 4, "found only {non_diagonal} non-diagonal");
    assert!(algebras.iter().any(|(_, a)| a.dim() == 9));
    assert!(algebras.iter().any(|(_, a)| a.dim() == 16));
    assert!(
        algebras
            .iter()
            .any(|(_, a)| a.dim() > 9 && !a.is_diagonal())
    );
    for (place, alg) in &algebras {
        if alg.dim() > 9 {
            // The table is 2ⁿ × 2ⁿ: the recursion alone, on the blades of few factors (its
            // cost grows with the factorial of the left blade's grade) and their complements.
            let dim = alg.dim() as u32;
            let left: Vec<u32> = (0..=3).flat_map(|g| alg.blades_of_grade(g)).collect();
            let right: Vec<u32> = [0, 1, 2, dim - 2, dim - 1, dim]
                .into_iter()
                .flat_map(|g| alg.blades_of_grade(g))
                .collect();
            for &a in &left {
                for &b in &right {
                    assert_eq!(
                        *alg.blade_product(a, b),
                        alg.recursive_product(a, b)[..],
                        "{place}: {} * {}",
                        alg.blade_name(a),
                        alg.blade_name(b)
                    );
                }
            }
            continue;
        }
        let n = alg.blade_count();
        let table = alg.eager_table();
        for a in 0..n {
            for b in 0..n {
                assert_eq!(
                    *alg.blade_product(a as u32, b as u32),
                    table[a * n + b][..],
                    "{place}: {} * {}",
                    alg.blade_name(a as u32),
                    alg.blade_name(b as u32)
                );
            }
        }
    }
}

/// A general metric's products are remembered, and a clone or a second request gives the same
/// terms; a closed-form product owns its one term.
#[test]
fn terms_are_stable() {
    let skew = Algebra::new("abc", vec![vec![1, 2, 0], vec![2, -1, 1], vec![0, 1, 0]]).unwrap();
    let first = skew.blade_product(0b011, 0b110);
    assert!(first.len() > 1);
    assert_eq!(first, skew.blade_product(0b011, 0b110));
    assert_eq!(first, skew.clone().blade_product(0b011, 0b110));
    let r3 = Algebra::diagonal("123", &[1, 1, 1]).unwrap();
    assert_eq!(*r3.blade_product(0b011, 0b110), [(0b101, 1)]);
    assert!(r3.blade_product(0b011, 0b110).iter().eq(&[(0b101, 1)]));
    let pga = Algebra::diagonal("01", &[0, 1]).unwrap();
    assert!(pga.blade_product(0b01, 0b11).is_empty());
}

/// Squares whose product does not fit 64 bits are refused when the algebra is made (a
/// product's coefficient is at most that product).
#[test]
fn overflowing_squares_are_refused() {
    assert!(Algebra::diagonal("1234567", &[1024; 7]).is_err());
    assert!(Algebra::diagonal("123456", &[1024; 6]).is_ok());
}

/// What one product costs on demand against the table (not a check):
/// `cargo test --release -p gax-gen --test on_demand -- --ignored --nocapture`.
#[test]
#[ignore = "timings, for docs/performance.md"]
fn timings() {
    use std::hint::black_box;
    use std::time::Instant;
    let null = {
        let mut metric = vec![vec![0i64; 6]; 6];
        for (i, row) in metric.iter_mut().enumerate().take(4) {
            row[i] = if i == 3 { -1 } else { 1 };
        }
        metric[4][5] = -1;
        metric[5][4] = -1;
        Algebra::new("1234oi", metric).unwrap()
    };
    let diagonal = Algebra::diagonal("123456", &[1, 1, 1, 1, -1, -1]).unwrap();
    for (name, alg) in [("diagonal 6D", &diagonal), ("null basis 6D", &null)] {
        let n = alg.blade_count() as u32;
        let table = alg.eager_table();
        let rounds = 200;
        let mut sum = 0i64;
        let t = Instant::now();
        for _ in 0..rounds {
            for a in 0..n {
                for b in 0..n {
                    for &(m, c) in &alg.blade_product(black_box(a), black_box(b)) {
                        sum += i64::from(m) + c;
                    }
                }
            }
        }
        let on_demand = t.elapsed().as_secs_f64() * 1e9 / f64::from(rounds * n * n);
        let t = Instant::now();
        for _ in 0..rounds {
            for a in 0..n {
                for b in 0..n {
                    for &(m, c) in &table[black_box(a * n + b) as usize] {
                        sum -= i64::from(m) + c;
                    }
                }
            }
        }
        let eager = t.elapsed().as_secs_f64() * 1e9 / f64::from(rounds * n * n);
        assert_eq!(sum, 0);
        println!("timing {name}: {on_demand:.1} ns on demand, {eager:.1} ns from the table");
    }
}
