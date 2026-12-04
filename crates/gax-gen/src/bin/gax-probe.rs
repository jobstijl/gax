//! Measure what the generator costs for one algebra declaration.
//!
//! Usage: `cargo run --release -p gax-gen --bin gax-probe -- <spec.gax> [--wgsl] [--out <file.rs>]`.
//! Prints the time to parse and to emit the module as `algebra!` would (with the WGSL modules
//! for `--wgsl`), the size of the code, the number of impls, the largest product kernels in
//! terms, and the peak memory of the process. `GAX_GEN_PROFILE=1` adds the generator's phases;
//! `--out` writes the module, to compile or to read.
//!
//! This is how the limits of ADR-060 were measured (docs/performance.md, "High dimensions").

use gax_gen::emit::{Config, try_emit};
use gax_gen::spec::AlgebraSpec;
use gax_gen::table::{BinOp, binop_table};
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().filter(|a| !a.starts_with("--")) else {
        eprintln!("usage: gax-probe <spec.gax> [--wgsl] [--out <file.rs>]");
        return ExitCode::FAILURE;
    };
    let wgsl = args.iter().any(|a| a == "--wgsl");
    let out = args
        .iter()
        .position(|a| a == "--out")
        .and_then(|i| args.get(i + 1));
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let t = Instant::now();
    let spec = match AlgebraSpec::parse(&src) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let parse = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let (code, stats) = match try_emit(
        &spec,
        &Config {
            core: "::gax".into(),
            batch: Some(String::new()),
            check_units: None,
            gpu: None,
            bounds: false,
        },
    ) {
        Ok(module) => module,
        Err(e) => {
            eprintln!("{path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let emitted = t.elapsed().as_secs_f64();
    let (p, q, r) = spec.algebra.signature();
    println!(
        "{}: {}D, signature ({p}, {q}, {r}), {} kinds (largest {} coefficients)",
        spec.name,
        spec.algebra.dim(),
        spec.kinds.len(),
        spec.kinds.iter().map(|k| k.layout.len()).max().unwrap_or(0)
    );
    println!("  parse {parse:.3} s, emit {emitted:.3} s");
    println!(
        "  code {:.2} MB, {} lines; {} product impls, {} unary, {} sandwich kernels, {} outermorphisms",
        code.len() as f64 / 1e6,
        code.lines().count(),
        stats.products.len(),
        stats.unary.len(),
        stats.sandwiches.len(),
        stats.outermorphisms.len()
    );
    report_products(&spec, &stats);
    if wgsl {
        let t = Instant::now();
        let module = gax_gen::emit_wgsl::module(&spec, &stats, true);
        println!(
            "  WGSL module {:.2} MB in {:.3} s",
            module.len() as f64 / 1e6,
            t.elapsed().as_secs_f64()
        );
    }
    if let Some(out) = out {
        let module = format!(
            "#[allow(missing_docs, unused_variables, unused_parens, clippy::all, clippy::pedantic)]\npub mod {} {{\n{code}\n}}\n",
            spec.name
        );
        if let Err(e) = std::fs::write(out, module) {
            eprintln!("{out}: {e}");
            return ExitCode::FAILURE;
        }
    }
    // Peak resident memory of this process (Linux).
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(line) = status.lines().find(|l| l.starts_with("VmHWM:"))
    {
        println!("  peak memory {}", line["VmHWM:".len()..].trim());
    }
    ExitCode::SUCCESS
}

/// The largest product kernels, in terms, and how many there are.
fn report_products(spec: &AlgebraSpec, stats: &gax_gen::emit::Stats) {
    let kind = |name: &str| spec.kinds.iter().find(|k| k.name == name).expect("a kind");
    let mut kernels: Vec<(usize, String)> = stats
        .products
        .iter()
        .map(|(op, a, b, c)| {
            let terms = binop_table(
                &spec.algebra,
                *op,
                &kind(a).layout,
                &kind(b).layout,
                &kind(c).layout,
            )
            .len();
            (terms, format!("{a} {} {b} -> {c}", op.names().2))
        })
        .collect();
    kernels.sort_by(|x, y| y.cmp(x));
    let total: usize = kernels.iter().map(|k| k.0).sum();
    println!("  product terms in all: {total}; the largest:");
    for (terms, what) in kernels.iter().take(5) {
        println!("    {terms:>9}  {what}");
    }
    let gp = stats.products.iter().filter(|p| p.0 == BinOp::Gp).count();
    println!("  geometric products: {gp}");
}
