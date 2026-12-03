# gax: geometric algebra with extensors, in Rust

`gax` is a geometric algebra library whose types carry *open slots*. A `Point` is a value, a
`Point<(Point,)>` a linear map, and a `Scalar<(Twist, Twist)>` a bilinear form. The products of the
algebra work on all of them, so a plain generic function evaluates values and builds maps alike.
Its design follows [numga](https://github.com/EelcoHoogendoorn/numga)'s extensors, brought into
Rust's type system. It generates code from exact tables and symbolic simplification, aiming at
the speed of hand-written graphics math.

```rust
use gax::pga3d::{Plane, Point};
use gax::Slots;

fn shadow<S: Slots>(light: Point, ground: Plane, p: Point<S>) -> Point<S> {
    (light & p) ^ ground
}

let light = Point::xyz(0.0, 0.0, 10.0);
let ground = Plane::with_normal(Point::direction(0.0, 0.0, 1.0), 0.0);
let s: Point = shadow(light, ground, Point::xyz(1.0, 2.0, 3.0)); // a value
let projection: Point<(Point,)> = shadow(light, ground, Point::slot()); // the map
```

## Documentation

* [Guide](docs/guide.md): extensors as a composition language, in plain terms.
* [Fields](docs/fields.md): one object over many sites (a mesh, a string of beads), sparse field
  maps that couple the sites, their solves and derivatives (feature `std`); with a fixed site
  count, a field is a kind of its own (`Sites<K, N>`) that fills slots.
* [Geometric calculus](docs/calculus.md): the derivative with respect to a multivector (`∇` with
  its divergence, curl and Laplacian, wherever the metric gives a reciprocal frame), exact
  integration over simplices, and meshes of any dimension with their boundary maps.
* [Batch kernels](docs/batch.md): SIMD over slices, with the CPU's best instruction set chosen at
  run time (feature `batch`).
* [Laws](docs/laws.md): the algebraic laws the library satisfies, each proved by a test on
  symbolic coefficients.
* [Numerics](docs/numerics.md): floating-point guarantees per tier, drift and renormalization,
  the edges of exp and log, solvers. Two opt-in features belong here: `deterministic` (the same
  bits on every target and SIMD level) and `check-units` (assert that certified kernels get unit
  versors).
* [Shaders](docs/shaders.md): WGSL modules of the standard algebras (feature `wgsl`), GPU
  layouts (feature `bytemuck`), and traced kernels on the GPU.
* [Design record](docs/design.md): architecture decisions, and the verdict on each design
  hypothesis.
* [Research log](docs/research.md): prior art, and what was taken from it.
* [Performance](docs/performance.md): benchmarks, assembly findings, compile times.
* [TODO](TODO.md): status and open work.

## Workspace

| crate | what |
|---|---|
| [`crates/gax`](crates/gax) | the library: standard algebras (PGA2D/3D, VGA2D/3D, STA, STA2D, CGA2D/3D, STAP, CSTA) behind features, `algebra!`, tracing, runtime-dispatched SIMD batch kernels, WGSL modules |
| [`crates/gax-core`](crates/gax-core) | slot lists, kinds, coefficient traits, binding, solvers, Study-number functions (`no_std`) |
| [`crates/gax-gen`](crates/gax-gen) | generator: exact tables, symbolic polynomials, simplifier, emitter, `gax-regen` |
| [`crates/gax-macros`](crates/gax-macros) | the `algebra!` proc macro |
| [`crates/gax-bench`](crates/gax-bench) | benchmarks against glam, ultraviolet, nalgebra (not published) |
| [`crates/gax-wesl-tests`](crates/gax-wesl-tests) | the WGSL modules through the `wesl` crate: imports, stripping, CPU evaluation of every kernel (not published) |
| [`crates/gax-gpu-tests`](crates/gax-gpu-tests) | every WGSL kernel on a GPU through wgpu (its own crate; lavapipe in CI) |
| [`crates/gax-highdim-tests`](crates/gax-highdim-tests) | 7D to 16D algebras declared with `algebra!`: the closed-form log and exp, plain sandwiches, 7D WGSL; vectors and bivectors above 9D (its own crate) |
| [`examples/traced`](examples/traced) | build-time traced kernels, end to end, with batch forms |
| [`examples/wgpu`](examples/wgpu) | PGA2D motors on the GPU with plain wgpu: instanced shapes and a traced particle kernel shared with the CPU (its own crate) |
| [`examples/warp`](examples/warp) | a neon twin-stick shooter on warping space: gax motors, traced kernels on CPU and GPU, the WGSL modules, synthesized audio (its own crate) |
| [`examples/numga`](examples/numga) | all of numga's examples ported to gax: 105 animations (window, GIF or PNG), each with numga's tests (its own crate) |
| [`examples/asteroids`](examples/asteroids) | a small windowed game on PGA2D motors (its own crate, outside the workspace) |
| [`fuzz`](fuzz) | fuzzing of the algebra declaration parser, the solvers, the tracer and the mesh complexes |

## Development

```sh
cargo test --workspace                                         # tests (default algebras)
cargo test -p gax --features all-algebras,wide,batch           # every algebra, SIMD lanes, batch kernels
cargo run --release -p gax-gen --bin gax-regen                 # regenerate the standard algebras
cargo run --release -p gax-gen --bin gax-regen -- --check      # CI: are they up to date?
RUSTFLAGS="-C target-cpu=native" cargo bench -p gax-bench      # benchmarks
cd examples/asteroids && cargo run --release                    # the game
cargo run --release -p gax --features all-algebras --example hodge_torus   # calculus on meshes
```

The minimum supported Rust version is 1.89, which the `wide` and `batch` features need; without
them gax builds on 1.88 ([ADR-002](docs/design.md#adr-002-msrv-189-edition-2024)). The crates are
not yet published on crates.io.

## AI disclosure

gax was written with an AI model. Its code, tests and documentation were written by Claude
(Anthropic), working in Claude Code under the direction of the author, who set the goals, made
the design decisions and decided what to keep; every commit carries a `Co-Authored-By: Claude`
line. The library's claims rest on checks rather than on trust: the algebraic laws are proved on
symbolic coefficients ([laws](docs/laws.md)), every generated kernel is verified symbolically,
the numerics are measured ([numerics](docs/numerics.md)), and CI runs all of it.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT)
at your option. Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this crate by you, as defined in the Apache-2.0 license, shall be dual licensed as
above, without any additional terms or conditions.
