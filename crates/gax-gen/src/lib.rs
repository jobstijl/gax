//! Generator library for `gax`.
//!
//! Turns an algebra description into exact operation tables, typed subspaces and Rust
//! source. It is used by the `algebra!` proc macro, by build-time tracing, and by the tool
//! that regenerates the standard algebras shipped in the `gax` crate.

pub mod adjoints;
pub mod algebra;
pub mod bounds;
pub mod cse;
pub mod emit;
pub mod emit_homs;
pub mod emit_incl;
pub mod emit_laws;
mod emit_matrix;
pub mod emit_outer;
pub mod emit_values;
pub mod emit_wgsl;
pub mod groebner;
pub mod kernel;
pub mod modp;
pub mod par;
pub mod poly;
pub mod representation;
pub mod schemes;
pub mod slp;
pub mod spec;
pub mod split;
pub mod standard;
pub mod sym;
pub mod symbolic;
pub mod table;
pub mod trace;
