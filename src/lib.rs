//! RustMat: a small matrix library for a hand-written neural network.

pub mod matrix;

// Re-export, so users can write `use rustmat::Matrix;`
// instead of `use rustmat::matrix::Matrix;`.
pub use matrix::Matrix;
