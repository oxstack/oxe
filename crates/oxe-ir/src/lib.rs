#![forbid(unsafe_code)]
//! Bounded, synchronous macro-op pilot. Compilation owns all allocations.
pub mod family;
pub mod graph;
pub mod lower;
pub mod plan;
pub mod reference;
pub mod router;
pub mod adapters {
    pub mod klein;
    pub mod minicpm5;
}
pub use lower::compile_to_tape;
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Graph,
    Contract,
    Coverage,
    Budget,
    Tape(oxe_core::tape::Error),
}
impl From<oxe_core::tape::Error> for Error {
    fn from(e: oxe_core::tape::Error) -> Self {
        Self::Tape(e)
    }
}
mod fixture;
#[cfg(test)]
mod tests;
