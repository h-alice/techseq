//! Defines sequence structure and numerical calculations.
//!
//! [`sequence`] contains the collection contract and vector-backed storage.
//! [`numerical`] adds primitive numeric conversions, an explicit numeric wrapper,
//! and statistical calculations that also work on borrowed sliding windows.

pub mod numerical;
pub mod sequence;
