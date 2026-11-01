//! Defines sequence structure and numerical calculations.
//!
//! [`sequence`] contains the collection contract and vector-backed storage.
//! [`numerical`] adds primitive numeric conversions, an explicit numeric wrapper,
//! and statistical calculations that also work on borrowed sliding windows.
//! [`technical`] adds market-specific indicators through its own extension trait.
//! [`multiple`] separates typed point rows into columns and checks column zips.

pub mod multiple_seq;
pub mod numerical;
pub mod sequence;
pub mod technical;
