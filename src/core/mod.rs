//! Defines sequence structure and numerical calculations.
//!
//! [`sequence`] contains the collection contract and vector-backed storage.
//! [`numerical`] adds primitive numeric conversions, an explicit numeric wrapper,
//! and statistical calculations that also work on borrowed sliding windows.
//! [`multiple_seq`] separates typed point rows into columns and checks column zips.
//! [`anchor`] adds opt-in source identity and closed subsequence selection without
//! changing sequence storage. Numerical location helpers build on that layer.

#![cfg_attr(
    feature = "technical",
    doc = "[`crate::technical`] adds market-specific indicators through its own extension trait."
)]

pub mod anchor;
pub mod multiple_seq;
pub mod numerical;
pub mod sequence;

/// Validated candle data and field projections.
pub mod candle;
/// Generic UTC-dated sequences and exact clock alignment.
pub mod time;
