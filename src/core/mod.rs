// Copyright 2026 Wayne "h-alice" Hong <admin@halice.art>
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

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

#[cfg(feature = "la")]
pub mod matrix_seq;

/// Validated candle data and field projections.
pub mod candle;
/// Generic UTC-dated sequences and exact clock alignment.
pub mod time;
