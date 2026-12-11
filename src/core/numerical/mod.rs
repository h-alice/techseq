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

//! Provides numeric sequences, statistical reductions, and transformations.
//!
//! [`NumericSequence<T>`] stores numeric observations, while [`statistics`]
//! supplies means, moments, quantiles, and other signal-processing tools.
//!
//! Import [`NumericSequenceExt`] to call the same calculations as methods on any
//! compatible numeric sequence, including borrowed windows.
//!
//! # Examples
//!
//! ```
//! use techseq::core::numerical::{mean, NumericSequence, NumericSequenceExt};
//!
//! let values = NumericSequence::new(vec![1, 2, 3]);
//! assert_eq!(mean(&values), Some(2.0));
//! assert_eq!(values.var(), Some(2.0 / 3.0));
//! ```

#![cfg_attr(
    feature = "technical",
    doc = "\nFor market-specific indicators, see [`crate::technical`]."
)]

pub mod numerical_seq;
pub mod statistics;

pub use numerical_seq::{Numeric, NumericSequence, NumericSequenceExt};
pub use statistics::{
    StatisticsError, TieBreak, argmax, argmax_with_tie, argmin, argmin_with_tie, central_moment,
    diff, ema, exp, lag_diff, ln, log, log_return, max, max_anchor, max_anchor_with_tie, mean,
    mean_absolute_deviation, median, min, min_anchor, min_anchor_with_tie, mode, moment, nth_diff,
    quantile, roc, roi, sd, sma, sum, var,
};
