//! Provides numeric sequences, statistical reductions, and transformations.
//!
//! [`NumericSequence<T>`] stores numeric observations, while [`statistics`]
//! supplies means, moments, quantiles, and other signal-processing tools.
//!
//! Import [`NumericSequenceExt`] to call the same calculations as methods on any
//! compatible numeric sequence, including borrowed windows.
//!
//! # See also
//! For market-specific indicators, check [`super::technical`].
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

pub mod numerical_seq;
pub mod statistics;

pub use numerical_seq::{Numeric, NumericSequence, NumericSequenceExt};
pub use statistics::{
    StatisticsError, central_moment, diff, ema, exp, lag_diff, ln, log, log_return, max, mean,
    mean_absolute_deviation, median, min, mode, moment, nth_diff, quantile, roc, roi, sd, sma, sum,
    var,
};
