//! Builds composable technical-analysis sequences from ordinary Rust values.
//!
//! [`Sequence`] supplies eager transformations over finite, contiguous data.
//! [`VecSequence<T>`] owns a vector, while sliding windows borrow slices of their
//! source. [`NumericSequence<T>`] adds an explicit numeric container, and
//! [`NumericSequenceExt`] provides statistics and transforms on compatible sequences.
//! Transformations may change element types or produce nested sequences.
//! [`TechnicalSequenceExt`] adds finance-specific indicators such as [`cmo`]
//! separately from general numerical and signal-processing calculations.
//! [`MultiSequenceExt`] separates point rows into typed columns; [`zip`] and
//! [`zip_as`] combine equal-length columns without silently truncating.
//! [`AnchorSequenceExt`] creates borrowed views with distinct source identity;
//! [`AnchoredSequence::subseq`] selects intervals closed on both sides.
//!
//! # Examples
//!
//! ```
//! use techseq::{mean, NumericSequence, Sequence};
//!
//! let prices = NumericSequence::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
//! let averages = prices.window(5)?.apply(mean);
//! assert_eq!(averages.as_slice(), &[Some(3.0), Some(4.0)]);
//!
//! let differences = prices.window_array::<2>()?.apply(|[a, b]| b - a);
//! assert_eq!(differences.as_slice(), &[1.0; 5]);
//! # Ok::<(), techseq::SequenceError>(())
//! ```
//!
//! Standard iteration also supports handwritten, stateful calculations:
//!
//! ```
//! use techseq::VecSequence;
//!
//! let values = VecSequence::new(vec![1, 2, 3]);
//! let mut total = 0;
//! for value in &values {
//!     total += value;
//! }
//! assert_eq!(total, 6);
//! assert_eq!(values.into_iter().collect::<Vec<_>>(), vec![1, 2, 3]);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod core;
pub mod technical;

pub use crate::core::anchor::{
    Anchor, AnchorBound, AnchorError, AnchorSequenceExt, AnchoredSequence, END_OF_SEQUENCE,
    START_OF_SEQUENCE, SequenceBoundary,
};
pub use crate::core::multiple_seq::{
    ColumnTuple, FieldTuple, MultiPoint, MultiSequenceError, MultiSequenceExt, zip, zip_as,
};
pub use crate::core::numerical::{
    Numeric, NumericSequence, NumericSequenceExt, StatisticsError, TieBreak, argmax,
    argmax_with_tie, argmin, argmin_with_tie, central_moment, diff, ema, exp, lag_diff, ln, log,
    log_return, max, max_anchor, max_anchor_with_tie, mean, mean_absolute_deviation, median, min,
    min_anchor, min_anchor_with_tie, mode, moment, nth_diff, quantile, roc, roi, sd, sma, sum, var,
};
pub use crate::core::sequence::{Sequence, SequenceError, VecSequence};
pub use crate::technical::{
    BollingerPoint, BollingerSequence, EnvelopePoint, EnvelopeSequence, TechnicalError,
    TechnicalSequenceExt, bollinger_bands, cmo, percentage_envelopes,
};
