//! Provides market-specific technical-analysis indicators.
//!
//! General statistical and signal-processing operations belong to
//! [`super::numerical`]. This layer supplies indicators such as [`cmo`] as pure
//! functions and through [`TechnicalSequenceExt`]. It works on numeric containers,
//! arrays, and borrowed windows without requiring time-series or candle types.
//! [`bollinger`] supplies point and sequence data types for future band outputs.
//!
//! # Examples
//!
//! ```
//! use techseq::{Sequence, TechnicalSequenceExt};
//!
//! assert_eq!([1, 2, 4, 3, 5].cmo(3)?.as_slice(), &[50.0, 60.0]);
//! # Ok::<(), techseq::SequenceError>(())
//! ```

pub mod bollinger;
mod cmo;

pub use bollinger::{BollingerPoint, BollingerSequence};
pub use cmo::cmo;

use super::numerical::{Numeric, NumericSequenceExt};
use super::sequence::{SequenceError, VecSequence};

/// Supplies finance-specific indicators for compatible numeric sequences.
///
/// The blanket implementation includes numeric [`VecSequence<T>`] values,
/// [`NumericSequence<T>`](super::numerical::NumericSequence), standard sequence
/// adapters, and borrowed windows. General numerical methods remain on
/// [`NumericSequenceExt`]; technical methods delegate to their pure functions.
///
/// # Examples
///
/// ```
/// use techseq::{NumericSequence, Sequence, TechnicalSequenceExt};
///
/// let prices = NumericSequence::new(vec![1, 2, 4, 3, 5]);
/// assert_eq!(prices.cmo(3)?.as_slice(), &[50.0, 60.0]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub trait TechnicalSequenceExt: NumericSequenceExt
where
    Self::Element: Numeric,
{
    /// Calculates Chande momentum over a positive number of price changes.
    ///
    /// A period of `p` requires `p + 1` prices and returns owned `f64` results
    /// starting at source index `p`, with no padding. Flat windows return zero;
    /// NaN propagates before gain/loss filtering. Empty or exhausted input returns
    /// empty. Conversion, nonfinite arithmetic, and reference differences follow
    /// [`cmo`]. The source is borrowed and unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] for zero, negative, or
    /// unrepresentable periods, even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, SequenceError, TechnicalSequenceExt};
    ///
    /// assert_eq!([1, 2, 4, 3, 5].cmo(3)?.as_slice(), &[50.0, 60.0]);
    /// assert_eq!([7, 7, 7].cmo(2)?.as_slice(), &[0.0]);
    /// # Ok::<(), SequenceError>(())
    /// ```
    fn cmo<P: TryInto<usize>>(&self, period: P) -> Result<VecSequence<f64>, SequenceError> {
        cmo(self, period)
    }
}

impl<S> TechnicalSequenceExt for S
where
    S: NumericSequenceExt + ?Sized,
    S::Element: Numeric,
{
}
