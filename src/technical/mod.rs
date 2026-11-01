//! Provides market-specific technical-analysis indicators.
//!
//! General statistical and signal-processing operations belong to
//! [`crate::core::numerical`]. This layer supplies indicators such as [`cmo`] as pure
//! functions and through [`TechnicalSequenceExt`]. It works on numeric containers,
//! arrays, and borrowed windows without requiring time-series or candle types.
//! [`bollinger`] and [`envelopes`] calculate named band rows in canonical
//! `(upper, middle, lower)` order. Separate columns with
//! [`MultiSequenceExt`](crate::MultiSequenceExt) to reuse numerical operations.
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
pub mod envelopes;

pub use bollinger::{BollingerPoint, BollingerSequence, bollinger_bands};
pub use cmo::cmo;
pub use envelopes::{EnvelopePoint, EnvelopeSequence, percentage_envelopes};

use crate::core::numerical::{Numeric, NumericSequenceExt};
use crate::core::sequence::{SequenceError, VecSequence};
use std::{error::Error, fmt};

/// Describes invalid configuration for a technical indicator.
///
/// Period conversion uses the existing [`SequenceError`]. Band widths must be
/// finite and nonnegative; observations themselves retain IEEE arithmetic rather
/// than being rejected. Period validation precedes width validation, even on
/// empty sources. Existing [`cmo`] continues to return `SequenceError` directly.
///
/// # Examples
///
/// ```
/// use techseq::{bollinger_bands, percentage_envelopes, SequenceError, TechnicalError};
///
/// assert_eq!(bollinger_bands(&[1, 2], 0, 2.0),
///     Err(TechnicalError::Sequence(SequenceError::InvalidPeriod)));
/// assert_eq!(percentage_envelopes(&[1, 2], 2, -5.0),
///     Err(TechnicalError::InvalidPercentage));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TechnicalError {
    /// A period is zero, negative, or cannot be converted to `usize`.
    Sequence(SequenceError),
    /// An envelope percentage is negative or nonfinite.
    InvalidPercentage,
    /// A standard-deviation multiplier is negative or nonfinite.
    InvalidMultiplier,
}

impl fmt::Display for TechnicalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequence(error) => fmt::Display::fmt(error, formatter),
            Self::InvalidPercentage => {
                formatter.write_str("envelope percentage must be finite and nonnegative")
            }
            Self::InvalidMultiplier => {
                formatter.write_str("band multiplier must be finite and nonnegative")
            }
        }
    }
}

impl Error for TechnicalError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Sequence(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SequenceError> for TechnicalError {
    fn from(error: SequenceError) -> Self {
        Self::Sequence(error)
    }
}

/// Supplies finance-specific indicators for compatible numeric sequences.
///
/// The blanket implementation includes numeric [`VecSequence<T>`] values,
/// [`NumericSequence<T>`](crate::core::numerical::NumericSequence), standard sequence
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
    /// Calculates SMA-centered percentage envelopes.
    ///
    /// Uses percentage points (`5.0` means 5%) around each complete trailing mean.
    /// Returns owned [`EnvelopeSequence`] rows in `(upper, middle, lower)` order,
    /// starting at source index `period - 1` without padding. Empty input or an
    /// oversized period returns empty. Conversion, signed centers, and nonfinite
    /// data follow [`percentage_envelopes`]; the source remains unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError::Sequence`] for zero, negative, or unrepresentable
    /// periods, then [`TechnicalError::InvalidPercentage`] for negative/nonfinite
    /// percentages. Configuration is checked even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{MultiSequenceExt, Sequence, TechnicalError, TechnicalSequenceExt};
    ///
    /// let (upper, middle, lower) = [100, 120, 140].percentage_envelopes(2, 10.0)?.unzip();
    /// assert_eq!(middle.as_slice(), &[110.0, 130.0]);
    /// assert!((upper.first().unwrap() - 121.0).abs() < 1e-12);
    /// assert_eq!(lower.first(), Some(&99.0));
    /// # Ok::<(), TechnicalError>(())
    /// ```
    fn percentage_envelopes<P: TryInto<usize>>(
        &self,
        period: P,
        percentage: f64,
    ) -> Result<EnvelopeSequence, TechnicalError> {
        percentage_envelopes(self, period, percentage)
    }

    /// Calculates SMA-centered Bollinger bands using population standard deviation.
    ///
    /// Places each complete-window mean between mean plus/minus
    /// `multiplier * sd`. Returns owned [`BollingerSequence`] rows in canonical
    /// `(upper, middle, lower)` order, starting at index `period - 1` without
    /// padding. Empty input or an oversized period returns empty. IEEE arithmetic,
    /// conversion precision, and source preservation follow [`bollinger_bands`].
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError::Sequence`] for zero, negative, or unrepresentable
    /// periods, then [`TechnicalError::InvalidMultiplier`] for negative/nonfinite
    /// multipliers. Configuration is checked even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{MultiSequenceExt, Sequence, TechnicalError, TechnicalSequenceExt};
    ///
    /// let (upper, middle, lower) = [1, 3, 5].bollinger_bands(2, 2.0)?.unzip();
    /// assert_eq!(upper.as_slice(), &[4.0, 6.0]);
    /// assert_eq!(middle.as_slice(), &[2.0, 4.0]);
    /// assert_eq!(lower.as_slice(), &[0.0, 2.0]);
    /// # Ok::<(), TechnicalError>(())
    /// ```
    fn bollinger_bands<P: TryInto<usize>>(
        &self,
        period: P,
        multiplier: f64,
    ) -> Result<BollingerSequence, TechnicalError> {
        bollinger_bands(self, period, multiplier)
    }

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sequence;

    /// Validates periods and widths before empty or oversized data can hide errors.
    #[test]
    fn band_configuration_is_checked_on_every_source_size() {
        let period_error = TechnicalError::Sequence(SequenceError::InvalidPeriod);
        for values in [vec![], vec![1.0], vec![1.0, 3.0]] {
            for period in [0, -1] {
                assert_eq!(bollinger_bands(&values, period, 2.0), Err(period_error));
                assert_eq!(
                    percentage_envelopes(&values, period, 5.0),
                    Err(period_error)
                );
            }
            assert_eq!(bollinger_bands(&values, u128::MAX, 2.0), Err(period_error));
            assert_eq!(
                percentage_envelopes(&values, u128::MAX, 5.0),
                Err(period_error)
            );
            for width in [-1.0, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
                assert_eq!(
                    bollinger_bands(&values, 3, width),
                    Err(TechnicalError::InvalidMultiplier)
                );
                assert_eq!(
                    percentage_envelopes(&values, 3, width),
                    Err(TechnicalError::InvalidPercentage)
                );
            }
            assert_eq!(bollinger_bands(&values, 0, f64::NAN), Err(period_error));
            assert_eq!(
                percentage_envelopes(&values, 0, f64::NAN),
                Err(period_error)
            );
            for period in [3, usize::MAX] {
                assert!(bollinger_bands(&values, period, 2.0).unwrap().is_empty());
                assert!(
                    percentage_envelopes(&values, period, 5.0)
                        .unwrap()
                        .is_empty()
                );
            }
            assert!(bollinger_bands(&values, 1, -0.0).is_ok());
            assert!(percentage_envelopes(&values, 1, -0.0).is_ok());
        }
    }

    /// Preserves the original period error as an inspectable error source.
    #[test]
    fn technical_errors_have_display_and_source() {
        let wrapped = TechnicalError::from(SequenceError::InvalidPeriod);
        assert_eq!(
            wrapped.to_string(),
            SequenceError::InvalidPeriod.to_string()
        );
        assert!(wrapped.source().unwrap().is::<SequenceError>());
        assert_eq!(
            TechnicalError::InvalidMultiplier.to_string(),
            "band multiplier must be finite and nonnegative"
        );
        assert_eq!(
            TechnicalError::InvalidPercentage.to_string(),
            "envelope percentage must be finite and nonnegative"
        );
        assert!(TechnicalError::InvalidMultiplier.source().is_none());
        assert!(TechnicalError::InvalidPercentage.source().is_none());
    }
}
