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

//! Provides market-specific technical-analysis indicators.
//! For explanation of individual indicator, check the docstring of source code.
//!
//! General statistical and signal-processing operations belong to
//! [`crate::core::numerical`].
//!
//! This layer supplies indicators such as [`cmo()`] as pure
//! functions and through [`TechnicalSequenceExt`]. It works on numeric containers,
//! arrays, and borrowed windows without requiring time-series or candle types.
//!
//! [`bollinger`] and [`envelopes`] calculate named band rows in canonical
//! `(upper, middle, lower)` order. Separate columns with
//! [`MultiSequenceExt`](crate::MultiSequenceExt) to reuse numerical operations.
//!
//! [`smoothing`] distinguishes bounded geometric weights from recursive EMA/RMA.
//!
//! [`oscillators`] supplies HLC stochastic, Wilder RSI and TSI.
//!
//! [`macd`] supplies MACD/PPO and [`ulcer`] measures downside dispersion.
//!
//! [`mod@aroon`] uses native-type extremum locations, while [`mcginley`] provides
//! SMA-seeded adaptive centers and state-bearing rows.
//!
//! [`scale`] estimates sorted-half Cauchy scale.
//!
//! [`bars`] adds OHLCV calculations and dated candle methods.
//!
//! [`obv`] tracks cumulative volume by close direction.
//!
//! [`events`] records observation and confirmation locations.
//!
//! # Examples
//!
//! ```
//! use techseq::{Sequence, TechnicalSequenceExt};
//!
//! assert_eq!([1, 2, 4, 3, 5].cmo(3)?.as_slice(), &[50.0, 60.0]);
//! # Ok::<(), techseq::SequenceError>(())
//! ```

pub mod aroon;
pub mod bars;
mod candle_indicators;
pub mod events;
pub use bars::*;
pub use events::*;
pub mod bollinger;
mod cmo;
pub mod envelopes;
pub mod macd;
pub mod mcginley;
pub mod obv;
pub mod oscillators;
mod points;
pub mod scale;
pub mod smoothing;
pub mod ulcer;

pub use aroon::{aroon, aroon_down, aroon_up};
pub use macd::{MacdColumns, macd_line, ppo};
pub use mcginley::{
    mcginley_bands, mcginley_bands_with_spread, mcginley_cci, mcginley_cci_with_spread,
    mcginley_dynamic, mcginley_envelopes, mcginley_macd, mcginley_step,
};
pub use obv::on_balance_volume;
pub use oscillators::{stochastic, tsi, tsi_with_models, wilder_rsi};
pub use points::*;
pub use scale::{cauchy_iqr_scale, rolling_cauchy_iqr_scale};
pub use smoothing::{CenterModel, FiniteWeighting, finite_weighted_average, moving_center, rma};
pub use ulcer::{rolling_ulcer_index, ulcer_index};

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
/// empty sources. Existing [`cmo()`] continues to return `SequenceError` directly.
/// Additional variants identify unequal columns, algorithm-specific minimum
/// periods, invalid center weighting, fast/slow ordering and CCI constants.
/// Multi-period indicators validate both periods before model configuration;
/// multi-column indicators validate configuration before checking shape.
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
    /// Input columns have different lengths.
    Columns(crate::MultiSequenceError),
    /// A positive period is below the algorithm's required minimum.
    InsufficientPeriod {
        /// The smallest supported number of observations.
        minimum: usize,
        /// The supplied positive period.
        actual: usize,
    },
    /// Personalized weighting parameters or the derived alpha are invalid.
    InvalidWeighting,
    /// The fast period is not strictly smaller than the slow period.
    InvalidPeriodOrder,
    /// A CCI constant is not finite and strictly positive.
    InvalidCciConstant,
    /// A dated indicator result could not be attached to its clock.
    Time(crate::TimeError),
    /// SAR acceleration settings violate the documented range.
    InvalidAcceleration,
    /// An observation or a stateful update is nonfinite.
    NonFiniteCalculation {
        /// The source index, or zero for a standalone update.
        index: usize,
    },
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
            Self::Columns(error) => fmt::Display::fmt(error, formatter),
            Self::InsufficientPeriod { minimum, actual } => write!(formatter, "period {actual} must be at least {minimum}"),
            Self::InvalidWeighting => formatter.write_str("weighting requires finite parameters, a finite nonzero denominator, and alpha between zero and one"),
            Self::InvalidPeriodOrder => formatter.write_str("fast period must be smaller than slow period"),
            Self::Time(error) => fmt::Display::fmt(error, formatter),
            Self::InvalidAcceleration => formatter.write_str("invalid SAR acceleration settings"),
            Self::NonFiniteCalculation { index } => write!(formatter, "nonfinite indicator calculation at index {index}"),
            Self::InvalidCciConstant => formatter.write_str("CCI constant must be finite and positive"),
        }
    }
}

impl Error for TechnicalError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Sequence(error) => Some(error),
            Self::Columns(error) => Some(error),
            Self::Time(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SequenceError> for TechnicalError {
    fn from(error: SequenceError) -> Self {
        Self::Sequence(error)
    }
}

impl From<crate::MultiSequenceError> for TechnicalError {
    fn from(error: crate::MultiSequenceError) -> Self {
        Self::Columns(error)
    }
}

fn minimum_period<P: TryInto<usize>>(period: P, minimum: usize) -> Result<usize, TechnicalError> {
    let actual = crate::core::sequence::validate_period(period)?;
    if actual < minimum {
        return Err(TechnicalError::InsufficientPeriod { minimum, actual });
    }
    Ok(actual)
}

fn equal_lengths(lengths: &[usize]) -> Result<(), TechnicalError> {
    let expected = lengths[0];
    for (column, &actual) in lengths.iter().enumerate().skip(1) {
        if actual != expected {
            return Err(crate::MultiSequenceError::LengthMismatch {
                column,
                expected,
                actual,
            }
            .into());
        }
    }
    Ok(())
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
    /// Calculates bounded geometric window averages.
    ///
    /// Recomputes normalized finite-window weights; alpha endpoints, compact offsets, conversion and IEEE behavior follow [`finite_weighted_average`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`finite_weighted_average`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].finite_weighted_average(2, FiniteWeighting::Smoothed)?;
    /// assert_eq!(out.len(), 2);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn finite_weighted_average<P: TryInto<usize>>(
        &self,
        period: P,
        weighting: FiniteWeighting,
    ) -> Result<VecSequence<f64>, TechnicalError> {
        finite_weighted_average(self, period, weighting)
    }

    /// Calculates centers using an explicit smoothing model.
    ///
    /// Selects complete-window or SMA-seeded recursive centers; every model starts at period-1. State and precision follow [`moving_center`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`moving_center`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].moving_center(2, CenterModel::Sma)?;
    /// assert_eq!(out.as_slice(), &[2.0, 4.0]);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn moving_center<P: TryInto<usize>>(
        &self,
        period: P,
        model: CenterModel,
    ) -> Result<VecSequence<f64>, TechnicalError> {
        moving_center(self, period, model)
    }

    /// Calculates SMA-seeded Wilder smoothing.
    ///
    /// Carries alpha 1/period state after the first complete-window mean. Compact output and nonfinite propagation follow [`rma`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError`] for the invalid periods/configuration documented by
    /// [`rma`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].rma(2)?;
    /// assert_eq!(out.as_slice(), &[2.0, 3.5]);
    /// # Ok::<(), techseq::SequenceError>(())
    /// ```
    fn rma<P: TryInto<usize>>(&self, period: P) -> Result<VecSequence<f64>, SequenceError> {
        rma(self, period)
    }

    /// Calculates last-tied maximum recency.
    ///
    /// Treats period as observation count and normalizes native-type positions by period-1. Window NaNs propagate as described by [`aroon_up`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`aroon_up`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].aroon_up(2)?;
    /// assert_eq!(out.as_slice(), &[100.0,100.0]);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn aroon_up<P: TryInto<usize>>(&self, period: P) -> Result<VecSequence<f64>, TechnicalError> {
        aroon_up(self, period)
    }

    /// Calculates last-tied minimum recency.
    ///
    /// Uses native extrema and p-observation windows; ties, NaNs and compact offsets follow [`aroon_down`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`aroon_down`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].aroon_down(2)?;
    /// assert_eq!(out.as_slice(), &[0.0,0.0]);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn aroon_down<P: TryInto<usize>>(&self, period: P) -> Result<VecSequence<f64>, TechnicalError> {
        aroon_down(self, period)
    }

    /// Calculates Wilder RSI over price changes.
    ///
    /// Uses SMA-seeded gain/loss RMA, counting p changes and retaining zeros for opposite moves. Flat windows and state follow [`wilder_rsi`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError`] for the invalid periods/configuration documented by
    /// [`wilder_rsi`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].wilder_rsi(2)?;
    /// assert_eq!(out.as_slice(), &[100.0]);
    /// # Ok::<(), techseq::SequenceError>(())
    /// ```
    fn wilder_rsi<P: TryInto<usize>>(&self, period: P) -> Result<VecSequence<f64>, SequenceError> {
        wilder_rsi(self, period)
    }

    /// Calculates fresh SMA-seeded McGinley centers.
    ///
    /// Returns compact centers from the first complete-window mean, with explicit zero-state fallback. Continuation and IEEE behavior follow [`mcginley_dynamic`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError`] for the invalid periods/configuration documented by
    /// [`mcginley_dynamic`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].mcginley_dynamic(2)?;
    /// assert_eq!(out.first(), Some(&2.0));
    /// # Ok::<(), techseq::SequenceError>(())
    /// ```
    fn mcginley_dynamic<P: TryInto<usize>>(
        &self,
        period: P,
    ) -> Result<VecSequence<f64>, SequenceError> {
        mcginley_dynamic(self, period)
    }

    /// Calculates McGinley CCI with mean absolute deviation.
    ///
    /// Returns ordered (cci,center) rows from original-window mean AD and independently evolving centers. Zero dispersion and offsets follow [`mcginley_cci`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`mcginley_cci`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].mcginley_cci(2, 0.5)?;
    /// assert_eq!(out.first().unwrap().cci, 2.0);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn mcginley_cci<P: TryInto<usize>>(
        &self,
        period: P,
        constant: f64,
    ) -> Result<McGinleyCciSequence, TechnicalError> {
        mcginley_cci(self, period, constant)
    }

    /// Calculates McGinley CCI with custom window dispersion.
    ///
    /// Calls a mutable callback once per converted window, in order. Row alignment, IEEE arithmetic and uncaught callback panics follow [`mcginley_cci_with_spread`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`mcginley_cci_with_spread`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Panics
    ///
    /// Propagates a panic raised by the caller-provided spread callback.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].mcginley_cci_with_spread(2, 1.0, |_| 2.0)?;
    /// assert_eq!(out.first().unwrap().cci, 0.5);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn mcginley_cci_with_spread<P: TryInto<usize>, F: FnMut(&[f64]) -> f64>(
        &self,
        period: P,
        constant: f64,
        spread: F,
    ) -> Result<McGinleyCciSequence, TechnicalError> {
        mcginley_cci_with_spread(self, period, constant, spread)
    }

    /// Calculates population-SD McGinley bands.
    ///
    /// Returns canonical (upper,middle,lower) rows around fresh centers. Width units, nonfinite values and compact offsets follow [`mcginley_bands`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`mcginley_bands`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].mcginley_bands(2, 2.0)?;
    /// assert_eq!(out.first().unwrap().upper, 4.0);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn mcginley_bands<P: TryInto<usize>>(
        &self,
        period: P,
        multiplier: f64,
    ) -> Result<McGinleyBandSequence, TechnicalError> {
        mcginley_bands(self, period, multiplier)
    }

    /// Calculates McGinley bands with custom dispersion.
    ///
    /// Calls the callback once per converted price window without validating its result. Canonical rows and uncaught callback panics follow [`mcginley_bands_with_spread`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`mcginley_bands_with_spread`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Panics
    ///
    /// Propagates a panic raised by the caller-provided spread callback.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].mcginley_bands_with_spread(2, 2.0, |_| 0.5)?;
    /// assert_eq!(out.first().unwrap().upper, 3.0);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn mcginley_bands_with_spread<P: TryInto<usize>, F: FnMut(&[f64]) -> f64>(
        &self,
        period: P,
        multiplier: f64,
        spread: F,
    ) -> Result<McGinleyBandSequence, TechnicalError> {
        mcginley_bands_with_spread(self, period, multiplier, spread)
    }

    /// Calculates percentage envelopes around McGinley centers.
    ///
    /// Uses percentage points and canonical (upper,middle,lower) rows. Compact output, signed centers and IEEE state follow [`mcginley_envelopes`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`mcginley_envelopes`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].mcginley_envelopes(2, 10.0)?;
    /// assert_eq!(out.first().unwrap().middle, 2.0);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn mcginley_envelopes<P: TryInto<usize>>(
        &self,
        period: P,
        percentage: f64,
    ) -> Result<McGinleyEnvelopeSequence, TechnicalError> {
        mcginley_envelopes(self, period, percentage)
    }

    /// Calculates independently seeded McGinley MACD rows.
    ///
    /// Aligns separate fast/slow SMA seeds by source endpoint. Returned center fields represent state, not signal/histogram; see [`mcginley_macd`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`mcginley_macd`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].mcginley_macd(1, 2)?;
    /// assert_eq!(out.len(), 2);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn mcginley_macd<P: TryInto<usize>, Q: TryInto<usize>>(
        &self,
        fast: P,
        slow: Q,
    ) -> Result<McGinleyMacdSequence, TechnicalError> {
        mcginley_macd(self, fast, slow)
    }

    /// Calculates the MACD signal and its aligned DIF line.
    ///
    /// Returns the signal first and the fast-minus-slow difference second.
    /// Both columns start at the signal's first complete source endpoint.
    ///
    /// # Errors
    ///
    /// Periods, fast/slow ordering and center models follow [`macd_line`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{CenterModel::Sma, TechnicalSequenceExt, Sequence};
    /// let (signal, dif) = [1, 3, 2, 8].macd_line(1, 2, 2, Sma, Sma, Sma)?;
    /// assert_eq!(signal.as_slice(), &[0.25, 1.25]);
    /// assert_eq!(dif.as_slice(), &[-0.5, 3.0]);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn macd_line<P: TryInto<usize>, Q: TryInto<usize>, R: TryInto<usize>>(
        &self,
        fast: P,
        slow: Q,
        signal: R,
        fast_model: CenterModel,
        slow_model: CenterModel,
        signal_model: CenterModel,
    ) -> Result<MacdColumns, TechnicalError> {
        macd_line(
            self,
            fast,
            slow,
            signal,
            fast_model,
            slow_model,
            signal_model,
        )
    }

    /// Measures the RMS percentage drawdown from prefix highs.
    ///
    /// The result is in percentage points. Empty input returns None.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::TechnicalSequenceExt;
    /// assert_eq!([1, 2, 3].ulcer_index(), Some(0.0));
    /// ```
    fn ulcer_index(&self) -> Option<f64> {
        ulcer_index(self)
    }

    /// Measures Ulcer Index in each complete trailing window.
    ///
    /// Each window starts a fresh running high. The first output belongs to
    /// source index period minus one.
    ///
    /// # Errors
    ///
    /// An invalid positive integer period returns [`SequenceError::InvalidPeriod`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TechnicalSequenceExt};
    /// assert_eq!([1, 2, 3].rolling_ulcer_index(2)?.as_slice(), &[0.0, 0.0]);
    /// # Ok::<(), techseq::SequenceError>(())
    /// ```
    fn rolling_ulcer_index<P: TryInto<usize>>(
        &self,
        period: P,
    ) -> Result<VecSequence<f64>, SequenceError> {
        rolling_ulcer_index(self, period)
    }

    /// Calculates a configurable percentage price oscillator.
    ///
    /// Returns 100*(fast-slow)/slow in percentage points. Compact alignment and zero-denominator IEEE behavior follow [`ppo`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`ppo`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].ppo(1, 2, CenterModel::Sma, CenterModel::Sma)?;
    /// assert_eq!(out.as_slice(), &[50.0,25.0]);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn ppo<P: TryInto<usize>, Q: TryInto<usize>>(
        &self,
        fast: P,
        slow: Q,
        fast_model: CenterModel,
        slow_model: CenterModel,
    ) -> Result<VecSequence<f64>, TechnicalError> {
        ppo(self, fast, slow, fast_model, slow_model)
    }

    /// Calculates percent TSI with double recursive EMA.
    ///
    /// Smooths signed and absolute changes twice and normalizes them. Two-stage warm-up, flat zero and nonfinite state follow [`tsi`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError`] for the invalid periods/configuration documented by
    /// [`tsi`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].tsi(1, 1)?;
    /// assert_eq!(out.as_slice(), &[100.0,100.0]);
    /// # Ok::<(), techseq::SequenceError>(())
    /// ```
    fn tsi<P: TryInto<usize>, Q: TryInto<usize>>(
        &self,
        first: P,
        second: Q,
    ) -> Result<VecSequence<f64>, SequenceError> {
        tsi(self, first, second)
    }

    /// Calculates percent TSI with selected center models.
    ///
    /// Supports distinct first/second smoothing while preserving signed/magnitude alignment. Model validation and two-stage offsets follow [`tsi_with_models`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`tsi_with_models`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].tsi_with_models(1, 1, CenterModel::Sma, CenterModel::Median)?;
    /// assert_eq!(out.as_slice(), &[100.0,100.0]);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn tsi_with_models<P: TryInto<usize>, Q: TryInto<usize>>(
        &self,
        first: P,
        second: Q,
        first_model: CenterModel,
        second_model: CenterModel,
    ) -> Result<VecSequence<f64>, TechnicalError> {
        tsi_with_models(self, first, second, first_model, second_model)
    }

    /// Calculates rolling sorted-half Cauchy scale.
    ///
    /// Uses complete windows of at least four observations; sorted-half selection, conversion and IEEE behavior follow [`rolling_cauchy_iqr_scale`].
    /// Borrows the source without mutation and returns owned results.
    ///
    /// # Errors
    ///
    /// Returns [`TechnicalError`] for the invalid periods/configuration documented by
    /// [`rolling_cauchy_iqr_scale`], including on empty input. Valid oversized windows are empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TechnicalSequenceExt, Sequence, CenterModel, FiniteWeighting};
    /// let out = [1,3,5].rolling_cauchy_iqr_scale(4)?;
    /// assert!(out.is_empty());
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    fn rolling_cauchy_iqr_scale<P: TryInto<usize>>(
        &self,
        period: P,
    ) -> Result<VecSequence<f64>, TechnicalError> {
        rolling_cauchy_iqr_scale(self, period)
    }

    /// Estimates sorted-half Cauchy scale.
    ///
    /// Preserves source order while sorting a converted copy. Returns None for
    /// fewer than four observations, otherwise follows [`cauchy_iqr_scale`],
    /// including odd-half selection and Some(NaN) for an affected sample.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::TechnicalSequenceExt;
    /// assert_eq!([1,2,3,4].cauchy_iqr_scale(), Some(1.0));
    /// ```
    fn cauchy_iqr_scale(&self) -> Option<f64> {
        cauchy_iqr_scale(self)
    }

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
    /// [`cmo()`]. The source is borrowed and unchanged.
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

impl From<crate::TimeError> for TechnicalError {
    fn from(error: crate::TimeError) -> Self {
        Self::Time(error)
    }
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
