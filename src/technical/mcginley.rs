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

//! Implements SMA-seeded McGinley centers and their named technical outputs.
//!
//! Bulk functions always start fresh with a complete-window SMA. Use
//! [`mcginley_step`] for explicit per-observation continuation. This differs from
//! rust_ti's latest-price initialization and shared MACD startup boundary.
//! All sources remain borrowed; output records own f64 values, with possible
//! integer conversion loss, IEEE nonfinite arithmetic and overflow.

use super::macd::center_periods;
use super::{
    McGinleyBandPoint, McGinleyBandSequence, McGinleyCciPoint, McGinleyCciSequence,
    McGinleyEnvelopePoint, McGinleyEnvelopeSequence, McGinleyMacdPoint, McGinleyMacdSequence,
    TechnicalError,
};
use crate::core::sequence::validate_period;
use crate::{Numeric, Sequence, SequenceError, VecSequence, mean, mean_absolute_deviation, sd};

fn step(latest: f64, previous: f64, period: usize) -> f64 {
    // Zero is an explicit numerical fallback, not an uninitialized-state sentinel.
    if previous == 0.0 {
        return latest;
    }
    previous + (latest - previous) / (period as f64 * (latest / previous).powi(4))
}

/// Advances an explicitly supplied McGinley center by one observation.
///
/// Computes `previous + (latest-previous)/(period*(latest/previous)^4)` with no
/// extra coefficient. Previous zero resets to latest, including nonfinite latest
/// values. Other zero divisions, infinities and NaNs follow IEEE arithmetic;
/// there is no epsilon substitution. Seed manually from SMA, or use
/// [`mcginley_dynamic`] for fresh bulk calculation. Call this step on every new
/// observation to continue without skipping warm-up observations.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative or unrepresentable
/// integer periods. Prices and previous state are not validated.
///
/// # Examples
///
/// ```
/// use techseq::mcginley_step;
/// assert_eq!(mcginley_step(9.0, 0.0, 3)?, 9.0);
/// assert_eq!(mcginley_step(2.0, 1.0, 2)?, 1.03125);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn mcginley_step<P: TryInto<usize>>(
    latest: f64,
    previous: f64,
    period: P,
) -> Result<f64, SequenceError> {
    Ok(step(latest, previous, validate_period(period)?))
}

/// Calculates fresh SMA-seeded McGinley centers.
///
/// Emits the first-window mean at index period-1, then applies [`mcginley_step`]
/// to each subsequent observation. Returns `max(n-period+1,0)` compact values.
/// Period one seeds from the first value and still follows the McGinley formula
/// afterward; it is not an identity transform. State is not reset for NaN or
/// infinity, while previous zero uses the documented fallback. This initialization
/// differs from rust_ti's latest-price seed. Conversion can round large integers.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for invalid integer periods, including
/// on empty input. Valid oversized periods return empty. Bulk calls always start
/// fresh; explicit continuation is provided by [`mcginley_step`].
///
/// # Examples
///
/// ```
/// use techseq::{mcginley_dynamic, Sequence};
/// let out = mcginley_dynamic(&[1,3,4], 2)?;
/// assert_eq!(out.as_slice(), &[2.0, 2.0625]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn mcginley_dynamic<S, P>(sequence: &S, period: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    if period > sequence.len() {
        return Ok(vec![].into());
    }

    #[expect(clippy::expect_used, reason = "period have been verified before")]
    let mut current =
        mean(&sequence.as_slice()[..period].as_ref()).expect("complete positive seed");
    let mut out = Vec::with_capacity(sequence.len() - period + 1);
    out.push(current);
    for value in sequence.iter().skip(period) {
        current = step(value.to_f64(), current, period);
        out.push(current);
    }
    Ok(out.into())
}

fn cci_constant(constant: f64) -> Result<(), TechnicalError> {
    if !constant.is_finite() || constant <= 0.0 {
        Err(TechnicalError::InvalidCciConstant)
    } else {
        Ok(())
    }
}

fn band_multiplier(multiplier: f64) -> Result<(), TechnicalError> {
    if !multiplier.is_finite() || multiplier < 0.0 {
        Err(TechnicalError::InvalidMultiplier)
    } else {
        Ok(())
    }
}

/// Calculates McGinley-centered CCI with mean-centered mean absolute deviation.
///
/// Uses `(latest-center)/(constant*mean_AD(window))` with fresh SMA-seeded centers.
/// Returns `(cci,center)` rows beginning at period-1, `max(n-period+1,0)` total.
/// NaN is checked before the zero-spread rule: zero spread returns zero, otherwise
/// arithmetic follows IEEE. Dispersion uses original price windows, not residuals
/// around McGinley. Conversion and state behavior follow [`mcginley_dynamic`].
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InvalidCciConstant`] for a nonfinite or nonpositive constant,
/// including on empty input. Valid oversized periods yield empty output.
///
/// # Examples
///
/// ```
/// use techseq::{mcginley_cci, Sequence};
/// let out = mcginley_cci(&[1,3], 2, 0.5)?;
/// assert_eq!(out.first().unwrap().cci, 2.0);
/// assert_eq!(out.first().unwrap().center, 2.0);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn mcginley_cci<S, P>(
    sequence: &S,
    period: P,
    constant: f64,
) -> Result<McGinleyCciSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    #[expect(
        clippy::expect_used,
        reason = "period is validated in mcginley_cci_with_spread"
    )]
    mcginley_cci_with_spread(sequence, period, constant, |w| {
        mean_absolute_deviation(&w).expect("nonempty window")
    })
}

/// Calculates McGinley-centered CCI with caller-selected window dispersion.
///
/// Calls `spread` once per emitted nonempty converted price window, in order,
/// including when center state is NaN. Returns `(cci,center)` rows with the same
/// compact alignment as [`mcginley_cci`]. Callback results enter arithmetic without
/// validation: NaN propagates before zero spread returns zero. Negative spreads
/// are permitted algebraically.
/// Sources are preserved; conversion may round integers, and state follows
/// [`mcginley_dynamic`]. Missing reference spread algorithms are not supplied by
/// merely accepting a callback.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InvalidCciConstant`] for nonfinite/nonpositive constants,
/// even on empty input. Valid oversized periods produce empty without callbacks.
///
/// # Panics
///
/// Propagates a panic raised by the caller-provided spread callback.
///
/// # Examples
///
/// ```
/// use techseq::{mcginley_cci_with_spread, Sequence};
/// let mut calls = 0;
/// let out = mcginley_cci_with_spread(&[1,3,5], 2, 1.0, |_| { calls += 1; 2.0 })?;
/// assert_eq!(calls, 2);
/// assert_eq!(out.first().unwrap().cci, 0.5);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn mcginley_cci_with_spread<S, P, F>(
    sequence: &S,
    period: P,
    constant: f64,
    mut spread: F,
) -> Result<McGinleyCciSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
    F: FnMut(&[f64]) -> f64,
{
    let period = validate_period(period)?;
    cci_constant(constant)?;
    let prices = sequence.apply(|x| x.to_f64());
    let centers = mcginley_dynamic(&prices, period)?;
    let windows = prices.window(period)?;
    Ok(windows
        .into_iter()
        .zip(centers)
        .map(|(w, center)| {
            let deviation = spread(w);
            let latest = w[period - 1];
            let cci = if latest.is_nan() || center.is_nan() || deviation.is_nan() {
                f64::NAN
            } else if deviation == 0.0 {
                0.0
            } else {
                (latest - center) / (constant * deviation)
            };
            McGinleyCciPoint { cci, center }
        })
        .collect())
}

/// Calculates population-SD bands around fresh McGinley centers.
///
/// Returns `(upper,middle,lower)` rows using center plus/minus multiplier times
/// original-window population SD. Starts at period-1 with `max(n-period+1,0)` rows.
/// Middle is the updated center. Conversion, state and IEEE behavior follow
/// [`mcginley_dynamic`]; zero width does not mask nonfinite dispersion. These
/// adaptive-center bands do not change existing SMA-centered Bollinger bands.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InvalidMultiplier`] for negative/nonfinite multipliers,
/// even on empty input. Valid oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{mcginley_bands, MultiSequenceExt, Sequence};
/// let (upper,middle,lower) = mcginley_bands(&[1,3],2,2.0)?.unzip();
/// assert_eq!(upper.as_slice(), &[4.0]);
/// assert_eq!(middle.as_slice(), &[2.0]);
/// assert_eq!(lower.as_slice(), &[0.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn mcginley_bands<S, P>(
    sequence: &S,
    period: P,
    multiplier: f64,
) -> Result<McGinleyBandSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    #[expect(
        clippy::expect_used,
        reason = "period is validated in mcginley_bands_with_spread"
    )]
    mcginley_bands_with_spread(sequence, period, multiplier, |w| {
        sd(&w).expect("nonempty window")
    })
}

/// Calculates McGinley bands with caller-selected window dispersion.
///
/// Calls `spread` exactly once per nonempty converted price window, in order,
/// and forms center plus/minus multiplier times that result. Returns
/// `(upper,middle,lower)` rows starting at period-1, `max(n-period+1,0)` total.
/// Callback results are unvalidated: negative spreads can invert algebraic bounds,
/// and NaN/infinity propagate even with a zero multiplier. Callback panics are
/// not intercepted. The borrowed source remains unchanged; center initialization,
/// conversion precision and recursive state follow [`mcginley_dynamic`].
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InvalidMultiplier`] for negative/nonfinite multipliers,
/// including on empty input. Valid oversized periods emit no rows or callbacks.
///
/// # Panics
///
/// Propagates a panic raised by the caller-provided spread callback.
///
/// # Examples
///
/// ```
/// use techseq::{mcginley_bands_with_spread, Sequence};
/// let out = mcginley_bands_with_spread(&[1,3], 2, 2.0, |_| 0.5)?;
/// assert_eq!(out.first().unwrap().upper, 3.0);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn mcginley_bands_with_spread<S, P, F>(
    sequence: &S,
    period: P,
    multiplier: f64,
    mut spread: F,
) -> Result<McGinleyBandSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
    F: FnMut(&[f64]) -> f64,
{
    let period = validate_period(period)?;
    band_multiplier(multiplier)?;
    let prices = sequence.apply(|x| x.to_f64());
    let centers = mcginley_dynamic(&prices, period)?;
    let windows = prices.window(period)?;
    Ok(windows
        .into_iter()
        .zip(centers)
        .map(|(w, middle)| {
            let width = multiplier * spread(w);
            McGinleyBandPoint {
                upper: middle + width,
                middle,
                lower: middle - width,
            }
        })
        .collect())
}

/// Calculates percentage envelopes around fresh McGinley centers.
///
/// Uses percentage points: 5.0 means 5%. Returns `(upper,middle,lower)` rows from
/// `center*(1+percentage/100)`, center, `center*(1-percentage/100)`, beginning at
/// period-1 with `max(n-period+1,0)` rows. Percentages over 100 and negative centers
/// are permitted; fields retain algebraic names rather than reordered bounds.
/// Conversion and IEEE state follow [`mcginley_dynamic`], without filtering.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InvalidPercentage`] for negative/nonfinite percentages,
/// including on empty input. Valid oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{mcginley_envelopes, Sequence};
/// let out = mcginley_envelopes(&[80,120], 2, 10.0)?;
/// assert_eq!(out.first().unwrap().middle, 100.0);
/// assert_eq!(out.first().unwrap().lower, 90.0);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn mcginley_envelopes<S, P>(
    sequence: &S,
    period: P,
    percentage: f64,
) -> Result<McGinleyEnvelopeSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    if !percentage.is_finite() || percentage < 0.0 {
        return Err(TechnicalError::InvalidPercentage);
    }
    let fraction = percentage / 100.0;
    Ok(
        mcginley_dynamic(sequence, period)?.apply(|&middle| McGinleyEnvelopePoint {
            upper: middle * (1.0 + fraction),
            middle,
            lower: middle * (1.0 - fraction),
        }),
    )
}

/// Calculates MACD rows from independently SMA-seeded McGinley centers.
///
/// Initializes fast and slow centers at their respective first-window endpoints,
/// advances both independently, then aligns at slow-1. Returns
/// `(line,fast_center,slow_center)` rows, `max(n-slow+1,0)` total; line is fast-slow,
/// not a signal or histogram. This differs from rust_ti's shared latest-price
/// startup. State, conversion and IEEE arithmetic follow [`mcginley_dynamic`].
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid fast/slow integer periods,
/// then [`TechnicalError::InvalidPeriodOrder`] unless fast<slow, even on empty
/// input. Valid insufficient history yields empty output.
///
/// # Examples
///
/// ```
/// use techseq::{mcginley_macd, Sequence};
/// let out = mcginley_macd(&[1,3,4], 2, 3)?;
/// let point = out.first().unwrap();
/// assert_eq!(point.fast_center, 2.0625);
/// assert_eq!(point.slow_center, 8.0/3.0);
/// assert_eq!(point.line, point.fast_center-point.slow_center);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn mcginley_macd<S, P, Q>(
    sequence: &S,
    fast: P,
    slow: Q,
) -> Result<McGinleyMacdSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
    Q: TryInto<usize>,
{
    let (fast, slow) = center_periods(fast, slow)?;
    let f = mcginley_dynamic(sequence, fast)?;
    let s = mcginley_dynamic(sequence, slow)?;
    Ok(f.into_iter()
        .skip(slow - fast)
        .zip(s)
        .map(|(fast_center, slow_center)| McGinleyMacdPoint {
            line: fast_center - slow_center,
            fast_center,
            slow_center,
        })
        .collect())
}
