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

//! Composes HLC ranges, gain/loss smoothing and aligned center differences.
//!
//! Outputs are owned, compact and ordered by source endpoint. Length equality
//! checks are positional; callers remain responsible for time alignment. Numeric
//! conversion can lose precision, and nonfinite arithmetic is never filtered.

use super::smoothing::validate_model;
use super::{CenterModel, TechnicalError, equal_lengths, moving_center, rma};
use crate::core::sequence::validate_period;
use crate::{Numeric, NumericSequenceExt, Sequence, SequenceError, VecSequence, diff, ema};

/// Calculates raw HLC stochastic percent K over complete trailing bars.
///
/// Uses `100*(current_close-lowest_low)/(highest_high-lowest_low)` and emits
/// `max(n-period+1,0)` values starting at period-1. Only H/L windows and the current
/// close participate; earlier closes do not. Zero range yields NaN. NaN in a
/// participating observation propagates; infinities and overflow follow IEEE.
/// No clipping or bar validation is added. Comparisons use native column types,
/// followed by f64 conversion. Smooth the output with SMA to form percent D.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::Columns`] for unequal H/L/C lengths, even on undersized
/// inputs. Valid oversized periods return empty. Caller supplies time alignment.
///
/// # Examples
///
/// ```
/// use techseq::{stochastic, Sequence};
/// assert_eq!(stochastic(&[10, 12], &[2, 4], &[6, 7], 2)?.as_slice(), &[50.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn stochastic<H, L, C, P>(
    highs: &H,
    lows: &L,
    closes: &C,
    period: P,
) -> Result<VecSequence<f64>, TechnicalError>
where
    H: Sequence + ?Sized,
    L: Sequence + ?Sized,
    C: Sequence + ?Sized,
    H::Element: Numeric,
    L::Element: Numeric,
    C::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    equal_lengths(&[highs.len(), lows.len(), closes.len()])?;
    if period > highs.len() {
        return Ok(vec![].into());
    }
    let hw = highs.window(period)?;
    let lw = lows.window(period)?;
    #[expect(clippy::expect_used, reason = "period has been validated before")]
    Ok(hw
        .iter()
        .zip(lw.iter())
        .zip(closes.iter().skip(period - 1))
        .map(|((h, l), c)| {
            let high = h.max().expect("complete window").to_f64();
            let low = l.min().expect("complete window").to_f64();
            let close = c.to_f64();
            let range = high - low;
            if high.is_nan() || low.is_nan() || close.is_nan() || range == 0.0 {
                f64::NAN
            } else {
                100.0 * ((close - low) / range)
            }
        })
        .collect())
}

/// Calculates Wilder RSI with SMA-seeded gain and loss recurrences.
///
/// A period counts changes: p+1 prices produce the first output at index p,
/// giving `n.saturating_sub(p)` values. Every gain/loss stream includes zeros for
/// opposite moves. RMA uses alpha 1/p. Flat finite states return 50, positive
/// gains with zero losses return 100, and only losses return zero. NaNs propagate
/// before comparisons and remain in recursive state; no observations are skipped.
/// Conversion happens before subtraction and can round large integers.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative or unrepresentable
/// periods, even on empty input. Valid oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{wilder_rsi, Sequence};
/// assert_eq!(wilder_rsi(&[1, 2, 3], 2)?.as_slice(), &[100.0]);
/// assert_eq!(wilder_rsi(&[7, 7, 7], 2)?.as_slice(), &[50.0]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn wilder_rsi<S, P>(prices: &S, period: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    let changes = diff(prices);
    // f64::max would discard NaN; preserve it before classifying each change.
    let gains = changes.apply(|d| if d.is_nan() || *d > 0.0 { *d } else { 0.0 });
    let losses = changes.apply(|d| {
        if d.is_nan() {
            *d
        } else if *d < 0.0 {
            -*d
        } else {
            0.0
        }
    });
    let gains = rma(&gains, period)?;
    let losses = rma(&losses, period)?;
    Ok(gains
        .into_iter()
        .zip(losses)
        .map(|(g, l)| {
            if g.is_nan() || l.is_nan() {
                f64::NAN
            } else if g == 0.0 && l == 0.0 {
                50.0
            } else if l == 0.0 {
                100.0
            } else {
                100.0 * (g / (g + l))
            }
        })
        .collect())
}

pub use super::macd::{macd_line, ppo};

fn strength_ratio(signed: VecSequence<f64>, absolute: VecSequence<f64>) -> VecSequence<f64> {
    signed
        .into_iter()
        .zip(absolute)
        .map(|(s, a)| {
            if s.is_nan() || a.is_nan() {
                f64::NAN
            } else if a == 0.0 {
                0.0
            } else {
                100.0 * (s / a)
            }
        })
        .collect()
}

/// Calculates percent-scaled TSI using double recursive EMA smoothing.
///
/// Double-smooths differences and absolute differences with SMA-seeded EMA, then
/// returns 100 times their ratio. Output length is W(W(n.saturating_sub(1),first),
/// second), where W(n,p)=max(n-p+1,0); first output belongs to first+second-1.
/// Finite zero denominator returns zero; NaNs propagate. Conversion precedes
/// differences and may round integers. Unlike rust_ti, this uses recursive EMA
/// and percent units, rather than bounded weighting and an unscaled ratio.
///
/// # Errors
///
/// Validates both positive integer periods before processing data, returning
/// [`SequenceError::InvalidPeriod`] for zero, negative or unrepresentable values.
/// Valid insufficient history yields empty, including on empty input.
///
/// # Examples
///
/// ```
/// use techseq::{tsi, Sequence};
/// assert_eq!(tsi(&[1,2,3,4,5], 2, 2)?.as_slice(), &[100.0,100.0]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn tsi<S, P, Q>(sequence: &S, first: P, second: Q) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
    Q: TryInto<usize>,
{
    let first = validate_period(first)?;
    let second = validate_period(second)?;
    let changes = diff(sequence);
    let absolute = changes.apply(|x| x.abs());
    let signed = ema(&ema(&changes, first)?, second)?;
    let absolute = ema(&ema(&absolute, first)?, second)?;
    Ok(strength_ratio(signed, absolute))
}

/// Calculates percent-scaled TSI with separately selected smoothing models.
///
/// Applies the first then second center to signed and absolute price changes.
/// Returns 100 times their ratio, with finite zero denominator mapped to zero
/// and NaN propagated. Output length is W(W(n.saturating_sub(1),first),second),
/// starting at first+second-1 when present. Model state, conversion and IEEE
/// behavior follow [`moving_center`]. Two finite geometric models can reproduce
/// the reference bounded weighting; divide by 100 for its ratio units. Rounded
/// modal centers are not supported.
///
/// # Errors
///
/// Validates both integer periods, then both center configurations before any
/// short-input handling. Returns [`TechnicalError::Sequence`] or
/// [`TechnicalError::InvalidWeighting`]. Insufficient valid history yields empty.
///
/// # Examples
///
/// ```
/// use techseq::{tsi_with_models, CenterModel, Sequence};
/// assert_eq!(tsi_with_models(&[1,2,3,4], 2, 2, CenterModel::Sma, CenterModel::Median)?.as_slice(), &[100.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn tsi_with_models<S, P, Q>(
    sequence: &S,
    first: P,
    second: Q,
    first_model: CenterModel,
    second_model: CenterModel,
) -> Result<VecSequence<f64>, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
    Q: TryInto<usize>,
{
    let first = validate_period(first)?;
    let second = validate_period(second)?;
    validate_model(first, first_model)?;
    validate_model(second, second_model)?;
    let changes = diff(sequence);
    let absolute = changes.apply(|x| x.abs());
    let signed = moving_center(
        &moving_center(&changes, first, first_model)?,
        second,
        second_model,
    )?;
    let absolute = moving_center(
        &moving_center(&absolute, first, first_model)?,
        second,
        second_model,
    )?;
    Ok(strength_ratio(signed, absolute))
}
