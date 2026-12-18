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

//! Supplies bounded geometric weighting and explicit recursive center models.
//!
//! [`FiniteWeighting`] recomputes each complete window; [`CenterModel::Ema`]
//! instead delegates to the numerical recursive EMA. All results are compact,
//! owned f64 sequences. Large integer conversion can lose precision; arithmetic
//! retains NaN, infinity and overflow. Sources are never modified.

use super::TechnicalError;
use crate::core::sequence::validate_period;
use crate::{Numeric, Sequence, SequenceError, VecSequence, ema, mean, median, sma};

/// Selects normalized geometric weights within a finite window.
///
/// These settings describe bounded weighting, not recursive EMA/RMA. Personalized
/// alpha is `alpha_num / (period + alpha_den)` and must be finite in `[0, 1]`.
/// Parameters and the nonzero denominator must also be finite. Alpha zero uses
/// SMA; alpha one selects the latest observation without touching older values.
///
/// # Examples
///
/// ```
/// use techseq::{finite_weighted_average, FiniteWeighting, Sequence};
/// let values = finite_weighted_average(&[1, 2, 3], 2, FiniteWeighting::Exponential)?;
/// assert!((values.as_slice()[0] - 1.75).abs() < 1e-12);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FiniteWeighting {
    /// Uses alpha `1 / period` in each bounded window.
    Smoothed,
    /// Uses alpha `2 / (period + 1)` in each bounded window.
    Exponential,
    /// Derives alpha from explicit numerator and denominator adjustment.
    Personalized {
        /// The finite numerator of alpha.
        alpha_num: f64,
        /// The finite adjustment added to the period before division.
        alpha_den: f64,
    },
}

/// Selects an explicit rolling or recursive location model.
///
/// Every model emits one value per complete window, beginning at `period - 1`.
/// EMA and RMA seed with SMA then carry state; median and finite weighting operate
/// independently on each window. Exact tied modes do not define a scalar center
/// and are deliberately absent.
///
/// # Examples
///
/// ```
/// use techseq::{moving_center, CenterModel, Sequence};
/// assert_eq!(moving_center(&[1, 2, 9], 3, CenterModel::Median)?.as_slice(), &[2.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CenterModel {
    /// Uses complete-window arithmetic means.
    Sma,
    /// Uses SMA-seeded recursive EMA with alpha `2 / (period + 1)`.
    Ema,
    /// Uses SMA-seeded recursive Wilder smoothing with alpha `1 / period`.
    Rma,
    /// Uses normalized geometric weights within each complete window.
    Finite(FiniteWeighting),
    /// Uses each window's median, with current numerical median semantics.
    Median,
}

pub(super) fn weighting_alpha(
    period: usize,
    weighting: FiniteWeighting,
) -> Result<f64, TechnicalError> {
    let p = period as f64;
    let alpha = match weighting {
        FiniteWeighting::Smoothed => 1.0 / p,
        FiniteWeighting::Exponential => 2.0 / (p + 1.0),
        FiniteWeighting::Personalized {
            alpha_num,
            alpha_den,
        } => {
            let denominator = p + alpha_den;
            if !alpha_num.is_finite()
                || !alpha_den.is_finite()
                || !denominator.is_finite()
                || denominator == 0.0
            {
                return Err(TechnicalError::InvalidWeighting);
            }
            alpha_num / denominator
        }
    };
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(TechnicalError::InvalidWeighting);
    }
    Ok(alpha)
}

pub(super) fn validate_model(period: usize, model: CenterModel) -> Result<(), TechnicalError> {
    if let CenterModel::Finite(weighting) = model {
        weighting_alpha(period, weighting)?;
    }
    Ok(())
}

/// Calculates normalized geometric averages over finite trailing windows.
///
/// Gives age `a` weight `(1-alpha)^a`, accumulating newest first. Returns
/// `max(n-period+1, 0)` values beginning at index `period-1`. Alpha zero delegates
/// to SMA; alpha one selects only the latest observation, so zero-weight older
/// NaNs/infinities do not contaminate that endpoint case. Other arithmetic follows
/// IEEE rules. Unlike recursive EMA, later windows recover from earlier NaNs.
/// Period one copies converted observations after configuration validation.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for zero, negative or unrepresentable
/// periods, then [`TechnicalError::InvalidWeighting`] for invalid personalized
/// parameters, denominator or alpha. Validation also runs on empty input.
/// Valid oversized periods produce empty output.
///
/// # Examples
///
/// ```
/// use techseq::{finite_weighted_average, FiniteWeighting, Sequence};
/// let out = finite_weighted_average(&[1, 3, 5], 2, FiniteWeighting::Smoothed)?;
/// assert!((out.as_slice()[0] - 7.0 / 3.0).abs() < 1e-12);
/// assert!((out.as_slice()[1] - 13.0 / 3.0).abs() < 1e-12);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn finite_weighted_average<S, P>(
    sequence: &S,
    period: P,
    weighting: FiniteWeighting,
) -> Result<VecSequence<f64>, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    let alpha = weighting_alpha(period, weighting)?;
    if alpha == 0.0 {
        return Ok(sma(sequence, period)?);
    }
    Ok(sequence.window(period)?.apply(|window| {
        if period == 1 || alpha == 1.0 {
            // Each complete window has exactly period elements.
            return window[period - 1].to_f64();
        }
        let (mut numerator, mut denominator, mut weight) = (0.0, 0.0, 1.0);
        // Iterative weights avoid narrowing a potentially large age to i32.
        for value in window.iter().rev() {
            numerator += weight * value.to_f64();
            denominator += weight;
            weight *= 1.0 - alpha;
        }
        numerator / denominator
    }))
}

/// Calculates SMA-seeded recursive Wilder smoothing.
///
/// Emits the first-window mean at index `period-1`, then uses
/// `r' = b*r + (1-b)*x` with `b = (period-1)/period`, computed by TA-Lib's RMA.
/// Output length is `max(n-period+1, 0)`. Period one directly copies converted
/// observations; otherwise nonfinite state propagates without resets. Integer
/// conversion can round and sums can overflow. This recurrence differs from
/// finite-window smoothed weighting. Periods above TA-Lib's maximum of 100000,
/// and series longer than TA-Lib's 100000001 values, use
/// `r' = x*(1/period) + (1-1/period)*r`, computed here.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative or unrepresentable
/// periods, including on empty input. Valid oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{rma, Sequence};
/// assert_eq!(rma(&[1, 3, 9], 2)?.as_slice(), &[2.0, 5.5]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn rma<S, P>(sequence: &S, period: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    if period > sequence.len() {
        return Ok(VecSequence::new(vec![]));
    }
    if period == 1 {
        return Ok(sequence.apply(|x| x.to_f64()));
    }
    if let Ok(ta_period) = i32::try_from(period)
        && ta_period <= 100_000
        && sequence.len() - 1 <= ta_lib::Core::INDEX_MAX
    {
        let input: Vec<f64> = sequence.iter().map(|x| x.to_f64()).collect();
        let mut result = vec![0.0; input.len() - period + 1];
        #[expect(
            clippy::expect_used,
            reason = "the period and the length are in TA-Lib's range, and the input holds a complete seed"
        )]
        ta_lib::Core::new()
            .rma(0, input.len() - 1, &input, ta_period, &mut result)
            .expect("RMA accepts periods 2..=100000 over at least one window");
        return Ok(result.into());
    }
    #[expect(clippy::expect_used, reason = "period has been validated before")]
    let mut current =
        mean(&sequence.as_slice()[..period].as_ref()).expect("positive complete seed");
    let alpha = 1.0 / period as f64;
    let mut result = Vec::with_capacity(sequence.len() - period + 1);
    result.push(current);
    for value in sequence.iter().skip(period) {
        current = alpha * value.to_f64() + (1.0 - alpha) * current;
        result.push(current);
    }
    Ok(result.into())
}

/// Calculates compact centers using the selected location model.
///
/// Unifies independently windowed SMA/median/finite weighting and SMA-seeded
/// recursive EMA/RMA. All models emit `max(n-period+1,0)` owned f64 values starting
/// at `period-1`. Conversion, nonfinite arithmetic and recurrence behavior follow
/// the selected function; the source is borrowed and unchanged.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid periods, then
/// [`TechnicalError::InvalidWeighting`] for invalid finite weighting. Both are
/// checked even on empty or undersized sources. Valid oversized periods are empty.
///
/// # Examples
///
/// ```
/// use techseq::{moving_center, CenterModel, Sequence};
/// assert_eq!(moving_center(&[1, 3, 9], 2, CenterModel::Sma)?.as_slice(), &[2.0, 6.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn moving_center<S, P>(
    sequence: &S,
    period: P,
    model: CenterModel,
) -> Result<VecSequence<f64>, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    validate_model(period, model)?;
    Ok(match model {
        CenterModel::Sma => sma(sequence, period)?,
        CenterModel::Ema => ema(sequence, period)?,
        CenterModel::Rma => rma(sequence, period)?,
        CenterModel::Finite(weighting) => finite_weighted_average(sequence, period, weighting)?,
        CenterModel::Median => sequence.window(period)?.apply(|window| {
            #[expect(
                clippy::expect_used,
                reason = "Sequence::window yields only complete windows of the validated positive width"
            )]
            median(window).expect("nonempty window")
        }),
    })
}
