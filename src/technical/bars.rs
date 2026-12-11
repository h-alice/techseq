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

//! Calculates indicators on positionally aligned candle columns.
//!
//! Dated candle methods apply the same kernels and attach compact output to
//! source endpoints. Raw columns are checked for length before warm-up checks.

use super::macd::center_periods;
use super::smoothing::validate_model;
use super::{CenterModel, TechnicalError, equal_lengths, minimum_period, moving_center, rma};
use crate::core::sequence::validate_period;
use crate::{MultiPoint, Numeric, Sequence, SequenceError, VecSequence, ema, max, min};

type Output<T> = Result<VecSequence<T>, TechnicalError>;

fn multiplier(value: f64) -> Result<(), TechnicalError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(TechnicalError::InvalidMultiplier)
    }
}

fn numbers(values: &(impl Sequence<Element: Numeric> + ?Sized)) -> impl Iterator<Item = f64> {
    values.iter().map(|x| x.to_f64())
}

fn hlc(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
) -> Result<impl Iterator<Item = (f64, f64, f64)>, TechnicalError> {
    equal_lengths(&[high.len(), low.len(), close.len()])?;
    Ok(numbers(high)
        .zip(numbers(low))
        .zip(numbers(close))
        .map(|((h, l), c)| (h, l, c)))
}

fn midpoint(h: f64, l: f64) -> f64 {
    0.5 * h + 0.5 * l
}

fn true_range_value(high: f64, low: f64, previous: Option<f64>) -> f64 {
    let range = high - low;
    let Some(previous) = previous else {
        return range;
    };
    let high_gap = (high - previous).abs();
    let low_gap = (low - previous).abs();
    // f64::max ignores a single NaN, so check all three terms first.
    if range.is_nan() || high_gap.is_nan() || low_gap.is_nan() {
        f64::NAN
    } else {
        range.max(high_gap).max(low_gap)
    }
}

/// Yields the highest high and lowest low for each complete aligned window.
///
/// Callers check that the columns have equal lengths. Extrema are compared
/// before conversion to `f64`. An oversized period yields no pairs.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for a zero period.
fn bounds(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    period: usize,
) -> Result<impl Iterator<Item = (f64, f64)>, SequenceError> {
    let period = validate_period(period)?;
    #[expect(clippy::expect_used, reason = "window size has been validated")]
    let pairs = high
        .as_slice()
        .windows(period)
        .zip(low.as_slice().windows(period))
        .map(|(h, l)| {
            (
                max(&h).expect("complete high window is nonempty").to_f64(),
                min(&l).expect("complete low window is nonempty").to_f64(),
            )
        });
    Ok(pairs)
}

/// Tracks the active side of a trend indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrendDirection {
    /// Uptrend or long regime.
    Up,
    /// Downtrend or short regime.
    Down,
}

/// Groups Ichimoku observations and their signed display shifts in bars.
///
/// Rows belong to calculation endpoints. The shifts indicate where a chart
/// may plot each field relative to that endpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct IchimokuOutput<S> {
    /// The five simultaneous calculated values at each source endpoint.
    pub rows: S,
    /// Shifts in conversion, base, span A, span B, Chikou order.
    pub shifts: [isize; 5],
}

/// Calculates a trailing Donchian price channel.
///
/// Returns upper, middle and lower columns starting at period minus one.
/// Extrema compare native values, then convert to f64 for output. NaN
/// propagates through the affected bound and midpoint.
///
/// # Errors
///
/// Rejects invalid periods and unequal column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{donchian_channels, Sequence};
/// let rows = donchian_channels(&[8, 9], &[2, 4], 2)?;
/// assert_eq!(rows.as_slice()[0].middle, 5.5);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn donchian_channels(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
) -> Output<DonchianPoint> {
    let period = validate_period(period)?;
    equal_lengths(&[high.len(), low.len()])?;
    Ok(bounds(high, low, period)?
        .map(|(upper, lower)| DonchianPoint {
            upper,
            middle: midpoint(upper, lower),
            lower,
        })
        .collect())
}

/// Calculates Williams percent R from the trailing high/low range.
///
/// Subtracts 100 from HLC stochastic. Output starts at period minus one,
/// and a zero range yields NaN.
///
/// # Errors
///
/// Invalid periods and mismatched column lengths follow [`super::stochastic`].
///
/// # Examples
///
/// ```
/// use techseq::{williams_percent_r, Sequence};
/// assert_eq!(williams_percent_r(&[10,12], &[2,4], &[6,7], 2)?.as_slice(), &[-50.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn williams_percent_r(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
) -> Output<f64> {
    Ok(super::stochastic(high, low, close, period)?.apply(|x| x - 100.0))
}

/// Calculates each close's fractional position in its bar range.
///
/// Emits one value per aligned bar. A zero range gives NaN and other terms
/// use IEEE arithmetic without clipping.
///
/// # Errors
///
/// Rejects unequal column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{internal_bar_strength, Sequence};
/// assert_eq!(internal_bar_strength(&[5], &[1], &[2])?.as_slice(), &[0.25]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn internal_bar_strength(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
) -> Output<f64> {
    Ok(hlc(high, low, close)?
        .map(|(h, l, c)| {
            let range = h - l;
            if range == 0.0 {
                f64::NAN
            } else {
                (c - l) / range
            }
        })
        .collect())
}

/// Measures intrabar range including gaps from the previous close.
///
/// Starts at index zero with high minus low. Each later value is the
/// maximum of high minus low and both absolute gaps to the previous close.
/// A NaN in a participating term yields NaN.
///
/// # Errors
///
/// Rejects unequal column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{true_range, Sequence};
/// assert_eq!(true_range(&[10,15], &[8,13], &[9,14])?.as_slice(), &[2.0, 6.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn true_range(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
) -> Output<f64> {
    let mut previous = None;
    Ok(hlc(high, low, close)?
        .map(|(h, l, c)| true_range_value(h, l, previous.replace(c)))
        .collect())
}

/// Smooths true range with SMA-seeded Wilder smoothing.
///
/// Emits the first average at source index period minus one, then applies
/// RMA to subsequent true ranges.
///
/// # Errors
///
/// Rejects invalid periods and unequal column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{atr, Sequence};
/// assert_eq!(atr(&[10,15], &[8,13], &[9,14], 2)?.as_slice(), &[4.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn atr(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
) -> Output<f64> {
    let period = validate_period(period)?;
    Ok(rma(&true_range(high, low, close)?, period)?)
}

/// Expresses aligned ATR as percentage points of each current close.
///
/// Starts at period minus one. Zero closes use IEEE division.
///
/// # Errors
///
/// Rejects invalid periods and unequal column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{atr_percent, Sequence};
/// assert_eq!(atr_percent(&[4], &[2], &[4], 1)?.as_slice(), &[50.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn atr_percent(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
) -> Output<f64> {
    let period = validate_period(period)?;
    Ok(atr(high, low, close, period)?
        .into_iter()
        .zip(numbers(close).skip(period - 1))
        .map(|(a, c)| 100.0 * (a / c))
        .collect())
}

/// Calculates ATR-width channels around a recursive close EMA.
///
/// Aligns the independently warmed EMA and Wilder ATR. Upper, middle and
/// lower rows start at the larger period minus one.
///
/// # Errors
///
/// Rejects invalid periods, negative or nonfinite multipliers and unequal lengths.
///
/// # Examples
///
/// ```
/// use techseq::{keltner_channels, Sequence};
/// let rows = keltner_channels(&[5], &[1], &[3], 1, 1, 2.0)?;
/// assert_eq!(rows.as_slice()[0].upper, 11.0);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn keltner_channels(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    center_period: impl TryInto<usize>,
    atr_period: impl TryInto<usize>,
    k: f64,
) -> Output<KeltnerPoint> {
    let center_period = validate_period(center_period)?;
    let atr_period = validate_period(atr_period)?;
    multiplier(k)?;
    let ranges = atr(high, low, close, atr_period)?;
    let centers = ema(close, center_period)?;
    Ok(centers
        .into_iter()
        .skip(atr_period.saturating_sub(center_period))
        .zip(
            ranges
                .into_iter()
                .skip(center_period.saturating_sub(atr_period)),
        )
        .map(|(middle, range)| KeltnerPoint {
            upper: middle + k * range,
            middle,
            lower: middle - k * range,
        })
        .collect())
}

/// Calculates the Ichimoku lines and their signed plotting shifts.
///
/// Uses trailing H/L midpoints for conversion, base and span B. Span A is
/// the midpoint of conversion and base. Chikou stores the current close.
/// All rows start at the largest lookback minus one.
///
/// # Errors
///
/// Rejects invalid periods, displacement outside the nonnegative isize range,
/// and unequal column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{ichimoku_cloud, Sequence};
/// let cloud = ichimoku_cloud(&[5, 9], &[1, 3], &[4, 8], 1, 2, 2, 2)?;
/// assert_eq!(cloud.rows.as_slice()[0].span_a, 5.5);
/// assert_eq!(cloud.shifts, [0, 0, 2, 2, -2]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn ichimoku_cloud(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    conversion: impl TryInto<usize>,
    base: impl TryInto<usize>,
    span_b: impl TryInto<usize>,
    displacement: impl TryInto<isize>,
) -> Result<IchimokuOutput<VecSequence<IchimokuPoint>>, TechnicalError> {
    let conversion = validate_period(conversion)?;
    let base = validate_period(base)?;
    let span_b = validate_period(span_b)?;
    let shift = displacement
        .try_into()
        .ok()
        .filter(|&x| x >= 0)
        .ok_or(crate::SequenceError::InvalidPeriod)?;
    equal_lengths(&[high.len(), low.len(), close.len()])?;
    let start = conversion.max(base).max(span_b);
    let rows = bounds(high, low, conversion)?
        .skip(start - conversion)
        .zip(bounds(high, low, base)?.skip(start - base))
        .zip(bounds(high, low, span_b)?.skip(start - span_b))
        .zip(numbers(close).skip(start - 1))
        .map(|((((ch, cl), (bh, bl)), (sh, sl)), chikou)| {
            let conversion = midpoint(ch, cl);
            let base = midpoint(bh, bl);
            IchimokuPoint {
                conversion,
                base,
                span_a: midpoint(conversion, base),
                span_b: midpoint(sh, sl),
                chikou,
            }
        })
        .collect();
    Ok(IchimokuOutput {
        rows,
        shifts: [0, 0, shift, shift, -shift],
    })
}

/// Stores a Donchian channel.
///
/// The canonical column order is `(upper, middle, lower)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DonchianPoint {
    /// The upper at column 0.
    pub upper: f64,
    /// The middle at column 1.
    pub middle: f64,
    /// The lower at column 2.
    pub lower: f64,
}
impl MultiPoint for DonchianPoint {
    type Fields = (f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.upper, self.middle, self.lower)
    }
    fn from_fields((upper, middle, lower): Self::Fields) -> Self {
        Self {
            upper,
            middle,
            lower,
        }
    }
}

/// Stores a Keltner channel.
///
/// The canonical column order is `(upper, middle, lower)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeltnerPoint {
    /// The upper at column 0.
    pub upper: f64,
    /// The middle at column 1.
    pub middle: f64,
    /// The lower at column 2.
    pub lower: f64,
}
impl MultiPoint for KeltnerPoint {
    type Fields = (f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.upper, self.middle, self.lower)
    }
    fn from_fields((upper, middle, lower): Self::Fields) -> Self {
        Self {
            upper,
            middle,
            lower,
        }
    }
}

/// Stores an Ichimoku calculation.
///
/// The canonical column order is `(conversion, base, span_a, span_b, chikou)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IchimokuPoint {
    /// The conversion at column 0.
    pub conversion: f64,
    /// The base at column 1.
    pub base: f64,
    /// The span a at column 2.
    pub span_a: f64,
    /// The span b at column 3.
    pub span_b: f64,
    /// The chikou at column 4.
    pub chikou: f64,
}
impl MultiPoint for IchimokuPoint {
    type Fields = (f64, f64, f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (
            self.conversion,
            self.base,
            self.span_a,
            self.span_b,
            self.chikou,
        )
    }
    fn from_fields((conversion, base, span_a, span_b, chikou): Self::Fields) -> Self {
        Self {
            conversion,
            base,
            span_a,
            span_b,
            chikou,
        }
    }
}

/// Stores directional movement.
///
/// The canonical column order is `(positive_di, negative_di, adx, adxr)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectionalMovementPoint {
    /// The positive di at column 0.
    pub positive_di: f64,
    /// The negative di at column 1.
    pub negative_di: f64,
    /// The adx at column 2.
    pub adx: f64,
    /// The adxr at column 3.
    pub adxr: f64,
}
impl MultiPoint for DirectionalMovementPoint {
    type Fields = (f64, f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.positive_di, self.negative_di, self.adx, self.adxr)
    }
    fn from_fields((positive_di, negative_di, adx, adxr): Self::Fields) -> Self {
        Self {
            positive_di,
            negative_di,
            adx,
            adxr,
        }
    }
}

/// Stores the active Supertrend and carried bands.
///
/// The canonical column order is `(line, direction, upper, lower)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupertrendPoint {
    /// The line at column 0.
    pub line: f64,
    /// The direction at column 1.
    pub direction: TrendDirection,
    /// The upper at column 2.
    pub upper: f64,
    /// The lower at column 3.
    pub lower: f64,
}
impl MultiPoint for SupertrendPoint {
    type Fields = (f64, TrendDirection, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.line, self.direction, self.upper, self.lower)
    }
    fn from_fields((line, direction, upper, lower): Self::Fields) -> Self {
        Self {
            line,
            direction,
            upper,
            lower,
        }
    }
}

/// Stores a Parabolic SAR observation.
///
/// The canonical column order is `(sar, direction, extreme_point, acceleration)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParabolicSarPoint {
    /// The sar at column 0.
    pub sar: f64,
    /// The direction at column 1.
    pub direction: TrendDirection,
    /// The extreme point at column 2.
    pub extreme_point: f64,
    /// The acceleration at column 3.
    pub acceleration: f64,
}
impl MultiPoint for ParabolicSarPoint {
    type Fields = (f64, TrendDirection, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (
            self.sar,
            self.direction,
            self.extreme_point,
            self.acceleration,
        )
    }
    fn from_fields((sar, direction, extreme_point, acceleration): Self::Fields) -> Self {
        Self {
            sar,
            direction,
            extreme_point,
            acceleration,
        }
    }
}

/// Stores an ATR stop and its direction.
///
/// The canonical column order is `(stop, direction)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolatilityStopPoint {
    /// The stop at column 0.
    pub stop: f64,
    /// The direction at column 1.
    pub direction: TrendDirection,
}
impl MultiPoint for VolatilityStopPoint {
    type Fields = (f64, TrendDirection);
    fn into_fields(self) -> Self::Fields {
        (self.stop, self.direction)
    }
    fn from_fields((stop, direction): Self::Fields) -> Self {
        Self { stop, direction }
    }
}

fn finite(index: usize, values: &[f64]) -> Result<(), TechnicalError> {
    if values.iter().any(|x| !x.is_finite()) {
        return Err(TechnicalError::NonFiniteCalculation { index });
    }
    Ok(())
}

/// Calculates the active Supertrend line and both carried bands.
///
/// Seeds down at the first ATR. Updates the bands from the prior close and
/// prior carried bands, then reverses on a strict close beyond the active
/// band. Rows begin at period minus one. The pinned rust_ti helper returns
/// only the basic upper band.
///
/// # Errors
///
/// Rejects invalid periods, widths, unequal lengths, nonfinite inputs and
/// nonfinite results of band arithmetic.
///
/// # Examples
///
/// ```
/// use techseq::{supertrend, Sequence, TrendDirection};
/// let rows = supertrend(&[5], &[1], &[3], 1, 2.0)?;
/// let first = rows.first().unwrap();
/// assert_eq!((first.line, first.direction), (11.0, TrendDirection::Down));
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn supertrend(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
    k: f64,
) -> Output<SupertrendPoint> {
    let period = validate_period(period)?;
    multiplier(k)?;
    let bars = hlc(high, low, close)?;
    for (index, (h, l, c)) in bars.enumerate() {
        finite(index, &[h, l, c])?;
    }
    let ranges = atr(high, low, close, period)?;
    let mut previous: Option<SupertrendPoint> = None;
    hlc(high, low, close)?
        .enumerate()
        .skip(period - 1)
        .zip(ranges)
        .map(|((index, (h, l, c)), range)| {
            let mid = midpoint(h, l);
            let basic_upper = mid + k * range;
            let basic_lower = mid - k * range;
            finite(index, &[basic_upper, basic_lower])?;
            let mut upper = basic_upper;
            let mut lower = basic_lower;
            let mut direction = TrendDirection::Down;
            if let Some(old) = previous {
                let prior_close = close.as_slice()[index - 1].to_f64();
                if basic_upper >= old.upper && prior_close <= old.upper {
                    upper = old.upper;
                }
                if basic_lower <= old.lower && prior_close >= old.lower {
                    lower = old.lower;
                }
                direction = match old.direction {
                    TrendDirection::Down if c > upper => TrendDirection::Up,
                    TrendDirection::Up if c < lower => TrendDirection::Down,
                    side => side,
                };
            }
            let line = if direction == TrendDirection::Up {
                lower
            } else {
                upper
            };
            let point = SupertrendPoint {
                line,
                direction,
                upper,
                lower,
            };
            previous = Some(point);
            Ok(point)
        })
        .collect()
}

/// Calculates Wilder DI, ADX, and ADXR on their common source endpoints.
///
/// Adjacent movements start at index one. Equal moves contribute zero to
/// both sides. DI starts at p, ADX at 2p−1, and ADXR compares ADX values
/// p−1 bars apart. Complete rows first appear at 3p−2. A zero smoothed
/// range or zero sum of DI values gives zero after checking for NaN.
///
/// # Errors
///
/// Rejects invalid periods and unequal column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{directional_movement, Sequence};
/// let rows = directional_movement(&[2,3], &[1,2], &[2,3], 1)?;
/// assert_eq!(rows.first().unwrap().adxr, 100.0);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn directional_movement(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
) -> Output<DirectionalMovementPoint> {
    let period = validate_period(period)?;
    let bars = hlc(high, low, close)?;
    if dmi_start(period).is_none_or(|start| start >= high.len()) {
        return Ok(VecSequence::new(vec![]));
    }
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    let mut previous: Option<(f64, f64)> = None;
    for (h, l, _) in bars {
        if let Some((ph, pl)) = previous.replace((h, l)) {
            let up = h - ph;
            let down = pl - l;
            let (pos, neg) = if up.is_nan() || down.is_nan() {
                (f64::NAN, f64::NAN)
            } else if up > 0.0 && up > down {
                (up, 0.0)
            } else if down > 0.0 && down > up {
                (0.0, down)
            } else {
                (0.0, 0.0)
            };
            positive.push(pos);
            negative.push(neg);
        }
    }
    let ranges = true_range(high, low, close)?;
    let ranges = rma(&&ranges.as_slice()[1..], period)?;
    let pos = rma(&positive, period)?;
    let neg = rma(&negative, period)?;
    let di: Vec<_> = pos
        .into_iter()
        .zip(neg)
        .zip(ranges)
        .map(|((p, n), r)| (percent_or_zero(p, r), percent_or_zero(n, r)))
        .collect();
    let dx: Vec<_> = di
        .iter()
        .map(|&(p, n)| percent_or_zero((p - n).abs(), p + n))
        .collect();
    let adx = rma(&dx, period)?;
    let lag = period - 1;
    let di_skip = lag + lag; // The checked complete-row offset above bounds this sum.
    Ok(di
        .into_iter()
        .skip(di_skip)
        .zip(adx.iter().skip(lag).zip(adx.iter()))
        .map(
            |((positive_di, negative_di), (&adx, &old))| DirectionalMovementPoint {
                positive_di,
                negative_di,
                adx,
                adxr: midpoint(adx, old),
            },
        )
        .collect())
}

fn percent_or_zero(value: f64, total: f64) -> f64 {
    if value.is_nan() || total.is_nan() {
        f64::NAN
    } else if total == 0.0 {
        0.0
    } else {
        100.0 * (value / total)
    }
}

pub(super) fn dmi_start(period: usize) -> Option<usize> {
    (period - 1).checked_mul(3)?.checked_add(1)
}

/// Accumulates volume weighted by the close's location within each bar.
///
/// Starts with an explicit initial value and emits each post-update sum from
/// index zero. A finite flat bar contributes zero. NaN participating in the
/// flow arithmetic propagates through the cumulative result.
///
/// # Errors
///
/// Rejects unequal H/L/C/V lengths.
///
/// # Examples
///
/// ```
/// use techseq::{accumulation_distribution, Sequence};
/// assert_eq!(accumulation_distribution(&[5,5], &[1,1], &[5,1], &[8,3], 1.0)?.as_slice(), &[9.0,6.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn accumulation_distribution(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    volume: &(impl Sequence<Element: Numeric> + ?Sized),
    initial: f64,
) -> Output<f64> {
    equal_lengths(&[high.len(), low.len(), close.len(), volume.len()])?;
    let mut total = initial;
    Ok(hlc(high, low, close)?
        .zip(numbers(volume))
        .map(|((h, l, c), v)| {
            if !(h == l && h.is_finite() && c.is_finite() && v.is_finite()) {
                total += v * (((c - l) - (h - c)) / (h - l));
            }
            total
        })
        .collect())
}

/// Calculates the fast-minus-slow EMA difference of accumulation/distribution.
///
/// Uses an explicit initial accumulation value. Independently seeded EMAs
/// are aligned at source index slow minus one.
///
/// # Errors
///
/// Rejects invalid periods, fast greater than or equal to slow, and unequal
/// column lengths.
///
/// # Examples
///
/// ```
/// use techseq::{chaikin_oscillator, Sequence};
/// let rows = chaikin_oscillator(&[5,5], &[1,1], &[5,5], &[8,4], 0.0, 1, 2)?;
/// assert_eq!(rows.as_slice(), &[2.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn chaikin_oscillator(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    volume: &(impl Sequence<Element: Numeric> + ?Sized),
    initial: f64,
    fast: impl TryInto<usize>,
    slow: impl TryInto<usize>,
) -> Output<f64> {
    let (fast, slow) = center_periods(fast, slow)?;
    let ad = accumulation_distribution(high, low, close, volume, initial)?;
    Ok(ema(&ad, fast)?
        .into_iter()
        .skip(slow - fast)
        .zip(ema(&ad, slow)?)
        .map(|(f, s)| f - s)
        .collect())
}

/// Calculates relative vigor from smoothed four-bar bodies and ranges.
///
/// Filters close minus open and high minus low with weights 1, 2, 2, 1
/// divided by six. Smooths those two sequences with the chosen center and
/// divides them using IEEE arithmetic. Starts at source index period plus two.
///
/// # Errors
///
/// Rejects invalid periods, invalid center settings and unequal lengths.
///
/// # Examples
///
/// ```
/// use techseq::{relative_vigor, CenterModel, Sequence};
/// let rows = relative_vigor(&[2;4], &[5;4], &[1;4], &[4;4], 1, CenterModel::Sma)?;
/// assert_eq!(rows.as_slice(), &[0.5]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn relative_vigor(
    open: &(impl Sequence<Element: Numeric> + ?Sized),
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
    model: CenterModel,
) -> Output<f64> {
    let period = validate_period(period)?;
    validate_model(period, model)?;
    equal_lengths(&[open.len(), high.len(), low.len(), close.len()])?;
    let (body, range): (Vec<_>, Vec<_>) = hlc(high, low, close)?
        .zip(numbers(open))
        .map(|((h, l, c), o)| (c - o, h - l))
        .unzip();
    let filter = |values: &[f64]| {
        values
            .windows(4)
            .map(|w| (w[0] + 2.0 * w[1] + 2.0 * w[2] + w[3]) / 6.0)
            .collect::<Vec<_>>()
    };
    let body = moving_center(&filter(&body), period, model)?;
    let range = moving_center(&filter(&range), period, model)?;
    Ok(body.into_iter().zip(range).map(|(b, r)| b / r).collect())
}

/// Configures the initial direction and acceleration of a Parabolic SAR scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParabolicSarConfig {
    /// The side assumed for the first two bars.
    pub direction: TrendDirection,
    /// Acceleration at initialization and after a reversal.
    pub start: f64,
    /// Positive increment when a new extreme is reached.
    pub step: f64,
    /// Maximum acceleration, at most one.
    pub cap: f64,
}

fn validate_sar(config: ParabolicSarConfig) -> Result<(), TechnicalError> {
    if config.start > 0.0
        && config.start <= config.cap
        && config.cap <= 1.0
        && config.step.is_finite()
        && config.step > 0.0
    {
        Ok(())
    } else {
        Err(TechnicalError::InvalidAcceleration)
    }
}

/// Holds a Parabolic SAR point and the prior bars needed for continuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParabolicSarState {
    point: ParabolicSarPoint,
    config: ParabolicSarConfig,
    previous: [(f64, f64); 2],
}

impl ParabolicSarState {
    /// Initializes SAR after observing the first two bars.
    ///
    /// Each pair is (high, low). Seeds SAR from the extreme opposite the
    /// initial direction and EP from the extreme in the trend direction.
    ///
    /// # Errors
    ///
    /// Rejects invalid acceleration settings or nonfinite observations.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{ParabolicSarConfig, ParabolicSarState, TrendDirection};
    /// let settings = ParabolicSarConfig { direction: TrendDirection::Up, start: 0.02, step: 0.02, cap: 0.2 };
    /// let state = ParabolicSarState::seed((5.0,2.0),(6.0,3.0),settings)?;
    /// assert_eq!(state.point().sar, 2.0);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    pub fn seed(
        first: (f64, f64),
        second: (f64, f64),
        config: ParabolicSarConfig,
    ) -> Result<Self, TechnicalError> {
        validate_sar(config)?;
        finite(0, &[first.0, first.1])?;
        finite(1, &[second.0, second.1])?;
        let high = first.0.max(second.0);
        let low = first.1.min(second.1);
        let (sar, extreme_point) = if config.direction == TrendDirection::Up {
            (low, high)
        } else {
            (high, low)
        };
        Ok(Self {
            point: ParabolicSarPoint {
                sar,
                direction: config.direction,
                extreme_point,
                acceleration: config.start,
            },
            config,
            previous: [first, second],
        })
    }

    /// Returns the current SAR and continuation fields.
    ///
    /// The point belongs to the most recent bar already processed.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{ParabolicSarConfig, ParabolicSarState, TrendDirection};
    /// let settings = ParabolicSarConfig { direction: TrendDirection::Down, start: 0.02, step: 0.02, cap: 0.2 };
    /// let state = ParabolicSarState::seed((5.0,2.0),(6.0,3.0),settings)?;
    /// assert_eq!(state.point().extreme_point, 2.0);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    pub fn point(&self) -> ParabolicSarPoint {
        self.point
    }

    /// Advances SAR through one new high and low.
    ///
    /// Projects and clamps SAR with the previous two bars. A strict breach
    /// reverses the trend and resets acceleration. Commits state only after
    /// the entire update succeeds.
    ///
    /// # Errors
    ///
    /// Reports nonfinite input or arithmetic as a standalone update error.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{ParabolicSarConfig, ParabolicSarState, TrendDirection};
    /// let settings = ParabolicSarConfig { direction: TrendDirection::Up, start: 0.02, step: 0.02, cap: 0.2 };
    /// let mut state = ParabolicSarState::seed((5.0,2.0),(6.0,3.0),settings)?;
    /// assert_eq!(state.step(5.0,1.0)?.direction, TrendDirection::Down);
    /// # Ok::<(), techseq::TechnicalError>(())
    /// ```
    pub fn step(&mut self, high: f64, low: f64) -> Result<ParabolicSarPoint, TechnicalError> {
        self.advance(high, low, 0)
    }

    fn advance(
        &mut self,
        high: f64,
        low: f64,
        index: usize,
    ) -> Result<ParabolicSarPoint, TechnicalError> {
        let mut point = self.point;
        let projected = point.sar + point.acceleration * (point.extreme_point - point.sar);
        finite(index, &[high, low, projected])?;
        let up = point.direction == TrendDirection::Up;
        point.sar = if up {
            projected.min(self.previous[0].1).min(self.previous[1].1)
        } else {
            projected.max(self.previous[0].0).max(self.previous[1].0)
        };
        if (up && low < point.sar) || (!up && high > point.sar) {
            point.sar = point.extreme_point;
            point.direction = if up {
                TrendDirection::Down
            } else {
                TrendDirection::Up
            };
            point.extreme_point = if up { low } else { high };
            point.acceleration = self.config.start;
        } else if (up && high > point.extreme_point) || (!up && low < point.extreme_point) {
            point.extreme_point = if up { high } else { low };
            point.acceleration = (point.acceleration + self.config.step).min(self.config.cap);
        }
        self.point = point;
        self.previous = [self.previous[1], (high, low)];
        Ok(point)
    }
}

/// Calculates Parabolic SAR from a seeded two-bar history.
///
/// Returns SAR, direction, extreme point and acceleration from index one.
/// Uses the same continuation rule as [`ParabolicSarState::step`].
///
/// # Errors
///
/// Rejects invalid acceleration settings, unequal column lengths and
/// nonfinite input or update arithmetic.
///
/// # Examples
///
/// ```
/// use techseq::{parabolic_sar, ParabolicSarConfig, TrendDirection, Sequence};
/// let settings = ParabolicSarConfig { direction: TrendDirection::Up, start: 0.02, step: 0.02, cap: 0.2 };
/// let rows = parabolic_sar(&[5,6,5], &[2,3,1], settings)?;
/// assert_eq!(rows.as_slice()[1].sar, 6.0);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn parabolic_sar(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    config: ParabolicSarConfig,
) -> Output<ParabolicSarPoint> {
    validate_sar(config)?;
    equal_lengths(&[high.len(), low.len()])?;
    let mut bars = numbers(high).zip(numbers(low));
    let Some(first) = bars.next() else {
        return Ok(VecSequence::new(vec![]));
    };
    finite(0, &[first.0, first.1])?;
    let Some(second) = bars.next() else {
        return Ok(VecSequence::new(vec![]));
    };
    let mut state = ParabolicSarState::seed(first, second, config)?;
    let mut rows = vec![state.point()];
    for (index, (h, l)) in bars.enumerate() {
        rows.push(state.advance(h, l, index + 2)?);
    }
    Ok(rows.into())
}

/// Calculates a Wilder-style trailing ATR stop with close-based reversals.
///
/// At the first ATR, the seed direction uses the first and last typical
/// prices, with ties starting up. The seed extreme is the corresponding
/// highest or lowest close. Stops tighten within a run and reset on a strict
/// close beyond the previous stop. Rows start at period minus one.
///
/// # Errors
///
/// Rejects periods below two, invalid widths, unequal lengths and nonfinite
/// input or stop arithmetic.
///
/// # Examples
///
/// ```
/// use techseq::{volatility_system, Sequence, TrendDirection};
/// let rows = volatility_system(&[5,7], &[1,3], &[4,6], 2, 1.0)?;
/// assert_eq!(rows.first().unwrap().direction, TrendDirection::Up);
/// assert_eq!(rows.first().unwrap().stop, 2.0);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn volatility_system(
    high: &(impl Sequence<Element: Numeric> + ?Sized),
    low: &(impl Sequence<Element: Numeric> + ?Sized),
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    period: impl TryInto<usize>,
    k: f64,
) -> Output<VolatilityStopPoint> {
    let period = minimum_period(period, 2)?;
    multiplier(k)?;
    let bars = hlc(high, low, close)?;
    for (index, (h, l, c)) in bars.enumerate() {
        finite(index, &[h, l, c])?;
    }
    let ranges = atr(high, low, close, period)?;
    let Some(&range) = ranges.first() else {
        return Ok(VecSequence::new(vec![]));
    };
    let typical = |i: usize| {
        high.as_slice()[i].to_f64() / 3.0
            + low.as_slice()[i].to_f64() / 3.0
            + close.as_slice()[i].to_f64() / 3.0
    };
    let start = period - 1;
    let first = typical(0);
    let last = typical(start);
    finite(start, &[first, last])?;
    let mut direction = if last >= first {
        TrendDirection::Up
    } else {
        TrendDirection::Down
    };
    let closes = &close.as_slice()[..period];

    #[expect(
        clippy::expect_used,
        reason = "the first ATR requires a complete seed and the period is at least two"
    )]
    let mut extreme = if direction == TrendDirection::Up {
        max(&closes)
    } else {
        min(&closes)
    }
    .expect("complete ATR close window is nonempty")
    .to_f64();
    let candidate = |direction, extreme, range| {
        if direction == TrendDirection::Up {
            extreme - k * range
        } else {
            extreme + k * range
        }
    };
    let mut stop = candidate(direction, extreme, range);
    finite(start, &[stop])?;
    let mut rows = vec![VolatilityStopPoint { stop, direction }];
    for (index, (c, &range)) in numbers(close)
        .skip(period)
        .zip(ranges.iter().skip(1))
        .enumerate()
    {
        let old_direction = direction;
        direction = match direction {
            TrendDirection::Up if c < stop => TrendDirection::Down,
            TrendDirection::Down if c > stop => TrendDirection::Up,
            side => side,
        };
        extreme = if direction != old_direction {
            c
        } else if direction == TrendDirection::Up {
            extreme.max(c)
        } else {
            extreme.min(c)
        };
        let next = candidate(direction, extreme, range);
        finite(period + index, &[next])?;
        stop = if direction != old_direction {
            next
        } else if direction == TrendDirection::Up {
            stop.max(next)
        } else {
            stop.min(next)
        };
        rows.push(VolatilityStopPoint { stop, direction });
    }
    Ok(rows.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_validates_width_before_creating_windows() -> Result<(), SequenceError> {
        let high = [8, 9, 7];
        let low = [2, 4, 3];
        assert!(matches!(
            bounds(&high, &low, 0),
            Err(SequenceError::InvalidPeriod)
        ));
        assert_eq!(
            bounds(&high, &low, 2)?.collect::<Vec<_>>(),
            [(9.0, 2.0), (9.0, 3.0)]
        );
        assert_eq!(bounds(&high, &low, usize::MAX)?.count(), 0);
        Ok(())
    }

    #[test]
    fn donchian_and_ichimoku_validate_inputs_before_warmup() -> Result<(), TechnicalError> {
        let high = [8, 9];
        let low = [2, 4];
        let close = [6, 7];
        let invalid_period = Err(TechnicalError::Sequence(SequenceError::InvalidPeriod));
        assert_eq!(donchian_channels(&high, &[2], 0), invalid_period);
        assert!(matches!(
            donchian_channels(&high, &[2], usize::MAX),
            Err(TechnicalError::Columns(_))
        ));
        assert!(donchian_channels(&high, &low, usize::MAX)?.is_empty());

        for (conversion, base, span_b) in [(0, 1, 1), (1, 0, 1), (1, 1, 0)] {
            assert_eq!(
                ichimoku_cloud(&high, &low, &[6], conversion, base, span_b, 0),
                Err(TechnicalError::Sequence(SequenceError::InvalidPeriod))
            );
        }
        assert!(matches!(
            ichimoku_cloud(&high, &low, &[6], 1, usize::MAX, 2, 0),
            Err(TechnicalError::Columns(_))
        ));
        let cloud = ichimoku_cloud(&high, &low, &close, 1, usize::MAX, 2, 1)?;
        assert!(cloud.rows.is_empty());
        assert_eq!(cloud.shifts, [0, 0, 1, 1, -1]);
        Ok(())
    }
}
