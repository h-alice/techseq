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

//! Calculates statistics and numerical transformations.
//!
//! These pure functions borrow any compatible [`Sequence`]. Empty-sensitive
//! reductions return `Option`, while sum retains its zero identity.
//! Arithmetic transformations return [`VecSequence<f64>`].
//!
//! Numerical extension methods delegate here so formulas have one implementation.

use super::numerical_seq::Numeric;
use crate::core::anchor::{Anchor, AnchoredSequence};
use crate::core::sequence::{Sequence, SequenceError, VecSequence, validate_period};
use std::cmp::Ordering;
use std::error::Error;
use std::fmt;

/// Selects which observation to choose while multiple observations tie.
///
/// This policy changes only ties between comparable observations. A NaN always
/// selects the first NaN, independently of the tie policy.
///
/// # Examples
///
/// ```
/// use techseq::{argmax_with_tie, TieBreak};
/// assert_eq!(argmax_with_tie(&[3, 1, 3], TieBreak::Last), Some(2));
/// ```
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TieBreak {
    /// Selects the earliest equal observation, matching ordinary min/max.
    #[default]
    First,
    /// Selects the most recent equal observation.
    Last,
}

/// Locates the first smallest observation.
///
/// Returns a zero-based position local to the supplied sequence.
///
/// Ties, including signed zeros, retain their first position. For choosing different
/// tie policy, check [`argmin_with_tie`].
///
/// # Notes
///
/// - Empty input returns `None`, any NaN selects the first NaN, matching the value
///   returned by [`min`].
/// - The scan is O(n).
///
/// # Examples
///
/// ```
/// use techseq::argmin;
/// assert_eq!(argmin(&[2, 1, 1]), Some(1));
/// assert_eq!(argmin(&[1.0, f64::NAN, 2.0]), Some(1));
/// assert_eq!(argmin(&[] as &[i32; 0]), None);
/// ```
pub fn argmin<S>(sequence: &S) -> Option<usize>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    argmin_with_tie(sequence, TieBreak::First)
}

/// Locates the smallest observation using an explicit tie policy.
///
/// Returns a zero-based position local to the supplied sequence.
///
/// # Notes
///
/// - Empty input returns `None`, any NaN selects the first NaN regardless of
///   `tie_break` policy.
/// - The scan is O(n).
///
/// # Examples
///
/// ```
/// use techseq::{argmin_with_tie, TieBreak};
/// assert_eq!(argmin_with_tie(&[2, 1, 1], TieBreak::First), Some(1));
/// assert_eq!(argmin_with_tie(&[2, 1, 1], TieBreak::Last), Some(2));
/// ```
pub fn argmin_with_tie<S>(sequence: &S, tie_break: TieBreak) -> Option<usize>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    extremum_index(sequence.as_slice(), Ordering::Less, tie_break)
}

/// Locates the first largest observation.
///
/// Returns a zero-based position local to the supplied sequence.
///
/// Ties, including signed zeros, retain their first position. For choosing different
/// tie policy, check [`argmax_with_tie`].
///
/// # Notes
///
/// - Empty input returns `None`, any NaN selects the first NaN, matching the value
///   returned by [`max`].
/// - The scan is O(n).
///
/// # Examples
///
/// ```
/// use techseq::argmax;
/// assert_eq!(argmax(&[3, 1, 3]), Some(0));
/// assert_eq!(argmax(&[1.0, f64::NAN, 2.0]), Some(1));
/// assert_eq!(argmax(&[] as &[i32; 0]), None);
/// ```
pub fn argmax<S>(sequence: &S) -> Option<usize>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    argmax_with_tie(sequence, TieBreak::First)
}

/// Locates the largest observation using an explicit tie policy.
///
/// Returns a zero-based position local to the supplied sequence.
///
/// # Notes
///
/// - Empty input returns `None`, any NaN selects the first NaN regardless of
///   `tie_break` policy.
/// - The scan is O(n).
///
/// # Examples
///
/// ```
/// use techseq::{argmax_with_tie, TieBreak};
/// assert_eq!(argmax_with_tie(&[3, 1, 3], TieBreak::First), Some(0));
/// assert_eq!(argmax_with_tie(&[3, 1, 3], TieBreak::Last), Some(2));
/// ```
pub fn argmax_with_tie<S>(sequence: &S, tie_break: TieBreak) -> Option<usize>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    extremum_index(sequence.as_slice(), Ordering::Greater, tie_break)
}

/// Anchors the first smallest observation in a sequence view.
///
/// Positions are local to the view they belong.
///
/// Ties, including signed zeros, retain their first position. For choosing different
/// tie policy, check [`min_anchor_with_tie`].
///
/// # Notes
/// - The returned handle borrows both its view and observation, and uses the same
///   selection policy as [`argmin`].
/// - Empty input returns `None`, NaN locates the first NaN.
///
/// # Examples
///
/// ```
/// use techseq::{min_anchor, AnchorSequenceExt};
/// let values = [3, 1, 1];
/// let source = values.anchored();
/// let anchor = min_anchor(&source).unwrap();
/// assert_eq!(anchor.position(), 1);
/// assert!(anchor.belongs_to(&source));
/// ```
pub fn min_anchor<'view, T: Numeric>(
    source: &'view AnchoredSequence<'_, T>,
) -> Option<Anchor<'view, T>> {
    source.anchor_at(argmin(source)?)
}

/// Anchors the smallest observation using an explicit tie policy.
///
/// Positions are local to the view they belong.
///
/// # Notes
/// - The returned handle borrows both its view and observation, and uses the same
///   selection policy as [`argmin_with_tie`].
/// - Empty input returns `None`, NaN locates the first NaN regardless of
///   `tie_break` policy.
///
/// # Examples
///
/// ```
/// use techseq::{min_anchor_with_tie, AnchorSequenceExt, TieBreak};
/// let values = [3, 1, 1];
/// let source = values.anchored();
/// let anchor = min_anchor_with_tie(&source, TieBreak::Last).unwrap();
/// assert_eq!(anchor.position(), 2);
/// assert!(anchor.belongs_to(&source));
/// ```
pub fn min_anchor_with_tie<'view, T: Numeric>(
    source: &'view AnchoredSequence<'_, T>,
    tie_break: TieBreak,
) -> Option<Anchor<'view, T>> {
    source.anchor_at(argmin_with_tie(source, tie_break)?)
}

/// Anchors the first largest observation in a sequence view.
///
/// Positions are local to the view they belong.
///
/// Ties, including signed zeros, retain their first position. For choosing different
/// tie policy, check [`max_anchor_with_tie`].
///
/// # Notes
/// - The returned handle borrows both its view and observation, and uses the same
///   selection policy as [`argmax`].
/// - Empty input returns `None`, NaN locates the first NaN.
///
/// # Examples
///
/// ```
/// use techseq::{max_anchor, AnchorSequenceExt};
/// let values = [3, 1, 3];
/// let source = values.anchored();
/// let anchor = max_anchor(&source).unwrap();
/// assert_eq!(anchor.position(), 0);
/// assert!(anchor.belongs_to(&source));
/// ```
pub fn max_anchor<'view, T: Numeric>(
    source: &'view AnchoredSequence<'_, T>,
) -> Option<Anchor<'view, T>> {
    source.anchor_at(argmax(source)?)
}

/// Anchors the largest observation using an explicit tie policy.
///
/// Positions are local to the view they belong.
///
/// # Notes
/// - The returned handle borrows both its view and observation, and uses the same
///   selection policy as [`argmax_with_tie`].
/// - Empty input returns `None`, NaN locates the first NaN regardless of
///   `tie_break` policy.
///
/// # Examples
///
/// ```
/// use techseq::{max_anchor_with_tie, AnchorSequenceExt, TieBreak};
/// let values = [3, 1, 3];
/// let source = values.anchored();
/// let anchor = max_anchor_with_tie(&source, TieBreak::Last).unwrap();
/// assert_eq!(anchor.position(), 2);
/// assert!(anchor.belongs_to(&source));
/// ```
pub fn max_anchor_with_tie<'view, T: Numeric>(
    source: &'view AnchoredSequence<'_, T>,
    tie_break: TieBreak,
) -> Option<Anchor<'view, T>> {
    source.anchor_at(argmax_with_tie(source, tie_break)?)
}

/// Describes invalid configuration for a statistical calculation.
///
/// Invalid bases and quantile probabilities are configuration errors even on
/// empty input. Empty samples and nonfinite observations instead retain each
/// calculation's documented `Option` or IEEE arithmetic behavior.
///
/// # Examples
///
/// ```
/// use techseq::{log, quantile, NumericSequence, StatisticsError};
///
/// let values = NumericSequence::new(vec![1.0, 2.0]);
/// assert_eq!(log(&values, 1.0), Err(StatisticsError::InvalidLogBase));
/// assert_eq!(quantile(&values, 2.0), Err(StatisticsError::InvalidQuantile));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatisticsError {
    /// The logarithm base is nonfinite, nonpositive, or equal to one.
    InvalidLogBase,
    /// The quantile probability is nonfinite or outside the inclusive range 0–1.
    InvalidQuantile,
}

impl fmt::Display for StatisticsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLogBase => formatter
                .write_str("logarithm base must be finite, positive, and different from one"),
            Self::InvalidQuantile => {
                formatter.write_str("quantile probability must be finite and between zero and one")
            }
        }
    }
}

impl Error for StatisticsError {}

/// Calculates the logarithm of every observation in a validated base.
///
/// Bases between zero and one are valid. Negative observations produce NaN,
/// zero produces negative infinity for bases above one and positive infinity for
/// bases below one.
///
/// Empty input produces an empty sequence when the base is valid (see `Errors`).
///
/// # Errors
///
/// Returns [`StatisticsError::InvalidLogBase`] when the base is nonfinite,
/// nonpositive, or equal to one, even if the source is empty.
///
/// # Examples
///
/// ```
/// use techseq::{log, NumericSequence, Sequence, StatisticsError};
///
/// let values = NumericSequence::new(vec![1, 10, 100]);
/// let output = log(&values, 10.0)?;
/// for (actual, expected) in output.iter().zip([0.0, 1.0, 2.0]) {
///     assert!((actual - expected).abs() < 1e-12);
/// }
/// assert_eq!(log(&values, 0.0), Err(StatisticsError::InvalidLogBase));
/// # Ok::<(), StatisticsError>(())
/// ```
pub fn log<S>(sequence: &S, base: f64) -> Result<VecSequence<f64>, StatisticsError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    // Configuration is validated once, even when there are no observations.
    if !base.is_finite() || base <= 0.0 || base == 1.0 {
        return Err(StatisticsError::InvalidLogBase);
    }
    Ok(sequence
        .as_slice()
        .iter()
        .map(|value| value.to_f64().log(base))
        .collect())
}

/// Calculates the natural logarithm of every observation.
///
/// # Examples
///
/// ```
/// use techseq::{ln, NumericSequence, Sequence};
///
/// let values = NumericSequence::new(vec![1.0, std::f64::consts::E, 0.0, -1.0]);
/// let output = ln(&values);
/// assert_eq!(output.get(0), Some(&0.0));
/// assert!((output.get(1).unwrap() - 1.0).abs() < 1e-12);
/// assert_eq!(output.get(2), Some(&f64::NEG_INFINITY));
/// assert!(output.get(3).unwrap().is_nan());
/// ```
pub fn ln<S>(sequence: &S) -> VecSequence<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    sequence
        .as_slice()
        .iter()
        .map(|value| value.to_f64().ln())
        .collect()
}

/// Calculates the requested number of adjacent discrete differences.
///
/// The output length is `len.saturating_sub(n)`, empty or exhausted input
/// remains empty.
///
/// # Notes
///
/// Conversion happens before subtraction, so large integers may lose precision.
///
/// # Examples
///
/// ```
/// use techseq::{nth_diff, NumericSequence, Sequence};
///
/// let values = NumericSequence::new(vec![1, 4, 9, 16]);
/// assert_eq!(nth_diff(&values, 2).as_slice(), &[2.0, 2.0]);
/// assert_eq!(nth_diff(&values, 0).as_slice(), &[1.0, 4.0, 9.0, 16.0]);
/// assert!(nth_diff(&values, 4).is_empty());
/// ```
///
/// Orders are nonnegative collection sizes:
///
/// ```compile_fail
/// use techseq::{nth_diff, NumericSequence};
///
/// let values = NumericSequence::new(vec![1, 2]);
/// nth_diff(&values, -1);
/// ```
pub fn nth_diff<S>(sequence: &S, n: usize) -> VecSequence<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    let source = sequence.as_slice();
    if n >= source.len() {
        return VecSequence::new(Vec::new());
    }
    let mut values = sequence.apply(|value| value.to_f64());
    #[expect(
        clippy::expect_used,
        reason = "a fixed window size of two is always nonzero"
    )]
    for _ in 0..n {
        values = values
            .window_array::<2>()
            .expect("a fixed window size of two is nonzero")
            .apply(|[a, b]| b - a);
    }
    values
}

/// Calculates the first adjacent discrete difference.
///
/// This delegates to [`nth_diff`] with order one.
///
/// # Examples
///
/// ```
/// use techseq::{diff, NumericSequence, Sequence};
///
/// let values = NumericSequence::new(vec![1, 4, 9, 16]);
/// assert_eq!(diff(&values).as_slice(), &[3.0, 5.0, 7.0]);
/// ```
pub fn diff<S>(sequence: &S) -> VecSequence<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    nth_diff(sequence, 1)
}

/// Calculates an empirical raw moment of nonnegative integer order.
///
/// For `L` observations, order `n` means `sum(x_i^n) / L`, calculated in `f64`.
///
/// Empty input returns `None`. Nonempty input without NaN has zeroth moment one,
/// including when it contains infinity.
///
/// # Notes
///
/// F64 conversion happens during calculation, so large integers may lose precision.
///
/// A NaN observation propagates at every order, including zero. Higher powers may
/// overflow or underflow.
///
/// # Examples
///
/// ```
/// use techseq::{moment, NumericSequence};
///
/// let values = NumericSequence::new(vec![1, 2, 3]);
/// assert_eq!(moment(&values, 0), Some(1.0));
/// assert_eq!(moment(&values, 1), Some(2.0));
/// assert_eq!(moment(&values, 2), Some(14.0 / 3.0));
/// assert_eq!(moment(&NumericSequence::<i32>::new(vec![]), 0), None);
/// ```
///
/// Negative orders are outside this API:
///
/// ```compile_fail
/// use techseq::{moment, NumericSequence};
///
/// moment(&NumericSequence::new(vec![1, 2]), -1);
/// ```
pub fn moment<S>(sequence: &S, n: usize) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    let values = sequence.as_slice();
    if values.is_empty() {
        return None;
    }
    if n == 0 {
        return Some(zeroth_moment(values));
    }
    if n == 1 {
        // Preserve the original mean's source-order rounding and signed zeros.
        return Some(sum(sequence) / values.len() as f64);
    }
    let total = values
        .iter()
        .fold(0.0, |total, value| total + integer_power(value.to_f64(), n));
    Some(total / values.len() as f64)
}

/// Calculates an empirical central moment around the arithmetic mean.
///
/// For `L` observations and mean `mu`, order `n` means
/// `sum((x_i - mu)^n) / L`.
///
/// Empty input returns `None`. Nonempty input without NaN has zeroth moment one,
/// including when it contains infinity.
///
/// # Notes
///
/// F64 conversion happens during calculation, so large integers may lose precision.
///
/// A NaN observation propagates at every order, including zero. Higher powers may
/// overflow or underflow.
///
/// # Examples
///
/// ```
/// use techseq::{central_moment, NumericSequence};
///
/// let values = NumericSequence::new(vec![1, 2, 3]);
/// assert_eq!(central_moment(&values, 0), Some(1.0));
/// assert_eq!(central_moment(&values, 2), Some(2.0 / 3.0));
/// assert_eq!(central_moment(&values, 3), Some(0.0));
/// ```
pub fn central_moment<S>(sequence: &S, n: usize) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    let values = sequence.as_slice();
    if values.is_empty() {
        return None;
    }
    if n == 0 {
        return Some(zeroth_moment(values));
    }
    let center = mean(sequence)?;
    // Centering first avoids the cancellation of moment(2) - mean^2.
    let total = values.iter().fold(0.0, |total, value| {
        total + integer_power(value.to_f64() - center, n)
    });
    Some(total / values.len() as f64)
}

/// Calculates population variance as the second central moment.
///
/// # Examples
///
/// ```
/// use techseq::{var, NumericSequence};
///
/// assert_eq!(var(&NumericSequence::new(vec![1, 2, 3])), Some(2.0 / 3.0));
/// assert_eq!(var(&NumericSequence::new(vec![7])), Some(0.0));
/// assert_eq!(var(&NumericSequence::<i32>::new(vec![])), None);
/// ```
pub fn var<S>(sequence: &S) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    central_moment(sequence, 2)
}

/// Calculates population standard deviation as the square root of variance.
///
/// # Examples
///
/// ```
/// use techseq::{sd, NumericSequence};
///
/// let actual = sd(&NumericSequence::new(vec![1, 2, 3])).unwrap();
/// assert!((actual - 0.816496580927726).abs() < 1e-12);
/// assert_eq!(sd(&NumericSequence::<i32>::new(vec![])), None);
/// ```
pub fn sd<S>(sequence: &S) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    var(sequence).map(f64::sqrt)
}

/// Preserves NaN propagation when the zeroth-order identity would mask it.
fn zeroth_moment<T: Numeric>(values: &[T]) -> f64 {
    values
        .iter()
        .map(|value| value.to_f64())
        .find(|value| value.is_nan())
        .unwrap_or(1.0)
}

/// Raises a floating-point value to a full-width nonnegative integer power.
fn integer_power(mut value: f64, mut exponent: usize) -> f64 {
    // Binary exponentiation retains odd/even parity even above i32::MAX.
    let mut result = 1.0;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result *= value;
        }
        exponent >>= 1;
        if exponent != 0 {
            value *= value;
        }
    }
    result
}

/// Adds a sequence's observations after conversion to `f64`.
///
/// # Notes
///
/// F64 conversion happens during calculation, so large integers may lose precision.
///
/// # Examples
///
/// ```
/// use techseq::{sum, Sequence, VecSequence};
///
/// let values = VecSequence::new(vec![1, 2, 3]);
/// assert_eq!(sum(&values), 6.0);
/// assert_eq!(values.window(2)?.apply(sum).as_slice(), &[3.0, 5.0]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn sum<S>(sequence: &S) -> f64
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    sequence
        .as_slice()
        .iter()
        .fold(0.0, |total, value| total + value.to_f64())
}

/// Calculates a sequence's arithmetic mean as the first moment.
///
/// # Examples
///
/// ```
/// use techseq::{mean, NumericSequence, Sequence};
///
/// let values = NumericSequence::new(vec![1, 2, 3, 4, 5, 6]);
/// assert_eq!(values.window(5)?.apply(mean).as_slice(), &[Some(3.0), Some(4.0)]);
/// assert_eq!(mean(&NumericSequence::<i32>::new(vec![])), None);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn mean<S>(sequence: &S) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    moment(sequence, 1)
}

/// Returns a sequence's smallest observation without converting its type.
///
/// Empty input returns `None`. Comparisons use original values, preserve the
/// first value on ties, and propagate the first NaN encountered.
///
/// # Examples
///
/// ```
/// use techseq::{min, NumericSequence};
///
/// assert_eq!(min(&NumericSequence::new(vec![8_u64, 3, 5])), Some(3_u64));
/// assert!(min(&NumericSequence::new(vec![1.0, f64::NAN])).unwrap().is_nan());
/// ```
pub fn min<S>(sequence: &S) -> Option<S::Element>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    extremum(sequence.as_slice(), Ordering::Less)
}

/// Returns a sequence's largest observation without converting its type.
///
/// Empty input returns `None`. Comparisons use original values, preserve the
/// first value on ties, and propagate the first NaN encountered.
///
/// # Examples
///
/// ```
/// use techseq::{max, NumericSequence};
///
/// assert_eq!(max(&NumericSequence::new(vec![8_u64, 3, 5])), Some(8_u64));
/// assert!(max(&NumericSequence::new(vec![1.0, f64::NAN])).unwrap().is_nan());
/// ```
pub fn max<S>(sequence: &S) -> Option<S::Element>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    extremum(sequence.as_slice(), Ordering::Greater)
}

/// Calculates the natural exponential of every observation.
///
/// # Notes
///
/// - F64 conversion happens during calculation, so large integers may lose precision.
/// - NaN propagates, negative infinity becomes zero, and positive infinity or overflow
///   produces infinity.
///
/// # Examples
///
/// ```
/// use techseq::{exp, Sequence};
///
/// let values = exp(&[0.0, 1.0, f64::NEG_INFINITY]);
/// assert_eq!(values.get(0), Some(&1.0));
/// assert!((values.get(1).unwrap() - std::f64::consts::E).abs() < 1e-12);
/// assert_eq!(values.get(2), Some(&0.0));
/// ```
pub fn exp<S>(sequence: &S) -> VecSequence<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    sequence.apply(|value| value.to_f64().exp())
}

/// Calculates a linearly interpolated empirical quantile.
///
/// # Notes
/// - Sorts an owned `f64` copy and interpolates at `(len - 1) * q`.
/// - Zero selects the minimum and one the maximum, while empty input
///   returns `None`.
/// - Any NaN observation returns `Some(NaN)`.
/// - F64 conversion happens during calculation, so large integers may lose precision.
/// - Sorting costs `O(n log n)` time and `O(n)` extra storage.
///
/// # Errors
///
/// Returns [`StatisticsError::InvalidQuantile`] if `q` is nonfinite or outside
/// `[0, 1]`, even when the source is empty.
///
/// # Examples
///
/// ```
/// use techseq::{quantile, StatisticsError};
///
/// let values = [16, 1, 9, 4];
/// assert_eq!(quantile(&values, 0.25)?, Some(3.25));
/// assert_eq!(quantile(&values, 0.5)?, Some(6.5));
/// assert_eq!(values, [16, 1, 9, 4]);
/// assert_eq!(quantile(&values, -0.1), Err(StatisticsError::InvalidQuantile));
/// # Ok::<(), StatisticsError>(())
/// ```
pub fn quantile<S>(sequence: &S, q: f64) -> Result<Option<f64>, StatisticsError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    if !q.is_finite() || !(0.0..=1.0).contains(&q) {
        return Err(StatisticsError::InvalidQuantile);
    }
    let mut values: Vec<f64> = sequence.iter().map(|value| value.to_f64()).collect();
    if values.is_empty() {
        return Ok(None);
    }
    // Sorting NaNs would give them positions instead of propagating their state.
    if let Some(nan) = values.iter().copied().find(|value| value.is_nan()) {
        return Ok(Some(nan));
    }
    values.sort_by(f64::total_cmp);
    let last = values.len() - 1;
    if q == 1.0 {
        return Ok(Some(values[last]));
    }
    let position = last as f64 * q;
    // Clamp indices defensively against collection-size conversion rounding.
    let lower = (position as usize).min(last);
    let upper = lower.saturating_add(1).min(last);
    let weight = position.fract();
    let left = values[lower];
    let right = values[upper];
    if weight == 0.0 || lower == upper || left == right {
        return Ok(Some(left));
    }
    // Weighted endpoints avoid overflowing right-left for opposite large values.
    Ok(Some((1.0 - weight) * left + weight * right))
}

/// Calculates the median through the 0.5 quantile.
///
/// # Notes
/// - F64 conversion happens during calculation, so large integers may lose precision.
/// - Odd samples select their middle value, even samples **interpolate the middle
///   pair**.
/// - Empty input returns `None` and NaN propagates.
///
/// # See also
/// - [`quantile`].
///
/// # Examples
///
/// ```
/// use techseq::median;
///
/// assert_eq!(median(&[3, 1, 2]), Some(2.0));
/// assert_eq!(median(&[1, 4, 9, 16]), Some(6.5));
/// assert_eq!(median(&Vec::<i32>::new()), None);
/// ```
pub fn median<S>(sequence: &S) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    #[expect(
        clippy::expect_used,
        reason = "a median of probability is always vaild"
    )]
    quantile(sequence, 0.5).expect("the median probability 0.5 is always valid")
}

/// Returns every value tied for the highest frequency.
///
/// # Notes
/// - Counts exact original-type equality without sorting or requiring `Eq` or
/// - All-unique input returns all values.
/// - The first encounting NaN propagates as a singleton, regardless of other frequencies.
/// - Counting costs `O(n * u)` time and `O(u)` extra storage as counting.
///
/// # Examples
///
/// ```
/// use techseq::{mode, Sequence};
///
/// assert_eq!(mode(&[2, 1, 2, 1, 3]).as_slice(), &[2, 1]);
/// assert_eq!(mode(&[3, 1, 2]).as_slice(), &[3, 1, 2]);
/// assert!(mode(&Vec::<f64>::new()).is_empty());
/// ```
pub fn mode<S>(sequence: &S) -> VecSequence<S::Element>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    let mut counts: Vec<(S::Element, usize)> = Vec::new();
    for value in sequence.iter().copied() {
        if value.to_f64().is_nan() {
            return VecSequence::new(vec![value]);
        }
        // Compare T, not converted f64 keys: conversion can merge large integers.
        if let Some((_, count)) = counts.iter_mut().find(|(candidate, _)| *candidate == value) {
            *count += 1;
        } else {
            counts.push((value, 1));
        }
    }
    let highest = counts.iter().map(|(_, count)| *count).max().unwrap_or(0);
    counts
        .into_iter()
        .filter(|(_, count)| *count == highest)
        .map(|(value, _)| value)
        .collect()
}

/// Calculates the mean absolute deviation around the arithmetic mean.
///
/// Unlike VAR, this measures average distance from the mean in the original units,
/// without squaring residuals.
///
/// # Notes
/// - F64 conversion happens during calculation, so large integers may lose precision.
/// - Not to confused with **median** absolute deviation.
/// - An infinite observation produces NaN.
///
/// # Examples
///
/// ```
/// use techseq::mean_absolute_deviation;
///
/// assert_eq!(mean_absolute_deviation(&[1, 2, 3, 4]), Some(1.0));
/// assert_eq!(mean_absolute_deviation(&[7]), Some(0.0));
/// assert_eq!(mean_absolute_deviation(&Vec::<i32>::new()), None);
/// ```
pub fn mean_absolute_deviation<S>(sequence: &S) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    let center = mean(sequence)?;
    mean(&sequence.apply(|value| (value.to_f64() - center).abs()))
}

/// Calculates complete trailing simple moving averages.
///
/// # Notes
/// - F64 conversion happens during calculation, so large integers may lose precision.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative, or unrepresentable
/// periods, including on empty input.
///
/// # Examples
///
/// ```
/// use techseq::{sma, Sequence, SequenceError};
///
/// assert_eq!(sma(&[1, 2, 3, 8, 5], 3)?.as_slice(), &[2.0, 13.0/3.0, 16.0/3.0]);
/// assert!(sma(&[1, 2], 3)?.is_empty());
/// # Ok::<(), SequenceError>(())
/// ```
pub fn sma<S, P>(sequence: &S, period: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    Ok(sequence.window(period)?.apply(|window| {
        // A validated positive window cannot have an empty mean.
        #[expect(
            clippy::expect_used,
            reason = "A validated positive window cannot have empty mean"
        )]
        mean(window).expect("a positive-width window is nonempty")
    }))
}

/// Calculates an SMA-seeded recursive exponential moving average.
///
/// # Notes
/// - F64 conversion happens during calculation, so large integers may lose precision.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative, or unrepresentable
/// periods, including on empty input.
///
/// # Examples
///
/// ```
/// use techseq::{ema, Sequence, SequenceError};
///
/// assert_eq!(ema(&[1, 2, 3, 8, 5], 3)?.as_slice(), &[2.0, 5.0, 5.0]);
/// # Ok::<(), SequenceError>(())
/// ```
pub fn ema<S, P>(sequence: &S, period: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    if period > sequence.len() {
        return Ok(VecSequence::new(Vec::new()));
    }
    if period == 1 {
        return Ok(sequence.apply(|value| value.to_f64()));
    }
    let mut observations = sequence.iter().map(|value| value.to_f64());
    // The length guard guarantees a full seed, with the same summation as mean.
    let mut current = observations
        .by_ref()
        .take(period)
        .fold(0.0, |sum, x| sum + x)
        / period as f64;
    // Convert before addition: a valid usize period need not support period+1.
    let alpha = 2.0 / (period as f64 + 1.0);
    let mut output = Vec::with_capacity(sequence.len() - period + 1);
    output.push(current);
    for value in observations {
        current = alpha * value + (1.0 - alpha) * current;
        output.push(current);
    }
    Ok(VecSequence::new(output))
}

/// Calculates endpoint differences across a positive observation lag.
///
/// Returns `x[t] - x[t-lag]` after converting endpoints to `f64`, with
/// `len.saturating_sub(lag)`
///
/// # Notes
/// - F64 conversion happens during calculation, so large integers may lose precision.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative, or unrepresentable
/// lags, including on empty input. Even `usize::MAX` is a valid oversized lag.
///
/// # Examples
///
/// ```
/// use techseq::{lag_diff, nth_diff, Sequence, SequenceError};
///
/// let values = [1, 4, 9, 16];
/// assert_eq!(lag_diff(&values, 2)?.as_slice(), &[8.0, 12.0]);
/// assert_eq!(nth_diff(&values, 2).as_slice(), &[2.0, 2.0]);
/// # Ok::<(), SequenceError>(())
/// ```
pub fn lag_diff<S, P>(sequence: &S, lag: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let lag = validate_period(lag)?;
    if lag >= sequence.len() {
        return Ok(VecSequence::new(Vec::new()));
    }
    // lag < len guarantees lag+1 fits usize and every window has both endpoints.
    Ok(sequence
        .window(lag + 1)?
        .apply(|window| window[lag].to_f64() - window[0].to_f64()))
}

/// Calculates log return.
///
/// Measures multiplicative price changes on logarithmic scale.
///
/// # Notes
/// - Positive finite prices give log returns, nonpositive or nonfinite endpoints
///   follow logarithm/subtraction rules rather than being rejected.
/// - F64 conversion happens during calculation, so large integers may lose precision.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative, or unrepresentable
/// lags, even on empty input. Valid oversized lags produce empty output.
///
/// # Examples
///
/// ```
/// use techseq::{log_return, Sequence, SequenceError};
///
/// let result = log_return(&[1, 2, 4], 2)?;
/// assert!((result.first().unwrap() - 4.0_f64.ln()).abs() < 1e-12);
/// # Ok::<(), SequenceError>(())
/// ```
pub fn log_return<S, P>(sequence: &S, lag: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let lag = validate_period(lag)?;
    if lag >= sequence.len() {
        return Ok(VecSequence::new(Vec::new()));
    }
    lag_diff(&ln(sequence), lag)
}

/// Calculates fractional rates of change through log returns.
///
/// Composes [`log_return`] with [`exp`] and subtracts one: `0.10` means 10%.
///
/// # Notes
/// - F64 conversion happens during calculation, so large integers may lose precision.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative, or unrepresentable
/// lags, even on empty input.
///
/// # Examples
///
/// ```
/// use techseq::{roc, Sequence, SequenceError};
///
/// let result = roc(&[100, 110, 99], 1)?;
/// assert!((result.get(0).unwrap() - 0.10).abs() < 1e-12);
/// assert!((result.get(1).unwrap() + 0.10).abs() < 1e-12);
/// # Ok::<(), SequenceError>(())
/// ```
pub fn roc<S, P>(sequence: &S, lag: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    Ok(exp(&log_return(sequence, lag)?).apply(|value| value - 1.0))
}

/// Calculates fractional price returns relative to the first observation.
///
/// # Notes
/// - F64 conversion happens during calculation, so large integers may lose precision.
/// - Fractions, conversion loss, and log/exp rounding follow [`roc`].
///
/// # Examples
///
/// ```
/// use techseq::{roi, Sequence};
///
/// let result = roi(&[100, 110, 99]);
/// assert_eq!(result.first(), Some(&0.0));
/// assert!((result.last().unwrap() + 0.01).abs() < 1e-12);
/// ```
pub fn roi<S>(sequence: &S) -> VecSequence<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    let logs = ln(sequence);
    let Some(&baseline) = logs.first() else {
        return VecSequence::new(Vec::new());
    };
    exp(&logs.apply(|value| value - baseline)).apply(|value| value - 1.0)
}

/// Finds an extremum while preserving original comparisons and NaN values.
fn extremum<T: Numeric>(values: &[T], direction: Ordering) -> Option<T> {
    extremum_index(values, direction, TieBreak::First).map(|index| values[index])
}

/// Locates extrema in the original type with consistent NaN and tie behavior.
fn extremum_index<T: Numeric>(
    values: &[T],
    direction: Ordering,
    tie_break: TieBreak,
) -> Option<usize> {
    values.first()?;
    let mut result = 0;
    for (index, value) in values.iter().copied().enumerate() {
        // Floating-point comparisons alone could silently skip a later NaN.
        if value.to_f64().is_nan() {
            return Some(index);
        }
        // Compare T directly: converting large integers to f64 can erase order.
        let ordering = value.partial_cmp(&values[result]);
        if ordering == Some(direction)
            || (ordering == Some(Ordering::Equal) && tie_break == TieBreak::Last)
        {
            result = index;
        }
    }
    Some(result)
}

#[cfg(test)]
mod utility_tests {
    use super::*;

    /// Compares independently specified floating-point results with tolerance.
    fn close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "actual={actual}, expected={expected}"
        );
    }

    /// Checks log/exp inversion and explicit IEEE exponential boundaries.
    #[test]
    fn exponentials_preserve_shape_and_ieee_values() {
        let source = [0.25, 1.0, 2.0, 100.0];
        for (actual, expected) in exp(&ln(&source)).iter().zip(source) {
            close(*actual, expected);
        }
        let output = exp(&[f64::NEG_INFINITY, f64::INFINITY, f64::NAN, 1000.0, -1000.0]);
        assert_eq!(output.get(0), Some(&0.0));
        assert_eq!(output.get(1), Some(&f64::INFINITY));
        assert!(output.get(2).unwrap().is_nan());
        assert_eq!(output.get(3), Some(&f64::INFINITY));
        assert_eq!(output.get(4), Some(&0.0));
        assert!(exp(&Vec::<i32>::new()).is_empty());
        close(*exp(&[1_i32]).first().unwrap(), std::f64::consts::E);
    }

    /// Specifies linear interpolation, selection boundaries, and source ownership.
    #[test]
    fn quantiles_and_medians_use_linear_interpolation() {
        let source = [16, 1, 9, 4];
        for (q, expected) in [
            (0.0, 1.0),
            (0.25, 3.25),
            (0.5, 6.5),
            (0.75, 10.75),
            (1.0, 16.0),
        ] {
            assert_eq!(quantile(&source, q), Ok(Some(expected)));
        }
        assert_eq!(source, [16, 1, 9, 4]);
        assert_eq!(median(&source), Some(6.5));
        assert_eq!(median(&[3, 1, 2]), Some(2.0));
        assert_eq!(median(&[42_f32]), Some(42.0));
        assert_eq!(quantile(&[7], 0.123), Ok(Some(7.0)));
        assert_eq!(quantile(&Vec::<i32>::new(), 0.5), Ok(None));
        assert_eq!(median(&Vec::<i32>::new()), None);
        // Weighted endpoints must not form MAX - (-MAX) as an intermediate.
        assert_eq!(median(&[-f64::MAX, f64::MAX]), Some(0.0));
    }

    /// Separates invalid probability errors from data NaN and empty results.
    #[test]
    fn quantiles_validate_before_empty_input_and_propagate_nan() {
        for source in [vec![], vec![1.0, 2.0], vec![f64::NAN]] {
            for q in [-0.01, 1.01, f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
                assert_eq!(quantile(&source, q), Err(StatisticsError::InvalidQuantile));
            }
        }
        for q in [0.0, 0.5, 1.0] {
            assert!(
                quantile(&[1.0, f64::NAN, 2.0], q)
                    .unwrap()
                    .unwrap()
                    .is_nan()
            );
        }
        assert!(median(&[f64::NAN, 1.0]).unwrap().is_nan());
        assert_eq!(
            StatisticsError::InvalidQuantile.to_string(),
            "quantile probability must be finite and between zero and one"
        );
    }

    /// Ensures interpolation handles infinities without zero-weight contamination.
    #[test]
    fn quantiles_handle_infinite_endpoints() {
        assert_eq!(quantile(&[1.0, f64::INFINITY], 0.0), Ok(Some(1.0)));
        assert_eq!(
            quantile(&[1.0, f64::INFINITY], 0.25),
            Ok(Some(f64::INFINITY))
        );
        assert_eq!(quantile(&[f64::NEG_INFINITY, 1.0], 1.0), Ok(Some(1.0)));
        assert_eq!(median(&[f64::INFINITY; 2]), Some(f64::INFINITY));
        assert_eq!(median(&[f64::NEG_INFINITY; 2]), Some(f64::NEG_INFINITY));
        assert!(
            median(&[f64::NEG_INFINITY, f64::INFINITY])
                .unwrap()
                .is_nan()
        );
        assert_eq!(median(&[f64::NEG_INFINITY, 0.0, f64::INFINITY]), Some(0.0));
    }

    /// Checks exact multimodal counting rather than rounded floating buckets.
    #[test]
    fn modes_retain_type_ties_and_first_appearance() {
        assert_eq!(mode(&[2, 1, 2, 1, 3]).as_slice(), &[2, 1]);
        assert_eq!(mode(&[3, 1, 2]).as_slice(), &[3, 1, 2]);
        assert_eq!(mode(&[2, 1, 2, 3, 1, 1]).as_slice(), &[1]);
        assert_eq!(mode(&[1.1, 1.2, 1.1]).as_slice(), &[1.1]);
        assert!(mode(&Vec::<f64>::new()).is_empty());
        let a = 1_u64 << 53;
        assert_eq!(mode(&[a, a + 1, a + 1]).as_slice(), &[a + 1]);
        let a = i128::MAX - 1;
        assert_eq!(mode(&[a, a + 1, a + 1]).as_slice(), &[a + 1]);
        assert_eq!(
            mode(&[f64::INFINITY, 1.0, f64::INFINITY]).as_slice(),
            &[f64::INFINITY]
        );
    }

    /// Checks signed-zero representatives and first-NaN propagation regardless of frequency.
    #[test]
    fn modes_combine_zeros_and_propagate_nan() {
        let output = mode(&[-0.0_f64, 0.0, 1.0]);
        assert_eq!(output.len(), 1);
        assert_eq!(output.first().unwrap().to_bits(), (-0.0_f64).to_bits());
        let first_nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let output = mode(&[1.0, 1.0, first_nan, f64::NAN]);
        assert_eq!(output.len(), 1);
        assert_eq!(output.first().unwrap().to_bits(), first_nan.to_bits());
        assert!(mode(&[f32::NAN]).first().unwrap().is_nan());
    }

    /// Checks absolute, rather than squared or median-centered, residuals.
    #[test]
    fn mean_absolute_deviation_uses_the_mean() {
        assert_eq!(mean_absolute_deviation(&[1, 2, 3, 4]), Some(1.0));
        close(mean_absolute_deviation(&[1, 1, 10]).unwrap(), 4.0);
        assert_eq!(mean_absolute_deviation(&[7]), Some(0.0));
        assert_eq!(mean_absolute_deviation(&Vec::<i32>::new()), None);
        assert!(mean_absolute_deviation(&[1.0, f64::NAN]).unwrap().is_nan());
        assert!(mean_absolute_deviation(&[f64::INFINITY]).unwrap().is_nan());
    }

    /// Uses a nonlinear fixture to distinguish recurrence from rolling means.
    #[test]
    fn moving_averages_have_complete_window_outputs() {
        let source = [1, 2, 3, 8, 5];
        assert_eq!(
            sma(&source, 3).unwrap().as_slice(),
            &[2.0, 13.0 / 3.0, 16.0 / 3.0]
        );
        assert_eq!(ema(&source, 3).unwrap().as_slice(), &[2.0, 5.0, 5.0]);
        for actual in [sma(&source, 1), ema(&source, 1)] {
            assert_eq!(actual.unwrap().as_slice(), &[1.0, 2.0, 3.0, 8.0, 5.0]);
        }
        assert_eq!(sma(&source, 5).unwrap().as_slice(), &[3.8]);
        assert_eq!(ema(&source, 5).unwrap().as_slice(), &[3.8]);
        assert_eq!(source, [1, 2, 3, 8, 5]);
        // period=2 gives alpha=2/3, not the alpha=1/2 of the period=3 fixture.
        let output = ema(&[2, 4, 10], 2).unwrap();
        close(*output.first().unwrap(), 3.0);
        close(*output.last().unwrap(), 23.0 / 3.0);
    }

    /// Contrasts finite-window NaN recovery with recursive state contamination.
    #[test]
    fn moving_averages_preserve_ieee_arithmetic() {
        let source = [f64::NAN, 1.0, 2.0, 3.0];
        let simple = sma(&source, 2).unwrap();
        assert!(simple.first().unwrap().is_nan());
        assert_eq!(simple.get(1), Some(&1.5));
        assert_eq!(simple.get(2), Some(&2.5));
        assert!(ema(&source, 2).unwrap().iter().all(|x| x.is_nan()));
        let later_nan = ema(&[1.0, 3.0, f64::NAN, 4.0], 2).unwrap();
        assert_eq!(later_nan.first(), Some(&2.0));
        assert!(later_nan.get(1).unwrap().is_nan());
        assert!(later_nan.last().unwrap().is_nan());
        let identity = ema(&[f64::NAN, f64::INFINITY, 2.0], 1).unwrap();
        assert!(identity.first().unwrap().is_nan());
        assert_eq!(identity.get(1), Some(&f64::INFINITY));
        assert_eq!(identity.last(), Some(&2.0));
        assert_eq!(
            ema(&[f64::INFINITY, 1.0, 2.0], 2).unwrap().last(),
            Some(&f64::INFINITY)
        );
        assert!(
            ema(&[f64::INFINITY, f64::NEG_INFINITY], 2)
                .unwrap()
                .first()
                .unwrap()
                .is_nan()
        );
        assert_eq!(
            sma(&[f64::MAX; 2], 2).unwrap().first(),
            Some(&f64::INFINITY)
        );
    }

    /// Applies shared positive-size validation to all new period-based numerical APIs.
    #[test]
    fn periods_are_validated_before_empty_or_oversized_cases() {
        type Kernel<P> = fn(&Vec<i32>, P) -> Result<VecSequence<f64>, SequenceError>;
        let signed: [Kernel<i32>; 5] = [sma, ema, lag_diff, log_return, roc];
        let wide: [Kernel<u128>; 5] = [sma, ema, lag_diff, log_return, roc];
        let native: [Kernel<usize>; 5] = [sma, ema, lag_diff, log_return, roc];
        for source in [vec![], vec![1], vec![1, 2, 3]] {
            for kernel in signed {
                assert_eq!(kernel(&source, 0), Err(SequenceError::InvalidPeriod));
                assert_eq!(kernel(&source, -1), Err(SequenceError::InvalidPeriod));
                assert!(kernel(&source, 4).unwrap().is_empty());
            }
            for kernel in wide {
                assert_eq!(
                    kernel(&source, u128::MAX),
                    Err(SequenceError::InvalidPeriod)
                );
            }
            for kernel in native {
                assert!(kernel(&source, usize::MAX).unwrap().is_empty());
                if source.is_empty() {
                    assert!(kernel(&source, 1).unwrap().is_empty());
                }
            }
        }
    }

    /// Distinguishes lagged endpoint subtraction from higher-order differentiation.
    #[test]
    fn lagged_differences_only_use_endpoints() {
        let source = [1, 4, 9, 16];
        assert_eq!(lag_diff(&source, 2).unwrap().as_slice(), &[8.0, 12.0]);
        assert_eq!(nth_diff(&source, 2).as_slice(), &[2.0, 2.0]);
        assert_eq!(lag_diff(&source, 1).unwrap(), diff(&source));
        assert_eq!(
            lag_diff(&[1.0, f64::NAN, 4.0], 2).unwrap().as_slice(),
            &[3.0]
        );
        assert!(lag_diff(&source, 4).unwrap().is_empty());
        assert!(
            lag_diff(&[f64::INFINITY; 2], 1)
                .unwrap()
                .first()
                .unwrap()
                .is_nan()
        );
    }

    /// Specifies fractional units, baseline choice, and lag alignment independently.
    #[test]
    fn returns_use_logs_and_fractional_units() {
        let prices = [100, 110, 99];
        let logs = log_return(&prices, 1).unwrap();
        close(*logs.get(0).unwrap(), 1.1_f64.ln());
        close(*logs.get(1).unwrap(), 0.9_f64.ln());
        let changes = roc(&prices, 1).unwrap();
        close(*changes.get(0).unwrap(), 0.1);
        close(*changes.get(1).unwrap(), -0.1);
        close(*roc(&prices, 2).unwrap().first().unwrap(), -0.01);
        let cumulative = roi(&prices);
        assert_eq!(cumulative.len(), prices.len());
        assert_eq!(cumulative.first(), Some(&0.0));
        close(*cumulative.get(1).unwrap(), 0.1);
        close(*cumulative.last().unwrap(), -0.01);
        assert_eq!(prices, [100, 110, 99]);
        assert_eq!(roi(&[42]).as_slice(), &[0.0]);
        assert!(roi(&Vec::<i32>::new()).is_empty());
    }

    /// Retains logarithm domain behavior instead of silently substituting direct ratios.
    #[test]
    fn returns_retain_nonpositive_and_nonfinite_results() {
        assert!(roc(&[-1.0, -2.0], 1).unwrap().first().unwrap().is_nan());
        assert_eq!(roc(&[1.0, 0.0], 1).unwrap().first(), Some(&-1.0));
        assert_eq!(roc(&[0.0, 1.0], 1).unwrap().first(), Some(&f64::INFINITY));
        assert!(roc(&[0.0, 0.0], 1).unwrap().first().unwrap().is_nan());
        assert!(
            roc(&[f64::INFINITY; 2], 1)
                .unwrap()
                .first()
                .unwrap()
                .is_nan()
        );
        assert!(
            log_return(&[1.0, f64::NAN], 1)
                .unwrap()
                .first()
                .unwrap()
                .is_nan()
        );
        close(
            *roc(&[1.0, f64::NAN, 4.0], 2).unwrap().first().unwrap(),
            3.0,
        );
        assert!(roi(&[-1.0, 2.0]).iter().all(|x| x.is_nan()));
        let zero_base = roi(&[0.0, 1.0]);
        assert!(zero_base.first().unwrap().is_nan());
        assert_eq!(zero_base.last(), Some(&f64::INFINITY));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NumericSequence, NumericSequenceExt};

    /// Checks approximate results against independently specified fixtures.
    fn assert_close(actual: f64, expected: f64) {
        let tolerance = 1e-12 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual}, expected={expected}"
        );
    }

    /// Checks valid logarithm bases on independently known powers.
    #[test]
    fn logarithms_support_bases_above_and_below_one() {
        for base in [2.0, 10.0, 0.5, std::f64::consts::E] {
            let source = NumericSequence::new(vec![1.0, base, base * base]);
            let actual = log(&source, base).unwrap();
            for (value, expected) in actual.iter().zip([0.0, 1.0, 2.0]) {
                assert_close(*value, expected);
            }
            assert_eq!(source.as_slice(), &[1.0, base, base * base]);
        }
        let empty = NumericSequence::<f64>::new(vec![]);
        for base in [f64::MIN_POSITIVE / 2.0, 1.0 + f64::EPSILON, f64::MAX] {
            assert!(log(&empty, base).unwrap().is_empty());
        }
    }

    /// Rejects invalid logarithm configuration independently of source contents.
    #[test]
    fn logarithms_validate_the_base_even_on_empty_sources() {
        for values in [
            NumericSequence::new(vec![1.0]),
            NumericSequence::new(vec![]),
        ] {
            for base in [
                f64::NEG_INFINITY,
                -10.0,
                -0.0,
                0.0,
                1.0,
                f64::INFINITY,
                f64::NAN,
            ] {
                assert_eq!(log(&values, base), Err(StatisticsError::InvalidLogBase));
            }
        }
    }

    /// Preserves the logarithm positions of nonfinite and out-of-domain values.
    #[test]
    fn logarithm_data_values_follow_float_arithmetic() {
        let source = NumericSequence::new(vec![
            0.0,
            -0.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            1.0,
        ]);
        let natural = ln(&source);
        let increasing_base = log(&source, 10.0).unwrap();
        let decreasing_base = log(&source, 0.5).unwrap();
        for output in [&natural, &increasing_base, &decreasing_base] {
            assert_eq!(output.len(), source.len());
            for index in [2, 4, 5] {
                assert!(output.get(index).unwrap().is_nan());
            }
            assert_eq!(output.get(6).unwrap().abs(), 0.0);
        }
        for index in [0, 1] {
            assert_eq!(natural.get(index), Some(&f64::NEG_INFINITY));
            assert_eq!(increasing_base.get(index), Some(&f64::NEG_INFINITY));
            assert_eq!(decreasing_base.get(index), Some(&f64::INFINITY));
        }
        assert_eq!(natural.get(3), Some(&f64::INFINITY));
        assert_eq!(increasing_base.get(3), Some(&f64::INFINITY));
        assert_eq!(decreasing_base.get(3), Some(&f64::NEG_INFINITY));
    }

    /// Checks natural-log fixtures, empty transformations, and log-return composition.
    #[test]
    fn natural_logarithms_compose_with_differences() {
        let values =
            NumericSequence::new(vec![1.0, std::f64::consts::E, std::f64::consts::E.powi(2)]);
        for (actual, expected) in ln(&values).iter().zip([0.0, 1.0, 2.0]) {
            assert_close(*actual, expected);
        }
        let prices = NumericSequence::new(vec![1, 2, 4, 8]);
        for actual in ln(&prices).diff() {
            assert_close(actual, std::f64::consts::LN_2);
        }
        let empty = NumericSequence::<i32>::new(vec![]);
        assert!(ln(&empty).is_empty());
        assert!(log(&empty, 2.0).unwrap().is_empty());
    }

    /// Checks differences against finite differences of known polynomials.
    #[test]
    fn repeated_differences_match_polynomial_fixtures() {
        let squares = NumericSequence::new(vec![1, 4, 9, 16]);
        assert_eq!(diff(&squares).as_slice(), &[3.0, 5.0, 7.0]);
        assert_eq!(nth_diff(&squares, 2).as_slice(), &[2.0, 2.0]);
        assert_eq!(nth_diff(&squares, 3).as_slice(), &[0.0]);
        let cubes = NumericSequence::new(vec![0, 1, 8, 27, 64, 125]);
        assert_eq!(nth_diff(&cubes, 3).as_slice(), &[6.0, 6.0, 6.0]);
        assert_eq!(nth_diff(&cubes, 4).as_slice(), &[0.0, 0.0]);
        let alternating = NumericSequence::new(vec![-1, 1, -1, 1]);
        assert_eq!(nth_diff(&alternating, 2).as_slice(), &[-4.0, 4.0]);
        assert_eq!(squares.as_slice(), &[1, 4, 9, 16]);
    }

    /// Covers zero order, exhausted input, and huge orders without extra work.
    #[test]
    fn difference_orders_have_explicit_length_boundaries() {
        let source = NumericSequence::new(vec![2, 5, 8]);
        assert_eq!(nth_diff(&source, 0).as_slice(), &[2.0, 5.0, 8.0]);
        assert_eq!(nth_diff(&source, 1).as_slice(), &[3.0, 3.0]);
        assert_eq!(nth_diff(&source, 2).as_slice(), &[0.0]);
        assert!(nth_diff(&source, 3).is_empty());
        assert!(nth_diff(&source, usize::MAX).is_empty());
        let single = NumericSequence::new(vec![9]);
        assert!(diff(&single).is_empty());
        assert_eq!(nth_diff(&single, 0).as_slice(), &[9.0]);
        let empty = NumericSequence::<i32>::new(vec![]);
        assert!(nth_diff(&empty, 0).is_empty());
        assert!(nth_diff(&empty, 1).is_empty());
        assert!(nth_diff(&empty, usize::MAX).is_empty());
        assert_eq!(
            diff(&NumericSequence::new(vec![7; 4])).as_slice(),
            &[0.0; 3]
        );
    }

    /// Checks conversion precision and nonfinite subtraction without integer overflow.
    #[test]
    fn differences_convert_before_subtraction_and_preserve_nonfinite_results() {
        let large = 1_u64 << 53;
        assert_eq!(
            diff(&NumericSequence::new(vec![large, large + 1])).as_slice(),
            &[0.0]
        );
        assert_close(
            diff(&NumericSequence::new(vec![i128::MIN, i128::MAX]))
                .first()
                .copied()
                .unwrap(),
            2.0_f64.powi(128),
        );
        let nonfinite = NumericSequence::new(vec![0.0, f64::INFINITY, f64::INFINITY, f64::NAN]);
        let output = diff(&nonfinite);
        assert_eq!(output.get(0), Some(&f64::INFINITY));
        assert!(output.get(1).unwrap().is_nan());
        assert!(output.get(2).unwrap().is_nan());
        assert!(nth_diff(&nonfinite, 0).last().unwrap().is_nan());
    }

    /// Checks raw and centered moments against explicit empirical values.
    #[test]
    fn moments_match_independent_small_sample_fixtures() {
        let values = NumericSequence::new(vec![1, 2, 3]);
        for (order, expected) in [
            (0, 1.0),
            (1, 2.0),
            (2, 14.0 / 3.0),
            (3, 12.0),
            (4, 98.0 / 3.0),
        ] {
            assert_close(moment(&values, order).unwrap(), expected);
        }
        for (order, expected) in [(0, 1.0), (1, 0.0), (2, 2.0 / 3.0), (3, 0.0), (4, 2.0 / 3.0)] {
            assert_close(central_moment(&values, order).unwrap(), expected);
        }
        assert_close(var(&values).unwrap(), 2.0 / 3.0);
        assert_close(sd(&values).unwrap(), 0.816496580927726);
        let symmetric = NumericSequence::new(vec![-2, -1, 0, 1, 2]);
        assert_eq!(moment(&symmetric, 3), Some(0.0));
        assert_close(moment(&symmetric, 4).unwrap(), 6.8);
        assert_eq!(central_moment(&symmetric, 3), Some(0.0));
    }

    /// Distinguishes empty empirical moments from zeroth-order identities.
    #[test]
    fn moment_boundaries_include_empty_singleton_and_constant_inputs() {
        let empty = NumericSequence::<i32>::new(vec![]);
        for order in [0, 1, 2, usize::MAX] {
            assert_eq!(moment(&empty, order), None);
            assert_eq!(central_moment(&empty, order), None);
        }
        assert_eq!(var(&empty), None);
        assert_eq!(sd(&empty), None);
        let single = NumericSequence::new(vec![-3]);
        assert_eq!(moment(&single, 0), Some(1.0));
        assert_eq!(moment(&single, 3), Some(-27.0));
        assert_eq!(central_moment(&single, 0), Some(1.0));
        for order in [1, 2, 3, usize::MAX] {
            assert_eq!(central_moment(&single, order), Some(0.0));
        }
        assert_eq!(var(&single), Some(0.0));
        assert_eq!(sd(&single), Some(0.0));
        let constant = NumericSequence::new(vec![7; 4]);
        assert_eq!(var(&constant), Some(0.0));
        assert_eq!(sd(&constant), Some(0.0));
        assert_eq!(var(&NumericSequence::new(vec![2, 4])), Some(1.0));
    }

    /// Preserves high-order parity without narrowing or floating-point exponents.
    #[test]
    fn moment_orders_preserve_full_usize_parity() {
        let negative = NumericSequence::new(vec![-1]);
        assert_eq!(moment(&negative, usize::MAX), Some(-1.0));
        assert_eq!(moment(&negative, usize::MAX - 1), Some(1.0));
        let centered = NumericSequence::new(vec![-1, 1]);
        assert_eq!(central_moment(&centered, usize::MAX), Some(0.0));
        assert_eq!(central_moment(&centered, usize::MAX - 1), Some(1.0));
    }

    /// Propagates NaN through every moment order including zero.
    #[test]
    fn moments_never_mask_nan_with_a_zeroth_power() {
        for values in [vec![f64::NAN, 1.0], vec![1.0, f64::NAN], vec![f64::NAN]] {
            let source = NumericSequence::new(values);
            for order in [0, 1, 2, 3, usize::MAX] {
                assert!(moment(&source, order).unwrap().is_nan());
                assert!(central_moment(&source, order).unwrap().is_nan());
            }
            assert!(var(&source).unwrap().is_nan());
            assert!(sd(&source).unwrap().is_nan());
        }
        let float32 = NumericSequence::new(vec![1.0_f32, f32::NAN]);
        assert!(moment(&float32, 0).unwrap().is_nan());
        assert!(central_moment(&float32, 0).unwrap().is_nan());
    }

    /// Keeps infinity and overflow behavior separate from empty statistics.
    #[test]
    fn moment_infinity_and_overflow_are_numeric_results() {
        let infinite = NumericSequence::new(vec![f64::INFINITY]);
        assert_eq!(moment(&infinite, 0), Some(1.0));
        assert_eq!(central_moment(&infinite, 0), Some(1.0));
        assert_eq!(moment(&infinite, 2), Some(f64::INFINITY));
        assert!(central_moment(&infinite, 1).unwrap().is_nan());
        assert!(var(&infinite).unwrap().is_nan());
        assert!(sd(&infinite).unwrap().is_nan());
        let negative = NumericSequence::new(vec![f64::NEG_INFINITY]);
        assert_eq!(moment(&negative, 2), Some(f64::INFINITY));
        assert_eq!(moment(&negative, 3), Some(f64::NEG_INFINITY));
        assert_eq!(
            moment(&NumericSequence::new(vec![f64::MAX]), 2),
            Some(f64::INFINITY)
        );
        let spread = NumericSequence::new(vec![-f64::MAX, f64::MAX]);
        assert_eq!(var(&spread), Some(f64::INFINITY));
        assert_eq!(sd(&spread), Some(f64::INFINITY));
    }

    /// Avoids raw-moment cancellation on data with a large center and small spread.
    #[test]
    fn central_moments_preserve_small_spread_around_a_large_center() {
        let source = NumericSequence::new(vec![1_000_000_001.0, 1_000_000_002.0, 1_000_000_003.0]);
        assert_close(central_moment(&source, 2).unwrap(), 2.0 / 3.0);
        assert_close(var(&source).unwrap(), 2.0 / 3.0);
        assert_close(sd(&source).unwrap(), 0.816496580927726);
        assert_close(central_moment(&source, 3).unwrap(), 0.0);
    }

    /// Preserves the first raw moment's historical source-order accumulation.
    #[test]
    fn first_moment_and_mean_preserve_source_order_rounding() {
        let first = NumericSequence::new(vec![1e16, 1.0, -1e16]);
        assert_eq!(mean(&first), Some(0.0));
        assert_eq!(moment(&first, 1), Some(0.0));
        let second = NumericSequence::new(vec![1e16, -1e16, 1.0]);
        assert_eq!(mean(&second), Some(1.0 / 3.0));
        assert_eq!(moment(&second, 1), Some(1.0 / 3.0));
    }

    /// Checks rolling statistics and transformations without losing optional positions.
    #[test]
    fn pure_statistics_compose_over_borrowed_windows() {
        let source = NumericSequence::new(vec![1, 2, 3, 4]);
        let windows = source.window(3).unwrap();
        assert_eq!(windows.apply(mean).as_slice(), &[Some(2.0), Some(3.0)]);
        assert_eq!(
            windows.apply(var).as_slice(),
            &[Some(2.0 / 3.0), Some(2.0 / 3.0)]
        );
        assert_eq!(
            windows.apply(|window| moment(window, 3)).as_slice(),
            &[Some(12.0), Some(33.0)]
        );
        let nested = windows.apply(diff);
        assert_eq!(nested.apply(|window| window.len()).as_slice(), &[2, 2]);
        let arrays = source.window_array::<3>().unwrap();
        assert_eq!(
            arrays.apply(var).as_slice(),
            &[Some(2.0 / 3.0), Some(2.0 / 3.0)]
        );
    }

    /// Confirms statistical errors implement the standard error interface.
    #[test]
    fn statistics_errors_have_display_and_error_support() {
        let error: &dyn Error = &StatisticsError::InvalidLogBase;
        assert_eq!(
            error.to_string(),
            "logarithm base must be finite, positive, and different from one"
        );
        assert!(error.source().is_none());
    }

    /// Verifies empty reductions distinguish missing values from a zero sum.
    #[test]
    fn empty_reductions_use_their_documented_identities() {
        let empty = NumericSequence::<f64>::new(vec![]);
        assert_eq!(empty.sum(), 0.0);
        assert_eq!(empty.mean(), None);
        assert_eq!(empty.min(), None);
        assert_eq!(empty.max(), None);
        assert_eq!(sum(&empty), 0.0);
        assert_eq!(mean(&empty), None);
        assert_eq!(min(&empty), None);
        assert_eq!(max(&empty), None);
        let generic = VecSequence::<i32>::new(vec![]);
        assert_eq!(generic.mean(), None);
        assert_eq!(generic.min(), None);
        assert_eq!(generic.max(), None);
    }

    /// Demonstrates rolling reductions and shape-safe differences as pipelines.
    #[test]
    fn numerical_composition_preserves_types_and_positions() {
        let values = NumericSequence::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let averages: VecSequence<Option<f64>> = values.window(5).unwrap().apply(mean);
        assert_eq!(averages.as_slice(), &[Some(3.0), Some(4.0)]);
        let windows = values.window_array::<2>().unwrap();
        assert_eq!(windows.apply(|[a, b]| b - a).as_slice(), &[1.0; 5]);
        assert_eq!(
            windows.apply(mean).as_slice(),
            &[Some(1.5), Some(2.5), Some(3.5), Some(4.5), Some(5.5)]
        );
        assert_eq!(
            windows.apply(min).as_slice(),
            &[Some(1.0), Some(2.0), Some(3.0), Some(4.0), Some(5.0)]
        );
        assert_eq!(
            windows.apply(max).as_slice(),
            &[Some(2.0), Some(3.0), Some(4.0), Some(5.0), Some(6.0)]
        );
        assert_eq!(windows.apply(sum).as_slice(), &[3.0, 5.0, 7.0, 9.0, 11.0]);
        assert_eq!(values.window(10).unwrap().apply(mean).len(), 0);
    }

    /// Keeps empty inner reductions in position within a nested sequence.
    #[test]
    fn nested_reductions_preserve_optional_results() {
        let nested = VecSequence::new(vec![
            VecSequence::new(vec![1_i32, 4]),
            VecSequence::new(vec![]),
            VecSequence::new(vec![3]),
        ]);
        assert_eq!(nested.apply(mean).as_slice(), &[Some(2.5), None, Some(3.0)]);
        assert_eq!(nested.apply(max).as_slice(), &[Some(4), None, Some(3)]);
        assert_eq!(nested.apply(sum).as_slice(), &[5.0, 0.0, 3.0]);
        assert_eq!(nested.len(), 3);
    }

    /// Preserves exact integer extrema where conversion would erase ordering.
    #[test]
    fn extrema_compare_original_large_integers() {
        let smaller = 1_u64 << 53;
        let larger = smaller + 1;
        assert_eq!(smaller.to_f64(), larger.to_f64());
        assert_eq!(
            NumericSequence::new(vec![larger, smaller]).min(),
            Some(smaller)
        );
        assert_eq!(
            NumericSequence::new(vec![smaller, larger]).max(),
            Some(larger)
        );
        let values = NumericSequence::new(vec![u128::MAX - 1, u128::MAX]);
        assert_eq!(values.max(), Some(u128::MAX));
        assert_eq!(values.min(), Some(u128::MAX - 1));
        let signed = NumericSequence::new(vec![i128::MIN + 1, i128::MIN]);
        assert_eq!(signed.min(), Some(i128::MIN));
    }

    /// Propagates NaN regardless of its source position or floating-point type.
    #[test]
    fn nan_is_a_numeric_result_not_an_empty_reduction() {
        for values in [
            vec![f64::NAN, 1.0, 2.0],
            vec![1.0, f64::NAN, 2.0],
            vec![1.0, 2.0, f64::NAN],
            vec![f64::NAN],
        ] {
            let values = NumericSequence::new(values);
            assert!(values.sum().is_nan());
            assert!(values.mean().unwrap().is_nan());
            assert!(values.min().unwrap().is_nan());
            assert!(values.max().unwrap().is_nan());
            assert!(min(&values).unwrap().is_nan());
            assert!(max(&values).unwrap().is_nan());
        }
        let float32 = NumericSequence::new(vec![1.0_f32, f32::NAN]);
        assert!(float32.sum().is_nan());
        assert!(float32.mean().unwrap().is_nan());
        assert!(float32.min().unwrap().is_nan());
        assert!(float32.max().unwrap().is_nan());
    }

    /// Retains the first signed-zero representation when comparisons tie.
    #[test]
    fn extrema_retain_first_values_on_ties() {
        for first in [0.0_f64, -0.0_f64] {
            let values = NumericSequence::new(vec![first, -first]);
            assert_eq!(values.min().unwrap().to_bits(), first.to_bits());
            assert_eq!(values.max().unwrap().to_bits(), first.to_bits());
        }
        let nan = f64::from_bits(0x7ff8_0000_0000_0001);
        let values = NumericSequence::new(vec![1.0, nan, f64::NAN]);
        assert_eq!(values.min().unwrap().to_bits(), nan.to_bits());
        assert_eq!(values.max().unwrap().to_bits(), nan.to_bits());
    }

    /// Allows infinite inputs and arithmetic overflow without validation errors.
    #[test]
    fn infinity_and_overflow_follow_float_arithmetic() {
        let values = NumericSequence::new(vec![1.0, f64::INFINITY]);
        assert_eq!(values.sum(), f64::INFINITY);
        assert_eq!(values.mean(), Some(f64::INFINITY));
        assert_eq!(values.min(), Some(1.0));
        assert_eq!(values.max(), Some(f64::INFINITY));
        let mixed = NumericSequence::new(vec![f64::NEG_INFINITY, f64::INFINITY]);
        assert!(mixed.sum().is_nan());
        assert!(mixed.mean().unwrap().is_nan());
        assert_eq!(mixed.min(), Some(f64::NEG_INFINITY));
        assert_eq!(mixed.max(), Some(f64::INFINITY));
        let overflow = NumericSequence::new(vec![f64::MAX, f64::MAX]);
        assert_eq!(overflow.sum(), f64::INFINITY);
        assert_eq!(overflow.mean(), Some(f64::INFINITY));
    }

    /// Makes source-order accumulation an observable numerical contract.
    #[test]
    fn sum_accumulates_in_source_order() {
        let first = NumericSequence::new(vec![1e16_f64, 1.0, -1e16]);
        let second = NumericSequence::new(vec![1e16_f64, -1e16, 1.0]);
        assert_eq!(first.sum(), 0.0);
        assert_eq!(second.sum(), 1.0);
    }

    /// Checks single-value reductions and fractional integer means.
    #[test]
    fn singleton_and_fractional_reductions() {
        let single = NumericSequence::new(vec![-3_i32]);
        assert_eq!(single.sum(), -3.0);
        assert_eq!(single.mean(), Some(-3.0));
        assert_eq!(single.min(), Some(-3));
        assert_eq!(single.max(), Some(-3));
        assert_eq!(NumericSequence::new(vec![1_i32, 2]).mean(), Some(1.5));
    }
}
