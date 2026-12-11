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

//! Defines numeric observations, storage, and sequence extension methods.
//!
//! [`NumericSequence<T>`] delegates its vector storage to [`VecSequence<T>`].
//! [`NumericSequenceExt`] forwards calculations to [`super::statistics`], keeping
//! numerical definitions separate from the pure statistical implementations.

use super::statistics::{self, StatisticsError};
use crate::core::anchor::{Anchor, AnchoredSequence};
use crate::core::sequence::{Sequence, SequenceError, VecSequence};

/// Converts a numeric observation to the representation used by calculations.
///
/// All primitive integer and floating-point types implement this trait. Sums and
/// means, moments, and arithmetic transformations use `f64`, so integers above `2^53` may lose
/// precision during conversion.
///
/// Custom implementations need to define both their ordering and numeric conversion.
///
/// # Examples
///
/// ```
/// use techseq::Numeric;
///
/// assert_eq!(42_i64.to_f64(), 42.0);
/// assert_eq!(1.5_f32.to_f64(), 1.5);
/// ```
pub trait Numeric: Copy + PartialOrd {
    /// Converts the observation to `f64`.
    ///
    /// Calculations use this conversion for arithmetic and for detecting NaN.
    /// Integer conversion may round, while NaN and infinity remain permitted.
    /// Custom implementations should expose their numeric NaN state here.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::Numeric;
    ///
    /// assert_eq!(7_u32.to_f64(), 7.0);
    /// assert!(f64::NAN.to_f64().is_nan());
    /// ```
    fn to_f64(self) -> f64;
}

macro_rules! impl_numeric {
    ($($number:ty),+ $(,)?) => {
        $(
            impl Numeric for $number {
                fn to_f64(self) -> f64 {
                    self as f64
                }
            }
        )+
    };
}

impl_numeric!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64,
);

/// Stores numeric observations using a vector-backed sequence.
///
/// `NumericSequence<T>` delegates storage to [`VecSequence<T>`] and preserves its
/// input type and order.
///
/// # Notes
///
/// - Generic transformations return `VecSequence<U>` rather than requiring their
///   results to remain numeric.
///
/// - Construction accepts empty data, NaN, and infinity. Reductions document how
///   these values propagate.
///
/// - Import [`NumericSequenceExt`] for reductions.
///
/// # Examples
///
/// ```
/// use techseq::{NumericSequence, NumericSequenceExt, Sequence};
///
/// let values = NumericSequence::new(vec![1_i32, 2, 3]);
/// assert_eq!(values.mean(), Some(2.0));
/// assert_eq!(values.apply(|value| *value > 1).as_slice(), &[false, true, true]);
///
/// let collected: NumericSequence<_> = (1..=3).collect();
/// assert_eq!(collected.into_vec(), vec![1, 2, 3]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumericSequence<T: Numeric> {
    values: VecSequence<T>,
}

impl<T: Numeric> NumericSequence<T> {
    /// Takes ownership of numeric values without validating or converting them.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{NumericSequence, Sequence};
    ///
    /// let values = NumericSequence::new(vec![1.0, f64::INFINITY]);
    /// assert_eq!(values.get(1), Some(&f64::INFINITY));
    /// assert!(NumericSequence::new(vec![f64::NAN]).first().unwrap().is_nan());
    /// ```
    pub fn new(values: Vec<T>) -> Self {
        Self {
            values: VecSequence::new(values),
        }
    }

    /// Returns the original numeric vector by consuming the wrapper.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::NumericSequence;
    ///
    /// let values = NumericSequence::new(vec![10_u64, 20]);
    /// assert_eq!(values.into_vec(), vec![10_u64, 20]);
    /// ```
    pub fn into_vec(self) -> Vec<T> {
        self.values.into_vec()
    }
}

impl<T: Numeric> From<Vec<T>> for NumericSequence<T> {
    fn from(values: Vec<T>) -> Self {
        Self::new(values)
    }
}

impl<T: Numeric> FromIterator<T> for NumericSequence<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
    }
}

impl<T: Numeric> IntoIterator for NumericSequence<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'a, T: Numeric> IntoIterator for &'a NumericSequence<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<T: Numeric> Sequence for NumericSequence<T> {
    type Element = T;

    fn as_slice(&self) -> &[T] {
        self.values.as_slice()
    }
}

/// Supplies reductions and transforms for numeric sequences.
///
/// This extension applies to [`NumericSequence<T>`], numeric [`VecSequence<T>`]
/// values, standard collection adapters, and borrowed windows.
///
/// Calculations share their implementations with the free functions,
/// so method calls and [`Sequence::apply`] composition have identical semantics.
///
/// # Examples
///
/// ```
/// use techseq::{NumericSequenceExt, Sequence, VecSequence};
///
/// let values = VecSequence::new(vec![1, 2, 3, 4]);
/// assert_eq!(values.mean(), Some(2.5));
/// let means = values.window(2)?.apply(|window| window.mean());
/// assert_eq!(means.as_slice(), &[Some(1.5), Some(2.5), Some(3.5)]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub trait NumericSequenceExt: Sequence
where
    Self::Element: Numeric,
{
    /// Locates the first smallest observation in this sequence.
    ///
    /// Returns a zero-based local index, preserving original numeric comparisons.
    /// Empty input returns `None`; the first NaN takes precedence over ordinary
    /// extrema. See [`statistics::argmin`] for the shared selection contract.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::NumericSequenceExt;
    /// assert_eq!([3, 1, 1].argmin(), Some(1));
    /// ```
    fn argmin(&self) -> Option<usize> {
        statistics::argmin(self)
    }

    /// Locates the smallest observation with a chosen tie policy.
    ///
    /// First/last ties use original numeric equality, including signed zeros.
    /// Empty input returns `None`; NaN always selects the first NaN, independently
    /// of the policy. See [`statistics::argmin_with_tie`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{NumericSequenceExt, TieBreak};
    /// assert_eq!([3, 1, 1].argmin_with_tie(TieBreak::Last), Some(2));
    /// ```
    fn argmin_with_tie(&self, tie_break: statistics::TieBreak) -> Option<usize> {
        statistics::argmin_with_tie(self, tie_break)
    }

    /// Locates the first largest observation in this sequence.
    ///
    /// Returns a zero-based local index, preserving original numeric comparisons.
    /// Empty input returns `None`; the first NaN takes precedence over ordinary
    /// extrema. See [`statistics::argmax`] for the shared selection contract.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::NumericSequenceExt;
    /// assert_eq!([3, 1, 3].argmax(), Some(0));
    /// ```
    fn argmax(&self) -> Option<usize> {
        statistics::argmax(self)
    }

    /// Locates the largest observation with a chosen tie policy.
    ///
    /// First/last ties use original numeric equality, including signed zeros.
    /// Empty input returns `None`; NaN always selects the first NaN, independently
    /// of the policy. See [`statistics::argmax_with_tie`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{NumericSequenceExt, TieBreak};
    /// assert_eq!([3, 1, 3].argmax_with_tie(TieBreak::Last), Some(2));
    /// ```
    fn argmax_with_tie(&self, tie_break: statistics::TieBreak) -> Option<usize> {
        statistics::argmax_with_tie(self, tie_break)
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
    ///
    /// # See also
    ///
    /// - [`statistics::exp`]
    fn exp(&self) -> VecSequence<f64> {
        statistics::exp(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::quantile`]
    fn quantile(&self, q: f64) -> Result<Option<f64>, StatisticsError> {
        statistics::quantile(self, q)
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
    ///
    /// - [`statistics::median`]
    /// - [`statistics::quantile`].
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
    fn median(&self) -> Option<f64> {
        statistics::median(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::mode`]
    fn mode(&self) -> VecSequence<Self::Element> {
        statistics::mode(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::mean_absolute_deviation`]
    fn mean_absolute_deviation(&self) -> Option<f64> {
        statistics::mean_absolute_deviation(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::sma`]
    fn sma<P: TryInto<usize>>(&self, period: P) -> Result<VecSequence<f64>, SequenceError> {
        statistics::sma(self, period)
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
    ///
    /// # See also
    ///
    /// - [`statistics::ema`]
    fn ema<P: TryInto<usize>>(&self, period: P) -> Result<VecSequence<f64>, SequenceError> {
        statistics::ema(self, period)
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
    ///
    /// # See also
    ///
    /// - [`statistics::lag_diff`]
    fn lag_diff<P: TryInto<usize>>(&self, lag: P) -> Result<VecSequence<f64>, SequenceError> {
        statistics::lag_diff(self, lag)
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
    ///
    /// # See also
    ///
    /// - [`statistics::log_return`]
    fn log_return<P: TryInto<usize>>(&self, lag: P) -> Result<VecSequence<f64>, SequenceError> {
        statistics::log_return(self, lag)
    }

    /// Calculates fractional rates of change through log returns.
    ///
    /// Composes [`statistics::log_return`] with [`statistics::exp`] and subtracts one: `0.10` means 10%.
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
    ///
    /// # See also
    ///
    /// - [`statistics::roc`]
    fn roc<P: TryInto<usize>>(&self, lag: P) -> Result<VecSequence<f64>, SequenceError> {
        statistics::roc(self, lag)
    }

    /// Calculates fractional price returns relative to the first observation.
    ///
    /// # Notes
    /// - F64 conversion happens during calculation, so large integers may lose precision.
    /// - Fractions, conversion loss, and log/exp rounding follow [`statistics::roc`].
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
    ///
    /// # See also
    ///
    /// - [`statistics::roi`]
    fn roi(&self) -> VecSequence<f64> {
        statistics::roi(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::sum`]
    fn sum(&self) -> f64 {
        statistics::sum(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::mean`]
    fn mean(&self) -> Option<f64> {
        statistics::mean(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::min`]
    fn min(&self) -> Option<Self::Element> {
        statistics::min(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::max`]
    fn max(&self) -> Option<Self::Element> {
        statistics::max(self)
    }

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
    ///
    /// # See also
    ///
    /// - [`statistics::log`]
    fn log(&self, base: f64) -> Result<VecSequence<f64>, StatisticsError> {
        statistics::log(self, base)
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
    ///
    /// # See also
    ///
    /// - [`statistics::ln`]
    fn ln(&self) -> VecSequence<f64> {
        statistics::ln(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::nth_diff`]
    fn nth_diff(&self, n: usize) -> VecSequence<f64> {
        statistics::nth_diff(self, n)
    }

    /// Calculates the first adjacent discrete difference.
    ///
    /// This delegates to [`statistics::nth_diff`] with order one.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{diff, NumericSequence, Sequence};
    ///
    /// let values = NumericSequence::new(vec![1, 4, 9, 16]);
    /// assert_eq!(diff(&values).as_slice(), &[3.0, 5.0, 7.0]);
    /// ```
    ///
    /// # See also
    ///
    /// - [`statistics::diff`]
    fn diff(&self) -> VecSequence<f64> {
        statistics::diff(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::moment`]
    fn moment(&self, n: usize) -> Option<f64> {
        statistics::moment(self, n)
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
    ///
    /// # See also
    ///
    /// - [`statistics::central_moment`]
    fn central_moment(&self, n: usize) -> Option<f64> {
        statistics::central_moment(self, n)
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
    ///
    /// # See also
    ///
    /// - [`statistics::var`]
    fn var(&self) -> Option<f64> {
        statistics::var(self)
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
    ///
    /// # See also
    ///
    /// - [`statistics::sd`]
    fn sd(&self) -> Option<f64> {
        statistics::sd(self)
    }
}

impl<S> NumericSequenceExt for S
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
}

impl<T: Numeric> AnchoredSequence<'_, T> {
    /// Anchors the first smallest observation in a sequence view.
    ///
    /// Positions are local to the view they belong.
    ///
    /// Ties, including signed zeros, retain their first position. For choosing different
    /// tie policy, check [`statistics::min_anchor_with_tie`].
    ///
    /// # Notes
    /// - The returned handle borrows both its view and observation, and uses the same
    ///   selection policy as [`statistics::argmin`].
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
    ///
    /// # See also
    ///
    /// - [`statistics::min_anchor`]
    pub fn min_anchor(&self) -> Option<Anchor<'_, T>> {
        statistics::min_anchor(self)
    }

    /// Anchors the smallest observation using an explicit tie policy.
    ///
    /// Positions are local to the view they belong.
    ///
    /// # Notes
    /// - The returned handle borrows both its view and observation, and uses the same
    ///   selection policy as [`statistics::argmin_with_tie`].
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
    ///
    /// # See also
    ///
    /// - [`statistics::min_anchor_with_tie`]
    pub fn min_anchor_with_tie(&self, tie_break: statistics::TieBreak) -> Option<Anchor<'_, T>> {
        statistics::min_anchor_with_tie(self, tie_break)
    }

    /// Anchors the first largest observation in a sequence view.
    ///
    /// Positions are local to the view they belong.
    ///
    /// Ties, including signed zeros, retain their first position. For choosing different
    /// tie policy, check [`statistics::max_anchor_with_tie`].
    ///
    /// # Notes
    /// - The returned handle borrows both its view and observation, and uses the same
    ///   selection policy as [`statistics::argmax`].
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
    ///
    /// # See also
    ///
    /// - [`statistics::max_anchor`]
    pub fn max_anchor(&self) -> Option<Anchor<'_, T>> {
        statistics::max_anchor(self)
    }

    /// Anchors the largest observation using an explicit tie policy.
    ///
    /// Positions are local to the view they belong.
    ///
    /// # Notes
    /// - The returned handle borrows both its view and observation, and uses the same
    ///   selection policy as [`statistics::argmax_with_tie`].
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
    ///
    /// # See also
    ///
    /// - [`statistics::max_anchor_with_tie`]
    pub fn max_anchor_with_tie(&self, tie_break: statistics::TieBreak) -> Option<Anchor<'_, T>> {
        statistics::max_anchor_with_tie(self, tie_break)
    }
}

#[cfg(test)]
mod tests {
    use super::super::statistics::{max, mean, min, sum};
    use super::*;

    /// Exercises every new extension method through the shared numeric contract.
    #[test]
    fn statistical_extensions_work_on_each_sequence_adapter() {
        /// Checks the public statistical methods against known values.
        fn check<S: Sequence<Element = f64>>(source: &S) {
            assert_eq!(source.moment(2), Some(14.0 / 3.0));
            assert_eq!(source.central_moment(2), Some(2.0 / 3.0));
            assert_eq!(source.var(), Some(2.0 / 3.0));
            assert!((source.sd().unwrap() - 0.816496580927726).abs() < 1e-12);
            assert_eq!(source.diff().as_slice(), &[1.0, 1.0]);
            assert_eq!(source.nth_diff(2).as_slice(), &[0.0]);
            assert_eq!(source.ln().len(), 3);
            assert_eq!(source.ln().first(), Some(&0.0));
            let base_two = source.log(2.0).unwrap();
            assert_eq!(base_two.first(), Some(&0.0));
            assert!((base_two.get(1).unwrap() - 1.0).abs() < 1e-12);
            assert_eq!(source.log(1.0), Err(StatisticsError::InvalidLogBase));
        }
        let vector = vec![1.0, 2.0, 3.0];
        let array = [1.0, 2.0, 3.0];
        check(&vector);
        check(&array);
        check(&vector.as_slice());
        check(&&array);
        check(&VecSequence::new(vec![1.0, 2.0, 3.0]));
        check(&NumericSequence::new(vec![1.0, 2.0, 3.0]));
        let windows = array.window(3).unwrap();
        check(windows.first().unwrap());
    }

    /// Confirms transformations retain generic numerical extension methods.
    #[test]
    fn transformed_sequences_remain_numerically_composable() {
        let source = NumericSequence::new(vec![1_i32, 4, 9, 16]);
        let transformed: VecSequence<f64> = source.diff();
        assert_eq!(transformed.mean(), Some(5.0));
        assert_eq!(transformed.var(), Some(8.0 / 3.0));
        assert_eq!(transformed.diff().as_slice(), &[2.0, 2.0]);
        let rolling = source.window(3).unwrap().apply(|window| window.var());
        for (actual, expected) in rolling.iter().zip([98.0 / 9.0, 218.0 / 9.0]) {
            assert!((actual.unwrap() - expected).abs() < 1e-12);
        }
        assert_eq!(source.as_slice(), &[1, 4, 9, 16]);
    }

    /// Checks all supported primitive types through the numeric wrapper.
    #[test]
    fn primitive_numbers_share_the_reduction_contract() {
        macro_rules! check {
            ($($number:ty),+ $(,)?) => {$(
                let values = NumericSequence::new(vec![1 as $number, 2 as $number, 4 as $number]);
                assert_eq!(values.sum(), 7.0);
                assert_eq!(values.mean(), Some(7.0 / 3.0));
                assert_eq!(values.min(), Some(1 as $number));
                assert_eq!(values.max(), Some(4 as $number));
                assert_eq!((7 as $number).to_f64(), 7.0);
            )+};
        }
        check!(
            i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
        );
    }

    /// Confirms numeric methods remain available on generic transformed results.
    #[test]
    fn wrapper_and_generic_sequences_interoperate() {
        let numeric = NumericSequence::from(vec![1_i32, 2, 3]);
        let mapped: VecSequence<i32> = numeric.apply(|value| value * 2);
        assert_eq!(mapped.mean(), Some(4.0));
        assert_eq!(numeric.filter(|value| *value > 1).mean(), Some(2.5));
        let windows = mapped.window(2).unwrap();
        assert_eq!(
            windows.apply(|window| window.mean()).as_slice(),
            &[Some(3.0), Some(5.0)]
        );
        let flags: VecSequence<bool> = numeric.apply(|value| *value > 1);
        assert_eq!(flags.as_slice(), &[false, true, true]);
        assert_eq!(numeric.len(), 3);
    }

    /// Verifies numeric iteration, collection, and vector roundtrip ownership.
    #[test]
    fn numeric_iteration_and_construction_preserve_storage() {
        let vector = vec![1_i32, 2, 3];
        let allocation = vector.as_ptr();
        let values = NumericSequence::from(vector);
        assert_eq!(values.as_slice().as_ptr(), allocation);
        let mut total = 0;
        for value in &values {
            total += value;
        }
        assert_eq!(total, 6);
        assert_eq!(values.len(), 3);
        let vector = values.into_vec();
        assert_eq!(vector.as_ptr(), allocation);
        let collected: NumericSequence<_> = vector.into_iter().collect();
        assert_eq!(
            collected.into_iter().collect::<VecSequence<_>>().as_slice(),
            &[1, 2, 3]
        );
        let empty: NumericSequence<i32> = std::iter::empty().collect();
        assert!(empty.is_empty());
    }

    /// Confirms numeric reductions work on every standard Sequence adapter.
    #[test]
    fn standard_collections_support_numeric_extensions() {
        /// Checks free functions and methods through a generic adapter.
        fn check<S: Sequence<Element = f64>>(values: &S) {
            assert_eq!(values.sum(), sum(values));
            assert_eq!(values.mean(), mean(values));
            assert_eq!(values.min(), min(values));
            assert_eq!(values.max(), max(values));
            assert_eq!(values.mean(), Some(2.0));
        }
        let vector = vec![1.0, 2.0, 3.0];
        let array = [1.0, 2.0, 3.0];
        check(&vector);
        check(&array);
        check(&vector.as_slice());
        check(&&array);
        check(&VecSequence::new(vec![1.0, 2.0, 3.0]));
        check(&NumericSequence::new(vec![1.0, 2.0, 3.0]));
    }
}
