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

//! Stores contiguous observations on strictly increasing UTC clocks.

use super::numerical::statistics;
use super::sequence::validate_period;
use crate::{
    MultiPoint, MultiSequenceError, Numeric, NumericSequence, Sequence, SequenceError, VecSequence,
};

/// Identifies a UTC instant at Chrono's native precision.
pub type UtcTimestamp = chrono::DateTime<chrono::Utc>;

/// Associates a generic value with its observation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimedValue<T> {
    /// The original time of the observation.
    pub timestamp: UtcTimestamp,
    /// The payload at this timestamp.
    pub value: T,
}

impl<T> MultiPoint for TimedValue<T> {
    type Fields = (UtcTimestamp, T);
    fn into_fields(self) -> Self::Fields {
        (self.timestamp, self.value)
    }
    fn from_fields((timestamp, value): Self::Fields) -> Self {
        Self { timestamp, value }
    }
}

/// Describes a rejected timestamped sequence operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeError {
    /// Aligned columns have different lengths.
    Columns(MultiSequenceError),
    /// A timestamp repeats or precedes its predecessor.
    NonIncreasingTimestamp {
        /// The index of the second timestamp in the offending pair.
        index: usize,
    },
    /// Two equally long clocks differ.
    ClockMismatch {
        /// The first index where their instants differ.
        index: usize,
    },
    /// The requested result range falls outside the source clock.
    ResultRange {
        /// The requested first index.
        start: usize,
        /// The number of values to attach.
        length: usize,
    },
}

impl std::fmt::Display for TimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Columns(e) => e.fmt(f),
            Self::NonIncreasingTimestamp { index } => {
                write!(f, "timestamp at index {index} must follow its predecessor")
            }
            Self::ClockMismatch { index } => write!(f, "timestamp mismatch at index {index}"),
            Self::ResultRange { start, length } => {
                write!(f, "cannot attach {length} values to clock at index {start}")
            }
        }
    }
}
impl std::error::Error for TimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Columns(e) => Some(e),
            _ => None,
        }
    }
}
impl From<MultiSequenceError> for TimeError {
    fn from(error: MultiSequenceError) -> Self {
        Self::Columns(error)
    }
}

pub(super) fn check_order(times: impl IntoIterator<Item = UtcTimestamp>) -> Result<(), TimeError> {
    let mut previous = None;
    for (index, time) in times.into_iter().enumerate() {
        if previous.is_some_and(|p| time <= p) {
            return Err(TimeError::NonIncreasingTimestamp { index });
        }
        previous = Some(time);
    }
    Ok(())
}

pub(super) fn check_length(column: usize, expected: usize, actual: usize) -> Result<(), TimeError> {
    if expected != actual {
        return Err(MultiSequenceError::LengthMismatch {
            column,
            expected,
            actual,
        }
        .into());
    }
    Ok(())
}

/// Owns contiguous generic observations with a strictly increasing UTC clock.
///
/// Generic sequence transforms produce ordinary vector sequences. Use the
/// time-preserving methods when the result needs its source timestamps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimeSeries<T> {
    rows: Vec<TimedValue<T>>,
}

impl<T> TimeSeries<T> {
    /// Creates a series from rows already in chronological order.
    ///
    /// Preserves order and values. An empty clock is valid.
    ///
    /// # Errors
    ///
    /// Reports the first duplicate or decreasing timestamp.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, TimedValue, UtcTimestamp, Sequence};
    /// let timestamp = UtcTimestamp::from_timestamp_secs(10).unwrap();
    /// let series = TimeSeries::try_new(vec![TimedValue { timestamp, value: true }])?;
    /// assert!(series.first().unwrap().value);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn try_new(rows: Vec<TimedValue<T>>) -> Result<Self, TimeError> {
        check_order(rows.iter().map(|row| row.timestamp))?;
        Ok(Self { rows })
    }

    /// Moves timestamps and values into checked timed rows.
    ///
    /// Pairs values positionally and preserves the original timestamps.
    ///
    /// # Errors
    ///
    /// Rejects unequal column lengths before checking timestamp order.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let series = TimeSeries::from_columns([time], [7])?;
    /// assert_eq!(series.first().unwrap().value, 7);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn from_columns<D, S>(timestamps: D, values: S) -> Result<Self, TimeError>
    where
        D: Sequence<Element = UtcTimestamp> + IntoIterator<Item = UtcTimestamp>,
        S: Sequence<Element = T> + IntoIterator<Item = T>,
    {
        Self::try_new(
            crate::zip((timestamps, values))?
                .into_iter()
                .map(|(timestamp, value)| TimedValue { timestamp, value })
                .collect(),
        )
    }

    /// Copies the timestamps into an owned sequence.
    ///
    /// The returned column keeps full UTC precision and row order.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// assert_eq!(TimeSeries::from_columns([time], [7])?.timestamps().as_slice(), &[time]);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn timestamps(&self) -> VecSequence<UtcTimestamp> {
        self.apply(|row| row.timestamp)
    }

    /// Maps the payload at every timestamp.
    ///
    /// Visits rows once in order and preserves the original clock, even when
    /// the callback changes the value type.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let labels = TimeSeries::from_columns([time], [7])?.map_values(|x| x.to_string());
    /// assert_eq!(labels.first().unwrap().value, "7");
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn map_values<U, F: FnMut(&T) -> U>(&self, mut map: F) -> TimeSeries<U> {
        TimeSeries {
            rows: self
                .iter()
                .map(|row| TimedValue {
                    timestamp: row.timestamp,
                    value: map(&row.value),
                })
                .collect(),
        }
    }

    /// Copies selected values and their timestamps into a new series.
    ///
    /// Calls the predicate once per row in order and clones retained values.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let series = TimeSeries::from_columns([time], [7])?;
    /// assert!(series.filter_values(|&x| x < 0).is_empty());
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn filter_values<F: FnMut(&T) -> bool>(&self, mut keep: F) -> Self
    where
        T: Clone,
    {
        Self {
            rows: self
                .iter()
                .filter(|row| keep(&row.value))
                .cloned()
                .collect(),
        }
    }

    /// Attaches owned results to consecutive source timestamps.
    ///
    /// The first result uses the specified zero-based index, which lets a
    /// caller attach compact results after a warm-up.
    ///
    /// # Errors
    ///
    /// Rejects a range outside the clock. An empty range can start at len.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp, Sequence};
    /// let times = [1, 9].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times, [7, 8])?;
    /// assert_eq!(series.with_values_at(1, [7.5])?.first().unwrap().timestamp, times[1]);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn with_values_at<U, S>(&self, start: usize, values: S) -> Result<TimeSeries<U>, TimeError>
    where
        S: Sequence<Element = U> + IntoIterator<Item = U>,
    {
        attach(
            self.rows.iter().map(|row| row.timestamp),
            self.len(),
            start,
            values,
        )
    }

    /// Combines two exactly aligned series into timed pairs.
    ///
    /// The output preserves the common clock and clones both payloads.
    ///
    /// # Errors
    ///
    /// Checks column lengths before reporting the first unequal timestamp.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let a = TimeSeries::from_columns([time], [7])?;
    /// let b = TimeSeries::from_columns([time], [true])?;
    /// assert_eq!(a.zip_exact(&b)?.first().unwrap().value, (7, true));
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn zip_exact<U: Clone>(
        &self,
        other: &TimeSeries<U>,
    ) -> Result<TimeSeries<(T, U)>, TimeError>
    where
        T: Clone,
    {
        self.check_clock(other)?;
        Ok(TimeSeries {
            rows: self
                .iter()
                .zip(other.iter())
                .map(|(left, right)| TimedValue {
                    timestamp: left.timestamp,
                    value: (left.value.clone(), right.value.clone()),
                })
                .collect(),
        })
    }

    pub(crate) fn check_clock<U>(&self, other: &TimeSeries<U>) -> Result<(), TimeError> {
        check_length(1, self.len(), other.len())?;
        if let Some(index) = self
            .iter()
            .zip(other.iter())
            .position(|(a, b)| a.timestamp != b.timestamp)
        {
            return Err(TimeError::ClockMismatch { index });
        }
        Ok(())
    }
}

/// Pairs owned values with a consecutive slice of an existing clock.
///
/// # Errors
///
/// Returns [`TimeError::ResultRange`] if the requested range falls outside the
/// declared clock length, the clock iterator ends before all values can be paired,
/// or the owning iterator yields a different number of values than the sequence length.
pub(super) fn attach<T, S>(
    timestamps: impl Iterator<Item = UtcTimestamp>,
    source_len: usize,
    start: usize,
    values: S,
) -> Result<TimeSeries<T>, TimeError>
where
    S: Sequence<Element = T> + IntoIterator<Item = T>,
{
    let length = values.len();

    // Prepare error in case needed
    let error = TimeError::ResultRange { start, length };
    if start > source_len || length > source_len - start {
        return Err(error);
    }
    let mut times = timestamps.skip(start).take(length);
    let mut rows = Vec::with_capacity(length);
    for value in values {
        rows.push(TimedValue {
            timestamp: times.next().ok_or(error)?,
            value,
        });
    }
    if rows.len() != length {
        return Err(error);
    }
    Ok(TimeSeries { rows })
}

impl<T: Numeric> TimeSeries<T> {
    /// Copies numeric payloads into a contiguous numerical sequence.
    ///
    /// If client want to use numerical extensions on this projection, for
    /// calculations such as scalar reductions. Attach custom results
    /// with [`Self::with_values_at`].
    ///
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// assert_eq!(TimeSeries::from_columns([time], [7])?.values().as_slice(), &[7]);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn values(&self) -> NumericSequence<T> {
        self.iter().map(|row| row.value).collect()
    }

    /// Calculates the natural logarithm of every observation.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30, 31].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times, [1, 4, 0, -1])?;
    /// let logged = series.ln();
    /// assert_eq!(logged.timestamps().as_slice(), &times);
    /// let values = logged.values();
    /// assert_eq!(values.get(0), Some(&0.0));
    /// assert!((values.get(1).unwrap() - 4.0_f64.ln()).abs() < 1e-12);
    /// assert_eq!(values.get(2), Some(&f64::NEG_INFINITY));
    /// assert!(values.get(3).unwrap().is_nan());
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    /// # See also
    ///
    /// - [`statistics::ln`]
    pub fn ln(&self) -> TimeSeries<f64> {
        self.map_values(|value| value.to_f64().ln())
    }

    /// Calculates a trailing simple moving average on the source clock.
    ///
    /// Uses [`statistics::sma`] and timestamps each complete window at its
    /// final observation, starting at index `period - 1`.
    ///
    /// Insufficient history yields an empty series.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] for a zero, negative, or
    /// unrepresentable period, even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [2, 4, 8])?;
    /// let averages = closes.sma(2)?;
    /// assert_eq!(averages.timestamps().as_slice(), &times[1..]);
    /// assert_eq!(averages.values().as_slice(), &[3.0, 6.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    /// # See also
    ///
    /// - [`statistics::sma`]
    pub fn sma(&self, period: impl TryInto<usize>) -> Result<TimeSeries<f64>, SequenceError> {
        let period = validate_period(period)?;
        let values = statistics::sma(&self.values(), period)?;
        Ok(self.attach_numeric_suffix(period - 1, values))
    }

    /// Calculates a recursive exponential moving average on the source clock.
    ///
    /// Uses [`statistics::ema`], starting at index `period - 1`.
    ///
    /// Insufficient history yields an empty series.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] for a zero, negative, or
    /// unrepresentable period, even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30, 31, 50].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [1, 2, 3, 8, 5])?;
    /// let averages = closes.ema(3)?;
    /// assert_eq!(averages.timestamps().as_slice(), &times[2..]);
    /// assert_eq!(averages.values().as_slice(), &[2.0, 5.0, 5.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # See also
    ///
    /// - [`statistics::ema`]
    pub fn ema(&self, period: impl TryInto<usize>) -> Result<TimeSeries<f64>, SequenceError> {
        let period = validate_period(period)?;
        let values = statistics::ema(&self.values(), period)?;
        Ok(self.attach_numeric_suffix(period - 1, values))
    }

    /// Calculates adjacent differences on the source clock.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [1, 4, 9])?;
    /// let changes = closes.diff();
    /// assert_eq!(changes.first().unwrap().timestamp, times[1]);
    /// assert_eq!(changes.values().as_slice(), &[3.0, 5.0]);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    ///
    /// # See also
    ///
    /// - [`Self::nth_diff`]
    pub fn diff(&self) -> TimeSeries<f64> {
        self.nth_diff(1)
    }

    /// Calculates repeated adjacent differences on the source clock.
    ///
    /// Uses [`statistics::nth_diff`], starting at source index `order`.
    ///
    /// An order at least as large as the source length yields an empty series.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [1, 4, 9])?;
    /// let second = closes.nth_diff(2);
    /// assert_eq!(second.timestamps().as_slice(), &times[2..]);
    /// assert_eq!(second.values().as_slice(), &[2.0]);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    ///
    /// # See also
    ///
    /// - [`statistics::nth_diff`]
    pub fn nth_diff(&self, order: usize) -> TimeSeries<f64> {
        self.attach_numeric_suffix(order, statistics::nth_diff(&self.values(), order))
    }

    /// Calculates endpoint differences across an observation lag.
    ///
    /// Uses [`statistics::lag_diff`] to subtract the value `lag` observations
    /// back and timestamps the result at the later observation.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] for a zero, negative, or
    /// unrepresentable lag, even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [1, 4, 9])?;
    /// let changes = closes.lag_diff(2)?;
    /// assert_eq!(changes.timestamps().as_slice(), &times[2..]);
    /// assert_eq!(changes.values().as_slice(), &[8.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # See also
    ///
    /// - [`statistics::lag_diff`]
    pub fn lag_diff(&self, lag: impl TryInto<usize>) -> Result<TimeSeries<f64>, SequenceError> {
        let lag = validate_period(lag)?;
        let values = statistics::lag_diff(&self.values(), lag)?;
        Ok(self.attach_numeric_suffix(lag, values))
    }

    /// Calculates log returns across an observation lag.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] for a zero, negative, or
    /// unrepresentable lag, even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [1, 2, 4])?;
    /// let returns = closes.log_return(2)?;
    /// let result = returns.first().unwrap();
    /// assert_eq!(result.timestamp, times[2]);
    /// assert!((result.value - 4.0_f64.ln()).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # See also
    ///
    /// - [`statistics::log_return`]
    pub fn log_return(&self, lag: impl TryInto<usize>) -> Result<TimeSeries<f64>, SequenceError> {
        let lag = validate_period(lag)?;
        let values = statistics::log_return(&self.values(), lag)?;
        Ok(self.attach_numeric_suffix(lag, values))
    }

    /// Calculates fractional rates of change across an observation lag.
    ///
    /// Uses [`statistics::roc`] and keeps the timestamp of each later endpoint,
    /// starting at source index `lag` when enough observations exist.
    ///
    /// For example, a value of `0.10` means a 10% increase.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] for a zero, negative, or
    /// unrepresentable lag, even on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [100, 110, 99])?;
    /// let changes = closes.roc(1)?;
    /// assert_eq!(changes.timestamps().as_slice(), &times[1..]);
    /// assert!((changes.first().unwrap().value - 0.10).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # See also
    ///
    /// - [`statistics::roc`]
    pub fn roc(&self, lag: impl TryInto<usize>) -> Result<TimeSeries<f64>, SequenceError> {
        let lag = validate_period(lag)?;
        let values = statistics::roc(&self.values(), lag)?;
        Ok(self.attach_numeric_suffix(lag, values))
    }

    /// Calculates fractional returns relative to the first observation.
    ///
    /// Uses [`statistics::roi`] and keeps the entire source timestamp, including
    /// the baseline observation.
    ///
    /// A value of `0.10` means a 10% increase.
    ///
    /// Empty input yields an empty series.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 30].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let closes = TimeSeries::from_columns(times, [100, 110, 99])?;
    /// let returns = closes.roi();
    /// assert_eq!(returns.timestamps().as_slice(), &times);
    /// assert_eq!(returns.first().unwrap().value, 0.0);
    /// assert!((returns.last().unwrap().value + 0.01).abs() < 1e-12);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    ///
    /// # See also
    ///
    /// - [`statistics::roi`]
    pub fn roi(&self) -> TimeSeries<f64> {
        self.attach_numeric_suffix(0, statistics::roi(&self.values()))
    }

    /// Pairs numerical results with consecutive source timestamps from `start`.
    ///
    /// Expects one value per remaining timestamp. A start at or beyond the
    /// source length yields an empty series.
    fn attach_numeric_suffix(&self, start: usize, values: VecSequence<f64>) -> TimeSeries<f64> {
        TimeSeries {
            rows: self
                .rows
                .iter()
                .skip(start)
                .zip(values)
                .map(|(row, value)| TimedValue {
                    timestamp: row.timestamp,
                    value,
                })
                .collect(),
        }
    }
}

impl<T> Sequence for TimeSeries<T> {
    type Element = TimedValue<T>;
    fn as_slice(&self) -> &[Self::Element] {
        &self.rows
    }
}

impl<T> IntoIterator for TimeSeries<T> {
    type Item = TimedValue<T>;
    type IntoIter = std::vec::IntoIter<Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a TimeSeries<T> {
    type Item = &'a TimedValue<T>;
    type IntoIter = std::slice::Iter<'a, TimedValue<T>>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.iter()
    }
}
