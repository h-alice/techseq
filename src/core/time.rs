//! Stores contiguous observations on strictly increasing UTC clocks.

use crate::{MultiPoint, MultiSequenceError, Numeric, NumericSequence, Sequence, VecSequence};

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
    /// Use numerical extensions on this projection and attach shortened
    /// results at their source endpoints with [`Self::with_values_at`].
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
