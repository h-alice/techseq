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

//! Stores validated OHLCV bars and projects their dated fields.

use super::time::{attach, check_length, check_order};
use crate::{Numeric, Sequence, TimeError, TimeSeries, UtcTimestamp};

/// Explains why a candle or a dated candle operation was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandleError {
    /// A clock or result alignment check failed.
    Time(TimeError),
    /// A candle field was not finite.
    NonFiniteField {
        /// The field name.
        field: &'static str,
    },
    /// The high is below the low.
    HighBelowLow,
    /// The open or close is outside the inclusive high/low range.
    PriceOutsideRange {
        /// The field name.
        field: &'static str,
    },
    /// Volume is strictly negative.
    NegativeVolume,
}

impl std::fmt::Display for CandleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Time(e) => e.fmt(f),
            Self::NonFiniteField { field } => write!(f, "{field} must be finite"),
            Self::HighBelowLow => f.write_str("high must be at least low"),
            Self::PriceOutsideRange { field } => {
                write!(f, "{field} must be inside the low/high range")
            }
            Self::NegativeVolume => f.write_str("volume must be nonnegative"),
        }
    }
}

impl std::error::Error for CandleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Time(e) => Some(e),
            _ => None,
        }
    }
}
impl From<TimeError> for CandleError {
    fn from(error: TimeError) -> Self {
        Self::Time(error)
    }
}

/// Holds one validated UTC-dated OHLCV observation.
///
/// Prices and volume may use different numeric types. Use the getters to
/// inspect the original values without converting them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candle<P, V = P> {
    timestamp: UtcTimestamp,
    open: P,
    high: P,
    low: P,
    close: P,
    volume: V,
}

impl<P: Numeric, V: Numeric> Candle<P, V> {
    /// Constructs a bar from a UTC instant and validated OHLCV fields.
    ///
    /// Preserves original numeric precision, including finite nonpositive prices.
    ///
    /// # Errors
    ///
    /// Rejects nonfinite fields, high below low, open or close outside the
    /// inclusive range, and negative volume.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, UtcTimestamp};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bar = Candle::try_new(time, 2, 4, 1, 3, 200_u64)?;
    /// assert_eq!(bar.close(), 3);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn try_new(
        timestamp: UtcTimestamp,
        open: P,
        high: P,
        low: P,
        close: P,
        volume: V,
    ) -> Result<Self, CandleError> {
        for (field, finite) in [
            ("open", open.to_f64().is_finite()),
            ("high", high.to_f64().is_finite()),
            ("low", low.to_f64().is_finite()),
            ("close", close.to_f64().is_finite()),
            ("volume", volume.to_f64().is_finite()),
        ] {
            if !finite {
                return Err(CandleError::NonFiniteField { field });
            }
        }
        if high < low {
            return Err(CandleError::HighBelowLow);
        }
        if open < low || open > high {
            return Err(CandleError::PriceOutsideRange { field: "open" });
        }
        if close < low || close > high {
            return Err(CandleError::PriceOutsideRange { field: "close" });
        }
        if volume.to_f64() < 0.0 {
            return Err(CandleError::NegativeVolume);
        }
        Ok(Self {
            timestamp,
            open,
            high,
            low,
            close,
            volume,
        })
    }
}

/// Owns validated bars in strictly increasing UTC order.
///
/// Column projections allocate owned time series. The contiguous row slice
/// is available through [`Sequence`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandleSeries<P, V = P> {
    rows: Vec<Candle<P, V>>,
}

impl<P: Numeric, V: Numeric> CandleSeries<P, V> {
    /// Creates a candle series from ordered, validated bars.
    ///
    /// Preserves row order and accepts empty input.
    ///
    /// # Errors
    ///
    /// Returns a clock error at the first duplicate or decreasing timestamp.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{CandleSeries, Sequence};
    /// assert!(CandleSeries::<i32>::try_new(vec![])?.is_empty());
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn try_new(rows: Vec<Candle<P, V>>) -> Result<Self, CandleError> {
        check_order(rows.iter().map(|bar| bar.timestamp))?;
        Ok(Self { rows })
    }

    /// Builds bars from five exactly aligned dated columns.
    ///
    /// Checks lengths in OHLCV order, then compares all clocks to the open
    /// clock before combining values. Bar validation runs in row order.
    ///
    /// # Errors
    ///
    /// Returns a clock or length error for misaligned columns, or a field
    /// error for the first invalid bar.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{CandleSeries, TimeSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let price = TimeSeries::from_columns([time], [8])?;
    /// let volume = TimeSeries::from_columns([time], [25_u64])?;
    /// let bars = CandleSeries::from_columns(&price, &price, &price, &price, &volume)?;
    /// assert_eq!(bars.first().unwrap().volume(), 25);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_columns(
        open: &TimeSeries<P>,
        high: &TimeSeries<P>,
        low: &TimeSeries<P>,
        close: &TimeSeries<P>,
        volume: &TimeSeries<V>,
    ) -> Result<Self, CandleError> {
        for (index, length) in [high.len(), low.len(), close.len(), volume.len()]
            .into_iter()
            .enumerate()
        {
            check_length(index + 1, open.len(), length)?;
        }
        open.check_clock(high)?;
        open.check_clock(low)?;
        open.check_clock(close)?;
        open.check_clock(volume)?;
        let rows = open
            .iter()
            .enumerate()
            .map(|(index, row)| {
                Candle::try_new(
                    row.timestamp,
                    row.value,
                    high.as_slice()[index].value,
                    low.as_slice()[index].value,
                    close.as_slice()[index].value,
                    volume.as_slice()[index].value,
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { rows })
    }

    /// Projects one value per bar onto the full candle clock.
    fn project<T>(&self, field: impl FnMut(&Candle<P, V>) -> T) -> TimeSeries<T> {
        // apply yields one value per bar, and attach reads the same bars' clock.
        // This function is not fallable, since these failure cases have been eliminated.
        // Case 1: start is 0 and cannot greater than source length.
        // Case 2, 3: the values to attach is transformed self.
        // TODO: Discuss if there's a more general way to handle projection.
        #[expect(
            clippy::expect_used,
            reason = "a transformation preserves length cannot fail here."
        )]
        self.attach(0, self.apply(field))
            .expect("one projection per source bar")
    }
}

impl<P, V> CandleSeries<P, V> {
    /// Attaches owned results to consecutive candle timestamps.
    pub(crate) fn attach<T, S>(&self, start: usize, values: S) -> Result<TimeSeries<T>, TimeError>
    where
        S: Sequence<Element = T> + IntoIterator<Item = T>,
    {
        attach(
            self.rows.iter().map(|bar| bar.timestamp),
            self.len(),
            start,
            values,
        )
    }

    /// Attaches owned values to consecutive candle timestamps.
    ///
    /// Emits an empty series if `start == bars.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`TimeError::ResultRange`] if:
    /// - `start` exceeds the number of candles
    /// - `values.len()` exceeds the number of candles from `start`
    /// - consuming `values` yields a different number of elements than `values.len()` expected.
    ///
    /// # Examples
    ///
    /// Attach each close-to-close change to the later candle's timestamp.
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    ///
    /// let times = [1, 4, 9].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    ///
    /// // Your candle series here.
    /// let rows = times.into_iter().zip([2, 5, 4]).map(|(time, close)| {
    ///     Candle::try_new(time, close, close, close, close, 20_u64)
    /// }).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    ///
    /// // It can be any series, for example, custom indicator.
    /// let changes = bars.window_array::<2>()?
    ///     .apply(|[previous, current]| current.close() - previous.close());
    ///
    /// // The above series is a first diff of original series, so we start from 1.
    /// let dated = bars.with_value_at(1, changes)?;
    /// assert_eq!(dated.timestamps().as_slice(), &times[1..]);
    /// assert_eq!(dated.values().as_slice(), &[3, -1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_value_at<T, S>(&self, start: usize, values: S) -> Result<TimeSeries<T>, TimeError>
    where
        S: Sequence<Element = T> + IntoIterator<Item = T>,
    {
        self.attach(start, values)
    }
}

impl<P, V> Sequence for CandleSeries<P, V> {
    type Element = Candle<P, V>;
    fn as_slice(&self) -> &[Self::Element] {
        &self.rows
    }
}

impl<P, V> IntoIterator for CandleSeries<P, V> {
    type Item = Candle<P, V>;
    type IntoIter = std::vec::IntoIter<Self::Item>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.into_iter()
    }
}

impl<'a, P, V> IntoIterator for &'a CandleSeries<P, V> {
    type Item = &'a Candle<P, V>;
    type IntoIter = std::slice::Iter<'a, Candle<P, V>>;
    fn into_iter(self) -> Self::IntoIter {
        self.rows.iter()
    }
}

impl<P: Numeric, V: Numeric> Candle<P, V> {
    /// Returns this bar's timestamp.
    ///
    /// Copies the original field as supplied at construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, UtcTimestamp};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bar = Candle::try_new(time, 2, 4, 1, 3, 20_u64)?;
    /// assert_eq!(bar.timestamp(), time);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn timestamp(&self) -> UtcTimestamp {
        self.timestamp
    }

    /// Returns this bar's open.
    ///
    /// Copies the original field as supplied at construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, UtcTimestamp};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bar = Candle::try_new(time, 2, 4, 1, 3, 20_u64)?;
    /// assert_eq!(bar.open(), 2);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn open(&self) -> P {
        self.open
    }

    /// Returns this bar's high.
    ///
    /// Copies the original field as supplied at construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, UtcTimestamp};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bar = Candle::try_new(time, 2, 4, 1, 3, 20_u64)?;
    /// assert_eq!(bar.high(), 4);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn high(&self) -> P {
        self.high
    }

    /// Returns this bar's low.
    ///
    /// Copies the original field as supplied at construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, UtcTimestamp};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bar = Candle::try_new(time, 2, 4, 1, 3, 20_u64)?;
    /// assert_eq!(bar.low(), 1);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn low(&self) -> P {
        self.low
    }

    /// Returns this bar's close.
    ///
    /// Copies the original field as supplied at construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, UtcTimestamp};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bar = Candle::try_new(time, 2, 4, 1, 3, 20_u64)?;
    /// assert_eq!(bar.close(), 3);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn close(&self) -> P {
        self.close
    }

    /// Returns this bar's volume.
    ///
    /// Copies the original field as supplied at construction.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, UtcTimestamp};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bar = Candle::try_new(time, 2, 4, 1, 3, 20_u64)?;
    /// assert_eq!(bar.volume(), 20);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn volume(&self) -> V {
        self.volume
    }
}

impl<P: Numeric, V: Numeric> CandleSeries<P, V> {
    /// Copies the open column with its original UTC clock.
    ///
    /// Each output is an owned time series with one value per bar.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bars = CandleSeries::try_new(vec![Candle::try_new(time, 2, 4, 1, 3, 20_u64)?])?;
    /// assert_eq!(bars.open_sequence().first().unwrap().value, 2);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn open_sequence(&self) -> TimeSeries<P> {
        self.project(Candle::open)
    }

    /// Copies the high column with its original UTC clock.
    ///
    /// Each output is an owned time series with one value per bar.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bars = CandleSeries::try_new(vec![Candle::try_new(time, 2, 4, 1, 3, 20_u64)?])?;
    /// assert_eq!(bars.high_sequence().first().unwrap().value, 4);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn high_sequence(&self) -> TimeSeries<P> {
        self.project(Candle::high)
    }

    /// Copies the low column with its original UTC clock.
    ///
    /// Each output is an owned time series with one value per bar.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bars = CandleSeries::try_new(vec![Candle::try_new(time, 2, 4, 1, 3, 20_u64)?])?;
    /// assert_eq!(bars.low_sequence().first().unwrap().value, 1);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn low_sequence(&self) -> TimeSeries<P> {
        self.project(Candle::low)
    }

    /// Copies the close column with its original UTC clock.
    ///
    /// Each output is an owned time series with one value per bar.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bars = CandleSeries::try_new(vec![Candle::try_new(time, 2, 4, 1, 3, 20_u64)?])?;
    /// assert_eq!(bars.close_sequence().first().unwrap().value, 3);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn close_sequence(&self) -> TimeSeries<P> {
        self.project(Candle::close)
    }

    /// Copies the volume column with its original UTC clock.
    ///
    /// Each output is an owned time series with one value per bar.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, UtcTimestamp, Sequence};
    /// let time = UtcTimestamp::from_timestamp_secs(1).unwrap();
    /// let bars = CandleSeries::try_new(vec![Candle::try_new(time, 2, 4, 1, 3, 20_u64)?])?;
    /// assert_eq!(bars.volume_sequence().first().unwrap().value, 20);
    /// # Ok::<(), techseq::CandleError>(())
    /// ```
    pub fn volume_sequence(&self) -> TimeSeries<V> {
        self.project(Candle::volume)
    }
}
