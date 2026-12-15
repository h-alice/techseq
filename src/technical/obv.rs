// Copyright 2026 Wayne "h-alice" Hong <admin@halice.art>
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Calculates On-Balance Volume (OBV) from consecutive closes and bar volumes.
//!
//! # Calculation rule
//!
//! The first bar's OBV is the supplied initial value.
//!
//! For each later bar:
//! - Add its volume if its close is higher than the previous close.
//! - Subtract its volume if its close is lower.
//! - Carry the previous OBV forward if the closes match.

use std::cmp::Ordering;

use super::{TechnicalError, equal_lengths};
use crate::{Numeric, Sequence, VecSequence};

/// Calculates the cumulative On-Balance Volume for aligned close and volume columns.
///
/// Returns one value per bar. Empty columns produce an empty sequence. The first
/// value is `initial`, and the first bar's volume is unused. Later bars add or
/// subtract their own volume according to the change from the preceding close.
///
/// Close comparisons use the original numeric type. NaN in either compared
/// close, an unordered comparison, or NaN in a volume used in arithmetic makes
/// the running total NaN. Equal closes carry the total forward regardless of
/// volume. The total and volume arithmetic use IEEE `f64` semantics.
///
/// # Errors
///
/// Returns [`TechnicalError::Columns`] when `close` and `volume` have unequal lengths.
///
/// # Examples
///
/// ```
/// use techseq::{Sequence, on_balance_volume};
///
/// let obv = on_balance_volume(&[10.0, 11.0, 11.0, 10.0], &[5, 6, 7, 8], 0.0)?;
/// assert_eq!(obv.as_slice(), &[0.0, 6.0, 6.0, -2.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn on_balance_volume(
    close: &(impl Sequence<Element: Numeric> + ?Sized),
    volume: &(impl Sequence<Element: Numeric> + ?Sized),
    initial: f64,
) -> Result<VecSequence<f64>, TechnicalError> {
    equal_lengths(&[close.len(), volume.len()])?;
    let mut closes = close.iter();
    let Some(mut previous) = closes.next() else {
        return Ok(VecSequence::new(Vec::new()));
    };

    let mut values = Vec::with_capacity(close.len());
    let mut total = initial;
    values.push(total);

    for (current, volume) in closes.zip(volume.iter().skip(1)) {
        let direction = if current.to_f64().is_nan() || previous.to_f64().is_nan() {
            None
        } else {
            current.partial_cmp(previous)
        };
        match direction {
            Some(Ordering::Greater) => total += volume.to_f64(),
            Some(Ordering::Less) => total -= volume.to_f64(),
            Some(Ordering::Equal) => (),
            None => total = f64::NAN,
        }
        values.push(total);
        previous = current;
    }

    Ok(VecSequence::new(values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Candle, CandleSeries, MultiSequenceError, UtcTimestamp};

    #[test]
    fn applies_each_bars_volume_to_the_running_total() -> Result<(), TechnicalError> {
        let close: &[i32] = &[10, 11, 11, 10, 8, 10];
        let volume: &[u64] = &[5, 6, 7, 8, 4, 2];
        let values = on_balance_volume(&close, &volume, 5.0)?;
        assert_eq!(values.as_slice(), &[5.0, 11.0, 11.0, 3.0, -1.0, 1.0]);
        Ok(())
    }

    #[test]
    fn handles_empty_and_single_bar_inputs() -> Result<(), TechnicalError> {
        assert!(on_balance_volume(&[0; 0], &[0; 0], 5.0)?.is_empty());
        let values = on_balance_volume(&[f64::NAN], &[f64::NAN], -0.0)?;
        assert_eq!(values.as_slice(), &[0.0]);
        assert!(values.iter().all(|value| value.is_sign_negative()));
        Ok(())
    }

    #[test]
    fn rejects_unequal_lengths() {
        assert_eq!(
            on_balance_volume(&[0; 0], &[4], 5.0),
            Err(TechnicalError::Columns(
                MultiSequenceError::LengthMismatch {
                    column: 1,
                    expected: 0,
                    actual: 1,
                }
            )),
        );
    }

    #[test]
    fn compares_adjacent_large_integers_in_their_original_type() -> Result<(), TechnicalError> {
        let close = [1_u64 << 53, (1_u64 << 53) + 1, 1_u64 << 53];
        let values = on_balance_volume(&close, &[9, 2, 3], 0.0)?;
        assert_eq!(values.as_slice(), &[0.0, 2.0, -1.0]);
        Ok(())
    }

    #[test]
    fn propagates_nonfinite_values_that_participate_in_updates() -> Result<(), TechnicalError> {
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        let values =
            on_balance_volume(&[1.0, 1.0, inf, inf, 2.0], &[nan, nan, 2.0, inf, 3.0], 0.0)?;
        assert_eq!(values.as_slice(), &[0.0, 0.0, 2.0, 2.0, -1.0]);

        let values = on_balance_volume(&[1.0, nan, 2.0, 3.0], &[1, 2, 3, 4], 5.0)?;
        assert_eq!(values.first(), Some(&5.0));
        assert!(values.iter().skip(1).all(|value| value.is_nan()));

        let values = on_balance_volume(&[1, 2, 1, 0], &[0.0, inf, inf, 1.0], 0.0)?;
        assert_eq!(&values.as_slice()[..2], &[0.0, inf]);
        assert!(values.iter().skip(2).all(|value| value.is_nan()));

        let values = on_balance_volume(&[1, 2], &[1.0, nan], 0.0)?;
        assert!(values.last().is_some_and(|value| value.is_nan()));

        let values = on_balance_volume(&[1, 2], &[1, 2], nan)?;
        assert!(values.iter().all(|value| value.is_nan()));
        Ok(())
    }

    #[test]
    fn aligns_candle_results_with_every_source_timestamp() -> Result<(), Box<dyn std::error::Error>>
    {
        let timestamps = [1, 4, 9].map(|secs| UtcTimestamp::from_timestamp(secs, 123).unwrap());
        let rows = timestamps
            .into_iter()
            .zip([(10, 5_u64), (11, 6), (10, 8)])
            .map(|(time, (close, volume))| Candle::try_new(time, 10, 12, 9, close, volume))
            .collect::<Result<Vec<_>, _>>()?;
        let bars = CandleSeries::try_new(rows)?;
        let values = bars.on_balance_volume(5.0)?;
        assert_eq!(values.timestamps().as_slice(), &timestamps);
        assert_eq!(values.values().as_slice(), &[5.0, 11.0, 3.0]);

        let empty = CandleSeries::<i32, u64>::try_new(Vec::new())?;
        assert!(empty.on_balance_volume(5.0)?.is_empty());
        Ok(())
    }
}
