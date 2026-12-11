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

//! Measures recency of last-tied extremes over observation-count windows.
//!
//! Period p means p observations and requires p>=2, matching rust_ti's divisor
//! p-1. These normalized values are not observed-value anchors or pivot events.

use super::{AroonPoint, AroonSequence, TechnicalError, equal_lengths, minimum_period};
use crate::{Numeric, NumericSequenceExt, Sequence, SequenceError, TieBreak, VecSequence};

/// Scores the most recent extremum in each complete window.
///
/// The caller validates that `period` is at least two before scoring.
fn recency<S: Sequence + ?Sized>(
    sequence: &S,
    period: usize,
    maximum: bool,
) -> Result<VecSequence<f64>, SequenceError>
where
    S::Element: Numeric,
{
    let windows = sequence.window(period)?;
    Ok(windows.apply(|window| {
        // Arg-extrema locate NaN; that position must not become false recency.
        if window.iter().any(|x| x.to_f64().is_nan()) {
            return f64::NAN;
        }
        let index = if maximum {
            window.argmax_with_tie(TieBreak::Last)
        } else {
            window.argmin_with_tie(TieBreak::Last)
        };
        #[expect(
            clippy::expect_used,
            reason = "a complete window with a validated period of at least two has an extremum index"
        )]
        let index = index.expect("complete Aroon window is nonempty");
        100.0 * (index as f64 / (period - 1) as f64)
    }))
}

/// Calculates the recency of each window's most recent maximum.
///
/// Uses p observations and `100*last_maximum_index/(p-1)`. Returns
/// `max(n-p+1,0)` owned values starting at p-1, without padding. Comparisons use
/// the original numeric type (including integers beyond f64 precision). NaN
/// windows yield NaN; comparable infinities are retained. Source is unchanged.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InsufficientPeriod`] for p<2, even on empty input. Valid
/// oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{aroon_up, Sequence};
/// assert_eq!(aroon_up(&[3, 1, 3, 2], 3)?.as_slice(), &[100.0, 50.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn aroon_up<S, P>(highs: &S, period: P) -> Result<VecSequence<f64>, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    recency(highs, minimum_period(period, 2)?, true).map_err(TechnicalError::from)
}

/// Calculates the recency of each window's most recent minimum.
///
/// Uses p observations and `100*last_minimum_index/(p-1)`. Output is compact with
/// `max(n-p+1,0)` values starting at p-1. Native-type comparisons preserve large
/// integer distinctions; NaN windows yield NaN and recover when NaN leaves.
/// This is a normalized line, not a sequence of anchor handles.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InsufficientPeriod`] for p<2, including on empty input.
/// Valid oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{aroon_down, Sequence};
/// assert_eq!(aroon_down(&[3, 1, 2], 3)?.as_slice(), &[50.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn aroon_down<S, P>(lows: &S, period: P) -> Result<VecSequence<f64>, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    recency(lows, minimum_period(period, 2)?, false).map_err(TechnicalError::from)
}

/// Calculates aligned Aroon up, down and oscillator rows.
///
/// Borrows equal-length, positionally aligned high/low columns. Returns
/// `(up, down, up-down)` rows beginning at p-1 with `max(n-p+1,0)` rows. Each
/// column follows its own native-type, last-tie and NaN policy from [`aroon_up`]
/// and [`aroon_down`]. Equal lengths do not establish timestamp alignment.
///
/// # Errors
///
/// Validates integer periods, then p>=2, then column lengths, before empty or
/// oversized handling. Returns [`TechnicalError::Sequence`],
/// [`TechnicalError::InsufficientPeriod`] or [`TechnicalError::Columns`].
///
/// # Examples
///
/// ```
/// use techseq::{aroon, MultiSequenceExt, Sequence};
/// let (up, down, oscillator) = aroon(&[3, 1, 2], &[1, 3, 2], 3)?.unzip();
/// assert_eq!(up.as_slice(), &[0.0]);
/// assert_eq!(down.as_slice(), &[0.0]);
/// assert_eq!(oscillator.as_slice(), &[0.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn aroon<H, L, P>(highs: &H, lows: &L, period: P) -> Result<AroonSequence, TechnicalError>
where
    H: Sequence + ?Sized,
    L: Sequence + ?Sized,
    H::Element: Numeric,
    L::Element: Numeric,
    P: TryInto<usize>,
{
    let period = minimum_period(period, 2)?;
    equal_lengths(&[highs.len(), lows.len()])?;
    let up = recency(highs, period, true)?;
    let down = recency(lows, period, false)?;
    // Both centers share validated input lengths, period and source endpoints.
    Ok(up
        .into_iter()
        .zip(down)
        .map(|(up, down)| AroonPoint {
            up,
            down,
            oscillator: up - down,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aroon_propagates_window_errors_after_period_validation() {
        struct RejectsWindows([i32; 2]);

        impl IntoIterator for RejectsWindows {
            type Item = i32;
            type IntoIter = std::array::IntoIter<i32, 2>;

            fn into_iter(self) -> Self::IntoIter {
                self.0.into_iter()
            }
        }

        impl Sequence for RejectsWindows {
            type Element = i32;

            fn as_slice(&self) -> &[i32] {
                &self.0
            }

            fn window<P: TryInto<usize>>(
                &self,
                _period: P,
            ) -> Result<VecSequence<&[i32]>, SequenceError> {
                Err(SequenceError::InvalidPeriod)
            }
        }

        let input = RejectsWindows([1, 2]);
        let error = TechnicalError::Sequence(SequenceError::InvalidPeriod);
        assert_eq!(aroon_up(&input, 2), Err(error));
        assert_eq!(aroon_down(&input, 2), Err(error));
        assert_eq!(aroon(&input, &[1, 2], 2), Err(error));
        assert_eq!(aroon(&[1, 2], &input, 2), Err(error));
    }
}
