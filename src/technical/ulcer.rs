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

//! Measures downside dispersion from successive high-water marks.

use crate::{Numeric, Sequence, SequenceError, VecSequence};

/// Measures the root mean square percentage drawdown from prefix highs.
///
/// Scans the observations once and returns percentage points. Comparisons use
/// the native numeric type. Arithmetic converts the price and high to f64.
/// Empty input yields None. Unordered observations yield NaN, and zero highs
/// use IEEE division, including a zero first observation.
///
/// # Examples
///
/// ```
/// use techseq::ulcer_index;
/// assert_eq!(ulcer_index(&[10, 5, 10, 5]), Some(1250.0_f64.sqrt()));
/// assert!(ulcer_index(&[0]).unwrap().is_nan());
/// ```
pub fn ulcer_index<S>(sequence: &S) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    let mut high = *sequence.first()?;
    let mut sum = 0.0;
    for &price in sequence.iter() {
        match price.partial_cmp(&high) {
            Some(std::cmp::Ordering::Greater) => high = price,
            Some(_) => {}
            None => return Some(f64::NAN),
        }
        let high = high.to_f64();
        let drawdown = 100.0 * ((price.to_f64() - high) / high);
        sum += drawdown * drawdown;
    }
    Some((sum / sequence.len() as f64).sqrt())
}

/// Calculates Ulcer Index for each complete trailing window.
///
/// The running high starts fresh within each borrowed window. Owned results
/// begin at source index period minus one. Valid oversized periods return empty.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative or unrepresentable
/// periods, even on empty input.
///
/// # Examples
///
/// ```
/// use techseq::{rolling_ulcer_index, Sequence};
/// let output = rolling_ulcer_index(&[100, 50, 75], 2)?;
/// assert_eq!(output.as_slice(), &[1250.0_f64.sqrt(), 0.0]);
/// # Ok::<(), techseq::SequenceError>(())
/// ```
pub fn rolling_ulcer_index<S, P>(sequence: &S, period: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    #[expect(
        clippy::expect_used,
        reason = "period is verified in upper window(period) function chain"
    )]
    Ok(sequence
        .window(period)?
        .apply(|window| ulcer_index(window).expect("complete window")))
}
