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

//! Implements the Chande momentum oscillator using general sequence operations.

use crate::core::numerical::{Numeric, NumericSequenceExt};
use crate::core::sequence::{Sequence, SequenceError, VecSequence, validate_period};

/// Calculates the Chande momentum oscillator over price changes.
///
/// Compares upward and downward movement to express their directional balance.
///
/// For each `period` adjacent changes, sums gains and absolute losses and returns
/// `100 * (gains - losses) / (gains + losses)`. A period of `p` needs `p + 1`
/// prices and produces `len.saturating_sub(p)` owned `f64` results beginning at
/// source index `p`, without padding. Empty/exhausted inputs return empty.
///
/// Flat windows return zero. For finite gain/loss sums, exclusively rising and
/// falling windows return 100 and -100 respectively. NaN explicitly propagates;
/// infinity and overflow follow IEEE arithmetic and can produce NaN. Conversion
/// precedes subtraction and may round large integers. The source is unchanged.
///
/// Unlike rust_ti 2.2.0, the period counts changes rather than prices, and a flat
/// window returns zero rather than -100.
///
/// # Errors
///
/// Returns [`SequenceError::InvalidPeriod`] for zero, negative, or unrepresentable
/// periods, including on empty input. Valid oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{cmo, Sequence, SequenceError};
///
/// assert_eq!(cmo(&[1, 2, 4, 3, 5], 3)?.as_slice(), &[50.0, 60.0]);
/// assert_eq!(cmo(&[7, 7, 7], 2)?.as_slice(), &[0.0]);
/// # Ok::<(), SequenceError>(())
/// ```
pub fn cmo<S, P>(sequence: &S, period: P) -> Result<VecSequence<f64>, SequenceError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    if period >= sequence.len() {
        return Ok(VecSequence::new(Vec::new()));
    }
    let changes = sequence.diff();
    Ok(changes.window(period)?.apply(|window| {
        // Comparisons in filter would otherwise silently discard NaN changes.
        if let Some(nan) = window.iter().copied().find(|value| value.is_nan()) {
            return nan;
        }
        let gains = window.filter(|value| *value > 0.0).sum();
        let losses = -window.filter(|value| *value < 0.0).sum();
        let total = gains + losses;
        if total == 0.0 {
            0.0
        } else {
            // Normalize first to avoid overflowing 100*(gains-losses).
            100.0 * ((gains - losses) / total)
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks hand-calculated gain/loss balances and observation offsets.
    #[test]
    fn cmo_uses_changes_and_neutral_flat_windows() {
        assert_eq!(cmo(&[1, 2, 4, 3, 5], 3).unwrap().as_slice(), &[50.0, 60.0]);
        assert_eq!(cmo(&[1, 2, 3, 4], 2).unwrap().as_slice(), &[100.0, 100.0]);
        assert_eq!(cmo(&[4, 3, 2, 1], 2).unwrap().as_slice(), &[-100.0, -100.0]);
        assert_eq!(cmo(&[7, 7, 7], 2).unwrap().as_slice(), &[0.0]);
        assert_eq!(
            cmo(&[1, 3, 2, 2], 1).unwrap().as_slice(),
            &[100.0, -100.0, 0.0]
        );
        assert!(cmo(&[1, 2], 2).unwrap().is_empty());
        assert!(cmo(&[1], usize::MAX).unwrap().is_empty());
        assert!(cmo(&Vec::<i32>::new(), 1).unwrap().is_empty());
    }

    /// Ensures NaNs are not filtered away and only contaminate their windows.
    #[test]
    fn cmo_propagates_nonfinite_arithmetic() {
        let source = [1.0, f64::NAN, 2.0, 3.0, 4.0];
        let output = cmo(&source, 2).unwrap();
        assert!(output.get(0).unwrap().is_nan());
        assert!(output.get(1).unwrap().is_nan());
        assert_eq!(output.get(2), Some(&100.0));
        assert!(
            cmo(&[1.0, f64::INFINITY], 1)
                .unwrap()
                .first()
                .unwrap()
                .is_nan()
        );
        assert!(
            cmo(&[f64::INFINITY; 2], 1)
                .unwrap()
                .first()
                .unwrap()
                .is_nan()
        );
        assert!(
            cmo(&[-f64::MAX, f64::MAX], 1)
                .unwrap()
                .first()
                .unwrap()
                .is_nan()
        );
        assert_eq!(cmo(&[0.0, f64::MAX], 1).unwrap().first(), Some(&100.0));
    }

    /// Rejects invalid periods before considering source size or observations.
    #[test]
    fn cmo_validates_periods_on_empty_and_nonempty_sources() {
        for source in [vec![], vec![1, 2, 3]] {
            assert_eq!(cmo(&source, 0), Err(SequenceError::InvalidPeriod));
            assert_eq!(cmo(&source, -1), Err(SequenceError::InvalidPeriod));
            assert_eq!(cmo(&source, u128::MAX), Err(SequenceError::InvalidPeriod));
        }
    }
}
