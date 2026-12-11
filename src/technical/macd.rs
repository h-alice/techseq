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

//! Aligns independently warmed price centers and smooths their difference.

use super::smoothing::validate_model;
use super::{CenterModel, TechnicalError, moving_center};
use crate::core::sequence::validate_period;
use crate::{Numeric, Sequence, VecSequence};

/// Owns matching MACD signal and DIF columns, in that order.
pub type MacdColumns = (VecSequence<f64>, VecSequence<f64>);

pub(super) fn center_periods<P: TryInto<usize>, Q: TryInto<usize>>(
    fast: P,
    slow: Q,
) -> Result<(usize, usize), TechnicalError> {
    let fast = validate_period(fast)?;
    let slow = validate_period(slow)?;
    if fast >= slow {
        return Err(TechnicalError::InvalidPeriodOrder);
    }
    Ok((fast, slow))
}

fn center_difference<S: Sequence + ?Sized>(
    sequence: &S,
    fast: usize,
    slow: usize,
    fast_model: CenterModel,
    slow_model: CenterModel,
    percentage: bool,
) -> Result<VecSequence<f64>, TechnicalError>
where
    S::Element: Numeric,
{
    validate_model(fast, fast_model)?;
    validate_model(slow, slow_model)?;
    let f = moving_center(sequence, fast, fast_model)?;
    let s = moving_center(sequence, slow, slow_model)?;
    // Fast index fast-1 plus this skip equals slow-1, the slow stream's start.
    Ok(f.into_iter()
        .skip(slow - fast)
        .zip(s)
        .map(|(f, s)| {
            if percentage {
                100.0 * ((f - s) / s)
            } else {
                f - s
            }
        })
        .collect())
}

/// Calculates the MACD signal and its aligned DIF line.
///
/// DIF subtracts the slow center from the fast center at each shared endpoint.
/// MACD smooths DIF with the signal model. Both owned columns begin at
/// `slow + signal - 2` if sufficient history exists, with no padding.
/// A signal period of one preserves the entire DIF line in the second column.
/// Conversion and nonfinite behavior follow the chosen center models.
///
/// # Errors
///
/// Validates all three positive integer periods, then fast < slow, then all
/// three models, even on empty input. Valid insufficient history yields two
/// empty columns.
///
/// # Examples
///
/// ```
/// use techseq::{macd_line, CenterModel::Sma, Sequence};
/// let (macd, dif) = macd_line(&[1, 3, 2, 8], 1, 2, 2, Sma, Sma, Sma)?;
/// assert_eq!(macd.as_slice(), &[0.25, 1.25]);
/// assert_eq!(dif.as_slice(), &[-0.5, 3.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn macd_line<S, P, Q, R>(
    sequence: &S,
    fast: P,
    slow: Q,
    signal: R,
    fast_model: CenterModel,
    slow_model: CenterModel,
    signal_model: CenterModel,
) -> Result<MacdColumns, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
    Q: TryInto<usize>,
    R: TryInto<usize>,
{
    let fast = validate_period(fast)?;
    let slow = validate_period(slow)?;
    let signal = validate_period(signal)?;
    let (fast, slow) = center_periods(fast, slow)?;
    validate_model(fast, fast_model)?;
    validate_model(slow, slow_model)?;
    validate_model(signal, signal_model)?;
    let dif = center_difference(sequence, fast, slow, fast_model, slow_model, false)?;
    let macd = moving_center(&dif, signal, signal_model)?;
    Ok((macd, dif.into_iter().skip(signal - 1).collect()))
}

/// Calculates a configurable percentage price oscillator.
///
/// Uses independently initialized, endpoint-aligned centers and
/// `100*(fast-slow)/slow`. Returns percentage points, unlike fractional ROC,
/// with `max(n-slow+1,0)` values beginning at slow-1. Zero denominators and other
/// nonfinite arithmetic retain IEEE behavior; observations are not validated or
/// filtered. The source is preserved, and integer conversion can lose precision.
///
/// # Errors
///
/// Validates both integer periods, fast<slow, then both center configurations.
/// Returns [`TechnicalError::Sequence`], [`TechnicalError::InvalidPeriodOrder`]
/// or [`TechnicalError::InvalidWeighting`], including on empty input. Valid
/// oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{ppo, CenterModel, Sequence};
/// assert_eq!(ppo(&[1,2,3], 2, 3, CenterModel::Sma, CenterModel::Sma)?.as_slice(), &[25.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn ppo<S, P, Q>(
    sequence: &S,
    fast: P,
    slow: Q,
    fast_model: CenterModel,
    slow_model: CenterModel,
) -> Result<VecSequence<f64>, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
    Q: TryInto<usize>,
{
    let (fast, slow) = center_periods(fast, slow)?;
    center_difference(sequence, fast, slow, fast_model, slow_model, true)
}
