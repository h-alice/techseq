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

//! Estimates Cauchy-style scale using medians of sorted halves.
//!
//! This estimator differs from interpolated linear quartiles. It describes a
//! robust scale, not a finite standard deviation of a Cauchy distribution.

use super::{TechnicalError, minimum_period};
use crate::{Numeric, Sequence, VecSequence, median};

/// Estimates half the interquartile range using sorted-half medians.
///
/// Sorts a converted copy, splits equal halves, excludes the middle value for
/// odd lengths, then returns `(median(upper)-median(lower))/2`. Fewer than four
/// observations return None; otherwise NaN yields Some(NaN). Source order is
/// preserved. Conversion can round integers. Median handles equal infinities;
/// final subtraction retains IEEE semantics and may overflow or produce NaN.
///
/// # Examples
///
/// ```
/// use techseq::cauchy_iqr_scale;
/// assert_eq!(cauchy_iqr_scale(&[1, 2, 3, 4]), Some(1.0));
/// assert_eq!(cauchy_iqr_scale(&[1, 2, 3]), None);
/// ```
pub fn cauchy_iqr_scale<S>(sequence: &S) -> Option<f64>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
{
    if sequence.len() < 4 {
        return None;
    }
    let mut sorted: Vec<_> = sequence.iter().map(|x| x.to_f64()).collect();
    // Handle NaN before ordering; partial comparison would otherwise be undefined.
    if sorted.iter().any(|x| x.is_nan()) {
        return Some(f64::NAN);
    }
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    let lower = &sorted[..mid];
    let upper = &sorted[mid + sorted.len() % 2..];
    #[expect(
        clippy::expect_used,
        reason = "empty median is checked had handled before"
    )]
    Some((median(&upper).expect("nonempty half") - median(&lower).expect("nonempty half")) / 2.0)
}

/// Estimates sorted-half Cauchy scale for every complete trailing window.
///
/// Emits `max(n-period+1,0)` owned values starting at period-1. Each window follows
/// [`cauchy_iqr_scale`], including conversion precision and nonfinite behavior;
/// NaN contamination ends when it leaves the window. Source is unchanged.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for invalid integer periods, then
/// [`TechnicalError::InsufficientPeriod`] for period<4, including on empty input.
/// Valid oversized periods return empty.
///
/// # Examples
///
/// ```
/// use techseq::{rolling_cauchy_iqr_scale, Sequence};
/// assert_eq!(rolling_cauchy_iqr_scale(&[1, 2, 3, 4, 5], 4)?.as_slice(), &[1.0, 1.0]);
/// # Ok::<(), techseq::TechnicalError>(())
/// ```
pub fn rolling_cauchy_iqr_scale<S, P>(
    sequence: &S,
    period: P,
) -> Result<VecSequence<f64>, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = minimum_period(period, 4)?;
    #[expect(
        clippy::expect_used,
        reason = "sequence smaller than 4 is excluded before"
    )]
    Ok(sequence
        .window(period)?
        .apply(|w| cauchy_iqr_scale(w).expect("at least four observations")))
}
