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

//! Detects events with separate observation and confirmation locations.
//!
//! Anchored events borrow the caller's original view. Dated variants report
//! source indices and UTC instants, with no calendar interpolation.

use std::cmp::Ordering;

use crate::core::sequence::validate_period;
use crate::{
    Anchor, AnchoredSequence, CenterModel, MultiSequenceError, Numeric, Sequence, SequenceError,
    TechnicalError, TieBreak, TimeError, TimeSeries, UtcTimestamp, VecSequence, argmax_with_tie,
    moving_center,
};

/// Describes failed event configuration, alignment, or observation validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventError {
    /// The required positive radius or period is invalid.
    Period(SequenceError),
    /// Aligned input columns have different lengths.
    Columns(MultiSequenceError),
    /// Dated inputs do not share an exact clock.
    Time(TimeError),
    /// The moving center configuration is invalid.
    Center(TechnicalError),
    /// An event index is outside its source view.
    IndexOutOfBounds {
        /// The requested zero-based index.
        index: usize,
        /// The number of observations in the view.
        len: usize,
    },
    /// The reversal fraction must be finite and positive.
    InvalidReversalFraction,
    /// The spot must be finite and positive.
    InvalidSpot,
    /// A price must be finite and positive.
    InvalidPrice {
        /// The position of the invalid price.
        index: usize,
    },
    /// A scenario price failed strict ascending order.
    UnorderedScenario {
        /// The first offending scenario index.
        index: usize,
    },
    /// A scenario exposure is nonfinite.
    NonFiniteExposure {
        /// The first offending scenario index.
        index: usize,
    },
}
impl std::fmt::Display for EventError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Period(e) => e.fmt(f),
            Self::Columns(e) => e.fmt(f),
            Self::Time(e) => e.fmt(f),
            Self::Center(e) => e.fmt(f),
            Self::IndexOutOfBounds { index, len } => {
                write!(
                    f,
                    "event index {index} is outside the source view of length {len}"
                )
            }
            Self::InvalidReversalFraction => {
                f.write_str("reversal fraction must be finite and positive")
            }
            Self::InvalidSpot => f.write_str("spot must be finite and positive"),
            Self::InvalidPrice { index } => {
                write!(f, "price at index {index} must be finite and positive")
            }
            Self::UnorderedScenario { index } => write!(
                f,
                "scenario price at index {index} must follow its predecessor"
            ),
            Self::NonFiniteExposure { index } => {
                write!(f, "exposure at index {index} must be finite")
            }
        }
    }
}
impl std::error::Error for EventError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Period(e) => Some(e),
            Self::Columns(e) => Some(e),
            Self::Time(e) => Some(e),
            Self::Center(e) => Some(e),
            _ => None,
        }
    }
}
impl From<SequenceError> for EventError {
    fn from(e: SequenceError) -> Self {
        Self::Period(e)
    }
}
impl From<TimeError> for EventError {
    fn from(e: TimeError) -> Self {
        Self::Time(e)
    }
}
impl From<TechnicalError> for EventError {
    fn from(e: TechnicalError) -> Self {
        Self::Center(e)
    }
}

fn check_lengths(expected: usize, actual: usize) -> Result<(), EventError> {
    if expected != actual {
        Err(EventError::Columns(MultiSequenceError::LengthMismatch {
            column: 1,
            expected,
            actual,
        }))
    } else {
        Ok(())
    }
}

/// Identifies a peak or valley.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PivotKind {
    /// A high.
    High,
    /// A low.
    Low,
}

/// Identifies an observation on the original UTC clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimedLocation {
    /// The zero-based index on the original clock.
    pub index: usize,
    /// The timestamp at that position.
    pub timestamp: UtcTimestamp,
}

/// Records an extremum and the observation that confirmed it.
///
/// A missing confirmation marks a provisional final ZigZag pivot.
#[derive(Debug, Clone, Copy)]
pub struct Pivot<L> {
    /// Whether the pivot marks a high or low.
    pub kind: PivotKind,
    /// The observation at the extremum.
    pub observation: L,
    /// The later observation that confirmed the extremum, if available.
    pub confirmation: Option<L>,
}

impl<L> Pivot<L> {
    fn try_map<U>(
        self,
        location: &mut impl FnMut(L) -> Result<U, EventError>,
    ) -> Result<Pivot<U>, EventError> {
        Ok(Pivot {
            kind: self.kind,
            observation: location(self.observation)?,
            confirmation: self.confirmation.map(location).transpose()?,
        })
    }
}

fn local_extrema<T: Numeric>(
    values: &[T],
    radius: usize,
    min_distance: usize,
    kind: PivotKind,
) -> VecSequence<Pivot<usize>> {
    let mut output = Vec::new();
    let mut start = 0;
    let mut previous: Option<usize> = None;
    let comparison = if kind == PivotKind::High {
        Ordering::Less
    } else {
        Ordering::Greater
    };
    while start < values.len() {
        let value = values[start];
        let mut end = start;
        if value.to_f64().is_finite() {
            while end + 1 < values.len() && values[end + 1] == value {
                end += 1;
            }
            if let (Some(left), Some(right)) = (start.checked_sub(radius), end.checked_add(radius))
                && right < values.len()
                && previous.is_none_or(|index| end - index >= min_distance)
                && values[left..start]
                    .iter()
                    .chain(&values[end + 1..=right])
                    .all(|x| x.to_f64().is_finite() && x.partial_cmp(&value) == Some(comparison))
            {
                output.push(Pivot {
                    kind,
                    observation: end,
                    confirmation: Some(right),
                });
                previous = Some(end);
            }
        }
        start = end + 1;
    }
    output.into()
}

/// Resolves an event index to an anchor in its source view.
///
/// Returns [`EventError::IndexOutOfBounds`] if the view has no such observation.
fn locate<'a, T>(
    view: &'a AnchoredSequence<'_, T>,
    index: usize,
) -> Result<Anchor<'a, T>, EventError> {
    view.anchor_at(index).ok_or(EventError::IndexOutOfBounds {
        index,
        len: view.len(),
    })
}

/// Resolves an event index to its exact UTC timestamp.
///
/// Returns [`EventError::IndexOutOfBounds`] if the source has no such observation.
fn timed_location<T>(source: &TimeSeries<T>, index: usize) -> Result<TimedLocation, EventError> {
    let row = source.get(index).ok_or(EventError::IndexOutOfBounds {
        index,
        len: source.len(),
    })?;
    Ok(TimedLocation {
        index,
        timestamp: row.timestamp,
    })
}

/// Finds confirmed local peaks in an anchored view.
///
/// Treats a plateau as one peak at its last observation. Each side of the
/// plateau needs radius strictly lower finite bars. Confirmation occurs at
/// the end of the right neighborhood. The earliest confirmed peak wins
/// when observation indices are less than min_distance apart.
///
/// # Errors
///
/// Rejects zero, negative and unrepresentable radii. Returns
/// [`EventError::IndexOutOfBounds`] if an event index cannot be resolved.
///
/// # Examples
///
/// ```
/// use techseq::{peaks, AnchorSequenceExt, Sequence};
/// let source = [1,5,5,2].anchored();
/// let result = peaks(&source,1,0)?;
/// assert_eq!(result.first().unwrap().observation.position(),2);
/// assert_eq!(result.first().unwrap().confirmation.unwrap().position(),3);
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn peaks<'a, T: Numeric>(
    view: &'a AnchoredSequence<'_, T>,
    radius: impl TryInto<usize>,
    min_distance: usize,
) -> Result<VecSequence<Pivot<Anchor<'a, T>>>, EventError> {
    local_extrema(
        view.as_slice(),
        validate_period(radius)?,
        min_distance,
        PivotKind::High,
    )
    .into_iter()
    .map(|p| p.try_map(&mut |i| locate(view, i)))
    .collect()
}

/// Finds confirmed local valleys in an anchored view.
///
/// Mirrors [`peaks`] with strictly higher neighbors. Plateaus use their
/// last observation and a nonfinite neighbor blocks confirmation.
///
/// # Errors
///
/// Uses the same radius validation and anchor lookup errors as [`peaks`].
///
/// # Examples
///
/// ```
/// use techseq::{valleys, AnchorSequenceExt, Sequence};
/// let source = [5,1,1,4].anchored();
/// assert_eq!(valleys(&source,1,0)?.first().unwrap().observation.position(),2);
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn valleys<'a, T: Numeric>(
    view: &'a AnchoredSequence<'_, T>,
    radius: impl TryInto<usize>,
    min_distance: usize,
) -> Result<VecSequence<Pivot<Anchor<'a, T>>>, EventError> {
    local_extrema(
        view.as_slice(),
        validate_period(radius)?,
        min_distance,
        PivotKind::Low,
    )
    .into_iter()
    .map(|p| p.try_map(&mut |i| locate(view, i)))
    .collect()
}

/// Counts observations since the latest trailing high.
///
/// Zero or oversized lookback selects all history. Uses native-type
/// comparisons and returns None for empty or unordered selected data.
///
/// # Examples
///
/// ```
/// use techseq::days_since_high;
/// assert_eq!(days_since_high(&[8,2,8,3],0),Some(1));
/// assert_eq!(days_since_high(&[8,2,8,3],1),Some(0));
/// ```
pub fn days_since_high<S: Sequence + ?Sized>(sequence: &S, lookback: usize) -> Option<usize>
where
    S::Element: Numeric,
{
    let length = sequence.len();
    let start = if lookback == 0 {
        0
    } else {
        length.saturating_sub(lookback)
    };
    let window = &sequence.as_slice()[start..];
    let index = argmax_with_tie(&window, TieBreak::Last)?;
    (window[index].partial_cmp(&window[index]).is_some()
        && window
            .iter()
            .all(|value| value.partial_cmp(&window[index]).is_some()))
    .then_some(window.len() - 1 - index)
}

/// Identifies the side reached after a strict crossing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossingDirection {
    /// The left series moved from below to above.
    Above,
    /// The left series moved from above to below.
    Below,
}

/// Records two opposite-side observations and the crossing direction.
///
/// The second observation confirms the crossing. Equality can occur between
/// the brackets. No interpolated position is implied.
#[derive(Debug, Clone, Copy)]
pub struct Crossing<L> {
    /// The side reached at confirmation.
    pub direction: CrossingDirection,
    /// The last strictly opposite-side observation.
    pub before: L,
    /// The first observation on the new strict side.
    pub confirmation: L,
}

/// A crossing with a handle into each source at both brackets.
pub type AnchoredCrossing<'a, T> = Crossing<(Anchor<'a, T>, Anchor<'a, T>)>;

fn detect_crossings(
    sides: impl Iterator<Item = Option<Ordering>>,
) -> impl Iterator<Item = Crossing<usize>> {
    let mut previous = None;
    sides
        .enumerate()
        .filter_map(move |(index, side)| match side {
            None => {
                previous = None;
                None
            }
            Some(Ordering::Equal) => None,
            Some(side) => {
                let (before, old) = previous.replace((index, side))?;
                (old != side).then_some(Crossing {
                    direction: if side == Ordering::Greater {
                        CrossingDirection::Above
                    } else {
                        CrossingDirection::Below
                    },
                    before,
                    confirmation: index,
                })
            }
        })
}

fn strict_side<T: Numeric>(a: T, b: T) -> Option<Ordering> {
    if a.to_f64().is_finite() && b.to_f64().is_finite() {
        a.partial_cmp(&b)
    } else {
        None
    }
}

/// Finds strict crossings between two aligned anchored sequences.
///
/// Returns pairs of source-bound handles at both brackets. Equality
/// retains the previous strict side. Nonfinite values clear it.
///
/// # Errors
///
/// Rejects unequal input lengths. Returns [`EventError::IndexOutOfBounds`] if
/// either source lacks a crossing bracket.
///
/// # Examples
///
/// ```
/// use techseq::{crossings, AnchorSequenceExt, Sequence};
/// let left = [1,2,3].anchored();
/// let right = [2,2,2].anchored();
/// let events = crossings(&left,&right)?;
/// assert_eq!(events.first().unwrap().confirmation.0.position(),2);
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn crossings<'a, T: Numeric>(
    left: &'a AnchoredSequence<'_, T>,
    right: &'a AnchoredSequence<'_, T>,
) -> Result<VecSequence<AnchoredCrossing<'a, T>>, EventError> {
    check_lengths(left.len(), right.len())?;
    detect_crossings(
        left.iter()
            .zip(right.iter())
            .map(|(&a, &b)| strict_side(a, b)),
    )
    .map(|event| {
        Ok(Crossing {
            direction: event.direction,
            before: (locate(left, event.before)?, locate(right, event.before)?),
            confirmation: (
                locate(left, event.confirmation)?,
                locate(right, event.confirmation)?,
            ),
        })
    })
    .collect()
}

/// Finds strict crossings on an exactly shared UTC clock.
///
/// Returns original indices and UTC instants for the two strict brackets.
/// Equality and nonfinite values follow [`crossings`].
///
/// # Errors
///
/// Rejects unequal lengths or different UTC instants at any index. Returns
/// [`EventError::IndexOutOfBounds`] if a crossing index cannot be resolved.
///
/// # Examples
///
/// ```
/// use techseq::{crossings_timed, TimeSeries, UtcTimestamp, Sequence};
/// let times = [1,9].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
/// let events = crossings_timed(&TimeSeries::from_columns(times,[1,3])?, &TimeSeries::from_columns(times,[2,2])?)?;
/// assert_eq!(events.first().unwrap().confirmation.timestamp,times[1]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn crossings_timed<T: Numeric>(
    left: &TimeSeries<T>,
    right: &TimeSeries<T>,
) -> Result<VecSequence<Crossing<TimedLocation>>, EventError> {
    left.check_clock(right)?;
    detect_crossings(
        left.iter()
            .zip(right.iter())
            .map(|(a, b)| strict_side(a.value, b.value)),
    )
    .map(|event| {
        Ok(Crossing {
            direction: event.direction,
            before: timed_location(left, event.before)?,
            confirmation: timed_location(left, event.confirmation)?,
        })
    })
    .collect()
}

fn zigzag<T: Numeric>(
    prices: &[T],
    threshold: f64,
) -> Result<VecSequence<Pivot<usize>>, EventError> {
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(EventError::InvalidReversalFraction);
    }
    for (index, value) in prices.iter().enumerate() {
        let v = value.to_f64();
        if !v.is_finite() || v <= 0.0 {
            return Err(EventError::InvalidPrice { index });
        }
    }
    let mut kind = None;
    let mut candidate = 0;
    let mut pivots = Vec::new();
    for index in 1..prices.len() {
        let price = prices[index];
        let best = prices[candidate];
        match kind {
            None => {
                kind = if price > best {
                    Some(PivotKind::High)
                } else if price < best {
                    Some(PivotKind::Low)
                } else {
                    None
                };
                candidate = index;
            }
            Some(side) => {
                let better = match side {
                    PivotKind::High => price >= best,
                    PivotKind::Low => price <= best,
                };
                if better {
                    candidate = index;
                    continue;
                }
                let distance = (price.to_f64() - best.to_f64()).abs() / best.to_f64();
                if distance >= threshold {
                    pivots.push(Pivot {
                        kind: side,
                        observation: candidate,
                        confirmation: Some(index),
                    });
                    kind = Some(if side == PivotKind::High {
                        PivotKind::Low
                    } else {
                        PivotKind::High
                    });
                    candidate = index;
                }
            }
        }
    }
    if let Some(kind) = kind {
        pivots.push(Pivot {
            kind,
            observation: candidate,
            confirmation: None,
        });
    }
    Ok(pivots.into())
}

/// Detects alternating ZigZag pivots and their reversal observations.
///
/// Ties advance the candidate to the latest equal price. A reversal at or
/// beyond the fractional threshold confirms the current candidate. The last
/// candidate remains provisional. A flat source emits no pivots.
///
/// # Errors
///
/// Rejects nonpositive or nonfinite prices and reversal fractions. Returns
/// [`EventError::IndexOutOfBounds`] if a pivot index cannot be resolved.
///
/// # Examples
///
/// ```
/// use techseq::{zigzag_pivots, AnchorSequenceExt, Sequence};
/// let view = [100,120,96].anchored();
/// let pivots = zigzag_pivots(&view,0.2)?;
/// assert_eq!(pivots.first().unwrap().confirmation.unwrap().position(),2);
/// assert!(pivots.last().unwrap().confirmation.is_none());
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn zigzag_pivots<'a, T: Numeric>(
    view: &'a AnchoredSequence<'_, T>,
    reversal_fraction: f64,
) -> Result<VecSequence<Pivot<Anchor<'a, T>>>, EventError> {
    zigzag(view.as_slice(), reversal_fraction)?
        .into_iter()
        .map(|p| p.try_map(&mut |i| locate(view, i)))
        .collect()
}

/// Describes a pullback from a high pivot to its next low pivot.
#[derive(Debug, Clone, Copy)]
pub struct Contraction<L> {
    /// The selected high pivot.
    pub high: Pivot<L>,
    /// The selected low pivot whose confirmation determines availability.
    pub low: Pivot<L>,
    /// Fractional price decline from high to low.
    pub depth: f64,
}

/// Holds the selected contractions and most recent eligible high.
#[derive(Debug, Clone)]
pub struct ContractionAnalysis<L> {
    /// High-to-low pairs within the selected lookback.
    pub contractions: VecSequence<Contraction<L>>,
    /// The most recent selected high pivot, if any.
    pub latest_high: Option<Pivot<L>>,
}

fn contractions<L, T: Numeric>(
    prices: &[T],
    threshold: f64,
    lookback: usize,
    include_provisional: bool,
    mut location: impl FnMut(usize) -> Result<L, EventError>,
) -> Result<ContractionAnalysis<L>, EventError> {
    let start = if lookback == 0 {
        0
    } else {
        prices.len().saturating_sub(lookback)
    };
    let pivots: Vec<_> = zigzag(prices, threshold)?
        .into_iter()
        .filter(|p| p.observation >= start && (include_provisional || p.confirmation.is_some()))
        .collect();
    let latest_high = pivots
        .iter()
        .rev()
        .find(|p| p.kind == PivotKind::High)
        .map(|p| p.try_map(&mut location))
        .transpose()?;
    let mut contractions = Vec::new();
    for (high, low) in pivots.iter().zip(pivots.iter().skip(1)) {
        if high.kind != PivotKind::High || low.kind != PivotKind::Low {
            continue;
        }
        let hi = prices[high.observation].to_f64();
        let lo = prices[low.observation].to_f64();
        contractions.push(Contraction {
            high: high.try_map(&mut location)?,
            low: low.try_map(&mut location)?,
            depth: (hi - lo) / hi,
        });
    }
    Ok(ContractionAnalysis {
        contractions: contractions.into(),
        latest_high,
    })
}

/// Detects high-to-low ZigZag contractions within a trailing lookback.
///
/// Zero lookback selects the full source. Provisional lows are optional and
/// retain their missing confirmation. Older highs outside the lookback are
/// never substituted for a missing eligible high.
///
/// # Errors
///
/// Uses the same price, threshold and anchor lookup errors as [`zigzag_pivots`].
///
/// # Examples
///
/// ```
/// use techseq::{detect_contractions, AnchorSequenceExt, Sequence};
/// let view = [100,120,96,115].anchored();
/// let out = detect_contractions(&view,0.1,0,false)?;
/// assert_eq!(out.contractions.first().unwrap().depth,0.2);
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn detect_contractions<'a, T: Numeric>(
    view: &'a AnchoredSequence<'_, T>,
    reversal_fraction: f64,
    lookback: usize,
    include_provisional: bool,
) -> Result<ContractionAnalysis<Anchor<'a, T>>, EventError> {
    contractions(
        view.as_slice(),
        reversal_fraction,
        lookback,
        include_provisional,
        |i| locate(view, i),
    )
}

/// Describes an inclusive interval between confirmed pivots.
#[derive(Debug, Clone, Copy)]
pub struct TrendSegment<L> {
    /// The starting pivot location.
    pub start: L,
    /// The ending pivot location, shared with the next segment.
    pub end: L,
    /// The observation that confirmed the ending pivot.
    pub confirmation: L,
    /// Ending price minus starting price.
    pub change: f64,
    /// Price change per observation interval.
    pub slope: f64,
}

fn pivot_segments<L, T: Numeric>(
    prices: &[T],
    threshold: f64,
    mut location: impl FnMut(usize) -> Result<L, EventError>,
) -> Result<VecSequence<TrendSegment<L>>, EventError> {
    let pivots = zigzag(prices, threshold)?;
    let mut segments = Vec::new();
    for (a, b) in pivots.iter().zip(pivots.iter().skip(1)) {
        let Some(confirmation) = b.confirmation else {
            continue;
        };
        let change = prices[b.observation].to_f64() - prices[a.observation].to_f64();
        segments.push(TrendSegment {
            start: location(a.observation)?,
            end: location(b.observation)?,
            confirmation: location(confirmation)?,
            change,
            slope: change / (b.observation - a.observation) as f64,
        });
    }
    Ok(segments.into())
}

/// Describes the endpoint change between consecutive confirmed ZigZag pivots.
///
/// Segments share inclusive boundaries. Each segment becomes available at
/// the confirming observation of its ending pivot. Slope uses endpoint change
/// divided by observation distance.
///
/// # Errors
///
/// Uses the same price, threshold and anchor lookup errors as [`zigzag_pivots`].
///
/// # Examples
///
/// ```
/// use techseq::{trend_segments, AnchorSequenceExt, Sequence};
/// let view = [100,120,96,115].anchored();
/// let rows = trend_segments(&view,0.1)?;
/// assert_eq!(rows.first().unwrap().slope,-24.0);
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn trend_segments<'a, T: Numeric>(
    view: &'a AnchoredSequence<'_, T>,
    reversal_fraction: f64,
) -> Result<VecSequence<TrendSegment<Anchor<'a, T>>>, EventError> {
    pivot_segments(view.as_slice(), reversal_fraction, |i| locate(view, i))
}

/// Describes an inclusive run of a single state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateSegment<L, T> {
    /// The first observation in the run.
    pub start: L,
    /// The last observation in the run.
    pub end: L,
    /// The number of observations in the run.
    pub count: usize,
    /// The shared state.
    pub state: T,
}

fn runs<T: PartialEq>(states: &[Option<T>]) -> impl Iterator<Item = (usize, usize, &T)> {
    let mut cursor = 0;
    std::iter::from_fn(move || {
        while let Some(state) = states.get(cursor) {
            let start = cursor;
            cursor += 1;
            let Some(state) = state else {
                continue;
            };
            while states.get(cursor).and_then(Option::as_ref) == Some(state) {
                cursor += 1;
            }
            return Some((start, cursor - 1, state));
        }
        None
    })
}

/// Finds maximal runs of equal present states in an anchored view.
///
/// Missing observations break runs. Start and end handles belong to the
/// original view and the count includes both endpoints.
///
/// # Examples
///
/// ```
/// use techseq::{state_segments, AnchorSequenceExt, Sequence};
/// let view = [Some(true),Some(true),None,Some(true)].anchored();
/// let rows = state_segments(&view);
/// assert_eq!(rows.len(),2);
/// assert_eq!(rows.first().unwrap().count,2);
/// ```
pub fn state_segments<'a, T: PartialEq>(
    view: &'a AnchoredSequence<'_, Option<T>>,
) -> VecSequence<StateSegment<Anchor<'a, Option<T>>, &'a T>> {
    runs(view.as_slice())
        .map(|(start, end, state)| {
            #[expect(
                clippy::expect_used,
                reason = "runs derives both endpoints from the same view's slice"
            )]
            let (start_anchor, end_anchor) = (
                locate(view, start).expect("run start belongs to the source view"),
                locate(view, end).expect("run end belongs to the source view"),
            );
            StateSegment {
                start: start_anchor,
                end: end_anchor,
                count: end - start + 1,
                state,
            }
        })
        .collect()
}

/// Returns the present-state run ending at the last observation.
///
/// Returns None when the source is empty or ends in a missing state. Scans
/// only the final run and returns anchors in the caller's original view.
///
/// # Examples
///
/// ```
/// use techseq::{state_streak, AnchorSequenceExt};
/// let view = [Some(3),None,Some(9),Some(9)].anchored();
/// assert_eq!(state_streak(&view).unwrap().count,2);
/// ```
pub fn state_streak<'a, T: PartialEq>(
    view: &'a AnchoredSequence<'_, Option<T>>,
) -> Option<StateSegment<Anchor<'a, Option<T>>, &'a T>> {
    let end = view.len().checked_sub(1)?;
    let state = view.last()?.as_ref()?;
    let count = 1 + view.as_slice()[..end]
        .iter()
        .rev()
        .take_while(|x| x.as_ref() == Some(state))
        .count();
    Some(StateSegment {
        start: view.anchor_at(end + 1 - count)?,
        end: view.anchor_at(end)?,
        count,
        state,
    })
}

/// Identifies the price's position relative to a moving center.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovingCenterState {
    /// Price is strictly above the center.
    Above,
    /// Price is strictly below the center.
    Below,
    /// Price equals the center.
    Equal,
}

/// Groups prices by their relation to an endpoint-aligned moving center.
///
/// Returns inclusive source indices and counts. Above, below and equal are
/// distinct states. Nonfinite price or center values break runs.
///
/// # Errors
///
/// Rejects invalid periods or center settings on any input size.
///
/// # Examples
///
/// ```
/// use techseq::{ma_segments, CenterModel, Sequence};
/// let segments = ma_segments(&[1,2,3,3,1],2,CenterModel::Sma)?;
/// assert_eq!(segments.first().unwrap().start,1);
/// assert_eq!(segments.first().unwrap().count,2);
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn ma_segments<S: Sequence + ?Sized>(
    sequence: &S,
    period: impl TryInto<usize>,
    model: CenterModel,
) -> Result<VecSequence<StateSegment<usize, MovingCenterState>>, EventError>
where
    S::Element: Numeric,
{
    let period = validate_period(period)?;
    let centers = moving_center(sequence, period, model)?;
    let offset = period - 1;
    let states: Vec<_> = sequence
        .iter()
        .skip(offset)
        .zip(centers)
        .map(|(value, center)| {
            strict_side(value.to_f64(), center).map(|side| match side {
                Ordering::Less => MovingCenterState::Below,
                Ordering::Equal => MovingCenterState::Equal,
                Ordering::Greater => MovingCenterState::Above,
            })
        })
        .collect();
    Ok(runs(&states)
        .map(|(start, end, &state)| StateSegment {
            start: offset + start,
            end: offset + end,
            count: end - start + 1,
            state,
        })
        .collect())
}

/// Finds the zero or interpolated exposure sign change nearest spot.
///
/// Works on a hypothetical price axis. Each exact sampled zero is a candidate.
/// Adjacent strict sign changes are interpolated with scaled exposure magnitudes.
/// Equal distances choose the lower candidate. An empty candidate set yields None.
///
/// # Errors
///
/// Rejects invalid spot, unequal lengths, nonpositive or unordered prices, and
/// nonfinite exposures.
///
/// # Examples
///
/// ```
/// use techseq::gamma_flip;
/// assert_eq!(gamma_flip(&[90,110],&[-1,1],100.0)?,Some(100.0));
/// # Ok::<(), techseq::EventError>(())
/// ```
pub fn gamma_flip(
    prices: &(impl Sequence<Element: Numeric> + ?Sized),
    exposures: &(impl Sequence<Element: Numeric> + ?Sized),
    spot: f64,
) -> Result<Option<f64>, EventError> {
    if !spot.is_finite() || spot <= 0.0 {
        return Err(EventError::InvalidSpot);
    }
    check_lengths(prices.len(), exposures.len())?;
    let mut previous: Option<(f64, f64)> = None;
    let mut best: Option<f64> = None;
    for (index, (price, exposure)) in prices.iter().zip(exposures.iter()).enumerate() {
        let price = price.to_f64();
        let exposure = exposure.to_f64();
        if !price.is_finite() || price <= 0.0 {
            return Err(EventError::InvalidPrice { index });
        }
        if previous.is_some_and(|(p, _)| price <= p) {
            return Err(EventError::UnorderedScenario { index });
        }
        if !exposure.is_finite() {
            return Err(EventError::NonFiniteExposure { index });
        }
        let candidate = if exposure == 0.0 {
            Some(price)
        } else if let Some((p, e)) = previous
            && e != 0.0
            && e.is_sign_positive() != exposure.is_sign_positive()
        {
            let scale = e.abs().max(exposure.abs());
            let left = e.abs() / scale;
            let fraction = left / (left + exposure.abs() / scale);
            Some(p + (price - p) * fraction)
        } else {
            None
        };
        if let Some(candidate) = candidate
            && best.is_none_or(|current| (candidate - spot).abs() < (current - spot).abs())
        {
            best = Some(candidate);
        }
        previous = Some((price, exposure));
    }
    Ok(best)
}

impl<T: Numeric> TimeSeries<T> {
    /// Counts observations since the latest trailing high on this clock.
    ///
    /// The lookback counts observations, even across irregular UTC gaps.
    /// Selection and empty or unordered behavior follow [`days_since_high`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp};
    /// let times = [1, 9, 40].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let values = TimeSeries::from_columns(times, [1, 5, 3])?;
    /// assert_eq!(values.days_since_high(0), Some(1));
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn days_since_high(&self, lookback: usize) -> Option<usize> {
        days_since_high(&self.values(), lookback)
    }

    fn pivot_locations(
        &self,
        pivots: VecSequence<Pivot<usize>>,
    ) -> Result<VecSequence<Pivot<TimedLocation>>, EventError> {
        pivots
            .into_iter()
            .map(|p| p.try_map(&mut |i| timed_location(self, i)))
            .collect()
    }

    /// Locates confirmed local highs on the source clock.
    ///
    /// Uses the same policy as [`peaks`]. Returned locations include their
    /// original indices and UTC instants.
    ///
    /// # Errors
    ///
    /// Uses the radius validation and index lookup errors of [`peaks`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 4, 8, 15].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times,[100,120,96,115])?;
    /// let result = series.peaks(1, 0)?;
    /// assert_eq!(result.first().unwrap().observation.index, 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn peaks(
        &self,
        radius: impl TryInto<usize>,
        min_distance: usize,
    ) -> Result<VecSequence<Pivot<TimedLocation>>, EventError> {
        self.pivot_locations(local_extrema(
            self.values().as_slice(),
            validate_period(radius)?,
            min_distance,
            PivotKind::High,
        ))
    }

    /// Locates confirmed local lows on the source clock.
    ///
    /// Uses the same policy as [`valleys`]. Returned locations include their
    /// original indices and UTC instants.
    ///
    /// # Errors
    ///
    /// Uses the radius validation and index lookup errors of [`valleys`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 4, 8, 15].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times,[100,120,96,115])?;
    /// let result = series.valleys(1, 0)?;
    /// assert_eq!(result.first().unwrap().observation.index, 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn valleys(
        &self,
        radius: impl TryInto<usize>,
        min_distance: usize,
    ) -> Result<VecSequence<Pivot<TimedLocation>>, EventError> {
        self.pivot_locations(local_extrema(
            self.values().as_slice(),
            validate_period(radius)?,
            min_distance,
            PivotKind::Low,
        ))
    }

    /// Locates ZigZag reversals on the source clock.
    ///
    /// Uses the same policy as [`zigzag_pivots`]. Returned locations include their
    /// original indices and UTC instants.
    ///
    /// # Errors
    ///
    /// Uses the price, threshold and index lookup errors of [`zigzag_pivots`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 4, 8, 15].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times,[100,120,96,115])?;
    /// let result = series.zigzag_pivots(0.1)?;
    /// assert_eq!(result.first().unwrap().confirmation.unwrap().timestamp, times[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn zigzag_pivots(
        &self,
        reversal_fraction: f64,
    ) -> Result<VecSequence<Pivot<TimedLocation>>, EventError> {
        self.pivot_locations(zigzag(self.values().as_slice(), reversal_fraction)?)
    }

    /// Locates ZigZag contractions on the source clock.
    ///
    /// Uses the same policy as [`detect_contractions`]. Returned locations include their
    /// original indices and UTC instants.
    ///
    /// # Errors
    ///
    /// Uses the price, threshold and index lookup errors of [`detect_contractions`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 4, 8, 15].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times,[100,120,96,115])?;
    /// let result = series.detect_contractions(0.1, 0, false)?;
    /// assert_eq!(result.contractions.first().unwrap().low.observation.timestamp, times[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn detect_contractions(
        &self,
        reversal_fraction: f64,
        lookback: usize,
        include_provisional: bool,
    ) -> Result<ContractionAnalysis<TimedLocation>, EventError> {
        contractions(
            self.values().as_slice(),
            reversal_fraction,
            lookback,
            include_provisional,
            |i| timed_location(self, i),
        )
    }

    /// Locates confirmed endpoint trends on the source clock.
    ///
    /// Uses the same policy as [`trend_segments`]. Returned locations include their
    /// original indices and UTC instants.
    ///
    /// # Errors
    ///
    /// Uses the price, threshold and index lookup errors of [`trend_segments`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 4, 8, 15].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times,[100,120,96,115])?;
    /// let result = series.trend_segments(0.1)?;
    /// assert_eq!(result.first().unwrap().end.timestamp, times[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn trend_segments(
        &self,
        reversal_fraction: f64,
    ) -> Result<VecSequence<TrendSegment<TimedLocation>>, EventError> {
        pivot_segments(self.values().as_slice(), reversal_fraction, |i| {
            timed_location(self, i)
        })
    }

    /// Locates moving-center intervals on the source clock.
    ///
    /// Uses the same policy as [`ma_segments`]. Returned locations include their
    /// original indices and UTC instants.
    ///
    /// # Errors
    ///
    /// Uses the configuration validation of [`ma_segments`]. Returns
    /// [`EventError::IndexOutOfBounds`] if a segment endpoint cannot be resolved.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1, 4, 8, 15].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let series = TimeSeries::from_columns(times,[100,120,96,115])?;
    /// let result = series.ma_segments(2, techseq::CenterModel::Sma)?;
    /// assert_eq!(result.first().unwrap().start.timestamp, times[1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ma_segments(
        &self,
        period: impl TryInto<usize>,
        model: CenterModel,
    ) -> Result<VecSequence<StateSegment<TimedLocation, MovingCenterState>>, EventError> {
        ma_segments(&self.values(), period, model)?
            .into_iter()
            .map(|row| {
                Ok(StateSegment {
                    start: timed_location(self, row.start)?,
                    end: timed_location(self, row.end)?,
                    count: row.count,
                    state: row.state,
                })
            })
            .collect()
    }
}

impl<T: PartialEq> TimeSeries<Option<T>> {
    /// Finds consecutive equal present states on the source clock.
    ///
    /// Missing states break runs. Each inclusive endpoint keeps its source
    /// index and timestamp, and the returned state borrows its first row.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, TimeSeries, UtcTimestamp};
    /// let times = [1,5].map(|s|UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let states = TimeSeries::from_columns(times,[Some(true),Some(true)])?;
    /// assert_eq!(states.state_segments().first().unwrap().end.timestamp,times[1]);
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn state_segments(&self) -> VecSequence<StateSegment<TimedLocation, &T>> {
        let mut previous: Option<StateSegment<TimedLocation, &T>> = None;
        let mut result = Vec::new();
        for (index, row) in self.iter().enumerate() {
            if let Some(value) = &row.value {
                let location = TimedLocation {
                    index,
                    timestamp: row.timestamp,
                };
                if let Some(run) = &mut previous
                    && run.state == value
                {
                    run.end = location;
                    run.count += 1;
                    continue;
                }
                if let Some(run) = previous.replace(StateSegment {
                    start: location,
                    end: location,
                    count: 1,
                    state: value,
                }) {
                    result.push(run);
                }
            } else if let Some(run) = previous.take() {
                result.push(run);
            }
        }
        result.extend(previous);
        result.into()
    }

    /// Returns the current present-state run on the source clock.
    ///
    /// A missing final value or an empty series has no active streak. The
    /// returned bounds identify the inclusive run on the original clock.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{TimeSeries, UtcTimestamp};
    /// let times = [1,5].map(|s|UtcTimestamp::from_timestamp_secs(s).unwrap());
    /// let states = TimeSeries::from_columns(times,[Some(true),None])?;
    /// assert!(states.state_streak().is_none());
    /// # Ok::<(), techseq::TimeError>(())
    /// ```
    pub fn state_streak(&self) -> Option<StateSegment<TimedLocation, &T>> {
        let end = self.len().checked_sub(1)?;
        let state = self.last()?.value.as_ref()?;
        let count = 1 + self.as_slice()[..end]
            .iter()
            .rev()
            .take_while(|row| row.value.as_ref() == Some(state))
            .count();
        Some(StateSegment {
            start: timed_location(self, end + 1 - count).ok()?,
            end: timed_location(self, end).ok()?,
            count,
            state,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AnchorSequenceExt;

    #[test]
    fn locate_returns_an_anchor_in_the_original_view() -> Result<(), EventError> {
        let values = [10, 20];
        let view = values.anchored();
        let anchor = locate(&view, 1)?;
        assert_eq!(anchor.position(), 1);
        assert_eq!(*anchor.value(), 20);
        assert!(anchor.belongs_to(&view));
        Ok(())
    }

    #[test]
    fn locate_reports_out_of_bounds_indices_including_empty_views() {
        let values = [10, 20];
        let view = values.anchored();
        for index in [2, usize::MAX] {
            assert_eq!(
                locate(&view, index).err(),
                Some(EventError::IndexOutOfBounds { index, len: 2 })
            );
        }
        let empty = [0_i32; 0].anchored();
        assert_eq!(
            locate(&empty, 0).err(),
            Some(EventError::IndexOutOfBounds { index: 0, len: 0 })
        );
    }

    #[test]
    fn timed_location_checks_bounds_and_preserves_timestamp_precision() -> Result<(), EventError> {
        let timestamp = UtcTimestamp::UNIX_EPOCH + chrono::TimeDelta::nanoseconds(123);
        let series = TimeSeries::from_columns([UtcTimestamp::UNIX_EPOCH, timestamp], [10, 20])?;
        assert_eq!(
            timed_location(&series, 1)?,
            TimedLocation {
                index: 1,
                timestamp,
            }
        );
        for index in [2, usize::MAX] {
            assert_eq!(
                timed_location(&series, index),
                Err(EventError::IndexOutOfBounds { index, len: 2 })
            );
        }
        let empty = TimeSeries::<i32>::try_new(Vec::new())?;
        assert_eq!(
            timed_location(&empty, 0),
            Err(EventError::IndexOutOfBounds { index: 0, len: 0 })
        );
        Ok(())
    }

    #[test]
    fn timed_pivot_lookup_propagates_a_missing_confirmation() -> Result<(), EventError> {
        let series = TimeSeries::from_columns([UtcTimestamp::UNIX_EPOCH], [10])?;
        let pivots = vec![Pivot {
            kind: PivotKind::High,
            observation: 0,
            confirmation: Some(1),
        }];
        assert_eq!(
            series.pivot_locations(pivots.into()).err(),
            Some(EventError::IndexOutOfBounds { index: 1, len: 1 })
        );
        Ok(())
    }

    #[test]
    fn pivot_mapping_propagates_an_invalid_confirmation_index() {
        let values = [10, 20];
        let view = values.anchored();
        let pivot = Pivot {
            kind: PivotKind::High,
            observation: 1,
            confirmation: Some(2),
        };
        assert_eq!(
            pivot.try_map(&mut |i| locate(&view, i)).err(),
            Some(EventError::IndexOutOfBounds { index: 2, len: 2 })
        );
    }
}
