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

//! Calculates Bollinger bands and defines their typed rows and tuple conversions.
//!
//! [`BollingerPoint`] uses canonical `(upper, middle, lower)` field order.
//! [`BollingerSequence`] reuses vector-backed sequence storage and typed column
//! operations. [`bollinger_bands`] uses complete trailing means and population
//! standard deviations. Record construction accepts values as supplied, including
//! NaN, infinity, and unordered bounds; indicator configuration is checked separately.
//!
//! # Examples
//!
//! ```
//! use techseq::{MultiSequenceExt, Sequence, TechnicalError, TechnicalSequenceExt};
//!
//! let prices = [100.0, 102.0, 104.0, 106.0];
//! let bands = prices.bollinger_bands(2, 2.0)?;
//! let (upper, middle, lower) = bands.unzip();
//! assert_eq!(upper.as_slice(), &[103.0, 105.0, 107.0]);
//! assert_eq!(middle.as_slice(), &[101.0, 103.0, 105.0]);
//! assert_eq!(lower.as_slice(), &[99.0, 101.0, 103.0]);
//! # Ok::<(), TechnicalError>(())
//! ```

use super::TechnicalError;
use crate::core::{
    multiple_seq::MultiPoint,
    numerical::{Numeric, NumericSequenceExt},
    sequence::{Sequence, VecSequence, validate_period},
};

/// Calculates Bollinger bands around complete trailing arithmetic means.
///
/// Measures a price series' dispersion with `upper = mean + multiplier * sd`
/// and `lower = mean - multiplier * sd`, using population [`sd`](crate::sd).
/// Returns owned [`BollingerPoint`] rows in `(upper, middle, lower)` order,
/// preserving the source and window order. Results start at source index
/// `period - 1`, without padding: `n - period + 1` rows when enough observations
/// exist, otherwise empty. Constant windows have coincident bands when their
/// mean and SD remain finite.
///
/// Observations convert to `f64`, possibly rounding large integers. NaN and
/// infinity follow mean/SD arithmetic; they are not filtered. A zero multiplier
/// collapses finite bands to the mean, but does not mask a nonfinite SD. Finite
/// arithmetic can overflow. An affected window does not contaminate later windows.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for a zero, negative, or unrepresentable
/// integer period, then [`TechnicalError::InvalidMultiplier`] for a negative or
/// nonfinite multiplier. Both are validated even for empty or undersized sources.
/// Valid oversized periods produce empty output.
///
/// # Examples
///
/// ```
/// use techseq::{bollinger_bands, MultiSequenceExt, Sequence, TechnicalError};
///
/// let bands = bollinger_bands(&[1, 3, 5], 2, 2.0)?;
/// let (upper, middle, lower) = bands.unzip();
/// assert_eq!(upper.as_slice(), &[4.0, 6.0]);
/// assert_eq!(middle.as_slice(), &[2.0, 4.0]);
/// assert_eq!(lower.as_slice(), &[0.0, 2.0]);
/// # Ok::<(), TechnicalError>(())
/// ```
pub fn bollinger_bands<S, P>(
    sequence: &S,
    period: P,
    multiplier: f64,
) -> Result<BollingerSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    if !multiplier.is_finite() || multiplier < 0.0 {
        return Err(TechnicalError::InvalidMultiplier);
    }
    #[expect(clippy::expect_used, reason = "period has been validated before")]
    Ok(sequence.window(period)?.apply(|window| {
        // Validated positive windows make both reductions nonempty. Constructing
        // all fields from one window keeps their offsets and lengths identical.
        let middle = window.mean().expect("a positive-width window is nonempty");
        let width = multiplier * window.sd().expect("a positive-width window is nonempty");
        BollingerPoint {
            upper: middle + width,
            middle,
            lower: middle - width,
        }
    }))
}

/// Stores one observation's upper, middle, and lower Bollinger values.
///
/// Canonical tuple and column order is `(upper, middle, lower)`. Fields remain
/// `f64` without conversion, rounding, or semantic validation: no ordering,
/// finiteness, timestamp, period, or band-calculation policy is imposed.
/// The type is a record rather than a numerical scalar.
///
/// # Examples
///
/// ```
/// use techseq::BollingerPoint;
///
/// let point: BollingerPoint = (3.0, 2.0, 1.0).into();
/// assert_eq!(point.upper, 3.0);
/// let fields: (f64, f64, f64) = point.into();
/// assert_eq!(fields, (3.0, 2.0, 1.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollingerPoint {
    /// The upper band value, in tuple/column position zero.
    pub upper: f64,
    /// The middle band value, in tuple/column position one.
    pub middle: f64,
    /// The lower band value, in tuple/column position two.
    pub lower: f64,
}

/// Stores Bollinger points in an ordinary vector-backed sequence.
///
/// This alias adds no new storage or collection semantics. It retains standard
/// `Sequence` operations and uses `MultiSequenceExt` for typed column separation.
/// Import/export of database rows consumes owned vectors in canonical
/// `(upper, middle, lower)` order. Explicitly annotate the target type when using
/// `into`, because the same tuples can also remain ordinary tuple rows.
///
/// # Examples
///
/// ```
/// use techseq::{BollingerSequence, Sequence};
///
/// let query_rows = vec![(3.0, 2.0, 1.0)];
/// let bands: BollingerSequence = query_rows.into();
/// assert_eq!(bands.first().unwrap().middle, 2.0);
/// let query_rows: Vec<(f64, f64, f64)> = bands.into();
/// assert_eq!(query_rows, vec![(3.0, 2.0, 1.0)]);
/// ```
///
/// Database rows must match the canonical shape:
///
/// ```compile_fail
/// use techseq::BollingerSequence;
/// let _: BollingerSequence = vec![(3.0, 2.0)].into();
/// ```
pub type BollingerSequence = VecSequence<BollingerPoint>;

impl From<(f64, f64, f64)> for BollingerPoint {
    fn from((upper, middle, lower): (f64, f64, f64)) -> Self {
        Self {
            upper,
            middle,
            lower,
        }
    }
}

impl From<BollingerPoint> for (f64, f64, f64) {
    fn from(point: BollingerPoint) -> Self {
        (point.upper, point.middle, point.lower)
    }
}

impl MultiPoint for BollingerPoint {
    type Fields = (f64, f64, f64);

    fn into_fields(self) -> Self::Fields {
        self.into()
    }

    fn from_fields(fields: Self::Fields) -> Self {
        fields.into()
    }
}

impl From<Vec<(f64, f64, f64)>> for VecSequence<BollingerPoint> {
    fn from(rows: Vec<(f64, f64, f64)>) -> Self {
        rows.into_iter().map(BollingerPoint::from).collect()
    }
}

impl From<VecSequence<BollingerPoint>> for Vec<(f64, f64, f64)> {
    fn from(rows: VecSequence<BollingerPoint>) -> Self {
        rows.into_iter().map(Into::into).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MultiSequenceExt, NumericSequenceExt, Sequence, zip_as};

    /// Distinguishes population spread from sample spread and verifies row offsets.
    #[test]
    fn calculated_bands_use_complete_population_windows() {
        let source = [1, 2, 3, 4, 5];
        let bands = bollinger_bands(&source, 3, 2.0).unwrap();
        let width = 2.0 * (2.0_f64 / 3.0).sqrt();
        assert_eq!(bands.len(), 3);
        for (point, center) in bands.iter().zip([2.0, 3.0, 4.0]) {
            assert_eq!(point.middle, center);
            assert!((point.upper - (center + width)).abs() < 1e-12);
            assert!((point.lower - (center - width)).abs() < 1e-12);
        }
        assert_eq!(source, [1, 2, 3, 4, 5]);
        assert_eq!(bollinger_bands(&source, 5, 2.0).unwrap().len(), 1);
        let flat = bollinger_bands(&[7, 7, 7], 2, 2.0).unwrap();
        assert!(
            flat.iter()
                .all(|point| point.into_fields() == (7.0, 7.0, 7.0))
        );
        let single = bollinger_bands(&[1_f32, 3.0], 1, 2.0).unwrap();
        assert_eq!(single.first().unwrap().into_fields(), (1.0, 1.0, 1.0));
        let zero = bollinger_bands(&source, 3, 0.0).unwrap();
        assert!(
            zero.iter()
                .all(|point| point.upper == point.middle && point.lower == point.middle)
        );
    }

    /// Retains per-window IEEE results and recovers once NaN leaves a window.
    #[test]
    fn calculated_bands_propagate_nonfinite_values_without_filtering() {
        let bands = bollinger_bands(&[f64::NAN, 1.0, 3.0, 5.0], 2, 2.0).unwrap();
        let first = bands.first().unwrap();
        assert!(first.upper.is_nan() && first.middle.is_nan() && first.lower.is_nan());
        assert_eq!(bands.get(1).unwrap().into_fields(), (4.0, 2.0, 0.0));
        assert_eq!(bands.get(2).unwrap().into_fields(), (6.0, 4.0, 2.0));
        let infinite = bollinger_bands(&[1.0, f64::INFINITY], 2, 0.0).unwrap();
        let point = infinite.first().unwrap();
        assert_eq!(point.middle, f64::INFINITY);
        assert!(point.upper.is_nan() && point.lower.is_nan());
        let overflow = bollinger_bands(&[f64::MAX; 2], 2, 2.0).unwrap();
        assert_eq!(overflow.first().unwrap().middle, f64::INFINITY);
        assert_eq!(overflow.first().unwrap().upper, f64::INFINITY);
        assert!(overflow.first().unwrap().lower.is_nan());
    }

    /// Verifies database import/export and both point conversion directions.
    #[test]
    fn tuple_rows_roundtrip_in_canonical_order() {
        let source = vec![(3.0, 2.0, 1.0), (4.0, 3.0, 2.0)];
        let bands: BollingerSequence = source.clone().into();
        assert_eq!(bands.first().unwrap().upper, 3.0);
        assert_eq!(bands.last().unwrap().middle, 3.0);
        assert_eq!(bands.last().unwrap().lower, 2.0);
        let output: Vec<(f64, f64, f64)> = bands.into();
        assert_eq!(output, source);
        let point = BollingerPoint::from_fields(source[0]);
        assert_eq!(point.into_fields(), source[0]);
        assert_eq!(
            BollingerPoint::from(source[1]),
            BollingerPoint::from_fields(source[1])
        );
    }

    /// Proves typed zip/unzip preserve domain order and ordinary numerical methods.
    #[test]
    fn band_columns_roundtrip_and_support_statistics() {
        let bands: BollingerSequence = zip_as(([3.0, 4.0], [2.0, 3.0], [1.0, 2.0])).unwrap();
        let (upper, middle, lower) = bands.unzip_cloned();
        assert_eq!(upper.mean(), Some(3.5));
        assert_eq!(middle.as_slice(), &[2.0, 3.0]);
        assert_eq!(lower.as_slice(), &[1.0, 2.0]);
        assert_eq!(
            zip_as::<BollingerPoint, _>((upper, middle, lower)).unwrap(),
            bands
        );
        let (upper, middle, lower) = bands.unzip();
        assert_eq!(upper.as_slice(), &[3.0, 4.0]);
        assert_eq!(middle.as_slice(), &[2.0, 3.0]);
        assert_eq!(lower.as_slice(), &[1.0, 2.0]);
    }

    /// Checks empty import, typed empty columns, and ordinary point collection.
    #[test]
    fn empty_and_existing_collection_paths_work() {
        let bands: BollingerSequence = Vec::<(f64, f64, f64)>::new().into();
        let (upper, middle, lower) = bands.unzip();
        assert!(upper.is_empty());
        let bands: BollingerSequence = zip_as((upper, middle, lower)).unwrap();
        let rows: Vec<(f64, f64, f64)> = bands.into();
        assert!(rows.is_empty());
        let point = BollingerPoint::from((3.0, 2.0, 1.0));
        let bands: BollingerSequence = [point].into_iter().collect();
        assert_eq!(bands.first(), Some(&point));
        assert_eq!(BollingerSequence::from(vec![point]), bands);
        // FromIterator continues to infer tuple rows rather than named points.
        let tuples = [(3.0, 2.0, 1.0)].into_iter().collect::<VecSequence<_>>();
        assert_eq!(tuples.first(), Some(&(3.0, 2.0, 1.0)));
    }

    /// Preserves NaN payloads, signed zeros, infinity, and unordered input bounds.
    #[test]
    fn point_conversions_preserve_float_bits_without_validation() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let source = vec![(nan, -0.0, f64::INFINITY), (-5.0, 0.0, 5.0)];
        let bands: BollingerSequence = source.clone().into();
        let columns = bands.unzip();
        let bands: BollingerSequence = zip_as(columns).unwrap();
        let output: Vec<(f64, f64, f64)> = bands.into();
        for (actual, expected) in output.into_iter().zip(source) {
            assert_eq!(actual.0.to_bits(), expected.0.to_bits());
            assert_eq!(actual.1.to_bits(), expected.1.to_bits());
            assert_eq!(actual.2.to_bits(), expected.2.to_bits());
        }
    }
}
