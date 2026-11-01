//! Defines typed Bollinger rows and their database tuple conversions.
//!
//! [`BollingerPoint`] uses canonical `(upper, middle, lower)` field order.
//! [`BollingerSequence`] reuses vector-backed sequence storage and typed column
//! operations. These are data foundations; this module does not calculate bands.
//! Values are accepted as supplied, including NaN, infinity, and unordered bounds.
//!
//! # Examples
//!
//! ```
//! use techseq::{BollingerSequence, MultiSequenceExt, NumericSequenceExt, Sequence};
//!
//! let rows: Vec<(f64, f64, f64)> = vec![(3.0, 2.0, 1.0), (4.0, 3.0, 2.0)];
//! let bands: BollingerSequence = rows.into();
//! let (upper, middle, lower) = bands.unzip();
//! assert_eq!(upper.mean(), Some(3.5));
//! assert_eq!(middle.as_slice(), &[2.0, 3.0]);
//! assert_eq!(lower.as_slice(), &[1.0, 2.0]);
//! ```

use crate::core::{multiple_seq::MultiPoint, sequence::VecSequence};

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
