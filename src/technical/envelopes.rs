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

//! Calculates percentage envelopes around complete trailing arithmetic means.
//!
//! [`percentage_envelopes`] produces [`EnvelopeSequence`] rows in canonical
//! `(upper, middle, lower)` order. Percentage widths are in percentage points;
//! named rows support typed zip/unzip and database tuple conversion in the same
//! way as Bollinger rows, while retaining their distinct indicator identity.
//!
//! # Examples
//!
//! ```
//! use techseq::{percentage_envelopes, MultiSequenceExt, Sequence, TechnicalError};
//!
//! let (upper, middle, lower) = percentage_envelopes(&[100, 120, 140], 2, 10.0)?.unzip();
//! assert_eq!(middle.as_slice(), &[110.0, 130.0]);
//! assert!((upper.first().unwrap() - 121.0).abs() < 1e-12);
//! assert_eq!(lower.first(), Some(&99.0));
//! # Ok::<(), TechnicalError>(())
//! ```

use super::TechnicalError;
use crate::core::{
    multiple_seq::MultiPoint,
    numerical::{Numeric, NumericSequenceExt},
    sequence::{Sequence, VecSequence, validate_period},
};

/// Stores one observation's nominal upper, middle, and lower envelope values.
///
/// Canonical field/column order is `(upper, middle, lower)`, all `f64`. Raw record
/// construction and tuple conversion impose no finiteness or ordering checks.
/// For signed negative centers, the percentage formula can make nominal upper
/// smaller than lower; fields are never silently reordered.
///
/// # Examples
///
/// ```
/// use techseq::{EnvelopePoint, MultiPoint};
///
/// let point: EnvelopePoint = (110.0, 100.0, 90.0).into();
/// assert_eq!(point.upper, 110.0);
/// assert_eq!(point.into_fields(), (110.0, 100.0, 90.0));
/// let fields: (f64, f64, f64) = point.into();
/// assert_eq!(EnvelopePoint::from_fields(fields), point);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvelopePoint {
    /// The nominal upper value, in tuple/column position zero.
    pub upper: f64,
    /// The center mean, in tuple/column position one.
    pub middle: f64,
    /// The nominal lower value, in tuple/column position two.
    pub lower: f64,
}

/// Stores named percentage-envelope rows in vector-backed sequence storage.
///
/// This is an ordinary [`VecSequence<EnvelopePoint>`], supporting generic
/// sequence operations and [`MultiSequenceExt`](crate::MultiSequenceExt).
/// Owned database-row vectors convert in both directions in canonical
/// `(upper, middle, lower)` order without changing floating-point bits.
///
/// # Examples
///
/// ```
/// use techseq::{EnvelopeSequence, MultiSequenceExt, Sequence};
///
/// let rows = vec![(110.0, 100.0, 90.0)];
/// let envelopes: EnvelopeSequence = rows.clone().into();
/// assert_eq!(envelopes.unzip_cloned().1.as_slice(), &[100.0]);
/// let output: Vec<(f64, f64, f64)> = envelopes.into();
/// assert_eq!(output, rows);
/// ```
pub type EnvelopeSequence = VecSequence<EnvelopePoint>;

impl From<(f64, f64, f64)> for EnvelopePoint {
    fn from((upper, middle, lower): (f64, f64, f64)) -> Self {
        Self {
            upper,
            middle,
            lower,
        }
    }
}

impl From<EnvelopePoint> for (f64, f64, f64) {
    fn from(point: EnvelopePoint) -> Self {
        (point.upper, point.middle, point.lower)
    }
}

impl MultiPoint for EnvelopePoint {
    type Fields = (f64, f64, f64);

    fn into_fields(self) -> Self::Fields {
        self.into()
    }

    fn from_fields(fields: Self::Fields) -> Self {
        fields.into()
    }
}

impl From<Vec<(f64, f64, f64)>> for VecSequence<EnvelopePoint> {
    fn from(rows: Vec<(f64, f64, f64)>) -> Self {
        rows.into_iter().map(EnvelopePoint::from).collect()
    }
}

impl From<VecSequence<EnvelopePoint>> for Vec<(f64, f64, f64)> {
    fn from(rows: VecSequence<EnvelopePoint>) -> Self {
        rows.into_iter().map(Into::into).collect()
    }
}

/// Calculates percentage envelopes around complete trailing arithmetic means.
///
/// Expresses relative distance from a smoothed price: `upper = mean*(1+d/100)`
/// and `lower = mean*(1-d/100)`, where `d = percentage` (`5.0` means 5%). Returns
/// owned [`EnvelopePoint`] rows in `(upper, middle, lower)` order, starting at
/// source index `period - 1` without padding. There are `n - period + 1` rows when
/// enough observations exist, otherwise empty. The borrowed source is unchanged.
///
/// Zero width collapses finite bands to the mean. Widths above 100 are permitted;
/// negative centers retain the algebraic field order rather than sorted bounds.
/// Observations convert to `f64`, which may round large integers; NaN, infinity,
/// and overflow follow mean/multiplication arithmetic without filtering.
/// Each window is independent, so NaN leaves the output when it leaves the window.
///
/// # Errors
///
/// Returns [`TechnicalError::Sequence`] for a zero, negative, or unrepresentable
/// integer period, then [`TechnicalError::InvalidPercentage`] for a negative or
/// nonfinite percentage. Validation also applies to empty/undersized sources.
/// Valid oversized periods produce empty output.
///
/// # Examples
///
/// ```
/// use techseq::{percentage_envelopes, Sequence, TechnicalError};
///
/// let envelopes = percentage_envelopes(&[100, 100, 200], 2, 10.0)?;
/// assert!((envelopes.first().unwrap().upper - 110.0).abs() < 1e-12);
/// assert_eq!(envelopes.first().unwrap().lower, 90.0);
/// assert_eq!(envelopes.last().unwrap().middle, 150.0);
/// # Ok::<(), TechnicalError>(())
/// ```
pub fn percentage_envelopes<S, P>(
    sequence: &S,
    period: P,
    percentage: f64,
) -> Result<EnvelopeSequence, TechnicalError>
where
    S: Sequence + ?Sized,
    S::Element: Numeric,
    P: TryInto<usize>,
{
    let period = validate_period(period)?;
    if !percentage.is_finite() || percentage < 0.0 {
        return Err(TechnicalError::InvalidPercentage);
    }
    let fraction = percentage / 100.0;

    #[expect(clippy::expect_used, reason = "period has been validated before")]
    Ok(sequence.window(period)?.apply(|window| {
        // A validated positive window always has a mean. All fields share that
        // one center, so no positional zip or length reconciliation is necessary.
        let middle = window.mean().expect("a positive-width window is nonempty");
        EnvelopePoint {
            upper: middle * (1.0 + fraction),
            middle,
            lower: middle * (1.0 - fraction),
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MultiSequenceExt, zip_as};

    /// Verifies percentage-point units and complete-window source alignment.
    #[test]
    fn calculated_envelopes_use_percentage_points_and_window_means() {
        let source = [100, 120, 140];
        let rows = percentage_envelopes(&source, 2, 10.0).unwrap();
        assert_eq!(rows.len(), 2);
        for (point, (upper, middle, lower)) in rows
            .iter()
            .zip([(121.0, 110.0, 99.0), (143.0, 130.0, 117.0)])
        {
            assert!((point.upper - upper).abs() < 1e-12);
            assert_eq!(point.middle, middle);
            assert!((point.lower - lower).abs() < 1e-12);
        }
        assert_eq!(source, [100, 120, 140]);
        assert_eq!(percentage_envelopes(&source, 3, 10.0).unwrap().len(), 1);
        assert_eq!(
            percentage_envelopes(&[10_u32], 1, 0.0)
                .unwrap()
                .first()
                .unwrap()
                .into_fields(),
            (10.0, 10.0, 10.0)
        );
        let negative = percentage_envelopes(&[-100], 1, 10.0).unwrap();
        assert!((negative.first().unwrap().upper + 110.0).abs() < 1e-12);
        assert_eq!(negative.first().unwrap().lower, -90.0);
        let wide = percentage_envelopes(&[100], 1, 200.0).unwrap();
        assert_eq!(wide.first().unwrap().into_fields(), (300.0, 100.0, -100.0));
    }

    /// Checks that nonfinite observations remain data and rolling windows recover.
    #[test]
    fn envelopes_propagate_ieee_values_independently_per_window() {
        let rows = percentage_envelopes(&[f64::NAN, 100.0, 100.0], 2, 10.0).unwrap();
        let point = rows.first().unwrap();
        assert!(point.upper.is_nan() && point.middle.is_nan() && point.lower.is_nan());
        assert_eq!(rows.last().unwrap().middle, 100.0);
        let rows = percentage_envelopes(&[f64::INFINITY], 1, 100.0).unwrap();
        let point = rows.first().unwrap();
        assert_eq!(point.upper, f64::INFINITY);
        assert_eq!(point.middle, f64::INFINITY);
        assert!(point.lower.is_nan()); // Infinity times the zero lower factor.
        let rows = percentage_envelopes(&[f64::MAX; 2], 2, 5.0).unwrap();
        assert_eq!(rows.first().unwrap().middle, f64::INFINITY);
    }

    /// Proves tuple and checked column conversions retain field order and bits.
    #[test]
    fn envelope_rows_roundtrip_through_columns_and_database_tuples() {
        let nan = f64::from_bits(0x7ff8_0000_0000_0042);
        let source = vec![(110.0, 100.0, 90.0), (nan, -0.0, f64::INFINITY)];
        let rows: EnvelopeSequence = source.clone().into();
        let (upper, middle, lower) = rows.unzip_cloned();
        assert_eq!(middle.get(1).unwrap().to_bits(), (-0.0_f64).to_bits());
        let reconstructed: EnvelopeSequence = zip_as((upper, middle, lower)).unwrap();
        let output: Vec<(f64, f64, f64)> = reconstructed.into();
        for (actual, expected) in output.into_iter().zip(source) {
            assert_eq!(actual.0.to_bits(), expected.0.to_bits());
            assert_eq!(actual.1.to_bits(), expected.1.to_bits());
            assert_eq!(actual.2.to_bits(), expected.2.to_bits());
        }
        let empty = percentage_envelopes(&Vec::<f64>::new(), 2, 5.0).unwrap();
        let (upper, middle, lower) = empty.unzip();
        assert!(upper.is_empty() && middle.is_empty() && lower.is_empty());
        let empty: EnvelopeSequence = zip_as((upper, middle, lower)).unwrap();
        assert!(empty.is_empty());
    }
}
