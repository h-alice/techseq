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

//! Defines named technical rows with canonical typed column order.
//!
//! Each record implements [`MultiPoint`] and inverse tuple conversions. Owned
//! sequences support ordinary sequence operations and consuming/cloned unzip.
//! Construction stores values unchanged, including NaN, infinity and unordered
//! bounds; indicator functions validate configuration separately.

use crate::{MultiPoint, VecSequence};

/// Stores Aroon recency and its up-minus-down oscillator.
///
/// Canonical tuple/column order is `(up, down, oscillator)`. Fields are stored without
/// conversion or validation, preserving IEEE values. This is a record, not a
/// numerical scalar; use typed unzip to obtain its individual columns.
///
/// # Examples
///
/// ```
/// use techseq::{AroonPoint, MultiPoint};
/// let point = AroonPoint::from_fields((1.0, 2.0, 3.0));
/// assert_eq!(point.into_fields(), (1.0, 2.0, 3.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AroonPoint {
    /// The Aroon up value, at tuple position 0.
    pub up: f64,
    /// The Aroon down value, at tuple position 1.
    pub down: f64,
    /// The up-minus-down difference, at tuple position 2.
    pub oscillator: f64,
}

impl MultiPoint for AroonPoint {
    type Fields = (f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.up, self.down, self.oscillator)
    }
    fn from_fields((up, down, oscillator): Self::Fields) -> Self {
        Self {
            up,
            down,
            oscillator,
        }
    }
}

impl From<(f64, f64, f64)> for AroonPoint {
    fn from(fields: (f64, f64, f64)) -> Self {
        Self::from_fields(fields)
    }
}

impl From<AroonPoint> for (f64, f64, f64) {
    fn from(point: AroonPoint) -> Self {
        point.into_fields()
    }
}

/// Owns ordered rows of Aroon recency and its up-minus-down oscillator.
///
/// Uses [`VecSequence`] storage and [`crate::MultiSequenceExt`] column operations.
/// Canonical columns are `(up, down, oscillator)`; sequence length counts rows.
///
/// # Examples
///
/// ```
/// use techseq::{AroonPoint, AroonSequence, MultiSequenceExt, Sequence};
/// let rows = AroonSequence::new(vec![AroonPoint::from((1.0, 2.0, 3.0))]);
/// assert_eq!(rows.len(), 1);
/// let columns = rows.unzip();
/// assert_eq!(columns.0.as_slice(), &[1.0]);
/// ```
pub type AroonSequence = VecSequence<AroonPoint>;

/// Stores CCI and its updated McGinley center.
///
/// Canonical tuple/column order is `(cci, center)`. Fields are stored without
/// conversion or validation, preserving IEEE values. This is a record, not a
/// numerical scalar; use typed unzip to obtain its individual columns.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyCciPoint, MultiPoint};
/// let point = McGinleyCciPoint::from_fields((1.0, 2.0));
/// assert_eq!(point.into_fields(), (1.0, 2.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McGinleyCciPoint {
    /// The commodity channel index, at tuple position 0.
    pub cci: f64,
    /// The updated McGinley center, at tuple position 1.
    pub center: f64,
}

impl MultiPoint for McGinleyCciPoint {
    type Fields = (f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.cci, self.center)
    }
    fn from_fields((cci, center): Self::Fields) -> Self {
        Self { cci, center }
    }
}

impl From<(f64, f64)> for McGinleyCciPoint {
    fn from(fields: (f64, f64)) -> Self {
        Self::from_fields(fields)
    }
}

impl From<McGinleyCciPoint> for (f64, f64) {
    fn from(point: McGinleyCciPoint) -> Self {
        point.into_fields()
    }
}

/// Owns ordered rows of CCI and its updated McGinley center.
///
/// Uses [`VecSequence`] storage and [`crate::MultiSequenceExt`] column operations.
/// Canonical columns are `(cci, center)`; sequence length counts rows.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyCciPoint, McGinleyCciSequence, MultiSequenceExt, Sequence};
/// let rows = McGinleyCciSequence::new(vec![McGinleyCciPoint::from((1.0, 2.0))]);
/// assert_eq!(rows.len(), 1);
/// let columns = rows.unzip();
/// assert_eq!(columns.0.as_slice(), &[1.0]);
/// ```
pub type McGinleyCciSequence = VecSequence<McGinleyCciPoint>;

/// Stores dispersion bands around a McGinley center.
///
/// Canonical tuple/column order is `(upper, middle, lower)`. Fields are stored without
/// conversion or validation, preserving IEEE values. This is a record, not a
/// numerical scalar; use typed unzip to obtain its individual columns.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyBandPoint, MultiPoint};
/// let point = McGinleyBandPoint::from_fields((1.0, 2.0, 3.0));
/// assert_eq!(point.into_fields(), (1.0, 2.0, 3.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McGinleyBandPoint {
    /// The algebraically upper band, at tuple position 0.
    pub upper: f64,
    /// The updated McGinley center, at tuple position 1.
    pub middle: f64,
    /// The algebraically lower band, at tuple position 2.
    pub lower: f64,
}

impl MultiPoint for McGinleyBandPoint {
    type Fields = (f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.upper, self.middle, self.lower)
    }
    fn from_fields((upper, middle, lower): Self::Fields) -> Self {
        Self {
            upper,
            middle,
            lower,
        }
    }
}

impl From<(f64, f64, f64)> for McGinleyBandPoint {
    fn from(fields: (f64, f64, f64)) -> Self {
        Self::from_fields(fields)
    }
}

impl From<McGinleyBandPoint> for (f64, f64, f64) {
    fn from(point: McGinleyBandPoint) -> Self {
        point.into_fields()
    }
}

/// Owns ordered rows of dispersion bands around a McGinley center.
///
/// Uses [`VecSequence`] storage and [`crate::MultiSequenceExt`] column operations.
/// Canonical columns are `(upper, middle, lower)`; sequence length counts rows.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyBandPoint, McGinleyBandSequence, MultiSequenceExt, Sequence};
/// let rows = McGinleyBandSequence::new(vec![McGinleyBandPoint::from((1.0, 2.0, 3.0))]);
/// assert_eq!(rows.len(), 1);
/// let columns = rows.unzip();
/// assert_eq!(columns.0.as_slice(), &[1.0]);
/// ```
pub type McGinleyBandSequence = VecSequence<McGinleyBandPoint>;

/// Stores percentage envelopes around a McGinley center.
///
/// Canonical tuple/column order is `(upper, middle, lower)`. Fields are stored without
/// conversion or validation, preserving IEEE values. This is a record, not a
/// numerical scalar; use typed unzip to obtain its individual columns.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyEnvelopePoint, MultiPoint};
/// let point = McGinleyEnvelopePoint::from_fields((1.0, 2.0, 3.0));
/// assert_eq!(point.into_fields(), (1.0, 2.0, 3.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McGinleyEnvelopePoint {
    /// The algebraically upper band, at tuple position 0.
    pub upper: f64,
    /// The updated McGinley center, at tuple position 1.
    pub middle: f64,
    /// The algebraically lower band, at tuple position 2.
    pub lower: f64,
}

impl MultiPoint for McGinleyEnvelopePoint {
    type Fields = (f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.upper, self.middle, self.lower)
    }
    fn from_fields((upper, middle, lower): Self::Fields) -> Self {
        Self {
            upper,
            middle,
            lower,
        }
    }
}

impl From<(f64, f64, f64)> for McGinleyEnvelopePoint {
    fn from(fields: (f64, f64, f64)) -> Self {
        Self::from_fields(fields)
    }
}

impl From<McGinleyEnvelopePoint> for (f64, f64, f64) {
    fn from(point: McGinleyEnvelopePoint) -> Self {
        point.into_fields()
    }
}

/// Owns ordered rows of percentage envelopes around a McGinley center.
///
/// Uses [`VecSequence`] storage and [`crate::MultiSequenceExt`] column operations.
/// Canonical columns are `(upper, middle, lower)`; sequence length counts rows.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyEnvelopePoint, McGinleyEnvelopeSequence, MultiSequenceExt, Sequence};
/// let rows = McGinleyEnvelopeSequence::new(vec![McGinleyEnvelopePoint::from((1.0, 2.0, 3.0))]);
/// assert_eq!(rows.len(), 1);
/// let columns = rows.unzip();
/// assert_eq!(columns.0.as_slice(), &[1.0]);
/// ```
pub type McGinleyEnvelopeSequence = VecSequence<McGinleyEnvelopePoint>;

/// Stores MACD difference and its independent McGinley centers.
///
/// Canonical tuple/column order is `(line, fast_center, slow_center)`. Fields are stored without
/// conversion or validation, preserving IEEE values. This is a record, not a
/// numerical scalar; use typed unzip to obtain its individual columns.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyMacdPoint, MultiPoint};
/// let point = McGinleyMacdPoint::from_fields((1.0, 2.0, 3.0));
/// assert_eq!(point.into_fields(), (1.0, 2.0, 3.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McGinleyMacdPoint {
    /// The fast-minus-slow center difference, at tuple position 0.
    pub line: f64,
    /// The updated fast McGinley center, at tuple position 1.
    pub fast_center: f64,
    /// The updated slow McGinley center, at tuple position 2.
    pub slow_center: f64,
}

impl MultiPoint for McGinleyMacdPoint {
    type Fields = (f64, f64, f64);
    fn into_fields(self) -> Self::Fields {
        (self.line, self.fast_center, self.slow_center)
    }
    fn from_fields((line, fast_center, slow_center): Self::Fields) -> Self {
        Self {
            line,
            fast_center,
            slow_center,
        }
    }
}

impl From<(f64, f64, f64)> for McGinleyMacdPoint {
    fn from(fields: (f64, f64, f64)) -> Self {
        Self::from_fields(fields)
    }
}

impl From<McGinleyMacdPoint> for (f64, f64, f64) {
    fn from(point: McGinleyMacdPoint) -> Self {
        point.into_fields()
    }
}

/// Owns ordered rows of MACD difference and its independent McGinley centers.
///
/// Uses [`VecSequence`] storage and [`crate::MultiSequenceExt`] column operations.
/// Canonical columns are `(line, fast_center, slow_center)`; sequence length counts rows.
///
/// # Examples
///
/// ```
/// use techseq::{McGinleyMacdPoint, McGinleyMacdSequence, MultiSequenceExt, Sequence};
/// let rows = McGinleyMacdSequence::new(vec![McGinleyMacdPoint::from((1.0, 2.0, 3.0))]);
/// assert_eq!(rows.len(), 1);
/// let columns = rows.unzip();
/// assert_eq!(columns.0.as_slice(), &[1.0]);
/// ```
pub type McGinleyMacdSequence = VecSequence<McGinleyMacdPoint>;
