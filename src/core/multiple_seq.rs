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

//! Combines typed columns and separates sequences of typed records.
//!
//! A multiple sequence is an ordinary [`Sequence`] whose elements implement
//! [`MultiPoint`]. Named points declare their canonical field tuple; tuples of
//! arity two through six already implement the contract. Fields can be arbitrary
//! heterogeneous values, without numeric, cloning, or timestamp requirements.
//!
//! [`MultiSequenceExt::unzip`] moves fields into a tuple of owned columns.
//! [`MultiSequenceExt::unzip_cloned`] instead preserves the source. [`zip`] and
//! [`zip_as`] check equal lengths rather than truncating like iterator zip.
//! Rearranging interleaved rows into contiguous columns allocates new storage.
//!
//! # Examples
//!
//! ```
//! use techseq::{zip, MultiSequenceExt, Sequence, VecSequence};
//!
//! let rows = VecSequence::new(vec![(1, String::from("one")), (2, String::from("two"))]);
//! let (numbers, labels) = rows.unzip();
//! assert_eq!(numbers.as_slice(), &[1, 2]);
//! let rows = zip((numbers, labels))?;
//! assert_eq!(rows.get(1).unwrap().1, "two");
//! # Ok::<(), techseq::MultiSequenceError>(())
//! ```

use super::sequence::{Sequence, VecSequence};
use std::{error::Error, fmt};

/// Describes a rejected combination of unequal columns.
///
/// Column zero defines the expected length. Indices are zero-based, and the first
/// mismatch is reported.
///
/// # Examples
///
/// ```
/// use techseq::{zip, MultiSequenceError};
///
/// assert_eq!(zip(([1, 2], [3])), Err(MultiSequenceError::LengthMismatch {
///     column: 1, expected: 2, actual: 1,
/// }));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiSequenceError {
    /// A column's advertised or yielded length differs from the expected length.
    LengthMismatch {
        /// The zero-based index of the mismatching column.
        column: usize,
        /// The length advertised by column zero.
        expected: usize,
        /// The length advertised or yielded by the mismatching column.
        actual: usize,
    },
}

impl fmt::Display for MultiSequenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch {
                column,
                expected,
                actual,
            } => write!(
                formatter,
                "column {column} has length {actual}; expected {expected}"
            ),
        }
    }
}

impl Error for MultiSequenceError {}

/// Defines the canonical ordered fields of a multiple-sequence point.
///
/// A domain module implements this trait for its named point, with mutually
/// inverse field conversions.
///
/// Built-in tuples of arity two through six (OHCLVol+Date) map to themselves.
///
/// # Examples
///
/// ```
/// use techseq::{MultiPoint, MultiSequenceExt, Sequence, VecSequence};
///
/// struct Point { x: i32, label: String }
/// impl MultiPoint for Point {
///     type Fields = (i32, String);
///     fn into_fields(self) -> Self::Fields { (self.x, self.label) }
///     fn from_fields((x, label): Self::Fields) -> Self { Self { x, label } }
/// }
/// let rows = VecSequence::new(vec![Point { x: 1, label: "one".into() }]);
/// let (x, labels) = rows.unzip();
/// assert_eq!(x.as_slice(), &[1]);
/// assert_eq!(labels.as_slice(), &["one"]);
/// ```
pub trait MultiPoint: Sized {
    /// The canonical field tuple, in the same order in both conversions.
    type Fields: FieldTuple;

    /// Moves the point's fields into their canonical tuple.
    ///
    /// Transfers ownership without cloning; the order defines column positions
    /// for zip/unzip and must match [`Self::from_fields`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::MultiPoint;
    /// let fields = (7, String::from("seven")).into_fields();
    /// assert_eq!(fields, (7, String::from("seven")));
    /// ```
    fn into_fields(self) -> Self::Fields;

    /// Constructs a point by moving its canonical fields into place.
    ///
    /// Reverses [`Self::into_fields`] without reordering or numerical conversion.
    /// Implementations must preserve each supplied field, including nonfinite data.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{MultiPoint, TimedValue, UtcTimestamp};
    /// let timestamp = UtcTimestamp::from_timestamp_secs(10).unwrap();
    /// let point = TimedValue::from_fields((timestamp, true));
    /// assert_eq!((point.timestamp, point.value), (timestamp, true));
    /// ```
    fn from_fields(fields: Self::Fields) -> Self;
}

/// Maps a typed field tuple to the corresponding tuple of owned columns.
///
/// Current built-in implementations cover arities two through six (OCHLVol+Date).
/// Each field `T` maps to `VecSequence<T>`, preserving heterogeneous types and fixed arity.
///
/// Numeric columns already support the ordinary numerical extensions; they need no new
/// wrapper.
///
/// Domain points normally select one of these tuples as their fields.
///
/// # Examples
///
/// ```
/// use techseq::{FieldTuple, Sequence};
/// let (numbers, flags) = <(i32, bool)>::unzip_fields([(1, true), (2, false)]);
/// assert_eq!(numbers.as_slice(), &[1, 2]);
/// assert_eq!(flags.as_slice(), &[true, false]);
/// ```
pub trait FieldTuple: Sized {
    /// The tuple of `VecSequence` columns, in canonical field order.
    type Columns;

    /// Separates owned field tuples into their corresponding columns.
    ///
    /// Moves each field once in input order without cloning or casting.
    ///
    /// # Notes
    /// - Empty input produces the same fixed number of empty columns.
    /// - Output allocates contiguous storage for each field instead of
    ///   borrowing strided row data.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{FieldTuple, Sequence};
    /// let (x, y) = <(i32, String)>::unzip_fields([(1, "one".into())]);
    /// assert_eq!(x.as_slice(), &[1]);
    /// assert_eq!(y.as_slice(), &["one"]);
    /// ```
    fn unzip_fields<I: IntoIterator<Item = Self>>(rows: I) -> Self::Columns;
}

/// Supplies owned tuple columns for checked row construction.
///
/// Built-in implementations accept tuples of two through six sequences, including
/// different collection implementations and field types.
///
/// Each sequence's owned iterator must yield its `Sequence::Element` type.
///
/// Borrowed slices instead of using explicit cloning or collection before
/// entering this owning operation.
///
/// # Examples
///
/// ```
/// use techseq::{ColumnTuple, Sequence};
/// let rows = ([1, 2], vec![true, false]).into_rows()?;
/// assert_eq!(rows.as_slice(), &[(1, true), (2, false)]);
/// # Ok::<(), techseq::MultiSequenceError>(())
/// ```
pub trait ColumnTuple: Sized {
    /// The ordered tuple of element types contributed by the columns.
    type Fields: FieldTuple;

    /// Moves equal-length columns into a sequence of field tuples.
    ///
    /// Column zero (the first column) defines the row count. Checks all advertised
    /// lengths before constructing rows and checks owned iterator counts as well.
    ///
    /// # Notes
    /// - Values retain order and type without cloning.
    /// - Empty columns produce an empty sequence.
    ///
    /// # Errors
    ///
    /// Returns [`MultiSequenceError::LengthMismatch`] if any advertised length
    /// differs from column zero, or any iterator yields a different count.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{ColumnTuple, Sequence};
    /// assert_eq!(([1, 2], [3, 4]).into_rows()?.as_slice(), &[(1, 3), (2, 4)]);
    /// # Ok::<(), techseq::MultiSequenceError>(())
    /// ```
    fn into_rows(self) -> Result<VecSequence<Self::Fields>, MultiSequenceError>;
}

/// Supplies column separation for sequences of typed points.
///
/// Applies to containers, vectors, arrays, etc whose elements implement [`MultiPoint`].
///
/// # Notes
/// - Consuming unzip needs owned elements
/// - Cloned unzip also works on borrowed windows.
/// - Field types, infers field names, or interprets timestamps are preserved.
///
/// # Examples
///
/// ```
/// use techseq::{MultiSequenceExt, Sequence, VecSequence};
/// let rows = VecSequence::new(vec![(1, true), (2, false)]);
/// let (x, flags) = rows.unzip_cloned();
/// assert_eq!(x.as_slice(), &[1, 2]);
/// assert_eq!(flags.as_slice(), &[true, false]);
/// assert_eq!(rows.len(), 2);
/// ```
pub trait MultiSequenceExt: Sequence
where
    Self::Element: MultiPoint,
{
    /// Consumes rows and moves their fields into typed columns.
    ///
    /// Returns a fixed tuple of `VecSequence` columns in canonical field order.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{MultiSequenceExt, Sequence, VecSequence};
    /// let rows = VecSequence::new(vec![(1, "one".to_string())]);
    /// let (numbers, labels) = rows.unzip();
    /// assert_eq!(numbers.as_slice(), &[1]);
    /// assert_eq!(labels.as_slice(), &["one"]);
    /// ```
    ///
    /// A consumed collection is no longer available:
    ///
    /// ```compile_fail
    /// use techseq::{MultiSequenceExt, Sequence, VecSequence};
    /// let rows = VecSequence::new(vec![(1, 2)]);
    /// let _ = rows.unzip();
    /// assert_eq!(rows.len(), 1);
    /// ```
    fn unzip(self) -> <<Self::Element as MultiPoint>::Fields as FieldTuple>::Columns
    where
        Self: Sized + IntoIterator<Item = <Self as Sequence>::Element>,
    {
        <<Self::Element as MultiPoint>::Fields as FieldTuple>::unzip_fields(
            self.into_iter().map(MultiPoint::into_fields),
        )
    }

    /// Borrows rows and clones them into typed columns.
    ///
    /// Preserves the source for reuse while returning independent owned columns
    /// in canonical order.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{MultiSequenceExt, Sequence};
    /// let rows = [(1, true), (2, false)];
    /// let (numbers, flags) = rows.as_slice().unzip_cloned();
    /// assert_eq!(numbers.as_slice(), &[1, 2]);
    /// assert_eq!(flags.as_slice(), &[true, false]);
    /// assert_eq!(rows.len(), 2);
    /// ```
    ///
    /// Non-cloneable points require the consuming operation instead:
    ///
    /// ```compile_fail
    /// use techseq::{MultiSequenceExt, VecSequence};
    /// struct NonClone;
    /// let rows = VecSequence::new(vec![(NonClone, 1)]);
    /// let _ = rows.unzip_cloned();
    /// ```
    fn unzip_cloned(&self) -> <<Self::Element as MultiPoint>::Fields as FieldTuple>::Columns
    where
        Self::Element: Clone,
    {
        <<Self::Element as MultiPoint>::Fields as FieldTuple>::unzip_fields(
            self.iter().cloned().map(MultiPoint::into_fields),
        )
    }
}

impl<S> MultiSequenceExt for S
where
    S: Sequence + ?Sized,
    S::Element: MultiPoint,
{
}

/// Combines equal-length typed columns into tuple rows.
///
/// # Notes
/// - Inputs are consumed even on failure.
/// - The operation allocates owned output and may use temporary
///   column storage.
///
/// # See also
/// For named point construction, use [`zip_as`].
///
/// # Errors
///
/// Returns [`MultiSequenceError::LengthMismatch`] on unequal advertised lengths or
/// an iterator count inconsistent with the first column's advertised length.
///
/// # Examples
///
/// ```
/// use techseq::{zip, NumericSequence, Sequence};
/// let rows = zip((NumericSequence::new(vec![1.0, 2.0]), [true, false]))?;
/// assert_eq!(rows.as_slice(), &[(1.0, true), (2.0, false)]);
/// # Ok::<(), techseq::MultiSequenceError>(())
/// ```
///
/// Tuple arity is checked at compile time:
///
/// ```compile_fail
/// use techseq::zip;
/// let _ = zip(([1],)); // A multiple sequence needs a supported field tuple.
/// ```
pub fn zip<C: ColumnTuple>(columns: C) -> Result<VecSequence<C::Fields>, MultiSequenceError> {
    columns.into_rows()
}

/// Combines equal-length typed columns into named point rows.
///
/// # Notes
/// - Inputs are consumed even on failure.
/// - The operation allocates owned output and may use temporary
///   column storage.
///
/// # Errors
///
/// Returns [`MultiSequenceError::LengthMismatch`] under the same rules as [`zip`],
/// before invoking the point's field constructor.
///
/// # Examples
///
/// ```
/// use techseq::{zip_as, MultiSequenceExt, Sequence, TimedValue, UtcTimestamp};
/// let times = [1, 2].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
/// let rows = zip_as::<TimedValue<bool>, _>((times, [true, false]))?;
/// let (timestamps, values) = rows.unzip();
/// assert_eq!(timestamps.as_slice(), &times);
/// assert_eq!(values.as_slice(), &[true, false]);
/// # Ok::<(), techseq::MultiSequenceError>(())
/// ```
///
/// Field types must match the named point exactly:
///
/// ```compile_fail
/// use techseq::{zip_as, TimedValue, UtcTimestamp};
/// let timestamp = UtcTimestamp::from_timestamp_secs(1).unwrap();
/// let _ = zip_as::<TimedValue<bool>, _>(([timestamp], ["not a bool"]));
/// ```
pub fn zip_as<P, C>(columns: C) -> Result<VecSequence<P>, MultiSequenceError>
where
    P: MultiPoint,
    C: ColumnTuple<Fields = P::Fields>,
{
    Ok(columns
        .into_rows()?
        .into_iter()
        .map(P::from_fields)
        .collect())
}

macro_rules! tuple_support {
    ($($field:ident : $sequence:ident : $column:ident : $index:tt),+ $(,)?) => {
        impl<$($field),+> MultiPoint for ($($field,)+) {
            type Fields = Self;

            fn into_fields(self) -> Self::Fields { self }
            fn from_fields(fields: Self::Fields) -> Self { fields }
        }

        impl<$($field),+> FieldTuple for ($($field,)+) {
            type Columns = ($(VecSequence<$field>,)+);

            fn unzip_fields<I: IntoIterator<Item = Self>>(rows: I) -> Self::Columns {
                let mut columns = ($(Vec::<$field>::new(),)+);
                for fields in rows {
                    $(columns.$index.push(fields.$index);)+
                }
                ($(VecSequence::new(columns.$index),)+)
            }
        }

        impl<$($sequence),+> ColumnTuple for ($($sequence,)+)
        where
            $($sequence: Sequence + IntoIterator<Item = <$sequence as Sequence>::Element>,)+
        {
            type Fields = ($(<$sequence as Sequence>::Element,)+);

            fn into_rows(self) -> Result<VecSequence<Self::Fields>, MultiSequenceError> {
                // Take the length of column 0 as size to follow.
                let expected = self.0.len();
                $(
                    let actual = self.$index.len();
                    if actual != expected {
                        return Err(MultiSequenceError::LengthMismatch {
                            column: $index, expected, actual,
                        });
                    }
                )+
                // Validate actual iterator counts too, rather than trusting custom
                // adapters and then silently truncating or panicking on next().
                $(
                    let $column: Vec<_> = self.$index.into_iter().collect();
                    let actual = $column.len();
                    if actual != expected {
                        return Err(MultiSequenceError::LengthMismatch {
                            column: $index, expected, actual,
                        });
                    }
                    let mut $column = $column.into_iter();
                )+
                let mut rows = Vec::with_capacity(expected);
                for _ in 0..expected {
                    // Each iterator comes from a vector with this exact length.
                    rows.push(($($column.next().expect("validated column length"),)+));
                }
                Ok(VecSequence::new(rows))
            }
        }
    };
}

tuple_support!(A: S0: a: 0, B: S1: b: 1);
tuple_support!(A: S0: a: 0, B: S1: b: 1, C: S2: c: 2);
tuple_support!(A: S0: a: 0, B: S1: b: 1, C: S2: c: 2, D: S3: d: 3);
tuple_support!(A: S0: a: 0, B: S1: b: 1, C: S2: c: 2, D: S3: d: 3, E: S4: e: 4);
tuple_support!(A: S0: a: 0, B: S1: b: 1, C: S2: c: 2, D: S3: d: 3, E: S4: e: 4, F: S5: f: 5);

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};

    /// Checks every built-in tuple arity through an ordered row/column roundtrip.
    #[test]
    fn tuple_arities_two_through_six_roundtrip() {
        macro_rules! roundtrip {
            ($rows:expr) => {{
                let expected = $rows;
                let columns = VecSequence::new(expected.clone()).unzip();
                assert_eq!(zip(columns).unwrap().into_vec(), expected);
            }};
        }
        roundtrip!(vec![(1, 'a'), (2, 'b')]);
        roundtrip!(vec![(1, true, "a"), (2, false, "b")]);
        roundtrip!(vec![(1, true, "a", 1.5), (2, false, "b", 2.5)]);
        roundtrip!(vec![
            (1, true, "a", 1.5, Some(3)),
            (2, false, "b", 2.5, None)
        ]);
        roundtrip!(vec![
            (1, true, "a", 1.5, Some(3), vec![8]),
            (2, false, "b", 2.5, None, vec![9])
        ]);
    }

    /// Establishes that owning operations impose neither numeric nor Clone bounds.
    #[test]
    fn consuming_operations_move_nonclone_fields() {
        #[derive(Debug, PartialEq)]
        struct NonClone(String);
        let rows = VecSequence::new(vec![
            (NonClone("one".into()), VecSequence::new(vec![1, 2])),
            (NonClone("two".into()), VecSequence::new(vec![3])),
        ]);
        let (labels, nested) = rows.unzip();
        assert_eq!(labels.first().unwrap().0, "one");
        assert_eq!(nested.first().unwrap().as_slice(), &[1, 2]);
        let rows = zip((labels, nested)).unwrap();
        assert_eq!(rows.last().unwrap().0.0, "two");
        assert_eq!(rows.last().unwrap().1.as_slice(), &[3]);
    }

    /// Counts clone calls and verifies independent storage and retained source data.
    #[test]
    fn cloned_unzip_copies_each_field_once() {
        struct Tracked {
            value: String,
            clones: Rc<Cell<usize>>,
        }
        impl Clone for Tracked {
            fn clone(&self) -> Self {
                self.clones.set(self.clones.get() + 1);
                Self {
                    value: self.value.clone(),
                    clones: Rc::clone(&self.clones),
                }
            }
        }
        let count = Rc::new(Cell::new(0));
        let rows = VecSequence::new(vec![
            (
                Tracked {
                    value: "one".into(),
                    clones: Rc::clone(&count),
                },
                true,
            ),
            (
                Tracked {
                    value: "two".into(),
                    clones: Rc::clone(&count),
                },
                false,
            ),
        ]);
        let (labels, flags) = rows.unzip_cloned();
        assert_eq!(count.get(), 2);
        let mut labels = labels.into_vec();
        labels[0].value.push('!');
        assert_eq!(rows.first().unwrap().0.value, "one");
        assert_eq!(flags.as_slice(), &[true, false]);
        assert_eq!(rows.len(), 2);
    }

    /// Checks owned adapters, borrowed slices, and nested sliding-window composition.
    #[test]
    fn adapters_and_windows_support_column_separation() {
        assert_eq!([(1, true), (2, false)].unzip().0.as_slice(), &[1, 2]);
        assert_eq!(
            vec![(1, true), (2, false)].unzip().1.as_slice(),
            &[true, false]
        );
        let rows = [(1, true), (2, false), (3, true)];
        assert_eq!(rows.unzip().0.as_slice(), &[1, 2, 3]);
        // Owning calls accept Copy arrays without invalidating the original value.
        assert_eq!(rows.len(), 3);
        let borrowed = rows.as_slice();
        assert_eq!(borrowed.unzip_cloned().0.as_slice(), &[1, 2, 3]);
        let windows = rows
            .window(2)
            .unwrap()
            .apply(|window| window.unzip_cloned());
        assert_eq!(windows.first().unwrap().0.as_slice(), &[1, 2]);
        assert_eq!(windows.last().unwrap().1.as_slice(), &[false, true]);
        let mixed = zip(([1, 2], VecSequence::new(vec![true, false]))).unwrap();
        assert_eq!(mixed.as_slice(), &[(1, true), (2, false)]);
    }

    /// Checks that field count and types remain known even for empty input.
    #[test]
    fn empty_inputs_keep_their_column_shape() {
        let (labels, flags) = VecSequence::<(String, bool)>::new(vec![]).unzip();
        assert!(labels.is_empty());
        assert!(flags.is_empty());
        assert!(zip((labels, flags)).unwrap().is_empty());
        let empty = Vec::<(i32, bool, f64, String, u8, usize)>::new();
        let columns = empty.unzip();
        assert!(columns.0.is_empty());
        assert!(columns.5.is_empty());
        assert!(zip(columns).unwrap().is_empty());
    }

    /// Checks every mismatch position and prevents iterator zip's truncation behavior.
    #[test]
    fn mismatches_report_the_first_unequal_column() {
        for column in 1..6 {
            let mut columns: [Vec<i32>; 6] = std::array::from_fn(|_| vec![1, 2]);
            columns[column].pop();
            let [a, b, c, d, e, f] = columns;
            assert_eq!(
                zip((a, b, c, d, e, f)),
                Err(MultiSequenceError::LengthMismatch {
                    column,
                    expected: 2,
                    actual: 1,
                })
            );
        }
        assert_eq!(
            zip((Vec::<i32>::new(), vec![1])),
            Err(MultiSequenceError::LengthMismatch {
                column: 1,
                expected: 0,
                actual: 1,
            })
        );
        assert_eq!(
            zip(([1, 2], [3], [4, 5, 6])),
            Err(MultiSequenceError::LengthMismatch {
                column: 1,
                expected: 2,
                actual: 1,
            })
        );
    }

    /// Verifies generic adapters cannot silently lose extra or missing iterator elements.
    #[test]
    fn custom_iterator_counts_are_checked() {
        struct Inconsistent {
            advertised: Vec<i32>,
            yielded: Vec<i32>,
        }
        impl IntoIterator for Inconsistent {
            type Item = i32;
            type IntoIter = std::vec::IntoIter<i32>;
            fn into_iter(self) -> Self::IntoIter {
                self.yielded.into_iter()
            }
        }
        impl Sequence for Inconsistent {
            type Element = i32;
            fn as_slice(&self) -> &[i32] {
                &self.advertised
            }
        }
        for yielded in [vec![1], vec![1, 2, 3]] {
            let actual = yielded.len();
            let source = Inconsistent {
                advertised: vec![1, 2],
                yielded,
            };
            assert_eq!(
                zip((source, [3, 4])),
                Err(MultiSequenceError::LengthMismatch {
                    column: 0,
                    expected: 2,
                    actual,
                })
            );
        }
        let source = Inconsistent {
            advertised: vec![1, 2],
            yielded: vec![3],
        };
        assert_eq!(
            zip(([1, 2], source)),
            Err(MultiSequenceError::LengthMismatch {
                column: 1,
                expected: 2,
                actual: 1,
            })
        );
    }

    /// Ensures a rejected owning zip drops all inputs without leaking fields.
    #[test]
    fn mismatched_owned_inputs_are_consumed() {
        struct Dropped(Rc<Cell<usize>>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let count = Rc::new(Cell::new(0));
        let left = vec![Dropped(Rc::clone(&count)), Dropped(Rc::clone(&count))];
        let right = vec![Dropped(Rc::clone(&count))];
        let result = zip((left, right));
        assert!(result.is_err());
        assert_eq!(count.get(), 3);
    }

    /// Checks useful diagnostic text and standard error interoperability.
    #[test]
    fn mismatch_errors_implement_display_and_error() {
        let error = MultiSequenceError::LengthMismatch {
            column: 2,
            expected: 3,
            actual: 1,
        };
        assert_eq!(error.to_string(), "column 2 has length 1; expected 3");
        let error: &dyn Error = &error;
        assert!(error.source().is_none());
    }

    /// Ensures named point construction does not run for rejected column shapes.
    #[test]
    fn named_constructors_run_only_after_length_validation() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CONSTRUCTIONS: AtomicUsize = AtomicUsize::new(0);
        struct Counted(u8, u8);
        impl MultiPoint for Counted {
            type Fields = (u8, u8);
            fn into_fields(self) -> Self::Fields {
                (self.0, self.1)
            }
            fn from_fields((x, y): Self::Fields) -> Self {
                CONSTRUCTIONS.fetch_add(1, Ordering::Relaxed);
                Self(x, y)
            }
        }
        let result = zip_as::<Counted, _>(([1, 2], [3]));
        assert!(matches!(
            result,
            Err(MultiSequenceError::LengthMismatch {
                column: 1,
                expected: 2,
                actual: 1,
            })
        ));
        assert_eq!(CONSTRUCTIONS.load(Ordering::Relaxed), 0);
        let points = zip_as::<Counted, _>(([1, 2], [3, 4])).unwrap();
        assert_eq!(points.len(), 2);
        assert_eq!(CONSTRUCTIONS.load(Ordering::Relaxed), 2);
    }
}
