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

//! Defines **Anchor**: Locates borrowed observations within Sequence views.
//!
//! [`AnchorSequenceExt::anchored`] creates an [`AnchoredSequence<T>`] without
//! copying data. Each view has its own identity, even when two views borrow the
//! same slice.
//!
//! An [`Anchor<T>`] identifies one observed value in that view, universal boundary
//! selectors also allow selecting empty or entire sequences.
//!
//! Positions are local to the view, without timestamp or parent-view translation.
//! Anchors and numerical arg-extrema locate selected observations. They do not
//! detect peaks/valleys, deduplicate rolling extremes, suppress nearby candidates
//! or record when an event becomes confirmed; those require separate algorithms.
//!
//! # Examples
//!
//! ```
//! use techseq::{AnchorSequenceExt, END_OF_SEQUENCE};
//!
//! let values = [10, 20, 30];
//! let source = values.anchored();
//! let start = source.anchor_at(1).unwrap();
//! assert_eq!(source.subseq(start, END_OF_SEQUENCE)?, &[20, 30]);
//! # Ok::<(), techseq::AnchorError>(())
//! ```

use super::sequence::Sequence;
use std::{error::Error, fmt, ptr};

/// Describes a rejected anchor-based selection.
///
/// Endpoints must belong to the receiving anchored view and occur in source
/// order.
///
/// The source sequence tracking uses explicitly stored tracker,
/// equal values or shared backing data do not establish membership.
///
/// # Examples
///
/// ```
/// use techseq::{AnchorError, AnchorSequenceExt, END_OF_SEQUENCE};
/// let values = [1, 2];
/// let source = values.anchored();
/// let other = values.anchored();
/// assert_eq!(source.subseq(other.anchor_at(0).unwrap(), END_OF_SEQUENCE),
///            Err(AnchorError::SourceMismatch));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnchorError {
    /// A concrete endpoint belongs to a different anchored view.
    SourceMismatch,
    /// The resolved start position exceeds the resolved end position.
    ReversedBounds,
}

impl fmt::Display for AnchorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::SourceMismatch => "anchor belongs to a different sequence view",
            Self::ReversedBounds => "subsequence start occurs after its end",
        })
    }
}

impl Error for AnchorError {}

// A non-zero-sized marker has distinct storage in each simultaneously live
// view, including views of empty slices or zero-sized elements. Borrowing it
// prevents moving/dropping its owner while an anchor remains in use.
#[derive(Debug)]
struct SourceIdentity {
    _marker: u8,
}

/// Identifies a borrowed observation in one anchored sequence view.
///
/// The private position, value reference, and source identity always agree.
/// Copying an anchor copies only the handle, without cloning its observation.
/// Anchors cannot outlive their view or the view's underlying data.
///
/// # Examples
///
/// ```
/// use techseq::AnchorSequenceExt;
/// let values = [String::from("first"), String::from("second")];
/// let source = values.anchored();
/// let anchor = source.anchor_at(1).unwrap();
/// let copy = anchor;
/// assert_eq!(anchor.position(), copy.position());
/// assert_eq!(copy.value(), "second");
/// ```
///
/// The view must outlive its anchors:
///
/// ```compile_fail
/// use techseq::AnchorSequenceExt;
/// let values = [1, 2];
/// let anchor;
/// {
///     let source = values.anchored();
///     anchor = source.anchor_at(0).unwrap();
/// }
/// println!("{}", anchor.position());
/// ```
#[derive(Debug)]
pub struct Anchor<'a, T> {
    position: usize,
    value: &'a T,
    source: &'a SourceIdentity,
}

// Deriving these traits would unnecessarily constrain the observation type.
impl<T> Copy for Anchor<'_, T> {}

impl<T> Clone for Anchor<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> Anchor<'a, T> {
    /// Returns the observation's zero-based position within its anchored view.
    ///
    /// Positions refer to this view, rather than an inferred parent or timestamp.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::AnchorSequenceExt;
    /// let values = [4, 5];
    /// let source = values.anchored();
    /// assert_eq!(source.anchor_at(1).unwrap().position(), 1);
    /// ```
    pub fn position(&self) -> usize {
        self.position
    }

    /// Borrows the underlaying value identified by this anchor.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::AnchorSequenceExt;
    /// let values = [String::from("value")];
    /// let source = values.anchored();
    /// assert_eq!(source.anchor_at(0).unwrap().value(), "value");
    /// ```
    pub fn value(&self) -> &'a T {
        self.value
    }

    /// Tests whether this anchor belongs to the supplied anchored view.
    ///
    /// # Notes
    /// - Membership uses view identity, so separately anchoring the same data does
    ///   not make the resulting anchors interchangeable.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::AnchorSequenceExt;
    /// let values = [1, 2];
    /// let source = values.anchored();
    /// let other = values.anchored();
    /// let anchor = source.anchor_at(0).unwrap();
    /// assert!(anchor.belongs_to(&source));
    /// assert!(!anchor.belongs_to(&other));
    /// ```
    pub fn belongs_to(&self, source: &AnchoredSequence<'_, T>) -> bool {
        ptr::eq(self.source, &source.identity)
    }
}

/// Selects a universal sequence boundary without borrowing an observation.
///
/// Boundaries resolve against the receiving view and never cause source
/// mismatch errors. Both variants remain usable with empty sequences.
///
/// # Examples
///
/// ```
/// use techseq::{AnchorSequenceExt, SequenceBoundary};
/// let values = [1, 2];
/// let source = values.anchored();
/// assert_eq!(source.subseq(SequenceBoundary::Start, SequenceBoundary::End)?, &[1, 2]);
/// # Ok::<(), techseq::AnchorError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceBoundary {
    /// Selects the first observation, or an empty boundary on empty input.
    Start,
    /// Selects the last observation, or an empty boundary on empty input.
    End,
}

/// Selects the first observation independently of source identity.
///
/// Use this universal selector as either endpoint of a closed subsequence.
///
/// # Examples
///
/// ```
/// use techseq::{AnchorSequenceExt, START_OF_SEQUENCE};
/// let values = [1, 2];
/// let source = values.anchored();
/// assert_eq!(source.subseq(START_OF_SEQUENCE, START_OF_SEQUENCE)?, &[1]);
/// # Ok::<(), techseq::AnchorError>(())
/// ```
pub const START_OF_SEQUENCE: SequenceBoundary = SequenceBoundary::Start;

/// Selects the last observation independently of source identity.
///
/// Unlike an exclusive end boundary, this selector includes the last value.
///
/// # Examples
///
/// ```
/// use techseq::{AnchorSequenceExt, END_OF_SEQUENCE};
/// let values = [1, 2];
/// let source = values.anchored();
/// assert_eq!(source.subseq(END_OF_SEQUENCE, END_OF_SEQUENCE)?, &[2]);
/// # Ok::<(), techseq::AnchorError>(())
/// ```
pub const END_OF_SEQUENCE: SequenceBoundary = SequenceBoundary::End;

/// Accepts either a concrete anchor or a universal boundary as an endpoint.
///
/// Conversions let callers pass anchors and boundary constants (e.g. END_OF_SEQUENCE)
/// directly to [`AnchoredSequence::subseq`], including mixed endpoint types.
///
/// # Examples
///
/// ```
/// use techseq::{AnchorBound, AnchorSequenceExt, END_OF_SEQUENCE};
/// let values = [1, 2];
/// let source = values.anchored();
/// let start: AnchorBound<'_, i32> = source.anchor_at(0).unwrap().into();
/// assert_eq!(source.subseq(start, END_OF_SEQUENCE)?, &[1, 2]);
/// # Ok::<(), techseq::AnchorError>(())
/// ```
#[derive(Debug)]
pub enum AnchorBound<'a, T> {
    /// A selector interpreted relative to the receiving view.
    Boundary(SequenceBoundary),
    /// An observed position that must belong to the receiving view.
    Anchor(Anchor<'a, T>),
}

impl<T> Copy for AnchorBound<'_, T> {}

impl<T> Clone for AnchorBound<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T> From<Anchor<'a, T>> for AnchorBound<'a, T> {
    fn from(anchor: Anchor<'a, T>) -> Self {
        Self::Anchor(anchor)
    }
}

impl<T> From<SequenceBoundary> for AnchorBound<'_, T> {
    fn from(boundary: SequenceBoundary) -> Self {
        Self::Boundary(boundary)
    }
}

/// Borrows sequence data and supplies a distinct identity for its anchors.
///
/// # Notes
/// - The created view supports ordinary [`Sequence`] operations, you
///   can chain operations.
/// - View creation does not do allocation or copy observations.
/// - New views and transformed outputs do not inherit its identity.
///
/// # Examples
///
/// ```
/// use techseq::{AnchorSequenceExt, NumericSequenceExt, Sequence};
/// let values = [3, 1, 2];
/// let source = values.anchored();
/// assert_eq!(source.mean(), Some(2.0));
/// assert_eq!(source.apply(|x| x * 2).as_slice(), &[6, 2, 4]);
/// assert!(source.anchor_at(3).is_none());
/// ```
///
/// Anchors also prevent moving their view while they are in use:
///
/// ```compile_fail
/// use techseq::AnchorSequenceExt;
/// let values = [1, 2];
/// let source = values.anchored();
/// let anchor = source.anchor_at(0).unwrap();
/// let moved = source;
/// assert!(anchor.belongs_to(&moved));
/// ```
///
/// The underlying data must outlive the view:
///
/// ```compile_fail
/// use techseq::{AnchorSequenceExt, Sequence};
/// let source;
/// {
///     let values = vec![1, 2];
///     source = values.anchored();
/// }
/// println!("{}", source.len());
/// ```
///
/// Mutating borrowed storage is rejected while anchors remain in use:
///
/// ```compile_fail
/// use techseq::AnchorSequenceExt;
/// let mut values = vec![1, 2];
/// let source = values.anchored();
/// let anchor = source.anchor_at(0).unwrap();
/// values.push(3);
/// println!("{}", anchor.value());
/// ```
#[derive(Debug)]
pub struct AnchoredSequence<'data, T> {
    values: &'data [T],
    identity: SourceIdentity,
}

impl<T> AnchoredSequence<'_, T> {
    /// Creates an anchor for an existing observation in this view.
    ///
    /// Out-of-range indices return `None`, including every index on empty input.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::AnchorSequenceExt;
    /// let values = [10, 20];
    /// let source = values.anchored();
    /// let anchor = source.anchor_at(1).unwrap();
    /// assert_eq!((anchor.position(), *anchor.value()), (1, 20));
    /// assert!(source.anchor_at(2).is_none());
    /// ```
    pub fn anchor_at(&self, index: usize) -> Option<Anchor<'_, T>> {
        self.values.get(index).map(|value| Anchor {
            position: index,
            value,
            source: &self.identity,
        })
    }

    /// Returns a borrowed subsequence **closed on both sides**.
    ///
    ///
    /// # Errors
    ///
    /// - [`AnchorError::SourceMismatch`] if either concrete endpoint belongs
    ///   to another view, even one borrowing the same data. Membership is checked
    ///   before ordering.
    /// - [`AnchorError::ReversedBounds`] if the resolved start exceeds the end.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{AnchorError, AnchorSequenceExt, START_OF_SEQUENCE, END_OF_SEQUENCE};
    /// let values = [10, 20, 30, 40];
    /// let source = values.anchored();
    /// let a = source.anchor_at(1).unwrap();
    /// let b = source.anchor_at(2).unwrap();
    /// assert_eq!(source.subseq(a, b)?, &[20, 30]);
    /// assert_eq!(source.subseq(a, a)?, &[20]);
    /// assert_eq!(source.subseq(START_OF_SEQUENCE, END_OF_SEQUENCE)?, &values);
    /// assert_eq!(source.subseq(b, a), Err(AnchorError::ReversedBounds));
    /// # Ok::<(), AnchorError>(())
    /// ```
    pub fn subseq<'anchor, A, B>(&self, start: A, end: B) -> Result<&[T], AnchorError>
    where
        T: 'anchor,
        A: Into<AnchorBound<'anchor, T>>,
        B: Into<AnchorBound<'anchor, T>>,
    {
        let start = self.resolve_bound(start.into())?;
        let end = self.resolve_bound(end.into())?;
        match (start, end) {
            (Some(start), Some(end)) => {
                if start > end {
                    return Err(AnchorError::ReversedBounds);
                }
                // Only this view can manufacture matching anchors, and boundary
                // positions are resolved against its current immutable slice.
                Ok(&self.values[start..=end])
            }
            _ => Ok(&self.values[..0]),
        }
    }

    fn resolve_bound(&self, bound: AnchorBound<'_, T>) -> Result<Option<usize>, AnchorError> {
        match bound {
            AnchorBound::Anchor(anchor) => {
                if !anchor.belongs_to(self) {
                    return Err(AnchorError::SourceMismatch);
                }
                Ok(Some(anchor.position))
            }
            AnchorBound::Boundary(SequenceBoundary::Start) => {
                Ok((!self.values.is_empty()).then_some(0))
            }
            AnchorBound::Boundary(SequenceBoundary::End) => Ok(self.values.len().checked_sub(1)),
        }
    }
}

impl<T> Sequence for AnchoredSequence<'_, T> {
    type Element = T;

    fn as_slice(&self) -> &[T] {
        self.values
    }
}

impl<'data, T> IntoIterator for AnchoredSequence<'data, T> {
    type Item = &'data T;
    type IntoIter = std::slice::Iter<'data, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<'view, 'data, T> IntoIterator for &'view AnchoredSequence<'data, T> {
    type Item = &'view T;
    type IntoIter = std::slice::Iter<'view, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

/// Adds ability of anchoring to a sequence.
///
/// The blanket implementation accepts all existing [`Sequence`] implementors,
/// including borrowed windows and sequences of nonnumeric or nested values.
///
/// # Examples
///
/// ```
/// use techseq::{AnchorSequenceExt, VecSequence};
/// let values = VecSequence::new(vec![1, 2]);
/// let source = values.anchored();
/// assert_eq!(source.anchor_at(0).unwrap().value(), &1);
/// ```
pub trait AnchorSequenceExt: Sequence {
    /// Borrows the sequence into a new, independently identified anchored view.
    ///
    /// Reuse the returned view when exchanging anchors. Calling this method again
    /// creates a different identity, including when the data is unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::AnchorSequenceExt;
    /// let values = [1, 2];
    /// let source = values.anchored();
    /// let other = values.anchored();
    /// assert!(!source.anchor_at(0).unwrap().belongs_to(&other));
    /// ```
    fn anchored(&self) -> AnchoredSequence<'_, Self::Element> {
        AnchoredSequence {
            values: self.as_slice(),
            identity: SourceIdentity { _marker: 0 },
        }
    }
}

impl<S: Sequence + ?Sized> AnchorSequenceExt for S {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NumericSequence, NumericSequenceExt, VecSequence};

    #[test]
    fn closed_selection_checks_identity_before_ordering() {
        let values = [10, 20, 30, 40];
        let source = values.anchored();
        let a = source.anchor_at(1).unwrap();
        let b = source.anchor_at(2).unwrap();
        assert_eq!(source.subseq(a, b), Ok(&values[1..=2]));
        assert_eq!(source.subseq(a, a), Ok(&values[1..=1]));
        assert_eq!(source.subseq(START_OF_SEQUENCE, b), Ok(&values[..=2]));
        assert_eq!(source.subseq(a, END_OF_SEQUENCE), Ok(&values[1..]));
        assert_eq!(
            source.subseq(START_OF_SEQUENCE, END_OF_SEQUENCE),
            Ok(&values[..])
        );
        assert_eq!(
            source.subseq(START_OF_SEQUENCE, START_OF_SEQUENCE),
            Ok(&values[..1])
        );
        assert_eq!(
            source.subseq(END_OF_SEQUENCE, END_OF_SEQUENCE),
            Ok(&values[3..])
        );
        assert_eq!(source.subseq(b, a), Err(AnchorError::ReversedBounds));
        assert_eq!(
            source.subseq(END_OF_SEQUENCE, START_OF_SEQUENCE),
            Err(AnchorError::ReversedBounds)
        );
        assert!(ptr::eq(a.value(), &values[1]));
        assert!(ptr::eq(source.subseq(a, b).unwrap().as_ptr(), &values[1]));
        assert!(source.anchor_at(values.len()).is_none());
        assert!(source.anchor_at(usize::MAX).is_none());

        let other = values.anchored();
        let foreign = other.anchor_at(0).unwrap();
        assert!(!foreign.belongs_to(&source));
        assert_eq!(source.subseq(foreign, b), Err(AnchorError::SourceMismatch));
        assert_eq!(source.subseq(b, foreign), Err(AnchorError::SourceMismatch));
    }

    #[test]
    fn empty_and_singleton_boundaries_are_defined() {
        let values: [i32; 0] = [];
        let empty = values.anchored();
        assert!(empty.anchor_at(0).is_none());
        for start in [START_OF_SEQUENCE, END_OF_SEQUENCE] {
            for end in [START_OF_SEQUENCE, END_OF_SEQUENCE] {
                assert_eq!(empty.subseq(start, end), Ok(&[][..]));
            }
        }
        let singleton = [7];
        let source = singleton.anchored();
        for start in [START_OF_SEQUENCE, END_OF_SEQUENCE] {
            for end in [START_OF_SEQUENCE, END_OF_SEQUENCE] {
                assert_eq!(source.subseq(start, end), Ok(&[7][..]));
            }
        }
        let foreign = source.anchor_at(0).unwrap();
        assert_eq!(
            empty.subseq(START_OF_SEQUENCE, foreign),
            Err(AnchorError::SourceMismatch)
        );
        assert_eq!(
            empty.subseq(foreign, END_OF_SEQUENCE),
            Err(AnchorError::SourceMismatch)
        );
    }

    #[test]
    fn views_have_distinct_identity_even_with_zero_sized_elements() {
        let values = [(); 3];
        let first = values.anchored();
        let second = values.anchored();
        let anchor = first.anchor_at(2).unwrap();
        assert!(anchor.belongs_to(&first));
        assert!(!anchor.belongs_to(&second));
        assert_eq!(first.subseq(anchor, anchor).unwrap().len(), 1);
        assert_eq!(
            second.subseq(anchor, END_OF_SEQUENCE),
            Err(AnchorError::SourceMismatch)
        );

        let cloned = values;
        let clone_view = cloned.anchored();
        assert!(!anchor.belongs_to(&clone_view));
        let nested_view = first.anchored();
        assert!(!anchor.belongs_to(&nested_view));
    }

    #[test]
    fn subviews_restart_positions_without_inheriting_identity() {
        let values = [1, 2, 3, 4];
        let source = values.anchored();
        let anchor = source.anchor_at(2).unwrap();
        let slice = source
            .subseq(source.anchor_at(1).unwrap(), END_OF_SEQUENCE)
            .unwrap();
        let subview = slice.anchored();
        assert_eq!(subview.anchor_at(1).unwrap().value(), anchor.value());
        assert_eq!(subview.anchor_at(1).unwrap().position(), 1);
        assert!(!anchor.belongs_to(&subview));
        assert_eq!(
            subview.subseq(anchor, END_OF_SEQUENCE),
            Err(AnchorError::SourceMismatch)
        );
    }

    #[test]
    fn all_adapters_preserve_sequence_and_iteration_contracts() {
        fn check<S: Sequence<Element = i32>>(values: &S) {
            let source = values.anchored();
            assert_eq!(source.as_slice(), &[1, 2, 3]);
            assert_eq!(source.mean(), Some(2.0));
            assert_eq!(
                (&source).into_iter().copied().collect::<Vec<_>>(),
                vec![1, 2, 3]
            );
            assert_eq!(
                source.into_iter().copied().collect::<Vec<_>>(),
                vec![1, 2, 3]
            );
        }
        let values = [1, 2, 3];
        check(&values);
        check(&&values);
        check(&values.as_slice());
        check(&values.to_vec());
        check(&VecSequence::new(values.to_vec()));
        check(&NumericSequence::new(values.to_vec()));
        let windows = values.window(3).unwrap();
        check(windows.first().unwrap());
    }

    #[test]
    fn handles_and_composition_do_not_require_cloning() {
        struct Token(String);
        let values = VecSequence::new(vec![Token("a".into()), Token("bb".into())]);
        let source = values.anchored();
        let anchor = source.anchor_at(1).unwrap();
        let copied = anchor;
        fn clone_handle<H: Clone>(handle: &H) -> H {
            handle.clone()
        }
        assert!(clone_handle(&copied).belongs_to(&source));
        assert_eq!(
            source.apply(|token| token.0.as_str()).as_slice(),
            &["a", "bb"]
        );
        assert_eq!(source.subseq(anchor, anchor).unwrap()[0].0, "bb");
        assert_eq!(source.window(2).unwrap().first().unwrap().len(), 2);
        let nested = VecSequence::new(vec![values]);
        let source = nested.anchored();
        assert_eq!(source.anchor_at(0).unwrap().value().len(), 2);
    }
}
