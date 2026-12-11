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

//! Provides sequence operations and explicitly vector-backed storage.
//!
//! A sequence exposes a contiguous slice without prescribing its element type.
//! Transformations return [`VecSequence<T>`], so arbitrary outputs and nested
//! sequences share the same container.
//!
//! Windows own only their outer vector, their elements are immutable slices
//! borrowing the original data.

use std::error::Error;
use std::fmt;

/// Describes a rejected sequence operation.
///
/// Windows and numerical lookbacks need a positive period or lag representable
/// as a collection size.
/// Validation takes place before inspecting the source, including empty sources.
///
/// # Examples
///
/// ```
/// use techseq::{Sequence, SequenceError, VecSequence};
///
/// let values = VecSequence::new(vec![1, 2]);
/// assert_eq!(values.window(-1), Err(SequenceError::InvalidPeriod));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceError {
    /// The period or lag is zero, negative, or cannot be converted to `usize`.
    InvalidPeriod,
}

impl fmt::Display for SequenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPeriod => {
                formatter.write_str("window period must be positive and fit in usize")
            }
        }
    }
}

impl Error for SequenceError {}

/// Validates integer periods consistently across windows and numerical kernels.
pub(crate) fn validate_period<P: TryInto<usize>>(period: P) -> Result<usize, SequenceError> {
    // Failed conversions include negative integers and values wider than usize.
    let period = period
        .try_into()
        .map_err(|_| SequenceError::InvalidPeriod)?;
    if period == 0 {
        return Err(SequenceError::InvalidPeriod);
    }
    Ok(period)
}

/// Supplies eager transformations over a finite, contiguous sequence.
///
/// Implementations expose their elements through [`Sequence::as_slice`] and
/// support standard [`IntoIterator`] traversal.
///
/// Owned collections yield owned elements when consumed, whereborrowed slice
/// implementations yield references.
/// The associated element type describes the stored values, independent of
/// whether iteration moves or borrows them.
///
/// Default transformations preserve source order and return [`VecSequence<T>`].
///
/// Each individual sliding-windows also implement this trait, making nested
/// sequences directly composable.
///
/// Implementors supply `IntoIterator` separately, the collection itself
/// doesnot need to implement [`Iterator`].
///
/// # Examples
///
/// ```
/// use techseq::{Sequence, VecSequence};
///
/// let values = VecSequence::new(vec![1, 2, 3]);
/// let labels = values.apply(|value| format!("value={value}"));
/// assert_eq!(labels.get(1).map(String::as_str), Some("value=2"));
/// assert_eq!(values.as_slice(), &[1, 2, 3]);
/// ```
pub trait Sequence: IntoIterator {
    /// Identifies the values exposed by the underlying contiguous slice.
    type Element;

    /// Borrows the sequence's elements as a contiguous slice.
    ///
    /// The slice defines the sequence's current order and length. Implementors
    /// expose their actual elements without copying or converting their values.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let values = VecSequence::new(vec![3, 1, 4]);
    /// assert_eq!(values.as_slice(), &[3, 1, 4]);
    /// ```
    fn as_slice(&self) -> &[Self::Element];

    /// Returns the number of elements in the sequence.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// assert_eq!(VecSequence::new(vec![1, 2, 3]).len(), 3);
    /// ```
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns whether the sequence contains no elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// assert!(VecSequence::<i32>::new(vec![]).is_empty());
    /// ```
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    /// Borrows the element at a zero-based index when it exists.
    ///
    /// An out-of-range index returns `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let values = VecSequence::new(vec![7, 9]);
    /// assert_eq!(values.get(1), Some(&9));
    /// assert_eq!(values.get(2), None);
    /// ```
    fn get(&self, index: usize) -> Option<&Self::Element> {
        self.as_slice().get(index)
    }

    /// Borrows the first element when the sequence is nonempty.
    ///
    /// It follows the sense of `.first()` of iterator, returns `None`
    /// if the sequence is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// assert_eq!(VecSequence::new(vec![7, 9]).first(), Some(&7));
    /// assert_eq!(VecSequence::<i32>::new(vec![]).first(), None);
    /// ```
    fn first(&self) -> Option<&Self::Element> {
        self.as_slice().first()
    }

    /// Borrows the last element when the sequence is nonempty.
    ///
    /// It follows the sense of `.last()` of iterator, returns `None`
    /// if the sequence is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// assert_eq!(VecSequence::new(vec![7, 9]).last(), Some(&9));
    /// assert_eq!(VecSequence::<i32>::new(vec![]).last(), None);
    /// ```
    fn last(&self) -> Option<&Self::Element> {
        self.as_slice().last()
    }

    /// Iterates over borrowed elements in source order.
    ///
    /// Standard iterator adapters support handwritten calculations without
    /// consuming the source or adding analytical state to the collection itself.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let values = VecSequence::new(vec![1, 2, 3]);
    /// assert_eq!(values.iter().copied().sum::<i32>(), 6);
    /// assert_eq!(values.len(), 3);
    /// ```
    fn iter(&self) -> std::slice::Iter<'_, Self::Element> {
        self.as_slice().iter()
    }

    /// Applies a transformation to every borrowed element.
    ///
    /// The closure runs eagerly once per element in source order, may carry
    /// mutable state, and may change the output type.
    ///
    /// Its results may also borrow source data, this does not require cloning
    /// the source elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let words = VecSequence::new(vec![String::from("one"), String::from("two")]);
    /// let borrowed = words.apply(|word| word.as_str());
    /// assert_eq!(borrowed.as_slice(), &["one", "two"]);
    ///
    /// let lengths = words.apply(String::len);
    /// assert_eq!(lengths.as_slice(), &[3, 3]);
    /// ```
    fn apply<'a, U, F>(&'a self, transform: F) -> VecSequence<U>
    where
        F: FnMut(&'a Self::Element) -> U,
    {
        self.as_slice().iter().map(transform).collect()
    }

    /// Selects and clones elements satisfying a predicate.
    ///
    /// The predicate visits borrowed elements once in source order. Only retained
    /// elements are cloned, so the output owns its values and the source remains
    /// usable. Filtering a sequence of borrowed windows clones their references,
    /// rather than the source elements inside those windows.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let values = VecSequence::new(vec![1, 2, 3, 4]);
    /// assert_eq!(values.filter(|value| value % 2 == 0).as_slice(), &[2, 4]);
    /// assert_eq!(values.len(), 4);
    /// ```
    fn filter<F>(&self, mut predicate: F) -> VecSequence<Self::Element>
    where
        Self::Element: Clone,
        F: FnMut(&Self::Element) -> bool,
    {
        // Select first so rejected elements never incur a clone.
        self.as_slice()
            .iter()
            .filter(|value| predicate(*value))
            .cloned()
            .collect()
    }

    /// Creates complete, overlapping windows borrowing the source elements.
    ///
    /// A positive width `p` produces `n - p + 1` windows when `p <= n`, or no
    /// windows when `p > n`. Windows advance by one element without padding.
    /// Only the outer vector is allocated; the original elements are shared.
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] when conversion to `usize` fails
    /// or produces zero. This includes negative and unrepresentable integers,
    /// even when the source is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, SequenceError, VecSequence};
    ///
    /// let values = VecSequence::new(vec![1, 2, 3, 4]);
    /// let windows = values.window(3)?;
    /// assert_eq!(windows.as_slice(), &[&[1, 2, 3][..], &[2, 3, 4][..]]);
    /// assert!(values.window(5)?.is_empty());
    /// assert_eq!(values.window(0), Err(SequenceError::InvalidPeriod));
    /// # Ok::<(), SequenceError>(())
    /// ```
    ///
    /// Borrowed windows cannot outlive their source:
    ///
    /// ```compile_fail
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let windows;
    /// {
    ///     let values = VecSequence::new(vec![1, 2, 3]);
    ///     windows = values.window(2).unwrap();
    /// }
    /// assert_eq!(windows.len(), 2);
    /// ```
    fn window<P>(&self, period: P) -> Result<VecSequence<&[Self::Element]>, SequenceError>
    where
        P: TryInto<usize>,
    {
        // Validate before calling slice::windows, which rejects a zero width.
        let period = validate_period(period)?;
        Ok(self.as_slice().windows(period).collect())
    }

    /// Creates borrowed windows which capacity is part of their array type.
    ///
    /// Each window is a reference to an array of exactly `N` elements. This allows
    /// destructuring without indexing or a length-check fallback.
    ///
    /// Count, overlap, and empty-output behavior match [`Sequence::window`].
    ///
    /// # Errors
    ///
    /// Returns [`SequenceError::InvalidPeriod`] when `N` is zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, SequenceError, VecSequence};
    ///
    /// let values = VecSequence::new(vec![1.0, 3.0, 2.0]);
    /// let differences = values.window_array::<2>()?.apply(|[a, b]| b - a);
    /// assert_eq!(differences.as_slice(), &[2.0, -1.0]);
    /// assert_eq!(values.window_array::<0>(), Err(SequenceError::InvalidPeriod));
    /// # Ok::<(), SequenceError>(())
    /// ```
    ///
    /// Fixed-size windows also remain tied to the source lifetime:
    ///
    /// ```compile_fail
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let values = VecSequence::new(vec![1, 2, 3]);
    /// let windows = values.window_array::<2>().unwrap();
    /// drop(values);
    /// assert_eq!(windows.len(), 2);
    /// ```
    fn window_array<const N: usize>(
        &self,
    ) -> Result<VecSequence<&[Self::Element; N]>, SequenceError> {
        if N == 0 {
            return Err(SequenceError::InvalidPeriod);
        }
        let arrays = self.as_slice().windows(N).map(|window| {
            // slice::windows(N) guarantees this length, making conversion exact.
            #[expect(
                clippy::expect_used,
                reason = "slice::windows(N) guarantees this length"
            )]
            window.try_into().expect("window width is exactly N")
        });
        Ok(arrays.collect())
    }
}

/// A trivial Sequence implementation which stores an ordered sequence
/// in a private vector.
///
/// `VecSequence<T>` is the basic [`Sequence`] implementation and the common
/// output container for transformations. It imposes no numeric or cloning
/// requirement on `T`, so its elements can themselves be sequences.
/// Owned iteration moves values; iteration over `&VecSequence<T>` borrows them.
///
/// # Examples
///
/// ```
/// use techseq::{Sequence, VecSequence};
///
/// let nested = VecSequence::new(vec![VecSequence::new(vec![1, 2])]);
/// assert_eq!(nested.apply(Sequence::len).as_slice(), &[2]);
///
/// let collected: VecSequence<_> = (1..=3).collect();
/// assert_eq!(collected.into_iter().collect::<Vec<_>>(), vec![1, 2, 3]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VecSequence<T> {
    values: Vec<T>,
}

impl<T> VecSequence<T> {
    /// Takes ownership of a vector without changing its elements.
    ///
    /// Construction preserves input order and accepts empty or nested sequences.
    /// Moving the vector does not clone its elements or replace its allocation.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Sequence, VecSequence};
    ///
    /// let values = VecSequence::new(vec![3, 1, 4]);
    /// assert_eq!(values.as_slice(), &[3, 1, 4]);
    /// ```
    pub fn new(values: Vec<T>) -> Self {
        Self { values }
    }

    /// Returns the owned vector by consuming the sequence.
    ///
    /// This transfers the existing storage to a caller that needs a standard
    /// vector, without copying or cloning the contained elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::VecSequence;
    ///
    /// assert_eq!(VecSequence::new(vec![1, 2]).into_vec(), vec![1, 2]);
    /// ```
    pub fn into_vec(self) -> Vec<T> {
        self.values
    }
}

impl<T> From<Vec<T>> for VecSequence<T> {
    fn from(values: Vec<T>) -> Self {
        Self::new(values)
    }
}

impl<T> FromIterator<T> for VecSequence<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self::new(iter.into_iter().collect())
    }
}

impl<T> IntoIterator for VecSequence<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a VecSequence<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<T> Sequence for VecSequence<T> {
    type Element = T;

    fn as_slice(&self) -> &[T] {
        &self.values
    }
}

impl<T> Sequence for Vec<T> {
    type Element = T;

    fn as_slice(&self) -> &[T] {
        Vec::as_slice(self)
    }
}

impl<T, const N: usize> Sequence for [T; N] {
    type Element = T;

    fn as_slice(&self) -> &[T] {
        &self[..]
    }
}

impl<T> Sequence for &[T] {
    type Element = T;

    fn as_slice(&self) -> &[T] {
        self
    }
}

impl<T, const N: usize> Sequence for &[T; N] {
    type Element = T;

    fn as_slice(&self) -> &[T] {
        &self[..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Verifies complete windows and their shared source allocation.
    #[test]
    fn windows_preserve_values_order_and_source_storage() {
        let values = VecSequence::new(vec![1, 2, 3, 4, 5, 6]);
        let windows = values.window(3).unwrap();
        assert_eq!(
            windows.as_slice(),
            &[
                &[1, 2, 3][..],
                &[2, 3, 4][..],
                &[3, 4, 5][..],
                &[4, 5, 6][..],
            ]
        );
        assert!(std::ptr::eq(
            windows.first().unwrap().as_ptr(),
            values.as_slice().as_ptr()
        ));
        assert!(std::ptr::eq(
            windows.get(1).unwrap().as_ptr(),
            &values.as_slice()[1]
        ));
        assert_eq!(values.len(), 6);
    }

    /// Checks positive window widths at the source-length boundaries.
    #[test]
    fn positive_window_boundaries_include_empty_sources() {
        let values = VecSequence::new(vec![1, 2, 3]);
        assert_eq!(
            values.window(1).unwrap().as_slice(),
            &[&[1][..], &[2][..], &[3][..]]
        );
        assert_eq!(values.window(3).unwrap().as_slice(), &[&[1, 2, 3][..]]);
        assert!(values.window(4).unwrap().is_empty());
        assert!(values.window(usize::MAX).unwrap().is_empty());
        let empty = VecSequence::<i32>::new(vec![]);
        assert!(empty.window(1).unwrap().is_empty());
    }

    /// Rejects invalid signed and unsigned widths before inspecting the input.
    #[test]
    fn invalid_periods_return_errors_on_any_source() {
        for values in [VecSequence::new(vec![1]), VecSequence::new(vec![])] {
            assert_eq!(values.window(0_i32), Err(SequenceError::InvalidPeriod));
            assert_eq!(values.window(0_usize), Err(SequenceError::InvalidPeriod));
            assert_eq!(values.window(-1_i32), Err(SequenceError::InvalidPeriod));
            assert_eq!(values.window(i128::MIN), Err(SequenceError::InvalidPeriod));
            assert_eq!(values.window(u128::MAX), Err(SequenceError::InvalidPeriod));
        }
        let values = VecSequence::new(vec![1, 2]);
        assert_eq!(values.window(1_i8).unwrap().len(), 2);
        assert_eq!(values.window(1_u128).unwrap().len(), 2);
        assert_eq!(values.window(1_usize).unwrap().len(), 2);
    }

    /// Confirms fixed-size windows are borrowed arrays suitable for patterns.
    #[test]
    fn array_windows_support_safe_destructuring() {
        let values = VecSequence::new(vec![1, 4, 2, 8]);
        let windows: VecSequence<&[i32; 2]> = values.window_array::<2>().unwrap();
        assert_eq!(windows.apply(|[a, b]| b - a).as_slice(), &[3, -2, 6]);
        assert!(std::ptr::eq(
            windows.first().unwrap().as_ptr(),
            values.as_slice().as_ptr()
        ));
        assert_eq!(values.window_array::<1>().unwrap().len(), 4);
        assert_eq!(values.window_array::<4>().unwrap().len(), 1);
        assert!(values.window_array::<5>().unwrap().is_empty());
        assert_eq!(
            values.window_array::<0>(),
            Err(SequenceError::InvalidPeriod)
        );
        let empty = VecSequence::<i32>::new(vec![]);
        assert!(empty.window_array::<2>().unwrap().is_empty());
        assert_eq!(empty.window_array::<0>(), Err(SequenceError::InvalidPeriod));
    }

    /// Exercises a sequence of windows as another sequence with windows.
    #[test]
    fn nested_sequences_remain_composable() {
        let source = VecSequence::new(vec![1, 2, 3, 4, 5, 6]);
        let windows = source.window(3).unwrap();
        let nested = windows.window(2).unwrap();
        let lengths = nested.apply(|pair| pair.apply(|window| window.len()));
        assert_eq!(
            lengths
                .into_iter()
                .map(VecSequence::into_vec)
                .collect::<Vec<_>>(),
            vec![vec![3, 3], vec![3, 3], vec![3, 3]]
        );
        let owned = VecSequence::new(vec![
            VecSequence::new(vec!["a", "b"]),
            VecSequence::new(vec!["c"]),
        ]);
        assert_eq!(owned.apply(Sequence::len).as_slice(), &[2, 1]);
    }

    /// Verifies eager evaluation, mutable state, type changes, and source reuse.
    #[test]
    fn apply_visits_each_element_once_in_order() {
        let source = VecSequence::new(vec![2, 4, 6]);
        let mut visited = Vec::new();
        let output = source.apply(|value| {
            visited.push(*value);
            format!("{}:{value}", visited.len())
        });
        assert_eq!(visited, [2, 4, 6]);
        assert_eq!(output.as_slice(), &["1:2", "2:4", "3:6"]);
        assert_eq!(source.as_slice(), &[2, 4, 6]);
        let mut called = false;
        let empty = VecSequence::<i32>::new(vec![]).apply(|_| called = true);
        assert!(empty.is_empty());
        assert!(!called);
    }

    /// Confirms apply can return references and preserves identity by cloning.
    #[test]
    fn apply_supports_borrowed_outputs_and_composition() {
        let words = VecSequence::new(vec![String::from("one"), String::from("three")]);
        let borrowed = words.apply(|word| word.as_str());
        assert_eq!(borrowed.as_slice(), &["one", "three"]);
        assert!(std::ptr::eq(
            borrowed.first().unwrap().as_ptr(),
            words.first().unwrap().as_ptr()
        ));
        assert_eq!(words.apply(Clone::clone), words);
        let values = VecSequence::new(vec![1, 2, 3]);
        assert_eq!(
            values.apply(|value| value + 1).apply(|value| value * 2),
            values.apply(|value| (value + 1) * 2)
        );
    }

    /// Checks that construction, windows, and apply do not impose Clone.
    #[test]
    fn nonclone_elements_support_borrowed_operations() {
        struct NonClone(String);
        let source = VecSequence::new(vec![NonClone("one".into()), NonClone("two".into())]);
        assert_eq!(
            source.apply(|value| value.0.as_str()).as_slice(),
            &["one", "two"]
        );
        let windows = source.window(2).unwrap();
        assert_eq!(windows.apply(|window| window.len()).as_slice(), &[2]);
        let fixed = source.window_array::<2>().unwrap();
        assert_eq!(fixed.apply(|[a, b]| a.0.len() + b.0.len()).as_slice(), &[6]);
        assert_eq!(source.into_vec().len(), 2);
    }

    /// Ensures filter visits in order and clones only retained elements.
    #[test]
    fn filter_clones_only_selected_elements() {
        struct Tracked {
            id: usize,
            clones: Rc<RefCell<Vec<usize>>>,
        }
        impl Clone for Tracked {
            fn clone(&self) -> Self {
                self.clones.borrow_mut().push(self.id);
                Self {
                    id: self.id,
                    clones: Rc::clone(&self.clones),
                }
            }
        }
        let clones = Rc::new(RefCell::new(Vec::new()));
        let values: VecSequence<_> = (1..=4)
            .map(|id| Tracked {
                id,
                clones: Rc::clone(&clones),
            })
            .collect();
        let mut visited = Vec::new();
        let selected = values.filter(|value| {
            visited.push(value.id);
            value.id % 2 == 0
        });
        assert_eq!(visited, [1, 2, 3, 4]);
        assert_eq!(*clones.borrow(), [2, 4]);
        assert_eq!(selected.apply(|value| value.id).as_slice(), &[2, 4]);
        assert_eq!(values.len(), 4);
        clones.borrow_mut().clear();
        assert!(values.filter(|_| false).is_empty());
        assert!(clones.borrow().is_empty());
    }

    /// Covers filtering all, none, and empty input without numeric assumptions.
    #[test]
    fn filter_preserves_generic_container_semantics() {
        let values = VecSequence::new(vec![String::from("a"), String::from("b")]);
        assert_eq!(values.filter(|_| true), values);
        assert!(values.filter(|_| false).is_empty());
        let mut called = false;
        assert!(
            VecSequence::<String>::new(vec![])
                .filter(|_| {
                    called = true;
                    true
                })
                .is_empty()
        );
        assert!(!called);
    }

    /// Confirms filtering borrowed windows requires no cloneable source values.
    #[test]
    fn filter_of_windows_clones_references_only() {
        struct NonClone(i32);
        let values = VecSequence::new(vec![NonClone(1), NonClone(2), NonClone(3)]);
        let windows = values.window(2).unwrap();
        let selected = windows.filter(|window| window.first().unwrap().0 > 1);
        assert_eq!(selected.len(), 1);
        assert!(std::ptr::eq(
            selected.first().unwrap().as_ptr(),
            windows.get(1).unwrap().as_ptr()
        ));
    }

    /// Tests accessors and iteration on populated and empty containers.
    #[test]
    fn accessors_are_boundary_safe() {
        let values = VecSequence::new(vec![7, 9]);
        assert_eq!(values.len(), 2);
        assert!(!values.is_empty());
        assert_eq!(values.first(), Some(&7));
        assert_eq!(values.last(), Some(&9));
        assert_eq!(values.get(1), Some(&9));
        assert_eq!(values.get(usize::MAX), None);
        assert_eq!(values.iter().copied().collect::<Vec<_>>(), [7, 9]);
        let empty = VecSequence::<i32>::new(vec![]);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());
        assert_eq!(empty.first(), None);
        assert_eq!(empty.last(), None);
        assert_eq!(empty.get(0), None);
        assert_eq!(empty.iter().next(), None);
    }

    /// Verifies borrowed traversal leaves ownership available for later iteration.
    #[test]
    fn owned_and_borrowed_iteration_support_collection() {
        let values: VecSequence<_> = (1..=3).map(|value| value.to_string()).collect();
        let mut lengths = Vec::new();
        for value in &values {
            lengths.push(value.len());
        }
        assert_eq!(lengths, [1, 1, 1]);
        assert_eq!(values.len(), 3);
        let moved: VecSequence<_> = values.into_iter().collect();
        assert_eq!(moved.into_vec(), ["1", "2", "3"]);
        let empty: VecSequence<i32> = std::iter::empty().collect();
        assert!(empty.into_iter().next().is_none());
    }

    /// Checks vector conversions preserve the underlying allocation.
    #[test]
    fn vector_roundtrip_moves_storage() {
        let vector = vec![String::from("a"), String::from("b")];
        let allocation = vector.as_ptr();
        let values = VecSequence::from(vector);
        assert_eq!(values.as_slice().as_ptr(), allocation);
        let vector = values.into_vec();
        assert_eq!(vector.as_ptr(), allocation);
    }

    /// Exercises trait operations on all supplied standard collection adapters.
    #[test]
    fn standard_collections_share_the_sequence_contract() {
        /// Checks a common result through a generic Sequence bound.
        fn check<S: Sequence<Element = i32>>(values: &S) {
            assert_eq!(values.apply(|value| value * 2).as_slice(), &[2, 4, 6]);
            assert_eq!(values.window(2).unwrap().len(), 2);
            assert_eq!(
                values
                    .window_array::<2>()
                    .unwrap()
                    .apply(|[a, b]| a + b)
                    .as_slice(),
                &[3, 5]
            );
            assert_eq!(values.filter(|value| *value > 1).as_slice(), &[2, 3]);
        }
        let vector = vec![1, 2, 3];
        let array = [1, 2, 3];
        check(&vector);
        check(&array);
        check(&vector.as_slice());
        check(&&array);
        check(&VecSequence::new(vec![1, 2, 3]));
    }

    /// Confirms errors provide an ordinary standard-library error interface.
    #[test]
    fn errors_have_display_and_error_support() {
        let error: &dyn Error = &SequenceError::InvalidPeriod;
        assert_eq!(
            error.to_string(),
            "window period must be positive and fit in usize"
        );
        assert!(error.source().is_none());
    }
}
