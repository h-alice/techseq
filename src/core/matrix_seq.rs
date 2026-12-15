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

//! Defines sequences of real matrices and actions of column vectors.

use super::sequence::{Sequence, VecSequence};
use ndarray::{Array2, ArrayRef2};
use std::{error::Error, fmt, mem::size_of};

/// Describes a rejected matrix sequence construction, conversion, or operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixSequenceError {
    /// The shape exceeds the addressable limits for an owned `f64` matrix.
    ShapeTooLarge {
        /// The requested `(rows, columns)`.
        shape: (usize, usize),
    },
    /// An element differs from the declared shape.
    ElementShapeMismatch {
        /// The zero-based index of the first mismatching matrix.
        index: usize,
        /// The declared `(rows, columns)`.
        expected: (usize, usize),
        /// The element's `(rows, columns)`.
        actual: (usize, usize),
    },
    /// The right sequence has a different number of matrices.
    LengthMismatch {
        /// The left sequence's length.
        expected: usize,
        /// The right sequence's length.
        actual: usize,
    },
    /// An operand or conversion requires an exact shape match.
    ShapeMismatch {
        /// The required `(rows, columns)`.
        expected: (usize, usize),
        /// The supplied `(rows, columns)`.
        actual: (usize, usize),
    },
    /// The inner dimensions of a matrix product differ.
    InnerDimensionMismatch {
        /// The number of columns in the left operand.
        left_columns: usize,
        /// The number of rows in the right operand.
        right_rows: usize,
    },
}

impl fmt::Display for MatrixSequenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeTooLarge { shape } => {
                write!(formatter, "matrix shape {shape:?} is too large")
            }
            Self::ElementShapeMismatch {
                index,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "matrix at index {index} has shape {actual:?}, expected {expected:?}"
                )
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "right matrix sequence has length {actual}, expected {expected}"
                )
            }
            Self::ShapeMismatch { expected, actual } => {
                write!(
                    formatter,
                    "matrix shape is {actual:?}, expected {expected:?}"
                )
            }
            Self::InnerDimensionMismatch {
                left_columns,
                right_rows,
            } => write!(
                formatter,
                "left matrix has {left_columns} columns and right matrix has {right_rows} rows"
            ),
        }
    }
}

impl Error for MatrixSequenceError {}

/// Owns a sequence of `f64` matrices with one shared shape.
///
/// The shape is chosen at runtime and retained even when the sequence is empty.
/// Iteration over the owned sequence moves the matrices. Iteration over a shared
/// reference and windows from [`Sequence::window`] borrow the original matrices.
///
/// # Examples
///
/// ```
/// use ndarray::arr2;
/// use techseq::{MatrixSequence, Sequence};
///
/// let matrices = MatrixSequence::try_new((1, 2), vec![arr2(&[[1.0, 2.0]])])?;
/// let windows = matrices.window(1)?;
/// assert_eq!(windows.first().map(|window| window[0].dim()), Some((1, 2)));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixSequence {
    shape: (usize, usize),
    matrices: VecSequence<Array2<f64>>, // TODO: Consider handling integer matrices.
}

impl MatrixSequence {
    /// Takes ownership of matrices with the declared shape.
    ///
    /// TODO:Currently only supports float64 matrix seqnences.
    ///      Converting from integer matrix may lose its precision.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixSequenceError::ShapeTooLarge`] if the declared shape exceeds
    /// the addressable limits for an owned matrix, or
    /// [`MatrixSequenceError::ElementShapeMismatch`] for the first mismatching element.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, MatrixSequenceError};
    ///
    /// let first = arr2(&[[1.0], [2.0]]);
    /// let second = arr2(&[[3.0, 4.0]]);
    /// assert_eq!(MatrixSequence::try_new((2, 1), vec![first, second]),
    ///     Err(MatrixSequenceError::ElementShapeMismatch {
    ///         index: 1, expected: (2, 1), actual: (1, 2),
    ///     }));
    /// ```
    pub fn try_new(
        shape: (usize, usize),
        matrices: Vec<Array2<f64>>,
    ) -> Result<Self, MatrixSequenceError> {
        check_shape_size(shape)?;
        for (index, matrix) in matrices.iter().enumerate() {
            let actual = matrix.dim();
            if actual != shape {
                return Err(MatrixSequenceError::ElementShapeMismatch {
                    index,
                    expected: shape,
                    actual,
                });
            }
        }
        Ok(Self {
            shape,
            matrices: matrices.into(),
        })
    }

    /// Returns the matrix shape as `(rows, columns)`.
    ///
    /// The shape describes each matrix and is independent of the sequence length.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let matrices = MatrixSequence::try_new((2, 3), vec![])?;
    /// assert!(matrices.is_empty());
    /// assert_eq!(matrices.shape(), (2, 3));
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// Copies each numeric row into a column matrix.
    ///
    /// Each `[f64; N]` becomes one `N × 1` matrix in coordinate order. Project
    /// typed rows into arrays to choose which fields become coordinates.
    /// An empty input still produces a sequence with shape `(N, 1)`.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixSequenceError::ShapeTooLarge`] if an `N × 1` matrix
    /// exceeds the addressable limits for an owned matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let rows = [(1.0, 2.0), (3.0, 4.0)];
    /// let vectors = rows.apply(|&(x, y)| [x, y]);
    /// let columns = MatrixSequence::try_from_column_vectors(&vectors)?;
    /// assert_eq!(columns.as_slice(), &[arr2(&[[1.0], [2.0]]), arr2(&[[3.0], [4.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_from_column_vectors<const N: usize>(
        vectors: &(impl Sequence<Element = [f64; N]> + ?Sized),
    ) -> Result<Self, MatrixSequenceError> {
        let shape = (N, 1);
        check_shape_size(shape)?;
        // NOTE: Treat `from_shape_fn` like matrix generator, and `f` generats an
        //       element with given indecies.
        Ok(Self {
            shape,
            matrices: vectors.apply(|vector| Array2::from_shape_fn(shape, |(row, _)| vector[row])),
        })
    }

    /// Copies each column matrix into an array of coordinates.
    ///
    /// Rows in each matrix become coordinates in the same order. The declared
    /// shape determines whether the conversion is valid, including on empty input.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixSequenceError::ShapeMismatch`] if the shape is different
    /// from `(N, 1)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let columns = MatrixSequence::try_new((2, 1), vec![arr2(&[[1.0], [2.0]])])?;
    /// assert_eq!(columns.try_to_column_vectors::<2>()?.as_slice(), &[[1.0, 2.0]]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_to_column_vectors<const N: usize>(
        &self,
    ) -> Result<VecSequence<[f64; N]>, MatrixSequenceError> {
        check_shape((N, 1), self.shape)?;
        // NOTE: This is the inverse operation of `try_from_column_vectors`, check `from_shape_fn`.
        Ok(self.apply(|matrix| std::array::from_fn(|row| matrix[[row, 0]])))
    }

    /// Adds corresponding matrices from two sequences.
    ///
    /// # Errors
    ///
    /// - [`MatrixSequenceError::LengthMismatch`] for sequence length mismatching.
    /// - [`MatrixSequenceError::ShapeMismatch`] for matrix shape mismatching.
    ///
    /// Length is checked first before operation, and both checks apply to empty operands.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let a = MatrixSequence::try_new((1, 2), vec![arr2(&[[1.0, 2.0]])])?;
    /// let b = MatrixSequence::try_new((1, 2), vec![arr2(&[[3.0, 4.0]])])?;
    /// assert_eq!(a.try_add(&b)?.as_slice(), &[arr2(&[[4.0, 6.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_add(&self, rhs: &Self) -> Result<Self, MatrixSequenceError> {
        self.check_length(rhs)?;
        check_shape(self.shape, rhs.shape)?;
        Ok(Self {
            shape: self.shape,
            matrices: self
                .iter()
                .zip(rhs)
                .map(|(left, right)| left + right)
                .collect(),
        })
    }

    /// Subtracts corresponding matrices in another sequence from this sequence.
    ///
    /// # Errors
    ///
    /// - [`MatrixSequenceError::LengthMismatch`] for sequence length mismatching.
    /// - [`MatrixSequenceError::ShapeMismatch`] for matrix shape mismatching.
    ///
    /// Length is checked first before operation, and both checks apply to empty operands.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let a = MatrixSequence::try_new((1, 2), vec![arr2(&[[1.0, 2.0]])])?;
    /// let b = MatrixSequence::try_new((1, 2), vec![arr2(&[[3.0, 5.0]])])?;
    /// assert_eq!(a.try_sub(&b)?.as_slice(), &[arr2(&[[-2.0, -3.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, MatrixSequenceError> {
        self.check_length(rhs)?;
        check_shape(self.shape, rhs.shape)?;
        Ok(Self {
            shape: self.shape,
            matrices: self
                .iter()
                .zip(rhs)
                .map(|(left, right)| left - right)
                .collect(),
        })
    }

    /// Adding every element of sequence with a given matrix.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixSequenceError::ShapeMismatch`] if `rhs` has a different
    /// shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let matrices = MatrixSequence::try_new((2, 1), vec![arr2(&[[1.0], [2.0]])])?;
    /// let offset = arr2(&[[3.0, 4.0]]);
    /// assert_eq!(matrices.try_add_matrix(&offset.t())?.as_slice(), &[arr2(&[[4.0], [6.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_add_matrix(&self, rhs: &ArrayRef2<f64>) -> Result<Self, MatrixSequenceError> {
        check_shape(self.shape, rhs.dim())?;
        Ok(Self {
            shape: self.shape,
            matrices: self.apply(|matrix| &**matrix + rhs),
        })
    }

    /// Subtracts every element of sequence with a given matrix.
    ///
    /// # Errors
    ///
    /// Returns [`MatrixSequenceError::ShapeMismatch`] if `rhs` has a different
    /// shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let matrices = MatrixSequence::try_new((1, 2), vec![arr2(&[[1.0, 2.0]])])?;
    /// assert_eq!(matrices.try_sub_matrix(&arr2(&[[3.0, 5.0]]))?.as_slice(),
    ///     &[arr2(&[[-2.0, -3.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_sub_matrix(&self, rhs: &ArrayRef2<f64>) -> Result<Self, MatrixSequenceError> {
        check_shape(self.shape, rhs.dim())?;
        Ok(Self {
            shape: self.shape,
            matrices: self.apply(|matrix| &**matrix - rhs),
        })
    }

    /// Multiplies corresponding matrices from two sequences.
    ///
    /// Products of `r × k` and `k × c` matrices produce a sequence of `r × c` matrices.
    ///
    /// # Errors
    ///
    /// - [`MatrixSequenceError::LengthMismatch`] for different sequence lengths
    /// - [`MatrixSequenceError::InnerDimensionMismatch`] for incompatible
    ///   inner dimensions
    /// - [`MatrixSequenceError::ShapeTooLarge`] when the output shape exceeds
    ///   the addressable limit
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let lhs = MatrixSequence::try_new((1, 2), vec![arr2(&[[1.0, 2.0]])])?;
    /// let rhs = MatrixSequence::try_new((2, 1), vec![arr2(&[[3.0], [4.0]])])?;
    /// assert_eq!(lhs.try_matmul(&rhs)?.as_slice(), &[arr2(&[[11.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_matmul(&self, rhs: &Self) -> Result<Self, MatrixSequenceError> {
        self.check_length(rhs)?;
        let shape = product_shape(self.shape, rhs.shape)?;
        Ok(Self {
            shape,
            matrices: self
                .iter()
                .zip(rhs)
                .map(|(left, right)| left.dot(right))
                .collect(),
        })
    }

    /// Left-multiplies each element by the same matrix.
    ///
    /// # Errors
    ///
    /// - [`MatrixSequenceError::InnerDimensionMismatch`] for incompatible
    ///   inner dimensions
    /// - [`MatrixSequenceError::ShapeTooLarge`] when the output shape exceeds
    ///   the addressable limit
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let states = MatrixSequence::try_from_column_vectors(&[[1.0, 2.0], [3.0, 4.0]])?;
    /// let observe = arr2(&[[1.0, 0.0]]);
    /// assert_eq!(states.try_left_matmul(&observe)?.as_slice(), &[arr2(&[[1.0]]), arr2(&[[3.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_left_matmul(&self, lhs: &ArrayRef2<f64>) -> Result<Self, MatrixSequenceError> {
        let shape = product_shape(lhs.dim(), self.shape)?;
        Ok(Self {
            shape,
            matrices: self.apply(|matrix| lhs.dot(&**matrix)),
        })
    }

    /// Right-multiplies each element by the same matrix.
    ///
    /// # Errors
    ///
    /// - [`MatrixSequenceError::InnerDimensionMismatch`] for incompatible
    ///   inner dimensions
    /// - [`MatrixSequenceError::ShapeTooLarge`] when the output shape exceeds
    ///   the addressable limit
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let matrices = MatrixSequence::try_new((2, 1), vec![arr2(&[[2.0], [3.0]])])?;
    /// let row = arr2(&[[4.0, 5.0]]);
    /// assert_eq!(matrices.try_right_matmul(&row)?.as_slice(), &[arr2(&[[8.0, 10.0], [12.0, 15.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn try_right_matmul(&self, rhs: &ArrayRef2<f64>) -> Result<Self, MatrixSequenceError> {
        let shape = product_shape(self.shape, rhs.dim())?;
        Ok(Self {
            shape,
            matrices: self.apply(|matrix| matrix.dot(rhs)),
        })
    }

    /// Multiplies every entry by a given scalar.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let matrices = MatrixSequence::try_new((1, 2), vec![arr2(&[[1.0, 2.0]])])?;
    /// assert_eq!(matrices.scale(2.0).as_slice(), &[arr2(&[[2.0, 4.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn scale(&self, scalar: f64) -> Self {
        Self {
            shape: self.shape,
            matrices: self.apply(|matrix| matrix * scalar),
        }
    }

    /// Transposes every matrix into an owned sequence.
    ///
    /// # Examples
    ///
    /// ```
    /// use ndarray::arr2;
    /// use techseq::{MatrixSequence, Sequence};
    ///
    /// let matrices = MatrixSequence::try_from_column_vectors(&[[1.0, 2.0]])?;
    /// let transposed = matrices.transpose();
    /// assert_eq!(transposed.shape(), (1, 2));
    /// assert_eq!(transposed.as_slice(), &[arr2(&[[1.0, 2.0]])]);
    /// # Ok::<(), techseq::MatrixSequenceError>(())
    /// ```
    pub fn transpose(&self) -> Self {
        let (rows, columns) = self.shape;
        Self {
            shape: (columns, rows),
            matrices: self.apply(|matrix| matrix.t().to_owned()),
        }
    }

    fn check_length(&self, rhs: &Self) -> Result<(), MatrixSequenceError> {
        let expected = self.len();
        let actual = rhs.len();
        if expected == actual {
            Ok(())
        } else {
            Err(MatrixSequenceError::LengthMismatch { expected, actual })
        }
    }
}

impl IntoIterator for MatrixSequence {
    type Item = Array2<f64>;
    type IntoIter = std::vec::IntoIter<Self::Item>;

    fn into_iter(self) -> Self::IntoIter {
        self.matrices.into_iter()
    }
}

impl<'a> IntoIterator for &'a MatrixSequence {
    type Item = &'a Array2<f64>;
    type IntoIter = std::slice::Iter<'a, Array2<f64>>;

    fn into_iter(self) -> Self::IntoIter {
        self.matrices.iter()
    }
}

impl Sequence for MatrixSequence {
    type Element = Array2<f64>;

    fn as_slice(&self) -> &[Self::Element] {
        self.matrices.as_slice()
    }
}

fn check_shape(
    expected: (usize, usize),
    actual: (usize, usize),
) -> Result<(), MatrixSequenceError> {
    if expected == actual {
        Ok(())
    } else {
        Err(MatrixSequenceError::ShapeMismatch { expected, actual })
    }
}

fn check_shape_size(shape: (usize, usize)) -> Result<(), MatrixSequenceError> {
    let (rows, columns) = shape;
    let max_bytes = isize::MAX as usize;
    // ndarray requires addressable axes even for matrices with zero entries.
    if rows <= max_bytes
        && columns <= max_bytes
        && rows
            .checked_mul(columns)
            .is_some_and(|entries| entries <= max_bytes / size_of::<f64>())
    {
        Ok(())
    } else {
        Err(MatrixSequenceError::ShapeTooLarge { shape })
    }
}

fn product_shape(
    lhs: (usize, usize),
    rhs: (usize, usize),
) -> Result<(usize, usize), MatrixSequenceError> {
    let ((rows, left_columns), (right_rows, columns)) = (lhs, rhs);
    if left_columns != right_rows {
        return Err(MatrixSequenceError::InnerDimensionMismatch {
            left_columns,
            right_rows,
        });
    }
    let shape = (rows, columns);
    check_shape_size(shape)?;
    Ok(shape)
}
