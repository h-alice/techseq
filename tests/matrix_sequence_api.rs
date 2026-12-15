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

#![cfg(feature = "la")]

use ndarray::{Array2, Axis, arr2};
use techseq::{MatrixSequence, MatrixSequenceError, Sequence};

#[test]
fn validates_empty_sequence_shapes_and_lengths() -> Result<(), MatrixSequenceError> {
    let left = MatrixSequence::try_new((2, 3), vec![])?;
    let right = MatrixSequence::try_new((3, 1), vec![])?;
    assert_eq!(left.try_matmul(&right)?.shape(), (2, 1));
    assert_eq!(left.transpose().shape(), (3, 2));
    assert_eq!(left.scale(2.0).shape(), (2, 3));
    assert_eq!(
        left.try_add(&right),
        Err(MatrixSequenceError::ShapeMismatch {
            expected: (2, 3),
            actual: (3, 1),
        })
    );
    assert_eq!(
        right.try_matmul(&left),
        Err(MatrixSequenceError::InnerDimensionMismatch {
            left_columns: 1,
            right_rows: 2,
        })
    );
    // Dummy one matrix sequence for error probing.
    let one_matrix = MatrixSequence::try_from_column_vectors(&[[1.0]])?;
    let length_error = Err(MatrixSequenceError::LengthMismatch {
        expected: 0,
        actual: 1,
    });
    assert_eq!(left.try_add(&one_matrix), length_error);
    assert_eq!(left.try_sub(&one_matrix), length_error);
    assert_eq!(left.try_matmul(&one_matrix), length_error);
    Ok(())
}

#[test]
fn matrix_addition_and_subtraction_require_exact_shapes() -> Result<(), MatrixSequenceError> {
    let matrix = arr2(&[[1.0, 2.0], [3.0, 4.0]]);
    let rows = MatrixSequence::try_new((2, 2), vec![matrix])?;
    let broadcastable = arr2(&[[3.0, 5.0]]);
    let shape_error = Err(MatrixSequenceError::ShapeMismatch {
        expected: (2, 2),
        actual: (1, 2),
    });
    assert_eq!(rows.try_add_matrix(&broadcastable), shape_error);
    assert_eq!(rows.try_sub_matrix(&broadcastable), shape_error);
    Ok(())
}

#[test]
fn matrix_products_handle_zero_axes_and_output_size_limits() -> Result<(), MatrixSequenceError> {
    let left = MatrixSequence::try_new((2, 0), vec![Array2::zeros((2, 0))])?;
    let right = MatrixSequence::try_new((0, 3), vec![Array2::zeros((0, 3))])?;
    assert_eq!(
        left.try_matmul(&right)?.as_slice(),
        &[Array2::zeros((2, 3))]
    );

    let rows = isize::MAX as usize / size_of::<f64>() + 1;
    let left = MatrixSequence::try_new((rows, 0), vec![])?;
    let right = MatrixSequence::try_new((0, 1), vec![])?;
    assert_eq!(
        left.try_matmul(&right),
        Err(MatrixSequenceError::ShapeTooLarge { shape: (rows, 1) })
    );
    assert_eq!(
        MatrixSequence::try_new((usize::MAX, 0), vec![]),
        Err(MatrixSequenceError::ShapeTooLarge {
            shape: (usize::MAX, 0)
        })
    );
    Ok(())
}

#[test]
fn column_conversions_preserve_order_and_use_the_declared_shape() -> Result<(), MatrixSequenceError>
{
    let rows = [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [8.0; 7]];
    let columns = MatrixSequence::try_from_column_vectors(&rows)?;
    assert_eq!(columns.shape(), (7, 1));
    assert_eq!(columns.try_to_column_vectors::<7>()?.as_slice(), &rows);

    let mut reversed = arr2(&[[1.0], [2.0], [3.0]]);
    reversed.invert_axis(Axis(0));
    let matrix = MatrixSequence::try_new((3, 1), vec![reversed])?;
    assert_eq!(
        matrix.try_to_column_vectors::<3>()?.as_slice(),
        &[[3.0, 2.0, 1.0]]
    );

    let empty: [[f64; 2]; 0] = [];
    let columns = MatrixSequence::try_from_column_vectors(&empty)?;
    assert_eq!(columns.shape(), (2, 1));
    assert!(columns.try_to_column_vectors::<2>()?.is_empty());
    assert_eq!(
        columns.transpose().try_to_column_vectors::<2>(),
        Err(MatrixSequenceError::ShapeMismatch {
            expected: (2, 1),
            actual: (1, 2),
        })
    );
    Ok(())
}
