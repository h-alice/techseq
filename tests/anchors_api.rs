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

#![cfg(feature = "core")]

use techseq::{
    Anchor, AnchorBound, AnchorError, AnchorSequenceExt, AnchoredSequence, END_OF_SEQUENCE,
    NumericSequence, NumericSequenceExt, START_OF_SEQUENCE, Sequence, SequenceBoundary, TieBreak,
    VecSequence, argmax, argmax_with_tie, argmin, argmin_with_tie, max, max_anchor,
    max_anchor_with_tie, min, min_anchor, min_anchor_with_tie,
};

#[test]
fn primitive_extrema_preserve_original_order_and_precision() {
    macro_rules! primitives {
        ($($ty:ty),+ $(,)?) => {$(
            let values: [$ty; 3] = [3 as $ty, 1 as $ty, 3 as $ty];
            assert_eq!(argmin(&values), Some(1));
            assert_eq!(argmax(&values), Some(0));
            assert_eq!(argmax_with_tie(&values, TieBreak::Last), Some(2));
            assert_eq!(values.argmin(), argmin(&values));
            assert_eq!(values.argmax(), argmax(&values));
            assert_eq!(min(&values), Some(values[argmin(&values).unwrap()]));
            assert_eq!(max(&values), Some(values[argmax(&values).unwrap()]));
        )+};
    }
    primitives!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
    let a = 1_u128 << 100;
    assert_eq!(argmax(&[a, a + 1, a]), Some(1));
    assert_eq!(argmin(&[a + 1, a]), Some(1));
    assert_eq!(argmax(&[-(1_i128 << 100), -(1_i128 << 100) + 1]), Some(1));
    let empty: [f64; 0] = [];
    assert_eq!(argmin(&empty), None);
    assert_eq!(argmax_with_tie(&empty, TieBreak::Last), None);
    assert_eq!(TieBreak::default(), TieBreak::First);
}

#[test]
fn tie_and_nan_selection_matches_existing_value_reductions() {
    let values = [2, 1, 1, 2];
    assert_eq!(argmin_with_tie(&values, TieBreak::First), Some(1));
    assert_eq!(argmin_with_tie(&values, TieBreak::Last), Some(2));
    assert_eq!(values.argmin_with_tie(TieBreak::Last), Some(2));
    assert_eq!(values.argmax_with_tie(TieBreak::Last), Some(3));
    let zeros = [-0.0_f64, 0.0];
    assert_eq!(argmin(&zeros), Some(0));
    assert_eq!(argmax_with_tie(&zeros, TieBreak::Last), Some(1));
    assert!(min(&zeros).unwrap().is_sign_negative());
    assert!(max(&zeros).unwrap().is_sign_negative());
    let infinities = [f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY];
    assert_eq!(argmin(&infinities), Some(0));
    assert_eq!(argmax_with_tie(&infinities, TieBreak::Last), Some(2));
    let first_nan = f64::from_bits(0x7ff8_0000_0000_0012);
    let values = [1.0, first_nan, f64::INFINITY, f64::NAN];
    for tie in [TieBreak::First, TieBreak::Last] {
        assert_eq!(argmin_with_tie(&values, tie), Some(1));
        assert_eq!(argmax_with_tie(&values, tie), Some(1));
    }
    assert_eq!(min(&values).unwrap().to_bits(), first_nan.to_bits());
    assert_eq!(max(&values).unwrap().to_bits(), first_nan.to_bits());
    assert_eq!(argmin(&[f64::NAN, f64::NAN]), Some(0));
    assert_eq!(argmax(&[f64::NAN]), Some(0));
}

#[test]
fn anchor_helpers_and_public_paths_compose_with_windows() -> Result<(), AnchorError> {
    let values = NumericSequence::new(vec![4, 1, 1, 4]);
    let source: AnchoredSequence<'_, i32> = values.anchored();
    let a: Anchor<'_, i32> = min_anchor(&source).unwrap();
    let b = max_anchor_with_tie(&source, TieBreak::Last).unwrap();
    assert_eq!(source.subseq(a, b)?, &[1, 1, 4]);
    assert_eq!(a.position(), source.min_anchor().unwrap().position());
    assert_eq!(
        max_anchor(&source).unwrap().position(),
        source.max_anchor().unwrap().position()
    );
    assert_eq!(
        min_anchor_with_tie(&source, TieBreak::Last)
            .unwrap()
            .position(),
        2
    );
    assert_eq!(
        source
            .min_anchor_with_tie(TieBreak::Last)
            .unwrap()
            .position(),
        2
    );
    assert_eq!(
        b.position(),
        source
            .max_anchor_with_tie(TieBreak::Last)
            .unwrap()
            .position()
    );
    let boundary: AnchorBound<'_, i32> = SequenceBoundary::Start.into();
    assert_eq!(source.subseq(boundary, END_OF_SEQUENCE)?, values.as_slice());
    assert_eq!(source.subseq(START_OF_SEQUENCE, a)?.sum(), 5.0);
    let windows = values.window(3).unwrap();
    let positions: VecSequence<Option<usize>> = windows.apply(argmin);
    assert_eq!(positions.as_slice(), &[Some(1), Some(0)]);
    let window = windows.last().unwrap();
    let window_source = window.anchored();
    assert_eq!(window_source.min_anchor().unwrap().position(), 0);
    assert_eq!(window_source.min_anchor().unwrap().value(), &1);
    let other = values.clone();
    let other_source = other.anchored();
    assert!(!a.belongs_to(&other_source));
    assert_eq!(
        other_source.subseq(a, END_OF_SEQUENCE),
        Err(AnchorError::SourceMismatch)
    );
    let empty: [i32; 0] = [];
    let empty = empty.anchored();
    assert!(empty.min_anchor().is_none());
    assert!(empty.max_anchor_with_tie(TieBreak::Last).is_none());
    let nan_values = [1.0, f64::NAN, 4.0, f64::NAN];
    let nan_source = nan_values.anchored();
    assert_eq!(
        nan_source
            .min_anchor_with_tie(TieBreak::Last)
            .unwrap()
            .position(),
        1
    );
    assert!(nan_source.max_anchor().unwrap().value().is_nan());
    assert_eq!(techseq::core::numerical::argmin(&[2, 1]), Some(1));
    assert_eq!(techseq::core::anchor::START_OF_SEQUENCE, START_OF_SEQUENCE);
    Ok(())
}
