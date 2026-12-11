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
    MultiPoint, MultiSequenceError, MultiSequenceExt, NumericSequence, Sequence, VecSequence, zip,
    zip_as,
};

#[cfg(feature = "technical")]
use techseq::{BollingerPoint, BollingerSequence};

/// Defines a downstream point with arbitrary heterogeneous fields and no Clone.
struct Point {
    x: i32,
    label: String,
}

impl MultiPoint for Point {
    type Fields = (i32, String);
    fn into_fields(self) -> Self::Fields {
        (self.x, self.label)
    }
    fn from_fields((x, label): Self::Fields) -> Self {
        Self { x, label }
    }
}

/// Checks that custom modules need only the point mapping to use generic foundations.
#[test]
fn downstream_points_use_typed_columns_without_clone() {
    let rows: VecSequence<Point> =
        zip_as(([1, 2], vec!["one".to_string(), "two".to_string()])).unwrap();
    let (numbers, labels) = rows.unzip();
    assert_eq!(numbers.as_slice(), &[1, 2]);
    assert_eq!(labels.as_slice(), &["one", "two"]);
    let rows: VecSequence<Point> = zip_as((numbers, labels)).unwrap();
    assert_eq!(rows.first().unwrap().x, 1);
    assert_eq!(rows.last().unwrap().label, "two");
    assert_eq!(zip(([1], [true])).unwrap().first(), Some(&(1, true)));
    let error = zip(([1, 2], [true])).unwrap_err();
    assert_eq!(
        error,
        MultiSequenceError::LengthMismatch {
            column: 1,
            expected: 2,
            actual: 1
        }
    );
    let tuples = zip((NumericSequence::new(vec![1.0, 2.0]), [true, false])).unwrap();
    assert_eq!(tuples.unzip().0.as_slice(), &[1.0, 2.0]);
}

/// Verifies root and module exports plus the database-row conversion convenience.
#[cfg(feature = "technical")]
#[test]
fn public_paths_and_database_roundtrip_work() {
    use techseq::{core::multiple_seq, technical::bollinger};
    let rows = vec![(3.0, 2.0, 1.0), (4.0, 3.0, 2.0)];
    let bands: bollinger::BollingerSequence = rows.clone().into();
    let cloned: BollingerSequence = multiple_seq::zip_as(bands.unzip_cloned()).unwrap();
    let output: Vec<(f64, f64, f64)> = cloned.into();
    assert_eq!(output, rows);
    assert_eq!(bands.first().unwrap().into_fields(), (3.0, 2.0, 1.0));
    let (upper, middle, lower) = bands.unzip();
    let bands = zip_as::<BollingerPoint, _>((upper, middle, lower)).unwrap();
    assert_eq!(bands.len(), 2);
}

/// Checks generic window/map/filter composition over named point rows.
#[cfg(feature = "technical")]
#[test]
fn point_sequences_retain_the_sequence_contract() {
    let bands: BollingerSequence = vec![(3.0, 2.0, 1.0), (4.0, 3.0, 2.0)].into();
    assert_eq!(bands.apply(|point| point.middle).as_slice(), &[2.0, 3.0]);
    assert_eq!(bands.filter(|point| point.upper > 3.0).len(), 1);
    let windows = bands
        .window(1)
        .unwrap()
        .apply(|window| window.unzip_cloned());
    assert_eq!(windows.first().unwrap().0.as_slice(), &[3.0]);
    assert_eq!(windows.last().unwrap().2.as_slice(), &[2.0]);
}
