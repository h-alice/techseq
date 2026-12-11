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

#![cfg(feature = "technical")]

use techseq::{
    BollingerPoint, BollingerSequence, EnvelopePoint, EnvelopeSequence, MultiSequenceExt,
    NumericSequence, NumericSequenceExt, Sequence, TechnicalError, TechnicalSequenceExt,
    VecSequence, bollinger_bands, percentage_envelopes, technical, zip_as,
};

/// Exercises both free functions and extension methods through each numeric adapter.
#[test]
fn band_indicators_support_numeric_containers_and_borrowed_windows() {
    fn check<S: Sequence<Element = i32> + ?Sized>(values: &S) {
        assert_eq!(
            values.bollinger_bands(2, 2.0),
            bollinger_bands(values, 2, 2.0)
        );
        assert_eq!(
            values.percentage_envelopes(2, 10.0),
            percentage_envelopes(values, 2, 10.0)
        );
        assert_eq!(
            values
                .bollinger_bands(2, 2.0)
                .unwrap()
                .first()
                .unwrap()
                .middle,
            2.0
        );
        assert_eq!(values.as_slice(), &[1, 3, 5]);
    }
    let source = [1, 3, 5];
    check(&source);
    check(&&source);
    check(&source.as_slice());
    check(&source.to_vec());
    check(&VecSequence::new(source.to_vec()));
    check(&NumericSequence::new(source.to_vec()));
    let nested = source
        .window(2)
        .unwrap()
        .apply(|window| window.bollinger_bands(2, 2.0).unwrap());
    assert_eq!(nested.first().unwrap().first().unwrap().upper, 4.0);
    assert_eq!(nested.last().unwrap().first().unwrap().upper, 6.0);
    let nested = source
        .window(2)
        .unwrap()
        .apply(|window| window.percentage_envelopes(2, 10.0).unwrap());
    assert_eq!(nested.first().unwrap().first().unwrap().middle, 2.0);
}

/// Verifies the new technical namespace, nested module exports, and tuple ordering.
#[test]
fn root_technical_paths_and_named_outputs_are_public() {
    let bands: BollingerSequence =
        technical::bollinger::bollinger_bands(&[1, 3, 5], 2, 2.0).unwrap();
    assert_eq!(
        bands,
        technical::bollinger_bands(&[1, 3, 5], 2, 2.0).unwrap()
    );
    let envelopes: EnvelopeSequence =
        technical::envelopes::percentage_envelopes(&[1, 3, 5], 2, 10.0).unwrap();
    assert_eq!(
        envelopes,
        technical::percentage_envelopes(&[1, 3, 5], 2, 10.0).unwrap()
    );
    let _: technical::BollingerPoint = *bands.first().unwrap();
    let _: technical::EnvelopePoint = *envelopes.first().unwrap();
    let _: technical::TechnicalError = TechnicalError::InvalidPercentage;
    let (upper, middle, lower) = bands.unzip_cloned();
    assert_eq!(upper.as_slice(), &[4.0, 6.0]);
    assert_eq!(middle.as_slice(), &[2.0, 4.0]);
    assert_eq!(lower.as_slice(), &[0.0, 2.0]);
    assert_eq!(
        zip_as::<BollingerPoint, _>((upper, middle, lower)).unwrap(),
        bands
    );
    let tuples: Vec<(f64, f64, f64)> = envelopes.clone().into();
    let recovered: EnvelopeSequence = tuples.into();
    assert_eq!(recovered, envelopes);
    let (upper, middle, lower) = envelopes.unzip();
    assert_eq!(
        zip_as::<EnvelopePoint, _>((upper, middle, lower)).unwrap(),
        recovered
    );
}

/// Uses numerical and technical actions on columns extracted from a multi-series result.
#[test]
fn output_columns_can_feed_further_analysis_without_slices() {
    let bands = [1, 3, 5, 7].bollinger_bands(2, 2.0).unwrap();
    let (upper, middle, lower) = bands.unzip();
    assert_eq!(upper.mean(), Some(6.0));
    assert_eq!(lower.sma(2).unwrap().as_slice(), &[1.0, 3.0]);
    assert_eq!(middle.cmo(2).unwrap().as_slice(), &[100.0]);
    let envelopes = middle.percentage_envelopes(1, 10.0).unwrap();
    assert_eq!(envelopes.unzip().1.as_slice(), &[2.0, 4.0, 6.0]);
}
