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

use techseq::core::numerical::{self, numerical_seq, statistics};
use techseq::{
    NumericSequence, NumericSequenceExt, Sequence, SequenceError, TimeSeries, UtcTimestamp,
    VecSequence,
};

/// Exercises each numerical addition through the public free-function and method paths.
#[test]
fn numerical_utilities_delegate_on_every_sequence_adapter() {
    fn check<S: Sequence<Element = i64> + ?Sized>(values: &S) {
        assert_eq!(values.exp(), techseq::exp(values));
        assert_eq!(values.quantile(0.25), techseq::quantile(values, 0.25));
        assert_eq!(values.median(), techseq::median(values));
        assert_eq!(values.mode(), techseq::mode(values));
        assert_eq!(
            values.mean_absolute_deviation(),
            techseq::mean_absolute_deviation(values)
        );
        assert_eq!(values.sma(3), techseq::sma(values, 3));
        assert_eq!(values.ema(3), techseq::ema(values, 3));
        assert_eq!(values.lag_diff(2), techseq::lag_diff(values, 2));
        assert_eq!(values.log_return(2), techseq::log_return(values, 2));
        assert_eq!(values.roc(2), techseq::roc(values, 2));
        assert_eq!(values.roi(), techseq::roi(values));
        assert_eq!(values.as_slice(), &[1, 2, 3, 8, 5]);
    }
    let array = [1_i64, 2, 3, 8, 5];
    check(&array);
    check(&&array);
    check(&array.as_slice());
    check(&array.to_vec());
    check(&VecSequence::new(array.to_vec()));
    check(&NumericSequence::new(array.to_vec()));
}

/// Checks module re-exports and nested borrowed-window usage from an external crate.
#[test]
fn utility_exports_and_borrowed_compositions_work() {
    let values = NumericSequence::new(vec![1, 2, 3, 8, 5]);
    assert_eq!(numerical::exp(&[0]).as_slice(), &[1.0]);
    assert_eq!(numerical::quantile(&values, 0.5), Ok(Some(3.0)));
    assert_eq!(numerical::median(&values), Some(3.0));
    assert_eq!(numerical::mode(&[1, 1, 2]).as_slice(), &[1]);
    assert_eq!(numerical::mean_absolute_deviation(&[1, 2, 3, 4]), Some(1.0));
    assert_eq!(numerical::sma(&values, 3).unwrap().len(), 3);
    assert_eq!(
        numerical::ema(&values, 3).unwrap().as_slice(),
        &[2.0, 5.0, 5.0]
    );
    assert_eq!(
        numerical::lag_diff(&values, 2).unwrap().as_slice(),
        &[2.0, 6.0, 2.0]
    );
    assert_eq!(numerical::log_return(&values, 2).unwrap().len(), 3);
    assert_eq!(numerical::roc(&values, 2).unwrap().len(), 3);
    assert_eq!(numerical::roi(&values).len(), 5);
    assert_eq!(statistics::median(&values), Some(3.0));
    let medians = values.window(3).unwrap().apply(|window| window.median());
    assert_eq!(medians.as_slice(), &[Some(2.0), Some(3.0), Some(5.0)]);
    let averages = values
        .window(4)
        .unwrap()
        .apply(|window| window.sma(3).unwrap());
    assert_eq!(averages.first().unwrap().as_slice(), &[2.0, 13.0 / 3.0]);
    assert!(values.log_return(1).unwrap().exp().mean().is_some());
}

/// Ensures the technical extension applies to numeric storage and borrowed windows.
#[cfg(feature = "technical")]
#[test]
fn cmo_is_exposed_separately_and_composes_with_windows() {
    use techseq::technical;
    use techseq::{TechnicalSequenceExt, cmo};

    let prices = NumericSequence::new(vec![1, 2, 4, 3, 5]);
    assert_eq!(prices.cmo(3).unwrap().as_slice(), &[50.0, 60.0]);
    assert_eq!(technical::cmo(&prices, 3), cmo(&prices, 3));
    assert_eq!(VecSequence::new(vec![1, 2, 4, 3, 5]).cmo(3), prices.cmo(3));
    assert_eq!([1, 2, 4, 3, 5].cmo(3), prices.cmo(3));
    let output = prices
        .window(4)
        .unwrap()
        .apply(|window| window.cmo(3).unwrap());
    assert_eq!(output.get(0).unwrap().as_slice(), &[50.0]);
    assert_eq!(output.get(1).unwrap().as_slice(), &[60.0]);
    assert_eq!(prices.as_slice(), &[1, 2, 4, 3, 5]);
}

/// Demonstrates the scalar return compositions cited in the reference checklist.
#[test]
fn endpoint_returns_and_sma_changes_are_available_by_composition() {
    let prices = [100, 120, 130, 150];
    let latest_return = prices.roc(2).unwrap().last().copied().unwrap();
    assert!((latest_return - 0.25).abs() < 1e-12);
    let averages = prices.sma(2).unwrap();
    let latest_sma_change = averages.roc(1).unwrap().last().copied().unwrap();
    assert!((latest_sma_change - 0.12).abs() < 1e-12);
    // An older observation's change can be selected without inventing timestamps.
    let offset_change = averages.roc(1).unwrap().get(0).copied().unwrap();
    assert!((offset_change - (125.0 / 110.0 - 1.0)).abs() < 1e-12);
}

#[test]
fn timed_statistics_match_numerical_kernels_and_keep_exact_endpoints()
-> Result<(), Box<dyn std::error::Error>> {
    let times = [(1, 22), (1, 700), (9, 13), (31, 0), (90, 700)]
        .map(|(seconds, nanos)| UtcTimestamp::from_timestamp(seconds, nanos).unwrap());
    let prices = [1_u32, 2, 3, 8, 5];
    let closes = TimeSeries::from_columns(times, prices)?;

    let check = |actual: &TimeSeries<f64>, start, expected: VecSequence<f64>| {
        assert_eq!(actual.timestamps().as_slice(), &times[start..]);
        assert_eq!(actual.values().as_slice(), expected.as_slice());
    };
    let sma = closes.sma(3)?;
    let ema = closes.ema(3)?;
    check(&sma, 2, statistics::sma(&prices, 3)?);
    check(&ema, 2, statistics::ema(&prices, 3)?);
    assert_eq!(sma.values().as_slice(), &[2.0, 13.0 / 3.0, 16.0 / 3.0]);
    assert_eq!(ema.values().as_slice(), &[2.0, 5.0, 5.0]);
    check(&ema.roc(1)?, 3, statistics::roc(&[2.0, 5.0, 5.0], 1)?);

    check(&closes.diff(), 1, statistics::diff(&prices));
    check(&closes.nth_diff(2), 2, statistics::nth_diff(&prices, 2));
    check(&closes.lag_diff(2)?, 2, statistics::lag_diff(&prices, 2)?);
    check(
        &closes.log_return(2)?,
        2,
        statistics::log_return(&prices, 2)?,
    );
    check(&closes.roc(2)?, 2, statistics::roc(&prices, 2)?);
    check(&closes.roi(), 0, statistics::roi(&prices));
    assert_ne!(closes.nth_diff(2), closes.lag_diff(2)?);

    assert_eq!(closes.timestamps().as_slice(), &times);
    assert_eq!(closes.values().as_slice(), &prices);
    Ok(())
}

#[test]
fn timed_statistics_validate_lookbacks_and_handle_short_histories()
-> Result<(), Box<dyn std::error::Error>> {
    fn check_invalid(source: &TimeSeries<i32>, lookback: impl TryInto<usize> + Copy) {
        for result in [
            source.sma(lookback),
            source.ema(lookback),
            source.lag_diff(lookback),
            source.log_return(lookback),
            source.roc(lookback),
        ] {
            assert_eq!(result, Err(SequenceError::InvalidPeriod));
        }
    }

    let times = [1, 9].map(|s| UtcTimestamp::from_timestamp_secs(s).unwrap());
    let closes = TimeSeries::from_columns(times, [2, 6])?;
    let empty = TimeSeries::<i32>::try_new(Vec::new())?;
    for series in [&closes, &empty] {
        check_invalid(series, 0);
        check_invalid(series, -1);
        check_invalid(series, u128::MAX);

        for lookback in [series.len() + 1, usize::MAX] {
            assert!(series.sma(lookback)?.is_empty());
            assert!(series.ema(lookback)?.is_empty());
            assert!(series.lag_diff(lookback)?.is_empty());
            assert!(series.log_return(lookback)?.is_empty());
            assert!(series.roc(lookback)?.is_empty());
            assert!(series.nth_diff(lookback).is_empty());
        }
    }

    let converted = closes.nth_diff(0);
    assert_eq!(converted.timestamps().as_slice(), &times);
    assert_eq!(converted.values().as_slice(), &[2.0, 6.0]);
    assert_eq!(closes.sma(1)?, converted);
    assert_eq!(closes.ema(1)?, converted);
    assert_eq!(closes.sma(2)?, closes.with_values_at(1, [4.0])?);
    assert_eq!(closes.ema(2)?, closes.with_values_at(1, [4.0])?);
    assert!(closes.lag_diff(2)?.is_empty());
    assert!(closes.log_return(2)?.is_empty());
    assert!(closes.roc(2)?.is_empty());
    assert!(closes.nth_diff(2).is_empty());
    assert!(empty.diff().is_empty());
    assert!(empty.nth_diff(0).is_empty());
    assert!(empty.roi().is_empty());
    Ok(())
}

#[test]
fn timed_statistics_preserve_nonfinite_kernel_results() -> Result<(), Box<dyn std::error::Error>> {
    let prices = [1.0, f64::NAN, 3.0, 5.0, f64::INFINITY, 0.0, -1.0];
    let times = [1, 2, 9, 30, 31, 42, 81]
        .map(|seconds| UtcTimestamp::from_timestamp(seconds, 123).unwrap());
    let closes = TimeSeries::from_columns(times, prices)?;

    for (actual, start, expected) in [
        (closes.sma(2)?, 1, statistics::sma(&prices, 2)?),
        (closes.ema(2)?, 1, statistics::ema(&prices, 2)?),
        (closes.diff(), 1, statistics::diff(&prices)),
        (closes.nth_diff(2), 2, statistics::nth_diff(&prices, 2)),
        (closes.lag_diff(1)?, 1, statistics::lag_diff(&prices, 1)?),
        (
            closes.log_return(1)?,
            1,
            statistics::log_return(&prices, 1)?,
        ),
        (closes.roc(1)?, 1, statistics::roc(&prices, 1)?),
        (closes.roi(), 0, statistics::roi(&prices)),
    ] {
        assert_eq!(actual.timestamps().as_slice(), &times[start..]);
        assert_eq!(actual.len(), expected.len());
        for (row, expected) in actual.iter().zip(expected) {
            if expected.is_nan() {
                assert!(row.value.is_nan());
            } else {
                assert_eq!(row.value, expected);
            }
        }
    }
    Ok(())
}

/// Preserves the existing root and numerical-module import paths after the split.
#[test]
fn original_import_paths_remain_compatible() {
    let values = numerical_seq::NumericSequence::new(vec![1_i32, 2, 3]);
    assert_eq!(techseq::sum(&values), 6.0);
    assert_eq!(numerical::sum(&values), 6.0);
    assert_eq!(statistics::sum(&values), 6.0);
    assert_eq!(numerical::mean(&values), Some(2.0));
    assert_eq!(numerical::min(&values), Some(1));
    assert_eq!(numerical::max(&values), Some(3));
    let same_type: numerical::NumericSequence<i32> = values;
    assert_eq!(same_type.mean(), Some(2.0));
}

/// Exercises every newly exported free function from an external caller.
#[test]
fn new_statistics_are_exposed_at_the_root_and_numerical_module() {
    let values = NumericSequence::new(vec![1, 2, 3]);
    assert_eq!(techseq::moment(&values, 2), Some(14.0 / 3.0));
    assert_eq!(numerical::moment(&values, 2), Some(14.0 / 3.0));
    assert_eq!(techseq::central_moment(&values, 2), Some(2.0 / 3.0));
    assert_eq!(numerical::central_moment(&values, 2), Some(2.0 / 3.0));
    assert_eq!(techseq::var(&values), Some(2.0 / 3.0));
    assert_eq!(numerical::var(&values), Some(2.0 / 3.0));
    assert!((techseq::sd(&values).unwrap() - 0.816496580927726).abs() < 1e-12);
    assert!((numerical::sd(&values).unwrap() - 0.816496580927726).abs() < 1e-12);
    assert_eq!(techseq::diff(&values).as_slice(), &[1.0, 1.0]);
    assert_eq!(numerical::diff(&values).as_slice(), &[1.0, 1.0]);
    assert_eq!(techseq::nth_diff(&values, 2).as_slice(), &[0.0]);
    assert_eq!(numerical::nth_diff(&values, 2).as_slice(), &[0.0]);
    assert_eq!(techseq::ln(&values).first(), Some(&0.0));
    assert_eq!(numerical::ln(&values).first(), Some(&0.0));
    assert_eq!(techseq::log(&values, 2.0).unwrap().first(), Some(&0.0));
    assert_eq!(numerical::log(&values, 2.0).unwrap().first(), Some(&0.0));
    assert_eq!(
        statistics::log(&values, 1.0),
        Err(techseq::StatisticsError::InvalidLogBase)
    );
    assert_eq!(
        statistics::log(&values, f64::NAN),
        Err(numerical::StatisticsError::InvalidLogBase)
    );
}

/// Demonstrates handwritten analysis steps on borrowed windows and generic outputs.
#[test]
fn public_statistics_compose_without_numeric_wrapper_reconstruction() {
    let prices = VecSequence::new(vec![1_i32, 2, 4, 8]);
    let returns: VecSequence<f64> = prices.ln().diff();
    assert_eq!(returns.len(), 3);
    assert!((returns.mean().unwrap() - std::f64::consts::LN_2).abs() < 1e-12);
    assert!(returns.var().unwrap() < 1e-24);
    let rolling = prices
        .window(3)
        .unwrap()
        .apply(|window| window.central_moment(2));
    assert_eq!(rolling.len(), 2);
    assert!((rolling.first().unwrap().unwrap() - 14.0 / 9.0).abs() < 1e-12);
    assert!((rolling.last().unwrap().unwrap() - 56.0 / 9.0).abs() < 1e-12);
    assert_eq!(prices.as_slice(), &[1, 2, 4, 8]);
}
