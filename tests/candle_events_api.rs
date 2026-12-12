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
#![allow(clippy::unwrap_used)]

use techseq::*;

fn clock(values: &[i64]) -> Vec<UtcTimestamp> {
    values
        .iter()
        .map(|&s| UtcTimestamp::from_timestamp(s, 123).unwrap())
        .collect()
}

#[cfg(feature = "technical")]
#[test]
fn macd_keeps_only_shared_endpoints_and_validates_signal() -> Result<(), TechnicalError> {
    use CenterModel::{Ema, Sma};
    let x = [1, 3, 2, 8, 2];
    let (signal, dif) = macd_line(&x, 1, 2, 2, Sma, Sma, Sma)?;
    assert_eq!(signal.as_slice(), &[0.25, 1.25, 0.0]);
    assert_eq!(dif.as_slice(), &[-0.5, 3.0, -3.0]);
    assert_eq!(x.macd_line(1, 2, 2, Sma, Sma, Sma)?, (signal, dif));
    let (signal, dif) = technical::oscillators::macd_line(&x, 1, 2, 1, Sma, Sma, Ema)?;
    assert_eq!(signal, dif);
    assert_eq!(dif.as_slice(), &[1.0, -0.5, 3.0, -3.0]);
    let (signal, dif) = macd_line(&x, 1, 2, usize::MAX, Sma, Sma, Ema)?;
    assert!(signal.is_empty() && dif.is_empty());
    let empty: [i32; 0] = [];
    assert_eq!(
        macd_line(&empty, 2, 1, 0, Sma, Sma, Ema),
        Err(SequenceError::InvalidPeriod.into())
    );
    let (signal, dif) = macd_line(&[1.0, 3.0, f64::NAN, 5.0, 7.0, 9.0], 1, 2, 2, Sma, Sma, Ema)?;
    assert!(signal.iter().all(|x| x.is_nan()));
    assert_eq!(dif.as_slice()[2..], [1.0, 1.0]);
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn ulcer_resets_each_window_and_can_drive_mcginley_spreads()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(ulcer_index(&[1, 2, 2]), Some(0.0));
    assert_eq!(ulcer_index(&[100, 50, 25]), Some((8125.0_f64 / 3.0).sqrt()));
    assert_eq!(
        ulcer_index(&[100, 50, 100]),
        Some((2500.0_f64 / 3.0).sqrt())
    );
    let prices = [100, 50, 75];
    assert_eq!(
        prices.rolling_ulcer_index(2)?.as_slice(),
        &[1250.0_f64.sqrt(), 0.0]
    );
    assert_eq!(ulcer_index(&[] as &[i32; 0]), None);
    assert_eq!(ulcer_index(&[3]), Some(0.0));
    assert!(ulcer_index(&[0]).unwrap().is_nan());
    assert_eq!(ulcer_index(&[-2, -4]), Some(5000.0_f64.sqrt()));
    assert!(ulcer_index(&[1.0, f64::NAN, 3.0]).unwrap().is_nan());
    assert!(ulcer_index(&[f64::INFINITY]).unwrap().is_nan());
    assert_eq!(
        rolling_ulcer_index(&[1], -1),
        Err(SequenceError::InvalidPeriod)
    );
    assert!(rolling_ulcer_index(&prices, usize::MAX)?.is_empty());
    let bands = prices.mcginley_bands_with_spread(2, 1.0, |w| ulcer_index(&w).unwrap())?;
    assert_eq!(bands.first().unwrap().upper, 75.0 + 1250.0_f64.sqrt());
    assert_eq!(bands.last().unwrap().upper, bands.last().unwrap().middle);
    let cci = prices.mcginley_cci_with_spread(2, 1.0, |w| ulcer_index(&w).unwrap())?;
    assert_eq!(cci.last().unwrap().cci, 0.0);
    Ok(())
}

#[test]
fn time_construction_and_projection_preserve_order_precision_and_types()
-> Result<(), Box<dyn std::error::Error>> {
    let dates = clock(&[1, 4, 11]);
    let source = TimeSeries::from_columns(dates.clone(), [1, 2, 3])?;
    assert_eq!(source.timestamps().as_slice(), dates);
    assert_eq!(source.values().as_slice(), &[1, 2, 3]);
    assert_eq!(
        source.map_values(|x| x.to_string()).last().unwrap().value,
        "3"
    );
    assert_eq!(
        source.filter_values(|x| x % 2 != 0).timestamps().as_slice(),
        &[dates[0], dates[2]]
    );
    assert_eq!(
        source.with_values_at(1, [7, 8])?.timestamps().as_slice(),
        &dates[1..]
    );
    assert!(source.with_values_at(3, [] as [i32; 0])?.is_empty());
    assert!(matches!(
        source.with_values_at(usize::MAX, [1]),
        Err(TimeError::ResultRange { .. })
    ));
    assert_eq!(
        TimeSeries::from_columns([dates[0], dates[0]], [1, 2]),
        Err(TimeError::NonIncreasingTimestamp { index: 1 })
    );
    assert_eq!(
        TimeSeries::from_columns([dates[1], dates[0]], [1, 2]),
        Err(TimeError::NonIncreasingTimestamp { index: 1 })
    );
    let other = TimeSeries::from_columns(clock(&[1, 5, 11]), [10, 20, 30])?;
    assert_eq!(
        source.zip_exact(&other),
        Err(TimeError::ClockMismatch { index: 1 })
    );
    assert_eq!(
        source
            .zip_exact(&source.map_values(|x| x % 2 == 0))?
            .as_slice()[1]
            .value,
        (2, true)
    );
    let high = source.map_values(|x| x + 2);
    let low = source.map_values(|x| x - 2);
    let volume = source.map_values(|_| 20_u16);
    let candles = CandleSeries::from_columns(&source, &high, &low, &source, &volume)?;
    assert_eq!(candles.close_sequence(), source);
    assert_eq!(candles.volume_sequence(), volume);
    assert_eq!(candles.low_sequence().first().unwrap().value, -1);
    assert_eq!(
        CandleSeries::from_columns(&source, &other, &low, &source, &volume),
        Err(CandleError::Time(TimeError::ClockMismatch { index: 1 }))
    );
    assert_eq!(
        Candle::try_new(dates[0], 1, 4, 2, 3, 20_u64),
        Err(CandleError::PriceOutsideRange { field: "open" })
    );
    assert_eq!(
        Candle::try_new(dates[0], 2, 4, 2, 3, -1),
        Err(CandleError::NegativeVolume)
    );
    assert_eq!(
        Candle::try_new(dates[0], 2, 4, 2, 3, f64::NAN),
        Err(CandleError::NonFiniteField { field: "volume" })
    );
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn bars_follow_independent_range_and_flow_fixtures() -> Result<(), TechnicalError> {
    let h = [10, 15, 13, 14];
    let l = [8, 13, 10, 12];
    let c = [9, 14, 12, 13];
    assert_eq!(true_range(&h, &l, &c)?.as_slice(), &[2.0, 6.0, 4.0, 2.0]);
    assert_eq!(atr(&h, &l, &c, 2)?.as_slice(), &[4.0, 4.0, 3.0]);
    assert_eq!(
        atr_percent(&h, &l, &c, 2)?.first(),
        Some(&(100.0 * (4.0 / 14.0)))
    );
    let channels = donchian_channels(&h, &l, 2)?;
    assert_eq!(channels.first().unwrap().into_fields(), (15.0, 11.5, 8.0));
    assert_eq!(
        williams_percent_r(&[10, 12], &[2, 4], &[6, 7], 2)?.as_slice(),
        &[-50.0]
    );
    assert!(
        internal_bar_strength(&[0], &[0], &[0])?
            .first()
            .unwrap()
            .is_nan()
    );
    assert_eq!(internal_bar_strength(&h, &l, &c)?.first(), Some(&0.5));
    let bands = keltner_channels(&h, &l, &c, 1, 2, 2.0)?;
    assert_eq!(bands.first().unwrap().into_fields(), (22.0, 14.0, 6.0));
    let cloud = ichimoku_cloud(&h, &l, &c, 1, 2, 3, 5)?;
    assert_eq!(cloud.shifts, [0, 0, 5, 5, -5]);
    assert_eq!(
        cloud.rows.first().unwrap().into_fields(),
        (11.5, 12.5, 12.0, 11.5, 12.0)
    );
    let ad = accumulation_distribution(&[5, 5, 3], &[1, 1, 3], &[5, 1, 3], &[8, 3, 200], 1.0)?;
    assert_eq!(ad.as_slice(), &[9.0, 6.0, 6.0]);
    let chaikin = chaikin_oscillator(&[5, 5], &[1, 1], &[5, 5], &[8, 4], 0.0, 1, 2)?;
    assert_eq!(chaikin.as_slice(), &[2.0]);
    let rvi = relative_vigor(
        &[2, 3, 1, 4],
        &[6; 4],
        &[0; 4],
        &[3, 6, 5, 3],
        1,
        CenterModel::Sma,
    )?;
    assert_eq!(rvi.as_slice(), &[14.0 / 36.0]);
    let dmi = directional_movement(&[2, 3, 4, 5, 6], &[1, 2, 3, 4, 5], &[2, 3, 4, 5, 6], 2)?;
    assert_eq!(dmi.len(), 1);
    assert_eq!(
        dmi.first().unwrap().into_fields(),
        (100.0, 0.0, 100.0, 100.0)
    );
    assert_eq!(
        directional_movement(&[2; 5], &[2; 5], &[2; 5], 2)?
            .first()
            .unwrap()
            .into_fields(),
        (0.0, 0.0, 0.0, 0.0)
    );
    assert!(directional_movement(&h, &l, &c, usize::MAX)?.is_empty());
    assert!(true_range(&[0.0, f64::NAN, 2.0], &[0, 1, 1], &[0, 1, 2])?.as_slice()[1].is_nan());
    assert!(matches!(
        atr(&[2], &[1], &[1, 2], 99),
        Err(TechnicalError::Columns(_))
    ));
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn recurrence_reversals_and_direction_seed_use_expected_bars() -> Result<(), TechnicalError> {
    let fields = [10, 20, 5];
    let low = [8, 18, 3];
    let close = [9, 19, 4];
    let trend = supertrend(&fields, &low, &close, 1, 1.0)?;
    let rows = trend.as_slice();
    assert_eq!(
        rows[0].into_fields(),
        (11.0, TrendDirection::Down, 11.0, 7.0)
    );
    assert_eq!(rows[1].into_fields(), (8.0, TrendDirection::Up, 11.0, 8.0));
    assert_eq!(
        rows[2].into_fields(),
        (20.0, TrendDirection::Down, 20.0, 8.0)
    );
    let config = ParabolicSarConfig {
        direction: TrendDirection::Up,
        start: 0.02,
        step: 0.02,
        cap: 0.2,
    };
    let mut state = ParabolicSarState::seed((5.0, 2.0), (6.0, 3.0), config)?;
    let batch = parabolic_sar(&[5, 6, 7, 5], &[2, 3, 4, 1], config)?;
    assert_eq!(state.point(), batch.as_slice()[0]);
    assert_eq!(state.step(7.0, 4.0)?, batch.as_slice()[1]);
    assert_eq!(state.point().acceleration, 0.04);
    assert_eq!(
        state.step(5.0, 1.0)?.into_fields(),
        (7.0, TrendDirection::Down, 1.0, 0.02)
    );
    let snapshot = state;
    assert!(state.step(f64::NAN, 1.0).is_err());
    assert_eq!(state, snapshot);
    // Endpoint rise seeds long despite the middle bar. A wider following ATR cannot loosen the stop.
    let stops = volatility_system(
        &[11, 9, 13, 110, 6],
        &[9, 7, 11, 11, 4],
        &[10, 8, 12, 12, 5],
        3,
        1.0,
    )?;
    assert_eq!(stops.as_slice()[0].direction, TrendDirection::Up);
    assert_eq!(stops.as_slice()[0].stop, stops.as_slice()[1].stop);
    assert_eq!(stops.as_slice()[2].direction, TrendDirection::Down);
    assert!(matches!(
        supertrend(&[f64::MAX], &[-f64::MAX], &[0], 1, 1.0),
        Err(TechnicalError::NonFiniteCalculation { index: 0 })
    ));
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn dated_bar_outputs_keep_irregular_source_endpoints() -> Result<(), Box<dyn std::error::Error>> {
    let dates = clock(&[1, 5, 6, 19, 31, 100]);
    let candles = CandleSeries::try_new(
        dates
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let p = i as i32;
                Candle::try_new(t, p, p + 3, p - 1, p + 2, 100_u64)
            })
            .collect::<Result<_, _>>()?,
    )?;
    macro_rules! starts {
        ($output:expr, $index:expr) => {
            assert_eq!($output?.timestamps().as_slice(), &dates[$index..])
        };
    }
    starts!(candles.true_range(), 0);
    starts!(candles.internal_bar_strength(), 0);
    starts!(candles.accumulation_distribution(0.0), 0);
    starts!(candles.atr(3), 2);
    starts!(candles.atr_percent(3), 2);
    starts!(candles.chaikin_oscillator(0.0, 2, 4), 3);
    starts!(candles.keltner_channels(4, 2, 1.0), 3);
    starts!(candles.donchian_channels(2), 1);
    starts!(candles.aroon(2), 1);
    starts!(candles.stochastic(2), 1);
    starts!(candles.williams_percent_r(2), 1);
    starts!(candles.supertrend(3, 2.0), 2);
    starts!(candles.relative_vigor(2, CenterModel::Sma), 4);
    starts!(candles.directional_movement(2), 4);
    starts!(candles.volatility_system(2, 2.0), 1);
    let cloud = candles.ichimoku_cloud(1, 2, 3, 20)?;
    assert_eq!(cloud.rows.timestamps().as_slice(), &dates[2..]);
    assert_eq!(cloud.shifts, [0, 0, 20, 20, -20]);
    assert!(candles.directional_movement(usize::MAX)?.is_empty());
    assert!(
        candles
            .relative_vigor(usize::MAX, CenterModel::Sma)?
            .is_empty()
    );
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn extrema_and_crossings_have_distinct_observation_and_confirmation_indices()
-> Result<(), EventError> {
    let values = [1.0, 5.0, 5.0, 1.0, 4.0, 1.0, f64::NAN, 9.0, 1.0];
    let left = values.anchored();
    let prefix = &values[..4];
    let short = prefix.anchored();
    let peaks_before = peaks(&short, 1, 3)?;
    let peaks_after = peaks(&left, 1, 3)?;
    assert_eq!(peaks_before.len(), 1);
    assert_eq!(peaks_after.len(), 1);
    assert_eq!(peaks_after.first().unwrap().observation.position(), 2);
    assert_eq!(
        peaks_after
            .first()
            .unwrap()
            .confirmation
            .unwrap()
            .position(),
        3
    );
    assert!(peaks_after.first().unwrap().observation.belongs_to(&left));
    assert_eq!(
        valleys(&left, 1, 0)?
            .first()
            .unwrap()
            .observation
            .position(),
        3
    );
    assert!(peaks(&left, usize::MAX, 0)?.is_empty());
    assert_eq!(days_since_high(&[2, 5, 1, 5, 3], 0), Some(1));
    assert_eq!(days_since_high(&[f64::NAN, 1.0], 0), None);
    let left = [1.0, 2.0, 2.0, 3.0, 2.0, 3.0, f64::NAN, 1.0, 2.0, 3.0].anchored();
    let right = [2.0; 10].anchored();
    let result = crossings(&left, &right)?;
    assert_eq!(result.len(), 2);
    assert_eq!(result.as_slice()[0].before.0.position(), 0);
    assert_eq!(result.as_slice()[0].confirmation.0.position(), 3);
    assert_eq!(result.as_slice()[1].before.0.position(), 7);
    assert_eq!(result.as_slice()[1].confirmation.0.position(), 9);
    assert!(result.as_slice()[0].confirmation.1.belongs_to(&right));
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn zigzag_contractions_and_endpoint_segments_are_stable() -> Result<(), EventError> {
    let x = [100, 120, 120, 96, 115, 90, 117];
    let scope = x.anchored();
    let short_slice = &x[..5];
    let short = short_slice.anchored();
    let events = zigzag_pivots(&scope, 0.1)?;
    assert_eq!(events.first().unwrap().observation.position(), 2);
    assert_eq!(events.first().unwrap().confirmation.unwrap().position(), 3);
    assert!(events.last().unwrap().confirmation.is_none());
    let before = trend_segments(&short, 0.1)?;
    let after = trend_segments(&scope, 0.1)?;
    let old = before.first().unwrap();
    let new = after.first().unwrap();
    assert_eq!(
        (
            old.start.position(),
            old.end.position(),
            old.confirmation.position()
        ),
        (2, 3, 4)
    );
    assert_eq!((old.change, old.slope), (new.change, new.slope));
    assert_eq!(old.slope, -24.0);
    let provisional = detect_contractions(&short, 0.1, 0, true)?;
    assert_eq!(provisional.contractions.len(), 1);
    assert_eq!(provisional.contractions.first().unwrap().depth, 0.2);
    let prefix = &x[..4];
    let before_low_confirmed = prefix.anchored();
    assert_eq!(
        detect_contractions(&before_low_confirmed, 0.1, 0, true)?
            .contractions
            .len(),
        1
    );
    assert!(
        detect_contractions(&before_low_confirmed, 0.1, 0, false)?
            .contractions
            .is_empty()
    );
    assert!(
        detect_contractions(&scope, 0.1, 1, true)?
            .contractions
            .is_empty()
    );
    assert!(zigzag_pivots(&[2, 2].anchored(), 0.1)?.is_empty());
    assert!(zigzag_pivots(&[1, 0].anchored(), 0.1).is_err());
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn timed_events_and_gamma_flip_handle_edge_cases() -> Result<(), Box<dyn std::error::Error>> {
    let dates = clock(&[1, 4, 9, 20]);
    let x = TimeSeries::from_columns(dates.clone(), [100, 120, 96, 115])?;
    assert_eq!(
        x.peaks(1, 0)?
            .first()
            .unwrap()
            .confirmation
            .unwrap()
            .timestamp,
        dates[2]
    );
    assert_eq!(
        x.trend_segments(0.1)?
            .first()
            .unwrap()
            .confirmation
            .timestamp,
        dates[3]
    );
    let flat = x.map_values(|_| 110);
    assert_eq!(
        crossings_timed(&x, &flat)?
            .first()
            .unwrap()
            .confirmation
            .timestamp,
        dates[1]
    );
    let shifted = TimeSeries::from_columns(clock(&[1, 4, 10, 20]), [110; 4])?;
    assert!(matches!(
        crossings_timed(&x, &shifted),
        Err(EventError::Time(TimeError::ClockMismatch { index: 2 }))
    ));
    let states = TimeSeries::from_columns(dates, [Some(true), None, Some(false), Some(false)])?;
    assert_eq!(states.state_segments().len(), 2);
    assert_eq!(states.state_streak().unwrap().start.index, 2);
    let state_view = [Some(true), None, Some(false), None].anchored();
    assert_eq!(state_segments(&state_view).len(), 2);
    assert!(state_streak(&state_view).is_none());
    assert_eq!(
        ma_segments(&[1, 2, 2, 1], 2, CenterModel::Sma)?
            .iter()
            .map(|r| r.state)
            .collect::<Vec<_>>(),
        [
            MovingCenterState::Above,
            MovingCenterState::Equal,
            MovingCenterState::Below
        ]
    );
    assert_eq!(gamma_flip(&[80, 100, 120], &[0, 1, 0], 100.0)?, Some(80.0));
    assert_eq!(
        gamma_flip(&[80, 120], &[-f64::MAX, f64::MAX], 100.0)?,
        Some(100.0)
    );
    assert_eq!(gamma_flip(&[80, 120], &[1, 2], 100.0)?, None);
    assert!(matches!(
        gamma_flip(&[80, 80], &[1, 2], 100.0),
        Err(EventError::UnorderedScenario { index: 1 })
    ));
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn directional_movement_aligns_adxr_to_older_adx() -> Result<(), TechnicalError> {
    // Transition TR stays two, while directional movements switch from +1 to -1.
    let rows = directional_movement(&[3, 4, 5, 4, 3], &[1, 2, 3, 2, 1], &[2, 3, 4, 3, 2], 2)?;
    let first = rows.first().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!((first.positive_di, first.negative_di), (12.5, 37.5));
    assert_eq!(first.adx, 50.0);
    assert_eq!(first.adxr, 50.0);
    // A further down bar changes ADX but leaves the previous ADX at 50.
    let extended = directional_movement(
        &[3, 4, 5, 4, 3, 2],
        &[1, 2, 3, 2, 1, 0],
        &[2, 3, 4, 3, 2, 1],
        2,
    )?;
    assert_eq!(extended.first(), Some(first));
    let last = extended.last().unwrap();
    assert_eq!((last.adx, last.adxr), (62.5, 56.25));
    Ok(())
}

#[cfg(feature = "technical")]
#[test]
fn crossing_confirmation_is_prefix_stable() -> Result<(), EventError> {
    let a = [1, 2, 2, 3, 1, 3];
    let b = [2; 6];
    let a_prefix = &a[..4];
    let b_prefix = &b[..4];
    let a_prefix = a_prefix.anchored();
    let b_prefix = b_prefix.anchored();
    let a_full = a.anchored();
    let b_full = b.anchored();
    let before = crossings(&a_prefix, &b_prefix)?;
    let after = crossings(&a_full, &b_full)?;
    let indices = |row: &AnchoredCrossing<'_, i32>| {
        (
            row.direction,
            row.before.0.position(),
            row.confirmation.0.position(),
        )
    };
    assert_eq!(before.len(), 1);
    assert_eq!(after.len(), 3);
    assert_eq!(
        indices(before.first().unwrap()),
        indices(after.first().unwrap())
    );
    Ok(())
}
