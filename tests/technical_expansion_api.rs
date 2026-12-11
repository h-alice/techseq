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

use std::error::Error;
use techseq::*;

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        if b.is_nan() {
            assert!(a.is_nan(), "expected NaN, got {a}");
        } else if b.is_infinite() {
            assert_eq!(a, b);
        } else {
            assert!((a - b).abs() <= 1e-11 * (1.0 + b.abs()), "{a} != {b}");
        }
    }
}

#[test]
fn smoothing_fixtures_distinguish_window_and_recursive_models() -> Result<(), TechnicalError> {
    let x = [1, 3, 9, 5];
    close(sma(&x, 2)?.as_slice(), &[2.0, 6.0, 7.0]);
    close(ema(&x, 2)?.as_slice(), &[2.0, 20.0 / 3.0, 50.0 / 9.0]);
    close(rma(&x, 2)?.as_slice(), &[2.0, 5.5, 5.25]);
    close(
        finite_weighted_average(&x, 2, FiniteWeighting::Smoothed)?.as_slice(),
        &[7.0 / 3.0, 7.0, 19.0 / 3.0],
    );
    close(
        finite_weighted_average(&x, 2, FiniteWeighting::Exponential)?.as_slice(),
        &[2.5, 7.5, 6.0],
    );
    // Three weights 1, 1/2, 1/4: this is bounded weighting, not linear WMA.
    let w = FiniteWeighting::Personalized {
        alpha_num: 1.0,
        alpha_den: -1.0,
    };
    close(
        finite_weighted_average(&[1, 3, 9], 3, w)?.as_slice(),
        &[43.0 / 7.0],
    );
    close(
        moving_center(&[9, 1, 3, 8], 3, CenterModel::Median)?.as_slice(),
        &[3.0, 3.0],
    );
    assert_eq!(x, [1, 3, 9, 5]);
    Ok(())
}

#[test]
fn finite_alpha_endpoints_and_period_one_have_explicit_ieee_behavior() -> Result<(), TechnicalError>
{
    let zero = FiniteWeighting::Personalized {
        alpha_num: 0.0,
        alpha_den: 0.0,
    };
    let one = FiniteWeighting::Personalized {
        alpha_num: 2.0,
        alpha_den: 0.0,
    };
    close(
        finite_weighted_average(&[1, 3, 5], 2, zero)?.as_slice(),
        &[2.0, 4.0],
    );
    close(
        finite_weighted_average(&[f64::NAN, f64::INFINITY, 5.0], 2, one)?.as_slice(),
        &[f64::INFINITY, 5.0],
    );
    close(
        finite_weighted_average(&[f64::INFINITY, 5.0], 1, FiniteWeighting::Smoothed)?.as_slice(),
        &[f64::INFINITY, 5.0],
    );
    close(rma(&[f64::NAN, 5.0], 1)?.as_slice(), &[f64::NAN, 5.0]);
    Ok(())
}

#[test]
fn window_smoothing_recovers_while_recursive_state_propagates() -> Result<(), TechnicalError> {
    let x = [1.0, f64::NAN, 2.0, 4.0, 8.0];
    close(rma(&x, 2)?.as_slice(), &[f64::NAN; 4]);
    close(ema(&x, 2)?.as_slice(), &[f64::NAN; 4]);
    close(
        finite_weighted_average(&x, 2, FiniteWeighting::Smoothed)?.as_slice(),
        &[f64::NAN, f64::NAN, 10.0 / 3.0, 20.0 / 3.0],
    );
    assert!(
        rma(&[f64::MAX, f64::MAX], 2)?
            .first()
            .unwrap()
            .is_infinite()
    );
    assert!(
        rma(&[f64::INFINITY, 1.0, 2.0], 2)?
            .iter()
            .all(|v| v.is_infinite())
    );
    Ok(())
}

#[test]
fn stochastic_uses_real_hlc_and_checks_only_participating_values() -> Result<(), TechnicalError> {
    close(
        stochastic(&[10_u16, 12, 14], &[2_i8, 4, 6], &[6.0_f32, 7.0, 12.0], 2)?.as_slice(),
        &[50.0, 80.0],
    );
    close(
        stochastic(&[6, 7, 12], &[6, 7, 12], &[6, 7, 12], 2)?.as_slice(),
        &[100.0, 100.0],
    );
    close(
        stochastic(&[7, 7], &[7, 7], &[7, 7], 2)?.as_slice(),
        &[f64::NAN],
    );
    close(
        stochastic(&[10, 12], &[2, 4], &[f64::NAN, 7.0], 2)?.as_slice(),
        &[50.0],
    );
    close(
        stochastic(
            &[10.0, f64::NAN, 12.0, 14.0],
            &[2, 4, 6, 8],
            &[6, 7, 8, 10],
            2,
        )?
        .as_slice(),
        &[f64::NAN, f64::NAN, 50.0],
    );
    assert_eq!(stochastic(&[10], &[0], &[20], 1)?.as_slice(), &[200.0]);
    assert!(
        stochastic(&[f64::INFINITY], &[0], &[f64::INFINITY], 1)?
            .first()
            .unwrap()
            .is_nan()
    );
    Ok(())
}

#[test]
fn aroon_native_extrema_ties_nan_and_typed_columns() -> Result<(), TechnicalError> {
    let a = 1_u128 << 100;
    close(aroon_up(&[a, a + 1, a], 3)?.as_slice(), &[50.0]);
    close(aroon_down(&[a + 1, a, a + 1], 3)?.as_slice(), &[50.0]);
    close(aroon_up(&[3, 1, 3, 2], 3)?.as_slice(), &[100.0, 50.0]);
    close(aroon_down(&[1, 3, 1, 2], 3)?.as_slice(), &[100.0, 50.0]);
    close(aroon_up(&[-0.0, 0.0], 2)?.as_slice(), &[100.0]);
    close(
        aroon_up(&[1.0, f64::NAN, 3.0, 2.0], 2)?.as_slice(),
        &[f64::NAN, f64::NAN, 0.0],
    );
    close(
        aroon_down(&[f64::NEG_INFINITY, f64::NEG_INFINITY], 2)?.as_slice(),
        &[100.0],
    );
    let rows = aroon(&[3, 1, 3, 2], &[1, 3, 1, 2], 3)?;
    let (u, d, o) = rows.unzip_cloned();
    assert_eq!(u.as_slice(), &[100.0, 50.0]);
    assert_eq!(d.as_slice(), &[100.0, 50.0]);
    assert_eq!(o.as_slice(), &[0.0, 0.0]);
    assert_eq!(zip_as::<AroonPoint, _>((u, d, o))?, rows);
    Ok(())
}

#[test]
fn rsi_counts_changes_and_uses_wilder_recursion_not_filtered_buckets() -> Result<(), SequenceError>
{
    close(
        wilder_rsi(&[1, 3, 2, 5, 4], 2)?.as_slice(),
        &[200.0 / 3.0, 800.0 / 9.0, 800.0 / 13.0],
    );
    close(wilder_rsi(&[1, 2, 3, 4], 2)?.as_slice(), &[100.0, 100.0]);
    close(wilder_rsi(&[4, 3, 2, 1], 2)?.as_slice(), &[0.0, 0.0]);
    close(wilder_rsi(&[7, 7, 7, 7], 2)?.as_slice(), &[50.0, 50.0]);
    close(
        wilder_rsi(&[1, 3, 2, 2], 1)?.as_slice(),
        &[100.0, 0.0, 50.0],
    );
    close(
        wilder_rsi(&[1.0, f64::NAN, 3.0, 4.0, 5.0], 2)?.as_slice(),
        &[f64::NAN; 3],
    );
    assert!(wilder_rsi(&[1], 1)?.is_empty());
    assert!(wilder_rsi(&[1, 2], usize::MAX)?.is_empty());
    assert!(
        wilder_rsi(&[f64::INFINITY, f64::INFINITY], 1)?
            .first()
            .unwrap()
            .is_nan()
    );
    Ok(())
}

#[test]
fn macd_and_ppo_align_all_selected_models() -> Result<(), TechnicalError> {
    let x = [1, 3, 9, 5, 8];
    let models = [
        CenterModel::Sma,
        CenterModel::Ema,
        CenterModel::Rma,
        CenterModel::Median,
        CenterModel::Finite(FiniteWeighting::Smoothed),
        CenterModel::Finite(FiniteWeighting::Exponential),
        CenterModel::Finite(FiniteWeighting::Personalized {
            alpha_num: 1.0,
            alpha_den: 0.0,
        }),
    ];
    for fast_model in models {
        for slow_model in models {
            let fast = moving_center(&x, 2, fast_model)?;
            let slow = moving_center(&x, 3, slow_model)?;
            let expected: Vec<_> = fast
                .iter()
                .skip(1)
                .zip(slow.iter())
                .map(|(f, s)| f - s)
                .collect();
            close(
                macd_line(&x, 2, 3, 1, fast_model, slow_model, CenterModel::Sma)?
                    .1
                    .as_slice(),
                &expected,
            );
            let percentages: Vec<_> = expected
                .iter()
                .zip(slow.iter())
                .map(|(d, s)| 100.0 * d / s)
                .collect();
            close(
                ppo(&x, 2, 3, fast_model, slow_model)?.as_slice(),
                &percentages,
            );
        }
    }
    // A ramp's independently warmed recursive EMAs differ by half the period gap.
    close(
        macd_line(
            &[1, 2, 3, 4, 5],
            2,
            4,
            1,
            CenterModel::Ema,
            CenterModel::Ema,
            CenterModel::Sma,
        )?
        .1
        .as_slice(),
        &[1.0, 1.0],
    );
    assert!(
        ppo(&[0, 0], 1, 2, CenterModel::Sma, CenterModel::Sma)?
            .first()
            .unwrap()
            .is_nan()
    );
    assert!(
        ppo(&[-1, 1], 1, 2, CenterModel::Sma, CenterModel::Sma)?
            .first()
            .unwrap()
            .is_infinite()
    );
    Ok(())
}

#[test]
fn tsi_double_ema_matches_hand_computed_signed_fixture() -> Result<(), TechnicalError> {
    let x = [1, 3, 2, 5, 4, 8];
    // Double-EMA numerators: 4/3,13/27,158/81; denominators: 2,5/3,8/3.
    close(
        tsi(&x, 2, 2)?.as_slice(),
        &[200.0 / 3.0, 1300.0 / 45.0, 7900.0 / 108.0],
    );
    close(
        tsi_with_models(&x, 2, 2, CenterModel::Ema, CenterModel::Ema)?.as_slice(),
        tsi(&x, 2, 2)?.as_slice(),
    );
    close(tsi(&[1, 2, 3, 4], 2, 2)?.as_slice(), &[100.0]);
    close(tsi(&[4, 3, 2, 1], 2, 2)?.as_slice(), &[-100.0]);
    close(tsi(&[7, 7, 7, 7], 2, 2)?.as_slice(), &[0.0]);
    close(tsi(&[1, 3, 2, 2], 1, 1)?.as_slice(), &[100.0, -100.0, 0.0]);
    close(
        tsi(&[1.0, f64::NAN, 3.0, 4.0, 5.0], 2, 2)?.as_slice(),
        &[f64::NAN; 2],
    );
    close(
        tsi_with_models(&[1, 3, 2, 5], 2, 2, CenterModel::Sma, CenterModel::Sma)?.as_slice(),
        &[300.0 / 7.0],
    );
    let finite = CenterModel::Finite(FiniteWeighting::Exponential);
    assert_eq!(tsi_with_models(&x, 2, 3, finite, finite)?.len(), 2);
    assert!(tsi(&x, usize::MAX, usize::MAX)?.is_empty());
    Ok(())
}

#[test]
fn mcginley_seeds_sma_then_steps_even_at_period_one() -> Result<(), TechnicalError> {
    close(mcginley_dynamic(&[1, 3, 4], 2)?.as_slice(), &[2.0, 2.0625]);
    close(mcginley_dynamic(&[1, 2], 1)?.as_slice(), &[1.0, 1.0625]);
    assert_eq!(mcginley_step(2.0, 1.0, 2)?, 1.03125);
    assert_eq!(mcginley_step(4.0, -0.0, 2)?, 4.0);
    assert!(mcginley_step(0.0, 2.0, 2)?.is_infinite());
    assert!(mcginley_step(f64::INFINITY, f64::INFINITY, 2)?.is_nan());
    close(mcginley_dynamic(&[-1, 1, 5], 2)?.as_slice(), &[0.0, 5.0]);
    close(
        mcginley_dynamic(&[1.0, f64::NAN, 3.0, 4.0], 2)?.as_slice(),
        &[f64::NAN; 3],
    );
    let x = [1, 3, 4, 8, 6];
    let bulk = mcginley_dynamic(&x, 2)?;
    let mut current = 2.0;
    let mut manual = vec![current];
    for &next in x.iter().skip(2) {
        current = mcginley_step(next as f64, current, 2)?;
        manual.push(current);
    }
    close(bulk.as_slice(), &manual);
    let rows = mcginley_macd(&[1, 3, 4], 2, 3)?;
    let point = rows.first().unwrap();
    assert_eq!(point.fast_center, 2.0625);
    assert_eq!(point.slow_center, 8.0 / 3.0);
    assert_eq!(point.line, 2.0625 - 8.0 / 3.0);
    Ok(())
}

#[test]
fn mcginley_variants_use_original_window_dispersion_and_canonical_fields()
-> Result<(), TechnicalError> {
    let x = [1, 3, 4];
    let cci = mcginley_cci(&x, 2, 0.5)?;
    close(&cci.iter().map(|p| p.cci).collect::<Vec<_>>(), &[2.0, 7.75]);
    let (upper, middle, lower) = mcginley_bands(&x, 2, 2.0)?.unzip();
    close(upper.as_slice(), &[4.0, 3.0625]);
    close(middle.as_slice(), &[2.0, 2.0625]);
    close(lower.as_slice(), &[0.0, 1.0625]);
    let rows = mcginley_envelopes(&[80, 120, 150], 2, 10.0)?;
    assert_eq!(rows.first().unwrap().middle, 100.0);
    assert_eq!(rows.first().unwrap().lower, 90.0);
    assert_eq!(mcginley_cci(&[7, 7], 2, 0.015)?.first().unwrap().cci, 0.0);
    assert_eq!(
        mcginley_envelopes(&[-80, -120], 2, 150.0)?
            .first()
            .unwrap()
            .upper,
        -250.0
    );
    Ok(())
}

#[test]
fn custom_spreads_run_once_in_order_including_nan_state() -> Result<(), TechnicalError> {
    let mut seen = vec![];
    let out = mcginley_cci_with_spread(&[1, 3, 4], 2, 1.0, |w| {
        seen.push(w.to_vec());
        2.0
    })?;
    assert_eq!(seen, vec![vec![1.0, 3.0], vec![3.0, 4.0]]);
    close(
        &out.iter().map(|p| p.cci).collect::<Vec<_>>(),
        &[0.5, 0.96875],
    );
    let mut calls = 0;
    let out = mcginley_bands_with_spread(&[1.0, f64::NAN, 3.0, 4.0], 2, 0.0, |_| {
        calls += 1;
        f64::INFINITY
    })?;
    assert_eq!(calls, 3);
    assert!(out.iter().all(|p| p.upper.is_nan() && p.lower.is_nan()));
    assert!(
        mcginley_cci_with_spread(&[1.0, f64::NAN], 2, 1.0, |_| 0.0)?
            .first()
            .unwrap()
            .cci
            .is_nan()
    );
    assert!(
        mcginley_cci_with_spread(&[1, 3], 2, 1.0, |_| f64::NAN)?
            .first()
            .unwrap()
            .cci
            .is_nan()
    );
    let inverted = mcginley_bands_with_spread(&[1, 3], 2, 1.0, |_| -1.0)?;
    assert_eq!(inverted.first().unwrap().upper, 1.0);
    assert_eq!(inverted.first().unwrap().lower, 3.0);
    mcginley_bands_with_spread(&[1, 3], 3, 1.0, |_| panic!("no complete window"))?;
    Ok(())
}

#[test]
fn cauchy_uses_sorted_halves_and_preserves_source() -> Result<(), TechnicalError> {
    let x = [4, 1, 3, 2];
    assert_eq!(cauchy_iqr_scale(&x), Some(1.0));
    assert_eq!(cauchy_iqr_scale(&[1, 2, 100, 3, 4]), Some(25.25));
    assert_eq!(cauchy_iqr_scale(&[1, 2, 3, 4, 5]), Some(1.5));
    assert_eq!(cauchy_iqr_scale(&[7, 7, 7, 7]), Some(0.0));
    for n in 0..4 {
        assert_eq!(cauchy_iqr_scale(&x[..n].as_ref()), None);
    }
    let linear =
        (quantile(&x, 0.75).unwrap().unwrap() - quantile(&x, 0.25).unwrap().unwrap()) / 2.0;
    assert_eq!(linear, 0.75);
    assert_eq!(x, [4, 1, 3, 2]);
    assert!(
        cauchy_iqr_scale(&[1.0, f64::NAN, 3.0, 4.0])
            .unwrap()
            .is_nan()
    );
    assert_eq!(
        cauchy_iqr_scale(&[f64::NEG_INFINITY, f64::NEG_INFINITY, 1.0, 1.0]),
        Some(f64::INFINITY)
    );
    assert!(cauchy_iqr_scale(&[f64::INFINITY; 4]).unwrap().is_nan());
    close(
        rolling_cauchy_iqr_scale(&[f64::NAN, 1.0, 2.0, 3.0, 4.0], 4)?.as_slice(),
        &[f64::NAN, 1.0],
    );
    Ok(())
}

#[test]
fn methods_match_free_functions_on_borrowed_windows() -> Result<(), TechnicalError> {
    let wrapper = NumericSequence::new(vec![1, 3, 4, 8, 6]);
    let windows = wrapper.window(4)?;
    for w in windows {
        assert_eq!(w.rma(2)?, rma(&w, 2)?);
        assert_eq!(
            w.finite_weighted_average(2, FiniteWeighting::Smoothed)?,
            finite_weighted_average(&w, 2, FiniteWeighting::Smoothed)?
        );
        assert_eq!(
            w.moving_center(2, CenterModel::Median)?,
            moving_center(&w, 2, CenterModel::Median)?
        );
        assert_eq!(w.aroon_up(2)?, aroon_up(&w, 2)?);
        assert_eq!(w.aroon_down(2)?, aroon_down(&w, 2)?);
        assert_eq!(w.wilder_rsi(2)?, wilder_rsi(&w, 2)?);
        assert_eq!(w.mcginley_dynamic(2)?, mcginley_dynamic(&w, 2)?);
        assert_eq!(w.mcginley_cci(2, 0.015)?, mcginley_cci(&w, 2, 0.015)?);
        assert_eq!(
            w.mcginley_cci_with_spread(2, 1.0, |_| 1.0)?,
            mcginley_cci_with_spread(&w, 2, 1.0, |_| 1.0)?
        );
        assert_eq!(w.mcginley_bands(2, 2.0)?, mcginley_bands(&w, 2, 2.0)?);
        assert_eq!(
            w.mcginley_bands_with_spread(2, 1.0, |_| 1.0)?,
            mcginley_bands_with_spread(&w, 2, 1.0, |_| 1.0)?
        );
        assert_eq!(
            w.mcginley_envelopes(2, 5.0)?,
            mcginley_envelopes(&w, 2, 5.0)?
        );
        assert_eq!(w.mcginley_macd(2, 3)?, mcginley_macd(&w, 2, 3)?);
        assert_eq!(
            w.macd_line(
                2,
                3,
                2,
                CenterModel::Sma,
                CenterModel::Ema,
                CenterModel::Sma
            )?,
            macd_line(
                &w,
                2,
                3,
                2,
                CenterModel::Sma,
                CenterModel::Ema,
                CenterModel::Sma
            )?
        );
        assert_eq!(
            w.ppo(2, 3, CenterModel::Sma, CenterModel::Ema)?,
            ppo(&w, 2, 3, CenterModel::Sma, CenterModel::Ema)?
        );
        assert_eq!(w.tsi(2, 2)?, tsi(&w, 2, 2)?);
        assert_eq!(
            w.tsi_with_models(2, 2, CenterModel::Sma, CenterModel::Median)?,
            tsi_with_models(&w, 2, 2, CenterModel::Sma, CenterModel::Median)?
        );
        assert_eq!(w.cauchy_iqr_scale(), cauchy_iqr_scale(&w));
        assert_eq!(
            w.rolling_cauchy_iqr_scale(4)?,
            rolling_cauchy_iqr_scale(&w, 4)?
        );
    }
    assert_eq!(wrapper.as_slice(), &[1, 3, 4, 8, 6]);
    // Verify public submodule paths as well as root re-exports.
    assert_eq!(technical::smoothing::rma(&[1, 3], 2)?.as_slice(), &[2.0]);
    assert_eq!(technical::scale::cauchy_iqr_scale(&[1, 2, 3, 4]), Some(1.0));
    Ok(())
}

#[test]
fn all_primitive_numeric_types_are_accepted() {
    macro_rules! check {
        ($($ty:ty),+) => { $( {
            let x: [$ty;4] = [1 as $ty,2 as $ty,3 as $ty,4 as $ty];
            close(rma(&x,2).unwrap().as_slice(), &[1.5,2.25,3.125]);
            assert_eq!(aroon_up(&x,2).unwrap().as_slice(), &[100.0;3]);
            assert_eq!(cauchy_iqr_scale(&x),Some(1.0));
            assert_eq!(stochastic(&x,&x,&x,2).unwrap().as_slice(), &[100.0;3]);
            assert_eq!(tsi(&x,2,2).unwrap().as_slice(), &[100.0]);
        } )+ };
    }
    check!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
    );
}

#[test]
fn invalid_periods_minima_and_shapes_are_checked_before_empty_shortcuts() {
    for x in [vec![], vec![1.0], vec![1.0, 3.0, 5.0, 7.0]] {
        let seq_error = SequenceError::InvalidPeriod;
        let error = TechnicalError::Sequence(seq_error);
        for p in [0, -1] {
            assert_eq!(rma(&x, p), Err(seq_error));
            assert_eq!(wilder_rsi(&x, p), Err(seq_error));
            assert_eq!(mcginley_dynamic(&x, p), Err(seq_error));
            assert_eq!(mcginley_step(1.0, 1.0, p), Err(seq_error));
            assert_eq!(
                finite_weighted_average(&x, p, FiniteWeighting::Smoothed),
                Err(error)
            );
            assert_eq!(moving_center(&x, p, CenterModel::Sma), Err(error));
            assert_eq!(aroon_up(&x, p), Err(error));
            assert_eq!(aroon_down(&x, p), Err(error));
            assert_eq!(aroon(&x, &x, p), Err(error));
            assert_eq!(stochastic(&x, &x, &x, p), Err(error));
            assert_eq!(mcginley_cci(&x, p, 1.0), Err(error));
            assert_eq!(mcginley_bands(&x, p, 1.0), Err(error));
            assert_eq!(mcginley_envelopes(&x, p, 1.0), Err(error));
            assert_eq!(rolling_cauchy_iqr_scale(&x, p), Err(error));
            assert_eq!(tsi(&x, 1, p), Err(seq_error));
            assert_eq!(tsi(&x, p, 1), Err(seq_error));
            assert_eq!(
                tsi_with_models(&x, 1, p, CenterModel::Sma, CenterModel::Sma),
                Err(error)
            );
            assert_eq!(
                macd_line(
                    &x,
                    p,
                    2,
                    1,
                    CenterModel::Sma,
                    CenterModel::Sma,
                    CenterModel::Sma
                ),
                Err(error)
            );
            assert_eq!(
                ppo(&x, 1, p, CenterModel::Sma, CenterModel::Sma),
                Err(error)
            );
            assert_eq!(mcginley_macd(&x, 1, p), Err(error));
        }
        assert_eq!(rma(&x, u128::MAX), Err(seq_error));
        assert_eq!(
            aroon_up(&x, 1),
            Err(TechnicalError::InsufficientPeriod {
                minimum: 2,
                actual: 1
            })
        );
        assert_eq!(
            rolling_cauchy_iqr_scale(&x, 3),
            Err(TechnicalError::InsufficientPeriod {
                minimum: 4,
                actual: 3
            })
        );
        for (f, s) in [(2, 2), (3, 2)] {
            assert_eq!(
                mcginley_macd(&x, f, s),
                Err(TechnicalError::InvalidPeriodOrder)
            );
            assert_eq!(
                macd_line(
                    &x,
                    f,
                    s,
                    1,
                    CenterModel::Sma,
                    CenterModel::Sma,
                    CenterModel::Sma
                ),
                Err(TechnicalError::InvalidPeriodOrder)
            );
            assert_eq!(
                ppo(&x, f, s, CenterModel::Sma, CenterModel::Sma),
                Err(TechnicalError::InvalidPeriodOrder)
            );
        }
    }
    let mismatch = TechnicalError::Columns(MultiSequenceError::LengthMismatch {
        column: 1,
        expected: 0,
        actual: 1,
    });
    assert_eq!(
        stochastic(&[] as &[i32; 0], &[1], &[] as &[i32; 0], 10),
        Err(mismatch)
    );
    assert_eq!(aroon(&[] as &[i32; 0], &[1], 10), Err(mismatch));
    assert_eq!(
        stochastic(&[1], &[1], &[] as &[i32; 0], 2),
        Err(TechnicalError::Columns(
            MultiSequenceError::LengthMismatch {
                column: 2,
                expected: 1,
                actual: 0
            }
        ))
    );
}

#[test]
fn invalid_weighting_widths_and_cci_constants_are_never_hidden() {
    let empty: [f64; 0] = [];
    for (num, den) in [
        (f64::NAN, 0.0),
        (1.0, f64::INFINITY),
        (1.0, -2.0),
        (-1.0, 0.0),
        (3.0, 0.0),
        (f64::INFINITY, 0.0),
    ] {
        let w = FiniteWeighting::Personalized {
            alpha_num: num,
            alpha_den: den,
        };
        assert_eq!(
            finite_weighted_average(&empty, 2, w),
            Err(TechnicalError::InvalidWeighting)
        );
        assert_eq!(
            moving_center(&empty, 2, CenterModel::Finite(w)),
            Err(TechnicalError::InvalidWeighting)
        );
        assert_eq!(
            tsi_with_models(&empty, 1, 2, CenterModel::Sma, CenterModel::Finite(w)),
            Err(TechnicalError::InvalidWeighting)
        );
        assert_eq!(
            macd_line(
                &empty,
                1,
                2,
                2,
                CenterModel::Sma,
                CenterModel::Sma,
                CenterModel::Finite(w)
            ),
            Err(TechnicalError::InvalidWeighting)
        );
    }
    for c in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            mcginley_cci(&empty, 2, c),
            Err(TechnicalError::InvalidCciConstant)
        );
    }
    for c in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            mcginley_bands(&empty, 2, c),
            Err(TechnicalError::InvalidMultiplier)
        );
        assert_eq!(
            mcginley_envelopes(&empty, 2, c),
            Err(TechnicalError::InvalidPercentage)
        );
    }
    let bad = FiniteWeighting::Personalized {
        alpha_num: 1.0,
        alpha_den: -1.0,
    };
    assert_eq!(
        finite_weighted_average(&[1], 1, bad),
        Err(TechnicalError::InvalidWeighting)
    );
    assert_eq!(
        mcginley_cci(&empty, 0, f64::NAN),
        Err(TechnicalError::Sequence(SequenceError::InvalidPeriod))
    );
}

#[test]
fn valid_empty_and_extreme_periods_return_empty_without_overflow() -> Result<(), TechnicalError> {
    for x in [vec![], vec![1.0]] {
        for p in [4, usize::MAX] {
            assert!(rma(&x, p)?.is_empty());
            assert!(finite_weighted_average(&x, p, FiniteWeighting::Exponential)?.is_empty());
            assert!(moving_center(&x, p, CenterModel::Median)?.is_empty());
            assert!(aroon_up(&x, p)?.is_empty());
            assert!(aroon_down(&x, p)?.is_empty());
            assert!(aroon(&x, &x, p)?.is_empty());
            assert!(stochastic(&x, &x, &x, p)?.is_empty());
            assert!(mcginley_dynamic(&x, p)?.is_empty());
            assert!(mcginley_cci(&x, p, 1.0)?.is_empty());
            assert!(mcginley_bands(&x, p, 1.0)?.is_empty());
            assert!(mcginley_envelopes(&x, p, 1.0)?.is_empty());
            assert!(rolling_cauchy_iqr_scale(&x, p)?.is_empty());
            let (signal, dif) = macd_line(
                &x,
                1,
                p,
                2,
                CenterModel::Sma,
                CenterModel::Sma,
                CenterModel::Sma,
            )?;
            assert!(signal.is_empty() && dif.is_empty());
            assert!(ppo(&x, 1, p, CenterModel::Sma, CenterModel::Sma)?.is_empty());
            assert!(mcginley_macd(&x, 1, p)?.is_empty());
            assert!(tsi(&x, p, p)?.is_empty());
        }
    }
    Ok(())
}

#[test]
fn named_rows_roundtrip_tuples_columns_and_ieee_bits() -> Result<(), MultiSequenceError> {
    macro_rules! triples {
        ($($point:ty),+) => { $( {
            let p = <$point>::from((1.0,2.0,3.0));
            let rows = VecSequence::new(vec![p,p]);
            let columns = rows.clone().unzip();
            assert_eq!(columns.0.as_slice(), &[1.0,1.0]);
            assert_eq!(columns.1.as_slice(), &[2.0,2.0]);
            assert_eq!(columns.2.as_slice(), &[3.0,3.0]);
            assert_eq!(zip_as::<$point,_>(columns)?,rows);
            assert_eq!(<(f64,f64,f64)>::from(p),(1.0,2.0,3.0));
            let nan = f64::from_bits(0x7ff8_0000_0000_0012);
            let p = <$point>::from((nan,-0.0,f64::INFINITY));
            let fields = p.into_fields();
            assert_eq!(fields.0.to_bits(),nan.to_bits());
            assert_eq!(fields.1.to_bits(),(-0.0_f64).to_bits());
            assert_eq!(fields.2,f64::INFINITY);
        } )+ };
    }
    triples!(
        AroonPoint,
        McGinleyBandPoint,
        McGinleyEnvelopePoint,
        McGinleyMacdPoint
    );
    let p = McGinleyCciPoint::from((1.0, 2.0));
    assert_eq!(<(f64, f64)>::from(p), (1.0, 2.0));
    let rows: McGinleyCciSequence = [p, p].into_iter().collect();
    assert_eq!(zip_as::<McGinleyCciPoint, _>(rows.clone().unzip())?, rows);
    Ok(())
}

#[test]
fn technical_errors_preserve_details_and_sources() {
    let e = TechnicalError::from(MultiSequenceError::LengthMismatch {
        column: 1,
        expected: 2,
        actual: 3,
    });
    assert!(e.source().unwrap().is::<MultiSequenceError>());
    assert_eq!(e.to_string(), "column 1 has length 3; expected 2");
    for e in [
        TechnicalError::InvalidWeighting,
        TechnicalError::InvalidCciConstant,
        TechnicalError::InvalidPeriodOrder,
        TechnicalError::InsufficientPeriod {
            minimum: 4,
            actual: 2,
        },
    ] {
        assert!(!e.to_string().is_empty());
        assert!(e.source().is_none());
    }
}
