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

//! Attaches positional bar indicators to the corresponding candle endpoints.

use super::bars::*;
use super::{CenterModel, TechnicalError, aroon, on_balance_volume, stochastic};
use crate::core::sequence::validate_period;
use crate::{AroonPoint, Candle, CandleSeries, Numeric, Sequence, TimeSeries, VecSequence};

impl<P: Numeric, V: Numeric> CandleSeries<P, V> {
    fn attach_indicator<T>(
        &self,
        start: usize,
        rows: VecSequence<T>,
    ) -> Result<TimeSeries<T>, TechnicalError> {
        // Oversized periods intentionally have no source endpoint.
        let start = if rows.is_empty() { self.len() } else { start };
        Ok(self.attach(start, rows)?)
    }

    /// Calculates stochastic percent K on the candle clock.
    ///
    /// Uses [`stochastic`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`stochastic`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.stochastic(1)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 50.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn stochastic(
        &self,
        period: impl TryInto<usize>,
    ) -> Result<TimeSeries<f64>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = stochastic(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
        )?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates Aroon recency on the candle clock.
    ///
    /// Uses [`aroon()`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`aroon()`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.aroon(2)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value.up, 100.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn aroon(
        &self,
        period: impl TryInto<usize>,
    ) -> Result<TimeSeries<AroonPoint>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = aroon(&self.apply(Candle::high), &self.apply(Candle::low), period)?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates Donchian channels on the candle clock.
    ///
    /// Uses [`donchian_channels`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`donchian_channels`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.donchian_channels(1)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value.upper, 5.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn donchian_channels(
        &self,
        period: impl TryInto<usize>,
    ) -> Result<TimeSeries<DonchianPoint>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = donchian_channels(&self.apply(Candle::high), &self.apply(Candle::low), period)?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates Williams percent R on the candle clock.
    ///
    /// Uses [`williams_percent_r`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`williams_percent_r`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.williams_percent_r(1)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, -50.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn williams_percent_r(
        &self,
        period: impl TryInto<usize>,
    ) -> Result<TimeSeries<f64>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = williams_percent_r(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
        )?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates internal bar strength on the candle clock.
    ///
    /// Uses [`internal_bar_strength`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`internal_bar_strength`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.internal_bar_strength()?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 0.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn internal_bar_strength(&self) -> Result<TimeSeries<f64>, TechnicalError> {
        let rows = internal_bar_strength(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
        )?;
        self.attach_indicator(0, rows)
    }

    /// Calculates true range on the candle clock.
    ///
    /// Uses [`true_range`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`true_range`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.true_range()?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 4.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn true_range(&self) -> Result<TimeSeries<f64>, TechnicalError> {
        let rows = true_range(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
        )?;
        self.attach_indicator(0, rows)
    }

    /// Calculates Wilder average true range on the candle clock.
    ///
    /// Uses [`atr`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`atr`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.atr(1)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 4.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn atr(&self, period: impl TryInto<usize>) -> Result<TimeSeries<f64>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = atr(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
        )?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates close-normalized ATR on the candle clock.
    ///
    /// Uses [`atr_percent`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`atr_percent`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.atr_percent(1)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 100.0*(4.0/3.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn atr_percent(
        &self,
        period: impl TryInto<usize>,
    ) -> Result<TimeSeries<f64>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = atr_percent(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
        )?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates Keltner channels on the candle clock.
    ///
    /// Uses [`keltner_channels`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`keltner_channels`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.keltner_channels(1, 1, 1.0)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value.upper, 7.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn keltner_channels(
        &self,
        center_period: impl TryInto<usize>,
        atr_period: impl TryInto<usize>,
        k: f64,
    ) -> Result<TimeSeries<KeltnerPoint>, TechnicalError> {
        let center_period = validate_period(center_period)?;
        let atr_period = validate_period(atr_period)?;
        let rows = keltner_channels(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            center_period,
            atr_period,
            k,
        )?;
        self.attach_indicator(center_period.max(atr_period) - 1, rows)
    }

    /// Calculates Supertrend and carried bands on the candle clock.
    ///
    /// Uses [`supertrend`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`supertrend`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.supertrend(1, 1.0)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value.line, 7.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn supertrend(
        &self,
        period: impl TryInto<usize>,
        k: f64,
    ) -> Result<TimeSeries<SupertrendPoint>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = supertrend(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
            k,
        )?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates directional movement, ADX and ADXR on the candle clock.
    ///
    /// Uses [`directional_movement`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`directional_movement`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.directional_movement(1)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value.adx, 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn directional_movement(
        &self,
        period: impl TryInto<usize>,
    ) -> Result<TimeSeries<DirectionalMovementPoint>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = directional_movement(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
        )?;
        self.attach_indicator(dmi_start(period).unwrap_or(self.len()), rows)
    }

    /// Calculates Parabolic SAR on the candle clock.
    ///
    /// Uses [`parabolic_sar`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`parabolic_sar`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.parabolic_sar(techseq::ParabolicSarConfig { direction: techseq::TrendDirection::Up, start: 0.02, step: 0.02, cap: 0.2 })?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value.sar, 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn parabolic_sar(
        &self,
        config: ParabolicSarConfig,
    ) -> Result<TimeSeries<ParabolicSarPoint>, TechnicalError> {
        let rows = parabolic_sar(&self.apply(Candle::high), &self.apply(Candle::low), config)?;
        self.attach_indicator(1, rows)
    }

    /// Calculates accumulation/distribution on the candle clock.
    ///
    /// Uses [`accumulation_distribution`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`accumulation_distribution`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.accumulation_distribution(2.0)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 2.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn accumulation_distribution(
        &self,
        initial: f64,
    ) -> Result<TimeSeries<f64>, TechnicalError> {
        let rows = accumulation_distribution(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            &self.apply(Candle::volume),
            initial,
        )?;
        self.attach_indicator(0, rows)
    }

    /// Calculates On-Balance Volume on the candle clock.
    ///
    /// Uses [`on_balance_volume()`] with the close and volume fields and pairs each
    /// result with its candle's UTC timestamp. The first candle receives `initial`.
    /// Empty input produces an empty time series.
    ///
    /// # Errors
    ///
    /// Propagates errors from the calculation or timestamp attachment.
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    ///
    /// let rows = [(1, 10, 5_u64), (4, 11, 6)].map(|(secs, close, volume)| {
    ///     let time = UtcTimestamp::from_timestamp_secs(secs).unwrap();
    ///     Candle::try_new(time, 10, 12, 9, close, volume)
    /// });
    /// let bars = CandleSeries::try_new(rows.into_iter().collect::<Result<Vec<_>, _>>()?)?;
    /// let obv = bars.on_balance_volume(5.0)?;
    /// assert_eq!(obv.values().as_slice(), &[5.0, 11.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn on_balance_volume(&self, initial: f64) -> Result<TimeSeries<f64>, TechnicalError> {
        let rows = on_balance_volume(
            &self.apply(Candle::close),
            &self.apply(Candle::volume),
            initial,
        )?;
        self.attach_indicator(0, rows)
    }

    /// Calculates the Chaikin oscillator on the candle clock.
    ///
    /// Uses [`chaikin_oscillator`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`chaikin_oscillator`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.chaikin_oscillator(2.0, 1, 2)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn chaikin_oscillator(
        &self,
        initial: f64,
        fast: impl TryInto<usize>,
        slow: impl TryInto<usize>,
    ) -> Result<TimeSeries<f64>, TechnicalError> {
        let fast = validate_period(fast)?;
        let slow = validate_period(slow)?;
        let rows = chaikin_oscillator(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            &self.apply(Candle::volume),
            initial,
            fast,
            slow,
        )?;
        self.attach_indicator(slow - 1, rows)
    }

    /// Calculates relative vigor on the candle clock.
    ///
    /// Uses [`relative_vigor`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`relative_vigor`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.relative_vigor(1, techseq::CenterModel::Sma)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value, 0.25);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn relative_vigor(
        &self,
        period: impl TryInto<usize>,
        model: CenterModel,
    ) -> Result<TimeSeries<f64>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = relative_vigor(
            &self.apply(Candle::open),
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
            model,
        )?;
        self.attach_indicator(period.saturating_add(2), rows)
    }

    /// Calculates the trailing ATR stop on the candle clock.
    ///
    /// Uses [`volatility_system`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`volatility_system`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.volatility_system(2, 1.0)?;
    /// let first = output.first().unwrap();
    /// assert_eq!(first.value.stop, -1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn volatility_system(
        &self,
        period: impl TryInto<usize>,
        k: f64,
    ) -> Result<TimeSeries<VolatilityStopPoint>, TechnicalError> {
        let period = validate_period(period)?;
        let rows = volatility_system(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            period,
            k,
        )?;
        self.attach_indicator(period - 1, rows)
    }

    /// Calculates Ichimoku lines and plotting shifts on the candle clock.
    ///
    /// Uses [`ichimoku_cloud`] and attaches each result to the UTC instant of the
    /// bar where its calculation ends. Insufficient history produces empty rows.
    ///
    /// # Errors
    ///
    /// Propagates calculation and configuration errors from [`ichimoku_cloud`].
    ///
    /// # Examples
    ///
    /// ```
    /// use techseq::{Candle, CandleSeries, Sequence, UtcTimestamp};
    /// let rows = (1..=4).map(|i| Candle::try_new(
    ///     UtcTimestamp::from_timestamp_secs(i).unwrap(), 2, 5, 1, 3, 20_u64,
    /// )).collect::<Result<Vec<_>, _>>()?;
    /// let bars = CandleSeries::try_new(rows)?;
    /// let output = bars.ichimoku_cloud(1, 1, 1, 2)?;
    /// let first = output.rows.first().unwrap();
    /// assert_eq!(first.value.span_a, 3.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ichimoku_cloud(
        &self,
        conversion: impl TryInto<usize>,
        base: impl TryInto<usize>,
        span_b: impl TryInto<usize>,
        displacement: impl TryInto<isize>,
    ) -> Result<IchimokuOutput<TimeSeries<IchimokuPoint>>, TechnicalError> {
        let conversion = validate_period(conversion)?;
        let base = validate_period(base)?;
        let span_b = validate_period(span_b)?;
        let cloud = ichimoku_cloud(
            &self.apply(Candle::high),
            &self.apply(Candle::low),
            &self.apply(Candle::close),
            conversion,
            base,
            span_b,
            displacement,
        )?;
        Ok(IchimokuOutput {
            rows: self.attach_indicator(conversion.max(base).max(span_b) - 1, cloud.rows)?,
            shifts: cloud.shifts,
        })
    }
}
