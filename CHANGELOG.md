# Changelog

All notable changes to `techseq` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- [Technical] `rma`, which Wilder RSI, ATR and the directional movement family smooth with, is computed by the `ta-lib` crate for periods 2 to 100000; values change only by rounding.

## [0.1.0] - 2026-12-12

### Added

- [Core] `Sequence` contract and `VecSequence`, `NumericSequence` implementation. Borrowed sliding windows, type-changing `apply`, filtering, and standard iteration.
- [Core] `TimeSeries` and `CandleSeries` with UTC timestamps, exact clock alignment, validated OHLCV bars, and dated field projections.
- [Core] `Anchor` pinning a location of one sequence, create inclusive sub-sequences as sequence view.
- [Core] Statistical utilities for sums, extrema, moments, population variance and standard deviation, quantiles, median, mode, and mean absolute deviation.
- [Core] Logarithms, exponentials, moving averages (SMA and EMA), discrete differences, and fractional returns.
- [Technical] Bollinger bands, percentage envelopes, configurable smoothing, MACD and PPO, and McGinley Dynamic with CCI, band, envelope, and MACD variants.
- [Technical] Chande momentum oscillator, Wilder RSI, HLC stochastic, Aroon, true strength index, Ulcer Index, and Cauchy IQR scale.
- [Technical] Candle indicators with dated outputs, including Donchian and Keltner channels, ATR and ATR stops, Supertrend, Ichimoku, directional movement, and Parabolic SAR.
- [Technical] Williams %R, internal bar strength, relative vigor, accumulation/distribution, and Chaikin oscillator.
- [Technical] Anchored and dated event analysis for peaks, valleys, crossings, ZigZag pivots, contractions, trend segments, and state runs, plus days-since-high and gamma-flip calculations.
- [Cargo] Selectable features `core` and `technical`. Applications can select `core` alone for sequence, statistics, time, and candle data APIs and use `technical` if needed (the default feature set including both `technical` and `core`).
