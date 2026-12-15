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

//! Builds composable technical-analysis sequences from ordinary Rust values.
//!
//! The `core` feature provides sequence operations, numerical statistics,
//! typed columns, anchors, UTC time series, and candle data.
//!
//! The `technical` feature includes `core` and adds technical indicators and
//! event detection.
//!
//! The `la` feature includes `core` and adds pure-Rust matrix sequence
//! operations.
//!
//! For detailed explanation of individual module or function, check corresponding
//! docstring.
//!
#![cfg_attr(
    feature = "technical",
    doc = "Import [`TechnicalSequenceExt`] for indicator methods such as [`cmo`]."
)]
#![cfg_attr(
    feature = "core",
    doc = r#"
[`Sequence`] supplies contract of transformations over contiguous data.

[`VecSequence<T>`] is the most basic implementation of [`Sequence`] which
owns a vector, sliding windows borrow slices of their source.

[`NumericSequence<T>`] defines an explicit numeric container,
[`NumericSequenceExt`] provides statistics and transforms on compatible sequences.

[`MultiSequenceExt`] separates point rows into typed columns.
[`zip`] and [`zip_as`] combine equal-length columns.

[`AnchorSequenceExt`] defines pinning location on [`Sequence`], creates borrowed
views with distinct source identity.
[`AnchoredSequence::subseq`] selects intervals closed on both sides.

# Examples

```
use techseq::{mean, NumericSequence, Sequence};

let prices = NumericSequence::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
let averages = prices.window(5)?.apply(mean);
assert_eq!(averages.as_slice(), &[Some(3.0), Some(4.0)]);

let differences = prices.window_array::<2>()?.apply(|[a, b]| b - a);
assert_eq!(differences.as_slice(), &[1.0; 5]);
# Ok::<(), techseq::SequenceError>(())
```

Standard iteration also supports handwritten, stateful calculations:

```
use techseq::VecSequence;

let values = VecSequence::new(vec![1, 2, 3]);
let mut total = 0;
for value in &values {
    total += value;
}
assert_eq!(total, 6);
assert_eq!(values.into_iter().collect::<Vec<_>>(), vec![1, 2, 3]);
```
"#
)]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "core")]
pub mod core;
#[cfg(feature = "technical")]
pub mod technical;

#[cfg(feature = "core")]
pub use crate::core::anchor::{
    Anchor, AnchorBound, AnchorError, AnchorSequenceExt, AnchoredSequence, END_OF_SEQUENCE,
    START_OF_SEQUENCE, SequenceBoundary,
};
#[cfg(feature = "la")]
pub use crate::core::matrix_seq::{MatrixSequence, MatrixSequenceError};
#[cfg(feature = "core")]
pub use crate::core::multiple_seq::{
    ColumnTuple, FieldTuple, MultiPoint, MultiSequenceError, MultiSequenceExt, zip, zip_as,
};
#[cfg(feature = "core")]
pub use crate::core::numerical::{
    Numeric, NumericSequence, NumericSequenceExt, StatisticsError, TieBreak, argmax,
    argmax_with_tie, argmin, argmin_with_tie, central_moment, diff, ema, exp, lag_diff, ln, log,
    log_return, max, max_anchor, max_anchor_with_tie, mean, mean_absolute_deviation, median, min,
    min_anchor, min_anchor_with_tie, mode, moment, nth_diff, quantile, roc, roi, sd, sma, sum, var,
};
#[cfg(feature = "core")]
pub use crate::core::sequence::{Sequence, SequenceError, VecSequence};
#[cfg(feature = "technical")]
pub use crate::technical::{
    AroonPoint, AroonSequence, BollingerPoint, BollingerSequence, CenterModel, EnvelopePoint,
    EnvelopeSequence, FiniteWeighting, MacdColumns, McGinleyBandPoint, McGinleyBandSequence,
    McGinleyCciPoint, McGinleyCciSequence, McGinleyEnvelopePoint, McGinleyEnvelopeSequence,
    McGinleyMacdPoint, McGinleyMacdSequence, TechnicalError, TechnicalSequenceExt, aroon,
    aroon_down, aroon_up, bollinger_bands, cauchy_iqr_scale, cmo, finite_weighted_average,
    macd_line, mcginley_bands, mcginley_bands_with_spread, mcginley_cci, mcginley_cci_with_spread,
    mcginley_dynamic, mcginley_envelopes, mcginley_macd, mcginley_step, moving_center,
    on_balance_volume, percentage_envelopes, ppo, rma, rolling_cauchy_iqr_scale,
    rolling_ulcer_index, stochastic, tsi, tsi_with_models, ulcer_index, wilder_rsi,
};

#[cfg(feature = "core")]
pub use crate::core::candle::{Candle, CandleError, CandleSeries};
#[cfg(feature = "core")]
pub use crate::core::time::{TimeError, TimeSeries, TimedValue, UtcTimestamp};
#[cfg(feature = "technical")]
pub use crate::technical::bars::*;
#[cfg(feature = "technical")]
pub use crate::technical::events::*;
