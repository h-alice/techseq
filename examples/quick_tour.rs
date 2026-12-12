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

//! TechSeq quick tour
//!
//! Builds a candle series and calculates statistics and indicators on VOO bars.

#![allow(clippy::expect_used)]

use std::error::Error;

use techseq::{
    Candle,             // One candle bar
    CandleSeries,       // Sequence of candle bar
    NumericSequenceExt, // Extension for numerical sequences
    Sequence,           // Main sequence API
    UtcTimestamp,
};

// Here's a sequence of 5-min bars for VOO.
// For real use cases, it can be a query result from database.
const VOO_BARS: [(&str, f64, f64, f64, f64, u64); 15] = [
    (
        "2026-11-24T14:30:00Z",
        657.38,
        657.77,
        654.61,
        656.645,
        435_583,
    ),
    (
        "2026-11-24T14:35:00Z",
        656.51,
        657.41,
        655.485,
        656.795,
        247_472,
    ),
    (
        "2026-11-24T14:40:00Z",
        656.86,
        659.8,
        656.56,
        659.525,
        376_638,
    ),
    (
        "2026-11-24T14:45:00Z",
        659.5,
        661.19,
        659.265,
        660.06,
        161_434,
    ),
    (
        "2026-11-24T14:50:00Z",
        659.97,
        662.13,
        659.81,
        660.78,
        110_849,
    ),
    (
        "2026-11-24T14:55:00Z",
        660.745,
        662.0,
        660.01,
        661.58,
        102_974,
    ),
    (
        "2026-11-24T15:00:00Z",
        661.53,
        662.71,
        660.8375,
        662.2364,
        135_094,
    ),
    (
        "2026-11-24T15:05:00Z",
        662.22,
        662.25,
        659.0705,
        660.78,
        126_741,
    ),
    (
        "2026-11-24T15:10:00Z",
        660.84,
        661.65,
        659.62,
        661.5099,
        169_749,
    ),
    (
        "2026-11-24T15:15:00Z",
        661.49,
        661.63,
        658.72,
        658.86,
        120_691,
    ),
    (
        "2026-11-24T15:20:00Z",
        659.0,
        659.9,
        657.857,
        658.225,
        155_609,
    ),
    (
        "2026-11-24T15:25:00Z",
        658.44,
        658.58,
        656.245,
        657.06,
        142_308,
    ),
    (
        "2026-11-24T15:30:00Z",
        657.06,
        659.64,
        656.58,
        658.59,
        171_132,
    ),
    (
        "2026-11-24T15:35:00Z",
        658.52,
        659.04,
        657.77,
        658.04,
        111_202,
    ),
    (
        "2026-11-24T15:40:00Z",
        658.11,
        658.59,
        655.64,
        655.7441,
        112_041,
    ),
];

fn main() -> Result<(), Box<dyn Error>> {
    // Convert to rows of candle sticks
    let rows = VOO_BARS
        .into_iter()
        .map(|(bar_start, open, high, low, close, volume)| {
            // Cast timestamp string to timestamp
            let timestamp: UtcTimestamp = bar_start.parse().expect("RFC 3339 timestamp");

            // Convert tuple to Candle
            Candle::try_new(timestamp, open, high, low, close, volume)
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Convert rows to Candle series.
    let candles = CandleSeries::try_new(rows)?;

    // Take the closing price time sequence using `close_sequence`
    // You can also take the `open`, `high`, `low` sequences from candle.
    let timed_closes = candles.close_sequence();

    // You can get the numerical sequence from a time series with `values`.
    let closes = timed_closes.values();

    // Take the volume sequence from candle.
    let volume = candles.volume_sequence().values();

    // Canculate the statistical properties of numerical sequence
    let mean = closes.mean().expect("the sample contains closing prices");
    let sd = closes.sd().expect("the sample contains closing prices");

    println!("VOO · {} five-minute bars", candles.len());
    println!("Mean close ${mean:.4} · Close population SD ${sd:.4}");
    println!("Total volume {:.0} shares\n", volume.sum());

    let period = 5;

    let sma = timed_closes.sma(period)?;
    let atr = candles.atr(period)?;
    let stochastic = candles.stochastic(period)?;
    let aligned = sma.zip_exact(&atr)?.zip_exact(&stochastic)?;

    println!(
        "{:<20} {:>9} {:>9} {:>9}",
        "Bar start (UTC)", "SMA(5)", "ATR(5)", "%K(5)"
    );
    for row in &aligned {
        let ((sma, atr), k) = row.value;
        println!(
            "{:<20} {sma:>9.4} {atr:>9.4} {k:>9.2}",
            row.timestamp.format("%Y-%m-%d %H:%M")
        );
    }
    Ok(())
}
