# AGENTS.md

Use this file to find the relevant code and rustdoc. The Rust source and its
rustdoc are the single source of truth for API contracts, formulas, and edge cases.
All file references are relative to the repository root.

## Core paradigm

The `core` feature provides sequence operations, general statistics, and dated
data types. The default `technical` feature builds on `core`. Keep reusable
sequence operations in `core` and market-specific algorithms in `technical`.
[Cargo.toml:13](Cargo.toml#L13) · [src/core/mod.rs:15](src/core/mod.rs#L15)

| Area | Pattern to follow | Source and rustdoc |
| --- | --- | --- |
| Sequences | Accept `Sequence` where possible. Use `VecSequence<T>` for eager results. Windows borrow their elements and compose with other sequence operations. | [src/core/sequence.rs:71](src/core/sequence.rs#L71), [src/core/sequence.rs:269](src/core/sequence.rs#L269) |
| Numerical operations | Put reusable calculations in free functions over borrowed sequences. Have `NumericSequenceExt` delegate to those functions so method calls and window composition share the same behavior. | [src/core/numerical/numerical_seq.rs:178](src/core/numerical/numerical_seq.rs#L178), [src/core/numerical/statistics.rs:15](src/core/numerical/statistics.rs#L15) |
| Typed rows and columns | Give named rows a canonical `MultiPoint` field order. Use `unzip` to move fields into columns and `zip` or `zip_as` to rebuild rows with length checks. | [src/core/multiple_seq.rs:15](src/core/multiple_seq.rs#L15) |
| Anchors | Reuse one borrowed view when comparing anchors or selecting a subsequence. `subseq` includes both endpoints and checks that concrete anchors belong to that view. | [src/core/anchor.rs:15](src/core/anchor.rs#L15), [src/core/anchor.rs:364](src/core/anchor.rs#L364) |
| Dated data | Use `TimeSeries` for observations on a strictly increasing UTC clock and `CandleSeries` for validated OHLCV rows. Check exact clocks when combining dated columns. Attach compact results to their original source timestamps. | [src/core/time.rs:120](src/core/time.rs#L120), [src/core/time.rs:250](src/core/time.rs#L250), [src/core/time.rs:280](src/core/time.rs#L280), [src/core/candle.rs:174](src/core/candle.rs#L174) |

These examples compose a borrowed window with a numeric function and round-trip
a typed row through its columns.
[src/core/numerical/statistics.rs:634](src/core/numerical/statistics.rs#L634) ·
[src/core/multiple_seq.rs:27](src/core/multiple_seq.rs#L27)

```rust
use techseq::{MultiSequenceExt, Sequence, VecSequence, mean, zip};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let values = [1, 2, 3];
    let means = values.window(2)?.apply(mean);
    assert_eq!(means.as_slice(), &[Some(1.5), Some(2.5)]);

    let rows = VecSequence::new(vec![(1, String::from("one"))]);
    let (numbers, labels) = rows.unzip();
    let rows = zip((numbers, labels))?;
    assert_eq!(rows.first().map(|row| row.1.as_str()), Some("one"));
    Ok(())
}
```

### Core coding style

- Reuse an existing method or helper when its contract fits. For example, use
  `TimeSeries::map_values`, as in
  `series.map_values(|value| value.to_string())` for a one-to-one value transform
  that preserves the original timestamps. [src/core/time.rs:198](src/core/time.rs#L198)
- Validate inputs with the shared checks. Prefer returning a typed `Result`
  from fallible private helpers so callers can propagate errors with `?`.
  Avoid `.expect(...)` in helpers that rely on a particular caller to validate
  their inputs. Preserve the documented behavior for empty input and boundaries.
  [src/core/sequence.rs:59](src/core/sequence.rs#L59)
- Avoid operations that can panic. Use `.expect(...)` only after verifying the
  exact invariant that makes failure impossible. Put a local
  `#[expect(clippy::expect_used, reason = "...")]` on the call and name the check
  or guarantee that makes it safe. For example, `window_array` rejects `N == 0`
  before calling `slice::windows(N)`, which yields slices of exactly `N` elements.
  [src/core/sequence.rs:348](src/core/sequence.rs#L348) · [Cargo.toml:18](Cargo.toml#L18)

  ```rust
  #[expect(
      clippy::expect_used,
      reason = "slice::windows(N) guarantees this length"
  )]
  window.try_into().expect("window width is exactly N")
  ```

- Keep public rustdoc focused on the caller. Start with a short summary, explain
  the contract, and include executable examples and an `# Errors` section where
  applicable. The crate forbids `unsafe` and Clippy denies `unwrap`.
  [README.md:487](README.md#L487) · [src/lib.rs:68](src/lib.rs#L68) ·
  [Cargo.toml:18](Cargo.toml#L18)

## Implemented technical indicators

Read the linked code and rustdoc for parameters, formulas, warm-up, and output
alignment. Sequence methods are documented on `TechnicalSequenceExt`.
[src/technical/mod.rs:202](src/technical/mod.rs#L202)

| Implemented | Source and rustdoc |
| --- | --- |
| Chande Momentum Oscillator, HLC stochastic %K, Wilder RSI, TSI, Aroon Up/Down, MACD, and PPO | [src/technical/cmo.rs:20](src/technical/cmo.rs#L20), [src/technical/oscillators.rs:26](src/technical/oscillators.rs#L26), [src/technical/aroon.rs:15](src/technical/aroon.rs#L15), [src/technical/macd.rs:66](src/technical/macd.rs#L66) |
| Bollinger Bands, percentage envelopes, finite geometric weighting, Wilder RMA, Ulcer Index, and sorted-half Cauchy scale | [src/technical/bollinger.rs:15](src/technical/bollinger.rs#L15), [src/technical/envelopes.rs:15](src/technical/envelopes.rs#L15), [src/technical/smoothing.rs:15](src/technical/smoothing.rs#L15), [src/technical/ulcer.rs:15](src/technical/ulcer.rs#L15), [src/technical/scale.rs:15](src/technical/scale.rs#L15) |
| McGinley Dynamic and McGinley-based CCI, bands, envelopes, and MACD | [src/technical/mcginley.rs:70](src/technical/mcginley.rs#L70), [src/technical/mcginley.rs:132](src/technical/mcginley.rs#L132) |
| Donchian and Keltner channels, Williams %R, Internal Bar Strength, True Range, ATR, ATR%, and Ichimoku Cloud | [src/technical/bars.rs:120](src/technical/bars.rs#L120), [src/technical/bars.rs:295](src/technical/bars.rs#L295) |
| Supertrend, Wilder DI/ADX/ADXR, Accumulation/Distribution, Chaikin Oscillator, Relative Vigor, Parabolic SAR, and Wilder-style Volatility System | [src/technical/bars.rs:612](src/technical/bars.rs#L612), [src/technical/bars.rs:824](src/technical/bars.rs#L824), [src/technical/bars.rs:1059](src/technical/bars.rs#L1059) |
| Dated `CandleSeries` indicator methods | [src/technical/candle_indicators.rs:15](src/technical/candle_indicators.rs#L15) |
| Peaks and valleys, days since high, crossings, ZigZag pivots, contractions, trend segments, state segments and streaks, moving-average segments, and gamma flip | [src/technical/events.rs:249](src/technical/events.rs#L249), [src/technical/events.rs:412](src/technical/events.rs#L412), [src/technical/events.rs:560](src/technical/events.rs#L560), [src/technical/events.rs:781](src/technical/events.rs#L781), [src/technical/events.rs:910](src/technical/events.rs#L910) |
