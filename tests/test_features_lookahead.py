"""Lookahead guard tests for atlas.quant.features.

Verifies that every feature value at bar index ``i`` depends only on bars
``0..i`` (no future-bar leakage), that ``compute_all_features`` handles
insufficient data gracefully, and that empty bars are rejected.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from atlas.quant.features import (
    _assert_no_lookahead,
    compute_all_features,
)


def create_test_bars(n: int = 100, start_price: float = 100.0, seed: int = 7) -> list:
    """Create synthetic OHLCV bars for testing.

    Format: [timestamp_ms, open, high, low, close, volume]
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    base_time = pd.Timestamp("2026-11-01 09:15", tz="Asia/Kolkata").timestamp() * 1000
    bars = []
    price = start_price
    for i in range(n):
        change = rng.normal() * 0.5
        price = max(price + change, 1.0)
        open_price = price
        high = price + abs(rng.normal()) * 0.3
        low = price - abs(rng.normal()) * 0.3
        close = price + rng.normal() * 0.2
        volume = rng.uniform(1000, 2000)
        timestamp = base_time + i * 60000  # 1-minute bars
        bars.append([timestamp, open_price, high, low, close, volume])
    return bars


_ARRAY_FEATURE_KEYS = [
    "rsi",
    "ema_20",
    "ema_50",
    "atr",
    "vwap",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_middle",
    "bb_upper",
    "bb_lower",
    "stoch_k",
    "stoch_d",
]

_SCALAR_FEATURE_KEYS = ["opening_range_high", "opening_range_low", "gap_pct", "gap_type"]


def test_compute_all_features_slice_matches_full_array():
    """A slice ending at bar i must match the full array at bar i.

    Only past data (bars 0..i) may influence feature i; appending future bars
    must not change any feature value at bar i.
    """
    bars = create_test_bars(100, 100.0)
    i = 50
    slice_bars = bars[: i + 1]

    slice_features = compute_all_features(slice_bars)
    full_features = compute_all_features(bars)

    # All expected keys present in both.
    for key in _ARRAY_FEATURE_KEYS + _SCALAR_FEATURE_KEYS:
        assert key in slice_features, f"Missing slice feature: {key}"
        assert key in full_features, f"Missing full feature: {key}"

    # Array features: last value of the slice (bar i) == full-array value at i.
    for key in _ARRAY_FEATURE_KEYS:
        s_val = slice_features[key]
        f_val = full_features[key]
        assert isinstance(s_val, list) and isinstance(f_val, list)
        assert len(s_val) == i + 1, f"{key}: slice has wrong length"
        assert len(f_val) == len(bars), f"{key}: full has wrong length"
        assert np.isclose(s_val[-1], f_val[i], equal_nan=True), (
            f"{key}: lookahead at bar {i} (slice={s_val[-1]!r}, full={f_val[i]!r})"
        )

    # Scalar features are session/bar-0 derived, so they must match too.
    for key in _SCALAR_FEATURE_KEYS:
        s_val = slice_features[key]
        f_val = full_features[key]
        if isinstance(s_val, float) and isinstance(f_val, float):
            assert np.isclose(s_val, f_val, equal_nan=True), (
                f"{key}: mismatch at bar {i} (slice={s_val!r}, full={f_val!r})"
            )
        else:
            assert s_val == f_val, f"{key}: mismatch at bar {i} (slice={s_val!r}, full={f_val!r})"


def test_no_index_error_when_bars_less_than_period():
    """Insufficient data (bars < period) must not raise IndexError."""
    bars = create_test_bars(5, 100.0)  # fewer than rsi/atr period (14) and ema (50)
    features = compute_all_features(bars)  # must not raise

    # All arrays keep the length of the input; insufficient data -> NaN.
    assert len(features["rsi"]) == 5
    assert len(features["ema_20"]) == 5
    assert len(features["ema_50"]) == 5
    assert len(features["atr"]) == 5
    assert all(np.isnan(v) for v in features["rsi"])
    assert all(np.isnan(v) for v in features["ema_50"])


def test_empty_bars_raises_value_error():
    """Empty bars must raise ValueError (guard rejects invalid input)."""
    with pytest.raises(ValueError, match="bars must not be empty"):
        compute_all_features([])


def test_assert_no_lookahead_rejects_empty_bars():
    with pytest.raises(ValueError, match="bars must not be empty"):
        _assert_no_lookahead([], 0, "rsi")


def test_assert_no_lookahead_rejects_out_of_range_index():
    bars = create_test_bars(20, 100.0)
    with pytest.raises(ValueError, match="out of range"):
        _assert_no_lookahead(bars, 20, "rsi")  # i == len(bars)
    with pytest.raises(ValueError, match="out of range"):
        _assert_no_lookahead(bars, -1, "rsi")  # negative index


def test_assert_no_lookahead_passes_for_past_only_index():
    """A past-only index must not be flagged as lookahead (no false positive)."""
    bars = create_test_bars(100, 100.0)
    # i = 40 has future bars beyond it in ``bars``; none may leak into bar 40.
    _assert_no_lookahead(bars, 40, "rsi")  # must not raise


def test_assert_no_lookahead_across_multiple_indices():
    """The guard must pass for every past-only index (real slice-vs-full path)."""
    bars = create_test_bars(60, 100.0)
    for i in (0, 1, 5, 14, 20, 30, 44, 58):
        # i < len(bars) - 1 forces the real slice-vs-full comparison.
        _assert_no_lookahead(bars, i, "compute_all_features")


def test_lookahead_guard_declares_zip_strict_mode():
    """The lookahead guard must make its zip truncation policy explicit."""
    source_path = Path(__file__).parents[1] / "atlas" / "quant" / "features.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    guard = next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_assert_no_lookahead"
    )
    zip_calls = [
        node
        for node in ast.walk(guard)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "zip"
    ]

    assert zip_calls, "_assert_no_lookahead must contain a zip call"
    for call in zip_calls:
        strict_keywords = [keyword for keyword in call.keywords if keyword.arg == "strict"]
        assert len(strict_keywords) == 1, "zip() must declare strict=False"
        assert isinstance(strict_keywords[0].value, ast.Constant)
        assert strict_keywords[0].value.value is False
