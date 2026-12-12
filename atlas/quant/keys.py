"""Canonical key builders for ATLAS.

This module provides the single canonical key builder for option chain lookups.
Used by both the backtest engine and storage layer to ensure key format consistency.

See STANDARDS.md: "Option-chain keys (canonical, one builder)".
"""

from __future__ import annotations

from datetime import date


def leg_key(strike: float, option_type: str, expiry: date) -> str:
    """Build a canonical key for option chain lookups.

    Format: "{strike_int}_{option_type}_{expiry_iso}"
    Example: "24100_CE_2026-01-13"

    Normalizes strike to int (since strikes are round numbers) and includes
    expiry to distinguish same strike/type across different expiries.

    Args:
        strike: Option strike price (e.g., 24100.0)
        option_type: "CE" or "PE"
        expiry: Option expiry date

    Returns:
        Canonical key string for chain dict lookups.
    """
    # Normalize strike to int (strikes are always round numbers like 24100)
    strike_int = int(round(strike))
    return f"{strike_int}_{option_type}_{expiry.isoformat()}"
